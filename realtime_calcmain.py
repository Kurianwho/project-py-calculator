"""
╔══════════════════════════════════════════════════════╗
║      GESTURE CALCULATOR  —  Professional RT v2       ║
║      MediaPipe hand tracking + MobileNetV2           ║
╚══════════════════════════════════════════════════════╝

Install dependencies (once):
    pip install mediapipe tensorflow opencv-python
"""

import cv2
import numpy as np
import json
import time
import ast
import operator as op
import tensorflow as tf
import keras
import mediapipe as mp
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import deque
from pathlib import Path

# ══════════════════════════════════════════════════════
#  CONFIG  — must match training
# ══════════════════════════════════════════════════════
MODEL_PATH   = "best_model.keras"
REPAIRED_MODEL_PATH = "best_model.repaired.keras"
LABELS_PATH  = "gesture_model.labels.json"
IMG_SIZE     = 224

# Base thresholds for numbers (0-9)
CONFIDENCE   = 0.60          # min confidence to accept prediction
PRED_MARGIN  = 0.08          # top1-top2 margin to reduce ambiguous triggers
HOLD_FRAMES  = 7             # frames held before trigger

# Stricter thresholds for operators (they're harder to distinguish)
OPERATOR_CONFIDENCE = 0.60   # higher confidence required for operators
OPERATOR_MARGIN     = 0.10   # larger margin needed for operators
OPERATOR_HOLD_FRAMES = 7     # longer hold time for operators
OPERATOR_CONSISTENCY = 0.55  # require 55% consistency in buffer for operators

COOLDOWN_SEC = 0.5           # seconds between triggers
SMOOTH_N     = 5             # smoothing window (increased for better stability)
HAND_PADDING = 0.22          # fraction of hand bbox to pad around crop
MIN_HAND_PIXELS = 80         # ignore tiny hand crops
USE_CLAHE    = False         # OFF — CLAHE was NOT applied during training; enabling it causes a preprocessing mismatch
MIN_HAND_AREA_RATIO = 0.01   # minimum hand area as fraction of frame (reject tiny detections)

# Advanced accuracy features (performance optimized)
# Note: TTA and Multi-Crop improve accuracy ~2-3% but reduce FPS to 3-5 FPS
# For real-time performance, keep these OFF. Enable only for production with GPU.
USE_TTA      = False         # Test Time Augmentation (SLOW: 5x predictions per frame)
TTA_FLIPS    = False         # Include horizontal flip in TTA
USE_MOTION_FILTER = True     # Reject predictions when hand is moving too fast (fast)
MAX_LANDMARK_VELOCITY = 0.20 # Max allowed landmark movement between frames
USE_MULTI_CROP = False       # Ensemble predictions from multiple crop sizes (SLOW)
USE_BRIGHTNESS_NORM = False  # Adaptive brightness normalization (already have CLAHE)
# Background removal via convex hull mask (disabled: training data has varied
# natural backgrounds, white masking causes distribution mismatch for the model)
USE_BG_REMOVAL = False

# Define which gestures are operators (need stricter validation)
OPERATOR_GESTURES = {'plus', 'minus', 'multiply', 'divide', 'equals', 'clear'}

# Landmark-based finger-flag validation for RIGHT hand (numbers 0-9)
# Source: MediaPipe analysis on 80 samples per class from Dataset/
# '3' and '5' omitted — share flags with '2' and '4'; model decides between them.
DIGIT_FINGER_FLAGS = {
    '0': (0, 0, 0, 0),   # fist
    '1': (1, 0, 0, 0),   # index only
    '2': (1, 1, 0, 0),   # index + middle  (ring DOWN) — key diff from '6'
    '4': (1, 1, 1, 1),   # all four
    '6': (1, 1, 1, 0),   # index + middle + ring  (ring UP) — key diff from '2'
    '7': (1, 1, 0, 1),   # index + middle + pinky
    '8': (1, 0, 1, 1),   # index + ring + pinky
    '9': (0, 1, 1, 1),   # middle + ring + pinky
}

# Landmark-based finger-flag validation for LEFT hand (operators)
# Source: MediaPipe analysis on 500 samples per class (flipped space) from new Dataset/
# All 6 operators are 100% separable by finger flags alone.
OPERATOR_FINGER_FLAGS = {
    'equals':   (0, 0, 0, 0),   # fist — 0 fingers
    'plus':     (1, 0, 0, 0),   # index only — 1 finger
    'minus':    (1, 1, 0, 0),   # index + middle — 2 fingers
    'multiply': (1, 1, 1, 0),   # index + middle + ring — 3 fingers (no pinky)
    'divide':   (1, 1, 1, 1),   # all 4 fingers
    'clear':    (0, 1, 1, 1),   # middle + ring + pinky — 3 fingers (no index)
}

CANONICAL_TOKEN_MAP = {
    "0": "0", "1": "1", "2": "2", "3": "3", "4": "4",
    "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    "plus": "+", "add": "+",
    "minus": "-", "subtract": "-",
    "multiply": "*", "times": "*",
    "divide": "/",
    "equals": "=", "equal": "=",
    "clear": "C", "delete": "DEL", "decimal": ".", "dot": ".",
}

# ══════════════════════════════════════════════════════
#  THEME  (BGR)
# ══════════════════════════════════════════════════════
C = {
    "bg":      ( 13,  13,  20),
    "panel":   ( 22,  22,  35),
    "border":  ( 45,  45,  70),
    "accent":  (255, 210,   0),
    "accent2": (160, 255,   0),
    "warn":    (255, 140,   0),
    "danger":  ( 80,  80, 220),
    "text":    (240, 230, 230),
    "dim":     (110,  90,  90),
    "white":   (255, 255, 255),
}

# ══════════════════════════════════════════════════════
#  LOAD MODEL + LABELS
# ══════════════════════════════════════════════════════
def load_model_compat(primary_path: str, repaired_path: str):
    repaired = Path(repaired_path)
    if repaired.exists():
        print(f"Loading repaired model: {repaired}")
        return tf.keras.models.load_model(str(repaired), compile=False)

    try:
        return tf.keras.models.load_model(primary_path, compile=False)
    except Exception as exc:
        msg = str(exc)
        if "quantization_config" not in msg and "Dense" not in msg:
            raise

        print("Detected Keras model-version mismatch, applying compatibility loader...")
        tf_dense_from_config = tf.keras.layers.Dense.from_config
        keras_dense_from_config = keras.layers.Dense.from_config

        def _dense_from_config(original):
            def _patched(cls, config):
                cfg = dict(config)
                cfg.pop("quantization_config", None)
                return original.__func__(cls, cfg)
            return classmethod(_patched)

        try:
            tf.keras.layers.Dense.from_config = _dense_from_config(tf_dense_from_config)
            keras.layers.Dense.from_config = _dense_from_config(keras_dense_from_config)
            model_obj = tf.keras.models.load_model(primary_path, compile=False)
        finally:
            tf.keras.layers.Dense.from_config = tf_dense_from_config
            keras.layers.Dense.from_config = keras_dense_from_config

        model_obj.save(str(repaired))
        print(f"Saved repaired model to: {repaired}")
        return model_obj


print("Loading model ...")
model = load_model_compat(MODEL_PATH, REPAIRED_MODEL_PATH)
labels_path = Path(LABELS_PATH)
if not labels_path.exists():
    raise FileNotFoundError(f"Labels file not found: {labels_path}")
with open(labels_path, "r", encoding="utf-8") as f:
    labels = json.load(f)
print(f"Loaded {len(labels)} classes: {labels}\n")

gesture_map = {}
unknown_labels = []
for label in labels:
    token = CANONICAL_TOKEN_MAP.get(label.lower())
    if token is None:
        unknown_labels.append(label)
    else:
        gesture_map[label] = token

if unknown_labels:
    print(f"Warning: Unmapped labels (ignored): {unknown_labels}")
print(f"Active gesture map: {gesture_map}\n")

# Fast label-to-index lookup used by finger-flag validator
_label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

ALLOWED_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
}

ALLOWED_UNARY_OPS = {
    ast.UAdd: op.pos,
    ast.USub: op.neg,
}


def safe_eval_expression(expr: str):
    """Evaluate arithmetic expressions with a tiny safe AST subset."""
    if not expr.strip():
        raise ValueError("Empty expression")

    node = ast.parse(expr, mode="eval")

    def _eval(n):
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ALLOWED_BIN_OPS:
            return ALLOWED_BIN_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ALLOWED_UNARY_OPS:
            return ALLOWED_UNARY_OPS[type(n.op)](_eval(n.operand))
        raise ValueError("Unsupported expression")

    return _eval(node)

# ══════════════════════════════════════════════════════
#  MEDIAPIPE HANDS
# ══════════════════════════════════════════════════════
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,          # Right hand = numbers, Left hand = operators
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

# ══════════════════════════════════════════════════════
#  CALCULATOR
# ══════════════════════════════════════════════════════
class Calculator:
    def __init__(self):
        self.expr    = ""
        self.history = deque(maxlen=5)

    def push(self, token: str):
        if token == "C":
            self.expr = ""
        elif token == "DEL":
            self.expr = self.expr[:-1]
        elif token == "=":
            try:
                result = safe_eval_expression(self.expr)
                if isinstance(result, float) and result.is_integer():
                    result = int(result)
                else:
                    result = round(result, 8)
                self.history.appendleft(f"{self.expr} = {result}")
                self.expr = str(result)
            except:
                self.history.appendleft(f"{self.expr} = ERROR")
                self.expr = "ERR"
        else:
            if self.expr == "ERR":
                self.expr = ""
            if token in "+-*/" and self.expr and self.expr[-1] in "+-*/":
                self.expr = self.expr[:-1]
            self.expr += token

    @property
    def display(self):
        return self.expr if self.expr else "0"

# ══════════════════════════════════════════════════════
#  ENHANCED WEIGHTED SMOOTHER
# ══════════════════════════════════════════════════════
class Smoother:
    def __init__(self, n):
        self.buf = deque(maxlen=n)

    def update(self, label, conf):
        self.buf.append((label, conf))

    def top(self, is_operator=False):
        """Return most consistent prediction with weighted confidence averaging.
        
        Args:
            is_operator: If True, apply stricter consistency requirements
        """
        if not self.buf:
            return None, 0.0
        
        # Weighted voting: each prediction contributes its confidence as weight
        scores = {}  # label -> cumulative weighted score
        counts = {}  # label -> count
        
        for l, c in self.buf:
            scores[l] = scores.get(l, 0.0) + c
            counts[l] = counts.get(l, 0) + 1
        
        # Best label by weighted average confidence
        best = max(scores.keys(), key=lambda k: scores[k] / counts[k])
        avg_conf = scores[best] / counts[best]
        
        # Require consistency: stricter for operators
        min_consistency = OPERATOR_CONSISTENCY if is_operator else 0.6
        consistency = counts[best] / len(self.buf)
        
        if consistency < min_consistency:
            # Not consistent enough, return with penalized confidence
            avg_conf *= (consistency / min_consistency)
        
        return best, avg_conf
    
    def get_consistency(self):
        """Return consistency percentage of top prediction."""
        if not self.buf:
            return 0.0
        counts = {}
        for l, _ in self.buf:
            counts[l] = counts.get(l, 0) + 1
        return max(counts.values()) / len(self.buf) if counts else 0.0

    def clear(self):
        self.buf.clear()

# ══════════════════════════════════════════════════════
#  HAND CROP  (key improvement)
# ══════════════════════════════════════════════════════
def get_hand_velocity(current_landmarks, previous_landmarks):
    """Calculate average velocity of hand landmarks between frames."""
    if previous_landmarks is None:
        return 0.0
    
    velocities = []
    for curr, prev in zip(current_landmarks, previous_landmarks):
        dx = curr.x - prev.x
        dy = curr.y - prev.y
        vel = np.sqrt(dx*dx + dy*dy)
        velocities.append(vel)
    
    return np.mean(velocities)

def normalize_brightness(img):
    """Adaptive brightness normalization for consistent lighting."""
    if not USE_BRIGHTNESS_NORM:
        return img
    
    # Convert to LAB, normalize L channel
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Calculate mean and std of L channel
    mean_l = np.mean(l)
    std_l = np.std(l)
    
    # Normalize to target mean=128, std=50
    if std_l > 5:  # avoid division by very small std
        l = ((l - mean_l) / std_l) * 50 + 128
        l = np.clip(l, 0, 255).astype(np.uint8)
    
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def predict_with_tta(model, crop, labels):
    """Test Time Augmentation: predict on multiple versions and average."""
    predictions = []
    
    # Original image
    img_in = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    img_in = preprocess_input(img_in)
    preds = model.predict(np.expand_dims(img_in, 0), verbose=0)[0]
    predictions.append(preds)
    
    if USE_TTA:
        # Horizontal flip
        if TTA_FLIPS:
            crop_flip = cv2.flip(crop, 1)
            img_flip = cv2.cvtColor(crop_flip, cv2.COLOR_BGR2RGB).astype(np.float32)
            img_flip = preprocess_input(img_flip)
            preds_flip = model.predict(np.expand_dims(img_flip, 0), verbose=0)[0]
            predictions.append(preds_flip)
        
        # Slight brightness variations (simulate lighting changes)
        for brightness_factor in [0.9, 1.1]:
            crop_bright = np.clip(crop * brightness_factor, 0, 255).astype(np.uint8)
            img_bright = cv2.cvtColor(crop_bright, cv2.COLOR_BGR2RGB).astype(np.float32)
            img_bright = preprocess_input(img_bright)
            preds_bright = model.predict(np.expand_dims(img_bright, 0), verbose=0)[0]
            predictions.append(preds_bright)
    
    # Average all predictions
    avg_preds = np.mean(predictions, axis=0)
    
    return avg_preds

def predict_with_multi_crop(model, frame, landmarks, labels):
    """Ensemble predictions from multiple crop sizes."""
    predictions = []
    
    # Standard crop
    crop, _ = get_hand_crop(frame, landmarks, pad=HAND_PADDING)
    if crop is not None:
        preds = predict_with_tta(model, crop, labels)
        predictions.append(preds)
    
    if USE_MULTI_CROP and len(predictions) > 0:
        # Tighter crop (less padding)
        crop_tight, _ = get_hand_crop(frame, landmarks, pad=HAND_PADDING * 0.7)
        if crop_tight is not None:
            preds_tight = predict_with_tta(model, crop_tight, labels)
            predictions.append(preds_tight)
        
        # Looser crop (more padding)
        crop_loose, _ = get_hand_crop(frame, landmarks, pad=HAND_PADDING * 1.4)
        if crop_loose is not None:
            preds_loose = predict_with_tta(model, crop_loose, labels)
            predictions.append(preds_loose)
    
    if len(predictions) == 0:
        return None
    
    # Weighted average (give more weight to standard crop)
    if len(predictions) == 1:
        return predictions[0]
    elif len(predictions) == 3:
        weights = [0.5, 0.25, 0.25]  # standard, tight, loose
        return np.average(predictions, axis=0, weights=weights)
    else:
        return np.mean(predictions, axis=0)

def get_hand_crop(frame, landmarks, pad=HAND_PADDING):
    """
    Given MediaPipe landmarks, return a square crop of the hand
    with padding, resized to IMG_SIZE × IMG_SIZE with enhanced preprocessing.
    Also returns (x1,y1,x2,y2) in pixel coords for drawing.
    """
    H, W = frame.shape[:2]
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    bw = x_max - x_min
    bh = y_max - y_min
    side = max(bw, bh)
    
    # Reject if hand area is too small (likely false detection)
    hand_area_ratio = (bw * bh)
    if hand_area_ratio < MIN_HAND_AREA_RATIO:
        return None, (0, 0, 0, 0)

    # centre the square bbox
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    half = side / 2 + pad * side

    x1 = int(max(0, (cx - half) * W))
    y1 = int(max(0, (cy - half) * H))
    x2 = int(min(W, (cx + half) * W))
    y2 = int(min(H, (cy + half) * H))

    if x2 - x1 < 10 or y2 - y1 < 10:
        return None, (x1, y1, x2, y2)

    crop = frame[y1:y2, x1:x2]
    
    # Apply brightness normalization first
    if USE_BRIGHTNESS_NORM:
        crop = normalize_brightness(crop)
    
    # Apply CLAHE for better contrast and visibility (matches training augmentation)
    if USE_CLAHE:
        crop_lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        crop_lab[:, :, 0] = clahe.apply(crop_lab[:, :, 0])
        crop = cv2.cvtColor(crop_lab, cv2.COLOR_LAB2BGR)
    
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    return crop, (x1, y1, x2, y2)

def get_finger_flags(landmarks):
    """Return (idx, mid, rng, pnk) — 1 if finger extended (tip.y < pip.y)."""
    lm = landmarks.landmark
    pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    return tuple(1 if lm[tip].y < lm[pip].y else 0 for tip, pip in pairs)

def get_thumb_dx(landmarks):
    """Return thumb tip X minus index MCP X (normalised coords).
    NOTE: real-time frame is cv2.flip(frame,1) so X axis is MIRRORED vs dataset.
    Flipped space analysis (all ~664-677 detected samples):
      class '2': thumb inner side  → dx = -0.151  (thumb left in mirror view)
      class '3': thumb outer side  → dx = +0.238  (thumb right in mirror view)
    Threshold +0.039 separates with 99.9% accuracy in flipped space.
    For operators (also flipped):
      plus:  thumb splayed (dx < -0.144)  — unique among operators
    """
    lm = landmarks.landmark
    return lm[4].x - lm[5].x  # thumb_tip.x - index_mcp.x

def get_wrist_angle(landmarks):
    """Return angle of wrist→middle_MCP vector in degrees.
    NORMAL dataset (unflipped) values:
      plus:     66.6°   divide: 119.3°
      minus:    81.9°   equals:  77.1°
      multiply: 84.0°   clear:   63.6°
    FLIPPED (real-time, cv2.flip) — X mirrored, angles = 180 - original:
      minus:    ~98°    divide:   ~61°
    Threshold 83.1° in flipped space (=180-96.9): divide < 83.1°, minus >= 83.1°.
    """
    lm = landmarks.landmark
    dx = lm[9].x - lm[0].x
    dy = lm[9].y - lm[0].y
    return float(np.degrees(np.arctan2(-dy, dx)))

# ══════════════════════════════════════════════════════
#  DRAWING HELPERS
# ══════════════════════════════════════════════════════
def fill_rect(img, x1, y1, x2, y2, color, alpha=1.0):
    if alpha >= 1.0:
        cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
    else:
        ov = img.copy()
        cv2.rectangle(ov, (x1,y1), (x2,y2), color, -1)
        cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)

def stroke_rect(img, x1, y1, x2, y2, color, t=1):
    cv2.rectangle(img, (x1,y1), (x2,y2), color, t)

def put(img, s, x, y, color, scale=0.55, thick=1, anchor="tl"):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(s, font, scale, thick)
    if anchor == "center": x -= tw//2; y += th//2
    if anchor == "tr":     x -= tw
    cv2.putText(img, s, (x, y), font, scale, color, thick, cv2.LINE_AA)

def progress_bar(img, x, y, w, h, value, fg, bg=None):
    if bg:
        fill_rect(img, x, y, x+w, y+h, bg)
    fill = max(0, min(int(value * w), w))
    if fill > 0:
        fill_rect(img, x, y, x+fill, y+h, fg)
    stroke_rect(img, x, y, x+w, y+h, C["border"])

def confidence_ring(img, cx, cy, r, value, color):
    cv2.ellipse(img, (cx,cy), (r,r), 135, 0, 270, C["border"], 3)
    angle = int(value * 270)
    if angle > 0:
        cv2.ellipse(img, (cx,cy), (r,r), 135, 0, angle, color, 2, cv2.LINE_AA)

def draw_landmark_skeleton(img, landmarks, H, W, color):
    """Draw minimal hand skeleton lines."""
    connections = mp_hands.HAND_CONNECTIONS
    for c in connections:
        p1 = landmarks.landmark[c[0]]
        p2 = landmarks.landmark[c[1]]
        x1, y1 = int(p1.x * W), int(p1.y * H)
        x2, y2 = int(p2.x * W), int(p2.y * H)
        cv2.line(img, (x1,y1), (x2,y2), color, 1, cv2.LINE_AA)
    for lm in landmarks.landmark:
        cx, cy = int(lm.x * W), int(lm.y * H)
        cv2.circle(img, (cx, cy), 3, color, -1, cv2.LINE_AA)

# ══════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════
def main():
    calc           = Calculator()
    smoother_right = Smoother(SMOOTH_N)   # RIGHT hand → numbers (0-9)
    smoother_left  = Smoother(SMOOTH_N)   # LEFT hand  → operators

    held_label   = None
    held_count   = 0
    last_trigger = 0.0
    flash_frames = 0

    # last known hand crop for display
    hand_crop_disp = None

    # Per-hand motion tracking
    prev_landmarks = {"Right": None, "Left": None}
    hand_velocity  = {"Right": 0.0,  "Left": 0.0}

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps_buf = deque(maxlen=30)
    t_prev  = time.time()

    print("Running - Q: quit  |  C: clear  |  D: delete")
    print(f"\nAccuracy Features Enabled:")
    print(f"  * Test Time Augmentation (TTA): {'ON' if USE_TTA else 'OFF'}")
    print(f"  * Multi-Crop Ensemble: {'ON' if USE_MULTI_CROP else 'OFF'}")
    print(f"  * Motion Filtering: {'ON' if USE_MOTION_FILTER else 'OFF'}")
    print(f"  * Brightness Normalization: {'ON' if USE_BRIGHTNESS_NORM else 'OFF'}")
    print(f"  * CLAHE Enhancement: {'ON' if USE_CLAHE else 'OFF'}")
    print()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        H, W  = frame.shape[:2]

        # FPS
        now = time.time()
        fps_buf.append(1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        fps = np.mean(fps_buf)

        # ── MediaPipe hand detection ───────────────────
        rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_result  = hands.process(rgb)
        hand_found = mp_result.multi_hand_landmarks is not None

        s_label, s_conf = None, 0.0
        pred_margin = 0.0
        bbox = None

        if hand_found:
            right_detected = False
            left_detected  = False

            for h_lm, h_ness in zip(mp_result.multi_hand_landmarks,
                                    mp_result.multi_handedness):
                h_side   = h_ness.classification[0].label  # "Left" or "Right"
                is_right = (h_side == "Right")
                is_left  = (h_side == "Left")

                if is_right: right_detected = True
                else:        left_detected  = True

                # Per-hand velocity tracking
                current_lm_list = list(h_lm.landmark)
                if USE_MOTION_FILTER:
                    hand_velocity[h_side] = get_hand_velocity(
                        current_lm_list, prev_landmarks[h_side])
                    prev_landmarks[h_side] = current_lm_list
                else:
                    hand_velocity[h_side]  = 0.0
                    prev_landmarks[h_side] = current_lm_list

                # Crop the hand region
                crop, h_bbox = get_hand_crop(frame, h_lm, pad=HAND_PADDING)
                if crop is None or min(crop.shape[:2]) < MIN_HAND_PIXELS:
                    continue

                hand_crop_disp = crop.copy()

                # Skip if hand is moving too fast
                if USE_MOTION_FILTER and hand_velocity[h_side] >= MAX_LANDMARK_VELOCITY:
                    continue

                # Run model prediction
                if not USE_TTA and not USE_MULTI_CROP:
                    img_in = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
                    img_in = preprocess_input(img_in)
                    preds = model.predict(np.expand_dims(img_in, 0), verbose=0)[0]
                elif USE_MULTI_CROP:
                    preds = predict_with_multi_crop(model, frame, h_lm, labels)
                else:
                    preds = predict_with_tta(model, crop, labels)

                if preds is None:
                    continue

                # Temperature scaling for sharper predictions
                temperature = 0.8
                preds = np.exp(np.log(preds + 1e-10) / temperature)
                preds = preds / np.sum(preds)

                p_idx       = int(np.argmax(preds))
                top1        = float(preds[p_idx])
                top2        = float(np.partition(preds, -2)[-2]) if len(preds) > 1 else 0.0
                this_margin = top1 - top2
                p_label     = labels[p_idx]

                # ── Landmark finger-flag cross-validation (right/number hand) ────────
                # Runs for ALL digit predictions (0-9), not just those in DIGIT_FINGER_FLAGS.
                # This catches cases where model predicts '3' or '5' but the actual finger
                # pattern is something completely different (e.g., '8' or '9').
                #
                # '3' shares flags (1,1,0,0) with '2'  →  thumb_ext decides between them
                # '5' shares flags (1,1,1,1) with '4'  →  thumb_ext decides between them
                # We skip the override only for those specific ambiguous pairs; everything
                # else (e.g., model says '3' but flags say '7') is overridden.
                _THUMB_PAIR_BASE = {'3': '2', '5': '4'}  # ext validator resolves these

                if is_right and p_label in set('0123456789'):
                    actual_flags = get_finger_flags(h_lm)
                    # Score predicted label ('3'/'5' have no entry → score 0)
                    pred_flags = DIGIT_FINGER_FLAGS.get(p_label)
                    my_score   = sum(a == e for a, e in zip(actual_flags, pred_flags)) \
                                 if pred_flags else 0

                    best_score, best_label, best_idx = my_score, p_label, p_idx
                    for dl, df in DIGIT_FINGER_FLAGS.items():
                        dl_idx = _label_to_idx.get(dl, -1)
                        if dl_idx < 0: continue
                        sc = sum(a == e for a, e in zip(actual_flags, df))
                        if sc > best_score:
                            best_score, best_label, best_idx = sc, dl, dl_idx

                    # If the best flag match is the thumb-pair base of the current label
                    # (e.g., predicted='3', best='2'), skip — thumb_ext will decide.
                    thumb_base = _THUMB_PAIR_BASE.get(p_label)
                    is_thumb_ambiguity = (best_label == thumb_base)

                    if best_label != p_label and not is_thumb_ambiguity:
                        if best_score == 4 and my_score < 4:
                            # Perfect flag match for another digit → always override
                            p_label = best_label
                            p_idx   = best_idx
                            preds[p_idx] = max(preds[p_idx], CONFIDENCE)
                            this_margin  = float(preds[p_idx]) - top2
                        elif top1 < 0.80:
                            # Partial improvement but model is uncertain → override
                            p_label = best_label
                            p_idx   = best_idx
                            preds[p_idx] = max(preds[p_idx], CONFIDENCE)
                            this_margin  = float(preds[p_idx]) - top2
                    elif pred_flags and my_score == 4:
                        # Flags confirm the model perfectly → boost confidence
                        preds[p_idx] = min(1.0, preds[p_idx] * 1.08)

                # ── Thumb-extension validator: resolves '2' vs '3' ──────────────
                # Dataset stats (300 samples each, flipped/mirror space):
                #   '2': mean=0.990, 82% >= 0.882 (thumb splayed OUT)
                #   '3': mean=0.739, max=0.874, 100% < 0.882 (thumb tucked IN)
                # Strategy:
                #   ext >= 0.882 → always '2' (safe — no '3' ever exceeds 0.874)
                #   ext <  0.882 → '3' only if model is uncertain or already says '3'
                #                  (18% of true '2' falls below 0.882 — avoid false '3')
                if is_right and p_label in ('2', '3'):
                    lm_pts = h_lm.landmark
                    d1 = np.sqrt((lm_pts[4].x - lm_pts[2].x)**2 + (lm_pts[4].y - lm_pts[2].y)**2)
                    d2 = np.sqrt((lm_pts[2].x - lm_pts[0].x)**2 + (lm_pts[2].y - lm_pts[0].y)**2)
                    thumb_ext = d1 / (d2 + 1e-6)
                    if thumb_ext >= 0.882:
                        landmark_says = '2'       # always safe
                    elif p_label == '3' or top1 < 0.80:
                        landmark_says = '3'       # ext confirms or model uncertain
                    else:
                        landmark_says = p_label   # model confident about '2', trust it
                    if landmark_says != p_label:
                        alt_idx = _label_to_idx.get(landmark_says, -1)
                        if alt_idx >= 0:
                            p_label = landmark_says
                            p_idx   = alt_idx
                            preds[p_idx] = max(preds[p_idx], CONFIDENCE)
                            this_margin  = float(preds[p_idx]) - top2

                # ── Thumb-extension validator: resolves '4' vs '5' ──────────────
                # Dataset stats (300 samples each, flipped/mirror space):
                #   '4': mean=0.917, 62.8% >= 0.875 (thumb splayed — 4 fingers up)
                #   '5': mean=0.783, max=0.869, 100% < 0.875 (thumb tucked — open palm)
                # NOTE: Previous code had labels INVERTED — now corrected.
                # Strategy:
                #   ext >= 0.875 → always '4' (safe — no '5' ever exceeds 0.869)
                #   ext <  0.875 → '5' only if model uncertain or already says '5'
                #                  (37% of true '4' falls below 0.875 — avoid false '5')
                if is_right and p_label in ('4', '5'):
                    lm_pts = h_lm.landmark
                    d1 = np.sqrt((lm_pts[4].x - lm_pts[2].x)**2 + (lm_pts[4].y - lm_pts[2].y)**2)
                    d2 = np.sqrt((lm_pts[2].x - lm_pts[0].x)**2 + (lm_pts[2].y - lm_pts[0].y)**2)
                    thumb_ext = d1 / (d2 + 1e-6)
                    if thumb_ext >= 0.875:
                        landmark_says = '4'       # always safe
                    elif p_label == '5' or top1 < 0.80:
                        landmark_says = '5'       # ext confirms or model uncertain
                    else:
                        landmark_says = p_label   # model confident about '4', trust it
                    if landmark_says != p_label:
                        alt_idx = _label_to_idx.get(landmark_says, -1)
                        if alt_idx >= 0:
                            p_label = landmark_says
                            p_idx   = alt_idx
                            preds[p_idx] = max(preds[p_idx], CONFIDENCE)
                            this_margin  = float(preds[p_idx]) - top2

                # ── Landmark validator: left/operator hand ────────────────────────
                # Decision tree from FULL dataset analysis (all images, FLIPPED space):
                #   equals:   (0,0,0,0)  — fist,                n=0
                #   plus:     (1,0,0,0)  — index only,           n=1
                #   minus:    (1,1,0,0)  — index+middle,         n=2
                #   multiply: (1,1,1,0)  — index+middle+ring,    n=3 (no pinky)
                #   divide:   (1,1,1,1)  — all 4 fingers,        n=4
                #   clear:    (0,1,1,1)  — middle+ring+pinky,    n=3 (no index)
                if is_left:
                    flags  = get_finger_flags(h_lm)
                    n_ext  = sum(flags)
                    idx_up, mid_up, rng_up, pnk_up = flags

                    if n_ext == 0:
                        lm_label = 'equals'
                    elif n_ext == 1 and idx_up:
                        lm_label = 'plus'
                    elif n_ext == 2 and idx_up and mid_up:
                        lm_label = 'minus'
                    elif n_ext == 3 and idx_up and mid_up and rng_up:
                        lm_label = 'multiply'
                    elif n_ext == 4:
                        lm_label = 'divide'
                    elif n_ext == 3 and mid_up and rng_up and pnk_up:
                        lm_label = 'clear'
                    else:
                        lm_label = p_label  # ambiguous — trust model

                    # Operators are 100% separable by finger flags (from dataset analysis),
                    # so the landmark tree is ground truth — always override the model.
                    if lm_label != p_label:
                        alt_idx = _label_to_idx.get(lm_label, -1)
                        if alt_idx >= 0:
                            p_label = lm_label
                            p_idx   = alt_idx
                            preds[p_idx] = max(preds[p_idx], OPERATOR_CONFIDENCE)
                            this_margin  = float(preds[p_idx]) - top2

                # ── Hand-role gate ───────────────────────────────────────────
                # Right hand → only numbers; Left hand → only operators
                if is_right and p_label in OPERATOR_GESTURES: continue
                if is_left  and p_label not in OPERATOR_GESTURES: continue

                if top1 < 0.4 or this_margin < 0.08:
                    continue

                is_op      = p_label in OPERATOR_GESTURES
                h_smoother = smoother_left if is_left else smoother_right
                h_smoother.update(p_label, float(preds[p_idx]))

                cand_label, cand_conf = h_smoother.top(is_operator=is_op)
                if cand_conf > s_conf:
                    s_label     = cand_label
                    s_conf      = cand_conf
                    pred_margin = this_margin
                    bbox        = h_bbox

            # Reset smoothers for hands that left the frame
            if not right_detected:
                smoother_right.clear()
                prev_landmarks["Right"] = None
                hand_velocity["Right"]  = 0.0
            if not left_detected:
                smoother_left.clear()
                prev_landmarks["Left"]  = None
                hand_velocity["Left"]   = 0.0
        else:
            smoother_right.clear()
            smoother_left.clear()
            held_count = 0
            held_label = None
            prev_landmarks = {"Right": None, "Left": None}
            hand_velocity  = {"Right": 0.0,  "Left": 0.0}

        # ── Hold / trigger logic ───────────────────────
        cooldown_active = (now - last_trigger) < COOLDOWN_SEC

        # Apply stricter thresholds for operators
        is_operator = (s_label in OPERATOR_GESTURES) if s_label else False
        required_confidence = OPERATOR_CONFIDENCE if is_operator else CONFIDENCE
        required_margin = OPERATOR_MARGIN if is_operator else PRED_MARGIN
        required_hold = OPERATOR_HOLD_FRAMES if is_operator else HOLD_FRAMES
        
        # Extra validation for operators: check buffer consistency
        buffer_consistent = True
        if is_operator:
            consistency = smoother_left.get_consistency()
            buffer_consistent = consistency >= OPERATOR_CONSISTENCY

        confident_prediction = (
            s_conf >= required_confidence and 
            pred_margin >= required_margin and 
            buffer_consistent
        )

        if hand_found and confident_prediction and not cooldown_active:
            if s_label == held_label:
                held_count += 1
            else:
                held_label = s_label
                held_count = 1
            if held_count >= required_hold:
                action = gesture_map.get(s_label)
                if action:
                    calc.push(action)
                    marker = "[OP]" if is_operator else ">>>"
                    print(f"  {marker} {s_label:<14} -> {action:<5}  [{calc.display}]")
                held_count   = 0
                held_label   = None
                last_trigger = now
                flash_frames = 10
        elif not hand_found or not confident_prediction:
            if not cooldown_active:
                held_count = 0
                held_label = None

        if flash_frames > 0:
            flash_frames -= 1

        # ══════════════════════════════════════════════
        #  RENDER
        # ══════════════════════════════════════════════
        canvas = np.full((H, W, 3), C["bg"], dtype=np.uint8)

        # dot-grid background
        for gx in range(0, W, 40):
            for gy in range(33, H, 40):
                cv2.circle(canvas, (gx, gy), 1, C["border"], -1)

        # ── TOP STATUS BAR ────────────────────────────
        fill_rect(canvas, 0, 0, W, 33, C["panel"])
        cv2.line(canvas, (0,33), (W,33), C["border"], 1)
        put(canvas, "GESTURE  CALCULATOR  [ENHANCED]", W//2, 22,
            C["accent"], scale=0.6, thick=1, anchor="center")
        put(canvas, f"FPS {fps:.0f}", W-12, 22, C["dim"], scale=0.4, anchor="tr")
        
        # Show active features
        features_active = []
        if USE_TTA: features_active.append("TTA")
        if USE_MULTI_CROP: features_active.append("MC")
        if USE_MOTION_FILTER: features_active.append("MF")
        features_str = f"[{'+'.join(features_active)}]" if features_active else ""
        put(canvas, features_str, 12, 22, C["accent2"], scale=0.38)

        # ── CAMERA PANEL (full frame) ─────────────────
        cam_w_disp = 560
        cam_h_disp = int(cam_w_disp * H / W)
        cam_x = 30
        cam_y = 45

        frame_small = cv2.resize(frame, (cam_w_disp, cam_h_disp))

        # draw skeleton on resized frame
        if hand_found:
            scale_x = cam_w_disp / W
            scale_y = cam_h_disp / H
            for h_lm, h_ness in zip(mp_result.multi_hand_landmarks,
                                    mp_result.multi_handedness):
                h_side = h_ness.classification[0].label
                # Green for right (numbers), yellow for left (operators)
                base_col = C["accent2"] if h_side == "Right" else C["accent"]
                skeleton_color = base_col if s_conf >= CONFIDENCE else C["dim"]
                for c_ in mp_hands.HAND_CONNECTIONS:
                    p1 = h_lm.landmark[c_[0]]
                    p2 = h_lm.landmark[c_[1]]
                    pt1 = (int(p1.x * cam_w_disp), int(p1.y * cam_h_disp))
                    pt2 = (int(p2.x * cam_w_disp), int(p2.y * cam_h_disp))
                    cv2.line(frame_small, pt1, pt2, skeleton_color, 1, cv2.LINE_AA)
                for lm_ in h_lm.landmark:
                    pt = (int(lm_.x * cam_w_disp), int(lm_.y * cam_h_disp))
                    cv2.circle(frame_small, pt, 3, skeleton_color, -1, cv2.LINE_AA)

                # Show hand role label near wrist so user can see which hand
                # MediaPipe assigns as NUMS (right/green) vs OPS (left/yellow)
                wrist = h_lm.landmark[0]
                role_x = int(wrist.x * cam_w_disp)
                role_y = min(cam_h_disp - 4, int(wrist.y * cam_h_disp) + 20)
                role_txt = "NUMS" if h_side == "Right" else "OPS"
                cv2.putText(frame_small, role_txt,
                            (max(0, role_x - 22), role_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, base_col, 1, cv2.LINE_AA)

            # draw bbox on small frame
            if bbox:
                bx1 = int(bbox[0] * scale_x)
                by1 = int(bbox[1] * scale_y)
                bx2 = int(bbox[2] * scale_x)
                by2 = int(bbox[3] * scale_y)
                bc  = C["accent2"] if flash_frames > 0 else (
                      C["accent"]  if s_conf >= CONFIDENCE else C["border"])
                cv2.rectangle(frame_small, (bx1,by1), (bx2,by2), bc, 2)

        # camera panel background
        panel_pad = 10
        fill_rect(canvas, cam_x, cam_y,
                  cam_x + cam_w_disp + panel_pad*2,
                  cam_y + cam_h_disp + panel_pad*2 + 18,
                  C["panel"])
        stroke_rect(canvas, cam_x, cam_y,
                    cam_x + cam_w_disp + panel_pad*2,
                    cam_y + cam_h_disp + panel_pad*2 + 18,
                    C["border"])
        put(canvas, "CAMERA  INPUT  —  MediaPipe Tracking",
            cam_x + panel_pad, cam_y + 14, C["dim"], scale=0.38)

        ox = cam_x + panel_pad
        oy = cam_y + 20
        canvas[oy:oy+cam_h_disp, ox:ox+cam_w_disp] = frame_small

        # hand status indicator with motion info
        hs_col = C["accent2"] if hand_found else C["danger"]
        if hand_found and USE_MOTION_FILTER:
            max_vel = max(hand_velocity.values())
            hand_stable = max_vel < MAX_LANDMARK_VELOCITY
            hs_str = "STABLE" if hand_stable else f"MOVING {max_vel:.3f}"
            hs_col = C["accent2"] if hand_stable else C["warn"]
        else:
            hs_str = "HAND DETECTED" if hand_found else "NO HAND"
        cv2.circle(canvas, (ox + 10, oy + cam_h_disp - 10), 5, hs_col, -1)
        put(canvas, hs_str, ox + 20, oy + cam_h_disp - 5, hs_col, scale=0.38)

        # ── HAND CROP PREVIEW ─────────────────────────
        crop_size = 100
        crop_x    = ox + cam_w_disp - crop_size - 2
        crop_y    = oy + 2
        if hand_crop_disp is not None:
            thumb = cv2.resize(hand_crop_disp, (crop_size, crop_size))
            canvas[crop_y:crop_y+crop_size, crop_x:crop_x+crop_size] = thumb
            stroke_rect(canvas, crop_x, crop_y,
                        crop_x+crop_size, crop_y+crop_size,
                        C["accent2"] if s_conf >= CONFIDENCE else C["border"], 1)
            put(canvas, "CROP", crop_x + crop_size//2,
                crop_y + crop_size + 12, C["dim"], scale=0.32, anchor="center")

        # ── RIGHT PANEL ───────────────────────────────
        px  = cam_x + cam_w_disp + panel_pad*2 + 20
        pw  = W - px - 20
        cur = cam_y

        # ── Expression display ────────────────────────
        dh = 100
        fill_rect(canvas, px, cur, px+pw, cur+dh, C["panel"])
        stroke_rect(canvas, px, cur, px+pw, cur+dh, C["border"])
        put(canvas, "EXPRESSION", px+12, cur+14, C["dim"], scale=0.36)

        expr_str = calc.display
        fs = 1.7
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw,_),_ = cv2.getTextSize(expr_str, font, fs, 2)
        while tw > pw - 24 and fs > 0.5:
            fs -= 0.08
            (tw,_),_ = cv2.getTextSize(expr_str, font, fs, 2)
        put(canvas, expr_str, px+pw-12, cur+dh-16,
            C["white"], scale=fs, thick=2, anchor="tr")
        cur += dh + 10

        # ── Gesture card ──────────────────────────────
        gh = 155
        fill_rect(canvas, px, cur, px+pw, cur+gh, C["panel"])
        stroke_rect(canvas, px, cur, px+pw, cur+gh, C["border"])
        
        # Show if operator or number with required threshold
        is_current_operator = (s_label in OPERATOR_GESTURES) if s_label else False
        gesture_type = "OPERATOR" if is_current_operator else "NUMBER"
        req_conf = OPERATOR_CONFIDENCE if is_current_operator else CONFIDENCE
        type_color = C["warn"] if is_current_operator else C["dim"]
        
        put(canvas, f"DETECTED: {gesture_type}", px+12, cur+14, type_color, scale=0.36)

        gc = C["accent2"] if s_conf >= req_conf else C["dim"]
        put(canvas, (s_label.upper() if s_label else "—"),
            px+12, cur+62, gc, scale=0.95, thick=2)
        action_str = gesture_map.get(s_label, "-") if s_label else "-"
        put(canvas, f"ACTION:  {action_str}", px+12, cur+88,
            C["accent"], scale=0.46)

        # confidence ring
        ring_cx = px + pw - 52
        ring_cy = cur + gh//2 - 10
        ring_r  = 32
        
        # Show required threshold for current gesture type
        required_conf = OPERATOR_CONFIDENCE if is_current_operator else CONFIDENCE
        meets_threshold = s_conf >= required_conf
        
        confidence_ring(canvas, ring_cx, ring_cy, ring_r,
                        s_conf,
                        C["accent2"] if meets_threshold else C["warn"])
        
        # Draw threshold line
        threshold_angle = int(required_conf * 270)
        cv2.ellipse(canvas, (ring_cx, ring_cy), (ring_r-2, ring_r-2), 
                   135, threshold_angle-2, threshold_angle+2, 
                   C["danger"], 3, cv2.LINE_AA)
        
        put(canvas, f"{s_conf*100:.0f}%", ring_cx, ring_cy+6,
            C["white"], scale=0.5, anchor="center")
        put(canvas, f"req:{required_conf*100:.0f}%", ring_cx, ring_cy + ring_r + 14,
            C["dim"], scale=0.34, anchor="center")
        
        # Smoother buffer state (consistency indicator)
        active_smoother = smoother_left if is_current_operator else smoother_right
        if active_smoother.buf:
            consistency = active_smoother.get_consistency()
            required_consistency = OPERATOR_CONSISTENCY if is_current_operator else 0.6
            consistency_str = f"stability: {consistency*100:.0f}% (req:{required_consistency*100:.0f}%)"
            cons_color = C["accent2"] if consistency >= required_consistency else C["warn"] if consistency >= 0.5 else C["danger"]
            put(canvas, consistency_str, px+12, cur+110, cons_color, scale=0.36)
            
            # Show margin requirement
            required_margin = OPERATOR_MARGIN if is_current_operator else PRED_MARGIN
            margin_str = f"margin: {pred_margin:.2f} (req:{required_margin:.2f})"
            margin_color = C["accent2"] if pred_margin >= required_margin else C["warn"]
            put(canvas, margin_str, px+12, cur+124, margin_color, scale=0.36)
        
        cur += gh + 10

        # ── Hold progress + countdown ─────────────────
        bh = 54
        fill_rect(canvas, px, cur, px+pw, cur+bh, C["panel"])
        stroke_rect(canvas, px, cur, px+pw, cur+bh, C["border"])
        
        # Show different label for operators
        is_operator_held = (held_label in OPERATOR_GESTURES) if held_label else False
        progress_label = "OPERATOR HOLD" if is_operator_held else "HOLD PROGRESS"
        put(canvas, progress_label, px+12, cur+14, 
            C["warn"] if is_operator_held else C["dim"], scale=0.36)

        bx   = px + 12
        bw2  = pw - 24
        by   = cur + 24
        bht  = 10
        
        # Use appropriate hold frames for progress bar
        required_hold = OPERATOR_HOLD_FRAMES if is_operator_held else HOLD_FRAMES

        progress_bar(canvas, bx, by, bw2, bht,
                     held_count / required_hold if required_hold else 0,
                     C["accent2"] if not cooldown_active else C["dim"],
                     C["border"])

        # countdown number
        if not cooldown_active and hand_found and confident_prediction and held_count > 0:
            frames_left = required_hold - held_count
            cd_str   = str(frames_left) if frames_left > 0 else "GO!"
            cd_col   = C["accent2"] if frames_left > 0 else C["white"]
            cd_scale = 0.55
            (cdw, cdh), _ = cv2.getTextSize(cd_str, cv2.FONT_HERSHEY_SIMPLEX, cd_scale, 2)
            cd_x = bx + bw2//2 - cdw//2
            cd_y = by + bht + cdh + 4
            cv2.putText(canvas, cd_str, (cd_x+1, cd_y+1),
                        cv2.FONT_HERSHEY_SIMPLEX, cd_scale, C["bg"], 2, cv2.LINE_AA)
            cv2.putText(canvas, cd_str, (cd_x, cd_y),
                        cv2.FONT_HERSHEY_SIMPLEX, cd_scale, cd_col, 2, cv2.LINE_AA)
        elif not hand_found:
            put(canvas, "show hand …", bx + bw2//2, by + bht + 16,
                C["dim"], scale=0.38, anchor="center")
        elif not confident_prediction:
            put(canvas, "low confidence …", bx + bw2//2, by + bht + 16,
                C["dim"], scale=0.38, anchor="center")

        if cooldown_active:
            elapsed   = now - last_trigger
            remaining = max(0, COOLDOWN_SEC - elapsed)
            progress_bar(canvas, bx, by, bw2, bht,
                         1 - remaining / COOLDOWN_SEC,
                         C["accent"], None)
            put(canvas, f"cooldown  {remaining:.1f}s",
                px+pw-12, cur+14, C["accent"], scale=0.36, anchor="tr")
            put(canvas, f"next in  {remaining:.1f}s",
                bx + bw2//2, by + bht + 16,
                C["accent"], scale=0.38, anchor="center")

        cur += bh + 10

        # ── History ───────────────────────────────────
        hist_bottom = H - 20
        hist_h      = hist_bottom - cur
        fill_rect(canvas, px, cur, px+pw, cur+hist_h, C["panel"])
        stroke_rect(canvas, px, cur, px+pw, cur+hist_h, C["border"])
        put(canvas, "HISTORY", px+12, cur+14, C["dim"], scale=0.36)

        for i, entry in enumerate(calc.history):
            ey = cur + 32 + i * 20
            if ey + 14 > cur + hist_h:
                break
            fade = max(60, 230 - i * 40)
            put(canvas, entry, px+12, ey, (fade, fade, fade), scale=0.4)

        # ── Flash overlay ─────────────────────────────
        if flash_frames > 0:
            alpha = flash_frames / 10 * 0.22
            ov = canvas.copy()
            cv2.rectangle(ov, (0,0), (W,H), C["accent2"], -1)
            cv2.addWeighted(ov, alpha, canvas, 1-alpha, 0, canvas)

        cv2.imshow("Gesture Calculator", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            calc.push("C")
        if key == ord("d"):
            calc.push("DEL")

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
