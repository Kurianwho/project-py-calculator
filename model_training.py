import tensorflow as tf
import json
import numpy as np
import random

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ============================
# SETTINGS
# ============================

DATASET_PATH = "Dataset"
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

HEAD_EPOCHS = 25
FINETUNE_STAGE1_EPOCHS = 25
FINETUNE_STAGE2_EPOCHS = 20
TARGET_VAL_ACC = 0.95

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================
# DATA AUGMENTATION
# ============================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=25,
    zoom_range=0.25,
    shear_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    brightness_range=[0.7,1.3],
    horizontal_flip=False
)

# Keep validation clean (no random augmentation), otherwise val accuracy is noisy.
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
)

train = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training",
    shuffle=True,
    class_mode="categorical",
    seed=SEED,
)

val = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE,IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation",
    shuffle=False,
    class_mode="categorical",
    seed=SEED,
)

NUM_CLASSES = train.num_classes

counts = np.bincount(train.classes)
total = np.sum(counts)
class_weights = {
    i: float(total / (NUM_CLASSES * c)) for i, c in enumerate(counts) if c > 0
}
print("Class weights:", class_weights)

# ============================
# MODEL
# ============================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE,IMG_SIZE,3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)

x = BatchNormalization()(x)

x = Dense(512,activation="relu")(x)
x = Dropout(0.5)(x)

x = Dense(256,activation="relu")(x)
x = Dropout(0.4)(x)

outputs = Dense(NUM_CLASSES,activation="softmax")(x)

model = Model(base_model.input,outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.02),
    metrics=["accuracy"]
)

model.summary()

# ============================
# CALLBACKS
# ============================

callbacks = [

    EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        min_delta=0.001,
        restore_best_weights=True,
        verbose=1,
    ),

    ReduceLROnPlateau(
        monitor="val_accuracy",
        patience=3,
        factor=0.3,
        verbose=1
    ),

    ModelCheckpoint(
        "best_model.keras",
        monitor="val_accuracy",
        save_best_only=True
    )
]

# ============================
# TRAIN HEAD
# ============================

print("\nTraining classifier head...\n")

model.fit(
    train,
    validation_data=val,
    epochs=HEAD_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
)

# ============================
# FINE TUNE STAGE 1
# ============================

print("\nFine tuning stage 1...\n")

base_model.trainable = True

# Unfreeze deeper layers in the first stage.
for layer in base_model.layers[:-90]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.02),
    metrics=["accuracy"]
)

model.fit(
    train,
    validation_data=val,
    epochs=FINETUNE_STAGE1_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
)

# ============================
# FINE TUNE STAGE 2
# ============================

print("\nFine tuning stage 2...\n")

for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(3e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.01),
    metrics=["accuracy"]
)

history = model.fit(
    train,
    validation_data=val,
    epochs=FINETUNE_STAGE2_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
)

# Final validation check against target.
val_loss, val_acc = model.evaluate(val, verbose=0)
print(f"\nFinal validation accuracy: {val_acc*100:.2f}%")
if val_acc >= TARGET_VAL_ACC:
    print(f"Target reached: >= {TARGET_VAL_ACC*100:.1f}%")
else:
    print(f"Target not reached yet: < {TARGET_VAL_ACC*100:.1f}%")

# ============================
# SAVE MODEL
# ============================

model.save("gesture_model.keras")

print("\nModel saved as gesture_model.keras")

# ============================
# SAVE LABEL MAP
# ============================

labels = train.class_indices
labels = dict((v,k) for k,v in labels.items())
labels_list = [labels[i] for i in range(len(labels))]

with open("gesture_model.labels.json","w") as f:
    json.dump(labels_list,f)

print("Labels saved as gesture_model.labels.json")
