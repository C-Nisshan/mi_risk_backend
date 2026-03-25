'''
# ==========================================
# FOOD11 TRAINING - OPTIMIZED KAGGLE VERSION
# ==========================================

from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import json
import gc
from app.config import Config
from pathlib import Path

# Clear previous sessions (important in Kaggle)
tf.keras.backend.clear_session()
gc.collect()

print("TensorFlow Version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# ==========================================
# DATASET PATH (VERIFY THIS FIRST)
# ==========================================

# DATASET_PATH = Path("/kaggle/input/datasets/uour_kaggle_username/food11-image-dataset")
DATASET_PATH = Path(Config.KAGGLE_DATASET_PATH)

print("Dataset exists:", DATASET_PATH.exists())
print("Dataset folders:", list(DATASET_PATH.iterdir()))

TRAIN_PATH = DATASET_PATH / "training"
VAL_PATH = DATASET_PATH / "validation"
TEST_PATH = DATASET_PATH / "evaluation"

IMG_SIZE = 224
BATCH_SIZE = 16   # Reduced for stability

# ==========================================
# LOAD DATASET
# ==========================================

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_PATH,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_PATH,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE

# Performance optimization
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
])

# ==========================================
# BASE MODEL
# ==========================================

base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# ==========================================
# BUILD MODEL
# ==========================================

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

# ==========================================
# COMPILE STAGE 1
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================================
# CALLBACKS
# ==========================================

checkpoint = ModelCheckpoint(
    "/kaggle/working/food11_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

# ==========================================
# TRAIN STAGE 1 (FROZEN BASE)
# ==========================================

print("\nStarting Stage 1 Training...\n")

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint, early_stop]
)

# ==========================================
# FINE-TUNING STAGE 2
# ==========================================

print("\nStarting Fine-Tuning...\n")

base_model.trainable = True

fine_tune_at = int(len(base_model.layers) * 0.75)

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=[checkpoint, early_stop]
)

# ==========================================
# EVALUATE
# ==========================================

print("\nEvaluating Model...\n")

test_loss, test_acc = model.evaluate(test_ds)
print("Final Test Accuracy:", test_acc)

# ==========================================
# SAVE FINAL MODEL
# ==========================================

model.save("/kaggle/working/food11_final.keras")

with open("/kaggle/working/classes.json", "w") as f:
    json.dump(class_names, f)

print("\nModel Saved Successfully in /kaggle/working/")
'''