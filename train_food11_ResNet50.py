from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
import json
from app.config import Config

# ===== Base Directory =====
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / Config.DATASET_PATH

TRAIN_PATH = DATASET_PATH / "training"
VAL_PATH = DATASET_PATH / "validation"
TEST_PATH = DATASET_PATH / "evaluation"

IMG_SIZE = 224
BATCH_SIZE = 32

# ===== Load Datasets =====
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_PATH,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_PATH,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)

# ===== Performance Optimization =====
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# ===== Model =====
base_model = tf.keras.applications.ResNet50(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

model = models.Sequential([
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_ds, validation_data=val_ds, epochs=10)

# ===== Evaluate =====
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Accuracy: {test_acc}")

# ===== Save Model =====
MODEL_DIR = BASE_DIR / "app" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model.save(MODEL_DIR / "food11_model.h5")

# Save class names safely
with open(MODEL_DIR / "classes.json", "w") as f:
    json.dump(class_names, f)

print("Model and classes saved successfully!")
