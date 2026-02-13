from pathlib import Path
import tensorflow as tf
import numpy as np
import json

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = tf.keras.models.load_model(
    MODEL_DIR / "food11_best.keras",
    compile=False
)

with open(MODEL_DIR / "classes.json") as f:
    class_names = json.load(f)

def predict_food(image):
    prediction = model.predict(image)
    predicted_class = np.argmax(prediction)
    confidence = float(np.max(prediction))
    return class_names[predicted_class], confidence
