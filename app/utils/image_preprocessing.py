import numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE = 224

def preprocess_image(image_file):
    image = Image.open(image_file).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image)
    image = np.expand_dims(image, axis=0)

    # Use SAME preprocessing as training
    image = tf.keras.applications.efficientnet.preprocess_input(image)

    return image
