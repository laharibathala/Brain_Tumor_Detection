
import tensorflow as tf
import numpy as np

from PIL import Image
from pathlib import Path

from tensorflow.keras.applications.resnet50 import preprocess_input


# Get main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Correct model path
MODEL_PATH = BASE_DIR / "models" / "best_resnet50_model.keras"

print("Loading ResNet50 model...")
print("Model path:", MODEL_PATH)

model = tf.keras.models.load_model(MODEL_PATH)

print("ResNet50 model loaded successfully!")

CLASS_NAMES = ["no tumor", "tumor"]


def predict_mri(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    image_array = preprocess_input(image_array)

    prediction = model.predict(image_array, verbose=0)[0][0]

    if prediction >= 0.5:
        predicted_class = "tumor"
        confidence = prediction * 100
    else:
        predicted_class = "no tumor"
        confidence = (1 - prediction) * 100

    return {
        "prediction": predicted_class,
        "confidence": round(float(confidence), 2)
    }
