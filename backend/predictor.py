
import onnxruntime as ort
import numpy as np
from PIL import Image
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "brain_tumor_resnet50.onnx"

print("Loading ONNX model...")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("ONNX model loaded successfully!")

def predict_mri(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # ResNet50 Caffe preprocessing
    image_array = image_array[..., ::-1]
    image_array[..., 0] -= 103.939
    image_array[..., 1] -= 116.779
    image_array[..., 2] -= 123.68

    prediction = session.run(
        None,
        {input_name: image_array}
    )[0][0][0]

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
