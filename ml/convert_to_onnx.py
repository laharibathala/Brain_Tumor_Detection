
import tensorflow as tf
import tf2onnx
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_resnet50_model.keras"
OUTPUT_PATH = BASE_DIR / "models" / "brain_tumor_resnet50.onnx"

print("Loading ResNet50 model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

input_signature = [
    tf.TensorSpec(
        shape=(None, 224, 224, 3),
        dtype=tf.float32,
        name="input"
    )
]

@tf.function(input_signature=input_signature)
def model_function(image):
    return model(image, training=False)

print("Converting model to ONNX...")

tf2onnx.convert.from_function(
    model_function,
    input_signature=input_signature,
    opset=13,
    output_path=str(OUTPUT_PATH)
)

print("Conversion completed!")
print("Saved at:", OUTPUT_PATH)
