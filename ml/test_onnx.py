import onnxruntime as ort

model_path = "models/brain_tumor_resnet50.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

print("ONNX model loaded successfully!")
print("Input:", session.get_inputs()[0].name)
print("Output:", session.get_outputs()[0].name)