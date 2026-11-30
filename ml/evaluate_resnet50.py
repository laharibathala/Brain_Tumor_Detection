
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.applications.resnet50 import preprocess_input

print("Loading ResNet50 model...")

model = tf.keras.models.load_model(
    "models/best_resnet50_model.keras"
)

print("ResNet50 model loaded successfully!")

# Load testing dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/Testing",
    image_size=(224, 224),
    batch_size=16,
    label_mode="binary",
    shuffle=False
)

class_names = test_dataset.class_names

print("Classes:", class_names)

# ResNet50 preprocessing
def prepare_image(image, label):
    image = preprocess_input(image)
    return image, label

test_dataset = test_dataset.map(
    prepare_image,
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

# Actual labels
y_true = np.concatenate([
    labels.numpy().ravel()
    for images, labels in test_dataset
])

# Predictions
print("\nPredicting test images...")

y_prob = model.predict(test_dataset)

y_pred = (y_prob >= 0.5).astype(int).ravel()

# Evaluation metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\n========== RESNET50 EVALUATION ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("ResNet50 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig("outputs/resnet50_confusion_matrix.png")
plt.show()

# Save metrics
results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

results.to_csv(
    "outputs/resnet50_metrics.csv",
    index=False
)

print("\nResNet50 evaluation completed!")
print("Saved results in outputs folder.")
