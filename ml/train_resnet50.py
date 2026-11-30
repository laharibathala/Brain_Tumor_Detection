
import tensorflow as tf
import pandas as pd

from pathlib import Path
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)
from tensorflow.keras.models import Model

# =====================================
# CONFIGURATION
# =====================================

TRAIN_DIR = Path("dataset/Training")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8
SEED = 42

AUTOTUNE = tf.data.AUTOTUNE

# =====================================
# LOAD DATASET
# =====================================

print("\nLoading MRI dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    shuffle=True
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    shuffle=False
)

print("Classes:", train_dataset.class_names)

# =====================================
# RESNET50 PREPROCESSING
# =====================================

def prepare_image(image, label):
    image = preprocess_input(image)
    return image, label

train_dataset = train_dataset.map(
    prepare_image,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

validation_dataset = validation_dataset.map(
    prepare_image,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# =====================================
# LOAD PRETRAINED RESNET50
# =====================================

print("\nLoading pretrained ResNet50...")

base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =====================================
# BUILD CLASSIFICATION MODEL
# =====================================

inputs = Input(shape=(224, 224, 3))

features = base_model(inputs, training=False)

features = GlobalAveragePooling2D()(features)

features = Dense(
    256,
    activation="relu"
)(features)

features = Dropout(0.5)(features)

outputs = Dense(
    1,
    activation="sigmoid"
)(features)

model = Model(
    inputs=inputs,
    outputs=outputs
)

# =====================================
# COMPILE MODEL
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\n========== RESNET50 MODEL SUMMARY ==========")
model.summary()

# =====================================
# CALLBACKS
# =====================================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            MODEL_DIR / "best_resnet50_model.keras"
        ),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]

# =====================================
# TRAIN RESNET50
# =====================================

print("\n========== RESNET50 TRAINING STARTED ==========")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =====================================
# SAVE MODEL
# =====================================

model.save(
    MODEL_DIR / "final_resnet50_model.keras"
)

# =====================================
# SAVE TRAINING HISTORY
# =====================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    OUTPUT_DIR / "resnet50_training_history.csv",
    index=False
)

print("\nResNet50 training completed!")

print("Best model: models/best_resnet50_model.keras")
print("Final model: models/final_resnet50_model.keras")
print("History: outputs/resnet50_training_history.csv")

print("\n==============================================")
