
import tensorflow as tf
from pathlib import Path

# =====================================
# CONFIGURATION
# =====================================

DATASET_DIR = Path("dataset")

TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Testing"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

AUTOTUNE = tf.data.AUTOTUNE

# =====================================
# CHECK DATASET FOLDERS
# =====================================

if not TRAIN_DIR.exists() or not TEST_DIR.exists():
    raise FileNotFoundError(
        "Training or Testing folder not found!"
    )

# =====================================
# LOAD TRAINING DATA
# =====================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    shuffle=True
)

# =====================================
# LOAD VALIDATION DATA
# =====================================

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    shuffle=False
)

# =====================================
# LOAD TESTING DATA
# =====================================

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

# =====================================
# CLASS INFORMATION
# =====================================

class_names = train_dataset.class_names

print("\n========== DATA PREPROCESSING ==========")

print("Classes:", class_names)
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)

# =====================================
# PERFORMANCE OPTIMIZATION
# =====================================

train_dataset = train_dataset.prefetch(AUTOTUNE)
validation_dataset = validation_dataset.prefetch(AUTOTUNE)
test_dataset = test_dataset.prefetch(AUTOTUNE)

# =====================================
# CHECK IMAGE SHAPES
# =====================================

for images, labels in train_dataset.take(1):
    print("\nImage batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Pixel value range:",
          float(tf.reduce_min(images)),
          "to",
          float(tf.reduce_max(images)))

print("\nTraining dataset prepared!")
print("Validation dataset prepared!")
print("Testing dataset prepared!")

print("\n========================================")
