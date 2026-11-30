
from pathlib import Path

# Main dataset folder
DATASET_DIR = Path("dataset")

# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

print("\n========== DATASET INSPECTION ==========\n")

if not DATASET_DIR.exists():
    print("Dataset folder not found!")
else:
    total_images = 0

    for folder in sorted(DATASET_DIR.rglob("*")):
        if folder.is_dir():
            images = [
                file for file in folder.iterdir()
                if file.is_file()
                and file.suffix.lower() in IMAGE_EXTENSIONS
            ]

            if images:
                print(f"{folder}: {len(images)} images")
                total_images += len(images)

    print("\n========================================")
    print("TOTAL IMAGE COUNT:", total_images)
    print("========================================")
