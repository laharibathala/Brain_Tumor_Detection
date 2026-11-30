
from pathlib import Path
from PIL import Image

DATASET_DIR = Path("dataset")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total = 0
corrupted = 0
sizes = {}

for image_path in DATASET_DIR.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in extensions:
        total += 1

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                size = img.size
                sizes[size] = sizes.get(size, 0) + 1

        except Exception as e:
            corrupted += 1
            print("Problem image:", image_path)

print("\n========== IMAGE QUALITY REPORT ==========")
print("Total images:", total)
print("Valid images:", total - corrupted)
print("Corrupted images:", corrupted)

print("\nImage dimensions:")
for size, count in sorted(sizes.items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"{size}: {count} images")

print("==========================================")
