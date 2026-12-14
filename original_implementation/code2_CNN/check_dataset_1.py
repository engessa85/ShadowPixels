from pathlib import Path
from PIL import Image

# Locate the images relative to this script.
image_folder = (
    Path(__file__).resolve().parent
    / "images-100"
    / "DIV2K_valid_HR"
)

if not image_folder.is_dir():
    raise SystemExit(f"Folder not found: {image_folder}")

image_files = sorted(image_folder.glob("*.png"))

print(f"PNG images found: {len(image_files)}")

valid_count = 0
failed_files = []
modes = set()
widths = []
heights = []

for image_path in image_files:
    try:
        with Image.open(image_path) as image:
            # Read all pixel data to check that the image opens correctly.
            image.load()

            modes.add(image.mode)
            widths.append(image.width)
            heights.append(image.height)
            valid_count += 1

    except Exception as error:
        failed_files.append(image_path.name)
        print(f"Cannot read {image_path.name}: {error}")

print(f"Readable images: {valid_count}")
print(f"Failed images: {len(failed_files)}")
print(f"Image modes: {', '.join(sorted(modes))}")

if widths:
    print(f"Width range: {min(widths)} to {max(widths)} pixels")
    print(f"Height range: {min(heights)} to {max(heights)} pixels")

if len(image_files) == 100 and valid_count == 100:
    print("PASS: All 100 images are readable.")
else:
    print("CHECK REQUIRED: Expected 100 readable PNG images.")