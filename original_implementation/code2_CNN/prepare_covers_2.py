from pathlib import Path
from PIL import Image, ImageOps

base_folder = Path(__file__).resolve().parent
input_folder = base_folder / "images-100" / "DIV2K_valid_HR"
output_folder = base_folder / "covers_256"

if not input_folder.is_dir():
    raise SystemExit(f"Folder not found: {input_folder}")

image_files = sorted(input_folder.glob("*.png"))

if len(image_files) != 100:
    raise SystemExit(
        f"Expected 100 PNG images, but found {len(image_files)}."
    )

output_folder.mkdir(parents=True, exist_ok=True)

prepared_count = 0

for image_path in image_files:
    with Image.open(image_path) as image:
        image = image.convert("RGB")

        # Keep proportions, then crop the center to 256 × 256.
        prepared = ImageOps.fit(
            image,
            (256, 256),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )

        output_path = output_folder / image_path.name
        prepared.save(output_path, format="PNG")

    # Reopen the saved file and check it.
    with Image.open(output_path) as saved:
        saved.load()

        if saved.size != (256, 256) or saved.mode != "RGB":
            raise RuntimeError(f"Verification failed: {output_path.name}")

    prepared_count += 1

print(f"Prepared and verified: {prepared_count} images")
print("Image size: 256 x 256")
print("Color mode: RGB")
print("Format: PNG")
print(f"Output folder: {output_folder}")
print("Original images unchanged.")