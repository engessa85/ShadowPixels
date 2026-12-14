from pathlib import Path
import random
import shutil
import csv

base_folder = Path(__file__).resolve().parent
input_folder = base_folder / "covers_256"
output_folder = base_folder / "dataset_100"

image_files = sorted(input_folder.glob("*.png"))

if len(image_files) != 100:
    raise SystemExit(
        f"Expected 100 cover images, but found {len(image_files)}."
    )

# Prevent mixing a new split with an existing dataset.
if output_folder.exists():
    raise SystemExit(
        "dataset_100 already exists. Keep it unchanged. "
        "If this is a completed split, do not run this step again."
    )

# Shuffle reproducibly without changing the original cover folder.
random.Random(42).shuffle(image_files)

splits = {
    "train": image_files[:70],
    "val": image_files[70:85],
    "test": image_files[85:],
}

# Check that no filename appears in more than one set.
all_names = [
    path.name
    for files in splits.values()
    for path in files
]

if len(all_names) != len(set(all_names)):
    raise RuntimeError("Duplicate filenames found across splits.")

output_folder.mkdir()

with (output_folder / "split_manifest.csv").open(
    "w", newline="", encoding="utf-8"
) as manifest:
    writer = csv.writer(manifest)
    writer.writerow(["filename", "split"])

    for split_name, files in splits.items():
        cover_folder = output_folder / split_name / "cover"
        stego_folder = output_folder / split_name / "stego"

        cover_folder.mkdir(parents=True)
        stego_folder.mkdir(parents=True)

        for image_path in files:
            destination = cover_folder / image_path.name
            shutil.copy2(image_path, destination)
            writer.writerow([image_path.name, split_name])

        print(f"{split_name}: {len(files)} cover images")

print("PASS: 100 covers assigned to separate sets.")
print("Stego folders are empty and ready for embedding.")
print("Saved split record: dataset_100/split_manifest.csv")