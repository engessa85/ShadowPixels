
from pathlib import Path
import csv
import hashlib
import random
import string
import zlib

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset_100"
PAYLOAD_FRACTION = 0.50
HEADER_BITS = 96
# Bit positions are numbered from 1 (LSB). Control bits are positions 4 and 3.
# For control 11, the second LSB is written/read before the LSB.
POSITIONS = {0: (1,), 1: (2,), 2: (), 3: (2, 1)}


def load_rgb(path):
    with Image.open(path) as image:
        image.load()
        if image.mode != "RGB" or image.size != (256, 256):
            raise ValueError(f"Expected 256 x 256 RGB: {path}")
        if image.format != "PNG":
            raise ValueError(f"Expected PNG: {path}")
        return np.array(image)


def capacity_bits(pixels):
    blue = pixels[:, :, 2].reshape(-1)
    return sum(len(POSITIONS[(int(value) >> 2) & 3]) for value in blue)


def make_message(filename, length):
    # Unique, reproducible printable text for each source image.
    # ASCII characters are also valid single-byte UTF-8 characters.
    seed = int.from_bytes(hashlib.sha256(filename.encode("utf-8")).digest(), "big")
    rng = random.Random(seed)
    alphabet = string.ascii_letters + string.digits + " .,!?"
    return "".join(rng.choice(alphabet) for _ in range(length)).encode("utf-8")


def embed(cover, message):
    if not message:
        raise ValueError("Message must not be empty.")
    header = (b"SHPX" + len(message).to_bytes(4, "big")
              + zlib.crc32(message).to_bytes(4, "big"))
    bits = "".join(format(byte, "08b") for byte in header + message)
    if len(bits) > capacity_bits(cover):
        raise ValueError("Header and message exceed capacity.")
    stego = cover.copy()
    bit_index = 0
    for pixel in stego.reshape(-1, 3):
        if bit_index == len(bits):
            break
        blue = int(pixel[2])
        for position in POSITIONS[(blue >> 2) & 3]:
            if bit_index == len(bits):
                break
            shift = position - 1
            blue = (blue & ~(1 << shift)) | (int(bits[bit_index]) << shift)
            bit_index += 1
        pixel[2] = blue
    if bit_index != len(bits):
        raise ValueError("Incomplete embedding.")
    return stego


def bits_to_bytes(bits):
    if len(bits) % 8:
        raise ValueError("Incomplete byte sequence.")
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


def extract(pixels):
    recovered = []
    for pixel in pixels.reshape(-1, 3):
        blue = int(pixel[2])
        for position in POSITIONS[(blue >> 2) & 3]:
            recovered.append(str((blue >> (position - 1)) & 1))
    bits = "".join(recovered)
    if len(bits) < HEADER_BITS:
        raise ValueError("Insufficient capacity for header.")
    header = bits_to_bytes(bits[:HEADER_BITS])
    if header[:4] != b"SHPX":
        raise ValueError("SHPX signature missing.")
    length = int.from_bytes(header[4:8], "big")
    required = HEADER_BITS + 8 * length
    if length == 0 or required > len(bits):
        raise ValueError("Invalid message length.")
    message = bits_to_bytes(bits[HEADER_BITS:required])
    if zlib.crc32(message) != int.from_bytes(header[8:12], "big"):
        raise ValueError("CRC32 verification failed.")
    message.decode("utf-8")
    return message


def main():
    with (DATASET / "split_manifest.csv").open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    expected_counts = {"train": 70, "val": 15, "test": 15}
    counts = {name: 0 for name in expected_counts}
    names = set()
    for record in records:
        name, split = record["filename"], record["split"]
        if split not in counts or Path(name).name != name or not name.endswith(".png"):
            raise ValueError("Invalid split manifest entry.")
        if name in names:
            raise ValueError(f"Repeated source filename: {name}")
        names.add(name)
        counts[split] += 1
    if counts != expected_counts:
        raise ValueError(f"Unexpected split counts: {counts}")
    for split in counts:
        listed = {r["filename"] for r in records if r["split"] == split}
        actual = {p.name for p in (DATASET / split / "cover").glob("*.png")}
        if actual != listed:
            raise ValueError(f"Cover files disagree with manifest: {split}")
        existing = {p.name for p in (DATASET / split / "stego").glob("*.png")}
        if not existing.issubset(listed):
            raise ValueError(f"Unexpected stego files in {split}")

    # Check all inputs before writing any new stego images.
    hashes = set()
    for record in records:
        cover = load_rgb(DATASET / record["split"] / "cover" / record["filename"])
        digest = hashlib.sha256(cover.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError("Duplicate cover pixels found; inspect dataset before continuing.")
        hashes.add(digest)

    report = []
    for index, record in enumerate(records, 1):
        name, split = record["filename"], record["split"]
        cover = load_rgb(DATASET / split / "cover" / name)
        capacity = capacity_bits(cover)
        message_length = (int(capacity * PAYLOAD_FRACTION) - HEADER_BITS) // 8
        if message_length < 1:
            raise ValueError(f"Insufficient capacity: {name}")
        message = make_message(name, message_length)
        expected = embed(cover, message)
        output = DATASET / split / "stego" / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            Image.fromarray(expected).save(output, format="PNG")
        saved = load_rgb(output)
        # Existing outputs are reused only when their pixels match exactly.
        if not np.array_equal(saved, expected):
            raise ValueError(f"Existing/saved stego differs from expected: {output}")
        if extract(saved) != message:
            raise ValueError(f"Recovered bytes differ: {name}")
        if not np.array_equal(cover[:, :, :2], saved[:, :, :2]):
            raise ValueError(f"Red or green changed: {name}")
        if not np.array_equal(cover[:, :, 2] >> 2, saved[:, :, 2] >> 2):
            raise ValueError(f"Blue bits 8 to 3 changed: {name}")
        difference = saved.astype(np.int16) - cover.astype(np.int16)
        max_change = int(np.abs(difference[:, :, 2]).max())
        if max_change > 3:
            raise ValueError(f"Blue change exceeds 3: {name}")
        changed = int(np.count_nonzero(np.any(difference != 0, axis=2)))
        used_bits = HEADER_BITS + 8 * len(message)
        report.append({
            "filename": name, "split": split,
            "capacity_bits": capacity, "message_bytes": len(message),
            "embedded_bits_including_header": used_bits,
            "capacity_used_percent": round(100 * used_bits / capacity, 4),
            "changed_pixels": changed, "max_blue_change": max_change,
            "crc32_pass": True, "bytes_match": True,
        })
        print(f"[{index:03d}/100] {split}/{name}: {len(message)} bytes; CRC and bytes PASS")

    report_path = DATASET / "embedding_report.csv"
    temporary = report_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    temporary.replace(report_path)
    print("\nPASS: 100 stego images saved, reopened, and verified.")
    print("train: 70 cover + 70 stego")
    print("val:   15 cover + 15 stego")
    print("test:  15 cover + 15 stego")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
