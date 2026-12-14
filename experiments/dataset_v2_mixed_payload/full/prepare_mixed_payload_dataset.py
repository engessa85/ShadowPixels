"""Prepare and verify the ShadowPixels V2 dataset. This script does not train a model."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
from zipfile import ZipFile

import numpy as np
from PIL import Image

from core.dataset_preparation import prepare_cover
from core.image_quality import measure
from core.steganography import HEADER_BITS, capacity_bits, embed, extract, load_rgb, max_bytes, png_bytes


ROOT = Path(__file__).resolve().parent
V1 = ROOT / "evidence" / "dataset_100"
DATASET = ROOT / "dataset_v2_mixed_payload"
EVIDENCE = ROOT / "experiments" / "dataset_v2_mixed_payload"
URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
SEED = 42
SPLITS = ("train", "val", "test")
CONDITIONS = (
    ("008_bytes", 8, False), ("041_bytes", 41, False), ("100_bytes", 100, False),
    *((f"{percent:03d}_percent", percent, True) for percent in (1, 5, 10, 25, 50, 75, 100)),
)
PATTERNS = {
    "train": (
        "Please bring the {object} to the {place} before {hour}.",
        "Tomorrow we will check the {object} and meet at the {place}.",
        "Keep a note of the {object} until the group returns at {hour}.",
    ),
    "val": (
        "During the workshop, place the {object} near the {place}.",
        "After the lesson, compare the {object} with the record from {hour}.",
        "Our next appointment is at {hour}. Bring the {object}.",
    ),
    "test": (
        "Remember where the {object} was stored after our visit to the {place}.",
        "When the clock reads {hour}, leave the {object} beside the {place}.",
        "Everyone received a copy of the notes on the {object} at {hour}.",
    ),
}
OBJECTS = ("notebook", "blue folder", "map", "camera", "reading list", "spare cable", "toolbox")
PLACES = ("library", "lab", "front desk", "station", "meeting room", "garden gate")
HOURS = ("nine", "ten", "noon", "three", "five")
SHORT = {
    "train": ("Call me.", "All set.", "Go ahead", "No rush.", "Meet me.", "On time."),
    "val": ("I'm out.", "Good job", "Try this", "Keep it.", "Over now"),
    "test": ("I'm home", "See you!", "Go first", "Well met", "Hold on."),
}


def digest(value):
    return sha256(value).hexdigest()


def file_hash(path):
    with path.open("rb") as file:
        from hashlib import file_digest
        return file_digest(file, "sha256").hexdigest()


def retry_file_operation(operation):
    for attempt in range(8):
        try:
            return operation()
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            sleep(0.05 * (attempt + 1))


def atomic_write(path, data, *, keep_existing=False):
    """Publish a complete file. A verified PNG is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", suffix=".tmp", delete=False) as file:
        pending = Path(file.name)
        file.write(data)
    try:
        if keep_existing:
            retry_file_operation(lambda: os.link(pending, path))
        else:
            retry_file_operation(lambda: pending.replace(path))
    finally:
        retry_file_operation(lambda: pending.unlink(missing_ok=True))


def write_json(path, data):
    atomic_write(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue().encode("utf-8"))


@contextmanager
def dataset_lock(folder):
    """The operating system releases the lock if the builder exits unexpectedly."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".build.lock").open("a+b") as file:
        file.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def open_sources(source):
    if source.is_dir():
        files = {p.name: p for p in source.glob("*.png")}
        yield {f"DIV2K_train_HR/{name}": p.read_bytes for name, p in files.items()}
    else:
        with ZipFile(source) as archive:
            members = [name for name in archive.namelist()
                       if Path(name).parent.name == "DIV2K_train_HR" and name.endswith(".png")]
            if len(members) != len(set(members)):
                raise ValueError("Source archive contains duplicate member names.")
            yield {name: (lambda name=name: archive.read(name)) for name in members}


def difference_hash(pixels):
    small = np.asarray(Image.fromarray(pixels).convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits(small[:, 1:] > small[:, :-1])
    return int.from_bytes(bits.tobytes(), "big")


def split_counts(count):
    weights = (70, 15, 15)
    sizes = [count * weight // 100 for weight in weights]
    order = sorted(range(3), key=lambda i: -(count * weights[i] % 100))
    for index in order[:count - sum(sizes)]:
        sizes[index] += 1
    return sizes


def choose_sources(readers, count, pilot, exclusions=()):
    paths = sorted(readers)
    if len({Path(member).stem for member in paths}) != len(paths):
        raise ValueError("A source image ID appears more than once in the source inventory.")
    old_covers = sorted(V1.glob("*/cover/*.png"))
    if len(old_covers) != 100:
        raise ValueError("Expected 100 V1 covers for overlap checking.")
    excluded_ids = {f"DIV2K_{path.stem}" for path in old_covers}
    excluded_ids.update(row["source_id"] for row in exclusions)
    used_raw = {row["source_sha256"] for row in exclusions}
    used_pixels = {row["cover_pixels_sha256"] for row in exclusions}
    near = [(row["source_id"], int(row["prepared_dhash"], 16)) for row in exclusions]
    for path in old_covers:
        image = load_rgb(path)
        used_pixels.add(digest(image.tobytes()))
        near.append((path.name, difference_hash(image)))

    if not pilot:
        random.Random(SEED).shuffle(paths)
    selected, rejected, covers = [], [], {}
    for path in paths:
        name = Path(path).name
        stem = Path(path).stem
        if len(stem) != 4 or not stem.isascii() or not stem.isdigit() or not 1 <= int(stem) <= 800:
            raise ValueError(f"{name} is outside the official DIV2K training IDs 0001–0800.")
        source_id = f"DIV2K_{stem}"
        if source_id in excluded_ids:
            rejected.append({"source_member": path, "reason": "V1 or pilot source ID", "match": source_id})
            continue
        data = readers[path]()
        raw_hash = digest(data)
        if raw_hash in used_raw:
            rejected.append({"source_member": path, "reason": "Duplicate source PNG hash", "match": raw_hash})
            continue
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected an original PNG at {name}.")
            width, height = image.size
        cover = prepare_cover(BytesIO(data))
        cover_hash = digest(cover.tobytes())
        dhash = difference_hash(cover)
        similar = next((other for other, code in near if (code ^ dhash).bit_count() <= 4), "")
        if cover_hash in used_pixels or similar:
            rejected.append({"source_member": path, "reason": "Exact or near-duplicate prepared cover", "match": similar or cover_hash})
            continue
        used_raw.add(raw_hash)
        used_pixels.add(cover_hash)
        near.append((source_id, dhash))
        selected.append({
            "source_id": source_id, "source_filename": name, "source_member": path,
            "source_sha256": raw_hash, "source_width": width, "source_height": height,
            "cover_pixels_sha256": cover_hash, "prepared_dhash": f"{dhash:016x}",
        })
        covers[source_id] = png_bytes(cover)
        if len(selected) % 25 == 0:
            print(f"Source screening: {len(selected)}/{count} distinct covers accepted", flush=True)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Found only {len(selected)} eligible sources for a {count}-cover build.")

    random.Random(SEED).shuffle(selected)
    cursor = 0
    for split, size in zip(SPLITS, split_counts(count), strict=True):
        for row in selected[cursor:cursor + size]:
            row["split"] = split
            row["prepared_filename"] = f"{split}/cover/{row['source_id']}_cover.png"
        cursor += size
    return selected, rejected, covers


def message_for(source, condition, size):
    split = source["split"]
    key = f"{SEED}/{split}/{source['source_id']}/{condition}".encode("ascii")
    seed = int.from_bytes(sha256(key).digest()[:8], "big")
    rng = random.Random(seed)
    if size == 8:
        choices = SHORT[split]
        index = rng.randrange(len(choices))
        return choices[index][:8].encode("ascii"), f"{split}-short-{index + 1}", f"{seed:016x}"
    templates = PATTERNS[split]
    first = rng.randrange(len(templates))
    text = bytearray()
    while len(text) < size:
        template = templates[first] if not text else rng.choice(templates)
        sentence = template.format(object=rng.choice(OBJECTS), place=rng.choice(PLACES), hour=rng.choice(HOURS))
        text.extend((sentence + " ").encode("ascii"))
    return bytes(text[:size]), f"{split}-{first + 1}", f"{seed:016x}"


def check_stego(cover, image, message):
    quality = measure(cover, image)
    channels = (
        quality["red_unchanged"] and quality["green_unchanged"]
        and quality["blue_upper_bits_unchanged"] and quality["max_blue_change"] <= 3
    )
    try:
        recovery = extract(image)
    except ValueError as error:
        return quality, "failed", "failed" if "CRC32" in str(error) else "not_reached", channels, str(error)
    matches = recovery == message
    return quality, ("passed" if matches else "failed"), "passed", channels, (
        "" if matches and channels else "Recovered bytes or channel checks differ."
    )


def build_cover(dataset, source):
    start = perf_counter()
    cover_path = dataset / source["prepared_filename"]
    cover = load_rgb(cover_path)
    if digest(cover.tobytes()) != source["cover_pixels_sha256"]:
        raise ValueError(f"Prepared cover integrity check failed for {cover_path}.")
    slots, maximum = capacity_bits(cover), max_bytes(cover)
    common = {"source_id": source["source_id"], "source_filename": source["source_filename"],
              "split": source["split"], "width": 256, "height": 256, "mode": "RGB",
              "embedding_slots": slots, "max_text_capacity_bytes": maximum}
    cover_row = {
        **common, "actual_class": "Cover", "payload_condition": "original", "requested_message_bytes": 0,
        "message_bytes": 0, "text_capacity_percent": 0.0, "slot_occupancy_percent": 0.0,
        "pattern_id": "", "message_seed_hex": "", "message_sha256": "",
        "psnr_db": "inf", "ssim": 1.0, "mse": 0.0, "changed_pixels": 0, "max_blue_change": 0,
        "red_unchanged": "", "green_unchanged": "", "blue_upper_bits_unchanged": "",
        "message_recovery": "not_applicable", "crc32": "not_applicable", "channel_verification": "not_applicable",
        "status": "valid", "reason": "", "image_path": source["prepared_filename"],
        "png_sha256": file_hash(cover_path), "processing_seconds": 0.0,
    }
    rows = [cover_row]
    state = dataset / ".state" / f"{source['source_id']}.json"
    previous = read_json(state) if state.exists() else []
    if previous and previous[0]["png_sha256"] != cover_row["png_sha256"]:
        raise ValueError(f"Verified cover PNG changed: {cover_path}")
    verified = {row["payload_condition"]: row for row in previous[1:]}
    for label, amount, percentage in CONDITIONS:
        stepped = perf_counter()
        size = maximum * amount // 100 if percentage else amount
        row = {**cover_row, "actual_class": "Stego", "payload_condition": label, "requested_message_bytes": size}
        relative = f"{source['split']}/stego/{source['source_id']}_{label}.png"
        path = dataset / relative
        old = verified.get(label)
        if old and old["status"] == "valid":
            if not path.is_file() or file_hash(path) != old["png_sha256"]:
                raise ValueError(f"Verified PNG is missing or changed: {path}")
            rows.append(old)
            continue
        if not 1 <= size <= maximum:
            for name in ("psnr_db", "ssim", "mse", "changed_pixels", "max_blue_change"):
                row[name] = ""
            row.update(status="skipped", reason=f"Requested {size} bytes for capacity {maximum}; an empty payload is invalid.",
                       image_path="", png_sha256="")
        else:
            message, pattern, seed = message_for(source, label, size)
            row.update(
                message_bytes=size, text_capacity_percent=100 * size / maximum,
                slot_occupancy_percent=100 * (HEADER_BITS + size * 8) / slots,
                pattern_id=pattern, message_seed_hex=seed, message_sha256=digest(message),
                image_path="", png_sha256="",
            )
            if path.exists():
                artifact = path.read_bytes()
                saved = load_rgb(path)
                png_matches = np.array_equal(saved, embed(cover, message))
            else:
                result = embed(cover, message)
                artifact = png_bytes(result)
                scratch = dataset / ".state" / f"{source['source_id']}.verify.png"
                atomic_write(scratch, artifact)
                try:
                    saved = load_rgb(scratch)
                finally:
                    retry_file_operation(lambda: scratch.unlink(missing_ok=True))
                png_matches = np.array_equal(saved, result)
            quality, recovery, crc, channels, error = check_stego(cover, saved, message)
            if not np.isfinite(quality["psnr_db"]):
                quality["psnr_db"] = "inf"
            if not png_matches:
                error = "Saved PNG does not match the expected embedded pixels."
            row.update(**quality, message_recovery=recovery, crc32=crc,
                       channel_verification="passed" if channels else "failed",
                       status="failed" if error else "valid", reason=error)
            if not error:
                if not path.exists():
                    atomic_write(path, artifact, keep_existing=True)
                row.update(image_path=relative, png_sha256=digest(artifact))
        row["processing_seconds"] = perf_counter() - stepped
        rows.append(row)
        write_json(state, rows)
    return rows, perf_counter() - start, sum(row["status"] == "valid" for row in previous[1:])


def audit_dataset(dataset, plan, rows, excluded):
    """Check all published samples against the prepared source and split manifest."""
    by_source = {source["source_id"]: source["split"] for source in plan}
    image_paths = {row["image_path"] for row in rows if row["status"] == "valid"}
    published = {path.relative_to(dataset).as_posix() for split in SPLITS for path in (dataset / split).rglob("*.png")}
    identifiers = [(row["source_id"], row["payload_condition"]) for row in rows]
    pilot_ids = {row["source_id"] for row in excluded}
    old_covers = list(V1.glob("*/cover/*.png"))
    old_ids = {f"DIV2K_{path.stem}" for path in old_covers}
    old_pixels = {digest(load_rgb(path).tobytes()) for path in old_covers}
    prepared = {source["cover_pixels_sha256"] for source in plan}
    originals = {source["source_sha256"] for source in plan}
    pilot_pixels = {source["cover_pixels_sha256"] for source in excluded}
    pilot_originals = {source["source_sha256"] for source in excluded}
    signatures = [int(source["prepared_dhash"], 16) for source in plan]
    near_pairs = sum((signature ^ other).bit_count() <= 4
                     for index, signature in enumerate(signatures) for other in signatures[index + 1:])
    checks = {
        "sources": len(plan),
        "expected_sample_rows": len(plan) * (1 + len(CONDITIONS)),
        "distinct_source_ids": len(by_source),
        "distinct_source_png_hashes": len({source["source_sha256"] for source in plan}),
        "distinct_prepared_pixel_hashes": len({source["cover_pixels_sha256"] for source in plan}),
        "v1_source_id_overlap": sorted(old_ids & by_source.keys()),
        "pilot_source_id_overlap": sorted(pilot_ids & by_source.keys()),
        "v1_prepared_pixel_hash_overlap": sorted(prepared & old_pixels),
        "pilot_prepared_pixel_hash_overlap": sorted(prepared & pilot_pixels),
        "pilot_original_png_hash_overlap": sorted(originals & pilot_originals),
        "near_duplicate_pairs_within_build": near_pairs,
        "cross_split_samples": sum(row["split"] != by_source[row["source_id"]] for row in rows),
        "duplicate_sample_keys": len(rows) - len(set(identifiers)),
        "published_png_inventory_matches_valid_rows": published == image_paths,
    }
    checks["passed"] = (
        len(plan) == len(by_source) == checks["distinct_source_png_hashes"] == checks["distinct_prepared_pixel_hashes"]
        and len(rows) == checks["expected_sample_rows"]
        and not any(checks[key] for key in (
            "v1_source_id_overlap", "pilot_source_id_overlap", "v1_prepared_pixel_hash_overlap",
            "pilot_prepared_pixel_hash_overlap", "pilot_original_png_hash_overlap",
            "near_duplicate_pairs_within_build", "cross_split_samples", "duplicate_sample_keys",
        ))
        and published == image_paths
        and len(image_paths) == sum(row["status"] == "valid" for row in rows)
    )
    return checks


def summarize(rows):
    valid = [row for row in rows if row["status"] == "valid"]
    counts = Counter((row["split"], row["actual_class"]) for row in valid)
    split_rows = [{"split": split, "cover": counts[split, "Cover"], "stego": counts[split, "Stego"],
                   "total": counts[split, "Cover"] + counts[split, "Stego"]} for split in SPLITS]
    payload_rows = []
    quality_rows = []
    for label, _, _ in CONDITIONS:
        attempted = [row for row in rows if row["payload_condition"] == label]
        samples = [row for row in attempted if row["status"] == "valid"]
        statuses = Counter(row["status"] for row in attempted)
        by_split = Counter(row["split"] for row in samples)
        sizes = [row["message_bytes"] for row in samples]
        payload_rows.append({
            "condition": label, "requested": len(attempted), "valid": len(samples),
            "skipped": statuses["skipped"], "failed": statuses["failed"],
            **{split: by_split[split] for split in SPLITS},
            "minimum_message_bytes": min(sizes, default=""), "maximum_message_bytes": max(sizes, default=""),
            "mean_text_capacity_percent": average(samples, "text_capacity_percent"),
            "mean_slot_occupancy_percent": average(samples, "slot_occupancy_percent"),
        })
        quality_rows.append({
            "condition": label, **{f"mean_{metric}": average(samples, metric)
                                   for metric in ("psnr_db", "ssim", "mse", "changed_pixels")},
            "max_blue_change": max((row["max_blue_change"] for row in samples), default=""),
        })
    return valid, split_rows, payload_rows, quality_rows


def average(samples, key):
    return float(np.mean([float(row[key]) for row in samples])) if samples else ""


def write_figures(evidence, splits, payloads, quality):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    cover_counts = [row["cover"] for row in splits]
    ax.bar(SPLITS, cover_counts, label="Unique covers", color="#197C80")
    ax.bar(SPLITS, [row["stego"] for row in splits], bottom=cover_counts, label="Verified stego PNGs", color="#39587F")
    ax.set(title="Dataset and class distribution", xlabel="Source split", ylabel="Images")
    ax.legend(frameon=False)
    fig.savefig(evidence / "split_and_class_distribution.png", dpi=320)
    plt.close(fig)

    labels = [f"{amount}%" if percent else f"{amount} B" for _, amount, percent in CONDITIONS]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.7), layout="constrained")
    bottom = np.zeros(len(labels), dtype=int)
    for split, color in zip(SPLITS, ("#197C80", "#39587F", "#C47728"), strict=True):
        counts = [row[split] for row in payloads]
        ax.bar(x, counts, label=split, color=color, bottom=bottom)
        bottom += counts
    ax.set_xticks(x, labels)
    ax.set(title="Verified samples by payload condition", xlabel="Message size or text capacity", ylabel="Stego images")
    ax.legend(frameon=False)
    fig.savefig(evidence / "payload_distribution.png", dpi=320)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (key, ylabel) in zip(axes.flat, (
        ("mean_psnr_db", "Mean PSNR (dB)"), ("mean_ssim", "Mean SSIM"),
        ("mean_mse", "Mean MSE"), ("mean_changed_pixels", "Mean changed pixels"),
    ), strict=True):
        values = [float(row[key]) if row[key] != "" else np.nan for row in quality]
        ax.plot(range(3), values[:3], "s-", color="#197C80", label="Fixed bytes")
        ax.plot(range(3, len(labels)), values[3:], "o-", color="#39587F", label="Capacity percent")
        ax.set_xticks(x, labels, rotation=35)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Image quality across payload conditions")
    fig.savefig(evidence / "image_quality.png", dpi=320)
    plt.close(fig)


def write_evidence(dataset, evidence, plan, rejected, rows, timing, audit, elapsed, source):
    valid, splits, payloads, quality = summarize(rows)
    stego_attempts = [row for row in rows if row["actual_class"] == "Stego"]
    for name, contents in (
        ("source_manifest.csv", plan), ("dataset_manifest.csv", valid), ("embedding_verification.csv", stego_attempts),
    ):
        write_csv(dataset / name, contents)
        shutil.copy2(dataset / name, evidence / name)
    if rejected:
        write_csv(evidence / "excluded_sources.csv", rejected)
    write_csv(evidence / "dataset_distribution.csv", splits)
    write_csv(evidence / "class_distribution.csv",
              [{"class": label, "images": sum(row["actual_class"] == label for row in valid)} for label in ("Cover", "Stego")])
    write_csv(evidence / "payload_distribution.csv", payloads)
    write_csv(evidence / "image_quality.csv", quality)
    write_csv(evidence / "processing_times.csv", timing)
    write_json(evidence / "leakage_checks.json", audit)
    status = Counter(row["status"] for row in stego_attempts)
    verification = {
        "requested": len(stego_attempts), **{key: status[key] for key in ("valid", "skipped", "failed")},
        **{f"{key}_passed": sum(row[key] == "passed" for row in stego_attempts)
           for key in ("message_recovery", "crc32", "channel_verification")},
    }
    write_json(evidence / "recovery_crc32_summary.json", verification)
    examples = evidence / "examples"
    examples.mkdir(exist_ok=True)
    sample_ids = {next(row["source_id"] for row in plan if row["split"] == split) for split in SPLITS}
    for row in valid:
        if row["source_id"] in sample_ids and row["payload_condition"] in ("original", "041_bytes", "100_percent"):
            path = dataset / row["image_path"]
            shutil.copy2(path, examples / path.name)
    write_figures(evidence, splits, payloads, quality)
    script_copy = evidence / Path(__file__).name
    shutil.copy2(Path(__file__), script_copy)
    summary = {
        "source": str(source), "official_url": URL, "dataset": dataset.relative_to(ROOT).as_posix(),
        "seed": SEED, "source_images": len(plan), "excluded_candidates": len(rejected), "splits": splits,
        "verification": verification, "leakage_passed": audit["passed"],
        "valid_png_bytes": sum((dataset / row["image_path"]).stat().st_size for row in valid),
        "dataset_storage_bytes": sum(path.stat().st_size for path in dataset.rglob("*") if path.is_file()),
        "build_wall_seconds": elapsed,
    }
    return summary


def run(source, mode, workers, inventory=None):
    pilot = mode == "pilot"
    count = 5 if pilot else 500
    evidence = EVIDENCE / mode
    dataset = evidence / "dataset" if pilot else DATASET
    excluded = []
    if not pilot:
        summary_file = EVIDENCE / "pilot" / "build_summary.json"
        if not summary_file.is_file():
            raise ValueError("Run the five-cover pilot before the full build.")
        prior = read_json(summary_file)
        if prior["verification"]["valid"] != 50 or not prior["leakage_passed"]:
            raise ValueError("The pilot must verify all 50 stego PNGs and pass its leakage audit.")
        with (EVIDENCE / "pilot" / "source_manifest.csv").open(newline="", encoding="utf-8") as file:
            excluded = list(csv.DictReader(file))

    bytes_needed = count * 11 * (256 * 256 * 3 + 1024) * 1.35 + 64 * 1024**2
    if shutil.disk_usage(ROOT).free < bytes_needed:
        raise OSError(f"Allow at least {bytes_needed / 1024**3:.2f} GiB free on the project drive.")
    started = perf_counter()
    with dataset_lock(dataset):
        evidence.mkdir(parents=True, exist_ok=True)
        inventory_record = dataset / ".state" / "source_inventory.txt"
        frozen_inventory = inventory_record if inventory_record.is_file() else inventory
        with open_sources(source) as readers:
            if frozen_inventory is not None:
                names = frozen_inventory.read_text(encoding="utf-8").splitlines()
                if len(names) != len(set(names)) or not set(names) <= readers.keys():
                    raise ValueError("The inventory has duplicate entries or unavailable source images.")
                if inventory is not None and inventory.read_text(encoding="utf-8").splitlines() != names:
                    raise ValueError("The supplied inventory does not match this build's frozen inventory.")
                readers = {name: readers[name] for name in names}
            inventory_bytes = ("\n".join(sorted(readers)) + "\n").encode("utf-8")
            plan, rejected, pngs = choose_sources(readers, count, pilot, excluded)
        build_plan = dataset / ".state" / "plan.json"
        recipe = {"seed": SEED, "conditions": [list(item) for item in CONDITIONS],
                  "patterns": {split: list(PATTERNS[split]) for split in SPLITS},
                  "short_patterns": {split: list(SHORT[split]) for split in SPLITS},
                  "words": [list(OBJECTS), list(PLACES), list(HOURS)], "sources": plan}
        if build_plan.exists() and read_json(build_plan) != recipe:
            raise ValueError("This directory contains a different source split or message recipe.")
        if not build_plan.exists():
            write_json(build_plan, recipe)
        if not inventory_record.exists():
            atomic_write(inventory_record, inventory_bytes, keep_existing=True)
        for row in plan:
            path = dataset / row["prepared_filename"]
            if not path.exists():
                atomic_write(path, pngs[row["source_id"]], keep_existing=True)
        del pngs
        preparation_seconds = perf_counter() - started
        results = {}
        timing = []
        completed = evidence / "build_summary.json"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(build_cover, dataset, row): row for row in plan}
            for index, job in enumerate(as_completed(jobs), 1):
                source_row = jobs[job]
                samples, elapsed, reused = job.result()
                source_id = source_row["source_id"]
                results[source_id] = samples
                timing.append({"source_id": source_id, "split": source_row["split"],
                               "worker_wall_seconds": elapsed, "verified_stego_reused": reused})
                if index <= 5 or index % 10 == 0 or index == count:
                    print(f"{mode}: {index}/{count} source images processed ({source_id})", flush=True)
        rows = [row for source_row in plan for row in results[source_row["source_id"]]]
        audit = audit_dataset(dataset, plan, rows, excluded)
        if not audit["passed"]:
            write_json(evidence / "leakage_checks.json", audit)
            raise ValueError("Dataset inventory or leakage verification failed.")
        if not (evidence / "source_inventory.txt").exists():
            shutil.copy2(inventory_record, evidence / "source_inventory.txt")
        if completed.exists():
            saved = read_json(completed)
            if ((evidence / "build_settings.json").is_file() and saved["verification"]["failed"] == 0 and all(
                row["status"] == "valid" or row["status"] == "skipped" for row in rows
            )):
                print(f"Verified the existing build. Evidence is in {evidence}", flush=True)
                return
        timing.sort(key=lambda row: row["source_id"])
        summary = write_evidence(dataset, evidence, plan, rejected, rows, timing, audit, perf_counter() - started, source)
        settings = {k: v for k, v in recipe.items() if k != "sources"}
        settings.update(
            v1_checkpoint="residual_bn090_best.keras", v1_source_reference=V1.relative_to(ROOT).as_posix(),
            source_screening_and_cover_preparation_seconds=preparation_seconds,
            source_preparation="256 x 256 RGB; centered fit with Lanczos; saved as PNG before embedding",
            split_percentages=[70, 15, 15], duplicate_dhash_hamming_limit=4,
            seed_derivation="First eight bytes of SHA-256 of seed/split/source_id/condition",
            header_bits=HEADER_BITS, worker_processes=workers,
        )
        write_json(evidence / "build_settings.json", settings)
        write_json(completed, summary)
        print(json.dumps(summary, indent=2), flush=True)
        if summary["verification"]["failed"]:
            raise ValueError("Some stego images failed verification. See embedding_verification.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--source", required=True, type=Path, help="Official HR ZIP or an extracted DIV2K_train_HR folder.")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--inventory", type=Path, help="Use a saved source inventory to reproduce a previous build.")
    args = parser.parse_args()
    if not args.source.exists():
        parser.error("The ZIP or source directory does not exist.")
    if args.workers < 1:
        parser.error("--workers must be at least one.")
    run(args.source.resolve(), args.mode, args.workers, args.inventory)


if __name__ == "__main__":
    main()
