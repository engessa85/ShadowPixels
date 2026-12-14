"""Evaluate the saved CNN at nine payload sizes on the original test covers."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.cnn_detection import MODEL, load_model, predict
from core.dataset_preparation import make_message
from core.evidence_manager import new_experiment
from core.image_quality import measure
from core.performance import TEXT
from core.steganography import HEADER_BITS, capacity_bits, embed, extract, load_rgb, max_bytes, png_bytes


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "evidence" / "dataset_100"
CNN_EVIDENCE = ROOT / "evidence" / "cnn"
EXPERIMENTS = ROOT / "experiments"
REGRESSION = EXPERIMENTS / "20261204T205348Z_1ca9432a"
LOCAL_TX = EXPERIMENTS / "20261204T212635Z_a8dda24b"
PERCENTAGES = (1, 5, 10, 25, 50, 75, 100)
PAYLOADS = [("8 B", "Fixed bytes", 8), ("100 B", "Fixed bytes", 100)] + [
    (f"{percent}%", "Capacity percent", percent) for percent in PERCENTAGES
]
THRESHOLD = 0.5
INPUT_SHAPE = (256, 256, 3)
TARGET = "0818.png"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def training_conditions():
    report = read_csv(DATASET / "embedding_report.csv")
    splits = {}
    for name in ("train", "val", "test"):
        rows = [row for row in report if row["split"] == name]
        counts = {label: len(list((DATASET / name / label).glob("*.png"))) for label in ("cover", "stego")}
        sizes = [int(row["message_bytes"]) for row in rows]
        percentages = [float(row["capacity_used_percent"]) for row in rows]
        follows_half_slot_rule = all(
            int(row["message_bytes"]) == (int(row["capacity_bits"]) // 2 - HEADER_BITS) // 8
            for row in rows
        )
        if not rows or set(counts.values()) != {len(rows)} or not follows_half_slot_rule:
            raise ValueError(f"The {name} split differs from the original half-slot dataset.")
        splits[name] = {
            **counts, "total": sum(counts.values()),
            "message_bytes_range": [min(sizes), max(sizes)],
            "slot_usage_percent_range_including_header": [min(percentages), max(percentages)],
        }
    return splits


def verify_saved_regression(checkpoint_hash):
    """Recheck all saved predictions against the source CSV and checkpoint."""
    original = {(row["filename"], int(row["actual"])): row
                for row in read_csv(CNN_EVIDENCE / "test_predictions.csv")}
    historical = json.loads((CNN_EVIDENCE / "test_metrics.json").read_text(encoding="utf-8"))
    regression = json.loads((REGRESSION / "cnn_regression_metrics.json").read_text(encoding="utf-8"))
    comparison = read_csv(REGRESSION / "cnn_regression_predictions.csv")
    classes = ("Cover", "Stego")
    actual_keys = {(path.name, label) for label, name in enumerate(classes)
                   for path in (DATASET / "test" / name.lower()).glob("*.png")}
    observed_keys = set()
    matrix = [[0, 0], [0, 0]]
    differences = []
    for row in comparison:
        actual = classes.index(row["dataset_class"])
        key = (row["image_id"], actual)
        prior = original[key]
        score = float(row["current_stego_score"])
        predicted = int(score >= THRESHOLD)
        if (int(prior["predicted"]) != predicted or row["current_prediction"] != classes[predicted]
                or float(row["original_stego_score"]) != float(prior["stego_score"])
                or not np.isclose(float(row["current_cover_score"]), 1 - score, rtol=0, atol=1e-12)
                or row["prediction_matches"] != "True"):
            raise ValueError(f"Saved regression prediction mismatch for {key}.")
        observed_keys.add(key)
        matrix[actual][predicted] += 1
        differences.append(abs(score - float(prior["stego_score"])))
    (tn, fp), (fn, tp) = matrix
    metrics = {
        "accuracy": (tn + tp) / len(comparison), "precision": tp / (tp + fp),
        "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
        "confusion_matrix": matrix,
    }
    if (len(comparison) != 30 or observed_keys != actual_keys or actual_keys != original.keys()
            or regression["test_images"] != 30 or regression["prediction_matches"] != 30
            or regression["checkpoint_sha256"] != checkpoint_hash
            or historical["model"] != MODEL.name or regression["model"] != MODEL.name
            or historical["threshold"] != THRESHOLD or regression["threshold"] != THRESHOLD
            or any(historical[key] != value for key, value in metrics.items())
            or regression["current_metrics"] != metrics
            or regression["max_absolute_stego_score_difference"] != max(differences)):
        raise ValueError("Saved regression evidence does not match the original test and checkpoint.")
    return {
        "reference": REGRESSION.relative_to(ROOT).as_posix(), "prediction_matches": len(comparison),
        "max_absolute_stego_score_difference": max(differences), **metrics,
    }


def channel_checks(quality):
    return (
        quality["red_unchanged"] and quality["green_unchanged"]
        and quality["blue_upper_bits_unchanged"] and quality["max_blue_change"] <= 3
    )


def verify_recovery(pixels, message):
    try:
        recovered = extract(pixels)
    except ValueError as error:
        crc = "Failed" if str(error) == "CRC32 verification failed" else "Not reached"
        return crc, "Failed"
    return "Passed", "Passed" if recovered == message else "Failed"


def score_batch(model, images):
    batch = np.stack(images).astype(np.float32)
    if batch.shape[1:] != INPUT_SHAPE:
        raise ValueError("The CNN requires 256 × 256 RGB images.")
    scores = model(batch, training=False).numpy()
    if scores.shape != (len(images), 1) or not np.all(np.isfinite(scores)) or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Expected one finite Stego sigmoid score per image.")
    return scores[:, 0]


def result_row(path, maximum, condition, group, size, score, quality, checks, image_file):
    actual = "Stego" if size else "Cover"
    predicted = "Stego" if score >= THRESHOLD else "Cover"
    return {
        "image_id": path.name, "condition": condition, "condition_type": group, "actual_class": actual,
        "width_px": INPUT_SHAPE[1], "height_px": INPUT_SHAPE[0], "channels": INPUT_SHAPE[2],
        "max_text_capacity_bytes": maximum, "message_bytes": size,
        "actual_payload_percent": 100 * size / maximum,
        "cover_score": 1 - score, "stego_score": score, "predicted_class": predicted,
        "classification": "Correct" if predicted == actual else "Incorrect",
        **quality, **checks, "png_path": image_file,
    }


def evaluate_cover(model, path, output):
    cover = load_rgb(path)
    maximum = max_bytes(cover)
    if cover.shape != INPUT_SHAPE or maximum < 100:
        raise ValueError(f"{path.name} cannot support all requested conditions.")
    scores = []
    images = [cover]
    cover_file = path.relative_to(ROOT).as_posix()
    if path.name == TARGET:
        copyfile(path, output / "0818_original_cover.png")
    not_applicable = {"crc32_status": "Not applicable", "message_recovery_status": "Not applicable",
                      "channel_verification_status": "Not applicable", "png_roundtrip_status": "Not applicable"}
    scores.append(("Original cover", "Cover", 0, measure(cover, cover), not_applicable, cover_file))
    for condition, group, amount in PAYLOADS:
        size = amount if group == "Fixed bytes" else maximum * amount // 100
        suffix = f"{amount:03d}_bytes" if group == "Fixed bytes" else f"{amount:03d}_percent"
        save_path = output / "stego_png" / path.stem / f"{suffix}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        message = (TEXT * (size // len(TEXT) + 1))[:size]
        generated = embed(cover, message)
        save_path.write_bytes(png_bytes(generated))
        saved = load_rgb(save_path)
        crc, recovery = verify_recovery(saved, message)
        quality = measure(cover, saved)
        checks = {
            "crc32_status": crc, "message_recovery_status": recovery,
            "channel_verification_status": "Passed" if channel_checks(quality) else "Failed",
            "png_roundtrip_status": "Passed" if np.array_equal(saved, generated) else "Failed",
        }
        images.append(saved)
        scores.append((condition, group, size, quality, checks, save_path.relative_to(ROOT).as_posix()))
    batch_scores = score_batch(model, images)
    if path.name == TARGET:
        standard_score = predict(model, cover)["stego_score"]
        if abs(standard_score - float(batch_scores[0])) > 1e-6:
            raise ValueError("Batch and app inference disagree on the original 0818.png cover.")
    return [result_row(path, maximum, condition, group, size, float(score), quality, checks, file)
            for (condition, group, size, quality, checks, file), score in zip(scores, batch_scores, strict=True)]


def summarize(rows):
    original = [row for row in rows if row["actual_class"] == "Cover"]
    false_positives = sum(row["predicted_class"] == "Stego" for row in original)
    cover_fpr = false_positives / len(original)
    cover_scores = {row["image_id"]: row["stego_score"] for row in original}
    summary = []
    for condition, group, _ in PAYLOADS:
        cases = [row for row in rows if row["condition"] == condition]
        detected = sum(row["predicted_class"] == "Stego" for row in cases)
        recall = detected / len(cases)
        scores = [row["stego_score"] for row in cases]
        summary.append({
            "condition": condition, "condition_type": group, "stego_images": len(cases),
            "detected": detected, "missed": len(cases) - detected, "stego_recall": recall,
            "mean_stego_score": float(np.mean(scores)), "min_stego_score": min(scores), "max_stego_score": max(scores),
            "balanced_accuracy": (recall + 1 - cover_fpr) / 2,
            "new_threshold_crossings": sum(row["stego_score"] >= THRESHOLD > cover_scores[row["image_id"]] for row in cases),
            "mean_psnr_db": float(np.mean([row["psnr_db"] for row in cases])),
            "mean_changed_pixels": float(np.mean([row["changed_pixels"] for row in cases])),
        })
    negative_reference = {
        "cover_images": len(original), "false_positives": false_positives,
        "true_negatives": len(original) - false_positives, "false_positive_rate": cover_fpr,
    }
    return summary, negative_reference


def compare_0818_references(model, cover_path, output):
    cover = load_rgb(cover_path)
    maximum = max_bytes(cover)
    archived = DATASET / "test" / "stego" / TARGET
    archived_size = (capacity_bits(cover) // 2 - HEADER_BITS) // 8
    images = [("Original cover", cover_path, 0, "Not applicable", "Not applicable")]
    original_message = make_message(TARGET, archived_size)
    crc, recovery = verify_recovery(load_rgb(archived), original_message)
    images.append(("Original test stego", archived, archived_size, crc, recovery))
    historical_cover = LOCAL_TX / "cover.png"
    historical_stego = LOCAL_TX / "stego.png"
    if historical_cover.is_file() and historical_stego.is_file() and np.array_equal(load_rgb(historical_cover), cover):
        previous_run = read_csv(LOCAL_TX / "metrics.csv")[0]
        message_length = json.loads((LOCAL_TX / "metadata.json").read_text())["settings"]["message_bytes"]
        recovered = extract(load_rgb(historical_stego))
        if len(recovered) != message_length or previous_run["bytes_match"] != "True":
            raise ValueError("Saved TX evidence does not verify the reported message length and recovery.")
        images.append(("Saved local TX stego", historical_stego, message_length, "Passed", "Passed in saved TX run"))

    references = []
    for label, path, size, crc, recovery in images:
        pixels = load_rgb(path)
        prediction = predict(model, pixels)
        quality = measure(cover, pixels)
        references.append({
            "example": label, "png_path": path.relative_to(ROOT).as_posix(), "message_bytes": size,
            "actual_payload_percent": 100 * size / maximum, "cover_score": prediction["cover_score"],
            "stego_score": prediction["stego_score"], "predicted_class": prediction["label"],
            "crc32_status": crc, "message_recovery_status": recovery,
            "channel_verification_status": "Passed" if channel_checks(quality) else "Failed",
            "changed_pixels": quality["changed_pixels"],
        })
        if size:
            copy_name = "0818_saved_local_tx.png" if path == historical_stego else "0818_original_test_stego.png"
            copyfile(path, output / copy_name)
    return references


def save_plots(rows, summary, references, output):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fixed_color, percent_color = "#006D77", "#31549E"
    cases = [row for row in rows if row["image_id"] == TARGET]
    fig, ax = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
    for group, color, marker in (("Cover", "#333333", "D"), ("Fixed bytes", fixed_color, "s"),
                                 ("Capacity percent", percent_color, "o")):
        points = sorted((row for row in cases if row["condition_type"] == group), key=lambda row: row["message_bytes"])
        x = [row["message_bytes"] for row in points]
        y = [row["stego_score"] for row in points]
        ax.plot(x, y, marker=marker, color=color, linestyle="-" if len(points) > 2 else "none", label=group)
    saved_tx = next((row for row in references if row["example"] == "Saved local TX stego"), None)
    ticks = [0, 8, 100, 1000, cases[0]["max_text_capacity_bytes"]]
    if saved_tx:
        ax.scatter(saved_tx["message_bytes"], saved_tx["stego_score"], color="#9A432A",
                   marker="^", s=46, label="Saved local TX", zorder=4)
        ticks = sorted(set(ticks + [saved_tx["message_bytes"]]))
    ax.set(xlabel="Embedded message (bytes, symlog scale)", ylabel="Stego score (0–1)",
           title="CNN response to payload size in 0818.png", ylim=(-0.025, 1.025))
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    ax.set_xlim(-2, cases[0]["max_text_capacity_bytes"] * 1.3)
    add_threshold(ax)
    finish_plot(fig, ax, output / "0818_payload_vs_stego_score.png")

    metrics = [
        ("mean_stego_score", "Mean Stego score (0–1)", "Mean Stego score by payload", "mean_stego_score.png", 1),
        ("stego_recall", "Stego detection rate (%)", "Stego detection rate by payload", "stego_detection_rate.png", 100),
        ("mean_psnr_db", "Mean PSNR (dB)", "Image quality by payload", "mean_psnr.png", 1),
        ("mean_changed_pixels", "Mean changed pixels", "Changed pixels by payload", "mean_changed_pixels.png", 1),
    ]
    for key, ylabel, title, filename, scale in metrics:
        fig, ax = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
        for group, color, marker in (("Fixed bytes", fixed_color, "s"), ("Capacity percent", percent_color, "o")):
            indices = [i for i, row in enumerate(summary) if row["condition_type"] == group]
            ax.plot(indices, [summary[i][key] * scale for i in indices], marker=marker, color=color, label=group)
        ax.set_xticks(range(len(summary)), [row["condition"] for row in summary])
        ax.set(xlabel="Payload condition", ylabel=ylabel, title=title)
        if key == "mean_stego_score":
            ax.set_ylim(-0.025, 1.025)
            add_threshold(ax)
        if key == "stego_recall":
            ax.set_ylim(0, 105)
        finish_plot(fig, ax, output / filename)


def add_threshold(ax):
    ax.axhline(THRESHOLD, color="#9A432A", linestyle="--", linewidth=1.25, label="CNN threshold (0.5)")


def finish_plot(fig, ax, path):
    ax.grid(axis="y", color="#DDDFE3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=320)
    plt.close(fig)


def write_summary(output, settings, summary, negatives, references, total, failures):
    train = settings["training_splits"]["train"]
    val = settings["training_splits"]["val"]
    test = settings["training_splits"]["test"]
    low, high = train["slot_usage_percent_range_including_header"]
    min_bytes, max_message = train["message_bytes_range"]
    regression = settings["original_cnn_regression"]
    lines = [
        "# CNN payload sensitivity", "",
        f"Checkpoint {MODEL.name}. SHA-256: {settings['checkpoint_sha256']}.",
        "", "## Original training and integration", "",
        f"The notebook used {train['total']} training, {val['total']} validation, and {test['total']} test images "
        "with equal numbers of Cover and Stego. The preparation script center-cropped RGB images to 256 × 256 "
        "with Lanczos resampling. The notebook decoded those PNGs without resizing and passed the original "
        "0–255 values as float32. The blue-channel residual filter is inside the model.",
        "",
        f"Training stego images carried {min_bytes:,}–{max_message:,} bytes because capacities differed. "
        f"The header and message together occupied {low:.4f}%–{high:.4f}% of slots. The generator used one target "
        "fraction of 50%, without a sweep of smaller fractions.",
        "",
        f"All {regression['prediction_matches']}/30 prior classifications match the archived CSV. The largest "
        f"absolute score difference was {regression['max_absolute_stego_score_difference']:.3g} on the 0–1 scale. "
        f"The confusion matrix was {regression['confusion_matrix']} (rows actual, columns predicted, Cover then Stego). "
        "The model uses Cover = 0, Stego = 1, and classifies scores at or above 0.5 as Stego.",
        "", "## Payload experiment", "",
        f"Each condition used the same {negatives['cover_images']} original covers. Percentages use whole-byte "
        "text capacity after reserving the 96-bit header. Each message used the same repeated ASCII text. "
        "Original covers received no header. The CNN scored the saved and reopened PNGs.",
        "",
        f"{total - failures}/{total} generated PNGs passed the pixel round trip, exact recovery, CRC32, and "
        "channel checks. Those checks require unchanged red, green, and blue bits 8 to 3, and a maximum blue-value "
        "change of at most 3.",
        "",
        f"The cover false-positive rate was **{negatives['false_positives']}/{negatives['cover_images']} "
        f"({negatives['false_positive_rate']:.2%})**. Balanced accuracy averages Stego recall and the correct "
        "Cover rate using the same 15 covers for every condition.",
        "",
        "| Condition | Detected | Missed | Stego recall | Mean Stego score | Balanced accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['condition']} | {row['detected']}/{row['stego_images']} | {row['missed']} | "
            f"{row['stego_recall']:.2%} | {row['mean_stego_score']:.4f} | {row['balanced_accuracy']:.2%} |"
        )
    lines += [
        "", "## 0818.png reference PNGs", "",
        "| Example | Bytes | Stego score | Predicted class | CRC32 |",
        "|---|---:|---:|---|---|",
    ]
    for row in references:
        lines.append(
            f"| {row['example']} | {row['message_bytes']:,} | {row['stego_score']:.4%} | "
            f"{row['predicted_class']} | {row['crc32_status']} |"
        )
    fixed = summary[0]
    half = next(row for row in summary if row["condition"] == "50%")
    full = summary[-1]
    lines += [
        "", "## Interpretation", "",
        f"At {fixed['condition']}, {fixed['detected']} of {fixed['stego_images']} stego images were detected, and "
        f"{fixed['new_threshold_crossings']} correctly classified covers crossed the threshold after embedding. "
        f"At 50%, {half['detected']} of {half['stego_images']} stego images were detected. At 100%, "
        f"{full['detected']} of {full['stego_images']} were detected. The measurements show the effect of testing "
        "near the training payload range and at much smaller sizes.",
        "",
        "For the next approved training stage, evaluate a model trained on a mix of very small, medium, and "
        "large payloads. Keep each original cover and all its variants together in one split, and check false "
        "positives on a larger held-out set of covers.",
        "", "## Scope", "",
        "The sweep uses one text pattern, one checkpoint, and 15 covers from the reserved test split. "
        "The 135 generated images share these covers. The archived dataset used filename-seeded random text. "
        "Payload size, message content, and cover image can all affect the scores.",
    ]
    (output / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    checkpoint_hash = sha256(MODEL.read_bytes()).hexdigest()
    if checkpoint_hash != sha256((CNN_EVIDENCE / MODEL.name).read_bytes()).hexdigest():
        raise ValueError("The application checkpoint differs from the original archived checkpoint.")
    regression = verify_saved_regression(checkpoint_hash)
    splits = training_conditions()
    covers = sorted((DATASET / "test" / "cover").glob("*.png"))
    cnn = load_model()
    first = cnn.layers[0]
    if (cnn.input_shape != (None, *INPUT_SHAPE) or cnn.output_shape != (None, 1)
            or first.name != "blue_high_pass" or first.trainable
            or cnn.layers[-1].activation.__name__ != "sigmoid"):
        raise ValueError("Unexpected checkpoint configuration.")
    settings = {
        "model": MODEL.relative_to(ROOT).as_posix(), "checkpoint_sha256": checkpoint_hash,
        "original_cnn_regression": regression, "training_splits": splits,
        "original_target_slot_fraction_including_header": 0.5,
        "header_bits": HEADER_BITS, "class_mapping": {"0": "Cover", "1": "Stego"},
        "classification_threshold": THRESHOLD, "input_shape": INPUT_SHAPE,
        "preprocessing": "Decode lossless RGB PNG; float32 at 0–255; internal blue-channel residual filter; training=False",
        "conditions": {group: [amount for _, kind, amount in PAYLOADS if kind == group]
                       for group in ("Fixed bytes", "Capacity percent")},
        "zero_payload": "Original cover without a header",
        "percentage_rounding": "Floor to whole bytes using capacity after the 96-bit header",
        "message_pattern_ascii": TEXT.decode("ascii"), "test_covers": [path.name for path in covers],
    }
    output = new_experiment(EXPERIMENTS / "cnn_payload_evaluation", "cnn_payload_evaluation", settings)
    print(f"Results folder: {output}", flush=True)
    rows = []
    for index, path in enumerate(covers, start=1):
        rows.extend(evaluate_cover(cnn, path, output))
        print(f"[{index}/{len(covers)}] {path.name}: evaluated cover and nine saved PNGs", flush=True)
    summary, negatives = summarize(rows)
    references = compare_0818_references(cnn, DATASET / "test" / "cover" / TARGET, output)
    write_csv(output / "individual_results.csv", rows)
    write_csv(output / "summary_results.csv", summary)
    write_csv(output / "0818_reference_cases.csv", references)
    write_json(output / "cover_false_positives.json", negatives)
    save_plots(rows, summary, references, output)
    integrity_fields = ("crc32_status", "message_recovery_status", "channel_verification_status", "png_roundtrip_status")
    stego = [row for row in rows if row["actual_class"] == "Stego"]
    failures = sum(any(row[field] != "Passed" for field in integrity_fields) for row in stego)
    write_summary(output, settings, summary, negatives, references, len(stego), failures)
    print(f"{len(stego)} saved stego PNGs checked, {failures} failed an integrity check.", flush=True)
    print(f"False positives: {negatives['false_positives']}/{negatives['cover_images']}", flush=True)
    if failures:
        raise RuntimeError(f"Review {output / 'individual_results.csv'} for embedding verification failures.")


if __name__ == "__main__":
    main()
