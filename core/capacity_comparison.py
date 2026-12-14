"""Run and archive comparable capacity experiments using the existing TX/RX engine."""

import json
import operator
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .evidence_manager import new_experiment
from .performance import TEXT, TIMING_METHOD, measure_sample
from .steganography import HEADER_BITS, max_bytes, png_bytes


@dataclass(frozen=True)
class Metric:
    key: str
    title: str
    axis: str
    filename: str
    higher_is_better: bool = False
    reference_unit: str = ""
    supports_log: bool = False

    def reference_label(self, value):
        return f"Reference ({value:.12g}{self.reference_unit})"


METRICS = (
    Metric("psnr_db", "Text (KB) vs. PSNR (dB)", "PSNR (dB)", "psnr", True, " dB"),
    Metric("ssim", "Text (KB) vs. SSIM", "SSIM", "ssim", True),
    Metric("mse", "Text (KB) vs. MSE", "MSE (pixel value²)", "mse", supports_log=True),
    Metric("tx_seconds", "Text (KB) vs. TX Time (s)", "TX Time (s)", "tx_time",
           reference_unit=" s", supports_log=True),
    Metric("rx_seconds", "Text (KB) vs. RX Time (s)", "RX Time (s)", "rx_time",
           reference_unit=" s", supports_log=True),
)
DEFAULT_REFERENCES = {"psnr_db": 40.0, "ssim": 0.95, "tx_seconds": 10.0, "rx_seconds": 10.0}
TEXT_METHOD = "Repeat the fixed ASCII project paragraph and slice it to the requested byte count."
REFERENCE_METHOD = (
    "The original project specifies 40 dB PSNR and 10 s for each processing-time reference. "
    "SSIM 0.95 is a proposed similarity benchmark. MSE is the mean squared difference across "
    "all RGB channel values, and PSNR uses the same MSE and an 8-bit peak value of 255. "
    "The MSE reference is 255² / 10^(PSNR reference / 10)."
)
LIMITATIONS = (
    "The engine requires a nonempty message. SSIM is unavailable if either image dimension "
    "is below three pixels. Identical images have infinite PSNR. Logarithmic figures omit "
    "nonpositive coordinates. Timings are individual measurements on this machine."
)


@dataclass
class Cover:
    filename: str
    name: str
    pixels: np.ndarray


def with_mse_reference(values):
    return {**values, "mse": 255**2 / 10**(values["psnr_db"] / 10)}


def compare(covers, sizes, include_maximum, folder):
    rows, images = [], []
    for index, cover in enumerate(covers, start=1):
        maximum = max_bytes(cover.pixels)
        height, width = cover.pixels.shape[:2]
        image_id = f"image_{index:02d}"
        info = dict(image_id=image_id, image_name=cover.name, filename=cover.filename,
                    width=width, height=height, max_text_bytes=maximum)
        images.append(info)
        (folder / "input_images" / f"{image_id}.png").write_bytes(png_bytes(cover.pixels))
        example_written = False
        for size, request in sorted([(size, "Fixed size") for size in set(sizes)]
                                    + ([(maximum, "Maximum")] if include_maximum else [])):
            row = dict(
                **info, request=request, text_bytes=size, text_kb=size / 1024,
                embedded_text_bytes=None, capacity_usage_pct=None,
                **{metric.key: None for metric in METRICS},
                changed_pixels=None, bytes_match=None, crc32_pass=None, status="Skipped", reason="",
            )
            rows.append(row)
            if size == 0:
                row["reason"] = "The Adaptive LSB engine requires a nonempty message."
            elif size > maximum:
                row["reason"] = f"Requested {size:,} bytes exceeds the {maximum:,}-byte capacity."
            else:
                try:
                    stego = measure_sample(cover.pixels, size, row)
                except (ValueError, OSError) as error:
                    row.update(status="Failed", reason=str(error))
                else:
                    if row["bytes_match"]:
                        row["status"] = "Successful"
                        if not example_written:
                            (folder / "selected_stego_examples" / f"{image_id}_{size}B.png").write_bytes(stego)
                            example_written = True
                    else:
                        row.update(status="Failed", reason="Recovered message differs from the test payload.")
                if row["embedded_text_bytes"] is not None:
                    row["capacity_usage_pct"] = 100 * row["embedded_text_bytes"] / maximum
    return pd.DataFrame(rows), images


def summarize(results):
    counts = results["status"].value_counts()
    attempted = len(results) - counts.get("Skipped", 0)
    recovered = int(results["bytes_match"].eq(True).sum())
    summary = {
        "Images selected": results["image_id"].nunique(),
        "Images tested": results.loc[results["status"] != "Skipped", "image_id"].nunique(),
        "Requested experiments": len(results),
        "Successful experiments": counts.get("Successful", 0),
        "Skipped experiments": counts.get("Skipped", 0),
        "Failed experiments": counts.get("Failed", 0),
        "Message recovery rate (%)": 100 * recovered / attempted if attempted else None,
    }
    for metric in METRICS:
        values = pd.to_numeric(results[metric.key]).dropna()
        label = "Minimum" if metric.higher_is_better else "Maximum"
        summary[f"{label} {metric.axis}"] = (
            (values.min() if metric.higher_is_better else values.max()) if len(values) else None
        )
    return summary


def reference_checks(results, references):
    checks = []
    for metric in METRICS:
        values = pd.to_numeric(results[metric.key]).dropna()
        ref = references[metric.key]
        compare_value = operator.ge if metric.higher_is_better else operator.le
        passing = int(compare_value(values, ref).sum())
        status = "No measurements"
        if len(values):
            status = "Met" if passing == len(values) else "Below target" if metric.higher_is_better else "Above limit"
        checks.append({"Metric": metric.axis, "Reference": metric.reference_label(ref),
                       "Measured": len(values), "Meeting reference": passing, "Result": status})
    return pd.DataFrame(checks)


def load_saved_results(folder):
    """Read archived floating-point fields at their original CSV precision."""
    float_fields = ["text_kb", "capacity_usage_pct", *[metric.key for metric in METRICS]]
    return pd.read_csv(
        folder / "results.csv",
        converters={field: lambda value: float(value) if value else np.nan for field in float_fields},
    )


def save_report_figures(experiment, results, references, log_x):
    """Add a versioned figure set to a saved experiment without rewriting its files."""
    from .capacity_figures import AUTO_VIEW, FULL_VIEW, export_figures

    reports = experiment / "report_figures"
    reports.mkdir(exist_ok=True)
    settings = dict(source_experiment=experiment.name, references=references,
                    saved_at_utc=datetime.now(timezone.utc).isoformat(),
                    export_x_scale="Logarithmic" if log_x else "Linear",
                    export_views=[FULL_VIEW, AUTO_VIEW])
    with TemporaryDirectory(prefix=".capacity-figures-", dir=experiment.parents[2]) as staging:
        folder = new_experiment(staging, "capacity_report_figures", settings)
        export_figures(results, references, log_x, folder)
        destination = reports / folder.name
        folder.rename(destination)
    return destination


def record_experiment(root, covers, sizes, include_maximum, references, show_references, log_x):
    from .capacity_figures import AUTO_VIEW, FULL_VIEW, export_figures

    root = Path(root) / "capacity_comparison"
    root.mkdir(parents=True, exist_ok=True)
    # Publish only complete runs. The temporary directory is removed if any export fails.
    with TemporaryDirectory(prefix=".capacity-", dir=root.parent.parent) as staging:
        folder = new_experiment(staging, "capacity_comparison", {"references": references})
        (folder / "input_images").mkdir()
        (folder / "selected_stego_examples").mkdir()
        (folder / "individual_results").mkdir()
        started = datetime.now(timezone.utc)
        results, images = compare(covers, sizes, include_maximum, folder)
        results.to_csv(folder / "results.csv", index=False)
        pd.DataFrame([summarize(results)]).to_csv(folder / "summary.csv", index=False)
        reference_checks(results, references).to_csv(folder / "reference_checks.csv", index=False)
        for image_id, group in results.groupby("image_id", sort=False):
            group.to_csv(folder / "individual_results" / f"{image_id}.csv", index=False)
        settings = dict(
            experiment_id=folder.name, started_at_utc=started.isoformat(), images=images,
            requested_fixed_bytes=sorted(set(sizes)), include_maximum=include_maximum,
            references=references, reference_lines_visible_in_app_at_run=show_references,
            export_x_scale="Logarithmic" if log_x else "Linear",
            export_y_scale="Linear", export_views=[FULL_VIEW, AUTO_VIEW],
            bytes_per_kb=1024, header_bits=HEADER_BITS, text_generation=TEXT_METHOD,
            synthetic_ascii_text=TEXT.decode("ascii"), timing_method=TIMING_METHOD,
            versions={"python": platform.python_version(), **{
                package: version(package) for package in
                ("numpy", "pandas", "Pillow", "scikit-image", "matplotlib", "plotly", "streamlit")
            }},
            limitations=LIMITATIONS,
        )
        (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        (folder / "README.md").write_text(
            f"# Capacity comparison {folder.name}\n\n"
            f"{started.isoformat()} (UTC)\n\n"
            f"{TIMING_METHOD}\n\n{TEXT_METHOD} 1 KB = 1,024 bytes.\n\n"
            f"{REFERENCE_METHOD}\n\n"
            "The CSV records requested sizes, actual embedded sizes and reasons for skipped or "
            "failed trials. Recovery rate uses all non-skipped trials as its denominator. "
            "Figures show successful trials and leave gaps at skipped or failed sizes. "
            "The white-background figures preserve the references and X scale selected at run time. "
            "Files ending in _auto_zoom show Auto Zoom View. Other figures show Full Reference View. "
            "Input PNGs preserve the decoded RGB pixels. Stego examples use the first successful "
            "synthetic payload for each image. settings.json maps the image IDs to their filenames.\n\n"
            f"{LIMITATIONS}\n",
            encoding="utf-8",
        )
        export_figures(results, references, log_x, folder)
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        with ZipFile(folder / "complete_experiment.zip", "w", ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(folder))
        destination = root / folder.name
        folder.rename(destination)
    return results, destination
