"""Controls and results for the Capacity Testing page."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.capacity_comparison import (
    Cover, DEFAULT_REFERENCES, METRICS, REFERENCE_METHOD, load_saved_results, record_experiment,
    reference_checks, save_report_figures, summarize, with_mse_reference,
)
from core.capacity_figures import AUTO_VIEW, FULL_VIEW, LOG_VIEW, export_suffix, plot_comparison
from core.performance import SIZES, TIMING_METHOD
from core.steganography import max_bytes
from dashboard_ui import PALETTES, heading


MAX_IMAGES = 8
MAX_PIXELS = 2_000_000
REFERENCE_WIDGETS = {
    "psnr_db": ("PSNR reference (dB)", 300.0, 1.0, "%.6f"),
    "ssim": ("SSIM reference", 1.0, 0.01, "%.8f"),
    "tx_seconds": ("TX time reference (s)", None, 0.1, "%.8f"),
    "rx_seconds": ("RX time reference (s)", None, 0.1, "%.8f"),
}


def reset_references():
    st.session_state.cap_show_references = True
    for key, value in DEFAULT_REFERENCES.items():
        st.session_state[f"cap_reference_{key}"] = value


def reset_selection():
    # A new widget key also clears the browser's file uploader state.
    st.session_state.cap_selection_version = st.session_state.get("cap_selection_version", 0) + 1
    for key in ("cap_comparison", "cap_saved_experiment", "cap_filter_image", "cap_filter_status",
                "cap_download_image"):
        st.session_state.pop(key, None)


def reference_settings():
    with st.expander("Reference Settings"):
        show = st.checkbox("Show reference lines", value=True, key="cap_show_references")
        values = {}
        for column, (key, (label, limit, step, fmt)) in zip(st.columns(4), REFERENCE_WIDGETS.items()):
            values[key] = column.number_input(
                label, min_value=-1.0 if key == "ssim" else 0.0, max_value=limit,
                value=DEFAULT_REFERENCES[key], step=step, format=fmt, key=f"cap_reference_{key}",
            )
        references = with_mse_reference(values)
        st.write(f"Calculated MSE reference · {references['mse']:.12g} pixel value²")
        st.caption(REFERENCE_METHOD)
        st.button("Reset references to defaults", key="cap_reset_refs", on_click=reset_references)
    return show, references


@st.cache_data(max_entries=12, show_spinner=False)
def read_cover(source, version):
    """Decode exactly the RGB pixels measured by the engine, after checking dimensions."""
    with Image.open(source) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError(f"Decoded image exceeds the {MAX_PIXELS:,}-pixel limit.")
        return np.array(image.convert("RGB"))


def select_covers(dataset):
    selection = st.session_state.get("cap_selection_version", 0)
    mode = st.segmented_control("Testing mode", ["Single Image Testing", "Multiple Image Comparison"],
                                default="Single Image Testing", required=True, key="cap_mode")
    multiple = mode == "Multiple Image Comparison"
    options = sorted(dataset.glob("*.png"))
    sources = []
    if multiple:
        st.caption(f"Select up to {MAX_IMAGES} covers. Each image may contain up to {MAX_PIXELS:,} pixels.")
        files = st.file_uploader("Upload cover images", type=["png", "bmp"], accept_multiple_files=True,
                                 max_upload_size=20, key=f"cap_multi_upload_{selection}")
        paths = st.multiselect("Original test dataset covers", options, format_func=lambda p: p.name,
                               max_selections=MAX_IMAGES, key=f"cap_multi_dataset_{selection}")
        sources = [(file.name, file, f"upload_{file.file_id}") for file in files]
        sources += [(path.name, path, f"dataset_{path.name}") for path in paths]
    else:
        source = st.segmented_control("Image source", ["Upload image", "Original test dataset"],
                                      default="Upload image", required=True, key="cap_single_source")
        if source == "Upload image":
            file = st.file_uploader("Cover image", type=["png", "bmp"], max_upload_size=20,
                                    key=f"cap_single_upload_{selection}")
            if file:
                sources = [(file.name, file, f"upload_{file.file_id}")]
        else:
            path = st.selectbox("Cover image", options, index=None, format_func=lambda p: p.name,
                                key=f"cap_single_dataset_{selection}")
            if path:
                sources = [(path.name, path, f"dataset_{path.name}")]

    if len(sources) > MAX_IMAGES:
        st.warning(f"{len(sources)} covers selected. Remove covers using the × controls until {MAX_IMAGES} or fewer remain.")
        return [], False

    covers = []
    with st.expander("Selected covers", expanded=True):
        if not sources:
            st.caption("Upload a cover or select one from the test dataset.")
        for index, (filename, source, key) in enumerate(sources):
            if index % 3 == 0:
                columns = st.columns(min(3, len(sources) - index))
            try:
                version = source.stat().st_mtime_ns if isinstance(source, Path) else source.file_id
                pixels = read_cover(source, version)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                columns[index % 3].error(f"{filename} · {error}")
                continue
            height, width = pixels.shape[:2]
            with columns[index % 3].container(border=True):
                st.image(pixels, caption=filename, width=180, alt=f"Original cover pixels for {filename}")
                st.caption(f"{width:,} × {height:,} px · Capacity {max_bytes(pixels):,} bytes")
                name = st.text_input("Display name", placeholder=filename, max_chars=48,
                                     key=f"cap_name_{selection}_{key}").strip() if multiple else ""
            covers.append(Cover(filename, name or filename, pixels))
    names = [cover.name for cover in covers]
    if len(set(names)) != len(names):
        st.warning("Assign unique display names to covers that share a name.")
        return covers, False
    return covers, bool(covers) and len(covers) == len(sources)


def size_selection():
    mode = st.segmented_control("Message sizes", ["Predefined sizes", "Custom sizes"],
                                default="Predefined sizes", required=True, key="cap_sizes_mode")
    include_maximum = st.checkbox("Test each image at its maximum capacity", value=True, key="cap_add_max")
    st.caption("1 KB = 1,024 bytes. Capacity excludes the 96-bit header.")
    if mode == "Predefined sizes":
        sizes = st.multiselect("Predefined message sizes", SIZES, default=SIZES, key="cap_presets",
                               format_func=lambda size: f"{size:,} bytes" if size < 1024 else f"{size // 1024} KB")
    else:
        raw = st.text_input("Custom sizes in bytes (comma separated)", placeholder="8, 100, 1024",
                            key="cap_custom_sizes")
        try:
            sizes = [int(value.strip()) for value in raw.split(",")] if raw.strip() else []
            if any(size < 0 or size > 2**32 - 1 for size in sizes):
                raise ValueError
        except ValueError:
            st.warning("Enter nonnegative whole byte counts up to 4,294,967,295, separated by commas.")
            return [], include_maximum, False
    return sizes, include_maximum, bool(sizes) or include_maximum


def download_file(label, path, mime):
    st.download_button(label, path.read_bytes, file_name=path.name, mime=mime,
                       key=f"cap_dl_{path.parent.name}_{path.name}", on_click="ignore")


def results_table(results):
    st.subheader("Experimental results")
    left, right = st.columns(2)
    images = left.multiselect("Filter by image", results["image_name"].unique(), key="cap_filter_image",
                              placeholder="All images")
    statuses = right.multiselect("Filter by experiment status", ["Successful", "Skipped", "Failed"],
                                 key="cap_filter_status", placeholder="All statuses")
    visible = results
    if images:
        visible = visible[visible["image_name"].isin(images)]
    if statuses:
        visible = visible[visible["status"].isin(statuses)]

    table = visible.assign(
        recovery=visible["bytes_match"].map({True: "Recovered", False: "Mismatch"}).fillna("Unavailable"),
        crc=visible["crc32_pass"].map({True: "Passed", False: "Failed"}).fillna("Unverified"),
    )
    headings = {
        "image_name": "Image name", "filename": "Filename", "width": "Width (px)", "height": "Height (px)",
        "max_text_bytes": "Max. text capacity (bytes)", "request": "Size selection",
        "text_bytes": "Requested text (bytes)", "text_kb": "Requested text (KB)",
        "embedded_text_bytes": "Embedded text (bytes)", "capacity_usage_pct": "Capacity used (%)",
        **{metric.key: metric.axis for metric in METRICS}, "changed_pixels": "Changed pixels",
        "recovery": "Message recovery", "crc": "CRC32", "status": "Experiment status", "reason": "Reason",
    }
    display_formats = {"text_kb": "%.10g", "capacity_usage_pct": "%.8g",
                       **{metric.key: "%.12g" for metric in METRICS}}
    config = {key: st.column_config.NumberColumn(headings[key], format=fmt)
              for key, fmt in display_formats.items()}
    config.update({key: name for key, name in headings.items() if key not in config})
    st.dataframe(table[list(headings)], column_config=config, hide_index=True,
                 alt="Quality, timings and recovery by cover and requested payload size")


def show_summary(results, references):
    st.subheader("Performance summary")
    summary = summarize(results)
    status_columns = st.columns(5)
    count_labels = ["Images tested", "Requested experiments", "Successful experiments",
                    "Skipped experiments", "Failed experiments"]
    for column, label in zip(status_columns, count_labels):
        column.metric(label, int(summary[label]), border=True)
    recovery = summary["Message recovery rate (%)"]
    recovery_label = f"{recovery:.2f}%" if recovery is not None else "Unavailable"
    st.caption(f"{summary['Images selected']} covers selected. Message recovery rate · {recovery_label} "
               "(successful recovery among non-skipped trials).")
    bounds = {key: [value] for key, value in summary.items() if key.startswith(("Minimum", "Maximum"))}
    st.dataframe(pd.DataFrame(bounds), hide_index=True, alt="Minimum quality and maximum error and timing")
    st.dataframe(reference_checks(results, references), hide_index=True,
                 alt="Comparison of measured values with the selected inclusive reference limits")
    for status in ("Skipped", "Failed"):
        flagged = results.loc[results["status"] == status]
        if not flagged.empty:
            reasons = flagged.groupby("image_name", sort=False)["text_bytes"].apply(
                lambda sizes: ", ".join(f"{size:,}" for size in sizes)
            )
            st.warning(f"{len(flagged)} {status.lower()} trial(s) · "
                       + " · ".join(f"{name}: {sizes} bytes" for name, sizes in reasons.items())
                       + ". See the Reason column for details.")


def show_figures(results, folder, references, show, theme, log_x, view):
    st.subheader("Comparison graphs")
    if view == LOG_VIEW:
        st.caption("Logarithmic Y applies to MSE, TX Time and RX Time. PSNR and SSIM use linear auto zoom.")
    if st.button("Save both report views", key="cap_save_reports",
                 help="Export Full Reference and Auto Zoom with the current X scale and reference values."):
        with st.spinner("Saving figures from the recorded results…"):
            report_folder = save_report_figures(folder, results, references, log_x)
        st.success(f"Report figures saved in report_figures/{report_folder.name}.")
    report_folder = max((folder / "report_figures").glob("*/performance_graphs_auto_zoom.pdf"),
                        default=folder / "performance_graphs_auto_zoom.pdf").parent
    available_views = [AUTO_VIEW, FULL_VIEW] if (report_folder / "performance_graphs_auto_zoom.pdf").is_file() else [FULL_VIEW]
    report_view = st.selectbox(
        "Report download view", available_views, index=available_views.index(view) if view in available_views else 0,
        key="cap_export_view",
    )
    st.caption("Report downloads use the X scale and reference values at export. Both report views use a white "
               "background and linear Y scales.")
    if AUTO_VIEW not in available_views:
        st.caption("Use Save both report views to add Auto Zoom figures to this saved experiment.")
    suffix = export_suffix(report_view)
    for metric, tab in zip(METRICS, st.tabs(["PSNR", "SSIM", "MSE", "TX Time", "RX Time"])):
        with tab:
            fig, notes = plot_comparison(
                results, metric, references[metric.key], PALETTES[theme], show_reference=show,
                zoom=view != FULL_VIEW, log_x=log_x, log_y=view == LOG_VIEW and metric.supports_log,
            )
            st.plotly_chart(fig, theme=None, key=f"cap_plot_{metric.key}",
                            config={"displaylogo": False, "doubleClick": "reset",
                                    "modeBarButtonsToRemove": ["toImage", "autoScale2d"]},
                            alt=f"{metric.axis} by text size for the tested covers")
            for note in notes:
                st.caption(note)
            with st.container(horizontal=True):
                name = f"{metric.filename}_comparison{suffix}"
                download_file("Download 300 DPI PNG", report_folder / f"{name}.png", "image/png")
                download_file("Download vector PDF", report_folder / f"{name}.pdf", "application/pdf")
    download_file("Combined five-figure PDF", report_folder / f"performance_graphs{suffix}.pdf", "application/pdf")


def open_saved_experiment(experiment_root):
    with st.expander("Open saved experiment"):
        folders = sorted((experiment_root / "capacity_comparison").glob("*/results.csv"), reverse=True)
        saved = st.selectbox("Saved experiment", folders, index=None,
                             format_func=lambda path: path.parent.name, key="cap_saved_experiment")
        if st.button("Open saved results", key="cap_open_saved", disabled=saved is None):
            st.session_state.cap_comparison = (load_saved_results(saved.parent), saved.parent)
            st.session_state.pop("cap_filter_image", None)
            st.session_state.pop("cap_download_image", None)


def capacity_testing(dataset, experiment_root, theme):
    heading("Capacity and performance", "Measure image quality, embedding time and extraction time across covers.")
    st.button("Reset image selection", key="cap_reset_images", icon=":material/restart_alt:",
              help="Clear covers and the displayed results. Saved experiments stay in the Evidence Archive.",
              on_click=reset_selection)
    covers, covers_ready = select_covers(dataset)
    sizes, include_maximum, sizes_ready = size_selection()
    show, references = reference_settings()
    with st.expander("Measurement method"):
        st.write(TIMING_METHOD)
        st.caption("Each trial starts from the original cover and uses the same fixed ASCII paragraph "
                   "repeated and cut to the requested size. TX is embedding and RX is extraction.")

    left, right = st.columns(2, vertical_alignment="bottom")
    log_x = left.segmented_control("Text size scale", ["Linear", "Logarithmic"], default="Linear",
                                   required=True, key="cap_log_x") == "Logarithmic"
    view = right.selectbox("Y-axis view", [AUTO_VIEW, FULL_VIEW, LOG_VIEW], key="cap_scaling_view")
    if st.button("Run capacity experiments", key="cap_run", type="primary",
                 disabled=not (covers_ready and sizes_ready)):
        with st.spinner("Measuring covers and saving report figures…"):
            results, folder = record_experiment(
                experiment_root, covers, sizes, include_maximum, references, show, log_x,
            )
        st.session_state.cap_comparison = (results, folder)

    open_saved_experiment(experiment_root)
    if "cap_comparison" in st.session_state:
        results, folder = st.session_state.cap_comparison
        st.caption(f"Displayed experiment · {folder.name} · Evidence Archive → New experiments")
        show_summary(results, references)
        results_table(results)
        show_figures(results, folder, references, show, theme, log_x, view)
        with st.expander("Download experiment evidence"):
            download_file("Combined results CSV", folder / "results.csv", "text/csv")
            download_file("Complete evidence ZIP", folder / "complete_experiment.zip", "application/zip")
            names = results.drop_duplicates("image_id").set_index("image_id")["image_name"].to_dict()
            image_id = st.selectbox("Image for individual results", list(names), format_func=names.get,
                                    key="cap_download_image")
            download_file("Selected image CSV", folder / "individual_results" / f"{image_id}.csv", "text/csv")
