"""Scientific comparison figures from a single set of measured values."""

from dataclasses import dataclass
from math import ceil, isfinite, log10

import pandas as pd
import plotly.graph_objects as go
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter

from .capacity_comparison import METRICS


X_LABEL = "Text (KB)"
FULL_VIEW = "Full Reference View"
AUTO_VIEW = "Auto Zoom View"
LOG_VIEW = "Logarithmic View"
COLORS = ("#287ac2", "#21865f", "#865cc4", "#bb6624", "#147e8e", "#ad527d", "#806f1f", "#5c7294")
MARKERS = ("circle", "square", "diamond", "triangle-up", "cross", "triangle-down", "star", "hexagon")
PRINT_MARKERS = ("o", "s", "D", "^", "P", "v", "*", "h")
REFERENCE_RED = "#d43c48"


@dataclass
class FigureData:
    curves: list
    x_range: tuple
    y_range: tuple
    reference_visible: bool
    notes: list
    reference_note: str


def axis_range(values, logarithmic, padding=0.10):
    if not values:
        return (0, 1)
    coordinates = [log10(value) for value in values] if logarithmic else values
    low, high = min(coordinates), max(coordinates)
    span = high - low
    if span == 0:
        span = 0.2 if logarithmic else (abs(low) * 0.08 or 1e-9)
    return low - span * padding, high + span * padding


def measurement_range(values, metric, log_y):
    if metric.key == "ssim":
        if not values:
            return (0, 1)
        low, high = min(values), max(values)
        padding = (high - low) * 0.10 or max(abs(1 - high) * 0.1, 1e-8)
        return max(-1, low - padding), min(1, high + padding)
    low, high = axis_range(values, log_y)
    if values and not log_y and min(values) >= 0:
        low = max(0, low)
    return low, high


def tick_precision(metric, limits):
    """Allow several distinct decimal tick labels even in a very narrow view."""
    spacing = (limits[1] - limits[0]) / 6
    if metric.key == "ssim":
        return max(4, min(15, ceil(-log10(spacing)) + 1))
    if metric.key in ("tx_seconds", "rx_seconds"):
        return max(1, min(15, ceil(-log10(spacing)) + 1))
    return None


def figure_data(results, metric, reference, show_reference, zoom, log_x, log_y):
    curves, x_values, measured_x, y_values = [], [], [], []
    nonpositive_x = nonpositive_y = infinite_y = missing_y = invalid_ssim = 0
    for _, group in results.groupby("image_id", sort=False):
        xs, ys, info = [], [], []
        for row in group.sort_values("text_bytes", kind="stable").itertuples():
            value = pd.to_numeric(getattr(row, metric.key))
            valid = row.status == "Successful" and pd.notna(value)
            if log_x and row.text_kb <= 0:
                nonpositive_x += 1
                continue
            if row.status == "Successful" and pd.isna(value):
                missing_y += 1
            if valid and not isfinite(value):
                infinite_y += 1
                valid = False
            if valid and log_y and value <= 0:
                nonpositive_y += 1
                valid = False
            if valid and metric.key == "ssim" and not -1 <= value <= 1:
                invalid_ssim += 1
                valid = False
            xs.append(row.text_kb)
            ys.append(value if valid else None)
            info.append((f"{row.text_bytes:,}", repr(row.text_kb), repr(float(value)), row.request) if valid
                        else ("", "", "", ""))
            x_values.append(row.text_kb)
            if valid:
                measured_x.append(row.text_kb)
                y_values.append(value)
        curves.append((group["image_name"].iloc[0], xs, ys, info))
    reference_in_domain = not log_y or reference > 0
    reference_visible = show_reference and reference_in_domain
    range_values = y_values + ([reference] if reference_in_domain and not zoom else [])
    y_limits = measurement_range(range_values, metric, log_y)
    notes = []
    if not y_values:
        notes.append("There are no plottable successful measurements for this metric and scale.")
    if nonpositive_x:
        notes.append(f"The logarithmic X-axis omits {nonpositive_x} zero-byte request(s).")
    if nonpositive_y:
        notes.append(f"The logarithmic Y-axis omits {nonpositive_y} nonpositive measurement(s).")
    if infinite_y:
        notes.append(f"The plot omits {infinite_y} infinite measurement(s). The results table and CSV retain them.")
    if missing_y:
        notes.append(f"{missing_y} successful trial(s) have no value for this metric.")
    if invalid_ssim:
        notes.append(f"The plot omits {invalid_ssim} SSIM value(s) outside the valid range of −1 to 1.")
    reference_note = ""
    if show_reference and not reference_visible:
        reference_note = f"{metric.reference_label(reference)} is outside the domain of a logarithmic Y-axis."
    elif reference_visible and zoom:
        coordinate = log10(reference) if log_y else reference
        if not y_limits[0] <= coordinate <= y_limits[1]:
            reference_note = f"{metric.reference_label(reference)} is outside the displayed Y-axis range."
    if reference_note:
        notes.append(reference_note)
    x_low, x_high = axis_range(measured_x or x_values, log_x)
    # If a top-right measurement would sit behind the legend, give it horizontal room.
    # This preserves the same Y-axis zoom even for several curves close to SSIM = 1.
    x_span = x_high - x_low
    y_low, y_high = y_limits
    legend_depth = min(0.58, 0.055 * (len(curves) + int(reference_visible)) + 0.04)
    for _, xs, ys, _ in curves:
        for x, y in zip(xs, ys):
            if y is None:
                continue
            plot_y = log10(y) if log_y else y
            if plot_y >= y_high - (y_high - y_low) * legend_depth:
                plot_x = log10(x) if log_x else x
                x_high = max(x_high, x_low + (plot_x - x_low) / 0.74)
    if measured_x and not log_x:
        x_low = max(-x_span * 0.025, x_low)
    return FigureData(curves, (x_low, x_high), y_limits, reference_visible, notes, reference_note)


def plot_comparison(results, metric, reference, palette, *, show_reference=True, zoom=False,
                    log_x=False, log_y=False):
    data = figure_data(results, metric, reference, show_reference, zoom, log_x, log_y)
    fig = go.Figure()
    foreground = palette["textColor"]
    background = palette["secondaryBackgroundColor"]
    border = palette["borderColor"]
    for index, (name, xs, ys, details) in enumerate(data.curves):
        fig.add_scatter(
            name=name, x=xs or [None], y=ys or [None], customdata=details or None,
            mode="lines+markers", connectgaps=False,
            line=dict(color=COLORS[index % len(COLORS)], width=1.8),
            marker=dict(symbol=MARKERS[index % len(MARKERS)], size=6),
            hovertemplate=(
                "%{customdata[1]} KB (%{customdata[0]} bytes)<br>"
                + metric.axis + " = %{customdata[2]}<br>%{customdata[3]}<extra>%{fullData.name}</extra>"
            ),
        )
    if data.reference_visible:
        limits = [10**value for value in data.x_range] if log_x else data.x_range
        fig.add_scatter(
            name=metric.reference_label(reference), x=limits, y=[reference, reference],
            mode="lines", line=dict(color=REFERENCE_RED, dash="dash", width=1.5),
            hoverinfo="name+y",
        )
    fig.update_layout(
        template="plotly_white", paper_bgcolor=background, plot_bgcolor=background,
        font=dict(family="Segoe UI, sans-serif", color=foreground, size=13),
        title=dict(text=metric.title, x=0.5, xanchor="center", font=dict(size=18)),
        height=445, margin=dict(l=85, r=25, t=58, b=68), showlegend=True,
        legend=dict(x=0.985, y=0.985, xanchor="right", yanchor="top", bgcolor=background,
                    bordercolor=border, borderwidth=1, font=dict(size=11)),
    )
    axis = dict(showline=True, mirror=True, linewidth=1, linecolor=border, gridcolor=border,
                zeroline=False, ticks="outside", exponentformat="power", showexponent="all")
    fig.update_xaxes(title_text=X_LABEL, type="log" if log_x else "linear",
                     range=data.x_range, **axis)
    fig.update_yaxes(title_text=metric.axis, type="log" if log_y else "linear",
                     range=data.y_range, **axis)
    precision = tick_precision(metric, data.y_range) if not log_y else None
    if precision is not None:
        fig.update_yaxes(tickformat=f".{precision}f", nticks=7)
    if metric.key == "ssim" and hasattr(fig.layout.yaxis, "maxallowed"):
        fig.update_yaxes(minallowed=-1, maxallowed=1)
    return fig, data.notes


def academic_figure(results, metric, reference, log_x, *, zoom=False):
    data = figure_data(results, metric, reference, True, zoom, log_x, False)
    fig = Figure(figsize=(8.2, 5.1), layout="constrained", facecolor="white", dpi=300)
    ax = fig.subplots()
    ax.set_facecolor("white")
    for index, (name, xs, ys, _) in enumerate(data.curves):
        ax.plot(xs, ys, label=name, color=COLORS[index % len(COLORS)],
                marker=PRINT_MARKERS[index % len(PRINT_MARKERS)], markersize=4, linewidth=1.4)
    ax.axhline(reference, color=REFERENCE_RED, linestyle="--", linewidth=1.2,
               label=metric.reference_label(reference))
    if log_x:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True, useOffset=False))
    precision = tick_precision(metric, data.y_range)
    formatter = (FormatStrFormatter(f"%.{precision}f") if precision is not None
                 else ScalarFormatter(useMathText=True, useOffset=False))
    ax.yaxis.set_major_formatter(formatter)
    ax.set_xlim([10**value for value in data.x_range] if log_x else data.x_range)
    ax.set_ylim(data.y_range)
    ax.set(title=metric.title, xlabel=X_LABEL, ylabel=metric.axis)
    ax.title.set_fontsize(13)
    ax.tick_params(labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(color="#dce2ea", linewidth=0.65)
    for spine in ax.spines.values():
        spine.set_color("#8996a3")
        spine.set_linewidth(0.65)
    legend = ax.legend(loc="upper right", fontsize=8.5, frameon=True, fancybox=False,
                       framealpha=0.96, facecolor="white", edgecolor="#8996a3")
    legend.get_frame().set_linewidth(0.6)
    if data.reference_note:
        fig.supxlabel(data.reference_note, fontsize=8, color="#465262")
    return fig


def export_suffix(view):
    return "_auto_zoom" if view == AUTO_VIEW else ""


def export_figures(results, references, log_x, folder):
    for view in (FULL_VIEW, AUTO_VIEW):
        suffix = export_suffix(view)
        with PdfPages(folder / f"performance_graphs{suffix}.pdf") as combined:
            for metric in METRICS:
                fig = academic_figure(results, metric, references[metric.key], log_x, zoom=view == AUTO_VIEW)
                filename = f"{metric.filename}_comparison{suffix}"
                fig.savefig(folder / f"{filename}.png", dpi=300)
                fig.savefig(folder / f"{filename}.pdf")
                combined.savefig(fig)
                fig.clear()
