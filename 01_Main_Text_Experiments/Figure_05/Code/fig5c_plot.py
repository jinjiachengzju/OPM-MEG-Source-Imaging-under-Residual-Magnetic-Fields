"""Draw the standalone RMS localization-error panel for Figure 5(c)."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.transforms import ScaledTranslation


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "fig5"
DEFAULT_SUMMARY = DATA_DIR / "06_COMSOL_theta5deg_LocalizationError_local_summary.csv"
DEFAULT_OUTPUT = DATA_DIR / "06_COMSOL_theta5deg_Figure5c_RMSLocalizationError_IllustratorReady"

MODELS = (
    ("ideal", "ideal", "#F4B1AB"),
    ("gain", "gain corrected", "#FAD5A6"),
    ("true", "fully corrected", "#B0C9DE"),
)
AXIS_COLOR = "#272727"
BAR_EDGE_COLOR = "#484748"
ERROR_COLOR = "#1A1B1B"
VALUE_COLOR = "#090405"
BAR_WIDTH = 0.62
LINE_WIDTH = 0.72
RASTER_DPI = 1200

# Measurements from the published 600 dpi panel, in its original proportions.
SOURCE_DPI = 600
CANVAS_WIDTH = 1260
CANVAS_HEIGHT = 1036
AXES_RECT = (172 / CANVAS_WIDTH, 117 / CANVAS_HEIGHT,
             1073 / CANVAS_WIDTH, 843 / CANVAS_HEIGHT)


def read_localization_rms(summary_csv):
    """Return full-precision RMS and CI endpoints in mm, in paper model order."""
    with summary_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError("Figure 5(c) requires exactly one experiment summary row.")

    row = rows[0]
    if float(row["BOOTSTRAP_CONFIDENCE_LEVEL"]) != 0.95:
        raise ValueError("Figure 5(c) requires 95% bootstrap confidence intervals.")
    estimates = np.array([
        [float(row[f"{prefix}_LE_centroid_{key}_mm"])
         for prefix in ("RMS", "CI95_LOW_RMS", "CI95_HIGH_RMS")]
        for key, _, _ in MODELS
    ])
    rms, lower, upper = estimates.T
    if not np.isfinite(estimates).all() or not np.all(
        (lower >= 0.0) & (lower <= rms) & (rms <= upper)
    ):
        raise ValueError("RMS values and confidence bounds must be finite and ordered in mm.")
    return rms, lower, upper


def plot_localization_rms(rms, lower, upper):
    """Draw RMS bars with asymmetric confidence intervals."""
    font_files = {Path(path).name.lower(): path for path in font_manager.findSystemFonts()}
    regular_font = font_manager.FontProperties(
        fname=font_files.get("arial.ttf"), family=["Arial", "Helvetica", "DejaVu Sans"],
        size=6.65,
    )
    narrow_font = font_manager.FontProperties(
        fname=font_files.get("arialn.ttf"), family=["Arial", "Helvetica", "DejaVu Sans"],
        stretch="condensed", size=6.85,
    )
    bold_font = font_manager.FontProperties(
        fname=font_files.get("arialbd.ttf"), family=["Arial", "Helvetica", "DejaVu Sans"],
        weight="bold", size=7.9,
    )

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "path.simplify": False,
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=(CANVAS_WIDTH / SOURCE_DPI, CANVAS_HEIGHT / SOURCE_DPI))
        ax = figure.add_axes(AXES_RECT)
        positions = np.arange(len(MODELS))
        ax.bar(
            positions, rms, width=BAR_WIDTH, color=[color for _, _, color in MODELS],
            edgecolor=BAR_EDGE_COLOR, linewidth=LINE_WIDTH, zorder=2,
        )
        ax.errorbar(
            positions, rms, yerr=np.stack((rms - lower, upper - rms)), fmt="none",
            ecolor=ERROR_COLOR, elinewidth=0.94, capsize=2.28, capthick=0.94, zorder=3,
        )
        for position, value, top in zip(positions, rms, upper, strict=True):
            ax.annotate(
                f"{value:.2f}", (position, top), xytext=(0, 3.5), textcoords="offset points",
                ha="center", va="bottom", fontproperties=narrow_font, color=VALUE_COLOR,
            )

        ax.set_xlim(-0.55, 2.55)
        axis_top = max(6.0, np.ceil(4 * (upper.max() + 0.7)) / 4)
        ax.set_ylim(0.0, axis_top)
        ax.set_yticks(np.arange(0, axis_top + 1e-12, 2))
        ax.set_xticks(positions, [label for _, label, _ in MODELS], fontproperties=regular_font)
        ax.tick_params(axis="x", direction="out", length=3.0, width=LINE_WIDTH, pad=2.65,
                       color=AXIS_COLOR, labelcolor="black")
        ax.tick_params(axis="y", direction="out", length=2.65, width=LINE_WIDTH, pad=1.85,
                       colors=AXIS_COLOR)
        # Small horizontal offsets reproduce the original spacing between model names.
        for label, offset_pt in zip(ax.get_xticklabels(), (-0.9, -3.4, 0.85), strict=True):
            label.set_transform(label.get_transform() + ScaledTranslation(
                offset_pt / 72, 0, figure.dpi_scale_trans,
            ))
        for label in ax.get_yticklabels():
            label.set_fontproperties(narrow_font)
        for spine in ax.spines.values():
            spine.set_color(AXIS_COLOR)
            spine.set_linewidth(LINE_WIDTH)
        ax.set_ylabel("RMS localization error (mm)", fontproperties=regular_font,
                      fontsize=7.95, va="center")
        ax.yaxis.set_label_coords((65 - 172) / 1073, 0.5)
        figure.text(10 / CANVAS_WIDTH, 1 - 11 / CANVAS_HEIGHT, "(c)",
                    fontproperties=bold_font, ha="left", va="top")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT,
                        help="Output path without the PDF or PNG extension.")
    args = parser.parse_args()

    figure = plot_localization_rms(*read_localization_rms(args.summary_csv))
    pdf = args.output_stem.with_suffix(".pdf")
    png = args.output_stem.with_suffix(".png")
    with plt.rc_context({"pdf.fonttype": 42}):
        figure.savefig(pdf, metadata={"Title": "Figure 5(c). RMS localization error"})
    figure.savefig(png, dpi=RASTER_DPI)
    plt.close(figure)
    print(f"PDF saved to {pdf}")
    print(f"PNG saved to {png}")


if __name__ == "__main__":
    main()
