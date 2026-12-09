"""Publication Figure S3 from exported RMS statistics only."""
import os
from tempfile import TemporaryDirectory

from common import read_csv

MODELS = {"ideal": ("ideal", "#17679A", "s", "--"),
          "gain": ("gain corrected", "#AD4F00", "^", ":"),
          "full": ("fully corrected", "#167661", "o", "-")}
CASE_TITLES = {"bres_4_nT": r"$B_{\mathrm{res}}=4$ nT, 10 nT/m", "comsol_theta5deg": "COMSOL"}
PANELS = (("lambda", r"Regularization $\lambda$", 0.05),
          ("grid", "Source grid spacing (mm)", 8),
          ("threshold", "Centroid threshold (%)", 50))


def draw(source, output, mode):
    rows = [row for row in read_csv(source / "sensitivity_summary.csv") if row["distance"] == "error_mm"]
    with TemporaryDirectory(prefix=".mpl-", dir=output) as cache:
        old_cache = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            render(rows, output, mode)
        finally:
            if old_cache is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old_cache


def render(rows, output, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    style = {"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False,
             "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": .65}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(178/25.4, 115/25.4), layout="constrained")
        layout = fig.add_gridspec(3, 3, height_ratios=((.22 if mode == "smoke" else .13), 1, 1))
        legend = fig.add_subplot(layout[0, :])
        legend.set_axis_off()
        axes = []
        for row in (1, 2):
            first = fig.add_subplot(layout[row, 0])
            axes.append([first, *(fig.add_subplot(layout[row, col], sharey=first) for col in (1, 2))])
        handles = [Line2D([], [], marker=mark, linestyle=line, color=color, label=label,
                          markersize=3.5, linewidth=.9) for label, color, mark, line in MODELS.values()]
        handles.append(Line2D([], [], color=".48", linestyle=(0, (2, 3)), linewidth=.8, label="Original setting"))
        if mode == "smoke":
            legend.text(.5, .98, "SMOKE TEST — reduced trial counts", ha="center", va="top", fontsize=8,
                        transform=legend.transAxes)
        legend.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7)
        for col, (factor, xlabel, anchor) in enumerate(PANELS):
            xscale = 100 if factor == "threshold" else 1
            ticks = sorted({xscale * float(r["level"]) for r in rows if r["factor"] == factor})
            for row, (case, title) in enumerate(CASE_TITLES.items()):
                ax = axes[row][col]
                panel = [r for r in rows if r["case"] == case and r["factor"] == factor]
                if not panel:
                    raise ValueError(f"Missing Figure S3 panel {case}, {factor}")
                for model, (_, color, mark, style_line) in MODELS.items():
                    series = sorted((r for r in panel if r["model"] == model), key=lambda r: float(r["level"]))
                    xs = [xscale * float(r["level"]) for r in series]
                    ys = [float(r["rms_mm"]) if r["rms_mm"] else float("nan") for r in series]
                    ax.plot(xs, ys, linestyle=style_line, marker=mark, color=color, lw=.9, ms=3.5, zorder=3)
                    for x, item in zip(xs, series):
                        if item["ci_lower_mm"] and item["ci_upper_mm"]:
                            lo, hi = float(item["ci_lower_mm"]), float(item["ci_upper_mm"])
                            ax.vlines(x, lo, hi, color=color, lw=.8, zorder=2)
                            ax.scatter([x, x], [lo, hi], marker="_", color=color, s=7, zorder=2)
                if factor == "lambda":
                    ax.set_xscale("log")
                    ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
                if factor == "grid":
                    margin = 0.05 * (ticks[-1] - ticks[0])
                    ax.set_xlim(ticks[-1] + margin, ticks[0] - margin)
                ax.axvline(anchor, color=".48", linestyle=(0, (2, 3)), linewidth=.8, zorder=1)
                ax.grid(axis="y", color=".88", linewidth=.55)
                ax.set_xlabel(xlabel)
                n = {int(r["n_attempted"]) for r in panel}
                if len(n) != 1:
                    raise ValueError("Figure panels require all settings on a shared trial cohort")
                ax.set_title(f"{title}  ·  $n={n.pop()}$", fontsize=7)
                ax.set_title(f"({'abcdef'[row * len(PANELS) + col]})", loc="left", fontweight="bold")
                if col == 0:
                    ax.set_ylabel("RMS localization error (mm)")
                else:
                    ax.tick_params(labelleft=False)
        heights = [float(r[key]) for r in rows for key in ("rms_mm", "ci_upper_mm") if r[key]]
        upper = max([1, *heights]) * 1.06
        for row in axes:
            row[0].set_ylim(-0.025 * upper, upper)
        base = "Figure_S3" if mode == "full" else "S4_smoke_preview"
        save = {"bbox_inches": "tight", "pad_inches": .08}
        fig.savefig(output / f"{base}.pdf", **save)
        fig.savefig(output / f"{base}.png", dpi=600, **save)
        plt.close(fig)

