"""Draw the three S2 panels from the exported CSV tables."""

import csv
import os
from tempfile import TemporaryDirectory


MODELS = {
    "ideal": ("ideal", "#17679A", "s", "--"),
    "gain": ("gain corrected", "#AD4F00", "^", ":"),
    "full": ("fully corrected", "#167661", "o", "-"),
}
CASES = ("bres_0_nT", "bres_4_nT", "comsol_theta5deg")
GENERATORS = ("matched_static", "dynamic_bloch")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_run(run, target, mode, create=True):
    results = read_rows(run / "model_summary.csv")
    calibration = read_rows(run / "calibration_summary.csv")
    if create:
        target.mkdir(exist_ok=False)
    with TemporaryDirectory(prefix=".mpl-", dir=target) as cache:
        prior = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            draw(results, calibration, target, mode)
        finally:
            if prior is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = prior


def interval(ax, point, row, color, marker, filled=True):
    if row["estimate_mm"] == "":
        return
    center = float(row["estimate_mm"])
    if row["ci_lower_mm"] != "" and row["ci_upper_mm"] != "":
        interval_limits = float(row["ci_lower_mm"]), float(row["ci_upper_mm"])
        ax.vlines(point, *interval_limits, color=color, linewidth=0.85, zorder=2)
        ax.scatter((point, point), interval_limits, marker="_", s=15, color=color, linewidths=0.8, zorder=2)
    ax.plot(point, center, marker=marker, linestyle="none", color=color,
            markerfacecolor=color if filled else "white", markersize=4.2, zorder=3)


def draw(results, calibration, target, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    rc = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
          "axes.spines.top": False, "axes.spines.right": False,
          "axes.linewidth": 0.65, "pdf.fonttype": 42}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(160/25.4, 130/25.4), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=(0.3, 1, 1))
        key = fig.add_subplot(grid[0, :])
        a = fig.add_subplot(grid[1, :])
        b = fig.add_subplot(grid[2, 0])
        c = fig.add_subplot(grid[2, 1], sharey=b)
        key.set_axis_off()
        model_keys = [Line2D([], [], label=label, color=color, marker=marker, linestyle="none", markersize=4.2)
                      for label, color, marker, _ in MODELS.values()]
        generator_keys = [Line2D([], [], label=label, color="#333333", marker="o", linestyle="none", markersize=4.2,
                                 markerfacecolor="#333333" if fill else "white")
                          for label, fill in (("Matched static", False), ("Dynamic Bloch", True))]
        key.legend(handles=model_keys + generator_keys, loc="center", frameon=False,
                   ncol=5, handletextpad=0.35, columnspacing=1.0)
        nominal = {(r["case"], r["generator"], r["model"]): r for r in results if r["calibration"] == "nominal"}
        shown = False
        for i, case in enumerate(CASES):
            for j, generator in enumerate(GENERATORS):
                for offset, (model, (_, color, marker, _)) in zip((-0.18, 0.0, 0.18), MODELS.items()):
                    point = 2.45 * i + (j - 0.5) * 0.86 + offset
                    row = nominal[case, generator, model]
                    shown |= row["estimate_mm"] != ""
                    interval(a, point, row, color, marker, filled=j == 1)
            if i < 2:
                a.axvline(2.45 * i + 1.225, color="0.86", linewidth=0.65)
        if not shown:
            a.text(0.5, 0.5, "No valid localization trials", transform=a.transAxes, ha="center")
        a.set(xticks=[0, 2.45, 4.90], xticklabels=[r"$B_{\mathrm{res}}=0$ nT", r"$B_{\mathrm{res}}=4$ nT", "COMSOL"],
              ylabel="RMS localization error (mm)", xlim=(-0.92, 5.82), ylim=(0, None))
        a.yaxis.set_major_locator(MaxNLocator(nbins=5))

        for axis, kind, xlabel in [(b, "field_bias", "Residual-field bias (nT)"), (c, "orientation", "Orientation error (° RMS)")]:
            handles = []
            for model in ("ideal", "gain"):
                name, color, marker, style = MODELS[model]
                comparison = f"{model}_minus_full"
                rows = sorted((r for r in calibration if r["comparison"] == comparison and r["calibration"] == kind),
                              key=lambda r: float(r["level"]))
                levels = [float(r["level"]) for r in rows]
                differences = [float(r["estimate_mm"]) if r["estimate_mm"] != "" else float("nan") for r in rows]
                axis.plot(levels, differences, color=color, linestyle=style, linewidth=0.9)
                for level, row in zip(levels, rows):
                    interval(axis, level, row, color, marker, filled=level != 0)
                handles.append(Line2D([], [], label=f"{name} − fully corrected", color=color, marker=marker,
                                      markersize=3.8, linewidth=0.9, linestyle=style))
            axis.axhline(0, color="0.35", lw=0.7, ls=":", zorder=1)
            axis.axvline(0, color="0.7", lw=0.6, ls=":", zorder=1)
            axis.set(xlabel=xlabel, ylabel="Paired RMS error difference (mm)", xticks=levels,
                     xticklabels=[f"{level:g}" for level in levels])
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.legend(handles=handles, loc="best", framealpha=0.95, edgecolor="none", handlelength=1.4)
        for label, axis in zip("abc", (a, b, c)):
            axis.set_title(f"({label})", loc="left", fontsize=8, fontweight="bold", pad=3)
            axis.grid(axis="y", color="0.9", linewidth=0.5)
            axis.set_axisbelow(True)
        stem = {"full": "Figure_S2", "smoke": "S2_smoke_preview", "pilot": "S2_pilot_preview"}[mode]
        if mode == "smoke":
            fig.suptitle("SMOKE TEST — reduced array, grid and trial counts", fontsize=8)
        if mode == "pilot":
            fig.suptitle("PILOT — full geometry, limited trial counts", fontsize=8)
        fig.savefig(target / f"{stem}.pdf", metadata={"Title": stem})
        fig.savefig(target / f"{stem}.png", dpi=600)
        plt.close(fig)


def plot_power_maps(run, target, create=True):
    """Plot the fixed trial-0 slice through the true source, from the saved grid."""
    import numpy as np

    if create:
        target.mkdir(exist_ok=False)
    with np.load(run / "representative_power_trial_0.npz") as data:
        values = {key: data[key] for key in data.files}
    with TemporaryDirectory(prefix=".mpl-", dir=target) as cache:
        prior = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            _draw_power(values, target)
        finally:
            if prior is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = prior


def _draw_power(data, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    cases = [case for case in CASES if f"{case}_full_power" in data]
    if not cases:
        raise ValueError("Trial 0 has no complete set of power maps")
    case_labels = {"bres_0_nT": r"$B_{\mathrm{res}}=0$ nT", "bres_4_nT": r"$B_{\mathrm{res}}=4$ nT",
                   "comsol_theta5deg": "COMSOL"}
    source = data["source_m"] * 100
    grid = data["grid_m"] * 100
    in_slice = np.isclose(grid[:, 2], source[2], rtol=0, atol=1e-9)
    x, ix = np.unique(grid[in_slice, 0], return_inverse=True)
    y, iy = np.unique(grid[in_slice, 1], return_inverse=True)
    fig, axes = plt.subplots(len(cases), 3, squeeze=False, sharex=True, sharey=True,
                             figsize=(7.5, 1.86*len(cases)+1.15), layout="constrained")
    for j, case in enumerate(cases):
        for k, (name, (label, _, _, _)) in enumerate(MODELS.items()):
            ax = axes[j, k]
            key = f"{case}_{name}"
            power = data[f"{key}_power"]
            image = np.full((len(y), len(x)), np.nan)
            image[iy, ix] = power[in_slice] / power.max()
            mesh = ax.pcolormesh(x, y, image, cmap="cividis", vmin=0, vmax=1, shading="nearest")
            center = data[f"{key}_centroid_m"] * 100
            ax.scatter(source[0], source[1], marker="+", color="white", s=53, linewidths=1.5)
            ax.scatter(center[0], center[1], marker="x", color="#E4694B", s=28, linewidths=1.25)
            if j == 0:
                ax.set_title(label, fontsize=9)
            if j == len(cases)-1:
                ax.set_xlabel("x (cm)", fontsize=8)
            if k == 0:
                ax.set_ylabel(case_labels[case] + "\n" + "y (cm)", fontsize=8)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
    bar = fig.colorbar(mesh, ax=axes.ravel().tolist(), pad=0.025, shrink=0.93)
    bar.set_label("Power / 3D maximum", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    info = [Line2D([], [], marker="+", color="#454545", linestyle="none", label="True source (white)"),
            Line2D([], [], marker="x", color="#E4694B", linestyle="none", label="Projected half-maximum centroid")]
    axes[0, 1].legend(handles=info, loc="upper center", bbox_to_anchor=(0.5, -0.10),
                      ncols=2, fontsize=7, frameon=False)
    fig.suptitle(f"Matched static · paired trial 0 · z = {source[2]:g} cm", fontsize=10)
    fig.savefig(target / "Baseline_power_maps.png", dpi=450)
    plt.close(fig)
