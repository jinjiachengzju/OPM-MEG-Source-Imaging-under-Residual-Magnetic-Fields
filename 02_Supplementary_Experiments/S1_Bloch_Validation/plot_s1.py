"""Render Figure S1 from the CSVs of a completed calculation."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


AXIS_COLORS = {"x": "#0072B2", "y": "#1A1A1A", "z": "#C24A18"}
AXIS_MARKERS = {"x": "o", "y": "s", "z": "^"}
CASE_STYLES = ("-", "--", "-.", (0, (2, 2)))
CASE_COLORS = ("#0072B2", "#222222", "#C24A18", "#007A5E")
PUBLICATION_CHANNEL = "64"


def _read_table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _case_label(case):
    if case.startswith("bres_"):
        value = float(case.removeprefix("bres_").removesuffix("_nT"))
        return rf"$B_{{\rm res}}={value:g}$ nT"
    return "COMSOL"


def _select_cases(order):
    # Plot at most four cases in (c), and at most two in (a) and (b).
    analytic = [case for case in order if case.startswith("bres_")]
    varied = [case for case in analytic if not case.startswith("bres_0_nT")]
    varied = varied or analytic or order
    preferred = min(varied, key=lambda case: abs(float(case.split("_")[1]) - 4)) if analytic else varied[0]
    frequency = list(dict.fromkeys([preferred, varied[-1]]))
    tail = [case for case in order if case not in frequency]
    taylor = [case for case in order if case in (frequency + tail[: 4 - len(frequency)])]
    return frequency, taylor


def plot_run(run_dir, figure_dir, manifest):
    figure_dir = Path(figure_dir)
    op = _read_table(run_dir / "operating_points.csv")
    transfer = _read_table(run_dir / "transfer_response.csv")
    taylor = _read_table(run_dir / "linearity.csv")
    reps = {r["case"]: r["sensor_id"] for r in op if r["is_representative"] == "True"}
    selected = [case for case in manifest["cases"] if case in reps]
    if not selected:
        raise ValueError("The run has no valid representative sensors to plot")
    if manifest["mode"] == "full":
        available = {r["case"] for r in op if r["sensor_id"] == PUBLICATION_CHANNEL and r["status"] == "converged"}
        if missing := set(manifest["cases"]) - available:
            raise ValueError(f"Channel {PUBLICATION_CHANNEL} did not converge in {sorted(missing)}")
        selected = manifest["cases"]
        reps = dict.fromkeys(selected, PUBLICATION_CHANNEL)
    figure_dir.mkdir(parents=True, exist_ok=False)
    # Use a temporary font cache within the output tree for a headless server.
    with TemporaryDirectory(dir=figure_dir, prefix=".matplotlib-") as cache:
        prior_cache = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            _draw(figure_dir, manifest, reps, selected, transfer, taylor)
        finally:
            if prior_cache is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = prior_cache


def _draw(figure_dir, manifest, reps, selected, transfer, taylor):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    settings = manifest["settings"]
    frequency_cases, linear_cases = _select_cases(selected)
    styles = dict(zip(linear_cases, CASE_STYLES))
    rc = {
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.1, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    }
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(160 / 25.4, 133 / 25.4), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=(0.22, 1, 1.12))
        key = fig.add_subplot(grid[0, :])
        amp, phase, lin = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[2, :])
        key.set_axis_off()
        handles = [Line2D([], [], color=color, marker=AXIS_MARKERS[axis], ms=3, label=f"Local {axis}")
                   for axis, color in AXIS_COLORS.items()]
        handles += [Line2D([], [], color="0.25", linestyle=styles[c], label=_case_label(c)) for c in frequency_cases]
        handles.append(Line2D([], [], color="0.25", marker="o", ls="none", mfc="white", label="DC"))
        key.legend(handles=handles, loc="center", ncols=len(handles), frameon=False, columnspacing=1.0, handlelength=2.2)

        for case in frequency_cases:
            case_rows = [row for row in transfer if row["branch"] == "frozen" and row["case"] == case and row["sensor_id"] == reps[case]]
            for axis, color in AXIS_COLORS.items():
                rows = sorted((r for r in case_rows if r["axis"] == axis), key=lambda r: float(r["frequency_Hz"]))
                dc, band = rows[0], rows[1:]
                frequencies = [float(row["frequency_Hz"]) for row in band]
                amp_values = [float(row["H_abs_over_reference"]) for row in band]
                phase_values = [float(row["phase_difference_deg"]) for row in band]
                marker = AXIS_MARKERS[axis]
                interval = max(1, len(band) // 5)
                amp.plot(frequencies, amp_values, color=color, linestyle=styles[case],
                         marker=marker, markevery=interval, ms=2.3)
                amp.plot(0, float(dc["H_abs_over_reference"]), marker=marker, color=color, mfc="white", ms=3.3)
                phase.plot(frequencies, phase_values, color=color, linestyle=styles[case],
                           marker=marker, markevery=interval, ms=2.3)
        for limit in (-settings["phase_tolerance_deg"], settings["phase_tolerance_deg"]):
            phase.axhline(limit, color="0.55", lw=0.65, ls=":", zorder=0)

        amp.set(xlabel="Frequency (Hz)", ylabel=r"$|H_i(f)|/|H_{y,\mathrm{ref}}(0)|$", xlim=(-1, 41), ylim=(0, None))
        phase.set(xlabel="Frequency (Hz)", ylabel="Phase difference from DC (°)", xlim=(1, 41))
        amp.set_xticks([0, 10, 20, 30, 40])
        amp.set_xticklabels(["0 (DC)", "10", "20", "30", "40"])
        phase.set_xticks([1, 10, 20, 30, 40])

        shown = 0
        for case, color in zip(linear_cases, CASE_COLORS):
            rows = sorted((row for row in taylor if row["case"] == case and row["sensor_id"] == reps[case]),
                          key=lambda row: float(row["stress_multiplier"]))
            x = np.array([float(row["rho_tested"]) for row in rows])
            y = 100 * np.array([float(row["relative_rms_residual"]) for row in rows])
            positive = (x > 0) & (y > 0) & np.isfinite(y)
            if positive.any():
                shown += 1
                lin.plot(np.where(positive, x, np.nan), np.where(positive, y, np.nan), color=color,
                         linestyle=styles[case], marker=".", ms=3, label=f"{_case_label(case)}, ch. {reps[case]}")
                if positive[0]:
                    lin.plot(x[0], y[0], marker="o", mfc="white", color=color, ms=4, zorder=3)
        lin.axhline(100 * settings["linearity_tolerance_fraction"], color="0.55", lw=0.65, ls=":", label="Report threshold")
        if shown:
            lin.set(xscale="log", yscale="log")
            current = Line2D([], [], color="0.25", ls="none", marker="o", ms=4, mfc="white", label="Original input ($s=1$)")
            handles, _ = lin.get_legend_handles_labels()
            lin.legend(handles=[*handles, current], loc="upper left", frameon=True, framealpha=0.95,
                       edgecolor="none", ncols=2, columnspacing=0.9)
        else:
            lin.text(0.5, 0.45, "Relative error undefined for the selected channels",
                     transform=lin.transAxes, ha="center", va="center")
        lin.set(xlabel=r"Peak neural field / linewidth, $s\Vert\hat{\mathbf{b}}\Vert_2/\Delta B_{\rm HWHM}$",
                ylabel="Static Taylor relative RMS error (%)")
        for label, axis in zip("abc", (amp, phase, lin)):
            axis.set_title(f"({label})", loc="left", fontweight="bold", fontsize=8, pad=3)
            axis.grid(axis="y", color="0.90", lw=0.45)
            axis.set_axisbelow(True)
        stem = "Figure_S1" if manifest["mode"] == "full" else "S1_smoke_preview"
        if manifest["mode"] == "smoke":
            fig.suptitle("SMOKE CHECK — reduced grid", fontsize=8)
        fig.savefig(figure_dir / f"{stem}.pdf", metadata={"Title": stem})
        fig.savefig(figure_dir / f"{stem}.png", dpi=600)
        plt.close(fig)
