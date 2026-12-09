from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter


# 输入来自信号/SNR 扫描结果；输出同时提供可编辑矢量图和高分辨率位图。
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

INPUT_CSV_NAME = (
    "07_simulation_results_Bres0to20_step1_Gzz10_fixed_"
    "SignalSNR_M128_K500_LinearTrueGT_AlgebraicSteadyState_"
    "DynamicHWHM_LongFilter12s_Center6s_Noise15fTperSqrtHz.csv"
)

OUTPUT_STEM = (
    "07_effective_signal_snr_Bres0to20_Gzz10_"
    "TwoPanel_JournalStyle_AI"
)
OUTPUT_PDF = PROJECT_ROOT / f"{OUTPUT_STEM}.pdf"
OUTPUT_SVG = PROJECT_ROOT / f"{OUTPUT_STEM}.svg"
OUTPUT_PNG = PROJECT_ROOT / f"{OUTPUT_STEM}.png"

REQUIRED_DATA_COLUMNS = (
    "B_res_nT",
    "SIGNAL_RMS_FILTERED_fT",
    "NOISE_RMS_FILTERED_MEAN_fT",
    "SNR_DB_MEAN",
)
OPTIONAL_FILTER_COLUMNS = (
    "GZZ_grad_nT_per_m",
    "M_CHANNELS",
)

EXPECTED_B_RES_NT = np.arange(0.0, 21.0, 1.0)
FIGURE_WIDTH_MM = 180.0
FIGURE_HEIGHT_MM = 116.0
MM_TO_INCH = 1.0 / 25.4


# 统一字体、刻度、线宽和矢量字体设置，避免不同输出格式出现样式偏差。
def configure_journal_style():
    """Configure a restrained, vector-friendly physical-science figure style."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "DejaVu Serif",
            ],
            "font.size": 9.0,
            "axes.labelsize": 10.0,
            "axes.linewidth": 0.85,
            "axes.unicode_minus": True,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "figure-07-two-panel-journal-style",
            "text.usetex": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
        }
    )


# 优先从项目根目录定位数据，并对列类型、筛选条件和残余场序列进行完整校验。
def locate_input_csv():
    """Locate the saved Code 07 results, preferring the project root."""
    candidates = [
        PROJECT_ROOT / INPUT_CSV_NAME,
        SCRIPT_DIR / INPUT_CSV_NAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    attempted = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Could not find the required Figure 7 results CSV. "
        "The following paths were checked:\n"
        f"{attempted}"
    )


def load_and_validate_data(csv_path):
    """Load only needed data and validate the complete Gzz=10, M=128 sweep."""
    csv_path = Path(csv_path).resolve()
    header = pd.read_csv(csv_path, nrows=0)
    missing = [
        column for column in REQUIRED_DATA_COLUMNS if column not in header.columns
    ]
    if missing:
        raise RuntimeError(
            f"Required plotting columns are missing from {csv_path}: {missing}"
        )

    columns_to_read = list(REQUIRED_DATA_COLUMNS)
    columns_to_read.extend(
        column
        for column in OPTIONAL_FILTER_COLUMNS
        if column in header.columns
    )
    data = pd.read_csv(csv_path, usecols=columns_to_read)

    for column in columns_to_read:
        try:
            data[column] = pd.to_numeric(data[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Column {column!r} contains non-numeric data in {csv_path}."
            ) from exc

    if "GZZ_grad_nT_per_m" in data.columns:
        gradient = data["GZZ_grad_nT_per_m"].to_numpy(dtype=float)
        data = data.loc[np.isclose(gradient, 10.0, rtol=0.0, atol=1e-9)]

    if "M_CHANNELS" in data.columns:
        channels = data["M_CHANNELS"].to_numpy(dtype=float)
        data = data.loc[np.isclose(channels, 128.0, rtol=0.0, atol=1e-9)]

    if data.empty:
        raise RuntimeError(
            "No rows remain after applying the optional Gzz=10 nT/m and "
            "M_CHANNELS=128 filters."
        )

    data = data.sort_values("B_res_nT", kind="mergesort").reset_index(drop=True)
    b_res_nT = data["B_res_nT"].to_numpy(dtype=float)

    if pd.Series(b_res_nT).duplicated().any():
        duplicate_values = np.unique(
            b_res_nT[pd.Series(b_res_nT).duplicated(keep=False).to_numpy()]
        )
        raise RuntimeError(
            "B_res_nT must contain unique values after filtering; duplicates "
            f"found: {duplicate_values.tolist()}"
        )

    plot_values = data.loc[:, REQUIRED_DATA_COLUMNS].to_numpy(dtype=float)
    if not np.all(np.isfinite(plot_values)):
        bad_locations = np.argwhere(~np.isfinite(plot_values))
        details = [
            (
                int(row_index),
                REQUIRED_DATA_COLUMNS[int(column_index)],
            )
            for row_index, column_index in bad_locations[:10]
        ]
        raise RuntimeError(
            "Plotting data contain NaN or Inf values. "
            f"First invalid locations (row, column): {details}"
        )

    if b_res_nT.size != EXPECTED_B_RES_NT.size:
        raise RuntimeError(
            f"Expected 21 residual-field points (0, 1, ..., 20 nT), "
            f"but found {b_res_nT.size} after filtering."
        )

    if not np.all(np.diff(b_res_nT) > 0.0):
        raise RuntimeError(
            "B_res_nT is not strictly increasing after sorting and validation."
        )

    if not np.isclose(b_res_nT[0], 0.0, rtol=0.0, atol=1e-9) or not np.isclose(
        b_res_nT[-1], 20.0, rtol=0.0, atol=1e-9
    ):
        raise RuntimeError(
            "Residual-field data do not cover the required 0--20 nT range; "
            f"found {b_res_nT[0]:g}--{b_res_nT[-1]:g} nT."
        )

    if not np.allclose(
        b_res_nT,
        EXPECTED_B_RES_NT,
        rtol=0.0,
        atol=1e-9,
    ):
        raise RuntimeError(
            "Residual-field values must be exactly 0, 1, ..., 20 nT after "
            f"sorting; found {b_res_nT.tolist()}."
        )

    signal_rms_fT = data["SIGNAL_RMS_FILTERED_fT"].to_numpy(dtype=float)
    noise_rms_mean_fT = data["NOISE_RMS_FILTERED_MEAN_fT"].to_numpy(dtype=float)
    snr_db_mean = data["SNR_DB_MEAN"].to_numpy(dtype=float)
    return b_res_nT, signal_rms_fT, noise_rms_mean_fT, snr_db_mean


# 坐标格式化与双面板绘制逻辑集中处理，保证两个指标共享一致的横轴表达。
def plain_half_step_formatter(value, _position):
    """Format half-step ticks compactly and suppress negative zero."""
    if np.isclose(value, 0.0, rtol=0.0, atol=1e-10):
        return "0"
    nearest_integer = round(value)
    if np.isclose(value, nearest_integer, rtol=0.0, atol=1e-10):
        return f"{nearest_integer:d}"
    return f"{value:.1f}"


def plot_signal_snr_results(
    b_res_nT,
    signal_rms_fT,
    noise_rms_mean_fT,
    snr_db_mean,
    pdf_path,
    svg_path,
    png_path,
):
    """Create and save the two-panel signal/noise and SNR figure."""
    arrays = [
        np.asarray(values, dtype=float)
        for values in (
            b_res_nT,
            signal_rms_fT,
            noise_rms_mean_fT,
            snr_db_mean,
        )
    ]
    if any(values.shape != (21,) for values in arrays):
        shapes = [values.shape for values in arrays]
        raise RuntimeError(
            "All four plotting arrays must have shape (21,); "
            f"received {shapes}."
        )
    if not all(np.all(np.isfinite(values)) for values in arrays):
        raise RuntimeError("All plotting arrays must contain only finite values.")

    b_res_nT, signal_rms_fT, noise_rms_mean_fT, snr_db_mean = arrays
    print(
        "Signal RMS range: "
        f"{np.min(signal_rms_fT):.3f}--{np.max(signal_rms_fT):.3f} fT"
    )
    print(
        "Noise RMS range: "
        f"{np.min(noise_rms_mean_fT):.3f}--{np.max(noise_rms_mean_fT):.3f} fT"
    )

    amplitude_values = np.concatenate(
        [
            np.asarray(signal_rms_fT, dtype=float),
            np.asarray(noise_rms_mean_fT, dtype=float),
        ]
    )
    amplitude_min = float(np.min(amplitude_values))
    amplitude_max = float(np.max(amplitude_values))
    if not np.isfinite(amplitude_min) or not np.isfinite(amplitude_max):
        raise RuntimeError("Amplitude data contain NaN or Inf.")
    if amplitude_max <= amplitude_min:
        raise RuntimeError(
            "Amplitude-axis range is invalid: "
            f"minimum={amplitude_min}, maximum={amplitude_max}."
        )

    amplitude_ymin = 10.0
    amplitude_ymax = max(
        100.0,
        float(np.ceil((amplitude_max * 1.08) / 10.0) * 10.0),
    )
    amplitude_ticks = np.arange(
        20.0,
        amplitude_ymax + 0.1,
        20.0,
    )

    if np.any(noise_rms_mean_fT < amplitude_ymin) or np.any(
        noise_rms_mean_fT > amplitude_ymax
    ):
        raise RuntimeError(
            "Filtered-noise curve lies outside the selected amplitude-axis range."
        )

    pdf_path = Path(pdf_path).resolve()
    svg_path = Path(svg_path).resolve()
    png_path = Path(png_path).resolve()

    configure_journal_style()
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        sharex=True,
        figsize=(
            FIGURE_WIDTH_MM * MM_TO_INCH,
            FIGURE_HEIGHT_MM * MM_TO_INCH,
        ),
        constrained_layout=False,
        facecolor="white",
    )
    fig.subplots_adjust(
        left=0.125,
        right=0.985,
        bottom=0.125,
        top=0.965,
        hspace=0.14,
    )
    ax_a, ax_b = axes

    signal_color = "#0072B2"
    noise_color = "#666666"
    snr_color = "#D55E00"

    signal_line = ax_a.plot(
        b_res_nT,
        signal_rms_fT,
        color=signal_color,
        linestyle="-",
        linewidth=1.7,
        marker="o",
        markersize=5.2,
        markerfacecolor="white",
        markeredgecolor=signal_color,
        markeredgewidth=1.05,
        solid_capstyle="round",
        solid_joinstyle="round",
        label="Effective MEG signal",
        zorder=3,
    )[0]
    noise_line = ax_a.plot(
        b_res_nT,
        noise_rms_mean_fT,
        color=noise_color,
        linestyle=(0, (5, 3)),
        linewidth=1.7,
        marker="s",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor=noise_color,
        markeredgewidth=1.05,
        dash_capstyle="butt",
        solid_capstyle="round",
        solid_joinstyle="round",
        label="Filtered sensor noise",
        clip_on=True,
        zorder=4,
    )[0]
    ax_a.set_ylabel("RMS amplitude (fT)")
    ax_a.set_ylim(amplitude_ymin, amplitude_ymax)
    ax_a.yaxis.set_major_locator(FixedLocator(amplitude_ticks))
    plain_y_formatter = ScalarFormatter(useOffset=False)
    plain_y_formatter.set_scientific(False)
    ax_a.yaxis.set_major_formatter(plain_y_formatter)
    ax_a.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_a.yaxis.get_offset_text().set_visible(False)
    legend_a = ax_a.legend(
        loc="lower left",
        ncol=2,
        frameon=False,
        handlelength=2.5,
        handletextpad=0.55,
        columnspacing=1.35,
        borderaxespad=0.45,
    )
    ax_a.text(
        -0.105,
        1.035,
        "(a)",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        clip_on=False,
    )

    snr_reference_line = ax_b.axhline(
        0.0,
        color="0.35",
        linestyle=(0, (4, 3)),
        linewidth=0.9,
        zorder=1,
    )
    snr_line = ax_b.plot(
        b_res_nT,
        snr_db_mean,
        color=snr_color,
        linestyle="-",
        linewidth=1.7,
        marker="D",
        markersize=5.2,
        markerfacecolor="white",
        markeredgecolor=snr_color,
        markeredgewidth=1.05,
        solid_capstyle="round",
        solid_joinstyle="round",
        label="Array-level SNR",
        zorder=3,
    )[0]
    ax_b.set_ylabel("SNR (dB)")
    ax_b.set_xlabel("Residual magnetic field magnitude (nT)")
    ax_b.set_ylim(-17.5, 1.0)
    ax_b.yaxis.set_major_locator(
        FixedLocator([-17.5, -15.0, -12.5, -10.0, -7.5, -5.0, -2.5, 0.0])
    )
    ax_b.yaxis.set_major_formatter(FuncFormatter(plain_half_step_formatter))
    legend_b = ax_b.legend(
        loc="lower left",
        ncol=1,
        frameon=False,
        handlelength=2.5,
        handletextpad=0.55,
        columnspacing=1.35,
        borderaxespad=0.45,
    )
    ax_b.text(
        -0.105,
        1.035,
        "(b)",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        clip_on=False,
    )

    for ax in axes:
        ax.set_xlim(0.0, 20.0)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 5.0, 10.0, 15.0, 20.0]))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: f"{int(round(value))}")
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.grid(
            axis="y",
            which="major",
            linestyle=(0, (1.5, 2.5)),
            linewidth=0.5,
            color="0.80",
            alpha=0.75,
            zorder=0,
        )
        ax.tick_params(
            axis="both",
            which="major",
            direction="in",
            top=True,
            right=True,
            length=4.0,
            width=0.8,
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.85)

    ax_a.tick_params(axis="x", labelbottom=False)
    fig.align_ylabels(axes)

    a_ylim = ax_a.get_ylim()
    if np.min(signal_rms_fT) < a_ylim[0] or np.max(signal_rms_fT) > a_ylim[1]:
        raise RuntimeError("Effective MEG signal is outside subplot (a) y limits.")
    if (
        np.min(noise_rms_mean_fT) < a_ylim[0]
        or np.max(noise_rms_mean_fT) > a_ylim[1]
    ):
        raise RuntimeError("Filtered sensor noise is outside subplot (a) y limits.")

    if list(ax_a.get_lines()) != [signal_line, noise_line]:
        raise RuntimeError("Subplot (a) must contain exactly two data curves.")
    if list(ax_b.get_lines()) != [snr_reference_line, snr_line]:
        raise RuntimeError(
            "Subplot (b) must contain one SNR curve and one 0 dB reference line."
        )

    legend_a_labels = [text.get_text() for text in legend_a.get_texts()]
    legend_b_labels = [text.get_text() for text in legend_b.get_texts()]
    if legend_a_labels != [
        "Effective MEG signal",
        "Filtered sensor noise",
    ]:
        raise RuntimeError(
            f"Unexpected subplot (a) legend labels: {legend_a_labels}"
        )
    if legend_b_labels != ["Array-level SNR"]:
        raise RuntimeError(
            f"Unexpected subplot (b) legend labels: {legend_b_labels}"
        )

    for output_path in (pdf_path, svg_path, png_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        pdf_path,
        format="pdf",
        facecolor="white",
        transparent=False,
    )
    fig.savefig(
        svg_path,
        format="svg",
        facecolor="white",
        transparent=False,
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=600,
        facecolor="white",
        transparent=False,
    )
    plt.close(fig)

    for output_path in (pdf_path, svg_path, png_path):
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"Figure export failed or is empty: {output_path}")
        print(output_path)


# 绘图入口只读取已保存结果，不重新运行前向模型或蒙特卡洛仿真。
def main():
    input_csv = locate_input_csv()
    data = load_and_validate_data(input_csv)
    plot_signal_snr_results(
        *data,
        pdf_path=OUTPUT_PDF,
        svg_path=OUTPUT_SVG,
        png_path=OUTPUT_PNG,
    )


if __name__ == "__main__":
    main()
