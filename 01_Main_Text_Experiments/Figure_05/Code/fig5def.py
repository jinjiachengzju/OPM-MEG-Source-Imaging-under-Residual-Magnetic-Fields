import os
import re
import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

from scipy.signal import butter, sosfiltfilt as scipy_sosfiltfilt
from tqdm import tqdm

try:
    import cupy as cp

    if cp.cuda.runtime.getDeviceCount() < 1:
        cp = None
except Exception:
    cp = None

USE_GPU = cp is not None
xp = cp if USE_GPU else np

try:
    if USE_GPU:
        from cupyx.scipy.signal import sosfiltfilt as gpu_sosfiltfilt
    else:
        gpu_sosfiltfilt = None
except Exception:
    gpu_sosfiltfilt = None

GPU_FILTER_AVAILABLE = USE_GPU and gpu_sosfiltfilt is not None


# 优先在 GPU 上执行批量运算，并在统计、绘图或写盘前转换回 NumPy 数组。
def to_cpu(array):
    if USE_GPU and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return array


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.forward_model.bloch_ground_truth import calc_dynamic_q_rtotal_vec
from src.forward_model.mismatch_builder import build_L_gain, build_L_ideal, build_L_true
from src.forward_model.physics_matrix import calc_Gx_to_y, calc_Gy, calc_Gz_to_y, calc_gi
from src.inverse_solver.solvers import LCMVSolver


# 版本、几何、采样和蒙特卡洛参数集中定义，定位与波形恢复共享同一实验基准。
SCRIPT_VERSION = (
    "06-waveform-only-v7-mean-localization-error-"
    "illustrator-ready-20260724"
)

R_HEAD = 0.10
R_SENSORS = 0.11
GRID_SPACING = 0.008
DIPOLE_MOMENT = 10e-9

SCRIPT_NUMBER = "06"
ETA = 0.5
FS = 500
K_TRIALS = 500
SEED = 20260601
N_BOOTSTRAP = 10000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED = SEED + 1
LCMV_REG = 0.05

FILTER_TOTAL_DURATION_S = 12.0
FILTER_EDGE_BUFFER_S = 3.0
ANALYSIS_DURATION_S = 6.0
WAVEFORM_DISPLAY_DURATION_S = 0.5

FILTER_LOW_HZ = 1.0
FILTER_HIGH_HZ = 40.0
FILTER_ORDER = 4
FILTER_METHOD = (
    "12s_long_record_sosfiltfilt_center6s_analysis_"
    "center0p5s_waveform_display"
)
MC_BATCH_SIZE = 2

N_FILTER_SAMPLES = int(round(FS * FILTER_TOTAL_DURATION_S))
N_ANALYSIS_SAMPLES = int(round(FS * ANALYSIS_DURATION_S))
N_WAVEFORM_DISPLAY_SAMPLES = int(round(FS * WAVEFORM_DISPLAY_DURATION_S))

ANALYSIS_CROP_START_SAMPLE = int(round(FS * FILTER_EDGE_BUFFER_S))
ANALYSIS_CROP_STOP_SAMPLE = ANALYSIS_CROP_START_SAMPLE + N_ANALYSIS_SAMPLES
WAVEFORM_CROP_START_IN_ANALYSIS = (
    N_ANALYSIS_SAMPLES - N_WAVEFORM_DISPLAY_SAMPLES
) // 2
WAVEFORM_CROP_STOP_IN_ANALYSIS = (
    WAVEFORM_CROP_START_IN_ANALYSIS + N_WAVEFORM_DISPLAY_SAMPLES
)
WAVEFORM_CROP_START_ABSOLUTE = (
    ANALYSIS_CROP_START_SAMPLE + WAVEFORM_CROP_START_IN_ANALYSIS
)
WAVEFORM_CROP_STOP_ABSOLUTE = (
    ANALYSIS_CROP_START_SAMPLE + WAVEFORM_CROP_STOP_IN_ANALYSIS
)


# 波形在真实源网格点按已知切向方向恢复，并通过符号对齐保证跨试验平均可比。
WAVEFORM_LOCATION_MODE = "true_source"
WAVEFORM_RECOVERY_MODE = "scalar_fixed_orientation"


# 协方差、基线区间和 Gram 正则参数共同控制 LCMV 波形估计的数值稳定性。
WAVEFORM_COVARIANCE_MODE = "analytic_white_noise"
WAVEFORM_BASELINE_DURATION_S = 5.0
WAVEFORM_SIGN_ALIGNMENT_EDGE_EXCLUSION_MS = 50.0
WAVEFORM_PLOT_TMIN_MS = 0.0
WAVEFORM_PLOT_TMAX_MS = 200.0
WAVEFORM_GRAM_REG = 1e-10
WAVEFORM_SIGN_ALIGN = True


# 绘图尺寸以毫米定义，并保留文本与线条的矢量可编辑性，便于期刊排版。
MM_TO_INCH = 1.0 / 25.4
FIGURE_WIDTH_MM = 90.0
FIGURE_HEIGHT_MM = 115.0
PANEL_WIDTH_MM = 90.0
PANEL_HEIGHT_MM = 42.0
FIGURE_DPI = 600
PLOT_TRUE_LINEWIDTH = 1.15
PLOT_RECOVERED_LINEWIDTH = 1.50
PLOT_TRUE_LINESTYLE = (0, (4.5, 2.6))
PLOT_ZERO_LINEWIDTH = 0.55
PLOT_ZERO_COLOR = "0.82"
PLOT_COLORS = {
    "ideal": "#0072B2",
    "gain": "#D55E00",
    "true": "#009E73",
}
COMBINED_SUBPLOTS_ADJUST = {
    "left": 0.205,
    "right": 0.985,
    "bottom": 0.095,
    "top": 0.915,
    "hspace": 0.25,
}
PANEL_SUBPLOTS_ADJUST = {
    "left": 0.205,
    "right": 0.985,
    "bottom": 0.205,
    "top": 0.845,
}

# 动态线宽来自 COMSOL 局部场下的自洽稳态解，作为完整修正前向模型的通道参数。
GROUND_TRUTH_MODEL = "linear_true_algebraic_dynamic_hwhm"
BLOCH_Q_CONST = 1.0
BLOCH_GAMMA_RAD_PER_T = 2 * np.pi * 28e9
BLOCH_TSE = 1.261e-5
BLOCH_T2_ALLBUT_RSE = 7.2535e-4
BLOCH_NUCLEAR_SPIN = 1.5
BLOCH_P0_TARGET = 0.8
BLOCH_RPUMP_RATE = BLOCH_P0_TARGET / BLOCH_T2_ALLBUT_RSE
DELTA_B_HWHM_MODE = (
    "channelwise_algebraic_self_consistent_"
    "Rtotal_ss_over_gamma_no_fixed_linewidth"
)

ALGEBRAIC_SOLVER_MAX_ITER = 100
ALGEBRAIC_SOLVER_ATOL = 1e-10
ALGEBRAIC_SOLVER_RTOL = 1e-8
ALGEBRAIC_SOLVER_DAMPING = 0.5
ALGEBRAIC_SOLVER_MODE = "batched_self_consistent_3x3"
ALGEBRAIC_RESIDUAL_THRESHOLD = 1e-8

NOISE_ASD_FT_PER_SQRT_HZ = 15.0
NOISE_ASD_T_PER_SQRT_HZ = NOISE_ASD_FT_PER_SQRT_HZ * 1e-15


NOISE_STD_T = NOISE_ASD_T_PER_SQRT_HZ * np.sqrt(FS / 2.0)

if not np.isfinite(NOISE_STD_T) or NOISE_STD_T <= 0.0:
    raise RuntimeError("The time-domain noise standard deviation must be positive and finite.")

noise_asd_check = NOISE_STD_T * np.sqrt(2.0 / FS)
if not np.isclose(
    noise_asd_check,
    NOISE_ASD_T_PER_SQRT_HZ,
    rtol=1e-12,
    atol=0.0,
):
    raise RuntimeError("Noise ASD/sample-STD conversion is inconsistent.")

M_CHANNELS = 128
ENVIRONMENT_NAME = "COMSOL_five_layer_one_end_closed_theta5deg"
COMSOL_THETA_AX_DEG = 5.0
COMSOL_ENV_FILENAME = "sensor_B_local_M128_theta5deg.csv"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")

OUTPUT_SUMMARY_CSV = os.path.join(
    PROJECT_ROOT,
    (
        "06_COMSOL_theta5deg_LCMV_localization_and_waveform_M128_K500_"
        "DynamicHWHM_LongFilter12s_Center6s_WaveformCenter0p5s_"
        "Noise15fTperSqrtHz_MeanLocalizationError_"
        "WaveformOnly_IllustratorReady_v7_summary.csv"
    ),
)
OUTPUT_TRIAL_CSV = os.path.join(
    PROJECT_ROOT,
    (
        "06_COMSOL_theta5deg_localization_trials_LongFilter12s_Center6s_"
        "WaveformCenter0p5s_Noise15fTperSqrtHz_"
        "MeanLocalizationError_WaveformOnly_IllustratorReady_v7.csv"
    ),
)
OUTPUT_WAVEFORM_CSV = os.path.join(
    PROJECT_ROOT,
    (
        "06_COMSOL_theta5deg_waveform_summary_LongFilter12s_Center6s_"
        "WaveformCenter0p5s_Noise15fTperSqrtHz_"
        "MeanLocalizationError_WaveformOnly_IllustratorReady_v7.csv"
    ),
)
OUTPUT_WAVEFORM_NPZ = os.path.join(
    PROJECT_ROOT,
    (
        "06_COMSOL_theta5deg_waveform_trials_LongFilter12s_Center6s_"
        "WaveformCenter0p5s_Noise15fTperSqrtHz_"
        "MeanLocalizationError_WaveformOnly_IllustratorReady_v7.npz"
    ),
)
FIGURE_BASENAME = (
    "06_COMSOL_theta5deg_waveform_recovery_three_models_"
    "WaveformOnly_LongFilter12s_Center6s_WaveformCenter0p5s_"
    "Noise15fTperSqrtHz_MeanLocalizationError_IllustratorReady_v7"
)
OUTPUT_FIGURE_PNG = os.path.join(
    PROJECT_ROOT,
    f"{FIGURE_BASENAME}.png",
)
OUTPUT_FIGURE_PDF = os.path.join(
    PROJECT_ROOT,
    f"{FIGURE_BASENAME}.pdf",
)
OUTPUT_FIGURE_SVG = os.path.join(
    PROJECT_ROOT,
    f"{FIGURE_BASENAME}.svg",
)
OUTPUT_PANEL_PATHS = {
    "ideal": {
        "svg": os.path.join(
            PROJECT_ROOT,
            "06_COMSOL_theta5deg_panel_a_ideal_"
            "MeanLocalizationError_IllustratorReady_v7.svg",
        ),
        "pdf": os.path.join(
            PROJECT_ROOT,
            "06_COMSOL_theta5deg_panel_a_ideal_"
            "MeanLocalizationError_IllustratorReady_v7.pdf",
        ),
    },
    "gain": {
        "svg": os.path.join(
            PROJECT_ROOT,
            "06_COMSOL_theta5deg_panel_b_gain_only_"
            "MeanLocalizationError_IllustratorReady_v7.svg",
        ),
        "pdf": os.path.join(
            PROJECT_ROOT,
            "06_COMSOL_theta5deg_panel_b_gain_only_"
            "MeanLocalizationError_IllustratorReady_v7.pdf",
        ),
    },
    "true": {
        "svg": os.path.join(
            PROJECT_ROOT,
            "06_COMSOL_theta5deg_panel_c_residual_field_aware_"
            "MeanLocalizationError_IllustratorReady_v7.svg",
        ),
        "pdf": os.path.join(
            PROJECT_ROOT,
            "06_COMSOL_theta5deg_panel_c_residual_field_aware_"
            "MeanLocalizationError_IllustratorReady_v7.pdf",
        ),
    },
}

t_filter_vec = np.arange(N_FILTER_SAMPLES, dtype=float) / FS
t_filter_vec_xp = xp.asarray(t_filter_vec)
t_analysis_vec = np.arange(N_ANALYSIS_SAMPLES, dtype=float) / FS
t_waveform_display_vec = (
    np.arange(N_WAVEFORM_DISPLAY_SAMPLES, dtype=float) / FS
)

sos = butter(
    FILTER_ORDER,
    [FILTER_LOW_HZ, FILTER_HIGH_HZ],
    btype="bandpass",
    fs=FS,
    output="sos",
)
sos_xp = xp.asarray(sos) if GPU_FILTER_AVAILABLE else sos

np.random.seed(SEED)
if USE_GPU:
    cp.random.seed(SEED)


# 时域辅助函数负责配置校验、带通滤波和中心分析窗口裁剪。
def validate_time_domain_configuration():
    expected_values = {
        "K_TRIALS": (K_TRIALS, 500),
        "N_FILTER_SAMPLES": (N_FILTER_SAMPLES, 6000),
        "N_ANALYSIS_SAMPLES": (N_ANALYSIS_SAMPLES, 3000),
        "N_WAVEFORM_DISPLAY_SAMPLES": (N_WAVEFORM_DISPLAY_SAMPLES, 250),
        "ANALYSIS_CROP_START_SAMPLE": (ANALYSIS_CROP_START_SAMPLE, 1500),
        "ANALYSIS_CROP_STOP_SAMPLE": (ANALYSIS_CROP_STOP_SAMPLE, 4500),
        "WAVEFORM_CROP_START_IN_ANALYSIS": (
            WAVEFORM_CROP_START_IN_ANALYSIS,
            1375,
        ),
        "WAVEFORM_CROP_STOP_IN_ANALYSIS": (
            WAVEFORM_CROP_STOP_IN_ANALYSIS,
            1625,
        ),
        "WAVEFORM_CROP_START_ABSOLUTE": (WAVEFORM_CROP_START_ABSOLUTE, 2875),
        "WAVEFORM_CROP_STOP_ABSOLUTE": (WAVEFORM_CROP_STOP_ABSOLUTE, 3125),
    }
    for name, (actual, expected) in expected_values.items():
        if actual != expected:
            raise RuntimeError(f"{name}={actual!r}; expected {expected!r}.")

    time_checks = (
        ("t_filter_vec[0]", t_filter_vec[0], 0.0),
        ("t_filter_vec[-1]", t_filter_vec[-1], 11.998),
        ("t_analysis_vec[0]", t_analysis_vec[0], 0.0),
        ("t_analysis_vec[-1]", t_analysis_vec[-1], 5.998),
        ("t_waveform_display_vec[0]", t_waveform_display_vec[0], 0.0),
        ("t_waveform_display_vec[-1]", t_waveform_display_vec[-1], 0.498),
    )
    for name, actual, expected in time_checks:
        if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"{name}={actual!r}; expected {expected!r}.")


def validate_output_prefix(*output_paths):
    expected_prefix = f"{SCRIPT_NUMBER}_"
    for path in output_paths:
        basename = os.path.basename(path)
        if not basename.startswith(expected_prefix):
            raise RuntimeError(
                f"{basename!r} must start with {expected_prefix!r}."
            )


def bandpass_filter(data):
    if data.shape[-1] < 2:
        raise ValueError("The filter time axis must contain at least two samples.")
    if GPU_FILTER_AVAILABLE:
        return gpu_sosfiltfilt(sos_xp, data, axis=-1)
    if USE_GPU:
        filtered_cpu = scipy_sosfiltfilt(
            sos,
            to_cpu(data),
            axis=-1,
        )
        return xp.asarray(filtered_cpu)
    return scipy_sosfiltfilt(sos, data, axis=-1)


def crop_central_analysis_6s(filtered_long):
    cropped = filtered_long[
        ...,
        ANALYSIS_CROP_START_SAMPLE:ANALYSIS_CROP_STOP_SAMPLE,
    ]
    if cropped.shape[-1] != N_ANALYSIS_SAMPLES:
        raise RuntimeError(
            "Unexpected 6-s analysis length: "
            f"{cropped.shape[-1]}, expected {N_ANALYSIS_SAMPLES}."
        )
    cropped_cpu = np.asarray(to_cpu(cropped))
    if not np.all(np.isfinite(cropped_cpu)):
        raise RuntimeError("Central 6-s analysis data contain NaN or Inf.")
    return cropped


def crop_center_waveform_0p5s(analysis_data_6s):
    cropped = analysis_data_6s[
        ...,
        WAVEFORM_CROP_START_IN_ANALYSIS:WAVEFORM_CROP_STOP_IN_ANALYSIS,
    ]
    if cropped.shape[-1] != N_WAVEFORM_DISPLAY_SAMPLES:
        raise RuntimeError(
            "Unexpected waveform display length: "
            f"{cropped.shape[-1]}, expected {N_WAVEFORM_DISPLAY_SAMPLES}."
        )
    cropped_cpu = np.asarray(to_cpu(cropped))
    if not np.all(np.isfinite(cropped_cpu)):
        raise RuntimeError("Central 0.5-s waveform data contain NaN or Inf.")
    return cropped


validate_time_domain_configuration()


# 半球源空间、Fibonacci 传感器阵列和解析 Biot–Savart 公式构成基础导联场。
def generate_hemisphere_grid(radius, spacing):
    limit = int(radius / spacing) + 1
    coords = []
    for i in range(-limit, limit):
        for j in range(-limit, limit):
            for k in range(0, limit):
                x, y, z = i * spacing, j * spacing, k * spacing
                r_norm = np.sqrt(x**2 + y**2 + z**2)
                if 0.08 <= r_norm <= 0.09:
                    coords.append([x, y, z])
    return np.array(coords)


def generate_fixed_fibonacci_hemisphere_sensors(M_CHANNELS, R_SENSORS):
    indices = np.arange(M_CHANNELS)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))

    u = (indices + 0.5) / M_CHANNELS
    theta = np.arccos(u)
    phi = (indices * golden_angle) % (2 * np.pi)

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    sensors = np.column_stack(
        (
            R_SENSORS * sin_theta * np.cos(phi),
            R_SENSORS * sin_theta * np.sin(phi),
            R_SENSORS * cos_theta,
        )
    )

    local_y = sensors / R_SENSORS
    local_z = np.column_stack(
        (
            cos_theta * np.cos(phi),
            cos_theta * np.sin(phi),
            -sin_theta,
        )
    )
    local_x = np.column_stack(
        (
            -np.sin(phi),
            np.cos(phi),
            np.zeros(M_CHANNELS),
        )
    )

    return sensors, local_x, local_y, local_z, theta, phi


source_grid = generate_hemisphere_grid(R_HEAD, GRID_SPACING)
N_sources = len(source_grid)

target_coord = np.array([0.04, 0.0, 0.04 * np.sqrt(3)])
distances = np.linalg.norm(source_grid - target_coord, axis=1)
idx = np.argmin(distances)
r_q = source_grid[idx]

t_v_cross = np.cross(r_q, [0, 0, 1])
t_v = t_v_cross if np.linalg.norm(t_v_cross) > 1e-5 else np.array([1.0, 0.0, 0.0])
tangent_vec = t_v / np.linalg.norm(t_v)
sine_wave_long = xp.sin(2.0 * xp.pi * 10.0 * t_filter_vec_xp)


def compute_analytical_L_biot_savart(
    source_grid_xp,
    sensors_xp,
    local_x_xp,
    local_y_xp,
    local_z_xp,
    M_CHANNELS,
    N_sources,
):
    mu0_over_4pi = 1e-7
    R_vec = sensors_xp[:, None, :] - source_grid_xp[None, :, :]
    R_norm = xp.linalg.norm(R_vec, axis=2)
    R3 = R_norm**3
    factor = mu0_over_4pi / R3

    zeros = xp.zeros_like(R3)
    K_x = xp.stack((zeros, -R_vec[:, :, 2] * factor, R_vec[:, :, 1] * factor), axis=2)
    K_y = xp.stack((R_vec[:, :, 2] * factor, zeros, -R_vec[:, :, 0] * factor), axis=2)
    K_z = xp.stack((-R_vec[:, :, 1] * factor, R_vec[:, :, 0] * factor, zeros), axis=2)

    L0x_blocks = xp.stack(
        (
            xp.sum(local_x_xp[:, None, :] * K_x, axis=2),
            xp.sum(local_x_xp[:, None, :] * K_y, axis=2),
            xp.sum(local_x_xp[:, None, :] * K_z, axis=2),
        ),
        axis=2,
    )
    L0y_blocks = xp.stack(
        (
            xp.sum(local_y_xp[:, None, :] * K_x, axis=2),
            xp.sum(local_y_xp[:, None, :] * K_y, axis=2),
            xp.sum(local_y_xp[:, None, :] * K_z, axis=2),
        ),
        axis=2,
    )
    L0z_blocks = xp.stack(
        (
            xp.sum(local_z_xp[:, None, :] * K_x, axis=2),
            xp.sum(local_z_xp[:, None, :] * K_y, axis=2),
            xp.sum(local_z_xp[:, None, :] * K_z, axis=2),
        ),
        axis=2,
    )

    return (
        L0x_blocks.reshape(M_CHANNELS, 3 * N_sources),
        L0y_blocks.reshape(M_CHANNELS, 3 * N_sources),
        L0z_blocks.reshape(M_CHANNELS, 3 * N_sources),
    )


def leadfield_cache_path(M_CHANNELS):
    filename = f"leadfield_M{M_CHANNELS}_grid{GRID_SPACING:.4f}_fixed_fibonacci.npz"
    return os.path.join(CACHE_DIR, filename)


def load_or_compute_leadfield(M_CHANNELS):
    cache_path = leadfield_cache_path(M_CHANNELS)
    if os.path.exists(cache_path):
        cache = np.load(cache_path)
        sensors = cache["sensors"]
        local_x = cache["local_x"]
        local_y = cache["local_y"]
        local_z = cache["local_z"]
        L0x = xp.asarray(cache["L0x"])
        L0y = xp.asarray(cache["L0y"])
        L0z = xp.asarray(cache["L0z"])
        return sensors, local_x, local_y, local_z, L0x, L0y, L0z

    sensors, local_x, local_y, local_z, theta, phi = (
        generate_fixed_fibonacci_hemisphere_sensors(M_CHANNELS, R_SENSORS)
    )
    source_grid_xp = xp.asarray(source_grid)
    sensors_xp = xp.asarray(sensors)
    local_x_xp = xp.asarray(local_x)
    local_y_xp = xp.asarray(local_y)
    local_z_xp = xp.asarray(local_z)

    L0x, L0y, L0z = compute_analytical_L_biot_savart(
        source_grid_xp,
        sensors_xp,
        local_x_xp,
        local_y_xp,
        local_z_xp,
        M_CHANNELS,
        N_sources,
    )

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(
        cache_path,
        L0x=to_cpu(L0x),
        L0y=to_cpu(L0y),
        L0z=to_cpu(L0z),
        sensors=sensors,
        local_x=local_x,
        local_y=local_y,
        local_z=local_z,
        theta=theta,
        phi=phi,
        source_grid=source_grid,
        idx=idx,
        r_q=r_q,
    )
    return sensors, local_x, local_y, local_z, L0x, L0y, L0z


# 读取 COMSOL 场环境时校验通道顺序与局部三轴磁场，保证其与导联场逐行对应。
def resolve_comsol_environment_csv():
    """Resolve the COMSOL local-field CSV without hard-coding one project layout."""
    candidates = []
    env_override = os.environ.get("COMSOL_ENV_CSV", "").strip()
    if env_override:
        candidates.append(os.path.abspath(env_override))

    candidates.extend(
        [
            os.path.join(SCRIPT_DIR, COMSOL_ENV_FILENAME),
            os.path.join(PROJECT_ROOT, COMSOL_ENV_FILENAME),
            os.path.join(PROJECT_ROOT, "data", COMSOL_ENV_FILENAME),
            os.path.join(PROJECT_ROOT, "scripts_7.1", COMSOL_ENV_FILENAME),
            os.path.join(PROJECT_ROOT, "input", COMSOL_ENV_FILENAME),
            os.path.join(PROJECT_ROOT, "comsol", COMSOL_ENV_FILENAME),
        ]
    )

    checked = []
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized in checked:
            continue
        checked.append(normalized)
        if os.path.isfile(normalized):
            return normalized

    checked_text = "\n  - ".join(checked)
    raise FileNotFoundError(
        "Cannot find the COMSOL local-field CSV. Put "
        f"{COMSOL_ENV_FILENAME!r} next to this script or in the project root, "
        "or set the COMSOL_ENV_CSV environment variable. Checked:\n  - "
        f"{checked_text}"
    )


def load_comsol_environment(
    csv_path,
    expected_channels,
    sensors,
    local_x,
    local_y,
    local_z,
):
    """Load, validate, and convert signed local COMSOL fields from nT to T."""
    env = pd.read_csv(csv_path)
    required_columns = {
        "sensor_id",
        "Bx_local_nT",
        "By_local_nT",
        "Bz_local_nT",
    }
    missing = required_columns - set(env.columns)
    if missing:
        raise ValueError(
            f"COMSOL environment file is missing columns: {sorted(missing)}"
        )

    env = env.sort_values("sensor_id").reset_index(drop=True)
    if len(env) != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} COMSOL sensor rows, found {len(env)}."
        )

    expected_ids = np.arange(1, expected_channels + 1)
    sensor_ids = env["sensor_id"].to_numpy()
    if not np.array_equal(sensor_ids, expected_ids):
        raise ValueError(
            f"sensor_id must be exactly 1..{expected_channels} after sorting."
        )

    if "theta_ax_deg" in env.columns:
        theta_values = env["theta_ax_deg"].to_numpy(dtype=float)
        if not np.all(np.isfinite(theta_values)):
            raise ValueError("theta_ax_deg contains NaN or Inf.")
        if not np.allclose(theta_values, COMSOL_THETA_AX_DEG, atol=1e-10, rtol=0.0):
            raise ValueError(
                "The COMSOL file is not the requested theta_ax=5 deg environment; "
                f"found range [{theta_values.min()}, {theta_values.max()}] deg."
            )

    field_nT = env[
        ["Bx_local_nT", "By_local_nT", "Bz_local_nT"]
    ].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(field_nT)):
        raise ValueError("COMSOL local magnetic-field components contain NaN or Inf.")

    
    geometry_tolerance_m = 1e-8
    if {"x_head_m", "y_head_m", "z_head_m"}.issubset(env.columns):
        csv_sensors = env[["x_head_m", "y_head_m", "z_head_m"]].to_numpy(dtype=float)
        max_sensor_error_m = float(np.max(np.linalg.norm(csv_sensors - sensors, axis=1)))
        if max_sensor_error_m > geometry_tolerance_m:
            raise ValueError(
                "COMSOL sensor coordinates do not match the localization array; "
                f"maximum error={max_sensor_error_m:.6e} m."
            )
    else:
        max_sensor_error_m = np.nan

    axis_tolerance = 1e-10
    axis_specs = (
        ("local_x", local_x, ("local_x_X", "local_x_Y", "local_x_Z")),
        ("local_y", local_y, ("local_y_X", "local_y_Y", "local_y_Z")),
        ("local_z", local_z, ("local_z_X", "local_z_Y", "local_z_Z")),
    )
    max_axis_error = 0.0
    for axis_name, expected_axis, columns in axis_specs:
        if set(columns).issubset(env.columns):
            csv_axis = env[list(columns)].to_numpy(dtype=float)
            axis_error = float(np.max(np.linalg.norm(csv_axis - expected_axis, axis=1)))
            max_axis_error = max(max_axis_error, axis_error)
            if axis_error > axis_tolerance:
                raise ValueError(
                    f"COMSOL {axis_name} definitions do not match the localization code; "
                    f"maximum error={axis_error:.6e}."
                )

    bnorm_nT = np.linalg.norm(field_nT, axis=1)
    if "Bnorm_nT" in env.columns:
        csv_norm = env["Bnorm_nT"].to_numpy(dtype=float)
        norm_error_nT = float(np.max(np.abs(csv_norm - bnorm_nT)))
        if norm_error_nT > 1e-8:
            raise ValueError(
                "COMSOL field-magnitude check failed; "
                f"maximum discrepancy={norm_error_nT:.6e} nT."
            )
    else:
        norm_error_nT = np.nan

    stats = {
        "COMSOL_ENV_FILE": os.path.abspath(csv_path),
        "COMSOL_THETA_AX_DEG": COMSOL_THETA_AX_DEG,
        "ENV_BNORM_MEAN_nT": float(np.mean(bnorm_nT)),
        "ENV_BNORM_MIN_nT": float(np.min(bnorm_nT)),
        "ENV_BNORM_MAX_nT": float(np.max(bnorm_nT)),
        "ENV_BNORM_STD_nT": float(np.std(bnorm_nT)),
        "ENV_BX_LOCAL_MEAN_nT": float(np.mean(field_nT[:, 0])),
        "ENV_BY_LOCAL_MEAN_nT": float(np.mean(field_nT[:, 1])),
        "ENV_BZ_LOCAL_MEAN_nT": float(np.mean(field_nT[:, 2])),
        "ENV_MAX_SENSOR_COORD_ERROR_m": max_sensor_error_m,
        "ENV_MAX_LOCAL_AXIS_ERROR": max_axis_error,
        "ENV_MAX_BNORM_CHECK_ERROR_nT": norm_error_nT,
    }

    field_T = field_nT * 1e-9
    return field_T[:, 0], field_T[:, 1], field_T[:, 2], stats, env


def summarize_localization_errors(
    errors,
    model_name,
    bootstrap_indices,
    confidence_level,
):
    """Validate and summarize paired trial-level localization errors.

    Parameters
    ----------
    errors : array-like of shape (K_TRIALS,)
        One non-negative, finite centroid localization error per trial in mm.
    model_name : str
        Model label included in every validation error.
    bootstrap_indices : ndarray of shape (N_BOOTSTRAP, K_TRIALS)
        With-replacement trial indices shared by all three forward models.
    confidence_level : float
        Percentile-bootstrap confidence level, strictly between zero and one.

    Returns
    -------
    dict
        Arithmetic mean, sample SD (ddof=1), SEM, percentile-bootstrap
        confidence limits of the mean, and the validated trial count.
    """
    try:
        errors = np.asarray(errors, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Localization errors for model {model_name!r} cannot be converted "
            "to a numeric array."
        ) from exc

    if errors.ndim != 1:
        raise ValueError(
            f"Localization errors for model {model_name!r} must be "
            f"one-dimensional; got shape {errors.shape}."
        )
    if errors.size != K_TRIALS:
        raise ValueError(
            f"Localization errors for model {model_name!r} contain "
            f"{errors.size} trials; expected K_TRIALS={K_TRIALS}."
        )
    if errors.size < 2:
        raise ValueError(
            f"Localization errors for model {model_name!r} require at least "
            f"two samples; got {errors.size}."
        )
    if not np.all(np.isfinite(errors)):
        raise ValueError(
            f"Localization errors for model {model_name!r} contain NaN or Inf."
        )
    if np.any(errors < 0.0):
        raise ValueError(
            f"Localization errors for model {model_name!r} contain negative "
            f"values; minimum={float(np.min(errors))!r} mm."
        )
    if not np.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"Localization errors for model {model_name!r} received invalid "
            f"confidence_level={confidence_level!r}."
        )

    bootstrap_indices = np.asarray(bootstrap_indices)
    expected_bootstrap_shape = (N_BOOTSTRAP, K_TRIALS)
    if bootstrap_indices.ndim != 2:
        raise ValueError(
            f"Localization errors for model {model_name!r} received "
            f"bootstrap_indices with ndim={bootstrap_indices.ndim}; expected 2."
        )
    if bootstrap_indices.shape != expected_bootstrap_shape:
        raise ValueError(
            f"Localization errors for model {model_name!r} received "
            f"bootstrap_indices shape {bootstrap_indices.shape}; expected "
            f"{expected_bootstrap_shape}."
        )
    if not np.issubdtype(bootstrap_indices.dtype, np.integer):
        raise TypeError(
            f"Localization errors for model {model_name!r} received non-integer "
            f"bootstrap indices with dtype {bootstrap_indices.dtype}."
        )
    if (
        np.min(bootstrap_indices) < 0
        or np.max(bootstrap_indices) >= K_TRIALS
    ):
        raise ValueError(
            f"Localization errors for model {model_name!r} received bootstrap "
            f"indices outside [0, {K_TRIALS - 1}]."
        )

    mean_error = float(np.mean(errors))
    sample_sd = float(np.std(errors, ddof=1))
    sem_error = float(sample_sd / np.sqrt(errors.size))

    bootstrap_means = np.empty(N_BOOTSTRAP, dtype=np.float64)
    bootstrap_batch_size = 1000
    for start in range(0, N_BOOTSTRAP, bootstrap_batch_size):
        stop = min(start + bootstrap_batch_size, N_BOOTSTRAP)
        bootstrap_means[start:stop] = np.mean(
            errors[bootstrap_indices[start:stop]],
            axis=1,
        )

    alpha = 1.0 - confidence_level
    ci_low = float(
        np.percentile(bootstrap_means, 100.0 * alpha / 2.0)
    )
    ci_high = float(
        np.percentile(
            bootstrap_means,
            100.0 * (1.0 - alpha / 2.0),
        )
    )

    statistics = {
        "mean_mm": mean_error,
        "sd_mm": sample_sd,
        "sem_mm": sem_error,
        "ci_low_mm": ci_low,
        "ci_high_mm": ci_high,
        "n_trials": int(errors.size),
    }
    for statistic_name, value in statistics.items():
        if not np.isfinite(value):
            raise RuntimeError(
                f"Localization statistic {statistic_name!r} for model "
                f"{model_name!r} is not finite: {value!r}."
            )
    if sample_sd < 0.0:
        raise RuntimeError(
            f"Localization sample SD for model {model_name!r} is negative."
        )
    if sem_error < 0.0:
        raise RuntimeError(
            f"Localization SEM for model {model_name!r} is negative."
        )
    if ci_low > ci_high:
        raise RuntimeError(
            f"Localization bootstrap CI for model {model_name!r} is unordered: "
            f"[{ci_low!r}, {ci_high!r}]."
        )
    if statistics["n_trials"] != K_TRIALS:
        raise RuntimeError(
            f"Localization statistic trial count for model {model_name!r} is "
            f"{statistics['n_trials']}; expected {K_TRIALS}."
        )
    return statistics


# 自洽代数求解器计算稳态极化、总弛豫率和逐通道动态半高半宽。
def build_cross_product_matrix(B_local):
    """Return batched C_pb matrices satisfying C_pb @ P == cross(P, B)."""
    B_local = xp.asarray(B_local, dtype=float)
    if B_local.ndim != 2 or B_local.shape[1] != 3:
        raise ValueError(f"B_local must have shape (M, 3), got {B_local.shape}.")

    M_CHANNELS = B_local.shape[0]
    Bx0 = B_local[:, 0]
    By0 = B_local[:, 1]
    Bz0 = B_local[:, 2]
    C_pb = xp.zeros((M_CHANNELS, 3, 3), dtype=float)
    C_pb[:, 0, 1] = Bz0
    C_pb[:, 0, 2] = -By0
    C_pb[:, 1, 0] = -Bz0
    C_pb[:, 1, 2] = Bx0
    C_pb[:, 2, 0] = By0
    C_pb[:, 2, 1] = -Bx0
    return C_pb


def solve_self_consistent_algebraic_baseline(
    Bx0,
    By0,
    Bz0,
    condition_text="condition unspecified",
):
    """Solve all channel baselines as batched self-consistent 3x3 systems."""
    Bx0 = xp.asarray(Bx0, dtype=float).reshape(-1)
    By0 = xp.asarray(By0, dtype=float).reshape(-1)
    Bz0 = xp.asarray(Bz0, dtype=float).reshape(-1)
    if Bx0.shape != By0.shape or Bx0.shape != Bz0.shape:
        raise ValueError(
            "Bx0, By0, and Bz0 must have matching shapes; "
            f"got {Bx0.shape}, {By0.shape}, and {Bz0.shape}; {condition_text}."
        )
    if Bx0.size == 0:
        raise ValueError(f"At least one channel is required; {condition_text}.")

    M_CHANNELS = Bx0.shape[0]
    B_local = xp.column_stack((Bx0, By0, Bz0))
    if not bool(to_cpu(xp.all(xp.isfinite(B_local)))):
        raise ValueError(f"Local residual field contains NaN or Inf; {condition_text}.")

    pump_axis_xp = xp.asarray([0.0, 0.0, 1.0], dtype=float)
    pump_axes = xp.broadcast_to(pump_axis_xp, (M_CHANNELS, 3))
    P_current = BLOCH_P0_TARGET * pump_axes.copy()
    C_pb = build_cross_product_matrix(B_local)
    identity = xp.broadcast_to(xp.eye(3, dtype=float), (M_CHANNELS, 3, 3))
    rhs = BLOCH_RPUMP_RATE * pump_axes
    last_delta_P = xp.full(M_CHANNELS, xp.inf, dtype=float)
    last_Rtotal = xp.full(M_CHANNELS, xp.nan, dtype=float)
    converged = False

    for iteration in range(1, ALGEBRAIC_SOLVER_MAX_ITER + 1):
        
        
        _q_p, Rtotal, _Rse, _P_parallel = calc_dynamic_q_rtotal_vec(
            P=P_current,
            B_vec_T=B_local,
            gamma_rad_per_T=BLOCH_GAMMA_RAD_PER_T,
            tse=BLOCH_TSE,
            t2_allbut_rse=BLOCH_T2_ALLBUT_RSE,
            nuclear_spin=BLOCH_NUCLEAR_SPIN,
            pump_axis=pump_axis_xp,
            xp=xp,
        )
        last_Rtotal = Rtotal

        
        A = Rtotal[:, None, None] * identity - BLOCH_GAMMA_RAD_PER_T * C_pb
        
        
        P_candidate = xp.linalg.solve(A, rhs[:, :, None])[:, :, 0]
        if P_candidate.shape != (M_CHANNELS, 3):
            raise ValueError(
                f"Unexpected algebraic solution shape: {P_candidate.shape}; "
                f"expected {(M_CHANNELS, 3)}; {condition_text}."
            )

        P_next = (
            (1.0 - ALGEBRAIC_SOLVER_DAMPING) * P_current
            + ALGEBRAIC_SOLVER_DAMPING * P_candidate
        )
        last_delta_P = xp.linalg.norm(P_next - P_current, axis=1)
        scale_P = xp.maximum(
            xp.linalg.norm(P_next, axis=1),
            xp.linalg.norm(P_current, axis=1),
        )
        converged_mask = last_delta_P <= (
            ALGEBRAIC_SOLVER_ATOL + ALGEBRAIC_SOLVER_RTOL * scale_P
        )
        P_current = P_next

        if bool(to_cpu(xp.all(converged_mask))):
            converged = True
            iterations_used = iteration
            break

    if not converged:
        max_delta_index = int(to_cpu(xp.argmax(last_delta_P)))
        max_delta = float(to_cpu(xp.max(last_delta_P)))
        unconverged_count = int(to_cpu(xp.sum(~converged_mask)))
        max_p_norm = float(to_cpu(xp.max(xp.linalg.norm(P_current, axis=1))))
        min_rtotal = float(to_cpu(xp.min(last_Rtotal)))
        max_rtotal = float(to_cpu(xp.max(last_Rtotal)))
        raise RuntimeError(
            "Algebraic steady-state solver did not converge; "
            f"{condition_text}; max_delta_P={max_delta:.6e}; "
            f"unconverged_channels={unconverged_count}; "
            f"max_delta_channel={max_delta_index}; "
            f"max_polarization_norm={max_p_norm:.6e}; "
            f"Rtotal_range_per_s=[{min_rtotal:.6e}, {max_rtotal:.6e}]."
        )

    P_ss = P_current
    q_p_ss, Rtotal_ss, Rse_ss, P_parallel_ss = calc_dynamic_q_rtotal_vec(
        P=P_ss,
        B_vec_T=B_local,
        gamma_rad_per_T=BLOCH_GAMMA_RAD_PER_T,
        tse=BLOCH_TSE,
        t2_allbut_rse=BLOCH_T2_ALLBUT_RSE,
        nuclear_spin=BLOCH_NUCLEAR_SPIN,
        pump_axis=pump_axis_xp,
        xp=xp,
    )
    delta_B_hwhm_eff = Rtotal_ss / BLOCH_GAMMA_RAD_PER_T
    expected_linewidth_shape = (M_CHANNELS,)
    if delta_B_hwhm_eff.shape != expected_linewidth_shape:
        raise ValueError(
            f"Unexpected dynamic linewidth shape: {delta_B_hwhm_eff.shape}; "
            f"expected {expected_linewidth_shape}; {condition_text}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(delta_B_hwhm_eff)))):
        raise ValueError(f"Dynamic linewidth contains NaN or Inf; {condition_text}.")
    if not bool(to_cpu(xp.all(delta_B_hwhm_eff > 0.0))):
        raise ValueError(
            f"Dynamic linewidth contains non-positive values; {condition_text}."
        )

    steady_residual = (
        BLOCH_GAMMA_RAD_PER_T * xp.cross(P_ss, B_local)
        - Rtotal_ss[:, None] * P_ss
        + BLOCH_RPUMP_RATE * pump_axes
    )
    residual_norm = xp.linalg.norm(steady_residual, axis=1)
    residual_scale = (
        BLOCH_RPUMP_RATE
        + Rtotal_ss * xp.linalg.norm(P_ss, axis=1)
        + 1e-30
    )
    relative_residual = residual_norm / residual_scale
    max_relative_residual = float(to_cpu(xp.max(relative_residual)))
    if (
        not np.isfinite(max_relative_residual)
        or max_relative_residual >= ALGEBRAIC_RESIDUAL_THRESHOLD
    ):
        worst_channel = int(to_cpu(xp.argmax(relative_residual)))
        raise RuntimeError(
            "Algebraic steady-state residual is too large; "
            f"{condition_text}; max_relative_residual="
            f"{max_relative_residual:.6e}; worst_channel={worst_channel}; "
            f"threshold={ALGEBRAIC_RESIDUAL_THRESHOLD:.1e}."
        )

    solver_stats = {
        "iterations_used": iterations_used,
        "max_delta_P": float(to_cpu(xp.max(last_delta_P))),
        "max_relative_residual": max_relative_residual,
        "converged": True,
        "P_parallel_ss": P_parallel_ss,
    }
    return {
        "P_ss": P_ss,
        "q_p_ss": q_p_ss,
        "Rse_ss": Rse_ss,
        "Rtotal_ss": Rtotal_ss,
        "delta_B_hwhm_eff": delta_B_hwhm_eff,
        "solver_stats": solver_stats,
    }


def compute_dynamic_channel_hwhm_algebraic(
    Bx0,
    By0,
    Bz0,
    condition_text,
):
    """Return algebraic dynamic HWHM and condition-level diagnostics."""
    t_algebraic_start = time.perf_counter()
    result = solve_self_consistent_algebraic_baseline(
        Bx0=Bx0,
        By0=By0,
        Bz0=Bz0,
        condition_text=condition_text,
    )
    if USE_GPU:
        cp.cuda.Stream.null.synchronize()
    algebraic_elapsed_s = time.perf_counter() - t_algebraic_start

    delta_B_hwhm_eff = result["delta_B_hwhm_eff"]
    delta_eff_cpu = np.asarray(to_cpu(delta_B_hwhm_eff), dtype=float)
    q_p_cpu = np.asarray(to_cpu(result["q_p_ss"]), dtype=float)
    rtotal_cpu = np.asarray(to_cpu(result["Rtotal_ss"]), dtype=float)
    p_parallel_cpu = np.asarray(
        to_cpu(result["solver_stats"]["P_parallel_ss"]), dtype=float
    )
    solver_stats = result["solver_stats"]

    dynamic_stats = {
        "DELTA_B_HWHM_MODE": DELTA_B_HWHM_MODE,
        "DELTA_B_HWHM_EFF_MEAN_nT": float(np.mean(delta_eff_cpu) * 1e9),
        "DELTA_B_HWHM_EFF_MIN_nT": float(np.min(delta_eff_cpu) * 1e9),
        "DELTA_B_HWHM_EFF_MAX_nT": float(np.max(delta_eff_cpu) * 1e9),
        "DELTA_B_HWHM_EFF_STD_nT": float(np.std(delta_eff_cpu) * 1e9),
        "QP_BASELINE_MEAN": float(np.mean(q_p_cpu)),
        "QP_BASELINE_MIN": float(np.min(q_p_cpu)),
        "QP_BASELINE_MAX": float(np.max(q_p_cpu)),
        "RTOTAL_BASELINE_MEAN_PER_S": float(np.mean(rtotal_cpu)),
        "RTOTAL_BASELINE_MIN_PER_S": float(np.min(rtotal_cpu)),
        "RTOTAL_BASELINE_MAX_PER_S": float(np.max(rtotal_cpu)),
        "P_PARALLEL_MEAN": float(np.mean(p_parallel_cpu)),
        "P_PARALLEL_MIN": float(np.min(p_parallel_cpu)),
        "P_PARALLEL_MAX": float(np.max(p_parallel_cpu)),
        "STEADY_STATE_SOLVER": ALGEBRAIC_SOLVER_MODE,
        "STEADY_STATE_MAX_ITER": ALGEBRAIC_SOLVER_MAX_ITER,
        "STEADY_STATE_ATOL": ALGEBRAIC_SOLVER_ATOL,
        "STEADY_STATE_RTOL": ALGEBRAIC_SOLVER_RTOL,
        "STEADY_STATE_DAMPING": ALGEBRAIC_SOLVER_DAMPING,
        "STEADY_STATE_ITERATIONS_USED": solver_stats["iterations_used"],
        "STEADY_STATE_MAX_DELTA_P": solver_stats["max_delta_P"],
        "STEADY_STATE_MAX_RELATIVE_RESIDUAL": solver_stats[
            "max_relative_residual"
        ],
        "STEADY_STATE_CONVERGED": solver_stats["converged"],
        "STEADY_STATE_SOLVE_TIME_S": algebraic_elapsed_s,
    }
    return delta_B_hwhm_eff, dynamic_stats


# 波形恢复分别提供标量固定方向和三分量向量 LCMV，实现共享的协方差正则化。
def compute_regularized_covariance_inverse(B_filtered_t, reg):
    """Return demeaned data and a trace-scaled regularized covariance inverse."""
    B_filtered_t = xp.asarray(B_filtered_t, dtype=float)
    if B_filtered_t.ndim != 2:
        raise ValueError(
            f"B_filtered_t must have shape (channels, time), got {B_filtered_t.shape}."
        )

    B_centered_t = B_filtered_t - xp.mean(B_filtered_t, axis=1, keepdims=True)
    n_samples = B_centered_t.shape[1]
    covariance = (B_centered_t @ B_centered_t.T) / max(n_samples - 1, 1)

    covariance_scale = xp.trace(covariance) / covariance.shape[0]
    covariance_scale_cpu = float(to_cpu(covariance_scale))
    if not np.isfinite(covariance_scale_cpu) or covariance_scale_cpu <= 0.0:
        raise RuntimeError(
            f"Invalid covariance scale for waveform recovery: {covariance_scale_cpu}."
        )

    
    covariance_scaled = covariance / covariance_scale
    covariance_scaled_reg = (
        covariance_scaled
        + reg * xp.eye(covariance.shape[0], dtype=float)
    )
    covariance_inverse = xp.linalg.pinv(covariance_scaled_reg) / covariance_scale
    return B_centered_t, covariance_inverse


def build_waveform_covariance_inverse(
    mode,
    n_channels,
    data_for_same_data_mode=None,
):
    """Build the spatial covariance inverse used for waveform recovery."""
    if mode == "analytic_white_noise":
        return xp.eye(n_channels, dtype=float)

    if mode == "independent_noise":
        baseline_analysis_duration_s = WAVEFORM_BASELINE_DURATION_S
        baseline_total_duration_s = (
            baseline_analysis_duration_s + 2.0 * FILTER_EDGE_BUFFER_S
        )
        baseline_analysis_samples = int(
            round(FS * baseline_analysis_duration_s)
        )
        baseline_total_samples = int(round(FS * baseline_total_duration_s))
        baseline_crop_start = int(round(FS * FILTER_EDGE_BUFFER_S))
        baseline_crop_stop = baseline_crop_start + baseline_analysis_samples
        if baseline_total_samples != 5500 or baseline_analysis_samples != 2500:
            raise RuntimeError(
                "Independent-noise baseline must use 11 s total and 5 s analysis."
            )
        independent_noise_long = xp.random.normal(
            0.0,
            NOISE_STD_T,
            (n_channels, baseline_total_samples),
        )
        if independent_noise_long.shape != (n_channels, 5500):
            raise RuntimeError("Unexpected independent baseline shape.")
        independent_noise_filtered_long = bandpass_filter(
            independent_noise_long
        )
        independent_noise_analysis = independent_noise_filtered_long[
            ...,
            baseline_crop_start:baseline_crop_stop,
        ]
        if independent_noise_analysis.shape != (n_channels, 2500):
            raise RuntimeError(
                "Independent baseline central analysis must contain 2500 samples."
            )
        if not bool(to_cpu(xp.all(xp.isfinite(independent_noise_analysis)))):
            raise RuntimeError("Independent baseline contains NaN or Inf.")
        _, covariance_inverse = compute_regularized_covariance_inverse(
            independent_noise_analysis,
            reg=LCMV_REG,
        )
        return covariance_inverse

    if mode == "same_data":
        if data_for_same_data_mode is None:
            raise ValueError(
                "data_for_same_data_mode is required when "
                "WAVEFORM_COVARIANCE_MODE='same_data'."
            )
        if data_for_same_data_mode.shape[-1] != N_ANALYSIS_SAMPLES:
            raise RuntimeError(
                "same_data waveform covariance must use the central 6 s."
            )
        _, covariance_inverse = compute_regularized_covariance_inverse(
            data_for_same_data_mode,
            reg=LCMV_REG,
        )
        return covariance_inverse

    raise ValueError(
        "WAVEFORM_COVARIANCE_MODE must be 'analytic_white_noise', "
        "'independent_noise', or 'same_data'; "
        f"got {mode!r}."
    )


def recover_scalar_lcmv_waveform(
    B_centered_t,
    covariance_inverse,
    leadfield,
    source_index,
    source_orientation,
    return_diagnostics=False,
):
    """Recover a scalar source waveform with an exact unit-gain constraint.

    For the selected source and known orientation, the scalar leadfield is

        l_model = L_model[:, source] @ orientation.

    The LCMV filter is

        w = C^-1 l_model / (l_model.T C^-1 l_model),

    so w.T l_model = 1 by construction.  When the model is L_true and the
    waveform is recovered at the true source, the cross-model transfer
    w.T l_true must also equal one.  This property is used below as a hard
    diagnostic; a true-model amplitude ratio near 0.1 is mathematically
    incompatible with this code path.
    """
    start = 3 * int(source_index)
    stop = start + 3
    L_source = leadfield[:, start:stop]
    if L_source.shape[1] != 3:
        raise ValueError(
            f"Expected a 3-column source leadfield, got {L_source.shape}."
        )

    orientation = xp.asarray(source_orientation, dtype=float).reshape(3)
    orientation_norm = xp.linalg.norm(orientation)
    orientation_norm_cpu = float(to_cpu(orientation_norm))
    if not np.isfinite(orientation_norm_cpu) or orientation_norm_cpu <= 0.0:
        raise ValueError("source_orientation must be finite and non-zero.")
    orientation = orientation / orientation_norm

    scalar_leadfield = L_source @ orientation
    numerator = covariance_inverse @ scalar_leadfield
    denominator = scalar_leadfield.T @ numerator
    denominator_cpu = float(to_cpu(denominator))
    if (
        not np.isfinite(denominator_cpu)
        or abs(denominator_cpu) <= np.finfo(float).tiny
    ):
        raise RuntimeError(
            f"Invalid scalar LCMV denominator: {denominator_cpu:.6e}."
        )

    weights = numerator / denominator
    unit_gain = weights.T @ scalar_leadfield
    unit_gain_cpu = float(to_cpu(unit_gain))
    unit_gain_error = abs(unit_gain_cpu - 1.0)
    if unit_gain_error > 1e-7:
        raise RuntimeError(
            f"Scalar LCMV unit-gain check failed: error={unit_gain_error:.3e}."
        )

    recovered = weights.T @ B_centered_t
    if return_diagnostics:
        return recovered, {
            "weights": weights,
            "scalar_leadfield": scalar_leadfield,
            "unit_gain": unit_gain_cpu,
            "unit_gain_error": unit_gain_error,
            "denominator": denominator_cpu,
        }
    return recovered


def recover_vector_lcmv_waveform(
    B_centered_t,
    covariance_inverse,
    leadfield,
    source_index,
):
    """Recover a 3-component source waveform at one source-grid location."""
    start = 3 * int(source_index)
    stop = start + 3
    L_source = leadfield[:, start:stop]
    if L_source.shape[1] != 3:
        raise ValueError(
            f"Expected a 3-column source leadfield, got {L_source.shape}."
        )

    gram = L_source.T @ covariance_inverse @ L_source
    gram_scale = xp.trace(gram) / 3.0
    gram_scale_cpu = float(to_cpu(xp.abs(gram_scale)))
    if not np.isfinite(gram_scale_cpu):
        raise RuntimeError("Non-finite LCMV Gram-matrix scale.")

    
    ridge_scale = max(gram_scale_cpu, np.finfo(float).tiny)
    gram_regularized = (
        gram
        + (WAVEFORM_GRAM_REG * ridge_scale) * xp.eye(3, dtype=float)
    )
    weights = (
        xp.linalg.pinv(gram_regularized)
        @ L_source.T
        @ covariance_inverse
    )
    return weights @ B_centered_t


def build_waveform_outputs(
    true_analysis_6s_Am,
    true_display_0p5s_Am,
    recovered_trials_6s_Am,
    recovered_trials_display_Am,
):
    """Build the waveform-only DataFrame from Monte Carlo mean waveforms."""
    true_analysis = np.asarray(true_analysis_6s_Am, dtype=float)
    true_display = np.asarray(true_display_0p5s_Am, dtype=float)
    if true_analysis.shape != (N_ANALYSIS_SAMPLES,):
        raise RuntimeError("True analysis waveform must contain 3000 samples.")
    if true_display.shape != (N_WAVEFORM_DISPLAY_SAMPLES,):
        raise RuntimeError("True display waveform must contain 250 samples.")
    if not np.all(np.isfinite(true_analysis)) or not np.all(np.isfinite(true_display)):
        raise RuntimeError("True waveform contains NaN or Inf.")

    waveform_df = pd.DataFrame(
        {
            "time_analysis_ms": t_analysis_vec * 1e3,
            "true_source_analysis_6s_nAm": true_analysis * 1e9,
        }
    )
    waveform_df["time_display_ms"] = pd.Series(t_waveform_display_vec * 1e3)
    waveform_df["true_source_display_0p5s_nAm"] = pd.Series(true_display * 1e9)

    for model_name in ("ideal", "gain", "true"):
        trials_6s = np.asarray(recovered_trials_6s_Am[model_name], dtype=float)
        trials_display = np.asarray(recovered_trials_display_Am[model_name], dtype=float)
        if trials_6s.shape != (K_TRIALS, N_ANALYSIS_SAMPLES):
            raise RuntimeError(
                f"{model_name} analysis trials have invalid shape {trials_6s.shape}."
            )
        if trials_display.shape != (K_TRIALS, N_WAVEFORM_DISPLAY_SAMPLES):
            raise RuntimeError(
                f"{model_name} display trials have invalid shape {trials_display.shape}."
            )
        if not np.all(np.isfinite(trials_6s)) or not np.all(np.isfinite(trials_display)):
            raise RuntimeError(f"{model_name} waveform trials contain NaN or Inf.")

        
        waveform_df[f"{model_name}_analysis_6s_mean_nAm"] = (
            np.mean(trials_6s, axis=0) * 1e9
        )
        waveform_df[f"{model_name}_display_mean_nAm"] = pd.Series(
            np.mean(trials_display, axis=0) * 1e9
        )

    required_columns = {
        "time_analysis_ms",
        "time_display_ms",
        "true_source_analysis_6s_nAm",
        "true_source_display_0p5s_nAm",
        "ideal_analysis_6s_mean_nAm",
        "gain_analysis_6s_mean_nAm",
        "true_analysis_6s_mean_nAm",
        "ideal_display_mean_nAm",
        "gain_display_mean_nAm",
        "true_display_mean_nAm",
    }
    if set(waveform_df.columns) != required_columns:
        missing = sorted(required_columns - set(waveform_df.columns))
        extra = sorted(set(waveform_df.columns) - required_columns)
        raise RuntimeError(
            f"Waveform DataFrame column mismatch; missing={missing}, extra={extra}."
        )
    return waveform_df


# 绘图辅助函数统一轴范围、刻度与面板布局，并验证 SVG/PDF 的物理尺寸与可编辑性。
def configure_illustrator_matplotlib():
    """Set editable-font and true-vector defaults for PDF/SVG export."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.75,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "axes.unicode_minus": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "text.usetex": False,
            
            
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            
            "path.simplify": False,
        }
    )


def _nice_step(value):
    """Round a positive interval upward to 1, 2, 2.5, 5, or 10 times a decade."""
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("Nice-step input must be positive and finite.")
    exponent = np.floor(np.log10(value))
    fraction = value / (10.0 ** exponent)
    for candidate in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= candidate:
            return candidate * (10.0 ** exponent)
    raise RuntimeError("Failed to determine a readable tick interval.")


def compute_symmetric_nice_limit(*waveforms):
    """Return a shared, symmetric, padded, publication-friendly y-axis limit."""
    arrays = [np.asarray(waveform, dtype=float).ravel() for waveform in waveforms]
    if not arrays or any(array.size == 0 for array in arrays):
        raise ValueError("At least one non-empty waveform is required.")
    values = np.concatenate(arrays)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("Visible waveform data contain NaN or Inf.")
    padded_maximum = 1.10 * float(np.max(np.abs(values)))
    if not np.isfinite(padded_maximum) or padded_maximum <= 0.0:
        raise RuntimeError("Visible waveforms have an invalid amplitude range.")
    if padded_maximum <= 12.0:
        return float(max(5.0, np.ceil(padded_maximum / 2.5) * 2.5))
    tick_step = _nice_step((2.0 * padded_maximum) / 5.0)
    return float(np.ceil(padded_maximum / tick_step) * tick_step)


def _select_y_major_step(y_limit):
    if y_limit <= 15.0:
        return 5.0
    return _nice_step((2.0 * y_limit) / 5.0)


def _extract_plot_waveforms(waveform_df):
    display = waveform_df.iloc[:N_WAVEFORM_DISPLAY_SAMPLES].copy()
    time_ms = display["time_display_ms"].to_numpy(dtype=float)
    true_nAm = display["true_source_display_0p5s_nAm"].to_numpy(dtype=float)
    plot_mask = (
        (time_ms >= WAVEFORM_PLOT_TMIN_MS)
        & (time_ms <= WAVEFORM_PLOT_TMAX_MS)
    )
    if np.count_nonzero(plot_mask) < 3:
        raise RuntimeError("The waveform plotting window contains too few samples.")
    if not np.all(np.isfinite(time_ms)) or not np.all(np.isfinite(true_nAm)):
        raise RuntimeError("Waveform plot data contain NaN or Inf.")

    means = {}
    for model_name in ("ideal", "gain", "true"):
        values = display[f"{model_name}_display_mean_nAm"].to_numpy(dtype=float)
        if values.shape != true_nAm.shape or not np.all(np.isfinite(values)):
            raise RuntimeError(f"{model_name} mean display waveform is invalid.")
        means[model_name] = values
    y_limit = compute_symmetric_nice_limit(
        true_nAm[plot_mask],
        *(means[name][plot_mask] for name in ("ideal", "gain", "true")),
    )
    return time_ms, true_nAm, means, plot_mask, y_limit


def _style_waveform_axis(ax, y_limit):
    ax.set_xlim(WAVEFORM_PLOT_TMIN_MS, WAVEFORM_PLOT_TMAX_MS)
    ax.set_ylim(-y_limit, y_limit)
    ax.xaxis.set_major_locator(MultipleLocator(50.0))
    ax.xaxis.set_minor_locator(MultipleLocator(25.0))
    ax.yaxis.set_major_locator(MultipleLocator(_select_y_major_step(y_limit)))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=False,
        right=False,
        length=3.0,
        width=0.70,
        pad=2.2,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        top=False,
        right=False,
        length=1.7,
        width=0.55,
    )
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)


def _draw_waveform_panel(
    ax,
    time_ms,
    true_nAm,
    mean_waveform,
    plot_mask,
    y_limit,
    title,
    color,
    legend_labels=False,
):
    ax.axhline(
        0.0,
        color=PLOT_ZERO_COLOR,
        linewidth=PLOT_ZERO_LINEWIDTH,
        linestyle="-",
        zorder=0,
        rasterized=False,
    )
    true_line = ax.plot(
        time_ms[plot_mask],
        true_nAm[plot_mask],
        color="black",
        linestyle=PLOT_TRUE_LINESTYLE,
        linewidth=PLOT_TRUE_LINEWIDTH,
        alpha=1.0,
        solid_capstyle="round",
        dash_capstyle="round",
        label="True source" if legend_labels else None,
        zorder=3,
        rasterized=False,
    )[0]
    recovered_line = ax.plot(
        time_ms[plot_mask],
        mean_waveform[plot_mask],
        color=color,
        linestyle="-",
        linewidth=PLOT_RECOVERED_LINEWIDTH,
        alpha=1.0,
        solid_capstyle="round",
        label="Mean recovered waveform" if legend_labels else None,
        zorder=4,
        rasterized=False,
    )[0]
    ax.set_title(
        title,
        loc="left",
        pad=4.0,
        fontsize=8.2,
        fontweight="normal",
        color="black",
    )
    _style_waveform_axis(ax, y_limit)
    return true_line, recovered_line


def _parse_svg_length_mm(value):
    match = re.fullmatch(
        r"\s*([0-9]+(?:\.[0-9]*)?)\s*(mm|pt|in)?\s*",
        value,
    )
    if match is None:
        raise RuntimeError(f"Unsupported SVG physical length: {value!r}.")
    magnitude = float(match.group(1))
    unit = match.group(2) or "px"
    factors_to_mm = {"mm": 1.0, "pt": 25.4 / 72.0, "in": 25.4}
    if unit not in factors_to_mm:
        raise RuntimeError(f"SVG length unit {unit!r} is not physical.")
    return magnitude * factors_to_mm[unit]


def validate_illustrator_outputs():
    """Verify output existence, vector content, editable SVG text, and canvas size."""
    combined_paths = (OUTPUT_FIGURE_PDF, OUTPUT_FIGURE_SVG, OUTPUT_FIGURE_PNG)
    panel_paths = tuple(
        path
        for model_paths in OUTPUT_PANEL_PATHS.values()
        for path in model_paths.values()
    )
    for output_path in combined_paths + panel_paths:
        if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
            raise RuntimeError(
                f"Expected non-empty output file was not created: {output_path}"
            )

    svg_paths = (OUTPUT_FIGURE_SVG,) + tuple(
        model_paths["svg"] for model_paths in OUTPUT_PANEL_PATHS.values()
    )
    for svg_path in svg_paths:
        with open(svg_path, "r", encoding="utf-8") as svg_file:
            svg_source = svg_file.read()
        svg_lower = svg_source.lower()
        if "<image" in svg_lower:
            raise RuntimeError(f"Raster image element found in SVG: {svg_path}")
        if "<text" not in svg_lower:
            raise RuntimeError(f"Editable SVG text elements were not found: {svg_path}")
        if "<path" not in svg_lower and "<polyline" not in svg_lower:
            raise RuntimeError(f"Vector curve objects were not found in SVG: {svg_path}")

    with open(OUTPUT_FIGURE_SVG, "r", encoding="utf-8") as svg_file:
        combined_svg = svg_file.read()
    root_match = re.search(r"<svg\b([^>]*)>", combined_svg, flags=re.IGNORECASE)
    if root_match is None:
        raise RuntimeError("Combined SVG root element was not found.")
    attributes = root_match.group(1)
    width_match = re.search(r'\bwidth="([^"]+)"', attributes)
    height_match = re.search(r'\bheight="([^"]+)"', attributes)
    if width_match is None or height_match is None:
        raise RuntimeError("Combined SVG lacks explicit physical dimensions.")
    width_mm = _parse_svg_length_mm(width_match.group(1))
    height_mm = _parse_svg_length_mm(height_match.group(1))
    if not np.isclose(width_mm, FIGURE_WIDTH_MM, atol=0.02, rtol=0.0):
        raise RuntimeError(f"Combined SVG width is {width_mm:.4f} mm, expected 90 mm.")
    if not np.isclose(height_mm, FIGURE_HEIGHT_MM, atol=0.02, rtol=0.0):
        raise RuntimeError(f"Combined SVG height is {height_mm:.4f} mm, expected 115 mm.")

    for pdf_path in (OUTPUT_FIGURE_PDF,) + tuple(
        model_paths["pdf"] for model_paths in OUTPUT_PANEL_PATHS.values()
    ):
        with open(pdf_path, "rb") as pdf_file:
            pdf_bytes = pdf_file.read()
        if b"/Subtype /Image" in pdf_bytes:
            raise RuntimeError(f"Raster image object found in vector PDF: {pdf_path}")


def plot_waveform_recovery(waveform_df):
    """Create combined and standalone Illustrator-ready waveform-only figures."""
    configure_illustrator_matplotlib()
    model_specs = (
        ("ideal", "(a) Ideal model", PLOT_COLORS["ideal"]),
        ("gain", "(b) Gain-only model", PLOT_COLORS["gain"]),
        ("true", "(c) Residual-field-aware model", PLOT_COLORS["true"]),
    )
    time_ms, true_nAm, means, plot_mask, y_limit = _extract_plot_waveforms(
        waveform_df
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(
            FIGURE_WIDTH_MM * MM_TO_INCH,
            FIGURE_HEIGHT_MM * MM_TO_INCH,
        ),
        sharex=True,
        sharey=True,
    )
    legend_handles = None
    for panel_index, (ax, (model_name, title, color)) in enumerate(
        zip(axes, model_specs)
    ):
        handles = _draw_waveform_panel(
            ax=ax,
            time_ms=time_ms,
            true_nAm=true_nAm,
            mean_waveform=means[model_name],
            plot_mask=plot_mask,
            y_limit=y_limit,
            title=title,
            color=color,
            legend_labels=(panel_index == 0),
        )
        if panel_index < 2:
            ax.tick_params(axis="x", labelbottom=False)
        if panel_index == 0:
            legend_handles = handles

    axes[-1].set_xlabel("Time (ms)", labelpad=3.5)
    fig.supylabel("Dipole moment (nA·m)", x=0.025, fontsize=8.5)
    fig.legend(
        legend_handles,
        ("True source", "Mean recovered waveform"),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.982),
        frameon=False,
        ncol=2,
        columnspacing=1.5,
        handlelength=2.8,
        handletextpad=0.5,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(**COMBINED_SUBPLOTS_ADJUST)
    save_kwargs = {"facecolor": "white", "transparent": False}
    fig.savefig(OUTPUT_FIGURE_PDF, format="pdf", **save_kwargs)
    fig.savefig(OUTPUT_FIGURE_SVG, format="svg", **save_kwargs)
    fig.savefig(
        OUTPUT_FIGURE_PNG,
        format="png",
        dpi=FIGURE_DPI,
        **save_kwargs,
    )
    plt.close(fig)

    for model_name, title, color in model_specs:
        panel_fig, panel_ax = plt.subplots(
            1,
            1,
            figsize=(
                PANEL_WIDTH_MM * MM_TO_INCH,
                PANEL_HEIGHT_MM * MM_TO_INCH,
            ),
        )
        _draw_waveform_panel(
            ax=panel_ax,
            time_ms=time_ms,
            true_nAm=true_nAm,
            mean_waveform=means[model_name],
            plot_mask=plot_mask,
            y_limit=y_limit,
            title=title,
            color=color,
            legend_labels=False,
        )
        panel_ax.set_xlabel("Time (ms)", labelpad=3.5)
        panel_ax.set_ylabel("Dipole moment (nA·m)", labelpad=3.5)
        panel_fig.subplots_adjust(**PANEL_SUBPLOTS_ADJUST)
        panel_fig.savefig(
            OUTPUT_PANEL_PATHS[model_name]["pdf"],
            format="pdf",
            **save_kwargs,
        )
        panel_fig.savefig(
            OUTPUT_PANEL_PATHS[model_name]["svg"],
            format="svg",
            **save_kwargs,
        )
        plt.close(panel_fig)

    validate_illustrator_outputs()
    print(f"Combined PDF saved to: {OUTPUT_FIGURE_PDF}")
    print(f"Combined SVG saved to: {OUTPUT_FIGURE_SVG}")
    print(f"Combined PNG saved to: {OUTPUT_FIGURE_PNG}")
    print("Illustrator-ready SVG text check: passed")
    print("Illustrator-ready SVG raster-image check: passed")
    print("Panel PDF/SVG files saved successfully")


# 单个环境条件中使用配对噪声比较三种模型，同时累计定位误差与恢复波形。
def compute_condition_errors(
    M_CHANNELS,
    Bx0,
    By0,
    Bz0,
    L0x,
    L0y,
    L0z,
    source_grid_xp,
    r_q_xp,
):
    """Localize from 6 s and recover complete central-6-s waveforms."""
    Bx0 = xp.asarray(Bx0, dtype=float).reshape(-1)
    By0 = xp.asarray(By0, dtype=float).reshape(-1)
    Bz0 = xp.asarray(Bz0, dtype=float).reshape(-1)
    expected_shape = (M_CHANNELS,)
    for component_name, component in (
        ("Bx0", Bx0),
        ("By0", By0),
        ("Bz0", Bz0),
    ):
        if component.shape != expected_shape:
            raise ValueError(
                f"Unexpected {component_name} shape: {component.shape}; "
                f"expected {expected_shape}."
            )
        if not bool(to_cpu(xp.all(xp.isfinite(component)))):
            raise ValueError(f"{component_name} contains NaN or Inf.")

    B_DC = By0.reshape(-1, 1)
    condition_text = (
        f"environment={ENVIRONMENT_NAME}, "
        f"theta_ax_deg={COMSOL_THETA_AX_DEG:.6g}, "
        f"M_CHANNELS={M_CHANNELS}"
    )
    delta_B_hwhm_eff, dynamic_stats = compute_dynamic_channel_hwhm_algebraic(
        Bx0=Bx0,
        By0=By0,
        Bz0=Bz0,
        condition_text=condition_text,
    )
    if delta_B_hwhm_eff.shape != expected_shape:
        raise RuntimeError("Unexpected dynamic-linewidth shape.")
    if not bool(to_cpu(xp.all(xp.isfinite(delta_B_hwhm_eff)))):
        raise RuntimeError("Dynamic linewidth contains NaN or Inf.")
    if not bool(to_cpu(xp.all(delta_B_hwhm_eff > 0.0))):
        raise RuntimeError("Dynamic linewidth must be strictly positive.")

    gi = calc_gi(Bx0, By0, Bz0, delta_B_hwhm_eff)
    Gy = calc_Gy(Bx0, By0, Bz0, delta_B_hwhm_eff)
    Gx_y = calc_Gx_to_y(Bx0, By0, Bz0, gi, delta_B_hwhm_eff)
    Gz_y = calc_Gz_to_y(Bx0, By0, Bz0, gi, delta_B_hwhm_eff)
    L_ideal = build_L_ideal(L0y)
    L_gain = build_L_gain(Gy, L0y)
    L_true = build_L_true(L0x, L0y, L0z, Gy, Gx_y, Gz_y)
    expected_leadfield_shape = (M_CHANNELS, 3 * N_sources)
    for leadfield_name, leadfield in (
        ("L_ideal", L_ideal),
        ("L_gain", L_gain),
        ("L_true", L_true),
    ):
        if leadfield.shape != expected_leadfield_shape:
            raise RuntimeError(
                f"Unexpected {leadfield_name} shape: {leadfield.shape}."
            )
    model_leadfields = (("ideal", L_ideal), ("gain", L_gain), ("true", L_true))
    noise_traces = {
        name: LCMVSolver(reg=LCMV_REG).prepare_noise_trace(leadfield)
        for name, leadfield in model_leadfields
    }

    errors = {name: {"centroid": []} for name, _ in model_leadfields}
    recovered_trials_6s_Am = {name: [] for name, _ in model_leadfields}
    recovered_trials_display_Am = {name: [] for name, _ in model_leadfields}

    true_Q_template_long = xp.zeros((3 * N_sources, N_FILTER_SAMPLES))
    true_Q_template_long[3 * idx : 3 * idx + 3, :] = xp.outer(
        xp.asarray(tangent_vec * DIPOLE_MOMENT),
        sine_wave_long,
    )
    if true_Q_template_long.shape[-1] != N_FILTER_SAMPLES:
        raise RuntimeError("Long source template must contain 6000 samples.")

    true_scalar_raw_long_Am = (
        DIPOLE_MOMENT * sine_wave_long
    ).reshape(1, -1)
    true_scalar_filtered_long_Am = bandpass_filter(
        true_scalar_raw_long_Am
    )
    true_scalar_analysis_6s_Am = crop_central_analysis_6s(
        true_scalar_filtered_long_Am
    )[0]
    true_scalar_display_0p5s_Am = crop_center_waveform_0p5s(
        true_scalar_analysis_6s_Am
    )
    if true_scalar_analysis_6s_Am.shape != (N_ANALYSIS_SAMPLES,):
        raise RuntimeError("True central analysis waveform must have 3000 samples.")
    if true_scalar_display_0p5s_Am.shape != (N_WAVEFORM_DISPLAY_SAMPLES,):
        raise RuntimeError("True display waveform must have 250 samples.")
    true_analysis_cpu = np.asarray(to_cpu(true_scalar_analysis_6s_Am), dtype=float)
    true_display_cpu = np.asarray(to_cpu(true_scalar_display_0p5s_Am), dtype=float)

    edge_seconds = WAVEFORM_SIGN_ALIGNMENT_EDGE_EXCLUSION_MS * 1e-3
    sign_alignment_mask_6s = (
        (t_analysis_vec >= edge_seconds)
        & (t_analysis_vec <= ANALYSIS_DURATION_S - edge_seconds)
    )
    if not np.any(sign_alignment_mask_6s):
        raise RuntimeError("Waveform sign-alignment window contains no samples.")

    B_signal_long_t = L_true @ true_Q_template_long
    B_clean_long_t = B_signal_long_t + B_DC
    expected_long_shape = (M_CHANNELS, N_FILTER_SAMPLES)
    if B_signal_long_t.shape != expected_long_shape:
        raise RuntimeError("Unexpected noiseless long-signal shape.")
    if B_clean_long_t.shape != expected_long_shape:
        raise RuntimeError("Unexpected clean long-record shape.")
    B_noiseless_filtered_long_t = bandpass_filter(B_signal_long_t)
    B_noiseless_analysis_6s_t = crop_central_analysis_6s(
        B_noiseless_filtered_long_t
    )

    fixed_waveform_covariance_inverse = None
    if WAVEFORM_COVARIANCE_MODE != "same_data":
        fixed_waveform_covariance_inverse = build_waveform_covariance_inverse(
            mode=WAVEFORM_COVARIANCE_MODE,
            n_channels=M_CHANNELS,
        )
    covariance_inverse_noiseless = (
        build_waveform_covariance_inverse(
            mode="same_data",
            n_channels=M_CHANNELS,
            data_for_same_data_mode=B_noiseless_analysis_6s_t,
        )
        if WAVEFORM_COVARIANCE_MODE == "same_data"
        else fixed_waveform_covariance_inverse
    )

    tangent_vec_xp = xp.asarray(tangent_vec, dtype=float)
    for diagnostic_model_name, diagnostic_L in model_leadfields:
        diagnostic_waveform_Am, diagnostic_details = recover_scalar_lcmv_waveform(
            B_centered_t=B_noiseless_analysis_6s_t,
            covariance_inverse=covariance_inverse_noiseless,
            leadfield=diagnostic_L,
            source_index=idx,
            source_orientation=tangent_vec_xp,
            return_diagnostics=True,
        )
        diagnostic_cpu = np.asarray(
            to_cpu(diagnostic_waveform_Am), dtype=float
        )
        if diagnostic_cpu.shape != (N_ANALYSIS_SAMPLES,):
            raise RuntimeError(
                f"{diagnostic_model_name} diagnostic waveform has invalid shape."
            )
        if not np.all(np.isfinite(diagnostic_cpu)):
            raise RuntimeError(
                f"{diagnostic_model_name} diagnostic waveform contains NaN or Inf."
            )
        if diagnostic_details["unit_gain_error"] > 1e-7:
            raise RuntimeError(
                f"{diagnostic_model_name} exact-unit-gain diagnostic failed."
            )

    valid_trial_count = 0
    with tqdm(total=K_TRIALS, desc="Monte Carlo", position=0) as mc_pbar:
        for batch_start in range(0, K_TRIALS, MC_BATCH_SIZE):
            batch_size = min(MC_BATCH_SIZE, K_TRIALS - batch_start)
            noise_long_batch_t = xp.random.normal(
                0.0,
                NOISE_STD_T,
                (batch_size, M_CHANNELS, N_FILTER_SAMPLES),
            )
            expected_noise_shape = (
                batch_size,
                M_CHANNELS,
                N_FILTER_SAMPLES,
            )
            if noise_long_batch_t.shape != expected_noise_shape:
                raise RuntimeError("Unexpected long-noise batch shape.")
            if not bool(to_cpu(xp.all(xp.isfinite(noise_long_batch_t)))):
                raise RuntimeError("Long-noise batch contains NaN or Inf.")

            B_raw_long_batch_t = B_clean_long_t[None, :, :] + noise_long_batch_t
            B_ac_raw_long_batch_t = B_raw_long_batch_t - B_DC[None, :, :]
            B_filtered_long_batch_t = bandpass_filter(B_ac_raw_long_batch_t)
            B_analysis_batch_t = crop_central_analysis_6s(
                B_filtered_long_batch_t
            )
            expected_analysis_shape = (
                batch_size,
                M_CHANNELS,
                N_ANALYSIS_SAMPLES,
            )
            if B_analysis_batch_t.shape != expected_analysis_shape:
                raise RuntimeError("Unexpected waveform analysis batch shape.")

            for trial_index in range(batch_size):
                B_analysis_6s_t = B_analysis_batch_t[trial_index]
                if B_analysis_6s_t.shape != (M_CHANNELS, N_ANALYSIS_SAMPLES):
                    raise RuntimeError("LCMV waveform input must have shape (128, 3000).")
                solver = LCMVSolver(reg=LCMV_REG)
                solver.fit_cov(B_analysis_6s_t)
                covariance_inverse = (
                    build_waveform_covariance_inverse(
                        mode="same_data",
                        n_channels=M_CHANNELS,
                        data_for_same_data_mode=B_analysis_6s_t,
                    )
                    if WAVEFORM_COVARIANCE_MODE == "same_data"
                    else fixed_waveform_covariance_inverse
                )

                for name, L_algo in model_leadfields:
                    E = solver.predict_power(
                        L_algo,
                        noise_trace=noise_traces[name],
                    )
                    if not bool(to_cpu(xp.all(xp.isfinite(E)))):
                        raise RuntimeError(f"Non-finite LCMV power for {name}.")
                    mask = E > (ETA * xp.max(E))
                    if not bool(to_cpu(xp.any(mask))):
                        raise RuntimeError(f"Empty half-maximum region for {name}.")
                    denominator = xp.sum(E[mask])
                    denominator_cpu = float(to_cpu(denominator))
                    if not np.isfinite(denominator_cpu) or denominator_cpu <= 0.0:
                        raise RuntimeError(f"Invalid centroid denominator for {name}.")
                    r_star = (
                        xp.sum(E[mask, None] * source_grid_xp[mask], axis=0)
                        / denominator
                    )
                    le_centroid_mm = float(
                        to_cpu(xp.linalg.norm(r_star - r_q_xp) * 1000.0)
                    )
                    if not np.isfinite(le_centroid_mm):
                        raise RuntimeError("Non-finite localization error.")
                    errors[name]["centroid"].append(le_centroid_mm)

                    if WAVEFORM_LOCATION_MODE == "peak_power":
                        waveform_source_index = int(to_cpu(xp.argmax(E)))
                    elif WAVEFORM_LOCATION_MODE == "true_source":
                        waveform_source_index = int(idx)
                    else:
                        raise ValueError("Invalid WAVEFORM_LOCATION_MODE.")

                    if WAVEFORM_RECOVERY_MODE == "scalar_fixed_orientation":
                        recovered_analysis_6s_Am = recover_scalar_lcmv_waveform(
                            B_centered_t=B_analysis_6s_t,
                            covariance_inverse=covariance_inverse,
                            leadfield=L_algo,
                            source_index=waveform_source_index,
                            source_orientation=tangent_vec_xp,
                        )
                    elif WAVEFORM_RECOVERY_MODE == "vector_pseudoinverse":
                        recovered_vector_Am = recover_vector_lcmv_waveform(
                            B_centered_t=B_analysis_6s_t,
                            covariance_inverse=covariance_inverse,
                            leadfield=L_algo,
                            source_index=waveform_source_index,
                        )
                        recovered_analysis_6s_Am = (
                            tangent_vec_xp @ recovered_vector_Am
                        )
                    else:
                        raise ValueError("Invalid WAVEFORM_RECOVERY_MODE.")

                    if recovered_analysis_6s_Am.shape != (N_ANALYSIS_SAMPLES,):
                        raise RuntimeError("Recovered waveform must contain 3000 samples.")
                    if WAVEFORM_SIGN_ALIGN:
                        sign_score = xp.sum(
                            recovered_analysis_6s_Am[
                                xp.asarray(sign_alignment_mask_6s)
                            ]
                            * true_scalar_analysis_6s_Am[
                                xp.asarray(sign_alignment_mask_6s)
                            ]
                        )
                        if float(to_cpu(sign_score)) < 0.0:
                            recovered_analysis_6s_Am = -recovered_analysis_6s_Am

                    recovered_display_0p5s_Am = crop_center_waveform_0p5s(
                        recovered_analysis_6s_Am
                    )
                    recovered_6s_cpu = np.asarray(
                        to_cpu(recovered_analysis_6s_Am), dtype=float
                    )
                    recovered_display_cpu = np.asarray(
                        to_cpu(recovered_display_0p5s_Am), dtype=float
                    )
                    recovered_trials_6s_Am[name].append(recovered_6s_cpu)
                    recovered_trials_display_Am[name].append(
                        recovered_display_cpu
                    )

                valid_trial_count += 1
                mc_pbar.update(1)

    if valid_trial_count != K_TRIALS:
        raise RuntimeError(
            f"Completed {valid_trial_count} waveform trials; expected {K_TRIALS}."
        )
    for name, _ in model_leadfields:
        recovered_trials_6s_Am[name] = np.asarray(
            recovered_trials_6s_Am[name], dtype=float
        )
        recovered_trials_display_Am[name] = np.asarray(
            recovered_trials_display_Am[name], dtype=float
        )
        if recovered_trials_6s_Am[name].shape != (K_TRIALS, N_ANALYSIS_SAMPLES):
            raise RuntimeError(f"{name} full waveform array must have shape (500, 3000).")
        if recovered_trials_display_Am[name].shape != (
            K_TRIALS,
            N_WAVEFORM_DISPLAY_SAMPLES,
        ):
            raise RuntimeError(f"{name} display waveform array must have shape (500, 250).")
        if len(errors[name]["centroid"]) != K_TRIALS:
            raise RuntimeError(f"{name} localization trial count is not 500.")

    coefficient_stats = {
        "GI_MEAN": float(np.mean(to_cpu(gi))),
        "GI_MIN": float(np.min(to_cpu(gi))),
        "GI_MAX": float(np.max(to_cpu(gi))),
        "GY_MEAN": float(np.mean(to_cpu(Gy))),
        "GX_TO_Y_MEAN": float(np.mean(to_cpu(Gx_y))),
        "GZ_TO_Y_MEAN": float(np.mean(to_cpu(Gz_y))),
    }
    return (
        errors,
        dynamic_stats,
        coefficient_stats,
        true_analysis_cpu,
        true_display_cpu,
        recovered_trials_6s_Am,
        recovered_trials_display_Am,
    )


# 输出包含摘要统计、逐试验定位误差以及平均波形，保存后逐项回读验证。
SUMMARY_COLUMNS = [
    "ENVIRONMENT_NAME",
    "COMSOL_ENV_FILE",
    "COMSOL_THETA_AX_DEG",
    "M_CHANNELS",
    "MEAN_LE_centroid_ideal_mm",
    "SD_LE_centroid_ideal_mm",
    "SEM_LE_centroid_ideal_mm",
    "CI95_LOW_MEAN_LE_centroid_ideal_mm",
    "CI95_HIGH_MEAN_LE_centroid_ideal_mm",
    "MEAN_LE_centroid_gain_mm",
    "SD_LE_centroid_gain_mm",
    "SEM_LE_centroid_gain_mm",
    "CI95_LOW_MEAN_LE_centroid_gain_mm",
    "CI95_HIGH_MEAN_LE_centroid_gain_mm",
    "MEAN_LE_centroid_true_mm",
    "SD_LE_centroid_true_mm",
    "SEM_LE_centroid_true_mm",
    "CI95_LOW_MEAN_LE_centroid_true_mm",
    "CI95_HIGH_MEAN_LE_centroid_true_mm",
    "LOCALIZATION_ERROR_SUMMARY_STATISTIC",
    "LOCALIZATION_ERROR_DISPERSION_STATISTIC",
    "LOCALIZATION_ERROR_CI_METHOD",
    "LOCALIZATION_ERROR_UNIT",
    "BOOTSTRAP_N_RESAMPLES",
    "BOOTSTRAP_CONFIDENCE_LEVEL",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_PAIRED_ACROSS_MODELS",
    "N_sources",
    "K_TRIALS",
    "GRID_SPACING",
    "DIPOLE_MOMENT_Am",
    "ENV_BNORM_MEAN_nT",
    "ENV_BNORM_MIN_nT",
    "ENV_BNORM_MAX_nT",
    "ENV_BNORM_STD_nT",
    "ENV_BX_LOCAL_MEAN_nT",
    "ENV_BY_LOCAL_MEAN_nT",
    "ENV_BZ_LOCAL_MEAN_nT",
    "ENV_MAX_SENSOR_COORD_ERROR_m",
    "ENV_MAX_LOCAL_AXIS_ERROR",
    "ENV_MAX_BNORM_CHECK_ERROR_nT",
    "GROUND_TRUTH_MODEL",
    "BLOCH_Q_CONST",
    "BLOCH_GAMMA_RAD_PER_T",
    "BLOCH_TSE",
    "BLOCH_T2_ALLBUT_RSE",
    "BLOCH_NUCLEAR_SPIN",
    "BLOCH_P0_TARGET",
    "BLOCH_RPUMP_RATE",
    "DELTA_B_HWHM_MODE",
    "DELTA_B_HWHM_EFF_MEAN_nT",
    "DELTA_B_HWHM_EFF_MIN_nT",
    "DELTA_B_HWHM_EFF_MAX_nT",
    "DELTA_B_HWHM_EFF_STD_nT",
    "QP_BASELINE_MEAN",
    "QP_BASELINE_MIN",
    "QP_BASELINE_MAX",
    "RTOTAL_BASELINE_MEAN_PER_S",
    "RTOTAL_BASELINE_MIN_PER_S",
    "RTOTAL_BASELINE_MAX_PER_S",
    "P_PARALLEL_MEAN",
    "P_PARALLEL_MIN",
    "P_PARALLEL_MAX",
    "STEADY_STATE_SOLVER",
    "STEADY_STATE_MAX_ITER",
    "STEADY_STATE_ATOL",
    "STEADY_STATE_RTOL",
    "STEADY_STATE_DAMPING",
    "STEADY_STATE_ITERATIONS_USED",
    "STEADY_STATE_MAX_DELTA_P",
    "STEADY_STATE_MAX_RELATIVE_RESIDUAL",
    "STEADY_STATE_CONVERGED",
    "STEADY_STATE_SOLVE_TIME_S",
    "GI_MEAN",
    "GI_MIN",
    "GI_MAX",
    "GY_MEAN",
    "GX_TO_Y_MEAN",
    "GZ_TO_Y_MEAN",
    "NOISE_MODEL",
    "NOISE_ASD_FT_PER_SQRT_HZ",
    "NOISE_STD_FT_PER_SAMPLE",
    "NOISE_ASD_CONVENTION",
    "FILTER_LOW_HZ",
    "FILTER_HIGH_HZ",
    "FILTER_ORDER",
    "FILTER_METHOD",
    "FILTER_TOTAL_DURATION_S",
    "FILTER_EDGE_BUFFER_S",
    "ANALYSIS_DURATION_S",
    "WAVEFORM_DISPLAY_DURATION_S",
    "N_FILTER_SAMPLES",
    "N_ANALYSIS_SAMPLES",
    "N_WAVEFORM_DISPLAY_SAMPLES",
]


TRIAL_COLUMNS = [
    "trial_index",
    "LE_centroid_ideal_mm",
    "LE_centroid_gain_mm",
    "LE_centroid_true_mm",
]
TRIAL_COLUMNS.extend(
    [
        "FILTER_LOW_HZ",
        "FILTER_HIGH_HZ",
        "FILTER_ORDER",
        "FILTER_METHOD",
        "FILTER_TOTAL_DURATION_S",
        "FILTER_EDGE_BUFFER_S",
        "ANALYSIS_DURATION_S",
        "WAVEFORM_DISPLAY_DURATION_S",
        "N_FILTER_SAMPLES",
        "N_ANALYSIS_SAMPLES",
        "N_WAVEFORM_DISPLAY_SAMPLES",
    ]
)


MODEL_TRIAL_ERROR_COLUMNS = {
    "ideal": "LE_centroid_ideal_mm",
    "gain": "LE_centroid_gain_mm",
    "true": "LE_centroid_true_mm",
}
MODEL_SUMMARY_STAT_COLUMNS = {
    "ideal": {
        "mean_mm": "MEAN_LE_centroid_ideal_mm",
        "sd_mm": "SD_LE_centroid_ideal_mm",
        "sem_mm": "SEM_LE_centroid_ideal_mm",
        "ci_low_mm": "CI95_LOW_MEAN_LE_centroid_ideal_mm",
        "ci_high_mm": "CI95_HIGH_MEAN_LE_centroid_ideal_mm",
    },
    "gain": {
        "mean_mm": "MEAN_LE_centroid_gain_mm",
        "sd_mm": "SD_LE_centroid_gain_mm",
        "sem_mm": "SEM_LE_centroid_gain_mm",
        "ci_low_mm": "CI95_LOW_MEAN_LE_centroid_gain_mm",
        "ci_high_mm": "CI95_HIGH_MEAN_LE_centroid_gain_mm",
    },
    "true": {
        "mean_mm": "MEAN_LE_centroid_true_mm",
        "sd_mm": "SD_LE_centroid_true_mm",
        "sem_mm": "SEM_LE_centroid_true_mm",
        "ci_low_mm": "CI95_LOW_MEAN_LE_centroid_true_mm",
        "ci_high_mm": "CI95_HIGH_MEAN_LE_centroid_true_mm",
    },
}


def validate_summary_statistics_against_trials(stats_by_model, errors):
    """Verify mean, sample SD, SEM, CI ordering, and paired trial counts."""
    expected_models = set(MODEL_TRIAL_ERROR_COLUMNS)
    if set(stats_by_model) != expected_models:
        raise RuntimeError(
            "Localization-statistics model mismatch; "
            f"got {sorted(stats_by_model)}, expected {sorted(expected_models)}."
        )

    for model_name in MODEL_TRIAL_ERROR_COLUMNS:
        trial_errors = np.asarray(
            errors[model_name]["centroid"],
            dtype=np.float64,
        )
        stats = stats_by_model[model_name]
        if len(trial_errors) != K_TRIALS:
            raise RuntimeError(
                f"Localization errors for model {model_name!r} contain "
                f"{len(trial_errors)} trials; expected {K_TRIALS}."
            )
        if stats["n_trials"] != K_TRIALS:
            raise RuntimeError(
                f"Localization statistics for model {model_name!r} report "
                f"{stats['n_trials']} trials; expected {K_TRIALS}."
            )

        expected_mean = float(np.mean(trial_errors))
        expected_sd = float(np.std(trial_errors, ddof=1))
        expected_sem = float(expected_sd / np.sqrt(K_TRIALS))
        for statistic_name, expected_value in (
            ("mean_mm", expected_mean),
            ("sd_mm", expected_sd),
            ("sem_mm", expected_sem),
        ):
            if not np.isclose(
                stats[statistic_name],
                expected_value,
                rtol=1e-12,
                atol=1e-12,
            ):
                raise RuntimeError(
                    f"Localization statistic {statistic_name!r} for model "
                    f"{model_name!r} is {stats[statistic_name]!r}; expected "
                    f"{expected_value!r} from trial data."
                )

        ci_low = stats["ci_low_mm"]
        ci_high = stats["ci_high_mm"]
        if not np.isfinite(ci_low) or not np.isfinite(ci_high):
            raise RuntimeError(
                f"Localization bootstrap CI for model {model_name!r} is not finite."
            )
        if ci_low > ci_high:
            raise RuntimeError(
                f"Localization bootstrap CI for model {model_name!r} is unordered: "
                f"[{ci_low!r}, {ci_high!r}]."
            )


def validate_saved_outputs(waveform_reference_df):
    """Read saved CSV/NPZ outputs back and verify schema and numeric content."""
    summary_check_df = pd.read_csv(OUTPUT_SUMMARY_CSV)
    trial_check_df = pd.read_csv(OUTPUT_TRIAL_CSV)
    waveform_check_df = pd.read_csv(OUTPUT_WAVEFORM_CSV)

    if len(summary_check_df) != 1:
        raise RuntimeError(
            f"Saved summary CSV has {len(summary_check_df)} rows; expected 1."
        )
    if list(summary_check_df.columns) != SUMMARY_COLUMNS:
        missing = sorted(set(SUMMARY_COLUMNS) - set(summary_check_df.columns))
        extra = sorted(set(summary_check_df.columns) - set(SUMMARY_COLUMNS))
        raise RuntimeError(
            "Saved summary CSV column mismatch; "
            f"missing={missing}, extra={extra}."
        )
    legacy_summary_columns = {
        "LE_centroid_ideal",
        "STD_centroid_ideal",
        "LE_centroid_gain",
        "STD_centroid_gain",
        "LE_centroid_true",
        "STD_centroid_true",
    }
    unexpected_legacy = sorted(
        legacy_summary_columns.intersection(summary_check_df.columns)
    )
    if unexpected_legacy:
        raise RuntimeError(
            f"Saved summary CSV contains legacy RMSE-era columns: "
            f"{unexpected_legacy}."
        )
    expected_summary_metadata = {
        "LOCALIZATION_ERROR_SUMMARY_STATISTIC": "arithmetic_mean",
        "LOCALIZATION_ERROR_DISPERSION_STATISTIC": (
            "sample_standard_deviation_ddof1"
        ),
        "LOCALIZATION_ERROR_CI_METHOD": (
            "paired_nonparametric_percentile_bootstrap_ci_of_mean"
        ),
        "LOCALIZATION_ERROR_UNIT": "mm",
        "BOOTSTRAP_N_RESAMPLES": N_BOOTSTRAP,
        "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
        "BOOTSTRAP_SEED": BOOTSTRAP_SEED,
        "BOOTSTRAP_PAIRED_ACROSS_MODELS": True,
    }
    for metadata_name, expected_value in expected_summary_metadata.items():
        saved_value = summary_check_df.loc[0, metadata_name]
        if saved_value != expected_value:
            raise RuntimeError(
                f"Saved summary metadata {metadata_name!r} is "
                f"{saved_value!r}; expected {expected_value!r}."
            )

    if len(trial_check_df) != K_TRIALS:
        raise RuntimeError(
            f"Saved localization trial CSV has {len(trial_check_df)} rows; "
            f"expected {K_TRIALS}."
        )
    if list(trial_check_df.columns) != TRIAL_COLUMNS:
        missing = sorted(set(TRIAL_COLUMNS) - set(trial_check_df.columns))
        extra = sorted(set(trial_check_df.columns) - set(TRIAL_COLUMNS))
        raise RuntimeError(
            "Saved localization trial CSV column mismatch; "
            f"missing={missing}, extra={extra}."
        )
    expected_trial_index = np.arange(1, K_TRIALS + 1)
    if not np.array_equal(
        trial_check_df["trial_index"].to_numpy(),
        expected_trial_index,
    ):
        raise RuntimeError(
            f"Saved trial_index must be the integers 1 through {K_TRIALS}."
        )

    for model_name, trial_column in MODEL_TRIAL_ERROR_COLUMNS.items():
        trial_errors = trial_check_df[trial_column].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(trial_errors)):
            raise RuntimeError(
                f"Saved localization errors for model {model_name!r} contain "
                "NaN or Inf."
            )
        if np.any(trial_errors < 0.0):
            raise RuntimeError(
                f"Saved localization errors for model {model_name!r} contain "
                "negative values."
            )

        summary_columns = MODEL_SUMMARY_STAT_COLUMNS[model_name]
        expected_values = {
            "mean_mm": float(np.mean(trial_errors)),
            "sd_mm": float(np.std(trial_errors, ddof=1)),
        }
        expected_values["sem_mm"] = float(
            expected_values["sd_mm"] / np.sqrt(K_TRIALS)
        )
        for statistic_name, expected_value in expected_values.items():
            saved_value = float(
                summary_check_df.loc[
                    0,
                    summary_columns[statistic_name],
                ]
            )
            if (
                not np.isfinite(saved_value)
                or saved_value < 0.0
                or not np.isclose(
                    saved_value,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                )
            ):
                raise RuntimeError(
                    f"Saved {statistic_name} for model {model_name!r} is "
                    f"{saved_value!r}; expected {expected_value!r}."
                )

        ci_low = float(
            summary_check_df.loc[0, summary_columns["ci_low_mm"]]
        )
        ci_high = float(
            summary_check_df.loc[0, summary_columns["ci_high_mm"]]
        )
        if (
            not np.isfinite(ci_low)
            or not np.isfinite(ci_high)
            or ci_low < 0.0
            or ci_high < 0.0
            or ci_low > ci_high
        ):
            raise RuntimeError(
                f"Saved bootstrap CI for model {model_name!r} is invalid: "
                f"[{ci_low!r}, {ci_high!r}]."
            )

    if waveform_check_df.shape != waveform_reference_df.shape:
        raise RuntimeError(
            f"Saved waveform CSV shape {waveform_check_df.shape} differs from "
            f"the generated shape {waveform_reference_df.shape}."
        )
    if list(waveform_check_df.columns) != list(waveform_reference_df.columns):
        raise RuntimeError("Saved waveform CSV columns changed during round-trip.")
    legacy_waveform_csv = os.path.join(
        PROJECT_ROOT,
        (
            "06_COMSOL_theta5deg_waveform_summary_LongFilter12s_Center6s_"
            "WaveformCenter0p5s_Noise15fTperSqrtHz_"
            "WaveformOnly_IllustratorReady_v6.csv"
        ),
    )
    if os.path.isfile(legacy_waveform_csv):
        legacy_waveform_df = pd.read_csv(legacy_waveform_csv)
        if waveform_check_df.shape != legacy_waveform_df.shape:
            raise RuntimeError(
                f"Saved v7 waveform CSV shape {waveform_check_df.shape} differs "
                f"from v6 shape {legacy_waveform_df.shape}."
            )
        if list(waveform_check_df.columns) != list(legacy_waveform_df.columns):
            raise RuntimeError(
                "Saved v7 waveform CSV columns differ from the v6 waveform CSV."
            )
    required_waveform_columns = {
        "ideal_analysis_6s_mean_nAm",
        "gain_analysis_6s_mean_nAm",
        "true_analysis_6s_mean_nAm",
        "ideal_display_mean_nAm",
        "gain_display_mean_nAm",
        "true_display_mean_nAm",
    }
    if not required_waveform_columns.issubset(waveform_check_df.columns):
        missing = sorted(required_waveform_columns - set(waveform_check_df.columns))
        raise RuntimeError(
            f"Saved waveform CSV lacks mean-waveform columns: {missing}."
        )
    if any(
        column.startswith(("LE_", "MEAN_LE_", "SD_LE_", "SEM_LE_", "CI95_"))
        for column in waveform_check_df.columns
    ):
        raise RuntimeError(
            "Saved waveform CSV unexpectedly contains localization-error columns."
        )
    for column in waveform_check_df.columns:
        valid_values = waveform_check_df[column].dropna().to_numpy()
        if np.issubdtype(valid_values.dtype, np.number):
            if not np.all(np.isfinite(valid_values.astype(np.float64))):
                raise RuntimeError(
                    f"Saved waveform CSV column {column!r} contains Inf."
                )

    expected_npz_shapes = {
        "time_analysis_s": (N_ANALYSIS_SAMPLES,),
        "time_display_s": (N_WAVEFORM_DISPLAY_SAMPLES,),
        "true_waveform_analysis_6s_Am": (N_ANALYSIS_SAMPLES,),
        "true_waveform_display_0p5s_Am": (N_WAVEFORM_DISPLAY_SAMPLES,),
        "waveform_trials_6s": (K_TRIALS, N_ANALYSIS_SAMPLES),
        "waveform_trials_display_0p5s": (
            K_TRIALS,
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
        "ideal_waveform_trials_6s": (K_TRIALS, N_ANALYSIS_SAMPLES),
        "gain_waveform_trials_6s": (K_TRIALS, N_ANALYSIS_SAMPLES),
        "true_model_waveform_trials_6s": (K_TRIALS, N_ANALYSIS_SAMPLES),
        "ideal_waveform_trials_display_0p5s": (
            K_TRIALS,
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
        "gain_waveform_trials_display_0p5s": (
            K_TRIALS,
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
        "true_model_waveform_trials_display_0p5s": (
            K_TRIALS,
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
        "ideal_waveform_mean_display_0p5s": (
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
        "gain_waveform_mean_display_0p5s": (
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
        "true_model_waveform_mean_display_0p5s": (
            N_WAVEFORM_DISPLAY_SAMPLES,
        ),
    }
    with np.load(OUTPUT_WAVEFORM_NPZ) as npz_check:
        if set(npz_check.files) != set(expected_npz_shapes):
            missing = sorted(set(expected_npz_shapes) - set(npz_check.files))
            extra = sorted(set(npz_check.files) - set(expected_npz_shapes))
            raise RuntimeError(
                f"Saved waveform NPZ key mismatch; missing={missing}, extra={extra}."
            )
        for array_name, expected_shape in expected_npz_shapes.items():
            array = npz_check[array_name]
            if array.shape != expected_shape:
                raise RuntimeError(
                    f"Saved NPZ array {array_name!r} has shape {array.shape}; "
                    f"expected {expected_shape}."
                )
            if not np.all(np.isfinite(array)):
                raise RuntimeError(
                    f"Saved NPZ array {array_name!r} contains NaN or Inf."
                )
        for model_name, trials_key, mean_key in (
            (
                "ideal",
                "ideal_waveform_trials_display_0p5s",
                "ideal_waveform_mean_display_0p5s",
            ),
            (
                "gain",
                "gain_waveform_trials_display_0p5s",
                "gain_waveform_mean_display_0p5s",
            ),
            (
                "true",
                "true_model_waveform_trials_display_0p5s",
                "true_model_waveform_mean_display_0p5s",
            ),
        ):
            expected_mean_waveform = np.mean(npz_check[trials_key], axis=0)
            if not np.allclose(
                npz_check[mean_key],
                expected_mean_waveform,
                rtol=1e-12,
                atol=1e-18,
            ):
                raise RuntimeError(
                    f"Saved NPZ mean waveform for model {model_name!r} is not "
                    "the pointwise arithmetic mean of all trial waveforms."
                )


def compare_optional_independent_localization_trials(trial_df):
    """Warn, without stopping, if an optional independent trial file differs."""
    comparison_path = os.path.join(
        PROJECT_ROOT,
        (
            "06_COMSOL_theta5deg_LCMV_centroid_M128_K500_"
            "LinearTrueGT_AlgebraicSteadyState_DynamicHWHM_"
            "LongFilter12s_Center6s_Noise15fTperSqrtHz_"
            "MeanLocalizationError_trials.csv"
        ),
    )
    if not os.path.isfile(comparison_path):
        return

    comparison_df = pd.read_csv(comparison_path)
    missing_columns = sorted(
        set(MODEL_TRIAL_ERROR_COLUMNS.values()) - set(comparison_df.columns)
    )
    if missing_columns or len(comparison_df) != K_TRIALS:
        print(
            "WARNING: optional independent localization trial comparison was "
            f"skipped; rows={len(comparison_df)}, missing={missing_columns}."
        )
        return

    for model_name, column_name in MODEL_TRIAL_ERROR_COLUMNS.items():
        waveform_values = trial_df[column_name].to_numpy(dtype=np.float64)
        independent_values = comparison_df[column_name].to_numpy(dtype=np.float64)
        max_abs_difference = float(
            np.max(np.abs(waveform_values - independent_values))
        )
        if not np.allclose(
            waveform_values,
            independent_values,
            rtol=1e-12,
            atol=1e-12,
        ):
            print(
                "WARNING: optional independent localization trials differ for "
                f"model {model_name!r}; maximum absolute difference = "
                f"{max_abs_difference:.12g} mm."
            )


# 主流程依次完成环境加载、蒙特卡洛定位、波形恢复、文件校验和多格式绘图。
def main():
    validate_time_domain_configuration()
    validate_output_prefix(
        OUTPUT_SUMMARY_CSV,
        OUTPUT_TRIAL_CSV,
        OUTPUT_WAVEFORM_CSV,
        OUTPUT_WAVEFORM_NPZ,
        OUTPUT_FIGURE_PNG,
        OUTPUT_FIGURE_PDF,
        OUTPUT_FIGURE_SVG,
    )
    print(f"Array backend: {'CuPy/GPU' if USE_GPU else 'NumPy/CPU'}")
    print(f"Environment = {ENVIRONMENT_NAME}")
    print(f"COMSOL theta_ax = {COMSOL_THETA_AX_DEG:.3f} deg")
    print(f"Executed file: {os.path.abspath(__file__)}")
    print(f"SCRIPT_VERSION = {SCRIPT_VERSION}")
    print(f"K_TRIALS = {K_TRIALS}; MC_BATCH_SIZE = {MC_BATCH_SIZE}")
    print(
        f"Time flow: {FILTER_TOTAL_DURATION_S:g} s filter record -> "
        f"central {ANALYSIS_DURATION_S:g} s analysis -> central "
        f"{WAVEFORM_DISPLAY_DURATION_S:g} s display."
    )
    print(
        "Waveform recovery: "
        f"mode={WAVEFORM_RECOVERY_MODE!r}, "
        f"location={WAVEFORM_LOCATION_MODE!r}, "
        f"covariance={WAVEFORM_COVARIANCE_MODE!r}."
    )

    sensors, local_x, local_y, local_z, L0x, L0y, L0z = load_or_compute_leadfield(
        M_CHANNELS
    )
    env_csv = resolve_comsol_environment_csv()
    Bx0_np, By0_np, Bz0_np, env_stats, _env_df = load_comsol_environment(
        csv_path=env_csv,
        expected_channels=M_CHANNELS,
        sensors=sensors,
        local_x=local_x,
        local_y=local_y,
        local_z=local_z,
    )
    np.random.seed(SEED)
    if USE_GPU:
        cp.random.seed(SEED)

    (
        errors,
        dynamic_stats,
        coefficient_stats,
        true_analysis_6s_Am,
        true_display_0p5s_Am,
        recovered_trials_6s_Am,
        recovered_trials_display_Am,
    ) = compute_condition_errors(
        M_CHANNELS=M_CHANNELS,
        Bx0=xp.asarray(Bx0_np),
        By0=xp.asarray(By0_np),
        Bz0=xp.asarray(Bz0_np),
        L0x=L0x,
        L0y=L0y,
        L0z=L0z,
        source_grid_xp=xp.asarray(source_grid),
        r_q_xp=xp.asarray(r_q),
    )

    
    bootstrap_rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = bootstrap_rng.integers(
        low=0,
        high=K_TRIALS,
        size=(N_BOOTSTRAP, K_TRIALS),
        endpoint=False,
        dtype=np.int32,
    )
    ideal_stats = summarize_localization_errors(
        errors=errors["ideal"]["centroid"],
        model_name="ideal",
        bootstrap_indices=bootstrap_indices,
        confidence_level=BOOTSTRAP_CONFIDENCE_LEVEL,
    )
    gain_stats = summarize_localization_errors(
        errors=errors["gain"]["centroid"],
        model_name="gain",
        bootstrap_indices=bootstrap_indices,
        confidence_level=BOOTSTRAP_CONFIDENCE_LEVEL,
    )
    true_stats = summarize_localization_errors(
        errors=errors["true"]["centroid"],
        model_name="true",
        bootstrap_indices=bootstrap_indices,
        confidence_level=BOOTSTRAP_CONFIDENCE_LEVEL,
    )
    stats_by_model = {
        "ideal": ideal_stats,
        "gain": gain_stats,
        "true": true_stats,
    }
    validate_summary_statistics_against_trials(stats_by_model, errors)

    summary_row = {
        "ENVIRONMENT_NAME": ENVIRONMENT_NAME,
        "COMSOL_ENV_FILE": env_stats["COMSOL_ENV_FILE"],
        "COMSOL_THETA_AX_DEG": COMSOL_THETA_AX_DEG,
        "M_CHANNELS": M_CHANNELS,
        "MEAN_LE_centroid_ideal_mm": ideal_stats["mean_mm"],
        "SD_LE_centroid_ideal_mm": ideal_stats["sd_mm"],
        "SEM_LE_centroid_ideal_mm": ideal_stats["sem_mm"],
        "CI95_LOW_MEAN_LE_centroid_ideal_mm": ideal_stats["ci_low_mm"],
        "CI95_HIGH_MEAN_LE_centroid_ideal_mm": ideal_stats["ci_high_mm"],
        "MEAN_LE_centroid_gain_mm": gain_stats["mean_mm"],
        "SD_LE_centroid_gain_mm": gain_stats["sd_mm"],
        "SEM_LE_centroid_gain_mm": gain_stats["sem_mm"],
        "CI95_LOW_MEAN_LE_centroid_gain_mm": gain_stats["ci_low_mm"],
        "CI95_HIGH_MEAN_LE_centroid_gain_mm": gain_stats["ci_high_mm"],
        "MEAN_LE_centroid_true_mm": true_stats["mean_mm"],
        "SD_LE_centroid_true_mm": true_stats["sd_mm"],
        "SEM_LE_centroid_true_mm": true_stats["sem_mm"],
        "CI95_LOW_MEAN_LE_centroid_true_mm": true_stats["ci_low_mm"],
        "CI95_HIGH_MEAN_LE_centroid_true_mm": true_stats["ci_high_mm"],
        "LOCALIZATION_ERROR_SUMMARY_STATISTIC": "arithmetic_mean",
        "LOCALIZATION_ERROR_DISPERSION_STATISTIC": (
            "sample_standard_deviation_ddof1"
        ),
        "LOCALIZATION_ERROR_CI_METHOD": (
            "paired_nonparametric_percentile_bootstrap_ci_of_mean"
        ),
        "LOCALIZATION_ERROR_UNIT": "mm",
        "BOOTSTRAP_N_RESAMPLES": N_BOOTSTRAP,
        "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
        "BOOTSTRAP_SEED": BOOTSTRAP_SEED,
        "BOOTSTRAP_PAIRED_ACROSS_MODELS": True,
        "N_sources": N_sources,
        "K_TRIALS": K_TRIALS,
        "GRID_SPACING": GRID_SPACING,
        "DIPOLE_MOMENT_Am": DIPOLE_MOMENT,
        **{key: value for key, value in env_stats.items() if key != "COMSOL_ENV_FILE"},
        "GROUND_TRUTH_MODEL": GROUND_TRUTH_MODEL,
        "BLOCH_Q_CONST": BLOCH_Q_CONST,
        "BLOCH_GAMMA_RAD_PER_T": BLOCH_GAMMA_RAD_PER_T,
        "BLOCH_TSE": BLOCH_TSE,
        "BLOCH_T2_ALLBUT_RSE": BLOCH_T2_ALLBUT_RSE,
        "BLOCH_NUCLEAR_SPIN": BLOCH_NUCLEAR_SPIN,
        "BLOCH_P0_TARGET": BLOCH_P0_TARGET,
        "BLOCH_RPUMP_RATE": BLOCH_RPUMP_RATE,
        **dynamic_stats,
        **coefficient_stats,
        "NOISE_MODEL": "independent_white_gaussian",
        "NOISE_ASD_FT_PER_SQRT_HZ": NOISE_ASD_FT_PER_SQRT_HZ,
        "NOISE_STD_FT_PER_SAMPLE": NOISE_STD_T * 1e15,
        "NOISE_ASD_CONVENTION": "one_sided",
        "FILTER_LOW_HZ": FILTER_LOW_HZ,
        "FILTER_HIGH_HZ": FILTER_HIGH_HZ,
        "FILTER_ORDER": FILTER_ORDER,
        "FILTER_METHOD": FILTER_METHOD,
        "FILTER_TOTAL_DURATION_S": FILTER_TOTAL_DURATION_S,
        "FILTER_EDGE_BUFFER_S": FILTER_EDGE_BUFFER_S,
        "ANALYSIS_DURATION_S": ANALYSIS_DURATION_S,
        "WAVEFORM_DISPLAY_DURATION_S": WAVEFORM_DISPLAY_DURATION_S,
        "N_FILTER_SAMPLES": N_FILTER_SAMPLES,
        "N_ANALYSIS_SAMPLES": N_ANALYSIS_SAMPLES,
        "N_WAVEFORM_DISPLAY_SAMPLES": N_WAVEFORM_DISPLAY_SAMPLES,
    }
    missing = sorted(set(SUMMARY_COLUMNS) - set(summary_row))
    extra = sorted(set(summary_row) - set(SUMMARY_COLUMNS))
    if missing or extra:
        raise RuntimeError(
            f"Summary row/column mismatch; missing={missing}, extra={extra}."
        )
    summary_df = pd.DataFrame([summary_row], columns=SUMMARY_COLUMNS)

    trial_data = {
        "trial_index": np.arange(1, K_TRIALS + 1),
        "LE_centroid_ideal_mm": errors["ideal"]["centroid"],
        "LE_centroid_gain_mm": errors["gain"]["centroid"],
        "LE_centroid_true_mm": errors["true"]["centroid"],
    }
    time_metadata = {
        "FILTER_LOW_HZ": FILTER_LOW_HZ,
        "FILTER_HIGH_HZ": FILTER_HIGH_HZ,
        "FILTER_ORDER": FILTER_ORDER,
        "FILTER_METHOD": FILTER_METHOD,
        "FILTER_TOTAL_DURATION_S": FILTER_TOTAL_DURATION_S,
        "FILTER_EDGE_BUFFER_S": FILTER_EDGE_BUFFER_S,
        "ANALYSIS_DURATION_S": ANALYSIS_DURATION_S,
        "WAVEFORM_DISPLAY_DURATION_S": WAVEFORM_DISPLAY_DURATION_S,
        "N_FILTER_SAMPLES": N_FILTER_SAMPLES,
        "N_ANALYSIS_SAMPLES": N_ANALYSIS_SAMPLES,
        "N_WAVEFORM_DISPLAY_SAMPLES": N_WAVEFORM_DISPLAY_SAMPLES,
    }
    trial_data.update(time_metadata)
    trial_df = pd.DataFrame(trial_data)
    if list(trial_df.columns) != TRIAL_COLUMNS or len(trial_df) != K_TRIALS:
        raise RuntimeError("Trial CSV columns or row count are invalid.")
    waveform_df = build_waveform_outputs(
        true_analysis_6s_Am,
        true_display_0p5s_Am,
        recovered_trials_6s_Am,
        recovered_trials_display_Am,
    )
    for metadata_name, metadata_value in time_metadata.items():
        waveform_df[metadata_name] = metadata_value
    waveform_means = {
        model_name: np.mean(recovered_trials_display_Am[model_name], axis=0)
        for model_name in ("ideal", "gain", "true")
    }
    np.savez_compressed(
        OUTPUT_WAVEFORM_NPZ,
        time_analysis_s=t_analysis_vec,
        time_display_s=t_waveform_display_vec,
        true_waveform_analysis_6s_Am=true_analysis_6s_Am,
        true_waveform_display_0p5s_Am=true_display_0p5s_Am,
        waveform_trials_6s=recovered_trials_6s_Am["true"],
        waveform_trials_display_0p5s=recovered_trials_display_Am["true"],
        ideal_waveform_trials_6s=recovered_trials_6s_Am["ideal"],
        gain_waveform_trials_6s=recovered_trials_6s_Am["gain"],
        true_model_waveform_trials_6s=recovered_trials_6s_Am["true"],
        ideal_waveform_trials_display_0p5s=recovered_trials_display_Am["ideal"],
        gain_waveform_trials_display_0p5s=recovered_trials_display_Am["gain"],
        true_model_waveform_trials_display_0p5s=recovered_trials_display_Am["true"],
        ideal_waveform_mean_display_0p5s=waveform_means["ideal"],
        gain_waveform_mean_display_0p5s=waveform_means["gain"],
        true_model_waveform_mean_display_0p5s=waveform_means["true"],
    )
    summary_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    trial_df.to_csv(OUTPUT_TRIAL_CSV, index=False)
    waveform_df.to_csv(OUTPUT_WAVEFORM_CSV, index=False)
    validate_saved_outputs(waveform_df)
    compare_optional_independent_localization_trials(trial_df)
    plot_waveform_recovery(waveform_df)

    print(
        f"\nLocalization-error summary across {K_TRIALS} paired Monte Carlo trials"
    )
    print("Primary statistic: arithmetic mean localization error")
    print("Dispersion statistic: sample SD (ddof=1)")
    print(
        "Confidence interval: paired nonparametric percentile bootstrap "
        f"{100.0 * BOOTSTRAP_CONFIDENCE_LEVEL:g}% CI"
    )
    print(f"Bootstrap resamples: {N_BOOTSTRAP}")
    for display_name, stats in (
        ("Ideal model", ideal_stats),
        ("Gain-corrected model", gain_stats),
        ("Residual-field-aware model", true_stats),
    ):
        print(f"\n{display_name}")
        print(f"  Mean localization error = {stats['mean_mm']:.6f} mm")
        print(f"  Sample SD = {stats['sd_mm']:.6f} mm")
        print(f"  SEM = {stats['sem_mm']:.6f} mm")
        print(
            "  Bootstrap 95% CI of mean = "
            f"[{stats['ci_low_mm']:.6f}, {stats['ci_high_mm']:.6f}] mm"
        )

    print(f"\nSummary CSV saved to: {OUTPUT_SUMMARY_CSV}")
    print(f"Localization trials CSV saved to: {OUTPUT_TRIAL_CSV}")
    print(f"Waveform CSV saved to: {OUTPUT_WAVEFORM_CSV}")
    print(f"Waveform NPZ saved to: {OUTPUT_WAVEFORM_NPZ}")
    print(f"Combined PNG saved to: {OUTPUT_FIGURE_PNG}")
    print(f"Combined PDF saved to: {OUTPUT_FIGURE_PDF}")
    print(f"Combined SVG saved to: {OUTPUT_FIGURE_SVG}")
    for model_name, model_paths in OUTPUT_PANEL_PATHS.items():
        print(
            f"{model_name} panel PDF saved to: {model_paths['pdf']}"
        )
        print(
            f"{model_name} panel SVG saved to: {model_paths['svg']}"
        )


if __name__ == "__main__":
    main()
