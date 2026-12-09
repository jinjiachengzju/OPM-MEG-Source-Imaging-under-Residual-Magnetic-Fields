import os
import sys
import time

import numpy as np
import pandas as pd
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


# 优先在 GPU 上执行批量运算，并在结果汇总或写盘前显式转换回 NumPy 数组。
def to_cpu(array):
    if USE_GPU and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return array


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.fig5c_statistics import (
    BOOTSTRAP_CONFIDENCE_LEVEL,
    BOOTSTRAP_SEED,
    K_TRIALS,
    N_BOOTSTRAP,
    TRIAL_COLUMNS,
    build_localization_summary,
    read_localization_csv,
    write_summary_csv,
)
from src.forward_model.bloch_ground_truth import calc_dynamic_q_rtotal_vec
from src.forward_model.mismatch_builder import build_L_gain, build_L_ideal, build_L_true
from src.forward_model.physics_matrix import calc_Gx_to_y, calc_Gy, calc_Gz_to_y, calc_gi
from src.inverse_solver.solvers import LCMVSolver


# 实验参数固定为 128 通道、配对噪声试验和统一的长记录零相位滤波方案。
R_HEAD = 0.10
R_SENSORS = 0.11
GRID_SPACING = 0.008
DIPOLE_MOMENT = 10e-9

SCRIPT_NUMBER = "06"
ETA = 0.5
FS = 500
SEED = 20260601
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

# 动态线宽由每个 COMSOL 通道的自洽稳态弛豫率决定，而不是使用全局常数。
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
# 磁屏蔽环境从固定 COMSOL 场表读取，角度和文件名同时用于一致性校验。
ENVIRONMENT_NAME = "COMSOL_five_layer_one_end_closed_theta5deg"
COMSOL_THETA_AX_DEG = 5.0
COMSOL_ENV_FILENAME = "sensor_B_local_M128_theta5deg.csv"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")

OUTPUT_SUMMARY_CSV = os.path.join(
    PROJECT_ROOT,
    (
        "06_COMSOL_theta5deg_LCMV_centroid_M128_K500_"
        "LinearTrueGT_AlgebraicSteadyState_DynamicHWHM_"
        "LongFilter12s_Center6s_Noise15fTperSqrtHz_"
        "MeanLocalizationError_summary.csv"
    ),
)
OUTPUT_TRIAL_CSV = os.path.join(
    PROJECT_ROOT,
    (
        "06_COMSOL_theta5deg_LCMV_centroid_M128_K500_"
        "LinearTrueGT_AlgebraicSteadyState_DynamicHWHM_"
        "LongFilter12s_Center6s_Noise15fTperSqrtHz_"
        "MeanLocalizationError_trials.csv"
    ),
)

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


# 时域辅助函数负责验证窗口长度、执行带通滤波并裁取不受边缘瞬态影响的中心片段。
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


# 半球源网格与 Fibonacci 传感器阵列共同确定解析 Biot–Savart 导联场。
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


# COMSOL 数据加载阶段检查通道编号、坐标和局部三轴磁场，防止环境表错位。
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


# 定位误差摘要以算术均值为主，同时报告样本标准差、标准误和配对自助置信区间。
# 自洽代数求解器以阻尼迭代更新极化与弛豫率，并对残差和收敛状态进行诊断。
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


# 三种前向模型共享同一组噪声 realization，确保模型间误差比较保持严格配对。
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
    """Compare three inverse models in one fixed COMSOL environment."""
    Bx0 = xp.asarray(Bx0, dtype=float).reshape(-1)
    By0 = xp.asarray(By0, dtype=float).reshape(-1)
    Bz0 = xp.asarray(Bz0, dtype=float).reshape(-1)
    expected_shape = (M_CHANNELS,)
    for name, component in (("Bx0", Bx0), ("By0", By0), ("Bz0", Bz0)):
        if component.shape != expected_shape:
            raise ValueError(
                f"Unexpected {name} shape: {component.shape}; expected {expected_shape}."
            )
        if not bool(to_cpu(xp.all(xp.isfinite(component)))):
            raise ValueError(f"{name} contains NaN or Inf.")

    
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
        raise ValueError(
            "Unexpected dynamic linewidth shape: "
            f"{delta_B_hwhm_eff.shape}; expected {expected_shape}; {condition_text}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(delta_B_hwhm_eff)))):
        raise ValueError(f"Dynamic linewidth contains NaN or Inf; {condition_text}.")
    if not bool(to_cpu(xp.all(delta_B_hwhm_eff > 0))):
        raise ValueError(f"Dynamic linewidth contains non-positive values; {condition_text}.")

    gi = calc_gi(Bx0, By0, Bz0, delta_B_hwhm_eff)
    Gy = calc_Gy(Bx0, By0, Bz0, delta_B_hwhm_eff)
    Gx_y = calc_Gx_to_y(Bx0, By0, Bz0, gi, delta_B_hwhm_eff)
    Gz_y = calc_Gz_to_y(Bx0, By0, Bz0, gi, delta_B_hwhm_eff)

    L_ideal = build_L_ideal(L0y)
    L_gain = build_L_gain(Gy, L0y)
    L_true = build_L_true(L0x, L0y, L0z, Gy, Gx_y, Gz_y)
    expected_leadfield_shape = (M_CHANNELS, 3 * N_sources)
    for name, leadfield in (
        ("L_ideal", L_ideal),
        ("L_gain", L_gain),
        ("L_true", L_true),
    ):
        if leadfield.shape != expected_leadfield_shape:
            raise ValueError(
                f"Unexpected {name} shape: {leadfield.shape}; "
                f"expected {expected_leadfield_shape}; {condition_text}."
            )

    model_leadfields = (("ideal", L_ideal), ("gain", L_gain), ("true", L_true))
    noise_traces = {
        name: LCMVSolver(reg=LCMV_REG).prepare_noise_trace(L_algo)
        for name, L_algo in model_leadfields
    }

    errors = {
        "ideal": {"centroid": []},
        "gain": {"centroid": []},
        "true": {"centroid": []},
    }

    true_Q_template_long = xp.zeros((3 * N_sources, N_FILTER_SAMPLES))
    true_Q_template_long[3 * idx : 3 * idx + 3, :] = xp.outer(
        xp.asarray(tangent_vec * DIPOLE_MOMENT), sine_wave_long
    )
    if true_Q_template_long.shape[-1] != N_FILTER_SAMPLES:
        raise RuntimeError("The long source template must contain 6000 samples.")
    if not bool(to_cpu(xp.all(xp.isfinite(true_Q_template_long)))):
        raise RuntimeError("The long source template contains NaN or Inf.")

    
    B_clean_long_t = L_true @ true_Q_template_long + B_DC
    expected_long_shape = (M_CHANNELS, N_FILTER_SAMPLES)
    if B_clean_long_t.shape != expected_long_shape:
        raise RuntimeError(
            f"Unexpected B_clean_long_t shape: {B_clean_long_t.shape}; "
            f"expected {expected_long_shape}; {condition_text}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(B_clean_long_t)))):
        raise RuntimeError(f"B_clean_long_t contains NaN or Inf; {condition_text}.")

    valid_trial_count = 0
    with tqdm(
        total=K_TRIALS,
        desc="Monte Carlo",
        leave=False,
        position=1,
    ) as mc_pbar:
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
                raise RuntimeError(
                    f"Unexpected long-noise batch shape: "
                    f"{noise_long_batch_t.shape}; expected {expected_noise_shape}."
                )
            if not bool(to_cpu(xp.all(xp.isfinite(noise_long_batch_t)))):
                raise RuntimeError("Long white-noise batch contains NaN or Inf.")

            B_raw_long_batch_t = B_clean_long_t[None, :, :] + noise_long_batch_t
            B_filtered_long_batch_t = bandpass_filter(B_raw_long_batch_t)
            if B_filtered_long_batch_t.shape != expected_noise_shape:
                raise RuntimeError("Unexpected filtered long-record batch shape.")
            B_analysis_batch_t = crop_central_analysis_6s(
                B_filtered_long_batch_t
            )
            expected_analysis_batch_shape = (
                batch_size,
                M_CHANNELS,
                N_ANALYSIS_SAMPLES,
            )
            if B_analysis_batch_t.shape != expected_analysis_batch_shape:
                raise RuntimeError(
                    f"Unexpected analysis batch shape: {B_analysis_batch_t.shape}; "
                    f"expected {expected_analysis_batch_shape}."
                )

            for trial_index in range(batch_size):
                B_analysis_t = B_analysis_batch_t[trial_index]
                if B_analysis_t.shape != (M_CHANNELS, N_ANALYSIS_SAMPLES):
                    raise RuntimeError(
                        "LCMV input must have shape "
                        f"({M_CHANNELS}, {N_ANALYSIS_SAMPLES})."
                    )

                solver = LCMVSolver(reg=LCMV_REG)
                solver.fit_cov(B_analysis_t)
                for name, L_algo in model_leadfields:
                    E = solver.predict_power(
                        L_algo,
                        noise_trace=noise_traces[name],
                    )
                    if not bool(to_cpu(xp.all(xp.isfinite(E)))):
                        raise RuntimeError(
                            f"Non-finite LCMV power for model {name}; {condition_text}."
                        )
                    mask = E > (ETA * xp.max(E))
                    if not bool(to_cpu(xp.any(mask))):
                        raise RuntimeError(
                            f"Empty half-maximum region for model {name}; {condition_text}."
                        )
                    centroid_denominator = xp.sum(E[mask])
                    denominator_cpu = float(to_cpu(centroid_denominator))
                    if not np.isfinite(denominator_cpu) or denominator_cpu <= 0.0:
                        raise RuntimeError(
                            f"Invalid centroid denominator for model {name}: "
                            f"{denominator_cpu}; {condition_text}."
                        )
                    r_star = (
                        xp.sum(E[mask, None] * source_grid_xp[mask], axis=0)
                        / centroid_denominator
                    )
                    le_centroid = float(
                        to_cpu(xp.linalg.norm(r_star - r_q_xp) * 1000.0)
                    )
                    if not np.isfinite(le_centroid):
                        raise RuntimeError(
                            f"Non-finite localization error for model {name}."
                        )
                    errors[name]["centroid"].append(le_centroid)

                valid_trial_count += 1
                mc_pbar.update(1)

    if valid_trial_count != K_TRIALS:
        raise RuntimeError(
            f"Completed {valid_trial_count} valid trials; expected {K_TRIALS}."
        )
    for name in errors:
        if len(errors[name]["centroid"]) != K_TRIALS:
            raise RuntimeError(
                f"Model {name} has {len(errors[name]['centroid'])} valid trials; "
                f"expected {K_TRIALS}."
            )

    coefficient_stats = {
        "GI_MEAN": float(np.mean(to_cpu(gi))),
        "GI_MIN": float(np.min(to_cpu(gi))),
        "GI_MAX": float(np.max(to_cpu(gi))),
        "GY_MEAN": float(np.mean(to_cpu(Gy))),
        "GX_TO_Y_MEAN": float(np.mean(to_cpu(Gx_y))),
        "GZ_TO_Y_MEAN": float(np.mean(to_cpu(Gz_y))),
    }
    return errors, dynamic_stats, coefficient_stats


# 主流程装载固定场环境、运行蒙特卡洛定位并输出可复核的摘要与原始试验 CSV。
def main():
    validate_time_domain_configuration()
    validate_output_prefix(OUTPUT_SUMMARY_CSV, OUTPUT_TRIAL_CSV)
    print(f"Array backend: {'CuPy/GPU' if USE_GPU else 'NumPy/CPU'}")
    if USE_GPU:
        print(
            "Bandpass filter backend: "
            f"{'CuPy/GPU' if GPU_FILTER_AVAILABLE else 'SciPy/CPU fallback with GPU<->CPU transfer'}"
        )
    print(f"Environment = {ENVIRONMENT_NAME}")
    print(f"COMSOL theta_ax = {COMSOL_THETA_AX_DEG:.3f} deg")
    print(f"M_CHANNELS = {M_CHANNELS}")
    print(f"N_sources = {N_sources}")
    print(f"K_TRIALS = {K_TRIALS}")
    print(
        "Linewidth model: channel-wise dynamic HWHM only; "
        "delta_B_hwhm_eff = Rtotal_ss / BLOCH_GAMMA_RAD_PER_T. "
        "No fixed 2 nT linewidth is used."
    )
    print(
        "Sensor white-noise ASD = "
        f"{NOISE_ASD_FT_PER_SQRT_HZ:.3f} fT/sqrt(Hz)"
    )
    print(
        "Equivalent time-domain noise STD = "
        f"{NOISE_STD_T * 1e15:.3f} fT/sample at FS = {FS} Hz"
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

    print(f"COMSOL environment file: {env_csv}")
    print(
        "Sensor field magnitude [min, mean, std, max] nT = "
        f"[{env_stats['ENV_BNORM_MIN_nT']:.6f}, "
        f"{env_stats['ENV_BNORM_MEAN_nT']:.6f}, "
        f"{env_stats['ENV_BNORM_STD_nT']:.6f}, "
        f"{env_stats['ENV_BNORM_MAX_nT']:.6f}]"
    )

    np.random.seed(SEED)
    if USE_GPU:
        cp.random.seed(SEED)

    source_grid_xp = xp.asarray(source_grid)
    r_q_xp = xp.asarray(r_q)
    errors, dynamic_stats, coefficient_stats = compute_condition_errors(
        M_CHANNELS=M_CHANNELS,
        Bx0=xp.asarray(Bx0_np),
        By0=xp.asarray(By0_np),
        Bz0=xp.asarray(Bz0_np),
        L0x=L0x,
        L0y=L0y,
        L0z=L0z,
        source_grid_xp=source_grid_xp,
        r_q_xp=r_q_xp,
    )

    summary_row = {
        "ENVIRONMENT_NAME": ENVIRONMENT_NAME,
        "COMSOL_ENV_FILE": env_stats["COMSOL_ENV_FILE"],
        "COMSOL_THETA_AX_DEG": COMSOL_THETA_AX_DEG,
        "M_CHANNELS": M_CHANNELS,
        "LOCALIZATION_ERROR_SUMMARY_STATISTIC": "arithmetic_mean",
        "LOCALIZATION_ERROR_DISPERSION_STATISTIC": (
            "sample_standard_deviation_ddof1"
        ),
        "LOCALIZATION_ERROR_CI_METHOD": (
            "paired_nonparametric_bootstrap_percentile_ci_of_mean"
        ),
        "BOOTSTRAP_N_RESAMPLES": N_BOOTSTRAP,
        "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
        "BOOTSTRAP_SEED": BOOTSTRAP_SEED,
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

    trial_df = pd.DataFrame(
        {
            "trial_index": np.arange(1, K_TRIALS + 1),
            "LE_centroid_ideal_mm": errors["ideal"]["centroid"],
            "LE_centroid_gain_mm": errors["gain"]["centroid"],
            "LE_centroid_true_mm": errors["true"]["centroid"],
        }
    )
    trial_df["FILTER_LOW_HZ"] = FILTER_LOW_HZ
    trial_df["FILTER_HIGH_HZ"] = FILTER_HIGH_HZ
    trial_df["FILTER_ORDER"] = FILTER_ORDER
    trial_df["FILTER_METHOD"] = FILTER_METHOD
    trial_df["FILTER_TOTAL_DURATION_S"] = FILTER_TOTAL_DURATION_S
    trial_df["FILTER_EDGE_BUFFER_S"] = FILTER_EDGE_BUFFER_S
    trial_df["ANALYSIS_DURATION_S"] = ANALYSIS_DURATION_S
    trial_df["WAVEFORM_DISPLAY_DURATION_S"] = WAVEFORM_DISPLAY_DURATION_S
    trial_df["N_FILTER_SAMPLES"] = N_FILTER_SAMPLES
    trial_df["N_ANALYSIS_SAMPLES"] = N_ANALYSIS_SAMPLES
    trial_df["N_WAVEFORM_DISPLAY_SAMPLES"] = N_WAVEFORM_DISPLAY_SAMPLES
    summary_df, stats_by_model = build_localization_summary(trial_df, summary_row)
    trial_df.to_csv(OUTPUT_TRIAL_CSV, index=False, columns=TRIAL_COLUMNS)
    pd.testing.assert_frame_equal(
        read_localization_csv(OUTPUT_TRIAL_CSV),
        trial_df,
        check_dtype=False,
        check_exact=True,
    )
    write_summary_csv(summary_df, OUTPUT_SUMMARY_CSV)

    print(f"\nLocalization-error summary across {K_TRIALS} Monte Carlo trials")
    display_models = (
        ("Ideal model", stats_by_model["ideal"]),
        ("Gain-corrected model", stats_by_model["gain"]),
        ("Residual-field-aware model", stats_by_model["true"]),
    )
    for display_name, stats in display_models:
        print(f"\n{display_name}:")
        print(f"  Mean localization error = {stats['mean_mm']:.6f} mm")
        print(f"  Sample SD = {stats['std_mm']:.6f} mm")
        print(f"  SEM = {stats['sem_mm']:.6f} mm")
        print(
            "  Bootstrap 95% CI of mean = "
            f"[{stats['ci95_low_mm']:.6f}, "
            f"{stats['ci95_high_mm']:.6f}] mm"
        )
        print(f"  RMS localization error = {stats['rms_mm']:.6f} mm")
        print(
            "  Bootstrap 95% CI of RMS = "
            f"[{stats['rms_ci95_low_mm']:.6f}, "
            f"{stats['rms_ci95_high_mm']:.6f}] mm"
        )
    print(f"\nSummary saved to: {OUTPUT_SUMMARY_CSV}")
    print(f"Trial-level errors saved to: {OUTPUT_TRIAL_CSV}")


if __name__ == "__main__":
    main()
