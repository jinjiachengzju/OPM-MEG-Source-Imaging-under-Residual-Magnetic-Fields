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


# 优先使用 CuPy 加速批量矩阵与滤波运算；无可用 GPU 时保持相同接口并回退到 NumPy。
def to_cpu(array):
    if USE_GPU and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return array


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.forward_model.bloch_ground_truth import calc_dynamic_q_rtotal_vec
from src.forward_model.mismatch_builder import build_L_gain, build_L_ideal, build_L_true
from src.forward_model.physics_matrix import calc_Gx_to_y, calc_Gy, calc_Gz_to_y, calc_gi
from src.inverse_solver.solvers import LCMVSolver


# 统一定义头模、传感器阵列、采样和蒙特卡洛实验参数，所有物理量均使用 SI 单位。
R_HEAD = 0.10
R_SENSORS = 0.11
GRID_SPACING = 0.008
DIPOLE_MOMENT = 10e-9


DELTA_B_HWHM = 2e-9

SCRIPT_NUMBER = "03"
ETA = 0.5
FS = 500
K_TRIALS = 500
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

# 通过自洽稳态极化计算通道相关线宽，避免在残余场变化时使用固定响应宽度。
GROUND_TRUTH_MODEL = "linear_true_algebraic_dynamic_hwhm"
BLOCH_Q_CONST = 1.0
BLOCH_GAMMA_RAD_PER_T = 2 * np.pi * 28e9
BLOCH_TSE = 1.261e-5
BLOCH_T2_ALLBUT_RSE = 7.2535e-4
BLOCH_NUCLEAR_SPIN = 1.5
BLOCH_P0_TARGET = 0.8
BLOCH_RPUMP_RATE = BLOCH_P0_TARGET / BLOCH_T2_ALLBUT_RSE
DELTA_B_HWHM_MODE = (
    "algebraic_self_consistent_"
    "Rtotal_over_gamma"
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

# 图 3(a–c) 同时扫描残余场强度与轴向梯度，用于构建二维定位误差参数空间。
M_CHANNELS_LIST = [128]
B_res_nT_list = np.round(np.arange(0.0, 5.0 + 0.25, 0.5), 6)
B_res_T_list = B_res_nT_list * 1e-9
GZZ_grad_nT_per_m_list = np.round(np.arange(0.0, 100.0 + 2.5, 5.0), 6)
GZZ_grad_T_per_m_list = GZZ_grad_nT_per_m_list * 1e-9

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
OUTPUT_CSV = os.path.join(
    PROJECT_ROOT,
    "03_simulation_results_Bres0to5_step0p5_Gzz0to100_step5_LCMV_centroid_M128_K500_LinearTrueGT_AlgebraicSteadyState_DynamicHWHM_LongFilter12s_Center6s_Noise15fTperSqrtHz.csv",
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


# 以下工具负责时域长度校验、零相位带通滤波以及中心分析窗口的精确裁剪。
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


# 在半球源空间和固定 Fibonacci 传感器阵列上构造解析 Biot–Savart 导联场。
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


# 结果按扫描条件增量写入 CSV，并利用已完成键支持长时间任务断点续算。
def read_completed_keys(output_csv):
    if not os.path.exists(output_csv):
        return set()

    existing = pd.read_csv(output_csv)
    required = {"M_CHANNELS", "B_res_nT", "GZZ_grad_nT_per_m"}
    if not required.issubset(existing.columns):
        return set()

    return {
        (
            int(row.M_CHANNELS),
            round(float(row.B_res_nT), 6),
            round(float(row.GZZ_grad_nT_per_m), 6),
        )
        for row in existing.itertuples(index=False)
    }


def append_result(row, output_csv):
    if set(row) != set(CSV_COLUMNS):
        missing = sorted(set(CSV_COLUMNS) - set(row))
        extra = sorted(set(row) - set(CSV_COLUMNS))
        raise ValueError(f"CSV row/column mismatch; missing={missing}, extra={extra}")
    df = pd.DataFrame([row], columns=CSV_COLUMNS)
    write_header = not os.path.exists(output_csv)
    df.to_csv(output_csv, mode="a", header=write_header, index=False)


def summarize_errors(errors):
    errors = np.array(errors)
    return float(np.sqrt(np.mean(errors**2))), float(np.std(errors))


# 对每个通道求解三维自洽稳态方程，再由总弛豫率换算动态半高半宽。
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


# 对单个场条件生成三种前向模型，并在配对噪声试验中统计 LCMV 质心定位误差。
def compute_condition_errors(
    M_CHANNELS,
    B_mag,
    GZZ_GRAD,
    B_res_nT,
    GZZ_grad_nT_per_m,
    sensors_xp,
    local_x_xp,
    local_y_xp,
    local_z_xp,
    L0x,
    L0y,
    L0z,
    source_grid_xp,
    r_q_xp,
):
    B_global_x = -0.5 * GZZ_GRAD * sensors_xp[:, 0]
    B_global_y = -0.5 * GZZ_GRAD * sensors_xp[:, 1]
    B_global_z = B_mag + GZZ_GRAD * sensors_xp[:, 2]

    B_global = xp.column_stack((B_global_x, B_global_y, B_global_z))
    Bx0 = xp.sum(B_global * local_x_xp, axis=1)
    By0 = xp.sum(B_global * local_y_xp, axis=1)
    Bz0 = xp.sum(B_global * local_z_xp, axis=1)
    B_DC = By0.reshape(-1, 1)

    condition_text = (
        f"B_res_nT={float(B_res_nT):.6g}, "
        f"GZZ_grad_nT_per_m={float(GZZ_grad_nT_per_m):.6g}, "
        f"M_CHANNELS={M_CHANNELS}"
    )

    
    delta_B_hwhm_eff, dynamic_stats = (
        compute_dynamic_channel_hwhm_algebraic(
            Bx0=Bx0,
            By0=By0,
            Bz0=Bz0,
            condition_text=condition_text,
        )
    )
    expected_shape = (M_CHANNELS,)
    if delta_B_hwhm_eff.shape != expected_shape:
        raise ValueError(
            "Unexpected dynamic linewidth shape: "
            f"{delta_B_hwhm_eff.shape}; expected {expected_shape}; {condition_text}."
        )

    all_finite = bool(to_cpu(xp.all(xp.isfinite(delta_B_hwhm_eff))))
    if not all_finite:
        raise ValueError(f"Dynamic linewidth contains NaN or Inf; {condition_text}.")

    all_positive = bool(to_cpu(xp.all(delta_B_hwhm_eff > 0)))
    if not all_positive:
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

    return errors, dynamic_stats


# 输出字段同时保留实验条件、收敛诊断和三种模型的误差统计，便于后续复核。
CSV_COLUMNS = [
    "M_CHANNELS",
    "B_res_nT",
    "GZZ_grad_nT_per_m",
    "LE_centroid_ideal",
    "STD_centroid_ideal",
    "LE_centroid_gain",
    "STD_centroid_gain",
    "LE_centroid_true",
    "STD_centroid_true",
    "N_sources",
    "K_TRIALS",
    "GRID_SPACING",
    "DELTA_B_HWHM_nT",
    "DIPOLE_MOMENT_Am",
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


# 主流程遍历二维扫描网格，复用导联场缓存并持续保存每个已完成条件。
def main():
    validate_time_domain_configuration()
    validate_output_prefix(OUTPUT_CSV)
    total_conditions = len(M_CHANNELS_LIST) * len(B_res_nT_list) * len(GZZ_grad_nT_per_m_list)
    if total_conditions != 231:
        raise RuntimeError(f"Unexpected number of sweep conditions: {total_conditions}; expected 231.")
    completed_keys = read_completed_keys(OUTPUT_CSV)

    print(f"Array backend: {'CuPy/GPU' if USE_GPU else 'NumPy/CPU'}")
    if USE_GPU:
        print(
            "Bandpass filter backend: "
            f"{'CuPy/GPU' if GPU_FILTER_AVAILABLE else 'SciPy/CPU fallback with GPU<->CPU transfer'}"
        )
    print(
        "Sensor white-noise ASD = "
        f"{NOISE_ASD_FT_PER_SQRT_HZ:.3f} "
        "fT/sqrt(Hz)"
    )
    print(
        "Equivalent time-domain noise STD = "
        f"{NOISE_STD_T * 1e15:.3f} "
        "fT/sample at "
        f"FS = {FS} Hz"
    )
    print("Using centroid-only output CSV with algebraic dynamic-linewidth ground truth.")
    print(f"M_CHANNELS_LIST = {M_CHANNELS_LIST}")
    print(f"B_res_nT_list = {B_res_nT_list.tolist()}")
    print(f"GZZ_grad_nT_per_m_list = {GZZ_grad_nT_per_m_list.tolist()}")
    print(f"Total conditions = {total_conditions}")
    print(f"K_TRIALS = {K_TRIALS}")
    print(f"Already completed conditions = {len(completed_keys)}")

    source_grid_xp = xp.asarray(source_grid)
    r_q_xp = xp.asarray(r_q)

    with tqdm(total=total_conditions, desc="Total sweep", position=0) as pbar:
        for m_idx, M_CHANNELS in enumerate(M_CHANNELS_LIST):
            print(f"\nPreparing leadfield for M_CHANNELS = {M_CHANNELS}")
            print(f"N_sources = {N_sources}")
            sensors, local_x, local_y, local_z, L0x, L0y, L0z = load_or_compute_leadfield(
                M_CHANNELS
            )

            sensors_xp = xp.asarray(sensors)
            local_x_xp = xp.asarray(local_x)
            local_y_xp = xp.asarray(local_y)
            local_z_xp = xp.asarray(local_z)

            for g_idx, (GZZ_grad_nT_per_m, GZZ_GRAD) in enumerate(
                zip(GZZ_grad_nT_per_m_list, GZZ_grad_T_per_m_list)
            ):
                for b_idx, (B_res_nT, B_mag) in enumerate(
                    zip(B_res_nT_list, B_res_T_list)
                ):
                    key = (
                        M_CHANNELS,
                        round(float(B_res_nT), 6),
                        round(float(GZZ_grad_nT_per_m), 6),
                    )
                    if key in completed_keys:
                        pbar.update(1)
                        continue

                    condition_seed = (
                        SEED
                        + m_idx * 1_000_000
                        + g_idx * 10_000
                        + b_idx * 100
                    )
                    np.random.seed(condition_seed)
                    if USE_GPU:
                        cp.random.seed(condition_seed)

                    errors, dynamic_stats = compute_condition_errors(
                        M_CHANNELS,
                        B_mag,
                        GZZ_GRAD,
                        B_res_nT,
                        GZZ_grad_nT_per_m,
                        sensors_xp,
                        local_x_xp,
                        local_y_xp,
                        local_z_xp,
                        L0x,
                        L0y,
                        L0z,
                        source_grid_xp,
                        r_q_xp,
                    )

                    centroid_ideal, std_centroid_ideal = summarize_errors(
                        errors["ideal"]["centroid"]
                    )
                    centroid_gain, std_centroid_gain = summarize_errors(
                        errors["gain"]["centroid"]
                    )
                    centroid_true, std_centroid_true = summarize_errors(
                        errors["true"]["centroid"]
                    )

                    row = {
                        "M_CHANNELS": M_CHANNELS,
                        "B_res_nT": float(B_res_nT),
                        "GZZ_grad_nT_per_m": float(GZZ_grad_nT_per_m),
                        "LE_centroid_ideal": centroid_ideal,
                        "STD_centroid_ideal": std_centroid_ideal,
                        "LE_centroid_gain": centroid_gain,
                        "STD_centroid_gain": std_centroid_gain,
                        "LE_centroid_true": centroid_true,
                        "STD_centroid_true": std_centroid_true,
                        "N_sources": N_sources,
                        "K_TRIALS": K_TRIALS,
                        "GRID_SPACING": GRID_SPACING,
                        "DELTA_B_HWHM_nT": DELTA_B_HWHM * 1e9,
                        "DIPOLE_MOMENT_Am": DIPOLE_MOMENT,
                        "GROUND_TRUTH_MODEL": GROUND_TRUTH_MODEL,
                        "BLOCH_Q_CONST": BLOCH_Q_CONST,
                        "BLOCH_GAMMA_RAD_PER_T": BLOCH_GAMMA_RAD_PER_T,
                        "BLOCH_TSE": BLOCH_TSE,
                        "BLOCH_T2_ALLBUT_RSE": BLOCH_T2_ALLBUT_RSE,
                        "BLOCH_NUCLEAR_SPIN": BLOCH_NUCLEAR_SPIN,
                        "BLOCH_P0_TARGET": BLOCH_P0_TARGET,
                        "BLOCH_RPUMP_RATE": BLOCH_RPUMP_RATE,
                        **dynamic_stats,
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
                    append_result(row, OUTPUT_CSV)
                    completed_keys.add(key)
                    pbar.update(1)

    print(f"\nDone. Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
