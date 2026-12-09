from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib


# 使用可编辑字体导出矢量图，确保 PDF、EPS 与 SVG 能在排版软件中继续修改。
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import distance_transform_edt
from scipy.signal import butter, sosfiltfilt as scipy_sosfiltfilt
from tqdm import tqdm

# 数值计算可选用 GPU；设备或 CuPy 滤波器不可用时自动采用 CPU 实现。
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


def to_cpu(array: Any) -> Any:
    """Return a NumPy-backed value without changing CPU-only inputs."""
    if USE_GPU and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return array


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.append(str(PROJECT_ROOT))

from src.forward_model.bloch_ground_truth import calc_dynamic_q_rtotal_vec
from src.forward_model.mismatch_builder import build_L_gain, build_L_ideal, build_L_true
from src.forward_model.physics_matrix import calc_Gx_to_y, calc_Gy, calc_Gz_to_y, calc_gi
from src.inverse_solver.solvers import LCMVSolver


# 集中设置几何、采样、滤波和蒙特卡洛参数，使功率图与定位误差实验使用同一基准。
R_HEAD = 0.10
R_SENSORS = 0.11
GRID_SPACING = 0.008
SLICE_GRID_SPACING = 0.002
DIPOLE_MOMENT = 10e-9
DELTA_B_HWHM = 2e-9  

SCRIPT_NUMBER = "02"
ETA = 0.5
FS = 500
K_TRIALS = 500
SEED = 20260601
LCMV_REG = 0.05
MC_BATCH_SIZE = 2
M_CHANNELS = 128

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

# 稳态 Bloch 参数用于逐通道计算动态线宽，并驱动完整修正前向模型。
GROUND_TRUTH_MODEL = "linear_true_algebraic_dynamic_hwhm"
BLOCH_Q_CONST = 1.0
BLOCH_GAMMA_RAD_PER_T = 2 * np.pi * 28e9
BLOCH_TSE = 1.261e-5
BLOCH_T2_ALLBUT_RSE = 7.2535e-4
BLOCH_NUCLEAR_SPIN = 1.5
BLOCH_P0_TARGET = 0.8
BLOCH_RPUMP_RATE = BLOCH_P0_TARGET / BLOCH_T2_ALLBUT_RSE
DELTA_B_HWHM_MODE = (
    "channelwise_dynamic_Rtotal_over_abs_gamma_"
    "from_self_consistent_algebraic_baseline"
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

B_RES_NT_VALUES = np.array([0.0, 4.0, 8.0, 12.0])
GZZ_GRAD_NT_PER_M = 10.0
GZZ_GRAD_T_PER_M = GZZ_GRAD_NT_PER_M * 1e-9
MODEL_KEYS = ("ideal", "gain", "true")
MODEL_DISPLAY_NAMES = (
    "Forward model 1: ideal",
    "Forward model 2: gain-only",
    "Forward model 3: true complete corrected",
)
MODEL_ROW_LABELS = (
    "Model 1\nIdeal",
    "Model 2\nGain-only",
    "Model 3\nComplete corrected",
)

POWER_CMAP = LinearSegmentedColormap.from_list(
    "deep_bluepurple_to_orangered",
    [
        (0.00, "#302B7A"),
        (0.06, "#343A96"),
        (0.13, "#3654AE"),
        (0.21, "#3470BC"),
        (0.30, "#2D8FC3"),
        (0.39, "#2BA8B5"),
        (0.48, "#36B89B"),
        (0.57, "#58C47D"),
        (0.66, "#84CE60"),
        (0.75, "#B6D84F"),
        (0.83, "#DED849"),
        (0.89, "#F0C641"),
        (0.94, "#F4A238"),
        (0.975, "#EF7834"),
        (1.00, "#DF4F32"),
    ],
    N=4096,
).copy()
POWER_CMAP.set_bad(color=(1.0, 1.0, 1.0, 0.0))
POWER_NORM = Normalize(vmin=0.0, vmax=1.0, clip=True)

CACHE_DIR = PROJECT_ROOT / "cache"
t_filter_vec = np.arange(N_FILTER_SAMPLES, dtype=float) / FS
t_filter_vec_xp = xp.asarray(t_filter_vec)
sine_wave_long = xp.sin(2.0 * xp.pi * 10.0 * t_filter_vec_xp)

sos = butter(
    FILTER_ORDER,
    [FILTER_LOW_HZ, FILTER_HIGH_HZ],
    btype="bandpass",
    fs=FS,
    output="sos",
)
sos_xp = xp.asarray(sos) if GPU_FILTER_AVAILABLE else sos


# 在进入高开销计算前检查采样窗、滤波边界和输出文件命名是否彼此一致。
def validate_time_domain_configuration() -> None:
    """Guard the Code-04 time-domain and noise conventions."""
    expected_b_res = np.array([0.0, 4.0, 8.0, 12.0])
    if not np.array_equal(B_RES_NT_VALUES, expected_b_res):
        raise RuntimeError(
            f"B_RES_NT_VALUES={B_RES_NT_VALUES.tolist()}; "
            f"expected {expected_b_res.tolist()}."
        )
    if POWER_CMAP.N < 4096:
        raise RuntimeError("POWER_CMAP must contain at least 4096 color samples.")
    if type(POWER_NORM) is not Normalize:
        raise RuntimeError(
            "POWER_NORM must remain a continuous linear Normalize."
        )
    if (
        not np.isclose(POWER_NORM.vmin, 0.0)
        or not np.isclose(POWER_NORM.vmax, 1.0)
        or not POWER_NORM.clip
    ):
        raise RuntimeError("POWER_NORM must map [0, 1] with clipping enabled.")
    low_rgb = np.asarray(POWER_CMAP(0.0), dtype=float)[:3]
    if not (
        low_rgb[2] > low_rgb[0]
        and low_rgb[2] > low_rgb[1]
        and np.max(low_rgb) > 0.35
        and np.min(low_rgb) > 0.08
    ):
        raise RuntimeError(
            "The low endpoint must be a visible deep blue-purple."
        )
    high_rgb = np.asarray(POWER_CMAP(1.0), dtype=float)[:3]
    if not (
        high_rgb[0] > high_rgb[1] > high_rgb[2]
        and high_rgb[0] > 0.75
        and high_rgb[1] > 0.20
        and high_rgb[2] < 0.30
    ):
        raise RuntimeError(
            "The high endpoint must be a publication-style orange-red."
        )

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

    if not np.isfinite(NOISE_STD_T) or NOISE_STD_T <= 0.0:
        raise RuntimeError("Time-domain noise standard deviation must be finite and positive.")
    recovered_asd = NOISE_STD_T * np.sqrt(2.0 / FS)
    if not np.isclose(
        recovered_asd,
        NOISE_ASD_T_PER_SQRT_HZ,
        rtol=1e-12,
        atol=0.0,
    ):
        raise RuntimeError("Noise ASD/sample-STD conversion is inconsistent.")


def validate_output_prefix(*output_paths: Path) -> None:
    """Require every deliverable name to carry the requested Code-02 prefix."""
    expected_prefix = f"{SCRIPT_NUMBER}_"
    for path in output_paths:
        if not path.name.startswith(expected_prefix):
            raise RuntimeError(
                f"{path.name!r} must start with {expected_prefix!r}."
            )


def bandpass_filter(data: Any) -> Any:
    """Apply the Code-04 zero-phase SOS bandpass along the last dimension."""
    if data.shape[-1] < 2:
        raise ValueError("The filter time axis must contain at least two samples.")
    if GPU_FILTER_AVAILABLE:
        return gpu_sosfiltfilt(sos_xp, data, axis=-1)
    if USE_GPU:
        filtered_cpu = scipy_sosfiltfilt(sos, to_cpu(data), axis=-1)
        return xp.asarray(filtered_cpu)
    return scipy_sosfiltfilt(sos, data, axis=-1)


def crop_central_analysis_6s(filtered_long: Any) -> Any:
    """Discard the 3-s edge buffer on both sides and retain the central 6 s."""
    cropped = filtered_long[
        ...,
        ANALYSIS_CROP_START_SAMPLE:ANALYSIS_CROP_STOP_SAMPLE,
    ]
    if cropped.shape[-1] != N_ANALYSIS_SAMPLES:
        raise RuntimeError(
            f"Unexpected analysis length {cropped.shape[-1]}; "
            f"expected {N_ANALYSIS_SAMPLES}."
        )
    if not np.all(np.isfinite(np.asarray(to_cpu(cropped)))):
        raise RuntimeError("Central 6-s analysis data contain NaN or Inf.")
    return cropped


# 半球网格用于三维定位诊断，水平切片网格用于显示真实源深度处的二维功率分布。
def generate_hemisphere_grid(radius: float, spacing: float) -> np.ndarray:
    """Generate the exact thick hemispherical shell used by Code 04."""
    limit = int(radius / spacing) + 1
    coords = []
    for i in range(-limit, limit):
        for j in range(-limit, limit):
            for k in range(0, limit):
                x, y, z = i * spacing, j * spacing, k * spacing
                r_norm = np.sqrt(x**2 + y**2 + z**2)
                if 0.08 <= r_norm <= 0.09:
                    coords.append([x, y, z])
    grid = np.asarray(coords, dtype=float)
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.shape[0] == 0:
        raise RuntimeError(f"Invalid hemispherical source grid shape: {grid.shape}.")
    if not np.all(np.isfinite(grid)):
        raise RuntimeError("Source grid contains NaN or Inf.")
    return grid


def generate_xy_slice_grid(
    z_slice: float,
    head_radius: float,
    spacing: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Generate the complete regular x-y disk through ``z=z_slice``."""
    z_slice = float(z_slice)
    head_radius = float(head_radius)
    spacing = float(spacing)
    radius_squared = head_radius**2 - z_slice**2
    if (
        not np.isfinite(radius_squared)
        or not np.isfinite(spacing)
        or spacing <= 0.0
        or radius_squared <= 0.0
    ):
        raise ValueError(
            "The x-y slice requires a finite positive radius and spacing."
        )
    slice_radius = float(np.sqrt(radius_squared))
    x_axis = np.arange(
        -slice_radius,
        slice_radius + 0.5 * spacing,
        spacing,
        dtype=float,
    )
    y_axis = np.arange(
        -slice_radius,
        slice_radius + 0.5 * spacing,
        spacing,
        dtype=float,
    )
    x_grid, y_grid = np.meshgrid(x_axis, y_axis, indexing="xy")
    valid_mask = (
        x_grid**2 + y_grid**2
        <= slice_radius**2 + 1e-15
    )
    z_valid = np.full(
        np.count_nonzero(valid_mask),
        z_slice,
        dtype=float,
    )
    slice_grid = np.column_stack(
        (x_grid[valid_mask], y_grid[valid_mask], z_valid)
    )

    n_slice_sources = int(np.count_nonzero(valid_mask))
    if slice_grid.shape != (n_slice_sources, 3) or n_slice_sources <= 0:
        raise RuntimeError(f"Invalid x-y slice grid shape: {slice_grid.shape}.")
    if valid_mask.shape != x_grid.shape or y_grid.shape != x_grid.shape:
        raise RuntimeError("Slice mask and coordinate-grid shapes do not match.")
    if not np.all(np.isfinite(slice_grid)):
        raise RuntimeError("Slice grid contains NaN or Inf.")
    radial_squared = slice_grid[:, 0] ** 2 + slice_grid[:, 1] ** 2
    if np.any(radial_squared > slice_radius**2 + 1e-15):
        raise RuntimeError("Slice grid contains points outside the head disk.")
    if not np.allclose(
        slice_grid[:, 2],
        z_slice,
        rtol=0.0,
        atol=1e-15,
    ):
        raise RuntimeError("Slice-grid z coordinates do not equal z_slice.")
    if (
        x_axis[0] > -slice_radius + spacing
        or x_axis[-1] < slice_radius - spacing
        or y_axis[0] > -slice_radius + spacing
        or y_axis[-1] < slice_radius - spacing
    ):
        raise RuntimeError("The regular grid does not span the complete disk.")
    return (
        slice_grid,
        x_axis,
        y_axis,
        x_grid,
        y_grid,
        valid_mask,
        slice_radius,
    )


def generate_fixed_fibonacci_hemisphere_sensors(
    n_channels: int,
    radius: float,
) -> tuple[np.ndarray, ...]:
    """Generate the exact fixed Fibonacci hemispherical sensor array."""
    indices = np.arange(n_channels)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    u = (indices + 0.5) / n_channels
    theta = np.arccos(u)
    phi = (indices * golden_angle) % (2 * np.pi)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    sensors = np.column_stack(
        (
            radius * sin_theta * np.cos(phi),
            radius * sin_theta * np.sin(phi),
            radius * cos_theta,
        )
    )
    local_y = sensors / radius
    local_z = np.column_stack(
        (
            cos_theta * np.cos(phi),
            cos_theta * np.sin(phi),
            -sin_theta,
        )
    )
    local_x = np.column_stack(
        (-np.sin(phi), np.cos(phi), np.zeros(n_channels))
    )
    return sensors, local_x, local_y, local_z, theta, phi


source_grid_shell = generate_hemisphere_grid(R_HEAD, GRID_SPACING)
N_SHELL_SOURCES = source_grid_shell.shape[0]
target_coord = np.array([0.04, 0.0, 0.04 * np.sqrt(3)])
idx = int(np.argmin(np.linalg.norm(source_grid_shell - target_coord, axis=1)))
r_q = source_grid_shell[idx]
z_slice = float(r_q[2])
(
    slice_grid,
    x_axis,
    y_axis,
    X_grid,
    Y_grid,
    valid_mask,
    slice_radius,
) = generate_xy_slice_grid(z_slice, R_HEAD, SLICE_GRID_SPACING)
N_SLICE_SOURCES = slice_grid.shape[0]
if not np.isclose(z_slice, r_q[2], rtol=0.0, atol=0.0):
    raise RuntimeError("z_slice must exactly equal the true source z coordinate.")
t_v_cross = np.cross(r_q, [0.0, 0.0, 1.0])
t_v = (
    t_v_cross
    if np.linalg.norm(t_v_cross) > 1e-5
    else np.array([1.0, 0.0, 0.0])
)
tangent_vec = t_v / np.linalg.norm(t_v)


# 解析导联场按传感器批次构建并缓存，避免各残余场条件重复计算几何项。
def compute_analytical_L_biot_savart(
    source_grid_xp: Any,
    sensors_xp: Any,
    local_x_xp: Any,
    local_y_xp: Any,
    local_z_xp: Any,
    n_channels: int,
    n_sources: int,
) -> tuple[Any, Any, Any]:
    """Compute the three orthogonal analytical lead-field components."""
    mu0_over_4pi = 1e-7
    r_vec = sensors_xp[:, None, :] - source_grid_xp[None, :, :]
    r_norm = xp.linalg.norm(r_vec, axis=2)
    if bool(to_cpu(xp.any(r_norm <= 0.0))):
        raise RuntimeError("A sensor and source occupy the same position.")
    factor = mu0_over_4pi / (r_norm**3)
    zeros = xp.zeros_like(factor)

    k_x = xp.stack(
        (zeros, -r_vec[:, :, 2] * factor, r_vec[:, :, 1] * factor),
        axis=2,
    )
    k_y = xp.stack(
        (r_vec[:, :, 2] * factor, zeros, -r_vec[:, :, 0] * factor),
        axis=2,
    )
    k_z = xp.stack(
        (-r_vec[:, :, 1] * factor, r_vec[:, :, 0] * factor, zeros),
        axis=2,
    )

    def blocks_for_axis(local_axis: Any) -> Any:
        return xp.stack(
            (
                xp.sum(local_axis[:, None, :] * k_x, axis=2),
                xp.sum(local_axis[:, None, :] * k_y, axis=2),
                xp.sum(local_axis[:, None, :] * k_z, axis=2),
            ),
            axis=2,
        ).reshape(n_channels, 3 * n_sources)

    return (
        blocks_for_axis(local_x_xp),
        blocks_for_axis(local_y_xp),
        blocks_for_axis(local_z_xp),
    )


def leadfield_cache_path(n_channels: int) -> Path:
    return CACHE_DIR / (
        f"leadfield_M{n_channels}_grid{GRID_SPACING:.4f}_fixed_fibonacci.npz"
    )


def load_or_compute_leadfield(
    n_channels: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any, Any]:
    """Load the shared Code-04 lead field, or compute and cache it."""
    cache_path = leadfield_cache_path(n_channels)
    if cache_path.exists():
        with np.load(cache_path) as cache:
            sensors = np.asarray(cache["sensors"])
            local_x = np.asarray(cache["local_x"])
            local_y = np.asarray(cache["local_y"])
            local_z = np.asarray(cache["local_z"])
            l0x = xp.asarray(cache["L0x"])
            l0y = xp.asarray(cache["L0y"])
            l0z = xp.asarray(cache["L0z"])
        return sensors, local_x, local_y, local_z, l0x, l0y, l0z

    sensors, local_x, local_y, local_z, theta, phi = (
        generate_fixed_fibonacci_hemisphere_sensors(n_channels, R_SENSORS)
    )
    l0x, l0y, l0z = compute_analytical_L_biot_savart(
        xp.asarray(source_grid_shell),
        xp.asarray(sensors),
        xp.asarray(local_x),
        xp.asarray(local_y),
        xp.asarray(local_z),
        n_channels,
        N_SHELL_SOURCES,
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        L0x=np.asarray(to_cpu(l0x)),
        L0y=np.asarray(to_cpu(l0y)),
        L0z=np.asarray(to_cpu(l0z)),
        sensors=sensors,
        local_x=local_x,
        local_y=local_y,
        local_z=local_z,
        theta=theta,
        phi=phi,
        source_grid=source_grid_shell,
        idx=idx,
        r_q=r_q,
    )
    return sensors, local_x, local_y, local_z, l0x, l0y, l0z


def _millimeters_token(value_m: float) -> str:
    return f"{value_m * 1e3:.1f}".replace("-", "m").replace(".", "p")


def xy_slice_leadfield_cache_path(n_channels: int) -> Path:
    """Return a cache name that fully identifies the horizontal disk."""
    return CACHE_DIR / (
        f"leadfield_xy_slice_M{n_channels}_"
        f"z{_millimeters_token(z_slice)}mm_"
        f"grid{_millimeters_token(SLICE_GRID_SPACING)}mm_"
        f"R{_millimeters_token(R_HEAD)}mm_fixed_fibonacci.npz"
    )


def _validate_xy_slice_cache_arrays(
    cache_arrays: dict[str, np.ndarray],
    n_channels: int,
) -> None:
    """Reject stale or shape-incompatible x-y slice caches."""
    required = {
        "slice_grid",
        "x_axis",
        "y_axis",
        "X_grid",
        "Y_grid",
        "valid_mask",
        "slice_radius",
        "z_slice",
        "M_CHANNELS",
        "SLICE_GRID_SPACING",
        "L0x_slice",
        "L0y_slice",
        "L0z_slice",
        "L0x_true_source",
        "L0y_true_source",
        "L0z_true_source",
        "r_q",
    }
    missing = required.difference(cache_arrays)
    if missing:
        raise ValueError(f"Slice cache is missing keys: {sorted(missing)}")
    cache_slice_grid = np.asarray(cache_arrays["slice_grid"])
    cache_x_grid = np.asarray(cache_arrays["X_grid"])
    cache_y_grid = np.asarray(cache_arrays["Y_grid"])
    cache_valid_mask = np.asarray(cache_arrays["valid_mask"], dtype=bool)
    if cache_slice_grid.shape != (N_SLICE_SOURCES, 3):
        raise ValueError("Cached slice_grid shape does not match the active grid.")
    if (
        cache_x_grid.shape != X_grid.shape
        or cache_y_grid.shape != X_grid.shape
        or cache_valid_mask.shape != X_grid.shape
    ):
        raise ValueError("Cached x-y grid or mask shape is incompatible.")
    scalar_checks = (
        ("z_slice", float(cache_arrays["z_slice"]), z_slice),
        (
            "SLICE_GRID_SPACING",
            float(cache_arrays["SLICE_GRID_SPACING"]),
            SLICE_GRID_SPACING,
        ),
        ("slice_radius", float(cache_arrays["slice_radius"]), slice_radius),
    )
    for name, actual, expected in scalar_checks:
        if not np.isclose(actual, expected, rtol=0.0, atol=1e-15):
            raise ValueError(f"Cached {name}={actual}; expected {expected}.")
    if int(cache_arrays["M_CHANNELS"]) != n_channels:
        raise ValueError("Cached channel count is incompatible.")
    if not np.allclose(cache_slice_grid, slice_grid, rtol=0.0, atol=1e-15):
        raise ValueError("Cached slice-grid coordinates are incompatible.")
    if not np.array_equal(cache_valid_mask, valid_mask):
        raise ValueError("Cached valid_mask is incompatible.")
    coordinate_pairs = (
        ("x_axis", x_axis),
        ("y_axis", y_axis),
        ("X_grid", X_grid),
        ("Y_grid", Y_grid),
        ("r_q", r_q),
    )
    for name, expected in coordinate_pairs:
        if not np.allclose(
            np.asarray(cache_arrays[name]),
            expected,
            rtol=0.0,
            atol=1e-15,
        ):
            raise ValueError(f"Cached {name} is incompatible.")
    expected_slice_shape = (n_channels, 3 * N_SLICE_SOURCES)
    expected_true_shape = (n_channels, 3)
    for name in ("L0x_slice", "L0y_slice", "L0z_slice"):
        if np.asarray(cache_arrays[name]).shape != expected_slice_shape:
            raise ValueError(f"Cached {name} has an invalid shape.")
    for name in ("L0x_true_source", "L0y_true_source", "L0z_true_source"):
        if np.asarray(cache_arrays[name]).shape != expected_true_shape:
            raise ValueError(f"Cached {name} has an invalid shape.")
    finite_names = required.difference({"valid_mask"})
    for name in finite_names:
        value = np.asarray(cache_arrays[name])
        if not np.all(np.isfinite(value)):
            raise ValueError(f"Cached {name} contains NaN or Inf.")


def load_or_compute_xy_slice_leadfield(
    n_channels: int,
    sensors: np.ndarray,
    local_x: np.ndarray,
    local_y: np.ndarray,
    local_z: np.ndarray,
) -> dict[str, Any]:
    """Load or build disk and single-true-source analytical lead fields."""
    cache_path = xy_slice_leadfield_cache_path(n_channels)
    if cache_path.exists():
        try:
            with np.load(cache_path) as loaded:
                cache_arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
            _validate_xy_slice_cache_arrays(cache_arrays, n_channels)
            return {
                name: xp.asarray(value)
                if name.startswith("L0")
                else value
                for name, value in cache_arrays.items()
            }
        except (KeyError, OSError, ValueError) as exc:
            print(f"Ignoring incompatible x-y slice cache: {exc}")

    l0x_slice, l0y_slice, l0z_slice = compute_analytical_L_biot_savart(
        xp.asarray(slice_grid),
        xp.asarray(sensors),
        xp.asarray(local_x),
        xp.asarray(local_y),
        xp.asarray(local_z),
        n_channels,
        N_SLICE_SOURCES,
    )
    true_source_grid = r_q.reshape(1, 3)
    l0x_true, l0y_true, l0z_true = compute_analytical_L_biot_savart(
        xp.asarray(true_source_grid),
        xp.asarray(sensors),
        xp.asarray(local_x),
        xp.asarray(local_y),
        xp.asarray(local_z),
        n_channels,
        1,
    )
    cache_arrays = {
        "slice_grid": slice_grid,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "X_grid": X_grid,
        "Y_grid": Y_grid,
        "valid_mask": valid_mask,
        "slice_radius": np.asarray(slice_radius),
        "z_slice": np.asarray(z_slice),
        "M_CHANNELS": np.asarray(n_channels),
        "SLICE_GRID_SPACING": np.asarray(SLICE_GRID_SPACING),
        "L0x_slice": np.asarray(to_cpu(l0x_slice)),
        "L0y_slice": np.asarray(to_cpu(l0y_slice)),
        "L0z_slice": np.asarray(to_cpu(l0z_slice)),
        "L0x_true_source": np.asarray(to_cpu(l0x_true)),
        "L0y_true_source": np.asarray(to_cpu(l0y_true)),
        "L0z_true_source": np.asarray(to_cpu(l0z_true)),
        "r_q": r_q,
    }
    _validate_xy_slice_cache_arrays(cache_arrays, n_channels)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cache_arrays)
    return {
        name: xp.asarray(value) if name.startswith("L0") else value
        for name, value in cache_arrays.items()
    }


# 自洽稳态解同时给出极化、总弛豫率和绝对半高半宽，供三种模型共用。
def build_cross_product_matrix(b_local: Any) -> Any:
    """Return batched matrices C such that C @ P equals cross(P, B)."""
    b_local = xp.asarray(b_local, dtype=float)
    if b_local.ndim != 2 or b_local.shape[1] != 3:
        raise ValueError(f"B_local must have shape (M, 3), got {b_local.shape}.")
    n_channels = b_local.shape[0]
    bx0, by0, bz0 = b_local[:, 0], b_local[:, 1], b_local[:, 2]
    c_pb = xp.zeros((n_channels, 3, 3), dtype=float)
    c_pb[:, 0, 1] = bz0
    c_pb[:, 0, 2] = -by0
    c_pb[:, 1, 0] = -bz0
    c_pb[:, 1, 2] = bx0
    c_pb[:, 2, 0] = by0
    c_pb[:, 2, 1] = -bx0
    return c_pb


def solve_self_consistent_algebraic_baseline(
    bx0: Any,
    by0: Any,
    bz0: Any,
    condition_text: str = "condition unspecified",
) -> dict[str, Any]:
    """Solve the Code-04 self-consistent channel baselines as 3 x 3 systems."""
    bx0 = xp.asarray(bx0, dtype=float).reshape(-1)
    by0 = xp.asarray(by0, dtype=float).reshape(-1)
    bz0 = xp.asarray(bz0, dtype=float).reshape(-1)
    if bx0.shape != by0.shape or bx0.shape != bz0.shape or bx0.size == 0:
        raise ValueError(f"Invalid local-field shapes; {condition_text}.")

    n_channels = bx0.size
    b_local = xp.column_stack((bx0, by0, bz0))
    if not bool(to_cpu(xp.all(xp.isfinite(b_local)))):
        raise ValueError(f"Local residual field contains NaN or Inf; {condition_text}.")

    pump_axis_xp = xp.asarray([0.0, 0.0, 1.0], dtype=float)
    pump_axes = xp.broadcast_to(pump_axis_xp, (n_channels, 3))
    p_current = BLOCH_P0_TARGET * pump_axes.copy()
    c_pb = build_cross_product_matrix(b_local)
    identity = xp.broadcast_to(xp.eye(3, dtype=float), (n_channels, 3, 3))
    rhs = BLOCH_RPUMP_RATE * pump_axes
    last_delta_p = xp.full(n_channels, xp.inf, dtype=float)
    last_rtotal = xp.full(n_channels, xp.nan, dtype=float)
    converged_mask = xp.zeros(n_channels, dtype=bool)

    for iteration in range(1, ALGEBRAIC_SOLVER_MAX_ITER + 1):
        _, rtotal, _, _ = calc_dynamic_q_rtotal_vec(
            P=p_current,
            B_vec_T=b_local,
            gamma_rad_per_T=BLOCH_GAMMA_RAD_PER_T,
            tse=BLOCH_TSE,
            t2_allbut_rse=BLOCH_T2_ALLBUT_RSE,
            nuclear_spin=BLOCH_NUCLEAR_SPIN,
            pump_axis=pump_axis_xp,
            xp=xp,
        )
        last_rtotal = rtotal
        a_matrix = (
            rtotal[:, None, None] * identity
            - BLOCH_GAMMA_RAD_PER_T * c_pb
        )
        p_candidate = xp.linalg.solve(a_matrix, rhs[:, :, None])[:, :, 0]
        if p_candidate.shape != (n_channels, 3):
            raise RuntimeError(
                f"Unexpected algebraic solution shape {p_candidate.shape}; "
                f"{condition_text}."
            )
        p_next = (
            (1.0 - ALGEBRAIC_SOLVER_DAMPING) * p_current
            + ALGEBRAIC_SOLVER_DAMPING * p_candidate
        )
        last_delta_p = xp.linalg.norm(p_next - p_current, axis=1)
        scale_p = xp.maximum(
            xp.linalg.norm(p_next, axis=1),
            xp.linalg.norm(p_current, axis=1),
        )
        converged_mask = last_delta_p <= (
            ALGEBRAIC_SOLVER_ATOL + ALGEBRAIC_SOLVER_RTOL * scale_p
        )
        p_current = p_next
        if bool(to_cpu(xp.all(converged_mask))):
            iterations_used = iteration
            break
    else:
        raise RuntimeError(
            "Algebraic steady-state solver did not converge; "
            f"{condition_text}; max_delta_P="
            f"{float(to_cpu(xp.max(last_delta_p))):.6e}; "
            f"unconverged_channels={int(to_cpu(xp.sum(~converged_mask)))}; "
            f"Rtotal_range_per_s=[{float(to_cpu(xp.min(last_rtotal))):.6e}, "
            f"{float(to_cpu(xp.max(last_rtotal))):.6e}]."
        )

    p_ss = p_current
    q_p_ss, rtotal_ss, rse_ss, p_parallel_ss = calc_dynamic_q_rtotal_vec(
        P=p_ss,
        B_vec_T=b_local,
        gamma_rad_per_T=BLOCH_GAMMA_RAD_PER_T,
        tse=BLOCH_TSE,
        t2_allbut_rse=BLOCH_T2_ALLBUT_RSE,
        nuclear_spin=BLOCH_NUCLEAR_SPIN,
        pump_axis=pump_axis_xp,
        xp=xp,
    )
    delta_b_hwhm_eff = rtotal_ss / BLOCH_GAMMA_RAD_PER_T
    if delta_b_hwhm_eff.shape != (n_channels,):
        raise RuntimeError(
            f"Unexpected dynamic HWHM shape {delta_b_hwhm_eff.shape}; "
            f"{condition_text}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(delta_b_hwhm_eff)))):
        raise RuntimeError(f"Dynamic HWHM contains NaN or Inf; {condition_text}.")
    if not bool(to_cpu(xp.all(delta_b_hwhm_eff > 0.0))):
        raise RuntimeError(f"Dynamic HWHM is non-positive; {condition_text}.")

    steady_residual = (
        BLOCH_GAMMA_RAD_PER_T * xp.cross(p_ss, b_local)
        - rtotal_ss[:, None] * p_ss
        + BLOCH_RPUMP_RATE * pump_axes
    )
    residual_norm = xp.linalg.norm(steady_residual, axis=1)
    residual_scale = (
        BLOCH_RPUMP_RATE
        + rtotal_ss * xp.linalg.norm(p_ss, axis=1)
        + 1e-30
    )
    relative_residual = residual_norm / residual_scale
    max_relative_residual = float(to_cpu(xp.max(relative_residual)))
    if (
        not np.isfinite(max_relative_residual)
        or max_relative_residual >= ALGEBRAIC_RESIDUAL_THRESHOLD
    ):
        raise RuntimeError(
            f"Steady-state residual {max_relative_residual:.6e} exceeds "
            f"{ALGEBRAIC_RESIDUAL_THRESHOLD:.1e}; {condition_text}."
        )

    return {
        "P_ss": p_ss,
        "q_p_ss": q_p_ss,
        "Rse_ss": rse_ss,
        "Rtotal_ss": rtotal_ss,
        "delta_B_hwhm_eff": delta_b_hwhm_eff,
        "solver_stats": {
            "iterations_used": iterations_used,
            "max_delta_P": float(to_cpu(xp.max(last_delta_p))),
            "max_relative_residual": max_relative_residual,
            "converged": True,
            "P_parallel_ss": p_parallel_ss,
        },
    }


def compute_dynamic_channel_hwhm_algebraic(
    bx0: Any,
    by0: Any,
    bz0: Any,
    condition_text: str,
) -> tuple[Any, dict[str, float]]:
    """Return Code-04 dynamic HWHM and compact condition diagnostics."""
    start = time.perf_counter()
    result = solve_self_consistent_algebraic_baseline(
        bx0,
        by0,
        bz0,
        condition_text,
    )
    if USE_GPU:
        cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - start
    delta_cpu = np.asarray(to_cpu(result["delta_B_hwhm_eff"]), dtype=float)
    stats = result["solver_stats"]
    diagnostics = {
        "dynamic_hwhm_mean_nT": float(np.mean(delta_cpu) * 1e9),
        "dynamic_hwhm_min_nT": float(np.min(delta_cpu) * 1e9),
        "dynamic_hwhm_max_nT": float(np.max(delta_cpu) * 1e9),
        "steady_state_iterations": float(stats["iterations_used"]),
        "steady_state_max_relative_residual": float(
            stats["max_relative_residual"]
        ),
        "steady_state_solve_time_s": float(elapsed),
    }
    return result["delta_B_hwhm_eff"], diagnostics


def compute_channel_response_for_condition(
    b_res_nt: float,
    sensors_xp: Any,
    local_x_xp: Any,
    local_y_xp: Any,
    local_z_xp: Any,
) -> dict[str, Any]:
    """Compute the field-dependent channel response exactly once."""
    b_mag = float(b_res_nt) * 1e-9
    b_global_x = -0.5 * GZZ_GRAD_T_PER_M * sensors_xp[:, 0]
    b_global_y = -0.5 * GZZ_GRAD_T_PER_M * sensors_xp[:, 1]
    b_global_z = b_mag + GZZ_GRAD_T_PER_M * sensors_xp[:, 2]
    b_global = xp.column_stack((b_global_x, b_global_y, b_global_z))
    bx0 = xp.sum(b_global * local_x_xp, axis=1)
    by0 = xp.sum(b_global * local_y_xp, axis=1)
    bz0 = xp.sum(b_global * local_z_xp, axis=1)
    b_dc = by0.reshape(-1, 1)

    condition_text = (
        f"B_res_nT={b_res_nt:.6g}, "
        f"GZZ_grad_nT_per_m={GZZ_GRAD_NT_PER_M:.6g}, "
        f"M_CHANNELS={M_CHANNELS}"
    )
    dynamic_hwhm, diagnostics = compute_dynamic_channel_hwhm_algebraic(
        bx0,
        by0,
        bz0,
        condition_text,
    )
    gi = calc_gi(bx0, by0, bz0, dynamic_hwhm)
    gy = calc_Gy(bx0, by0, bz0, dynamic_hwhm)
    gx_y = calc_Gx_to_y(bx0, by0, bz0, gi, dynamic_hwhm)
    gz_y = calc_Gz_to_y(bx0, by0, bz0, gi, dynamic_hwhm)
    return {
        "bx0": bx0,
        "by0": by0,
        "bz0": bz0,
        "b_dc": b_dc,
        "dynamic_hwhm": dynamic_hwhm,
        "gi": gi,
        "gy": gy,
        "gx_y": gx_y,
        "gz_y": gz_y,
        "diagnostics": diagnostics,
        "condition_text": condition_text,
    }


def _build_three_model_leadfields(
    l0x: Any,
    l0y: Any,
    l0z: Any,
    response: dict[str, Any],
    n_sources: int,
    space_name: str,
) -> dict[str, Any]:
    model_leadfields = {
        "ideal": build_L_ideal(l0y),
        "gain": build_L_gain(response["gy"], l0y),
        "true": build_L_true(
            l0x,
            l0y,
            l0z,
            response["gy"],
            response["gx_y"],
            response["gz_y"],
        ),
    }
    expected_shape = (M_CHANNELS, 3 * n_sources)
    for model_name, leadfield in model_leadfields.items():
        if leadfield.shape != expected_shape:
            raise RuntimeError(
                f"{space_name}/{model_name} lead field has shape "
                f"{leadfield.shape}; expected {expected_shape}; "
                f"{response['condition_text']}."
            )
        if not bool(to_cpu(xp.all(xp.isfinite(leadfield)))):
            raise RuntimeError(
                f"{space_name}/{model_name} lead field contains NaN or Inf; "
                f"{response['condition_text']}."
            )
    return model_leadfields


def compute_model_leadfields_for_condition(
    b_res_nt: float,
    sensors_xp: Any,
    local_x_xp: Any,
    local_y_xp: Any,
    local_z_xp: Any,
    l0x_shell: Any,
    l0y_shell: Any,
    l0z_shell: Any,
    slice_cache: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any, dict[str, float]]:
    """Build single-source generation plus disk and shell inverse models."""
    response = compute_channel_response_for_condition(
        b_res_nt,
        sensors_xp,
        local_x_xp,
        local_y_xp,
        local_z_xp,
    )
    slice_model_leadfields = _build_three_model_leadfields(
        slice_cache["L0x_slice"],
        slice_cache["L0y_slice"],
        slice_cache["L0z_slice"],
        response,
        N_SLICE_SOURCES,
        "xy-slice",
    )
    shell_model_leadfields = _build_three_model_leadfields(
        l0x_shell,
        l0y_shell,
        l0z_shell,
        response,
        N_SHELL_SOURCES,
        "3d-shell",
    )
    l_true_source = build_L_true(
        slice_cache["L0x_true_source"],
        slice_cache["L0y_true_source"],
        slice_cache["L0z_true_source"],
        response["gy"],
        response["gx_y"],
        response["gz_y"],
    )
    if l_true_source.shape != (M_CHANNELS, 3):
        raise RuntimeError(
            f"True-source lead field has shape {l_true_source.shape}; "
            f"expected {(M_CHANNELS, 3)}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(l_true_source)))):
        raise RuntimeError("True-source lead field contains NaN or Inf.")
    return (
        slice_model_leadfields,
        shell_model_leadfields,
        l_true_source,
        response["b_dc"],
        response["diagnostics"],
    )


# 以半峰值区域的加权质心作为定位结果，蒙特卡洛试验则累计归一化 LCMV 功率图。
def half_maximum_centroid(
    power: Any,
    source_grid_xp: Any,
    context: str,
) -> Any:
    """Return the power-weighted 3-D centroid above eta times the peak."""
    power = xp.asarray(power)
    expected_sources = source_grid_xp.shape[0]
    if power.shape != (expected_sources,):
        raise RuntimeError(
            f"Power shape {power.shape}; expected {(expected_sources,)}; {context}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(power)))):
        raise RuntimeError(f"Power contains NaN or Inf; {context}.")
    peak = float(to_cpu(xp.max(power)))
    if not np.isfinite(peak) or peak <= 0.0:
        raise RuntimeError(f"Power maximum must be positive; {context}.")
    mask = power > (ETA * peak)
    if not bool(to_cpu(xp.any(mask))):
        raise RuntimeError(f"Half-maximum region is empty; {context}.")
    denominator = xp.sum(power[mask])
    denominator_cpu = float(to_cpu(denominator))
    if not np.isfinite(denominator_cpu) or denominator_cpu <= 0.0:
        raise RuntimeError(
            f"Invalid centroid denominator {denominator_cpu}; {context}."
        )
    centroid = (
        xp.sum(power[mask, None] * source_grid_xp[mask], axis=0)
        / denominator
    )
    if centroid.shape != (3,) or not bool(to_cpu(xp.all(xp.isfinite(centroid)))):
        raise RuntimeError(f"Invalid half-maximum centroid; {context}.")
    return centroid


def code04_condition_seed(b_res_nt: float) -> int:
    """Recover the original seed index from the complete 0:1:20 nT sweep."""
    original_index = int(round(float(b_res_nt)))
    if not np.isclose(float(b_res_nt), original_index, rtol=0.0, atol=1e-12):
        raise ValueError(
            "Representative B_res values must coincide with the original "
            "1-nT Code-04 sweep grid."
        )
    if not 0 <= original_index <= 20:
        raise ValueError(f"B_res={b_res_nt} nT is outside the original sweep.")
    return SEED + original_index * 100


def compute_mean_power_map_for_condition(
    b_res_nt: float,
    trials: int,
    sensors_xp: Any,
    local_x_xp: Any,
    local_y_xp: Any,
    local_z_xp: Any,
    l0x_shell: Any,
    l0y_shell: Any,
    l0z_shell: Any,
    slice_cache: dict[str, Any],
    source_grid_shell_xp: Any,
    slice_grid_xp: Any,
    r_q_xp: Any,
    progress_position: int = 1,
    show_progress: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Run all three models for one field using shared Code-04 noise trials.

    Each trial power map is divided by its own maximum before it contributes to
    the mean.  Computing the three models inside the same trial preserves the
    exact paired-noise comparison used by Code 04.
    """
    if trials <= 0:
        raise ValueError("trials must be a positive integer.")
    (
        slice_model_leadfields,
        shell_model_leadfields,
        l_true_source,
        b_dc,
        diagnostics,
    ) = compute_model_leadfields_for_condition(
        b_res_nt,
        sensors_xp,
        local_x_xp,
        local_y_xp,
        local_z_xp,
        l0x_shell,
        l0y_shell,
        l0z_shell,
        slice_cache,
    )
    slice_noise_traces = {
        name: LCMVSolver(reg=LCMV_REG).prepare_noise_trace(leadfield)
        for name, leadfield in slice_model_leadfields.items()
    }
    shell_noise_traces = {
        name: LCMVSolver(reg=LCMV_REG).prepare_noise_trace(leadfield)
        for name, leadfield in shell_model_leadfields.items()
    }
    slice_power_sums = {
        name: xp.zeros(N_SLICE_SOURCES, dtype=float) for name in MODEL_KEYS
    }
    trial_errors_cm = {name: [] for name in MODEL_KEYS}

    true_q_template_long = xp.outer(
        xp.asarray(tangent_vec * DIPOLE_MOMENT),
        sine_wave_long,
    )
    expected_template_shape = (3, N_FILTER_SAMPLES)
    if true_q_template_long.shape != expected_template_shape:
        raise RuntimeError(
            f"Source template shape {true_q_template_long.shape}; "
            f"expected {expected_template_shape}."
        )

    b_clean_long_t = l_true_source @ true_q_template_long + b_dc
    expected_long_shape = (M_CHANNELS, N_FILTER_SAMPLES)
    if b_clean_long_t.shape != expected_long_shape:
        raise RuntimeError(
            f"Clean data shape {b_clean_long_t.shape}; "
            f"expected {expected_long_shape}."
        )
    if not bool(to_cpu(xp.all(xp.isfinite(b_clean_long_t)))):
        raise RuntimeError(f"Clean data contain NaN or Inf at B_res={b_res_nt} nT.")

    valid_trials = 0
    with tqdm(
        total=trials,
        desc=f"B_res={b_res_nt:g} nT",
        leave=False,
        position=progress_position,
        disable=not show_progress,
    ) as progress:
        for batch_start in range(0, trials, MC_BATCH_SIZE):
            batch_size = min(MC_BATCH_SIZE, trials - batch_start)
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
                    f"Noise batch shape {noise_long_batch_t.shape}; "
                    f"expected {expected_noise_shape}."
                )
            if not bool(to_cpu(xp.all(xp.isfinite(noise_long_batch_t)))):
                raise RuntimeError("White-noise batch contains NaN or Inf.")

            raw_batch = b_clean_long_t[None, :, :] + noise_long_batch_t
            filtered_batch = bandpass_filter(raw_batch)
            analysis_batch = crop_central_analysis_6s(filtered_batch)
            expected_analysis_shape = (
                batch_size,
                M_CHANNELS,
                N_ANALYSIS_SAMPLES,
            )
            if analysis_batch.shape != expected_analysis_shape:
                raise RuntimeError(
                    f"Analysis batch shape {analysis_batch.shape}; "
                    f"expected {expected_analysis_shape}."
                )

            for trial_in_batch in range(batch_size):
                solver = LCMVSolver(reg=LCMV_REG)
                solver.fit_cov(analysis_batch[trial_in_batch])
                for model_name in MODEL_KEYS:
                    slice_power = solver.predict_power(
                        slice_model_leadfields[model_name],
                        noise_trace=slice_noise_traces[model_name],
                    )
                    shell_power = solver.predict_power(
                        shell_model_leadfields[model_name],
                        noise_trace=shell_noise_traces[model_name],
                    )
                    context = (
                        f"model={model_name}, B_res={b_res_nt:g} nT, "
                        f"trial={valid_trials + 1}"
                    )
                    if slice_power.shape != (N_SLICE_SOURCES,):
                        raise RuntimeError(
                            f"Slice power shape {slice_power.shape}; "
                            f"expected {(N_SLICE_SOURCES,)}; {context}."
                        )
                    if shell_power.shape != (N_SHELL_SOURCES,):
                        raise RuntimeError(
                            f"Shell power shape {shell_power.shape}; "
                            f"expected {(N_SHELL_SOURCES,)}; {context}."
                        )
                    centroid = half_maximum_centroid(
                        shell_power,
                        source_grid_shell_xp,
                        f"shell {context}",
                    )
                    error_cm = float(
                        to_cpu(xp.linalg.norm(centroid - r_q_xp) * 100.0)
                    )
                    if not np.isfinite(error_cm):
                        raise RuntimeError(f"Localization error is non-finite; {context}.")
                    trial_errors_cm[model_name].append(error_cm)

                    slice_peak = float(to_cpu(xp.max(slice_power)))
                    if not np.isfinite(slice_peak) or slice_peak <= 0.0:
                        raise RuntimeError(
                            f"Slice power maximum is invalid; {context}."
                        )
                    normalized_power = slice_power / slice_peak
                    if not bool(to_cpu(xp.all(xp.isfinite(normalized_power)))):
                        raise RuntimeError(
                            f"Normalized power contains NaN or Inf; {context}."
                        )
                    slice_power_sums[model_name] += normalized_power

                valid_trials += 1
                progress.update(1)

    if valid_trials != trials:
        raise RuntimeError(f"Completed {valid_trials} trials; expected {trials}.")

    results: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_KEYS:
        errors = np.asarray(trial_errors_cm[model_name], dtype=float)
        if errors.shape != (trials,) or not np.all(np.isfinite(errors)):
            raise RuntimeError(
                f"Invalid error vector for {model_name}: shape {errors.shape}."
            )
        mean_power_raw = np.asarray(
            to_cpu(slice_power_sums[model_name] / float(trials)),
            dtype=float,
        )
        if (
            mean_power_raw.shape != (N_SLICE_SOURCES,)
            or not np.all(np.isfinite(mean_power_raw))
        ):
            raise RuntimeError(f"Invalid slice mean power map for {model_name}.")
        if (
            np.min(mean_power_raw) < -1e-12
            or np.max(mean_power_raw) > 1.0 + 1e-12
        ):
            raise RuntimeError(
                f"Raw mean normalized power is outside [0, 1] for {model_name}."
            )
        mean_power_raw = np.clip(mean_power_raw, 0.0, 1.0)
        display_peak = float(np.max(mean_power_raw))
        if not np.isfinite(display_peak) or display_peak <= 0.0:
            raise RuntimeError(f"Invalid mean-map display maximum for {model_name}.")
        mean_power_display = mean_power_raw / display_peak
        if (
            not np.all(np.isfinite(mean_power_display))
            or np.min(mean_power_display) < -1e-12
            or np.max(mean_power_display) > 1.0 + 1e-12
            or not np.isclose(np.max(mean_power_display), 1.0, atol=1e-12)
        ):
            raise RuntimeError(f"Invalid display power map for {model_name}.")
        panel_centroid = np.asarray(
            to_cpu(
                half_maximum_centroid(
                    xp.asarray(mean_power_display),
                    slice_grid_xp,
                    f"slice mean map, model={model_name}, B_res={b_res_nt:g} nT",
                )
            ),
            dtype=float,
        )
        if not np.isclose(panel_centroid[2], z_slice, rtol=0.0, atol=1e-12):
            raise RuntimeError("Slice-map centroid left the horizontal plane.")
        if (
            panel_centroid[0] ** 2 + panel_centroid[1] ** 2
            > slice_radius**2 + 1e-12
        ):
            raise RuntimeError("Slice-map centroid lies outside the head disk.")
        rms_le_cm = float(np.sqrt(np.mean(errors**2)))
        results[model_name] = {
            "mean_normalized_power_raw": mean_power_raw,
            "mean_normalized_power_display": mean_power_display,
            "estimated_source_xyz": panel_centroid,
            "rms_le_cm": rms_le_cm,
            "trial_errors_cm": errors,
        }
    return results, diagnostics


def compute_one_condition_worker(
    b_res_nt: float,
    trials: int,
) -> tuple[float, dict[str, dict[str, Any]], dict[str, float]]:
    """Process-safe wrapper for one independently seeded field condition."""
    condition_seed = code04_condition_seed(float(b_res_nt))
    np.random.seed(condition_seed)
    if USE_GPU:
        cp.random.seed(condition_seed)

    sensors, local_x, local_y, local_z, l0x, l0y, l0z = (
        load_or_compute_leadfield(M_CHANNELS)
    )
    slice_cache = load_or_compute_xy_slice_leadfield(
        M_CHANNELS,
        sensors,
        local_x,
        local_y,
        local_z,
    )
    condition_results, diagnostics = compute_mean_power_map_for_condition(
        float(b_res_nt),
        trials,
        xp.asarray(sensors),
        xp.asarray(local_x),
        xp.asarray(local_y),
        xp.asarray(local_z),
        l0x,
        l0y,
        l0z,
        slice_cache,
        xp.asarray(source_grid_shell),
        xp.asarray(slice_grid),
        xp.asarray(r_q),
        show_progress=False,
    )
    return float(b_res_nt), condition_results, diagnostics


# 将切片功率向量还原为规则网格，并用最近的圆盘内数值填充绘图边界。
def vector_to_xy_power_grid(
    power_vector: np.ndarray,
    disk_valid_mask: np.ndarray,
) -> np.ndarray:
    """Place disk samples on their regular grid and keep the exterior NaN."""
    power_vector = np.asarray(power_vector, dtype=float)
    disk_valid_mask = np.asarray(disk_valid_mask, dtype=bool)
    if power_vector.shape != (int(np.count_nonzero(disk_valid_mask)),):
        raise ValueError("Power-vector length does not match the disk mask.")
    if not np.all(np.isfinite(power_vector)):
        raise ValueError("Power vector contains NaN or Inf.")
    power_grid = np.full(disk_valid_mask.shape, np.nan, dtype=float)
    power_grid[disk_valid_mask] = power_vector
    if not np.all(np.isnan(power_grid[~disk_valid_mask])):
        raise RuntimeError("Power-grid values outside the disk must remain NaN.")
    return power_grid


def fill_outside_disk_with_nearest(
    power_grid: np.ndarray,
    disk_valid_mask: np.ndarray,
) -> np.ndarray:
    """Fill plot-only exterior cells from their nearest valid disk cell.

    The filled exterior exists solely to make the Gouraud mesh cover the exact
    circular clipping path.  Physical power, centroids, and statistics continue
    to use only the original valid disk samples.
    """
    power_grid = np.asarray(power_grid, dtype=float)
    mask_input = np.asarray(disk_valid_mask)
    if mask_input.dtype != np.bool_:
        raise TypeError("disk_valid_mask must have Boolean dtype.")
    disk_valid_mask = mask_input
    if power_grid.shape != disk_valid_mask.shape:
        raise ValueError("power_grid and disk_valid_mask must have the same shape.")
    if not np.any(disk_valid_mask):
        raise RuntimeError("The disk contains no valid plotting cells.")
    if not np.all(np.isfinite(power_grid[disk_valid_mask])):
        raise RuntimeError("Power inside the physical disk contains NaN or Inf.")

    original_inside = power_grid[disk_valid_mask].copy()
    invalid_mask = ~disk_valid_mask
    filled = power_grid.copy()
    if np.any(invalid_mask):
        nearest_indices = distance_transform_edt(
            invalid_mask,
            return_distances=False,
            return_indices=True,
        )
        nearest_rows = nearest_indices[0]
        nearest_cols = nearest_indices[1]
        filled[invalid_mask] = power_grid[
            nearest_rows[invalid_mask],
            nearest_cols[invalid_mask],
        ]
    if not np.all(np.isfinite(filled)):
        raise RuntimeError("Nearest-neighbor exterior fill produced NaN or Inf.")
    if not np.allclose(
        filled[disk_valid_mask],
        original_inside,
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("Plot-only exterior fill altered physical disk values.")
    return filled


def prepare_padded_disk_plot_grid(
    power_grid: np.ndarray,
    disk_valid_mask: np.ndarray,
    x_axis_mm: np.ndarray,
    y_axis_mm: np.ndarray,
    spacing_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare a finite mesh that extends beyond the exact circular clip."""
    x_axis_mm = np.asarray(x_axis_mm, dtype=float)
    y_axis_mm = np.asarray(y_axis_mm, dtype=float)
    spacing_mm = float(spacing_mm)
    if (
        x_axis_mm.ndim != 1
        or y_axis_mm.ndim != 1
        or x_axis_mm.size < 2
        or y_axis_mm.size < 2
    ):
        raise ValueError("Plot axes must be one-dimensional with at least two points.")
    if not np.isfinite(spacing_mm) or spacing_mm <= 0.0:
        raise ValueError("spacing_mm must be finite and positive.")
    if (
        not np.all(np.isfinite(x_axis_mm))
        or not np.all(np.isfinite(y_axis_mm))
        or not np.allclose(np.diff(x_axis_mm), spacing_mm, atol=1e-9)
        or not np.allclose(np.diff(y_axis_mm), spacing_mm, atol=1e-9)
    ):
        raise ValueError("Plot axes must be finite, regular, and use spacing_mm.")

    filled_power = fill_outside_disk_with_nearest(
        power_grid,
        disk_valid_mask,
    )
    if filled_power.shape != (y_axis_mm.size, x_axis_mm.size):
        raise RuntimeError(
            "Filled power shape does not match the supplied x/y axes."
        )
    padded_power = np.pad(filled_power, pad_width=1, mode="edge")
    x_axis_padded_mm = np.concatenate(
        ([x_axis_mm[0] - spacing_mm], x_axis_mm, [x_axis_mm[-1] + spacing_mm])
    )
    y_axis_padded_mm = np.concatenate(
        ([y_axis_mm[0] - spacing_mm], y_axis_mm, [y_axis_mm[-1] + spacing_mm])
    )
    x_plot_mm, y_plot_mm = np.meshgrid(
        x_axis_padded_mm,
        y_axis_padded_mm,
        indexing="xy",
    )
    if (
        x_plot_mm.shape != padded_power.shape
        or y_plot_mm.shape != padded_power.shape
    ):
        raise RuntimeError("Padded plot grids and padded_power have different shapes.")
    if not np.all(np.isfinite(padded_power)):
        raise RuntimeError("padded_power contains NaN or Inf.")

    slice_radius_mm = slice_radius * 1e3
    if not (
        np.min(x_axis_padded_mm) < -slice_radius_mm
        and np.max(x_axis_padded_mm) > slice_radius_mm
        and np.min(y_axis_padded_mm) < -slice_radius_mm
        and np.max(y_axis_padded_mm) > slice_radius_mm
    ):
        raise RuntimeError("The padded plot grid does not fully cover the disk.")
    return x_plot_mm, y_plot_mm, padded_power


def normalized_tick_formatter(value: float, _position: int) -> str:
    if np.isclose(value, 0.0):
        return "0"
    if np.isclose(value, 1.0):
        return "1"
    return f"{value:.1f}"


# 统一绘制各模型与残余场条件的面板、源位置标记和共享色标。
def plot_typical_xy_power_maps(
    panel_results: dict[tuple[str, float], dict[str, Any]],
    x_grid_mm: np.ndarray,
    y_grid_mm: np.ndarray,
    disk_valid_mask: np.ndarray,
    slice_radius_mm: float,
    true_source_xy_mm: np.ndarray,
    output_paths: dict[str, Path],
    save_eps: bool,
) -> None:
    """Create the editable 3 x 4 horizontal-disk journal figure."""
    if (
        x_grid_mm.shape != y_grid_mm.shape
        or disk_valid_mask.shape != x_grid_mm.shape
    ):
        raise RuntimeError("Plot coordinate grids and valid_mask are incompatible.")
    if not np.isfinite(slice_radius_mm) or slice_radius_mm <= 0.0:
        raise RuntimeError("slice_radius_mm must be finite and positive.")
    if POWER_CMAP.N < 4096 or type(POWER_NORM) is not Normalize:
        raise RuntimeError("The figure requires a continuous 4096-sample colormap.")

    figure = plt.figure(figsize=(7.09, 5.8), facecolor="white")
    grid = figure.add_gridspec(
        3,
        5,
        left=0.115,
        right=0.905,
        bottom=0.125,
        top=0.91,
        wspace=0.08,
        hspace=0.13,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 0.055),
    )
    display_limit_mm = slice_radius_mm * 1.06
    tick_limit = int(np.floor(slice_radius_mm / 10.0) * 10)
    tick_step = 30 if tick_limit >= 60 else 20
    ticks = np.arange(-tick_limit, tick_limit + 0.1, tick_step)
    panel_letters = "abcdefghijkl"
    x_axis_mm = np.asarray(x_grid_mm[0, :], dtype=float)
    y_axis_mm = np.asarray(y_grid_mm[:, 0], dtype=float)
    spacing_mm = SLICE_GRID_SPACING * 1e3
    panel_count = 0
    padded_plot_shape: tuple[int, int] | None = None

    for row_index, model_name in enumerate(MODEL_KEYS):
        for col_index, b_res_nt in enumerate(B_RES_NT_VALUES):
            ax = figure.add_subplot(grid[row_index, col_index])
            result = panel_results[(model_name, float(b_res_nt))]
            display_power = np.asarray(
                result["mean_normalized_power_display"],
                dtype=float,
            )
            power_grid = vector_to_xy_power_grid(
                display_power,
                disk_valid_mask,
            )
            if (
                not np.all(np.isfinite(power_grid[disk_valid_mask]))
                or np.min(power_grid[disk_valid_mask]) < -1e-12
                or np.max(power_grid[disk_valid_mask]) > 1.0 + 1e-12
                or not np.isclose(
                    np.max(power_grid[disk_valid_mask]),
                    1.0,
                    atol=1e-12,
                )
            ):
                raise RuntimeError(
                    f"Invalid display power for {model_name}, "
                    f"B_res={b_res_nt:g} nT."
                )
            x_plot_mm, y_plot_mm, padded_power = (
                prepare_padded_disk_plot_grid(
                    power_grid,
                    disk_valid_mask,
                    x_axis_mm,
                    y_axis_mm,
                    spacing_mm,
                )
            )
            if padded_plot_shape is None:
                padded_plot_shape = padded_power.shape
            elif padded_power.shape != padded_plot_shape:
                raise RuntimeError("Padded plot-grid shape changed between panels.")
            mesh = ax.pcolormesh(
                x_plot_mm,
                y_plot_mm,
                padded_power,
                cmap=POWER_CMAP,
                norm=POWER_NORM,
                shading="gouraud",
                edgecolors="none",
                linewidth=0.0,
                antialiased=True,
                snap=False,
                rasterized=False,
                zorder=1,
            )
            if mesh.norm is not POWER_NORM or mesh.get_rasterized():
                raise RuntimeError("pcolormesh must use continuous Normalize in vector mode.")
            clip_circle = Circle(
                (0.0, 0.0),
                slice_radius_mm,
                transform=ax.transData,
            )
            if not np.isclose(
                clip_circle.radius,
                slice_radius_mm,
                rtol=0.0,
                atol=0.0,
            ):
                raise RuntimeError("Circular clip radius differs from slice_radius_mm.")
            mesh.set_clip_path(clip_circle)
            boundary_circle = Circle(
                (0.0, 0.0),
                slice_radius_mm,
                fill=False,
                facecolor="none",
                edgecolor="0.22",
                linewidth=0.65,
                zorder=6,
            )
            ax.add_patch(boundary_circle)

            estimated_xyz_mm = (
                np.asarray(result["estimated_source_xyz"], dtype=float) * 1e3
            )
            ax.plot(
                true_source_xy_mm[0],
                true_source_xy_mm[1],
                marker="o",
                markersize=5.4,
                markerfacecolor="none",
                markeredgecolor="black",
                markeredgewidth=2.1,
                linestyle="none",
                zorder=8,
            )
            ax.plot(
                true_source_xy_mm[0],
                true_source_xy_mm[1],
                marker="o",
                markersize=5.0,
                markerfacecolor="none",
                markeredgecolor="white",
                markeredgewidth=1.35,
                linestyle="none",
                zorder=9,
            )
            ax.plot(
                estimated_xyz_mm[0],
                estimated_xyz_mm[1],
                marker="x",
                markersize=5.2,
                markeredgewidth=2.5,
                color="white",
                linestyle="none",
                zorder=8,
            )
            ax.plot(
                estimated_xyz_mm[0],
                estimated_xyz_mm[1],
                marker="x",
                markersize=4.9,
                markeredgewidth=1.35,
                color="black",
                linestyle="none",
                zorder=9,
            )
            ax.text(
                0.02,
                0.98,
                f"({panel_letters[row_index * 4 + col_index]})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.0,
                color="black",
                zorder=10,
            )
            if row_index == 0:
                ax.set_title(
                    f"B_res = {b_res_nt:g} nT",
                    fontsize=8.3,
                    fontweight="normal",
                    pad=4.5,
                )
            if row_index == 2:
                ax.set_xlabel("X (mm)", fontsize=7.4, labelpad=2.5)
            else:
                ax.tick_params(labelbottom=False)
            if col_index == 0:
                ax.set_ylabel("Y (mm)", fontsize=7.4, labelpad=2.5)
            else:
                ax.tick_params(labelleft=False)

            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-display_limit_mm, display_limit_mm)
            ax.set_ylim(-display_limit_mm, display_limit_mm)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(
                direction="out",
                width=0.55,
                length=2.5,
                labelsize=6.6,
                pad=1.5,
            )
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("0.25")
            panel_count += 1

    row_centers = [0.785, 0.518, 0.251]
    for y_position, display_name in zip(row_centers, MODEL_ROW_LABELS):
        figure.text(
            0.027,
            y_position,
            display_name,
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.6,
        )

    if panel_count != 12 or padded_plot_shape is None:
        raise RuntimeError(f"Created {panel_count} panels; expected 12.")
    colorbar_axis = figure.add_subplot(grid[:, 4])
    colorbar_mappable = ScalarMappable(norm=POWER_NORM, cmap=POWER_CMAP)
    colorbar_mappable.set_array([])
    colorbar = figure.colorbar(
        colorbar_mappable,
        cax=colorbar_axis,
        ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    colorbar.set_label(
        "Normalized beamformer power",
        fontsize=7.7,
        labelpad=5.0,
    )
    colorbar.ax.yaxis.set_major_formatter(
        FuncFormatter(normalized_tick_formatter)
    )
    colorbar.ax.tick_params(labelsize=6.8, width=0.55, length=2.5)
    colorbar.outline.set_linewidth(0.55)

    true_halo = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markersize=5.4,
        markerfacecolor="none",
        markeredgecolor="black",
        markeredgewidth=2.1,
    )
    true_white = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markersize=5.0,
        markerfacecolor="none",
        markeredgecolor="white",
        markeredgewidth=1.35,
    )
    estimated_handle = Line2D(
        [],
        [],
        marker="x",
        linestyle="none",
        markersize=4.9,
        markeredgewidth=1.35,
        color="black",
    )
    figure.legend(
        [(true_halo, true_white), estimated_handle],
        ["True source", "Estimated source"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower center",
        bbox_to_anchor=(0.51, 0.026),
        ncol=2,
        frameon=False,
        fontsize=7.3,
        handletextpad=0.55,
        columnspacing=1.5,
    )

    for extension in ("pdf", "svg"):
        figure.savefig(
            output_paths[extension],
            format=extension,
            facecolor="white",
            bbox_inches=None,
        )
    if save_eps:
        figure.savefig(
            output_paths["eps"],
            format="eps",
            facecolor="white",
            bbox_inches=None,
        )
    plt.close(figure)

    required = ["pdf", "svg"] + ([] if not save_eps else ["eps"])
    for extension in required:
        path = output_paths[extension]
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Vector export failed: {path}")
    print(f"Padded plot grid shape = {padded_plot_shape}")


# 汇总表记录每个条件的定位统计与数值诊断，图像同时导出位图和可编辑矢量格式。
def build_output_paths(
    output_dir: Path,
    trials: int,
) -> dict[str, Path]:
    """Return deterministic Code-02 output names."""
    base_name = (
        "02_typical_xy_power_maps_Gzz10_Bres0_4_8_12_"
        f"M128_K{trials}_BluePurpleToOrangeRed"
    )
    paths = {
        extension: output_dir / f"{base_name}.{extension}"
        for extension in ("pdf", "svg", "eps", "npz")
    }
    paths["csv"] = output_dir / f"{base_name}_summary.csv"
    validate_output_prefix(*paths.values())
    return paths


def save_summary_files(
    panel_results: dict[tuple[str, float], dict[str, Any]],
    output_paths: dict[str, Path],
    trials: int,
) -> None:
    """Save x-y disk maps plus Code-04-compatible shell RMS diagnostics."""
    n_models = len(MODEL_KEYS)
    n_conditions = len(B_RES_NT_VALUES)
    mean_power_raw = np.empty(
        (n_models, n_conditions, N_SLICE_SOURCES),
        dtype=float,
    )
    mean_power_display = np.empty(
        (n_models, n_conditions, N_SLICE_SOURCES),
        dtype=float,
    )
    estimated_xyz_mm = np.empty((n_models, n_conditions, 3), dtype=float)
    estimated_xy_mm = np.empty((n_models, n_conditions, 2), dtype=float)
    rms_le_cm = np.empty((n_models, n_conditions), dtype=float)
    trialwise_errors_cm = np.empty(
        (n_models, n_conditions, trials),
        dtype=float,
    )
    true_source_xyz_mm = r_q * 1e3
    true_source_xy_mm = true_source_xyz_mm[:2]

    rows: list[dict[str, Any]] = []
    for model_index, model_name in enumerate(MODEL_KEYS):
        for condition_index, b_res_nt in enumerate(B_RES_NT_VALUES):
            result = panel_results[(model_name, float(b_res_nt))]
            mean_power_raw[model_index, condition_index] = result[
                "mean_normalized_power_raw"
            ]
            mean_power_display[model_index, condition_index] = result[
                "mean_normalized_power_display"
            ]
            estimate_xyz_mm = (
                np.asarray(result["estimated_source_xyz"], dtype=float) * 1e3
            )
            estimated_xyz_mm[model_index, condition_index] = estimate_xyz_mm
            estimated_xy_mm[model_index, condition_index] = estimate_xyz_mm[:2]
            rms_le_cm[model_index, condition_index] = result["rms_le_cm"]
            trialwise_errors_cm[model_index, condition_index] = result[
                "trial_errors_cm"
            ]
            rows.append(
                {
                    "model": model_name,
                    "B_res_nT": float(b_res_nt),
                    "GZZ_grad_nT_per_m": GZZ_GRAD_NT_PER_M,
                    "RMS_LE_cm": float(result["rms_le_cm"]),
                    "true_x_mm": float(true_source_xyz_mm[0]),
                    "true_y_mm": float(true_source_xyz_mm[1]),
                    "true_z_mm": float(true_source_xyz_mm[2]),
                    "estimated_x_mm": float(estimate_xyz_mm[0]),
                    "estimated_y_mm": float(estimate_xyz_mm[1]),
                    "estimated_z_mm": float(estimate_xyz_mm[2]),
                    "slice_radius_mm": float(slice_radius * 1e3),
                    "z_slice_mm": float(z_slice * 1e3),
                    "N_slice_sources": N_SLICE_SOURCES,
                }
            )

    arrays_to_check = (
        mean_power_raw,
        mean_power_display,
        estimated_xy_mm,
        estimated_xyz_mm,
        rms_le_cm,
        trialwise_errors_cm,
    )
    if any(np.any(~np.isfinite(array)) for array in arrays_to_check):
        raise RuntimeError("Summary arrays contain NaN or Inf.")
    if not np.allclose(
        np.max(mean_power_display, axis=2),
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError("Every display power map must have a maximum of one.")

    np.savez_compressed(
        output_paths["npz"],
        x_axis_mm=x_axis * 1e3,
        y_axis_mm=y_axis * 1e3,
        X_grid_mm=X_grid * 1e3,
        Y_grid_mm=Y_grid * 1e3,
        valid_mask=valid_mask,
        slice_grid_xyz_mm=slice_grid * 1e3,
        slice_radius_mm=np.asarray(slice_radius * 1e3),
        z_slice_mm=np.asarray(z_slice * 1e3),
        mean_normalized_power_raw=mean_power_raw,
        mean_normalized_power_display=mean_power_display,
        true_source_xy_mm=true_source_xy_mm,
        true_source_xyz_mm=true_source_xyz_mm,
        estimated_source_xy_mm=estimated_xy_mm,
        estimated_source_xyz_mm=estimated_xyz_mm,
        RMS_localization_error_cm=rms_le_cm,
        trialwise_localization_errors_cm=trialwise_errors_cm,
        B_res_nT=B_RES_NT_VALUES,
        GZZ_grad_nT_per_m=np.asarray(GZZ_GRAD_NT_PER_M),
        model_name=np.asarray(MODEL_KEYS, dtype="U16"),
        K_TRIALS=np.asarray(trials),
        ETA=np.asarray(ETA),
        random_seed_base=np.asarray(SEED),
    )
    with np.load(output_paths["npz"]) as saved:
        required_shapes = {
            "x_axis_mm": x_axis.shape,
            "y_axis_mm": y_axis.shape,
            "X_grid_mm": X_grid.shape,
            "Y_grid_mm": Y_grid.shape,
            "valid_mask": valid_mask.shape,
            "slice_grid_xyz_mm": (N_SLICE_SOURCES, 3),
            "mean_normalized_power_raw": (
                n_models,
                n_conditions,
                N_SLICE_SOURCES,
            ),
            "mean_normalized_power_display": (
                n_models,
                n_conditions,
                N_SLICE_SOURCES,
            ),
            "estimated_source_xy_mm": (n_models, n_conditions, 2),
            "estimated_source_xyz_mm": (n_models, n_conditions, 3),
            "RMS_localization_error_cm": (n_models, n_conditions),
            "trialwise_localization_errors_cm": (
                n_models,
                n_conditions,
                trials,
            ),
        }
        for name, expected_shape in required_shapes.items():
            if name not in saved or saved[name].shape != expected_shape:
                actual = None if name not in saved else saved[name].shape
                raise RuntimeError(
                    f"Saved NPZ field {name} has shape {actual}; "
                    f"expected {expected_shape}."
                )

    fieldnames = [
        "model",
        "B_res_nT",
        "GZZ_grad_nT_per_m",
        "RMS_LE_cm",
        "true_x_mm",
        "true_y_mm",
        "true_z_mm",
        "estimated_x_mm",
        "estimated_y_mm",
        "estimated_z_mm",
        "slice_radius_mm",
        "z_slice_mm",
        "N_slice_sources",
    ]
    with output_paths["csv"].open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    for key in ("npz", "csv"):
        path = output_paths[key]
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Summary export failed: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Monte Carlo mean-normalized LCMV power maps for "
            "B_res = 0, 4, 8, and 12 nT."
        )
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=K_TRIALS,
        help=(
            "Monte Carlo trials per condition (default: 500). "
            "Smaller values are intended only for smoke testing."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Output directory (default: project root).",
    )
    parser.add_argument(
        "--skip-eps",
        action="store_true",
        help="Skip the optional EPS export; PDF and SVG are always written.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Independent field conditions to run concurrently on CPU "
            "(default: 1; use 4 for the four representative fields)."
        ),
    )
    return parser.parse_args()


# 主流程支持多进程计算各残余场条件，最终按固定顺序合并结果并生成图件。
def main() -> None:
    args = parse_args()
    validate_time_domain_configuration()
    expected_condition_seeds = [
        SEED,
        SEED + 400,
        SEED + 800,
        SEED + 1200,
    ]
    actual_condition_seeds = [
        code04_condition_seed(float(value)) for value in B_RES_NT_VALUES
    ]
    if actual_condition_seeds != expected_condition_seeds:
        raise RuntimeError(
            f"Condition seeds {actual_condition_seeds}; "
            f"expected {expected_condition_seeds}."
        )
    if args.trials <= 0:
        raise ValueError("--trials must be a positive integer.")
    if args.workers <= 0:
        raise ValueError("--workers must be a positive integer.")
    if USE_GPU and args.workers != 1:
        raise ValueError("--workers must be 1 when the CuPy/GPU backend is active.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not output_dir.is_dir():
        raise RuntimeError(f"Output path is not a directory: {output_dir}")
    output_paths = build_output_paths(output_dir, args.trials)

    print(f"Array backend: {'CuPy/GPU' if USE_GPU else 'NumPy/CPU'}")
    if USE_GPU:
        print(
            "Bandpass backend: "
            f"{'CuPy/GPU' if GPU_FILTER_AVAILABLE else 'SciPy/CPU fallback'}"
        )
    print(f"N_shell_sources = {N_SHELL_SOURCES}")
    print(f"N_slice_sources = {N_SLICE_SOURCES}")
    print(f"z_slice = {z_slice * 1e3:.3f} mm")
    print(f"slice_radius = {slice_radius * 1e3:.3f} mm")
    print(f"slice grid spacing = {SLICE_GRID_SPACING * 1e3:.3f} mm")
    print(f"B_res list = {B_RES_NT_VALUES.tolist()} nT")
    print(f"Color map = {POWER_CMAP.name}")
    print(f"Color map samples = {POWER_CMAP.N}")
    print(
        "Color map low endpoint RGB = "
        f"{np.asarray(POWER_CMAP(0.0))[:3]}"
    )
    print(
        "Color map high endpoint RGB = "
        f"{np.asarray(POWER_CMAP(1.0))[:3]}"
    )
    print("Power normalization = continuous linear [0, 1]")
    print("Plot method = clipped Gouraud pcolormesh")
    print(f"M_CHANNELS = {M_CHANNELS}")
    print(f"K_TRIALS = {args.trials}")
    print(
        "Sensor noise = "
        f"{NOISE_ASD_FT_PER_SQRT_HZ:.3f} fT/sqrt(Hz), "
        f"{NOISE_STD_T * 1e15:.3f} fT/sample"
    )

    
    sensors, local_x, local_y, local_z, l0x, l0y, l0z = (
        load_or_compute_leadfield(M_CHANNELS)
    )
    slice_cache = load_or_compute_xy_slice_leadfield(
        M_CHANNELS,
        sensors,
        local_x,
        local_y,
        local_z,
    )

    panel_results: dict[tuple[str, float], dict[str, Any]] = {}
    diagnostics_by_condition: dict[float, dict[str, float]] = {}
    if args.workers == 1:
        sensors_xp = xp.asarray(sensors)
        local_x_xp = xp.asarray(local_x)
        local_y_xp = xp.asarray(local_y)
        local_z_xp = xp.asarray(local_z)
        source_grid_shell_xp = xp.asarray(source_grid_shell)
        slice_grid_xp = xp.asarray(slice_grid)
        r_q_xp = xp.asarray(r_q)
        with tqdm(
            total=len(B_RES_NT_VALUES),
            desc="Typical fields",
            position=0,
        ) as overall:
            for b_res_nt in B_RES_NT_VALUES:
                condition_seed = code04_condition_seed(float(b_res_nt))
                np.random.seed(condition_seed)
                if USE_GPU:
                    cp.random.seed(condition_seed)
                condition_results, diagnostics = (
                    compute_mean_power_map_for_condition(
                        float(b_res_nt),
                        args.trials,
                        sensors_xp,
                        local_x_xp,
                        local_y_xp,
                        local_z_xp,
                        l0x,
                        l0y,
                        l0z,
                        slice_cache,
                        source_grid_shell_xp,
                        slice_grid_xp,
                        r_q_xp,
                    )
                )
                diagnostics_by_condition[float(b_res_nt)] = diagnostics
                for model_name in MODEL_KEYS:
                    panel_results[(model_name, float(b_res_nt))] = (
                        condition_results[model_name]
                    )
                overall.update(1)
    else:
        max_workers = min(args.workers, len(B_RES_NT_VALUES))
        print(
            f"Running {len(B_RES_NT_VALUES)} independently seeded field "
            f"conditions with {max_workers} CPU workers."
        )
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    compute_one_condition_worker,
                    float(b_res_nt),
                    args.trials,
                ): float(b_res_nt)
                for b_res_nt in B_RES_NT_VALUES
            }
            with tqdm(
                total=len(futures),
                desc="Typical fields",
                position=0,
            ) as overall:
                for future in as_completed(futures):
                    submitted_b_res = futures[future]
                    b_res_nt, condition_results, diagnostics = future.result()
                    if not np.isclose(
                        submitted_b_res,
                        b_res_nt,
                        rtol=0.0,
                        atol=0.0,
                    ):
                        raise RuntimeError(
                            "Parallel worker returned the wrong field condition."
                        )
                    diagnostics_by_condition[b_res_nt] = diagnostics
                    for model_name in MODEL_KEYS:
                        panel_results[(model_name, b_res_nt)] = (
                            condition_results[model_name]
                        )
                    overall.update(1)

    save_summary_files(
        panel_results,
        output_paths,
        args.trials,
    )
    plot_typical_xy_power_maps(
        panel_results,
        X_grid * 1e3,
        Y_grid * 1e3,
        valid_mask,
        slice_radius * 1e3,
        r_q[:2] * 1e3,
        output_paths,
        save_eps=not args.skip_eps,
    )

    print("\nRMS centroid localization error (cm)")
    print("-" * 62)
    for model_name, display_name in zip(MODEL_KEYS, MODEL_DISPLAY_NAMES):
        print(display_name)
        for b_res_nt in B_RES_NT_VALUES:
            rms = panel_results[(model_name, float(b_res_nt))]["rms_le_cm"]
            print(f"  B_res = {b_res_nt:>4g} nT : {rms:.6f} cm")
    print("\nDynamic-HWHM diagnostics")
    print("-" * 62)
    for b_res_nt in B_RES_NT_VALUES:
        stats = diagnostics_by_condition[float(b_res_nt)]
        print(
            f"B_res = {b_res_nt:>4g} nT : "
            f"mean HWHM = {stats['dynamic_hwhm_mean_nT']:.6f} nT, "
            f"iterations = {int(stats['steady_state_iterations'])}"
        )

    print("\nOutput files")
    print("-" * 62)
    for extension in ("pdf", "svg", "eps", "npz", "csv"):
        if extension == "eps" and args.skip_eps:
            continue
        print(output_paths[extension])


if __name__ == "__main__":
    main()
