"""Read manuscript inputs and reconstruct the single-dipole geometry on the CPU."""

import ast
import csv
from dataclasses import dataclass
from pathlib import Path
import operator

import numpy as np


ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
FIG3D = DATASET / "scripts" / "fig3d.py"
COMSOL = DATASET / "scripts" / "sensor_B_local_M128_theta5deg.csv"
FIG3D_TABLE = DATASET / "data" / "fig3" / "fig3d" / (
    "04_simulation_results_Bres0to20_step1_Gzz10_fixed_LCMV_centroid_M128_K500_"
    "LinearTrueGT_AlgebraicSteadyState_DynamicHWHM_LongFilter12s_Center6s_Noise15fTperSqrtHz.csv"
)


def paper_parameters():
    # Accept only the arithmetic used by the source assignments. Do not import fig3d.py.
    names = (
        "R_HEAD", "R_SENSORS", "GRID_SPACING", "DIPOLE_MOMENT", "M_CHANNELS_LIST",
        "DELTA_B_HWHM", "BLOCH_Q_CONST", "BLOCH_GAMMA_RAD_PER_T", "BLOCH_TSE",
        "BLOCH_T2_ALLBUT_RSE", "BLOCH_NUCLEAR_SPIN", "BLOCH_P0_TARGET",
        "BLOCH_RPUMP_RATE", "ALGEBRAIC_SOLVER_MAX_ITER", "ALGEBRAIC_SOLVER_ATOL",
        "ALGEBRAIC_SOLVER_RTOL", "ALGEBRAIC_SOLVER_DAMPING", "ALGEBRAIC_RESIDUAL_THRESHOLD",
    )
    values, lines = {}, {}
    arithmetic = {ast.Mult: operator.mul, ast.Div: operator.truediv}

    def read_value(node):
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.Attribute) and ast.unparse(node) == "np.pi":
            return np.pi
        if isinstance(node, ast.BinOp) and type(node.op) in arithmetic:
            return arithmetic[type(node.op)](read_value(node.left), read_value(node.right))
        return ast.literal_eval(node)

    for node in ast.parse(FIG3D.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                if target.id in values:
                    raise ValueError(f"Repeated manuscript parameter {target.id} in {FIG3D}")
                values[target.id] = read_value(node.value)
                lines[target.id] = node.lineno
    missing = set(names) - values.keys()
    if missing:
        raise ValueError(f"Missing manuscript parameters in {FIG3D}: {sorted(missing)}")
    return values, lines


@dataclass
class Geometry:
    sensor_ids: np.ndarray
    positions_m: np.ndarray
    local_axes: np.ndarray
    source_position_m: np.ndarray
    source_direction: np.ndarray
    neural_peak_T: np.ndarray

    def project(self, field):
        return np.einsum("mij,mj->mi", self.local_axes, field)


def build_geometry(params):
    [count] = params["M_CHANNELS_LIST"]
    indices = np.arange(count)
    theta = np.arccos((indices + 0.5) / count)
    phi = indices * (np.pi * (3.0 - np.sqrt(5.0))) % (2.0 * np.pi)
    s, c, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    # Rows of local_axes are the local x/y/z unit vectors in global coordinates.
    local_x = np.column_stack((-sp, cp, np.zeros(count)))
    local_y = np.column_stack((s * cp, s * sp, c))
    local_z = np.column_stack((c * cp, c * sp, -s))
    local_axes = np.stack((local_x, local_y, local_z), axis=1)
    positions = params["R_SENSORS"] * local_y

    # Preserve the source-grid enumeration and nearest-neighbor rule of fig3d.py.
    spacing = params["GRID_SPACING"]
    limit = int(params["R_HEAD"] / spacing) + 1
    indices_xy = range(-limit, limit)
    grid = spacing * np.array(
        [(i, j, k) for i in indices_xy for j in indices_xy for k in range(limit)], dtype=float
    )
    radius = np.sqrt(grid[:, 0] ** 2 + grid[:, 1] ** 2 + grid[:, 2] ** 2)
    grid = grid[(0.08 <= radius) & (radius <= 0.09)]
    target = np.array([0.04, 0.0, 0.04 * np.sqrt(3)])
    source = grid[np.argmin(np.linalg.norm(grid - target, axis=1))]
    tangent = np.cross(source, [0.0, 0.0, 1.0])
    if np.linalg.norm(tangent) <= 1e-5:
        tangent = np.array([1.0, 0.0, 0.0])
    direction = tangent / np.linalg.norm(tangent)
    displacement = positions - source
    peak_global = (
        1e-7 * np.cross(params["DIPOLE_MOMENT"] * direction, displacement)
        / np.linalg.norm(displacement, axis=1)[:, None] ** 3
    )
    peak_local = np.einsum("mij,mj->mi", local_axes, peak_global)
    return Geometry(indices + 1, positions, local_axes, source, direction, peak_local)


@dataclass
class Case:
    name: str
    b_res_nT: float | None
    gradient_nT_per_m: float | None
    local_field_T: np.ndarray


def analytic_case(geometry, b_res_nT, gradient_nT_per_m):
    global_nT = geometry.positions_m * [-0.5, -0.5, 1.0] * gradient_nT_per_m
    global_nT[:, 2] += b_res_nT
    return Case(
        f"bres_{b_res_nT:g}_nT", b_res_nT, gradient_nT_per_m,
        geometry.project(global_nT) * 1e-9,
    )


def comsol_case(geometry):
    with COMSOL.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["sensor_id"]))
    np.testing.assert_array_equal([int(row["sensor_id"]) for row in rows], geometry.sensor_ids)
    np.testing.assert_allclose([float(row["theta_ax_deg"]) for row in rows], 5.0, rtol=0, atol=1e-10)

    def columns(names):
        values = np.array([[float(row[name]) for name in names] for row in rows])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values in {COMSOL}: {names}")
        return values

    np.testing.assert_allclose(
        columns([f"{axis}_head_m" for axis in "xyz"]), geometry.positions_m, rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(
        columns([f"local_{a}_{b}" for a in "xyz" for b in "XYZ"]).reshape(-1, 3, 3),
        geometry.local_axes, rtol=0, atol=1e-8,
    )
    local_nT = columns([f"B{axis}_local_nT" for axis in "xyz"])
    np.testing.assert_allclose(
        local_nT, geometry.project(columns([f"B{axis}_global_nT" for axis in "xyz"])),
        rtol=0, atol=1e-8,
    )
    return Case("comsol_theta5deg", None, None, local_nT * 1e-9)


def stored_linewidth_audit(case, channel_count, widths_T, rtol):
    if case.b_res_nT is None:
        return {"status": "not_applicable_comsol"}
    with FIG3D_TABLE.open(encoding="utf-8-sig", newline="") as f:
        matches = [row for row in csv.DictReader(f) if (
            float(row["B_res_nT"]) == case.b_res_nT
            and float(row["GZZ_grad_nT_per_m"]) == case.gradient_nT_per_m
            and int(row["M_CHANNELS"]) == channel_count
        )]
    if len(matches) != 1:
        if matches:
            raise ValueError(f"Duplicate Fig. 3(d) reference rows for {case.name}")
        return {"status": "no_matching_paper_condition"}
    names = ("min", "mean", "max")
    observed = np.array([widths_T.min(), widths_T.mean(), widths_T.max()]) * 1e9
    expected = np.array([float(matches[0][f"DELTA_B_HWHM_EFF_{stat.upper()}_nT"]) for stat in names])
    return {
        "status": "pass" if np.allclose(observed, expected, atol=0, rtol=rtol) else "mismatch",
        "reference_nT": dict(zip(names, expected.tolist())),
        "computed_nT": dict(zip(names, observed.tolist())),
        "rtol": rtol,
    }
