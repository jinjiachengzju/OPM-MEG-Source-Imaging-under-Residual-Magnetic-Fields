"""Shared geometry, independent observation generation, and steady-state inverse models."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
S1 = DATASET / "s1_bloch_validation"
sys.dont_write_bytecode = True
sys.path[:0] = [str(S1), str(DATASET)]
try:
    from inputs import FIG3D, FIG3D_TABLE, COMSOL, analytic_case, build_geometry, comsol_case, paper_parameters, stored_linewidth_audit
    from response import BlochModel, static_derivative, transfer
    from src.forward_model.bloch_ground_truth import bloch_rhs_vec
    from src.forward_model.physics_matrix import calc_alpha_x, calc_alpha_z, calc_gi
    from src.inverse_solver.solvers import LCMVSolver
finally:
    del sys.path[:2]

MODELS = ("ideal", "gain", "full")
REG = 0.05
ETA = 0.5
FS = 500
SOURCE_HZ = 10.0
NOISE_STD_T = 15e-15 * np.sqrt(FS / 2)


def paper_grid(parameters):
    # Identical enumeration to fig3d.py and fig5def.py, including k < limit.
    spacing = parameters["GRID_SPACING"]
    limit = int(parameters["R_HEAD"] / spacing) + 1
    grid = []
    for i in range(-limit, limit):
        for j in range(-limit, limit):
            for k in range(limit):
                x, y, z = i * spacing, j * spacing, k * spacing
                if 0.08 <= np.sqrt(x**2 + y**2 + z**2) <= 0.09:
                    grid.append((x, y, z))
    return np.asarray(grid)


def raw_leadfield(positions, grid):
    """Return [sensor, source, global field axis, global moment axis] in T/(A m)."""
    displacement = positions[:, None, :] - grid[None, :, :]
    coefficient = 1e-7 / np.linalg.norm(displacement, axis=-1)**3
    return coefficient[:, :, None, None] * np.cross(np.eye(3), displacement[:, :, None, :]).swapaxes(-1, -2)


def analytic_global(positions, central_nT):
    b_nT = positions * np.array([-5.0, -5.0, 10.0])
    b_nT[:, 2] += central_nT
    return b_nT * 1e-9


def validate_frame(axes):
    np.testing.assert_allclose(axes @ axes.swapaxes(-1, -2), np.broadcast_to(np.eye(3), axes.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(axes), 1.0, atol=1e-12)


def tilted_frame(true_axes, base_xz, rms_deg):
    # Rotation vectors are perpendicular to the true y-axis, so the rotation
    # angle is the y-axis tilt. Normalize on the full array once per draw.
    if rms_deg == 0:
        return true_axes
    scale = np.deg2rad(rms_deg) / np.sqrt(np.mean(np.sum(base_xz**2, axis=1)))
    rotvec = scale * (base_xz[:, :1] * true_axes[:, 0] + base_xz[:, 1:] * true_axes[:, 2])
    axes = true_axes @ Rotation.from_rotvec(rotvec).as_matrix().swapaxes(-1, -2)
    validate_frame(axes)
    return axes


def static_weights(b_local, width, rate, bloch, reference):
    # Evaluate the cross-axis products directly, even at a y response zero.
    return static_derivative(b_local, width, bloch.pump / rate) / reference[:, None]


def check_static_weights(b_local, width, weights):
    x, y, z = b_local.T
    gain = calc_gi(x, y, z, width)
    np.testing.assert_allclose(weights[:, 1], gain, rtol=1e-10, atol=2e-13)
    valid = np.abs(gain) > 1e-8
    args = x[valid], y[valid], z[valid], width[valid]
    legacy = gain[valid, None] * np.stack((calc_alpha_x(*args), calc_alpha_z(*args)), axis=1)
    np.testing.assert_allclose(weights[valid][:, [0, 2]], legacy, rtol=1e-10, atol=2e-13)
    return int(valid.sum())


@dataclass
class InverseModel:
    lead: np.ndarray
    blocks: np.ndarray
    noise_trace: np.ndarray

    def power(self, solver):
        # Same contraction as LCMVSolver.predict_power, with a BLAS multiply.
        projected = (solver.inv_C @ self.lead).reshape(self.lead.shape[0], -1, 3).transpose(1, 0, 2)
        gram = np.einsum("nmi,nmj->nij", self.blocks, projected)
        gram += solver.reg * np.trace(gram, axis1=1, axis2=2)[:, None, None] * np.eye(3)
        inverse = np.linalg.pinv(gram)
        return np.trace(inverse, axis1=1, axis2=2) / self.noise_trace


def inverse_models(global_lead, axes, weights):
    directions = (axes[:, 1], axes[:, 1] * weights[:, 1:2], np.einsum("ma,maj->mj", weights, axes))
    original = LCMVSolver(REG)
    models = {}
    for name, direction in zip(MODELS, directions):
        lead = np.ascontiguousarray(np.einsum("mi,mnij->mnj", direction, global_lead).reshape(len(axes), -1))
        blocks = lead.reshape(len(axes), -1, 3).transpose(1, 0, 2)
        models[name] = InverseModel(lead, blocks, original.prepare_noise_trace(lead))
    return models


def centroid(power, grid):
    if not np.isfinite(power).all():
        raise FloatingPointError("Nonfinite LCMV power")
    selected = power > ETA * power.max()
    weights = power[selected]
    if not weights.size or weights.sum() <= 0:
        raise FloatingPointError("Empty or nonpositive half-maximum support")
    result = weights @ grid[selected] / weights.sum()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite centroid")
    return result


def generate_dynamic(bloch, true_b, neural_peak, true_p0, reference, samples, substeps, warmup_s):
    """Integrate the original nonlinear RHS with the sine evaluated at every RK4 node."""
    b = np.asarray(true_b)
    state = true_p0.copy()
    dt = 1 / (FS * substeps)
    pre = round(warmup_s * FS) * substeps
    steps = pre + (samples - 1) * substeps
    sines = np.sin(2 * np.pi * SOURCE_HZ * (0.5 * np.arange(2 * steps + 1) - pre) * dt)
    result = np.empty((len(b), samples))

    def rhs(p, field):
        # The fixed-mode placeholders are unused in the instantaneous dynamic branch.
        return bloch_rhs_vec(p, field, R2=1.0, q_const=1.0, param_mode="dynamic",
                             rpump_rate=bloch.pump, rhs_param_update_mode="instantaneous", xp=np, **bloch.rates)

    for k in range(steps + 1):
        if k >= pre and (k - pre) % substeps == 0:
            result[:, (k - pre) // substeps] = (state[:, 0] - true_p0[:, 0]) / reference
        if k == steps:
            break
        start, middle, end = b + sines[2*k:2*k+3, None, None] * neural_peak
        k1 = rhs(state, start)
        k2 = rhs(state + 0.5 * dt * k1, middle)
        k3 = rhs(state + 0.5 * dt * k2, middle)
        k4 = rhs(state + dt * k3, end)
        state += dt / 6 * (k1 + 2*k2 + 2*k3 + k4)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite independent Bloch observation")
    return result


def phasor(signal, sample_start=0):
    time = (sample_start + np.arange(signal.shape[-1])) / FS
    phase = 2 * np.pi * SOURCE_HZ * time
    design = np.column_stack((np.cos(phase), np.sin(phase), np.ones(len(time))))
    coeff = np.linalg.lstsq(design, signal.T, rcond=None)[0]
    return coeff[0] - 1j * coeff[1]
