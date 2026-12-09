"""S1 Bloch operating points, linear response, and static Taylor residuals."""

from dataclasses import dataclass
import sys

import numpy as np

from inputs import DATASET

# Import only the original side-effect-free Bloch RHS and coefficient helpers.
sys.dont_write_bytecode = True
sys.path.insert(0, str(DATASET))
try:
    from src.forward_model.bloch_ground_truth import bloch_rhs, calc_dynamic_q_rtotal_vec
    from src.forward_model.physics_matrix import calc_alpha_x, calc_alpha_z, calc_gi
finally:
    sys.path.pop(0)


PUMP_AXIS = np.array([0.0, 0.0, 1.0])


@dataclass
class OperatingPoints:
    p: np.ndarray
    q: np.ndarray
    rate: np.ndarray
    rse: np.ndarray
    width: np.ndarray
    residual: np.ndarray
    relative_residual: np.ndarray
    converged: np.ndarray
    iterations: int


class BlochModel:
    def __init__(self, params):
        self.params = params
        self.gamma = params["BLOCH_GAMMA_RAD_PER_T"]
        self.pump = params["BLOCH_RPUMP_RATE"]
        self.rates = {
            "gamma_rad_per_T": self.gamma,
            "tse": params["BLOCH_TSE"],
            "t2_allbut_rse": params["BLOCH_T2_ALLBUT_RSE"],
            "nuclear_spin": params["BLOCH_NUCLEAR_SPIN"],
            "pump_axis": PUMP_AXIS,
        }

    def operating_points(self, b):
        # Same damped fixed point as fig3d.py. The static equation cancels q(P).
        p = np.tile(self.params["BLOCH_P0_TARGET"] * PUMP_AXIS, (len(b), 1))
        damping = self.params["ALGEBRAIC_SOLVER_DAMPING"]
        atol, rtol = (self.params[f"ALGEBRAIC_SOLVER_{name}"] for name in ("ATOL", "RTOL"))
        cross = self.gamma * cross_with_field(b)
        pump = np.broadcast_to(self.pump * PUMP_AXIS, p.shape)
        for iteration in range(1, self.params["ALGEBRAIC_SOLVER_MAX_ITER"] + 1):
            _, rate, _, _ = calc_dynamic_q_rtotal_vec(p, b, **self.rates, xp=np)
            candidate = np.linalg.solve(rate[:, None, None] * np.eye(3) - cross, pump[..., None])[..., 0]
            updated = (1.0 - damping) * p + damping * candidate
            step = np.linalg.norm(updated - p, axis=1)
            scale = np.maximum(np.linalg.norm(updated, axis=1), np.linalg.norm(p, axis=1))
            small_step = step <= atol + rtol * scale
            p = updated
            if small_step.all():
                break

        q, rate, rse, _ = calc_dynamic_q_rtotal_vec(p, b, **self.rates, xp=np)
        numerator = self.gamma * np.cross(p, b) - rate[:, None] * p + pump
        residual = np.linalg.norm(numerator, axis=1)
        relative = residual / (self.pump + rate * np.linalg.norm(p, axis=1))
        valid = (
            small_step & np.isfinite(relative) & np.isfinite(q) & (q > 0)
            & np.isfinite(rate) & (rate > 0)
            & (relative < self.params["ALGEBRAIC_RESIDUAL_THRESHOLD"])
        )
        return OperatingPoints(p, q, rate, rse, rate / self.gamma, residual / q, relative, valid, iteration)

    def frozen_jacobians(self, b, points):
        a = (self.gamma * cross_with_field(b) - points.rate[:, None, None] * np.eye(3))
        # Use the exact equilibrium of the frozen system. The damped iterate is
        # accurate to the source solver's tolerance, but need not solve this linear system exactly.
        pump = np.broadcast_to(self.pump * PUMP_AXIS, points.p.shape)
        p_frozen = np.full_like(points.p, np.nan)
        valid = points.converged
        p_frozen[valid] = np.linalg.solve(-a[valid], pump[valid, :, None])[..., 0]
        d = self.gamma * np.cross(p_frozen[:, None, :], np.eye(3)).swapaxes(1, 2)
        return a / points.q[:, None, None], d / points.q[:, None, None]

    def dynamic_rhs(self, p, b):
        return bloch_rhs(p, b, R2=1.0, q_const=1.0, param_mode="dynamic", rpump_rate=self.pump, **self.rates)

    def dynamic_jacobians(self, p, b, config, common_reference):
        axes = np.eye(3)

        def derivatives(factor):
            h_p = config["dynamic_fd_step_polarization"] * factor
            h_b = config["dynamic_fd_step_T"] * factor
            a = np.column_stack([
                (self.dynamic_rhs(p + h_p * e, b) - self.dynamic_rhs(p - h_p * e, b)) / (2 * h_p)
                for e in axes
            ])
            d = np.column_stack([
                (self.dynamic_rhs(p, b + h_b * e) - self.dynamic_rhs(p, b - h_b * e)) / (2 * h_b)
                for e in axes
            ])
            return a, d

        a_coarse, d_coarse = derivatives(1.0)
        a, d = derivatives(0.5)
        error_a = np.linalg.norm(a - a_coarse) / np.linalg.norm(a)
        error_d = np.linalg.norm(d - d_coarse) / np.linalg.norm(d)
        dc_error = (
            np.linalg.norm(np.linalg.solve(-a, d)[0] - np.linalg.solve(-a_coarse, d_coarse)[0])
            / abs(common_reference)
        )
        return a[None, :, :], d[None, :, :], {
            "fd_relative_A_change": float(error_a),
            "fd_relative_D_change": float(error_d),
            "fd_scaled_dc_change": float(dc_error),
            "fd_step_polarization_used": config["dynamic_fd_step_polarization"] / 2,
            "fd_step_T_used": config["dynamic_fd_step_T"] / 2,
        }

    def signed_reference(self, rate):
        # Hypothetical B=0 at the specified rate and pump. The reference is negative.
        return -self.gamma * self.pump / rate**2

    def time_domain_check(self, p, b, frequency, axis, amplitude_T, reference):
        from scipy.integrate import solve_ivp

        omega = 2 * np.pi * frequency
        direction = np.eye(3)[axis] * amplitude_T
        # A cosine input of amplitude a yields a Re(H exp(i omega t)). Fit the offset too.
        cycles_discarded, cycles_fitted, samples_per_cycle = 2, 3, 64
        start, stop = cycles_discarded / frequency, (cycles_discarded + cycles_fitted) / frequency
        times = np.linspace(start, stop, cycles_fitted * samples_per_cycle, endpoint=False)
        rtol, atol = 1e-9, 1e-12
        max_step = 1 / (32 * frequency)
        sol = solve_ivp(
            lambda t, state: self.dynamic_rhs(state, b + direction * np.cos(omega * t)),
            (0.0, stop), p, method="DOP853", t_eval=times, rtol=rtol, atol=atol, max_step=max_step,
        )
        if not sol.success or len(sol.t) != len(times):
            raise RuntimeError(f"S1 sinusoidal check at {frequency:g} Hz: {sol.message}")
        fit = np.column_stack([np.cos(omega * times), np.sin(omega * times), np.ones_like(times)])
        cosine, sine, _ = np.linalg.lstsq(fit, sol.y[0] - p[0], rcond=None)[0]
        measured = complex(cosine, -sine) / amplitude_T
        relative = abs(measured - reference) / abs(reference)
        return {
            "status": "pass" if relative <= 0.005 else "mismatch",
            "frequency_Hz": float(frequency), "axis": "xyz"[axis], "drive_peak_T": float(amplitude_T),
            "method": "DOP853", "rtol": rtol, "atol": atol, "max_step_s": max_step,
            "discarded_cycles": cycles_discarded, "fitted_cycles": cycles_fitted,
            "fit_start_s": start, "fit_stop_s": stop, "fit_samples": len(times), "nfev": sol.nfev,
            "fit_real_P_per_T": measured.real, "fit_imag_P_per_T": measured.imag,
            "reference_real_P_per_T": float(reference.real), "reference_imag_P_per_T": float(reference.imag),
            "phase_difference_deg": float(np.angle(measured / reference, deg=True)),
            "relative_complex_error": float(relative), "relative_complex_error_tolerance": 0.005,
        }


def cross_with_field(b):
    matrix = np.cross(np.eye(3), b[:, None, :])
    return matrix.swapaxes(1, 2)


def transfer(a, d, frequencies):
    # Shape is (channel, frequency, output state, input axis). Read out P_x.
    omega = 2 * np.pi * np.asarray(frequencies)
    lhs = 1j * omega[None, :, None, None] * np.eye(3) - a[:, None, :, :]
    return np.linalg.solve(lhs, d[:, None, :, :])[:, :, 0, :]


def static_derivative(b, width, amplitude):
    x, y, z = b.T
    denominator = width**2 + np.sum(b**2, axis=1)
    numerator = x * z - width * y
    d_numerator = np.column_stack([z, -width, x])
    return amplitude[:, None] * (
        d_numerator * denominator[:, None] - 2 * b * numerator[:, None]
    ) / denominator[:, None]**2


def static_px(b, width, amplitude):
    x, y, z = np.moveaxis(b, -1, 0)
    return amplitude * (x * z - width * y) / (width**2 + x**2 + y**2 + z**2)


def static_increment(b, drive, width, amplitude):
    """Exact difference of the two Eq. (2) fractions, evaluated without subtracting baselines."""
    x, y, z = b
    dx, dy, dz = np.moveaxis(drive, -1, 0)
    numerator = x * z - width * y
    denominator = width**2 + b @ b
    d_numerator = x * dz + z * dx + dx * dz - width * dy
    d_denominator = 2 * (drive @ b) + np.sum(drive**2, axis=-1)
    return amplitude * (d_numerator * denominator - numerator * d_denominator) / (
        denominator * (width**2 + np.sum((b + drive) ** 2, axis=-1))
    )


def frozen_dc_checks(b, widths, amplitude, dc, same_rate_reference):
    analytical = static_derivative(b, widths, amplitude)
    numerical = np.empty_like(analytical)
    h = widths * 1e-4
    for axis, direction in enumerate(np.eye(3)):
        offset = h[:, None] * direction
        numerical[:, axis] = (
            static_px(b + offset, widths, amplitude) - static_px(b - offset, widths, amplitude)
        ) / (2 * h)
    reference = np.abs(same_rate_reference[:, None])
    analytic_error = np.max(np.abs(analytical - dc) / reference, axis=1)
    finite_diff_error = np.max(np.abs(numerical - dc) / reference, axis=1)

    # Compare original coefficient routines only where the denominator of alpha is regular.
    x, y, z = b.T
    gain = np.asarray(calc_gi(x, y, z, widths))
    valid = np.isfinite(gain) & (np.abs(gain) > 1e-8)
    repo = np.full_like(analytical, np.nan)
    repo[:, 1] = gain
    inputs = (x[valid], y[valid], z[valid], widths[valid])
    repo[valid, 0] = gain[valid] * calc_alpha_x(*inputs)
    repo[valid, 2] = gain[valid] * calc_alpha_z(*inputs)
    normalized_dc = dc / same_rate_reference[:, None]
    errors = np.abs(repo - normalized_dc)
    return analytical, {
        "analytic_max_scaled_error": float(analytic_error.max()),
        "finite_difference_max_scaled_error": float(finite_diff_error.max()),
        "max_original_weight_error": float(np.nanmax(errors)),
        "original_alpha_channels_tested": int(valid.sum()),
        "original_alpha_channels_masked": int((~valid).sum()),
    }
