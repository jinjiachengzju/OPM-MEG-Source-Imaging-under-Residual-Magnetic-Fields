"""Run the paired simulation without modifying the manuscript workflow or inputs."""

import csv
import numpy as np
from scipy.signal import butter, sosfiltfilt

from model import (
    DATASET, FIG3D_TABLE, FS, SOURCE_HZ, NOISE_STD_T, REG, MODELS, BlochModel,
    LCMVSolver, analytic_case, analytic_global, build_geometry, centroid, check_static_weights, comsol_case,
    generate_dynamic, inverse_models, paper_grid, phasor, raw_leadfield, static_weights,
    stored_linewidth_audit, tilted_frame, transfer, validate_frame,
)
from summaries import COMSOL_CASE


COMSOL_SUMMARY = DATASET / "data" / "fig5" / (
    "06_COMSOL_theta5deg_LCMV_centroid_M128_K500_LinearTrueGT_AlgebraicSteadyState_"
    "DynamicHWHM_LongFilter12s_Center6s_Noise15fTperSqrtHz_MeanLocalizationError_summary.csv"
)
CASES = ("bres_0_nT", "bres_4_nT", COMSOL_CASE)
GENERATORS = ("matched_static", "dynamic_bloch")
FILTER = butter(4, (1, 40), btype="bandpass", fs=FS, output="sos")


def study_geometry(parameters, smoke):
    array = build_geometry(parameters)
    validate_frame(array.local_axes)
    grid = paper_grid(parameters)
    source_index = int(np.argmin(np.linalg.norm(grid - [0.04, 0.0, 0.04 * np.sqrt(3)], axis=1)))
    np.testing.assert_allclose(grid[source_index], array.source_position_m, atol=1e-15)
    if smoke:
        m_idx = np.unique(np.r_[np.linspace(0, len(array.sensor_ids) - 1, 12, dtype=int), 63])
        n_idx = np.unique(np.r_[np.linspace(0, len(grid) - 1, 63, dtype=int), source_index])
    else:
        m_idx, n_idx = np.arange(len(array.sensor_ids)), np.arange(len(grid))
    return array, grid[n_idx], m_idx, n_idx, int(np.flatnonzero(n_idx == source_index)[0]), source_index


def archived_results():
    with FIG3D_TABLE.open(encoding="utf-8-sig", newline="") as file:
        fig3d = [row for row in csv.DictReader(file) if int(row["M_CHANNELS"]) == 128 and
                 float(row["GZZ_grad_nT_per_m"]) == 10 and float(row["B_res_nT"]) in (0, 4)]
    with COMSOL_SUMMARY.open(encoding="utf-8-sig", newline="") as file:
        [comsol] = list(csv.DictReader(file))
    result = {}
    for row in fig3d:
        case = f"bres_{float(row['B_res_nT']):g}_nT"
        result[case] = {"metric": "RMS", "K": int(row["K_TRIALS"]), **{
            f"{model}_mm": float(row[f"LE_centroid_{legacy}"]) for model, legacy in zip(MODELS, ("ideal", "gain", "true"))
        }}
    result[COMSOL_CASE] = {"metric": "arithmetic_mean", "K": int(comsol["K_TRIALS"]), **{
        f"{model}_mm": float(comsol[f"MEAN_LE_centroid_{legacy}_mm"])
        for model, legacy in zip(MODELS, ("ideal", "gain", "true"))
    }}
    return result, comsol


def center_filter(signal, analysis_samples):
    start = (signal.shape[-1] - analysis_samples) // 2
    return sosfiltfilt(FILTER, signal, axis=-1)[..., start:start + analysis_samples]


def true_global_fields(array):
    local = comsol_case(array).local_field_T
    comsol_global = np.einsum("mai,ma->mi", array.local_axes, local)
    return analytic_global(array.positions_m, 0), analytic_global(array.positions_m, 4), comsol_global


def audit_linewidth(array, case_id, widths, old_comsol):
    if case_id < 2:
        return stored_linewidth_audit(analytic_case(array, 4.0 * case_id, 10.0), len(widths), widths, 1e-6)
    saved = [float(old_comsol[f"DELTA_B_HWHM_EFF_{metric}_nT"]) for metric in ("MIN", "MEAN", "MAX")]
    computed = (1e9 * np.array([widths.min(), widths.mean(), widths.max()])).tolist()
    return {"status": "pass" if np.allclose(saved, computed, rtol=1e-6, atol=0) else "mismatch",
            "reference_min_mean_max_nT": saved, "computed_min_mean_max_nT": computed}


def generator_checks(bloch, array, local, op, settings):
    channels = np.array([0, 63, 127])
    b, peak = local[channels], array.neural_peak_T[channels]
    reference = bloch.signed_reference(op.rate[channels])
    p = op.p[channels]
    step = settings["rk4_substeps"]
    warmup = settings["warmup_s"]
    zero_b = np.zeros((1, 3))
    zero = bloch.operating_points(zero_b)
    zero_ref = bloch.signed_reference(zero.rate)
    zero_weights = static_weights(zero_b, zero.width, zero.rate, bloch, zero_ref)
    np.testing.assert_allclose(zero_weights, [[0., 1., 0.]], atol=2e-13, rtol=1e-12)
    zero_signal = generate_dynamic(bloch, zero_b, zero_b, zero.p, zero_ref, FS // 10, step, warmup)
    no_drive = generate_dynamic(bloch, b, np.zeros_like(b), p, reference, FS // 10, step, warmup)
    drift = max(np.abs(zero_signal).max(), np.abs(no_drive).max())
    if drift > 0.25e-15:
        raise FloatingPointError(f"No-drive baseline drift {drift * 1e15:g} fT exceeds 0.25 fT")

    coarse = generate_dynamic(bloch, b, peak, p, reference, FS // 2, step, warmup)
    fine = generate_dynamic(bloch, b, peak, p, reference, FS // 2, 2*step, warmup)
    fitted = phasor(fine)
    waveform_error = np.linalg.norm(coarse - fine) / np.linalg.norm(fine)
    phasor_error = np.linalg.norm(phasor(coarse) - fitted) / np.linalg.norm(fitted)
    s1_config = {"dynamic_fd_step_polarization": 1e-5, "dynamic_fd_step_T": 1e-12}
    predicted = []
    for i in range(len(channels)):
        a, d, _ = bloch.dynamic_jacobians(p[i], b[i], s1_config, zero_ref[0])
        predicted.append(-1j * (transfer(a, d, [SOURCE_HZ])[0, 0] @ peak[i]) / reference[i])
    s1_error = np.linalg.norm(fitted - predicted) / np.linalg.norm(predicted)
    if max(waveform_error, phasor_error) > 5e-4 or s1_error > 5e-3:
        raise FloatingPointError(f"Bloch step-halving/S1 check failed: {waveform_error:g}, {phasor_error:g}, {s1_error:g}")
    return {"status": "pass", "case": "bres_4_nT", "channel_ids": array.sensor_ids[channels].tolist(),
            "zero_field_weights": zero_weights[0].tolist(), "zero_drive_max_fT": float(drift * 1e15),
            "step_halving_relative_waveform_error": float(waveform_error),
            "step_halving_relative_phasor_error": float(phasor_error),
            "relative_error_vs_s1_dynamic_linearization": float(s1_error),
            "step_halving_tolerance": 5e-4, "s1_comparison_tolerance": 5e-3}


def localize(models, solver, grid, source, identity):
    result = []
    for name, model in models.items():
        row = identity | {"model": name, "status": "ok", "reason": "",
                          "estimated_x_m": None, "estimated_y_m": None, "estimated_z_m": None, "error_mm": None}
        try:
            if solver.inv_C is None:
                raise FloatingPointError("Shared data covariance inversion failed")
            estimated = centroid(model.power(solver), grid)
            row.update(estimated_x_m=float(estimated[0]), estimated_y_m=float(estimated[1]),
                       estimated_z_m=float(estimated[2]), error_mm=float(np.linalg.norm(estimated - source) * 1000))
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            row.update(status="numerical_failure", reason=str(error))
        result.append(row)
    return result


def data_solver(filtered):
    solver = LCMVSolver(REG)
    try:
        solver.fit_cov(filtered)
        if not np.isfinite(solver.inv_C).all():
            solver.inv_C = None
    except np.linalg.LinAlgError:
        solver.inv_C = None
    return solver


def make_noise(seed, case_id, draw_id, trial_id, channels, samples, analysis_samples):
    seed_sequence = np.random.SeedSequence([seed, case_id, draw_id + 1, trial_id, 11])
    raw = np.random.default_rng(seed_sequence).normal(0, NOISE_STD_T, size=(channels, samples))
    return raw, center_filter(raw, analysis_samples)


def check_contraction(model, solver, grid):
    predicted = model.power(solver)
    original = solver.predict_power(model.lead, noise_trace=model.noise_trace)
    np.testing.assert_allclose(predicted, original, rtol=2e-10, atol=0)
    np.testing.assert_allclose(centroid(predicted, grid), centroid(original, grid), atol=1e-12, rtol=0)
    return float(np.max(np.abs(predicted - original) / np.abs(original)))


def run_experiment(settings, params, smoke, output):
    array, grid, m_idx, n_idx, source_idx, original_idx = study_geometry(params, smoke)
    axes = array.local_axes[m_idx]
    lead = raw_leadfield(array.positions_m[m_idx], grid)
    peak = array.neural_peak_T[m_idx]
    moment = params["DIPOLE_MOMENT"] * array.source_direction
    projected = np.einsum("mai,mij,j->ma", axes, lead[:, source_idx], moment)
    np.testing.assert_allclose(projected, peak, rtol=1e-10, atol=1e-26)
    fields = true_global_fields(array)
    bloch = BlochModel(params)
    historical, old_comsol = archived_results()
    samples, analysis_samples = (1000, 500) if smoke else (6000, 3000)
    source_sin = np.sin(2 * np.pi * SOURCE_HZ * np.arange(samples) / FS)
    channel_ids = array.sensor_ids[m_idx]
    clean_dir = output / "clean"
    clean_dir.mkdir()
    diagnostics = {"cases": {}, "calibration_draws": [], "n_channels": len(m_idx), "n_grid_points": len(grid),
                   "source_m": array.source_position_m.tolist(), "source_direction": array.source_direction.tolist(),
                   "source_index_in_paper_grid_zero_based": original_idx, "source_peak_Am": float(params["DIPOLE_MOMENT"]),
                   "sensor_ids": channel_ids.tolist(), "grid_indices_zero_based": n_idx.tolist(),
                   "samples": samples, "analysis_samples": analysis_samples, "noise_std_fT": float(NOISE_STD_T * 1e15)}
    rows = []
    for case_id, (case, b_global) in enumerate(zip(CASES, fields)):
        print(f"S2: {case}, generating shared clean observations", flush=True)
        local = array.project(b_global)
        op = bloch.operating_points(local)
        if not op.converged.all():
            raise FloatingPointError(f"Nonconverged true operating points: {case}")
        if case_id == 1:
            diagnostics["generator_checks"] = generator_checks(bloch, array, local, op, settings)
        audit = audit_linewidth(array, case_id, op.width, old_comsol)
        if audit["status"] != "pass":
            raise FloatingPointError(f"True operating-point linewidth did not reproduce paper data: {case} {audit}")

        rate, width = op.rate[m_idx], op.width[m_idx]
        reference = bloch.signed_reference(rate)
        b_true = local[m_idx]
        # This call only receives true physical parameters, before building inverse models.
        independent = generate_dynamic(bloch, b_true, peak, op.p[m_idx], reference, samples,
                                       settings["rk4_substeps"], settings["warmup_s"])
        weights = static_weights(b_true, width, rate, bloch, reference)
        checked = check_static_weights(b_true, width, weights)
        nominal = inverse_models(lead, axes, weights)
        i = source_idx * 3
        matched = (nominal["full"].lead[:, i:i+3] @ moment)[:, None] * source_sin
        np.testing.assert_allclose(matched, (weights * peak).sum(axis=1)[:, None] * source_sin, rtol=1e-9, atol=1e-25)
        raw_shapes = phasor(independent), phasor(matched)
        relative = np.linalg.norm(raw_shapes[0] - raw_shapes[1]) / np.linalg.norm(raw_shapes[0])
        if not np.isfinite(relative) or relative <= 1e-7:
            raise ValueError(f"Independent and matched clean 10 Hz observations are indistinguishable in {case}")
        # The old simulations add the true local y offset before filtering.
        dc = b_true[:, 1:2]
        clean = {"matched_static": center_filter(matched + dc, analysis_samples),
                 "dynamic_bloch": center_filter(independent + dc, analysis_samples)}
        np.savez_compressed(clean_dir / f"{case}.npz", matched_static_ac_T=matched, dynamic_bloch_ac_T=independent,
                            t_s=np.arange(samples) / FS, static_offset_T=dc[:, 0], sensor_ids=channel_ids,
                            b_true_local_T=b_true, neural_peak_local_T=peak, reference_P_per_T=reference,
                            linewidth_T=width, R2_per_s=rate, true_axes=axes)

        diagnostics["cases"][case] = {
            "converged_channels": int(op.converged.sum()), "fixed_point_iterations": op.iterations,
            "max_steady_state_relative_residual": float(op.relative_residual.max()), "linewidth_audit": audit,
            "legacy_cross_axis_channels_checked": checked,
            "dynamic_vs_matched_10_Hz_relative_complex_array_difference": float(relative),
            "dynamic_vs_matched_10_Hz_array_norm_ratio": float(np.linalg.norm(raw_shapes[0]) / np.linalg.norm(raw_shapes[1])),
            "field_levels": [],
        }

        biased = {}
        if case == COMSOL_CASE:
            for level in settings["field_bias_nT"]:
                if level == 0:
                    continue  # Aliased to the same nominal observations in the summary.
                estimate_local = np.einsum("mai,mi->ma", axes, b_global[m_idx] + [0, 0, level * 1e-9])
                biased[level] = inverse_models(lead, axes, static_weights(estimate_local, width, rate, bloch, reference))
                ratios = abs(level) * 1e-9 / op.width
                diagnostics["cases"][case]["field_levels"].append({"bias_nT": level,
                    "absolute_bias_over_linewidth_min": float(ratios.min()), "absolute_bias_over_linewidth_max": float(ratios.max())})

        print(f"S2: {case}, paired generator trials", flush=True)
        for trial in range(settings["main_trials"]):
            raw_noise, noise = make_noise(settings["seed"], case_id, -1, trial, len(axes), samples, analysis_samples)
            for generator in GENERATORS:
                solver = data_solver(clean[generator] + noise)
                identity = {"case": case, "generator": generator, "calibration": "nominal", "level": 0.0,
                            "draw_id": -1, "trial_id": trial, "noise_id": f"c{case_id}/main/{trial}"}
                if trial == 0 and generator == "dynamic_bloch":
                    np.testing.assert_allclose(clean[generator] + noise,
                        center_filter(independent + dc + raw_noise, analysis_samples), atol=5e-21, rtol=5e-8)
                    np.testing.assert_array_equal(raw_noise, make_noise(settings["seed"], case_id, -1, trial,
                                                                        len(axes), samples, analysis_samples)[0])
                    diagnostics["cases"][case]["original_lcmv_relative_power_errors"] = {
                        name: check_contraction(candidate, solver, grid) for name, candidate in nominal.items()
                    }
                rows.extend(localize(nominal, solver, grid, array.source_position_m, identity))
                if generator == "dynamic_bloch":
                    for level, models in biased.items():
                        rows.extend(localize(models, solver, grid, array.source_position_m,
                                             identity | {"calibration": "field_bias", "level": level}))

        if case != COMSOL_CASE:
            continue
        print("S2: COMSOL orientation draws", flush=True)
        for draw in range(settings["orientation_draws"]):
            rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], case_id, draw, 91]))
            base = rng.normal(size=(len(array.sensor_ids), 2))
            orientation_models = {0.0: nominal}
            for level in settings["orientation_rms_deg"]:
                if level == 0:
                    continue
                estimated = tilted_frame(array.local_axes, base, level)
                tilt_deg = np.rad2deg(np.arccos(np.clip((estimated[:, 1] * array.local_axes[:, 1]).sum(axis=1), -1, 1)))
                actual = float(np.sqrt(np.mean(tilt_deg**2)))
                np.testing.assert_allclose(actual, level, atol=1e-8, rtol=1e-8)
                new_axes = estimated[m_idx]
                estimated_b = np.einsum("mai,mi->ma", new_axes, b_global[m_idx])
                orientation_models[level] = inverse_models(lead, new_axes, static_weights(estimated_b, width, rate, bloch, reference))
                diagnostics["calibration_draws"].append({"draw_id": draw, "requested_rms_deg": level,
                    "full_array_rms_deg": actual, "analyzed_channels_rms_deg": float(np.sqrt(np.mean(tilt_deg[m_idx]**2)))})

            for trial in range(settings["orientation_noise_trials"]):
                _, noise = make_noise(settings["seed"], case_id, draw, trial, len(axes), samples, analysis_samples)
                solver = data_solver(clean["dynamic_bloch"] + noise)
                identity = {"case": case, "generator": "dynamic_bloch", "calibration": "orientation",
                            "draw_id": draw, "trial_id": trial, "noise_id": f"c{case_id}/o{draw}/{trial}"}
                for level, models in orientation_models.items():
                    rows.extend(localize(models, solver, grid, array.source_position_m, identity | {"level": level}))

    diagnostics["failed_localizations"] = sum(row["status"] != "ok" for row in rows)
    return rows, diagnostics, historical
