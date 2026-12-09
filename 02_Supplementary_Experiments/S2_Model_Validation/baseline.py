"""Small paper-geometry diagnostic runs using only the matched static generator."""

import ast
from collections import defaultdict
import csv
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from experiment import (
    CASES, COMSOL_SUMMARY, archived_results, audit_linewidth, center_filter,
    check_contraction, data_solver, make_noise, study_geometry, true_global_fields,
)
from model import (
    DATASET, FIG3D, FIG3D_TABLE, FS, SOURCE_HZ, ETA, MODELS, BlochModel,
    centroid, check_static_weights, inverse_models, raw_leadfield, static_weights,
)
from src.forward_model.mismatch_builder import build_L_gain, build_L_ideal, build_L_true
from src.forward_model.physics_matrix import calc_gi, calc_alpha_x, calc_alpha_z


COMSOL_TRIALS = COMSOL_SUMMARY.with_name(COMSOL_SUMMARY.name.replace("_summary.csv", "_trials.csv"))


@dataclass
class Profile:
    name: str
    channels: np.ndarray
    sources: np.ndarray
    samples: int = 6000
    analysis_samples: int = 3000


def legacy_geometry(script, array, grid, parameters, lead):
    """Execute only the three original pure geometry functions, on NumPy."""
    names = {"generate_fixed_fibonacci_hemisphere_sensors", "generate_hemisphere_grid", "compute_analytical_L_biot_savart"}
    parsed = ast.parse(script.read_text(encoding="utf-8-sig"))
    selected = [f for f in parsed.body if isinstance(f, ast.FunctionDef) and f.name in names]
    if {f.name for f in selected} != names:
        raise ValueError(f"Missing original geometry functions in {script}")
    ns = {"np": np, "xp": np}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(script), "exec"), ns)
    channels = len(array.sensor_ids)
    old_grid = ns["generate_hemisphere_grid"](parameters["R_HEAD"], parameters["GRID_SPACING"])
    sensors, ex, ey, ez, *_ = ns["generate_fixed_fibonacci_hemisphere_sensors"](channels, parameters["R_SENSORS"])
    old_axes = np.stack((ex, ey, ez), axis=1)
    np.testing.assert_array_equal(grid, old_grid)
    np.testing.assert_allclose(array.positions_m, sensors, rtol=0, atol=1e-15)
    np.testing.assert_allclose(array.local_axes, old_axes, rtol=0, atol=1e-14)
    expected = ns["compute_analytical_L_biot_savart"](old_grid, sensors, ex, ey, ez, channels, len(grid))
    actual = np.einsum("mai,mnij->amnj", array.local_axes, lead).reshape(3, channels, -1)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-17)
    return expected, {"grid_exact": True, "max_position_difference_m": float(np.max(np.abs(array.positions_m-sensors))),
                      "max_axis_difference": float(np.max(np.abs(array.local_axes-old_axes))),
                      "max_raw_lead_difference_T_per_Am": float(np.max(np.abs(actual-expected)))}


def audit_legacy_weights(models, b, width, expected):
    x, y, z = b.T
    gain = calc_gi(x, y, z, width)
    old = {
        "ideal": build_L_ideal(expected[1]),
        "gain": build_L_gain(np.diag(gain), expected[1]),
        "full": build_L_true(*expected, np.diag(gain), np.diag(gain * calc_alpha_x(x, y, z, width)),
                             np.diag(gain * calc_alpha_z(x, y, z, width))),
    }
    for name in MODELS:
        np.testing.assert_allclose(models[name].lead, old[name], rtol=2e-12, atol=1e-17)
    return old["full"], {name: float(np.max(np.abs(models[name].lead-old[name]))) for name in MODELS}


def records_for_trial(models, solver, grid, true_index, identity):
    source = grid[true_index]
    items, maps = [], {}
    for name, model in models.items():
        row = identity | {"model": name, "status": "ok", "reason": "",
                          "centroid_error_mm": None, "peak_error_mm": None,
                          "centroid_x_m": None, "centroid_y_m": None, "centroid_z_m": None,
                          "peak_x_m": None, "peak_y_m": None, "peak_z_m": None,
                          "half_max_count": None, "half_max_fraction": None, "source_to_max_power": None}
        try:
            if solver.inv_C is None:
                raise FloatingPointError("Shared covariance inversion failed")
            power = model.power(solver)
            center = centroid(power, grid)
            peak_index = int(np.argmax(power))
            peak = grid[peak_index]
            half_count = int(np.count_nonzero(power > ETA * power[peak_index]))
            row.update({f"centroid_{axis}_m": value for axis, value in zip("xyz", center.tolist())})
            row.update({f"peak_{axis}_m": value for axis, value in zip("xyz", peak.tolist())})
            row.update(centroid_error_mm=float(1000*np.linalg.norm(center-source)),
                       peak_error_mm=float(1000*np.linalg.norm(peak-source)), half_max_count=half_count,
                       half_max_fraction=half_count/len(grid), source_to_max_power=float(power[true_index]/power[peak_index]))
            maps[name] = power
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            row.update(status="numerical_failure", reason=str(error))
        items.append(row)
    return items, maps


def snr_records(signal, noise, ids, identity):
    signal_fT2 = np.mean((signal * 1e15)**2, axis=1)
    noise_fT2 = np.mean((noise * 1e15)**2, axis=1)
    with np.errstate(divide="ignore"):
        cnr = 10 * np.log10(signal_fT2 / noise_fT2)
    channels = [identity | {"sensor_id": int(sensor), "signal_rms_fT": float(np.sqrt(signal_fT2[i])),
                            "noise_rms_fT": float(np.sqrt(noise_fT2[i])), "snr_dB": float(cnr[i])}
                for i, sensor in enumerate(ids)]
    seconds = signal.shape[1] / FS
    array = identity | {"array_signal_energy_fT2_s": float(signal_fT2.sum()*seconds),
                        "array_noise_energy_fT2_s": float(noise_fT2.sum()*seconds),
                        "array_signal_rms_fT": float(np.sqrt(signal_fT2.mean())),
                        "array_snr_dB": float(10*np.log10(signal_fT2.sum()/noise_fT2.sum()))}
    return channels, array


def summarize_diagnostics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"], row["variant"], row["model"]].append(row)
    output = []
    for (case, variant, model), trials in groups.items():
        successful = [r for r in trials if r["status"] == "ok"]
        errors = np.asarray([r["centroid_error_mm"] for r in successful])
        peaks = np.asarray([r["peak_error_mm"] for r in successful])
        output.append({"case": case, "variant": variant, "model": model, "n_trials": len(trials),
                       "n_valid": len(successful), "n_failed": len(trials)-len(successful),
                       "mean_centroid_error_mm": float(errors.mean()) if errors.size else None,
                       "rms_centroid_error_mm": float(np.sqrt((errors**2).mean())) if errors.size else None,
                       "max_centroid_error_mm": float(errors.max()) if errors.size else None,
                       "mean_peak_error_mm": float(peaks.mean()) if peaks.size else None,
                       "rms_peak_error_mm": float(np.sqrt((peaks**2).mean())) if peaks.size else None,
                       "mean_half_max_count": float(np.mean([r["half_max_count"] for r in successful])) if errors.size else None,
                       "mean_half_max_fraction": float(np.mean([r["half_max_fraction"] for r in successful])) if errors.size else None,
                       "mean_source_to_max_power": float(np.mean([r["source_to_max_power"] for r in successful])) if errors.size else None})
    return output


def compare_archived(rows, archived, seed):
    """Operational 95% checks, using archived raw distributions when available."""
    with COMSOL_TRIALS.open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    with FIG3D_TABLE.open(encoding="utf-8-sig", newline="") as stream:
        fig3 = {f"bres_{float(row['B_res_nT']):g}_nT": row for row in csv.DictReader(stream)
                if int(row["M_CHANNELS"]) == 128 and float(row["GZZ_grad_nT_per_m"]) == 10}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 471]))
    output = []
    for case in CASES:
        archive = archived[case]
        for name, old_name in zip(MODELS, ("ideal", "gain", "true")):
            errors = np.asarray([r["centroid_error_mm"] for r in rows if r["case"] == case and
                                 r["variant"] == "baseline" and r["model"] == name and r["status"] == "ok"])
            n = len(errors)
            planned = sum(r["case"] == case and r["variant"] == "baseline" and r["model"] == name for r in rows)
            reference = archive[f"{name}_mm"]
            if n < 2:
                estimate = lower = upper = None
                method = "too_few_valid_trials"
            elif case == CASES[2]:
                stored = np.array([float(r[f"LE_centroid_{old_name}_mm"]) for r in history])
                np.testing.assert_allclose(stored.mean(), reference, rtol=1e-12)
                np.testing.assert_equal(len(stored), archive["K"])
                stats = rng.choice(stored, size=(20000, n), replace=True).mean(axis=1)
                lower, upper = np.quantile(stats, [0.025, 0.975]).tolist()
                estimate = float(errors.mean())
                method = "archived_trial_resampling_95pct_predictive_range"
            else:
                # Fig. 3 has no per-trial archive. Approximate the RMS comparison
                # on the mean squared-error scale using the current 10-trial spread.
                squared = errors**2
                radius = student_t.ppf(0.975, n-1)*squared.std(ddof=1)*np.sqrt(1/n + 1/archive["K"])
                lower, upper = np.sqrt(np.maximum(0, [reference**2-radius, reference**2+radius])).tolist()
                estimate = float(np.sqrt(squared.mean()))
                method = "approximate_t_range_on_mean_squared_scale"
            output.append({"case": case, "model": name, "metric": archive["metric"], "archive_trials": archive["K"],
                           "archive_value_mm": reference, "archive_fig3_trial_sd_mm": float(fig3[case][f"STD_centroid_{old_name}"]) if case in fig3 else None,
                           "current_trials": n, "current_value_mm": estimate,
                           "difference_mm": estimate-reference if estimate is not None else None,
                           "reference_lower_mm": lower, "reference_upper_mm": upper, "comparison_method": method,
                           "within_expected_range": bool(n == planned and estimate is not None and lower <= estimate <= upper)})
    return output


def run_diagnostics(settings, parameters, ablation, output):
    array, grid, m_idx, n_idx, source_index, _ = study_geometry(parameters, False)
    profiles = [Profile("baseline", m_idx, n_idx)]
    if ablation:
        _, _, small_m, small_n, _, _ = study_geometry(parameters, True)
        profiles.extend((Profile("grid_only", m_idx, small_n), Profile("channels_only", small_m, n_idx),
                         Profile("duration_only", m_idx, n_idx, 1000, 500)))
    lead = raw_leadfield(array.positions_m, grid)
    expected, original3 = legacy_geometry(FIG3D, array, grid, parameters, lead)
    _, original5 = legacy_geometry(DATASET/"scripts"/"fig5def.py", array, grid, parameters, lead)
    fields = true_global_fields(array)
    historical, old_comsol = archived_results()
    bloch = BlochModel(parameters)
    moment = parameters["DIPOLE_MOMENT"]*array.source_direction
    wave = np.sin(2*np.pi*SOURCE_HZ*np.arange(6000)/FS)
    all_rows, all_channels, all_arrays = [], [], []
    diag = {"cases": {}, "legacy_geometry": {"fig3d": original3, "fig5def": original5},
            "original_grid_points": len(grid), "original_channels": len(m_idx),
            "source_index_zero_based": source_index, "source_m": grid[source_index].tolist(),
            "source_direction": array.source_direction.tolist(), "source_peak_Am": parameters["DIPOLE_MOMENT"],
            "noise_seed_sequence": "Existing S2 SeedSequence; ablations subset/crop each baseline noise record",
            "profiles": {p.name: {"channels": len(p.channels), "grid_points": len(p.sources), "samples": p.samples,
                                  "analysis_samples": p.analysis_samples} for p in profiles}}
    saved_maps = {"grid_m": grid, "source_m": grid[source_index]}
    for case_id in ([1] if ablation else range(len(CASES))):
        case = CASES[case_id]
        print(f"S2 static diagnostic: {case}", flush=True)
        local = array.project(fields[case_id])
        op = bloch.operating_points(local)
        width_audit = audit_linewidth(array, case_id, op.width, old_comsol)
        if not op.converged.all() or width_audit["status"] != "pass":
            raise FloatingPointError(f"Operating-point/linewidth audit failed in {case}: {width_audit}")
        weights = static_weights(local, op.width, op.rate, bloch, bloch.signed_reference(op.rate))
        checked = check_static_weights(local, op.width, weights)
        full_models = inverse_models(lead, array.local_axes, weights)
        old_full, weighted_audit = audit_legacy_weights(full_models, local, op.width, expected)
        columns = slice(3*source_index, 3*(source_index+1))
        true_peak = full_models["full"].lead[:, columns] @ moment
        old_peak = old_full[:, columns] @ moment
        np.testing.assert_allclose(true_peak, old_peak, rtol=1e-9, atol=1e-25)
        np.testing.assert_allclose(true_peak, np.sum(weights*array.neural_peak_T, axis=1), rtol=1e-9, atol=1e-25)
        raw_signal = true_peak[:, None]*wave + local[:, 1:2]
        diag["cases"][case] = {"linewidth": width_audit, "max_fixed_point_residual": float(op.relative_residual.max()),
                               "n_legacy_cross_axis_weights_checked": checked, "max_weighted_lead_differences": weighted_audit,
                               "max_legacy_signal_peak_difference_T": float(np.max(np.abs(true_peak-old_peak)))}
        prepared = []
        for profile in profiles:
            start = (6000-profile.samples)//2
            select = profile.channels
            times = slice(start, start+profile.samples)
            p_grid = grid[profile.sources]
            true_index = int(np.flatnonzero(profile.sources == source_index)[0])
            models = full_models if profile.name in ("baseline", "duration_only") else inverse_models(
                lead[select][:, profile.sources], array.local_axes[select], weights[select])
            s = center_filter(raw_signal[select, times], profile.analysis_samples)
            prepared.append((profile, times, p_grid, true_index, models, s))

        for trial in range(settings["main_trials"]):
            raw_noise, full_noise = make_noise(settings["seed"], case_id, -1, trial, len(m_idx), 6000, 3000)
            for profile, times, p_grid, source, models, signal in prepared:
                select = profile.channels
                noise = (center_filter(raw_noise[select, times], profile.analysis_samples)
                         if profile.name == "duration_only" else full_noise[select])
                solver = data_solver(signal + noise)
                meta = {"case": case, "variant": profile.name, "generator": "matched_static", "trial_id": trial,
                        "noise_id": f"c{case_id}/main/{trial}"}
                if trial == 0 and profile.name == "baseline":
                    direct = center_filter(raw_signal + raw_noise, profile.analysis_samples)
                    np.testing.assert_allclose(direct, signal+noise, atol=5e-21, rtol=5e-8)
                    diag["cases"][case]["max_filter_linearity_error_T"] = float(np.max(np.abs(direct-signal-noise)))
                    diag["cases"][case]["max_power_relative_difference_vs_original"] = {
                        name: check_contraction(model, solver, p_grid) for name, model in models.items()}
                rows, maps = records_for_trial(models, solver, p_grid, source, meta)
                all_rows.extend(rows)
                channels, stats = snr_records(signal, noise, array.sensor_ids[select], meta)
                all_channels.extend(channels)
                all_arrays.append(stats)
                if trial == 0 and profile.name == "baseline" and len(maps) == 3:
                    for row in rows:
                        name = row["model"]
                        saved_maps[f"{case}_{name}_power"] = maps[name]
                        saved_maps[f"{case}_{name}_centroid_m"] = np.array([row[f"centroid_{a}_m"] for a in "xyz"])
                        saved_maps[f"{case}_{name}_peak_m"] = np.array([row[f"peak_{a}_m"] for a in "xyz"])

    np.savez_compressed(output/"representative_power_trial_0.npz", **saved_maps)
    diag["failed_localizations"] = sum(r["status"] != "ok" for r in all_rows)
    comparison = [] if ablation else compare_archived(all_rows, historical, settings["seed"])
    if comparison:
        diag["baseline_pilot_gate_pass"] = all(r["within_expected_range"] for r in comparison)
    tables = {"trial_results": all_rows, "model_summary": summarize_diagnostics(all_rows),
              "channel_snr": all_channels, "array_snr_energy": all_arrays}
    if comparison:
        tables["historical_comparison"] = comparison
    return tables, diag, historical
