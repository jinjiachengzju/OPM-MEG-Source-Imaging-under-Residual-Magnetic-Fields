"""Machine-readable diagnostics for the steady-state and small-signal assumptions."""

from collections import defaultdict

import numpy as np

from response import static_increment


def frequency_records(case, sensor_ids, branch, frequencies, response, paper_dc, reference, config):
    frequency_floor = config["response_floor_fraction"] * abs(reference)
    magnitude = np.abs(response)
    dc = response[:, :1, :]
    static_magnitude = np.abs(dc)
    finite = np.isfinite(magnitude) & np.isfinite(static_magnitude)
    magnitude_valid = finite & (static_magnitude >= frequency_floor)
    phase_valid = magnitude_valid & (magnitude >= frequency_floor)
    magnitude_error = np.divide(
        np.abs(magnitude - static_magnitude), static_magnitude,
        out=np.full(magnitude.shape, np.nan), where=magnitude_valid,
    )
    phase_error = np.where(phase_valid, np.angle(response * dc.conj(), deg=True), np.nan)
    relative_complex = np.abs(response - dc) / abs(reference)
    paper_offset = np.abs(response - paper_dc[:, None, :]) / abs(reference)
    paper_dc_offset = np.abs(dc - paper_dc[:, None, :]) / abs(reference)
    output = []
    for ch, sensor_id in enumerate(sensor_ids):
        for k, frequency in enumerate(frequencies):
            for ax, axis in enumerate("xyz"):
                index = ch, k, ax
                h, h_dc = response[index], dc[ch, 0, ax]
                mag_ok, phase_ok = bool(magnitude_valid[index]), bool(phase_valid[index])
                status = "ok"
                if not finite[index]:
                    status = "numerical_failure"
                elif not mag_ok:
                    status = "weak_dc_response"
                elif not phase_ok:
                    status = "weak_dynamic_response"
                output.append({
                    "case": case, "sensor_id": int(sensor_id), "branch": branch, "axis": axis,
                    "frequency_Hz": float(frequency), "status": status,
                    "H_real_P_per_T": float(h.real), "H_imag_P_per_T": float(h.imag),
                    "H_abs_P_per_T": float(magnitude[index]),
                    "H_phase_deg": float(np.angle(h, deg=True)) if finite[index] and magnitude[index] >= frequency_floor else np.nan,
                    "H_dc_P_per_T": float(h_dc.real), "paper_frozen_dc_P_per_T": float(paper_dc[ch, ax]),
                    "H_abs_over_reference": float(magnitude[index] / abs(reference)),
                    "relative_magnitude_error": float(magnitude_error[index]),
                    "phase_difference_deg": float(phase_error[index]),
                    "absolute_complex_error_P_per_T": float(abs(h - h_dc)),
                    "complex_error_over_reference": float(relative_complex[index]),
                    "frozen_dc_complex_error_over_reference": float(paper_offset[index]),
                    "dynamic_vs_frozen_dc_over_reference": float(paper_dc_offset[ch, 0, ax]),
                    "magnitude_valid": mag_ok, "phase_valid": phase_ok,
                    "magnitude_exceeds": bool(mag_ok and magnitude_error[index] > config["magnitude_tolerance_fraction"]),
                    "phase_exceeds": bool(phase_ok and abs(phase_error[index]) > config["phase_tolerance_deg"]),
                    "response_floor_P_per_T": float(frequency_floor),
                })
    return output


def exceedance_runs(frequencies, exceeded):
    runs = []
    start = None
    for f in frequencies:
        if f in exceeded:
            if start is None:
                start = f
            stop = f
        elif start is not None:
            runs.append((start, stop))
            start = None
    if start is not None:
        runs.append((start, stop))
    return runs


def summarize_frequency(records):
    groups = defaultdict(list)
    for row in records:
        if row["frequency_Hz"] > 0:
            groups[row["case"], row["branch"], row["axis"]].append(row)

    summaries = []
    for (case, branch, axis), rows in groups.items():
        frequencies = sorted({row["frequency_Hz"] for row in rows})
        for metric, field in (("magnitude", "relative_magnitude_error"), ("phase", "phase_difference_deg")):
            valid = [row for row in rows if row[f"{metric}_valid"]]
            peak = max(valid, key=lambda row: abs(row[field]), default=None)
            exceeded = {row["frequency_Hz"] for row in valid if row[f"{metric}_exceeds"]}
            runs = exceedance_runs(frequencies, exceeded)
            summaries.append({
                "case": case, "branch": branch, "axis": axis, "metric": metric,
                "metric_unit": "fraction" if metric == "magnitude" else "deg",
                "status": "threshold_exceeded" if runs else (
                    "no_exceedance_in_valid_tested_points" if valid else "no_valid_metric"
                ),
                "frequency_min_Hz": frequencies[0], "frequency_max_Hz": frequencies[-1],
                "channel_frequency_points": len(rows), "valid_points": len(valid),
                "numerical_failure_points": sum(r["status"] == "numerical_failure" for r in rows),
                "max_abs_error": abs(peak[field]) if peak else None,
                "max_error_at_Hz": peak["frequency_Hz"] if peak else None,
                "max_error_sensor_id": peak["sensor_id"] if peak else None,
                "first_exceedance_Hz": runs[0][0] if runs else None,
                "sampled_exceedance_intervals_Hz": " | ".join(f"{a:g}..{b:g}" for a, b in runs),
            })
    return summaries


def linearity_records(case, sensor_ids, b, points, peak_fields, dc, model, reference, config, multipliers):
    phases = np.sin(2 * np.pi * np.arange(config["phase_samples"]) / config["phase_samples"])
    output = []
    for i, sensor_id in enumerate(sensor_ids):
        peak = peak_fields[i]
        rho = np.linalg.norm(peak) / points.width[i]
        for multiplier in multipliers:
            residual_rms = residual_peak = nonlinear_rms = relative = np.nan
            status = "numerical_failure"
            if points.converged[i]:
                drive = multiplier * phases[:, None] * peak
                nonlinear = static_increment(b[i], drive, points.width[i], model.pump / points.rate[i])
                residual = nonlinear - drive @ dc[i]
                residual_rms = np.sqrt(np.mean(residual**2))
                residual_peak = np.max(np.abs(residual))
                nonlinear_rms = np.sqrt(np.mean(nonlinear**2))
                if np.isfinite(nonlinear_rms) and np.isfinite(residual_rms):
                    if nonlinear_rms >= config["polarization_floor"]:
                        relative = residual_rms / nonlinear_rms
                        status = "ok"
                    else:
                        status = "weak_nonlinear_response"
            output.append({
                "case": case, "sensor_id": int(sensor_id), "branch": "frozen",
                "perturbation_direction": "original_dipole_local_vector",
                "stress_multiplier": float(multiplier), "is_pressure_test": bool(multiplier > 1),
                "rho_original": float(rho), "rho_tested": float(multiplier * rho),
                "status": status, "relative_rms_valid": bool(np.isfinite(relative)),
                "relative_rms_residual": float(relative), "nonlinear_ac_rms_P": float(nonlinear_rms),
                "rms_residual_P": float(residual_rms), "peak_residual_P": float(residual_peak),
                "rms_residual_fT_equivalent": float(residual_rms / abs(reference) * 1e15),
                "peak_residual_fT_equivalent": float(residual_peak / abs(reference) * 1e15),
                "exceeds_relative_rms_threshold": bool(np.isfinite(relative) and relative > config["linearity_tolerance_fraction"]),
                "nonlinear_rms_floor_P": config["polarization_floor"],
            })
    return output


def summarize_linearity(records):
    cases, channels = defaultdict(list), defaultdict(list)
    for row in records:
        channels[row["case"], row["sensor_id"]].append(row)
        if row["stress_multiplier"] == 1.0:
            cases[row["case"]].append(row)

    summaries = []
    for case, rows in cases.items():
        rho = [row["rho_original"] for row in rows if row["status"] != "numerical_failure"]
        valid = [row for row in rows if row["relative_rms_valid"]]
        peak = max(valid, key=lambda row: row["relative_rms_residual"], default=None)
        finite = [row for row in rows if row["status"] != "numerical_failure"]
        summaries.append({
            "case": case, "channels": len(rows), "relative_rms_valid_at_s1": len(valid),
            "numerical_failures_at_s1": len(rows) - len(finite),
            "rho_median": float(np.median(rho)) if rho else None,
            "rho_p95": float(np.percentile(rho, 95)) if rho else None,
            "rho_max": max(rho, default=None),
            "max_relative_rms_at_s1": peak["relative_rms_residual"] if peak else None,
            "max_relative_rms_sensor_id": peak["sensor_id"] if peak else None,
            "max_rms_residual_P_at_s1": max((row["rms_residual_P"] for row in finite), default=None),
            "max_peak_residual_P_at_s1": max((row["peak_residual_P"] for row in finite), default=None),
            "exceeding_channels_at_s1": sum(row["exceeds_relative_rms_threshold"] for row in rows),
        })

    limits = []
    for (case, sensor_id), rows in channels.items():
        valid = [row for row in rows if row["relative_rms_valid"]]
        first = next((row for row in valid if row["exceeds_relative_rms_threshold"]), None)
        last_pass = next((row for row in reversed(valid) if not row["exceeds_relative_rms_threshold"]
                          and (first is None or row["stress_multiplier"] < first["stress_multiplier"])), None)
        status = (
            "sampled_bracket" if first and last_pass else "first_valid_sample_exceeded"
        ) if first else ("no_exceedance_in_valid_tested_points" if valid else "no_valid_metric")
        lower = last_pass["stress_multiplier"] if last_pass else None
        upper = first["stress_multiplier"] if first else None
        gap = first and last_pass and any(lower < row["stress_multiplier"] < upper for row in rows)
        limits.append({
            "case": case, "sensor_id": sensor_id, "status": status, "tested_samples": len(rows),
            "valid_samples": len(valid), "masked_samples_between_bracket_points": bool(gap),
            "last_passing_multiplier": lower, "first_exceeding_multiplier": upper,
            "last_passing_rho": last_pass["rho_tested"] if last_pass else None,
            "first_exceeding_rho": first["rho_tested"] if first else None,
            "max_tested_multiplier": rows[-1]["stress_multiplier"],
            "max_tested_rho": rows[-1]["rho_tested"],
        })
    return summaries, limits
