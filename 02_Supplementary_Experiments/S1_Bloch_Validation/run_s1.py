"""Run the S1 checks, a server analysis, or plot a completed run."""

import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys

# Set this before importing the manuscript modules, including transitively.
sys.dont_write_bytecode = True

import numpy as np

from analysis import frequency_records, linearity_records, summarize_frequency, summarize_linearity
from inputs import (
    COMSOL, DATASET, FIG3D, FIG3D_TABLE, ROOT, analytic_case, build_geometry,
    comsol_case, paper_parameters, stored_linewidth_audit,
)
from response import BlochModel, frozen_dc_checks, static_increment, static_px, transfer


def read_config(path, with_comsol):
    defaults = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    override = json.loads(path.read_text(encoding="utf-8"))
    unknown = override.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown S1 settings: {sorted(unknown)}")
    config = defaults | override
    if with_comsol:
        config["include_comsol"] = True
    _validate_config(config)
    return config


def _validate_config(config):
    for name, minimum in (("frequency_points", 3), ("phase_samples", 16)):
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    for name in ("include_comsol", "time_domain_check"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be true or false")
    for name in ("b_res_nT", "stress_multipliers"):
        values = config[name]
        if not isinstance(values, list) or not values or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite values")
        if values != sorted(set(values)) or values[0] < 0:
            raise ValueError(f"{name} must contain strictly increasing, nonnegative values")
    if config["stress_multipliers"][0] != 1:
        raise ValueError("stress_multipliers must start at the original neural amplitude (1)")
    for name in set(config) - {
        "frequency_points", "phase_samples", "include_comsol", "time_domain_check",
        "b_res_nT", "stress_multipliers", "gradient_nT_per_m",
    }:
        if not np.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not np.isfinite(config["gradient_nT_per_m"]):
        raise ValueError("gradient_nT_per_m must be finite")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def output_path(path):
    path = path.resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError(f"Output must be in a new subdirectory of {ROOT}")
    if path.exists():
        raise FileExistsError(f"Choose a new run directory. Already exists: {path}")
    return path


def source_manifest(config, config_path):
    sources = [
        config_path, FIG3D, FIG3D_TABLE, DATASET / "scripts" / "fig4.py",
        DATASET / "src" / "forward_model" / "bloch_ground_truth.py",
        DATASET / "src" / "forward_model" / "physics_matrix.py",
        ROOT / "run_s1.py", ROOT / "inputs.py", ROOT / "response.py", ROOT / "analysis.py", ROOT / "plot_s1.py",
    ]
    if config["include_comsol"]:
        sources.extend([COMSOL, DATASET / "scripts" / "fig5def.py"])
    manifest = []
    for source in dict.fromkeys(path.resolve() for path in sources):
        name = source.relative_to(DATASET.parent).as_posix() if source.is_relative_to(DATASET.parent) else str(source)
        with source.open("rb") as f:
            manifest.append({"path": name, "sha256": hashlib.file_digest(f, "sha256").hexdigest()})
    return manifest


def software_versions():
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "scipy", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def zero_field_checks(model):
    b = np.zeros((1, 3))
    points = model.operating_points(b)
    assert points.converged[0], "Zero-field operating point did not converge"
    reference = float(model.signed_reference(points.rate[0]))
    a, d = model.frozen_jacobians(b, points)
    f = np.array([0.0, 1.0, 10.0, 40.0])
    h = transfer(a, d, f)[0]
    np.testing.assert_allclose(h[:, 1], reference / (1.0 + 2j * np.pi * f * points.q[0] / points.rate[0]), rtol=1e-12)
    np.testing.assert_allclose(h[:, [0, 2]], 0.0, atol=abs(reference) * 1e-14)
    assert reference < 0.0, "The signed zero-field y reference should be negative"

    width, amplitude = points.width[0], model.pump / points.rate[0]
    nonzero_b = width * np.array([0.31, -0.18, 0.45])
    drive = width * np.array([0.01, 0.04, -0.03])
    exact = static_px(nonzero_b + drive, width, amplitude) - static_px(nonzero_b, width, amplitude)
    np.testing.assert_allclose(static_increment(nonzero_b, drive, width, amplitude), exact, rtol=1e-12)
    return reference, {"status": "pass", "signed_reference_P_per_T": reference, "reference_linewidth_nT": float(width * 1e9)}


def operating_records(case, geometry, ix, points, representative, paper_weights):
    rows = []
    b = case.local_field_T[ix]
    for j, index in enumerate(ix):
        w_x, w_y, w_z = paper_weights[j]
        rows.append({
            "case": case.name, "sensor_id": int(geometry.sensor_ids[index]),
            "b_res_global_nT": case.b_res_nT, "gradient_nT_per_m": case.gradient_nT_per_m,
            "is_representative": j == representative,
            "status": "converged" if points.converged[j] else "numerical_failure",
            "sensor_x_m": float(geometry.positions_m[index, 0]),
            "sensor_y_m": float(geometry.positions_m[index, 1]),
            "sensor_z_m": float(geometry.positions_m[index, 2]),
            "B0x_local_nT": float(b[j, 0] * 1e9), "B0y_local_nT": float(b[j, 1] * 1e9),
            "B0z_local_nT": float(b[j, 2] * 1e9), "B0_norm_nT": float(np.linalg.norm(b[j]) * 1e9),
            "Px_steady": float(points.p[j, 0]), "Py_steady": float(points.p[j, 1]), "Pz_steady": float(points.p[j, 2]),
            "q_steady": float(points.q[j]), "Rtotal_per_s": float(points.rate[j]), "Rse_per_s": float(points.rse[j]),
            "HWHM_T": float(points.width[j]), "HWHM_nT": float(points.width[j] * 1e9),
            "bloch_rhs_norm_per_s": float(points.residual[j]), "relative_residual": float(points.relative_residual[j]),
            "batch_iterations": points.iterations,
            "paper_weight_x": float(w_x), "paper_weight_y": float(w_y), "paper_weight_z": float(w_z),
            **{f"neural_peak_B{axis}_signed_fT": float(geometry.neural_peak_T[index, k] * 1e15) for k, axis in enumerate("xyz")},
            **{f"neural_peak_B{axis}_abs_fT": float(abs(geometry.neural_peak_T[index, k]) * 1e15) for k, axis in enumerate("xyz")},
            "neural_peak_vector_norm_fT": float(np.linalg.norm(geometry.neural_peak_T[index]) * 1e15),
        })
    return rows


def analyze_case(case, geometry, ix, model, config, run_manifest, check_time):
    b = case.local_field_T[ix]
    sensor_ids = geometry.sensor_ids[ix]
    points = model.operating_points(b)
    diagnostic = {"case": case.name, "operating_points_ok": int(points.converged.sum()), "operating_points_tested": len(b)}
    f = np.asarray(run_manifest["frequency_grid_Hz"])
    reference = run_manifest["common_reference_P_per_T"]
    frozen = np.full((len(b), len(f), 3), np.nan + 1j * np.nan)
    paper_dc = np.full((len(b), 3), np.nan)
    same_rate_reference = model.signed_reference(points.rate)
    good = points.converged
    representative = None
    dynamic = np.full((1, len(f), 3), np.nan + 1j * np.nan)
    if good.any():
        a, d = model.frozen_jacobians(b, points)
        frozen[good] = transfer(a[good], d[good], f)
        paper_dc[good], dc_check = frozen_dc_checks(
            b[good], points.width[good], model.pump / points.rate[good],
            frozen[good, 0].real, same_rate_reference[good],
        )
        diagnostic["frozen_dc_check"] = dc_check | {"status": "pass" if (
            dc_check["analytic_max_scaled_error"] <= 1e-10
            and dc_check["finite_difference_max_scaled_error"] <= 2e-7
            and dc_check["max_original_weight_error"] <= 1e-8
        ) else "mismatch"}

        metric = np.linalg.norm(b, axis=1) / points.width
        valid_indices = np.flatnonzero(good)
        ranked = valid_indices[np.lexsort((sensor_ids[good], metric[good]))]
        representative = int(ranked[(len(ranked) - 1) // 2])
        diagnostic["representative_sensor_id"] = int(sensor_ids[representative])
        try:
            a, d, fd = model.dynamic_jacobians(points.p[representative], b[representative], config, reference)
            decay_rate = float(np.max(np.linalg.eigvals(a[0]).real))
            stable = decay_rate < 0
            converged_fd = max(fd[k] for k in ("fd_relative_A_change", "fd_relative_D_change", "fd_scaled_dc_change")) <= config["dynamic_fd_tolerance"]
            diagnostic["dynamic_jacobian"] = fd | {
                "status": "pass" if stable and converged_fd else "numerical_failure",
                "spectral_abscissa_per_s": decay_rate, "fd_tolerance": config["dynamic_fd_tolerance"],
            }
            if stable and converged_fd:
                dynamic = transfer(a, d, f)
        except np.linalg.LinAlgError as error:
            diagnostic["dynamic_jacobian"] = {"status": "numerical_failure", "message": str(error)}

    response = frequency_records(case.name, sensor_ids, "frozen", f, frozen, paper_dc, reference, config)
    if representative is not None:
        i = representative
        response.extend(frequency_records(
            case.name, sensor_ids[i:i+1], "dynamic", f, dynamic, paper_dc[i:i+1], reference, config,
        ))
        if check_time and diagnostic["dynamic_jacobian"]["status"] == "pass":
            axis = int(np.argmax(np.abs(dynamic[0, 0])))
            if np.abs(dynamic[0, 0, axis]) >= config["response_floor_fraction"] * abs(reference):
                diagnostic["time_domain"] = [model.time_domain_check(
                    points.p[i], b[i], float(f[k]), axis, points.width[i] * 1e-4, dynamic[0, k, axis]
                ) for k in np.flatnonzero(np.isin(f, check_time))]
            else:
                diagnostic["time_domain"] = [{"status": "skipped_weak_dc_response"}]

    linearity = linearity_records(
        case.name, sensor_ids, b, points, geometry.neural_peak_T[ix], paper_dc, model,
        reference, config, run_manifest["stress_multipliers"],
    )
    work = operating_records(case, geometry, ix, points, representative, paper_dc / same_rate_reference[:, None])
    return work, response, linearity, diagnostic, points


def calculate(output, config, config_path, smoke, figures):
    params, lines = paper_parameters()
    geometry = build_geometry(params)
    model = BlochModel(params)
    reference, zero_diagnostic = zero_field_checks(model)
    all_indices = np.arange(len(geometry.sensor_ids))
    np.testing.assert_allclose(np.cross(geometry.local_axes[:, 0], geometry.local_axes[:, 1]),
                               geometry.local_axes[:, 2], atol=1e-13)
    cases = [analytic_case(geometry, field, config["gradient_nT_per_m"]) for field in config["b_res_nT"]]
    target = min(cases, key=lambda case: abs(case.b_res_nT - 4.0))
    if config["include_comsol"]:
        cases.append(comsol_case(geometry))

    if smoke:
        # Exercise the main and strongest analytic cases without a full-channel response sweep.
        strongest = max((case for case in cases if case.b_res_nT is not None), key=lambda case: case.b_res_nT)
        cases = [case for case in cases if case is target or case is strongest or case.b_res_nT is None]
        ix = np.unique(np.linspace(0, len(all_indices) - 1, 5, dtype=int))
        frequencies = [0.0, 1.0, 10.0, 40.0]
        scales = config["stress_multipliers"][:2]
    else:
        ix = all_indices
        frequencies = np.unique(np.r_[0.0, np.linspace(1, 40, config["frequency_points"]), 10.0]).tolist()
        scales = config["stress_multipliers"]

    run_manifest = {
        "status": "running", "mode": "smoke" if smoke else "full", "settings": config,
        "parameters_from_fig3d": params, "fig3d_parameter_lines": lines, "input_hashes": source_manifest(config, config_path),
        "software": software_versions(), "analysis_backend": "CPU NumPy",
        "source_location_m": geometry.source_position_m.tolist(), "source_direction_global": geometry.source_direction.tolist(),
        "source_peak_Am": params["DIPOLE_MOMENT"], "source_frequency_Hz": 10.0, "pump_axis_local": [0, 0, 1],
        "common_reference_P_per_T": reference, "common_reference_definition": "signed y DC at B0 = [0,0,0]",
        "representative_rule": "lower median of |B0|/HWHM among converged cases, ties by ascending sensor ID",
        "frequency_grid_Hz": frequencies, "stress_multipliers": scales, "sensor_ids": geometry.sensor_ids[ix].tolist(),
        "cases": [case.name for case in cases],
    }
    write_json(output / "run_manifest.json", run_manifest)
    diagnostics = {"zero_field": zero_diagnostic, "cases": []}
    all_work, all_response, all_linearity = [], [], []
    failed = False
    for case in cases:
        time_check = ([40.0] if smoke else [1.0, 10.0, 40.0]) if case is target and config["time_domain_check"] else []
        work, response, linearity, diagnostic, points = analyze_case(case, geometry, ix, model, config, run_manifest, time_check)
        if case.b_res_nT is None:
            audit = {"status": "not_applicable_comsol"}
        else:
            # The saved Fig. 3(d) linewidth aggregates are over all channels, even in smoke mode.
            audit_points = model.operating_points(case.local_field_T) if smoke else points
            audit = stored_linewidth_audit(case, len(all_indices), audit_points.width, config["linewidth_audit_rtol"])
        diagnostic["stored_linewidth_audit"] = audit
        diagnostics["cases"].append(diagnostic)
        failed |= not points.converged.all() or audit["status"] == "mismatch"
        failed |= any(diagnostic.get(check, {}).get("status") != "pass" for check in ("frozen_dc_check", "dynamic_jacobian"))
        failed |= any(row["status"] == "mismatch" for row in diagnostic.get("time_domain", []))
        all_work.extend(work)
        all_response.extend(response)
        all_linearity.extend(linearity)

    summaries, limits = summarize_linearity(all_linearity)
    write_csv(output / "operating_points.csv", all_work)
    write_csv(output / "transfer_response.csv", all_response)
    write_csv(output / "frequency_summary.csv", summarize_frequency(all_response))
    write_csv(output / "linearity.csv", all_linearity)
    write_csv(output / "linearity_summary.csv", summaries)
    write_csv(output / "linearity_limits.csv", limits)
    write_json(output / "diagnostics.json", diagnostics)
    if failed:
        run_manifest["status"] = "verification_failed"
        write_json(output / "run_manifest.json", run_manifest)
        raise RuntimeError("A numerical verification failed. Inspect diagnostics.json and the saved tables.")
    if figures:
        from plot_s1 import plot_run

        plot_run(output, output / "figures", run_manifest)
    run_manifest["status"] = "complete"
    write_json(output / "run_manifest.json", run_manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full", "plot"), default="smoke")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory under dataset/s1_bloch_validation")
    parser.add_argument("--with-comsol", action="store_true")
    parser.add_argument("--no-figure", action="store_true", help="Calculate and write tables without creating figures")
    parser.add_argument("--input-run", type=Path, help="Read tables from this completed run in plot mode")
    args = parser.parse_args()
    output = None
    try:
        planned_output = output_path(args.output_dir)
        if args.mode == "plot":
            if args.input_run is None:
                parser.error("--input-run is required in plot mode")
            manifest = json.loads((args.input_run / "run_manifest.json").read_text(encoding="utf-8"))
            if manifest["status"] != "complete":
                raise ValueError("Only regenerate figures from a completed run")
            from plot_s1 import plot_run

            plot_run(args.input_run, planned_output, manifest)
            output = planned_output
        else:
            config = read_config(args.config, args.with_comsol)
            planned_output.mkdir(parents=True, exist_ok=False)
            output = planned_output
            calculate(output, config, args.config, args.mode == "smoke", not args.no_figure)
    except Exception as error:
        if output is not None:
            write_json(output / "run_error.json", {"type": type(error).__name__, "message": str(error)})
        raise
    print(f"S1 {args.mode} complete: {output}")


if __name__ == "__main__":
    main()
