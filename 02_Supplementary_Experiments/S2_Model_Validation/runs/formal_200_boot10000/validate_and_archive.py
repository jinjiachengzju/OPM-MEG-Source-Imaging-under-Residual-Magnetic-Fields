"""Audit the completed formal S2 run and reconstruct its unique raw noise records."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
STUDY = RUN.parent.parent
sys.path.insert(0, str(STUDY))

import numpy as np

from experiment import CASES, COMSOL_CASE, GENERATORS, make_noise
from run_s2 import write_csv, write_json
from summaries import bootstrap_summary, change_values, organize_trials, summarize


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_trials(path):
    rows = read_csv(path)
    for row in rows:
        for key in ("draw_id", "trial_id"):
            row[key] = int(row[key])
        for key in ("level", "estimated_x_m", "estimated_y_m", "estimated_z_m", "error_mm"):
            row[key] = float(row[key]) if row[key] else None
    return rows


def check_diagnostics(manifest, diagnostics):
    assert manifest["mode"] == "full" and manifest["status"] == "complete"
    assert manifest["settings"] == json.loads((STUDY / "config.json").read_text(encoding="utf-8"))
    assert (manifest["sampling_Hz"], manifest["rk4_step_s"], manifest["lcmv_reg"]) == (500, 0.00025, 0.05)
    assert (diagnostics["n_channels"], diagnostics["n_grid_points"],
            diagnostics["samples"], diagnostics["analysis_samples"]) == (128, 994, 6000, 3000)
    assert diagnostics["sensor_ids"] == list(range(1, 129))
    assert diagnostics["grid_indices_zero_based"] == list(range(994))
    np.testing.assert_allclose(diagnostics["source_m"], [0.04, 0, 0.072], atol=1e-15, rtol=0)
    np.testing.assert_allclose(diagnostics["source_direction"], [0, -1, 0], atol=1e-15, rtol=0)
    np.testing.assert_allclose(diagnostics["noise_std_fT"], 15 * np.sqrt(500 / 2), rtol=1e-15)
    assert set(diagnostics["cases"]) == set(CASES)
    for case in diagnostics["cases"].values():
        assert case["converged_channels"] == case["legacy_cross_axis_channels_checked"] == 128
        assert case["linewidth_audit"]["status"] == "pass"
        assert 0 <= case["max_steady_state_relative_residual"] < 1e-8
        assert 1e-7 < case["dynamic_vs_matched_10_Hz_relative_complex_array_difference"] < 1
        assert 0 < case["dynamic_vs_matched_10_Hz_array_norm_ratio"] < 2
        assert all(0 <= error < 2e-10 for error in case["original_lcmv_relative_power_errors"].values())
    generator = diagnostics["generator_checks"]
    assert generator["status"] == "pass"
    np.testing.assert_allclose(generator["zero_field_weights"], [0, 1, 0], atol=1e-12, rtol=0)
    assert 0 <= generator["zero_drive_max_fT"] < 0.1
    for quantity in ("waveform", "phasor"):
        assert 0 <= generator[f"step_halving_relative_{quantity}_error"] < generator["step_halving_tolerance"]
    assert 0 <= generator["relative_error_vs_s1_dynamic_linearization"] < generator["s1_comparison_tolerance"]
    field_levels = diagnostics["cases"][COMSOL_CASE]["field_levels"]
    assert {item["bias_nT"] for item in field_levels} == {-1, -0.5, 0.5, 1}
    for item in field_levels:
        assert 0 < item["absolute_bias_over_linewidth_min"] <= item["absolute_bias_over_linewidth_max"] < 0.13
    rotations = diagnostics["calibration_draws"]
    assert len(rotations) == 16
    assert {(item["draw_id"], item["requested_rms_deg"]) for item in rotations} == {
        (draw, tilt) for draw in range(8) for tilt in (0.5, 2)}
    for item in rotations:
        np.testing.assert_allclose([item["full_array_rms_deg"], item["analyzed_channels_rms_deg"]],
                                   item["requested_rms_deg"], atol=1e-8, rtol=0)


def check_clean():
    for case in CASES:
        with np.load(RUN / "clean" / f"{case}.npz") as clean:
            for key in clean.files:
                assert np.isfinite(clean[key]).all(), (case, key)
            np.testing.assert_array_equal(clean["sensor_ids"], np.arange(1, 129))
            np.testing.assert_array_equal(clean["t_s"], np.arange(6000) / 500)
            assert clean["static_offset_T"].shape == (128,)
            assert clean["true_axes"].shape == (128, 3, 3)
            axes = clean["true_axes"]
            identity = np.broadcast_to(np.eye(3), axes.shape)
            np.testing.assert_allclose(axes @ axes.transpose(0, 2, 1), identity, atol=1e-13, rtol=0)
            np.testing.assert_allclose(np.linalg.det(axes), 1, atol=1e-13, rtol=0)
            for generator in GENERATORS:
                assert clean[f"{generator}_ac_T"].shape == (128, 6000)


def audit_rows(rows, diagnostics, manifest):
    settings = manifest["settings"]
    main = settings["main_trials"]
    orientations = settings["orientation_draws"] * settings["orientation_noise_trials"]
    expected = {(case, generator, "nominal", 0.0): main for case in CASES for generator in GENERATORS}
    expected.update({(COMSOL_CASE, "dynamic_bloch", "field_bias", level): main
                     for level in settings["field_bias_nT"] if level})
    expected.update({(COMSOL_CASE, "dynamic_bloch", "orientation", level): orientations
                     for level in settings["orientation_rms_deg"]})
    cells = organize_trials(rows)
    assert {key: len(cell) for key, cell in cells.items()} == expected
    assert len(rows) == manifest["n_trial_rows"] == 3 * sum(expected.values())
    counts = Counter(row["status"] for row in rows)
    failures = len(rows) - counts["ok"]
    assert failures == diagnostics["failed_localizations"] == manifest["n_failed_localizations"]
    source = np.asarray(diagnostics["source_m"])
    index = {}
    for row in rows:
        case_id = CASES.index(row["case"])
        draw, trial = row["draw_id"], row["trial_id"]
        if row["calibration"] == "orientation":
            assert 0 <= draw < settings["orientation_draws"] and 0 <= trial < settings["orientation_noise_trials"]
            expected_id = f"c{case_id}/o{draw}/{trial}"
        else:
            assert draw == -1 and 0 <= trial < main
            expected_id = f"c{case_id}/main/{trial}"
        assert row["noise_id"] == expected_id
        index[expected_id] = (case_id, draw, trial)
        if row["status"] == "ok":
            point = np.array([row[f"estimated_{axis}_m"] for axis in "xyz"])
            assert np.isfinite(point).all() and not row["reason"]
            np.testing.assert_allclose(row["error_mm"], 1000 * np.linalg.norm(point - source), rtol=2e-14, atol=1e-13)
        else:
            assert row["reason"] and row["error_mm"] is None
    assert len(index) == len(CASES) * main + orientations
    return cells, index, counts


def verify_tables(rows, settings):
    tables = summarize(rows, settings["seed"], settings["bootstrap_replicates"])
    for name, recomputed in tables.items():
        saved = read_csv(RUN / f"{name}.csv")
        assert len(saved) == len(recomputed)
        for target, expected in zip(saved, recomputed):
            assert target.keys() == expected.keys()
            for key, value in expected.items():
                if type(value) is float:
                    np.testing.assert_allclose(float(target[key]), value, rtol=5e-14, atol=5e-14)
                else:
                    assert target[key] == (str(value) if value is not None else ""), (name, key)
    return {name: len(table) for name, table in tables.items()}


def check_pilot_overlap(rows):
    prior = read_trials(RUN.parent / "debug_pilot_20" / "trial_results.csv")
    fields = ("case", "generator", "calibration", "level", "noise_id", "model")
    current = {tuple(row[key] for key in fields): row for row in rows}
    for original in prior:
        row = current[tuple(original[key] for key in fields)]
        assert row["status"] == original["status"]
        if row["status"] == "ok":
            np.testing.assert_allclose(row["error_mm"], original["error_mm"], rtol=1e-11, atol=1e-11)
    return len(prior)


def paired_absolute_changes(cells, settings):
    rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], 308]))
    models = ("ideal", "gain", "full")
    generator_results, calibration_results = [], []
    for key, current in sorted(cells.items()):
        case, generator, kind, level = key
        if generator != "dynamic_bloch":
            continue
        baselines = []
        if kind == "nominal":
            baselines.append((generator_results, kind, cells[(case, "matched_static", kind, 0.0)],
                              "dynamic_minus_matched_error"))
        if case == COMSOL_CASE:
            axis = "field_bias" if kind == "nominal" else kind
            baseline_kind = "orientation" if axis == "orientation" else "nominal"
            baselines.append((calibration_results, axis, cells[(case, generator, baseline_kind, 0.0)],
                              "perturbed_minus_zero_error"))
        for target, axis, base, label in baselines:
            assert set(current) == set(base)
            for model in models:
                values = {trial: outcome[model] for trial, outcome in current.items() if outcome[model] is not None}
                reference = {trial: outcome[model] for trial, outcome in base.items() if outcome[model] is not None}
                summary = bootstrap_summary(change_values(values, reference), current, rng,
                                            settings["bootstrap_replicates"])
                target.append({"case": case, "calibration": axis, "level": level, "model": model,
                               "contrast": label} | summary)
    return generator_results, calibration_results


def archive_noise(index, settings, diagnostics):
    """Store each underlying input once, with byte-exact trial indexing and units."""
    dest = RUN / "raw_noise"
    dest.mkdir(exist_ok=False)
    channels, samples = diagnostics["n_channels"], diagnostics["samples"]
    window = diagnostics["analysis_samples"]
    files, rows = [], []
    groups = [(case_id, case, False) for case_id, case in enumerate(CASES)]
    groups.append((CASES.index(COMSOL_CASE), COMSOL_CASE, True))
    for case_id, case, orientation in groups:
        selection = sorted((draw, trial, noise_id) for noise_id, (cid, draw, trial) in index.items()
                           if cid == case_id and (draw >= 0) == orientation)
        name = f"{case}_{'orientation' if orientation else 'main'}_noise_T.npy"
        path = dest / name
        shape = (len(selection), channels, samples)
        mapped = np.lib.format.open_memmap(path, mode="w+", dtype=np.dtype("<f8"), shape=shape)
        for i, (draw, trial, noise_id) in enumerate(selection):
            raw, _ = make_noise(settings["seed"], case_id, draw, trial, channels, samples, window)
            assert np.isfinite(raw).all()
            mapped[i] = raw
            rows.append({"noise_id": noise_id, "case": case, "draw_id": draw, "trial_id": trial,
                         "file": name, "row_index_zero_based": i})
        mapped.flush()
        del mapped
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append({"file": name, "shape": list(shape), "dtype": "<f8", "unit": "T",
                      "bytes": path.stat().st_size, "sha256": digest})
        print(f"Archived {name}: {len(selection)} noise records", flush=True)
    write_csv(dest / "noise_index.csv", rows)
    write_json(dest / "noise_manifest.json", {"record_count": len(rows), "files": files,
               "archive_method": "Exact deterministic replay of the original make_noise input streams",
               "numpy_version": np.__version__, "seed": settings["seed"],
               "shape_order": ["noise_record", "sensor", "sample"], "sensor_order": diagnostics["sensor_ids"]})
    return len(rows)


def main():
    manifest = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((RUN / "diagnostics.json").read_text(encoding="utf-8"))
    settings = manifest["settings"]
    assert settings["main_trials"] == 200 and settings["bootstrap_replicates"] == 10_000
    assert np.__version__ == manifest["software"]["numpy"]
    check_diagnostics(manifest, diagnostics)
    check_clean()
    rows = read_trials(RUN / "trial_results.csv")
    cells, index, counts = audit_rows(rows, diagnostics, manifest)
    pilot_overlap = check_pilot_overlap(rows)
    tables = verify_tables(rows, settings)
    generator, calibration = paired_absolute_changes(cells, settings)
    write_csv(RUN / "generator_absolute_changes.csv", generator)
    write_csv(RUN / "calibration_absolute_changes.csv", calibration)
    n_raw = archive_noise(index, settings, diagnostics)
    write_json(RUN / "result_validation.json", {"status": "pass", "trial_rows": len(rows),
               "status_counts": dict(counts), "trial_cells": len(cells), "bootstrap_tables_recomputed": tables,
               "coordinates_and_distances_checked": counts["ok"], "raw_noise_records": n_raw,
               "pilot_overlap_rows_checked": pilot_overlap,
               "n_additional_absolute_change_rows": {"generator": len(generator), "calibration": len(calibration)},
               "checks_passed": ["formal_settings", "full_geometry", "generator_diagnostics", "linewidth_audits",
                                 "LCMV_contraction", "orientation_draws", "clean_inputs", "trial_coverage_and_pairing",
                                 "location_error_arithmetic", "failure_counters", "bootstrap_table_recomputation"]})


if __name__ == "__main__":
    main()
