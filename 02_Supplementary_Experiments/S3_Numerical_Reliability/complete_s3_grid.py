"""Add the missing analytical-field 2 mm results to a copy of the formal S4 tables."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
from time import perf_counter

from run_s4 import ROOT, S2_FORMAL, name_of


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run", type=Path, default=ROOT / "runs" / "formal_rms")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    original, output = args.input_run.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error("The output must be a new directory")

    import json

    manifest = json.loads((original / "run_manifest.json").read_text(encoding="utf-8"))
    settings = manifest["settings"]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(settings["blas_threads"])
    complete_grid(original, output, manifest)


def complete_grid(original, output, manifest):
    import numpy as np

    from common import MODELS, read_csv, rms_intervals, sha256, write_csv, write_json
    from draw import draw
    from sensitivity import (CASES, ETA, REG, BlochModel, LCMVSolver, archived_results, build_geometry,
                             check_fine_blocks, grid_set, load_references, localize_config, make_row,
                             paper_parameters, prepare_grid, prepare_observations, summarize,
                             true_global_fields, validate_frame)

    start = perf_counter()
    case, spacing = "bres_4_nT", 2
    settings = manifest["settings"]
    if (manifest["status"], manifest["mode"], settings["grid_trials"]) != ("complete", "full", 50):
        raise ValueError("Expected a completed formal run with 50 grid trials")
    old_trials = read_csv(original / "trial_results.csv")
    old_grid = [r for r in old_trials if r["case"] == case and r["factor"] == "grid"]
    archived = {(int(r["level"]), int(r["trial_id"]), r["model"]): r for r in old_grid}
    trials = range(settings["grid_trials"])
    if len(old_grid) != len(archived) or set(archived) != {
            (level, trial, model) for level in (8, 4) for trial in trials for model in MODELS}:
        raise ValueError("Expected exactly the archived 8 and 4 mm grid cohorts")

    parameters, _ = paper_parameters()
    geometry = build_geometry(parameters)
    validate_frame(geometry.local_axes)
    source = geometry.source_position_m
    grids = grid_set(parameters, source, True)
    grid = grids[spacing]
    if len(grid) != 57642:
        raise ValueError("The 2 mm grid must match the 57,642-point COMSOL grid")
    s2 = (ROOT.parent.parent / manifest["s2_run"]).resolve()
    refs = load_references(s2)
    raw = s2 / "raw_noise" / f"{case}_main_noise_T.npy"
    noise_hash = sha256(raw)
    _, comsol_history = archived_results()
    obs, weights, evidence = prepare_observations(
        case, geometry, BlochModel(parameters), true_global_fields(geometry)[CASES.index(case)],
        comsol_history, settings | {"noise_source": "archived_noise"}, s2, refs, {raw: noise_hash})
    for (level, trial, _), row in archived.items():
        if (row["noise_id"] != obs.id(trial) or row["noise_source"] != obs.kind or row["status"] != "ok"
                or float(row["lambda"]) != REG or float(row["eta"]) != ETA or int(row["n_grid"]) != len(grids[level])):
            raise ValueError(f"Archived settings or noise cohort mismatch for {level} mm trial {trial}")

    print(f"S4 {case}: computing {len(trials)} archived noise trials at {spacing} mm", flush=True)
    prepared = prepare_grid(grid, geometry, weights, [REG], settings["chunk_points"])
    rows = []
    for trial in trials:
        data = obs.record(trial)
        solver = LCMVSolver(reg=REG)
        solver.fit_cov(data)
        if trial == 0:
            evidence["fine_block_power_parity"] = check_fine_blocks(data, prepared, solver.inv_C, case, spacing)
        for model, blocks in prepared.items():
            [(_, _, _, _, point)] = localize_config(
                blocks, solver.inv_C, grid, source, [("grid", spacing, REG, ETA)], None)
            if point["status"] != "ok":
                raise ValueError(f"Localization failed for trial {trial}, model {model}: {point['reason']}")
            rows.append(make_row(case, trial, model, "grid", spacing, REG, ETA, spacing, obs, grid, point))
        if (trial + 1) % 10 == 0:
            print(f"Completed {trial + 1}/{len(trials)} trials", flush=True)

    anchors = [r | {"level": 8, "n_grid": int(r["n_grid"]), "error_mm": float(r["error_mm"]),
                    "peak_error_mm": float(r["peak_error_mm"])} for r in old_grid if r["level"] == "8"]
    reps, seed = settings["bootstrap_replicates"], settings["bootstrap_seed"]
    summary, paired = summarize(anchors + rows, reps, seed)
    adjacent = {model: rms_intervals([(r["error_mm"], float(archived[4, r["trial_id"], model]["error_mm"]))
                                     for r in rows if r["model"] == model], reps, seed, contrast=True)
                for model in MODELS}
    output.mkdir(parents=True)
    write_csv(output / "trial_results.csv", old_trials + rows)
    for filename, additions in (("sensitivity_summary.csv", summary), ("paired_effects.csv", paired)):
        write_csv(output / filename, read_csv(original / filename) + [r for r in additions if r["level"] == spacing])
    draw(output, output, "full")
    write_json(output / "run_manifest.json", {
        "status": "complete", "mode": "full", "base_run": name_of(original), "s2_run": name_of(s2),
        "settings": settings, "software": {"python": platform.python_version(),
            **{pkg: version(pkg) for pkg in ("numpy", "scipy", "matplotlib")}},
        "code_hashes": {name_of(p): sha256(p) for p in sorted(ROOT.glob("*.py"))},
        "n_localization_rows": len(old_trials) + len(rows), "n_added_rows": len(rows), "n_failed": 0,
        "extension": evidence | {"case": case, "grid_mm": spacing, "n_grid": len(grid),
            "trial_ids": list(trials), "noise_sha256": noise_hash, "threshold_ties": sum(r["threshold_ties"] for r in rows),
            "paired_rms_2mm_minus_4mm": adjacent, "elapsed_seconds": perf_counter() - start},
    })


if __name__ == "__main__":
    main()
