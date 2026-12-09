"""Run S2 on a reduced test grid or the original paper grid, or replot saved results."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def settings_from_args(args):
    defaults = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    override = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(override, dict) or override.keys() - defaults.keys():
        raise ValueError("Configuration must be a JSON object using keys from config.json")
    settings = defaults | override
    diagnostic_trials = {"baseline": 10, "ablation": 10, "pilot": 20}
    if args.trials is not None or args.mode in diagnostic_trials:
        settings["main_trials"] = args.trials if args.trials is not None else diagnostic_trials[args.mode]
    if args.threads is not None:
        settings["blas_threads"] = args.threads
    for name, minimum in (("seed", 0), ("main_trials", 2), ("orientation_draws", 2),
                           ("orientation_noise_trials", 2), ("bootstrap_replicates", 100),
                           ("rk4_substeps", 1), ("blas_threads", 1)):
        if type(settings[name]) is not int or settings[name] < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if not math.isfinite(settings["warmup_s"]) or settings["warmup_s"] < 0:
        raise ValueError("warmup_s must be finite and nonnegative")
    for name in ("field_bias_nT", "orientation_rms_deg"):
        values = settings[name]
        if not isinstance(values, list) or len(values) < 2 or not all(math.isfinite(x) for x in values):
            raise ValueError(f"{name} must contain at least two finite levels")
        if len(set(values)) != len(values) or 0 not in values:
            raise ValueError(f"{name} requires unique levels including zero")
        settings[name] = sorted(float(x) for x in values)
    if min(settings["orientation_rms_deg"]) < 0:
        raise ValueError("Orientation RMS levels must be nonnegative angles in degrees")
    if args.mode == "smoke":
        for name, cap in (("main_trials", 4), ("orientation_draws", 2),
                          ("orientation_noise_trials", 3), ("bootstrap_replicates", 250)):
            settings[name] = min(settings[name], cap)
    if args.mode == "pilot":
        settings["orientation_draws"] = min(settings["orientation_draws"], 4)
        settings["orientation_noise_trials"] = min(settings["orientation_noise_trials"], 5)
    return settings


def hash_inputs(paths):
    result = []
    for path in dict.fromkeys(Path(p).resolve() for p in paths):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = path.relative_to(DATASET.parent).as_posix() if path.is_relative_to(DATASET.parent) else str(path)
        result.append({"path": name, "sha256": digest})
    return result


def new_output(path):
    path = path.resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError(f"Output must be in a new subdirectory of {ROOT}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def calculate(args, settings, output):
    from experiment import COMSOL_SUMMARY, run_experiment
    from model import COMSOL, FIG3D, FIG3D_TABLE, FS, REG, S1, paper_parameters
    from summaries import summarize

    start = perf_counter()
    params, lines = paper_parameters()
    paths = [args.config, ROOT / "config.json", ROOT / "requirements.txt", *sorted(ROOT.glob("*.py")),
             FIG3D, DATASET / "scripts" / "fig5def.py", COMSOL, FIG3D_TABLE, COMSOL_SUMMARY,
             S1 / "inputs.py", S1 / "response.py", DATASET / "src" / "forward_model" / "bloch_ground_truth.py",
             DATASET / "src" / "forward_model" / "physics_matrix.py", DATASET / "src" / "inverse_solver" / "solvers.py",
             DATASET / "src" / "forward_model" / "mismatch_builder.py"]
    static_diagnostic = args.mode in ("baseline", "ablation")
    if static_diagnostic:
        from baseline import COMSOL_TRIALS

        paths.append(COMSOL_TRIALS)
    manifest = {"status": "running", "mode": args.mode, "start_utc": datetime.now(timezone.utc).isoformat(),
                "settings": settings, "input_hashes": hash_inputs(paths),
                "paper_parameters": params, "paper_parameter_lines_fig3d": lines, "sampling_Hz": FS,
                "analysis_band_Hz": [1, 40], "Butterworth_design_order": 4, "lcmv_reg": REG,
                "noise_asd_fT_per_sqrt_Hz": 15, "rk4_step_s": 1/(FS * settings["rk4_substeps"]),
                "warmup_effective_s": round(FS * settings["warmup_s"]) / FS,
                "software": {"python": platform.python_version(), "system": platform.platform(),
                             **{pkg: version(pkg) for pkg in ("numpy", "scipy", "matplotlib")}}}
    if not static_diagnostic:
        manifest["localization_statistic"] = "RMS"
    write_json(output / "run_manifest.json", manifest)
    try:
        if static_diagnostic:
            from baseline import run_diagnostics

            tables, diagnostics, archived = run_diagnostics(settings, params, args.mode == "ablation", output)
            n_rows = len(tables["trial_results"])
        else:
            rows, diagnostics, archived = run_experiment(settings, params, args.mode == "smoke", output)
            n_rows = len(rows)
            tables = {"trial_results": rows, **summarize(rows, settings["seed"], settings["bootstrap_replicates"])}
        write_json(output / "archived_matched_reference.json", archived)
        write_json(output / "diagnostics.json", diagnostics)
        for name, records in tables.items():
            write_csv(output / f"{name}.csv", records)
        if not args.no_figure:
            from plot_s2 import plot_run, plot_power_maps

            if static_diagnostic:
                plot_power_maps(output, output / "figures")
            else:
                plot_run(output, output / "figures", args.mode)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error_message=str(error),
                        elapsed_seconds=perf_counter()-start)
        write_json(output / "run_manifest.json", manifest)
        raise
    manifest.update(status="complete", elapsed_seconds=perf_counter()-start, n_trial_rows=n_rows,
                    n_failed_localizations=diagnostics["failed_localizations"])
    write_json(output / "run_manifest.json", manifest)
    print(f"S2 {args.mode} complete: {n_rows} model-level rows, {manifest['n_failed_localizations']} failures, "
          f"{manifest['elapsed_seconds']:.1f} s", flush=True)


def reanalyze(source, manifest, output):
    from summaries import summarize

    path = source / "trial_results.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [
            row | {"level": float(row["level"]), "draw_id": int(row["draw_id"]),
                   "error_mm": float(row["error_mm"]) if row["status"] == "ok" else None}
            for row in csv.DictReader(stream)
        ]
    settings = manifest["settings"]
    repetitions = settings["bootstrap_replicates"]
    for name, records in summarize(rows, settings["seed"], repetitions).items():
        write_csv(output / f"{name}.csv", records)
    write_json(output / "run_manifest.json", {
        "status": "complete", "mode": manifest["mode"], "analysis": "paired_RMS_postprocessing",
        "settings": settings, "input_hashes": hash_inputs([path, source / "run_manifest.json", ROOT / "summaries.py"]),
        "n_trial_rows": len(rows), "n_failed_localizations": sum(row["status"] != "ok" for row in rows),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "baseline", "ablation", "pilot", "full", "plot", "rms"), default="smoke")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory within dataset/s2_model_validation")
    parser.add_argument("--input-run", type=Path, help="Completed run directory for plot or rms mode")
    parser.add_argument("--trials", type=int, help="Number of primary paired trials per case")
    parser.add_argument("--threads", type=int, help="BLAS/OpenMP threads")
    parser.add_argument("--no-figure", action="store_true", help="Write calculation outputs only")
    args = parser.parse_args()
    settings = settings_from_args(args)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(settings["blas_threads"])
    if args.mode in ("plot", "rms"):
        if args.input_run is None:
            parser.error("--input-run is required for plot and rms modes")
        manifest = json.loads((args.input_run / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "complete" or manifest["mode"] not in ("smoke", "baseline", "ablation", "pilot", "full"):
            parser.error("A completed calculation is required")
        if args.mode == "rms" and (manifest["mode"] in ("baseline", "ablation") or manifest.get("analysis")):
            parser.error("RMS mode requires a completed smoke, pilot or full simulation with trial-level records")
        from plot_s2 import plot_run, plot_power_maps

        output = new_output(args.output_dir)
        source = args.input_run
        if args.mode == "rms" or (manifest["mode"] in ("smoke", "pilot", "full") and not (
            manifest.get("analysis") or manifest.get("localization_statistic") == "RMS"
        )):
            reanalyze(source, manifest, output)
            source = output
        if args.no_figure:
            return
        if manifest["mode"] in ("baseline", "ablation"):
            plot_power_maps(source, output, create=False)
        else:
            plot_run(source, output, manifest["mode"], create=False)
    else:
        calculate(args, settings, new_output(args.output_dir))


if __name__ == "__main__":
    main()
