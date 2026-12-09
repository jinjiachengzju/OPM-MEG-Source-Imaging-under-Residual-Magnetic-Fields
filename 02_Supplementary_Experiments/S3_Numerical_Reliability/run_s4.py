"""Audit archives, run one-factor S4 sensitivities, or redraw saved RMS results."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent.parent
S2_FORMAL = ROOT.parent / "s2_model_validation" / "runs" / "formal_200_boot10000"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "smoke", "full", "plot"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--s2-run", type=Path, default=S2_FORMAL)
    parser.add_argument("--input-run", type=Path, help="Completed smoke/full run for plot mode")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--skip-2mm", action="store_true")
    return parser, parser.parse_args()


def read_settings(args):
    from common import read_json

    settings = read_json(ROOT / "config.json")
    override = read_json(args.config)
    if not isinstance(override, dict) or override.keys() - settings.keys():
        raise ValueError("Configuration contains unrecognized settings")
    settings.update(override)
    if args.threads is not None:
        settings["blas_threads"] = args.threads
    if args.skip_2mm:
        settings["grid_2mm"] = False
        settings["grid_2mm_skip_reason"] = "Skipped using --skip-2mm"
    for key in ("trials", "grid_trials", "bootstrap_replicates", "chunk_points", "blas_threads",
                "bootstrap_seed", "independent_seed"):
        minimum = 0 if key.endswith("_seed") else (2 if key.endswith("trials") else 1)
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if settings["grid_trials"] > settings["trials"]:
        raise ValueError("Grid trials must be a subset of main trials")
    if settings["bootstrap_replicates"] < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    if type(settings["grid_2mm"]) is not bool or (not settings["grid_2mm"] and not settings["grid_2mm_skip_reason"]):
        raise ValueError("A disabled 2 mm grid requires a skip reason")
    if settings["noise_source"] not in ("auto", "archived_noise", "deterministic_replay", "independent"):
        raise ValueError("Invalid noise_source")
    for key in ("lambdas", "thresholds"):
        values = settings[key]
        anchor = 0.05 if key == "lambdas" else 0.5
        if (not isinstance(values, list) or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
                or len(set(values)) != len(values) or len(values) < 2 or anchor not in values
                or any(v <= 0 or (key == "thresholds" and v >= 1) for v in values)):
            raise ValueError(f"Invalid {key}; require positive unique levels including anchor {anchor}")
        settings[key] = sorted(float(v) for v in values)
    if args.mode == "smoke":
        settings["trials"] = min(3, settings["trials"])
        settings["grid_trials"] = min(2, settings["grid_trials"])
    settings["historical_bootstrap_replicates"] = settings["bootstrap_replicates"]
    if args.mode == "smoke":
        settings["bootstrap_replicates"] = min(300, settings["bootstrap_replicates"])
    return settings


def observed_files(args, settings):
    from common import DATA, S2

    broad = (WORK / "sections", WORK / "Reviewer_report", WORK / "manuscript_revised",
             DATA / "src", DATA / "scripts", DATA / "data", DATA / "s1_bloch_validation", S2)
    protected = {p for root in broad for p in root.rglob("*") if p.is_file() and
                 not (p.suffix == ".npy" and p.parent.name == "raw_noise")}
    protected.update(p for p in (WORK / "supplementary.tex", WORK / "README.md") if p.is_file())
    if args.mode != "audit" and settings["noise_source"] != "independent":
        ref = args.s2_run
        for case in ("bres_4_nT", "comsol_theta5deg"):
            protected.add(ref / "clean" / f"{case}.npz")
            raw = ref / "raw_noise" / f"{case}_main_noise_T.npy"
            if settings["noise_source"] == "archived_noise" or (settings["noise_source"] == "auto" and raw.is_file()):
                protected.add(raw)
                protected.update(ref / "raw_noise" / f for f in ("noise_manifest.json", "noise_index.csv"))
        protected.update(ref / f for f in ("diagnostics.json", "run_manifest.json", "trial_results.csv"))
    return sorted(protected)


def name_of(path):
    return path.relative_to(WORK).as_posix() if path.is_relative_to(WORK) else str(path)


def execute(args, settings, output):
    import numpy as np

    from archive import read_history
    from common import sha256, write_csv, write_json

    start = perf_counter()
    manifest = {"status": "running", "mode": args.mode, "started_utc": datetime.now(timezone.utc).isoformat(),
                "localization_statistic": "RMS", "effect_statistic": "paired difference of RMS",
                "settings": settings, "s2_run": name_of(args.s2_run),
                "software": {"python": platform.python_version(), "platform": platform.platform(),
                             **{pkg: version(pkg) for pkg in ("numpy", "scipy", "matplotlib")}},
                "solver": {"covariance": "inverse of trace/M loaded second moment",
                           "source_grams": "pseudoinverse after trace loading, without division by three",
                           "pseudoinverse_cutoff": "NumPy default rcond 1e-15 (no explicit rcond override)",
                           "noise_normalization": "trace of loaded L.T@L pseudoinverse"},
                "code_hashes": {name_of(path): sha256(path) for path in
                                (*sorted(ROOT.glob("*.py")), args.config.resolve(), ROOT / "requirements.txt")}}
    write_json(output / "run_manifest.json", manifest)
    try:
        files = observed_files(args, settings)
        before = {path: sha256(path) for path in files}
        diagnostics = {"archive": read_history(output, settings["historical_bootstrap_replicates"],
                                               settings["bootstrap_seed"])}
        if args.mode != "audit":
            from sensitivity import calculate
            from draw import draw

            rows, summary, paired, cov, rank, spectra, results = calculate(settings, args.s2_run, before)
            for filename, table in (("trial_results", rows), ("sensitivity_summary", summary), ("paired_effects", paired),
                                    ("covariance_spectra", cov), ("observability", rank)):
                write_csv(output / f"{filename}.csv", table)
            np.savez_compressed(output / "coarse_grid_spectra.npz", **spectra)
            diagnostics["sensitivity"] = results
            manifest.update(n_localization_rows=len(rows), n_failed=results["n_failed"])
            draw(output, output, args.mode)
        after = {path: sha256(path) for path in files}
        current = observed_files(args, settings)
        changed = [name_of(path) for path in files if before[path] != after[path]]
        added = [name_of(path) for path in current if path not in before]
        gone = [name_of(path) for path in files if path not in current]
        write_csv(output / "protected_sha256.csv", [
            {"path": name_of(path), "before_sha256": before[path], "after_sha256": after[path]} for path in files])
        diagnostics["protection"] = {"n_files_checked": len(files), "sha256_matches": not (changed or added or gone),
                                     "changed": changed, "added": added, "removed": gone}
        write_json(output / "diagnostics.json", diagnostics)
        if changed or added or gone:
            raise RuntimeError("Protected inputs changed during the run")
    except Exception as error:
        manifest.update(status="failed", error=str(error), elapsed_seconds=perf_counter()-start)
        write_json(output / "run_manifest.json", manifest)
        raise
    manifest.update(status="complete", elapsed_seconds=perf_counter()-start)
    write_json(output / "run_manifest.json", manifest)
    print(f"S4 {args.mode} complete in {manifest['elapsed_seconds']:.1f} s", flush=True)


def main():
    parser, args = parse_args()
    # Import NumPy only after setting the actual process-level thread limits.
    import json
    defaults = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    overrides = json.loads(args.config.read_text(encoding="utf-8"))
    threads = args.threads if args.threads is not None else overrides.get("blas_threads", defaults["blas_threads"])
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(threads)
    args.s2_run = args.s2_run.resolve()
    output = args.output_dir.resolve()
    if ROOT not in output.parents:
        parser.error("The output must be a new directory inside dataset/s4_numerical_reliability")
    if args.mode == "plot":
        from common import read_json
        from draw import draw

        if args.input_run is None:
            parser.error("--input-run is required for plot")
        source = read_json(args.input_run / "run_manifest.json")
        if source["status"] != "complete" or source["mode"] not in ("smoke", "full"):
            parser.error("--input-run must be a completed sensitivity run")
        output.mkdir(parents=True, exist_ok=False)
        draw(args.input_run, output, source["mode"])
    else:
        settings = read_settings(args)
        output.mkdir(parents=True, exist_ok=False)
        execute(args, settings, output)


if __name__ == "__main__":
    main()

