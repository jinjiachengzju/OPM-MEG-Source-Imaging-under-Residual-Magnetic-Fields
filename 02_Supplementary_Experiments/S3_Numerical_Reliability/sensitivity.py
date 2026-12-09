"""One-factor sensitivity sweeps using the original three-component LCMV."""
from dataclasses import dataclass
import sys
from time import perf_counter

import numpy as np

from common import MODELS, PAIRS, S2, read_csv, read_json, rms_intervals

sys.path.insert(0, str(S2))
try:
    from experiment import CASES, audit_linewidth, archived_results, center_filter, make_noise, true_global_fields
    from model import (ETA, FS, REG, SOURCE_HZ, BlochModel, LCMVSolver, build_geometry,
                       centroid, check_static_weights, paper_grid, paper_parameters, raw_leadfield,
                       static_weights, validate_frame)
finally:
    sys.path.pop(0)

CASE_NAMES = ("bres_4_nT", "comsol_theta5deg")
CHANNELS, SAMPLES, WINDOW = 128, 6000, 3000
RANK_TOL = 1e-12


def load_references(s2):
    manifest = read_json(s2 / "run_manifest.json")
    diagnostics = read_json(s2 / "diagnostics.json")
    if (manifest["mode"], manifest["status"], manifest["sampling_Hz"], manifest["lcmv_reg"]) != ("full", "complete", FS, REG):
        raise ValueError("Expected a completed full-geometry S2 reference run")
    keys = ("n_channels", "n_grid_points", "samples", "analysis_samples")
    if tuple(diagnostics[key] for key in keys) != (CHANNELS, 994, SAMPLES, WINDOW):
        raise ValueError("S2 reference dimensions differ from the original protocol")
    references = {}
    for row in read_csv(s2 / "trial_results.csv"):
        if (row["case"] not in CASE_NAMES or row["generator"] != "matched_static"
                or row["calibration"] != "nominal" or int(row["draw_id"]) != -1):
            continue
        key = row["case"], int(row["trial_id"]), row["model"]
        if key in references:
            raise ValueError(f"Duplicate S2 trial {key}")
        references[key] = row
    return manifest, diagnostics, references


class Observations:
    def __init__(self, case, settings, s2, references, array, clean_ac, dc, input_hashes):
        self.case_id = CASES.index(case)
        self.array = None
        self.noise_rows = {}
        self.kind = settings["noise_source"]
        self.seed = settings["independent_seed"]
        if references is not None:
            manifest, diagnostics, _ = references
            self.seed = manifest["settings"]["seed"]
            np.testing.assert_array_equal(diagnostics["sensor_ids"], array.sensor_ids)
            np.testing.assert_allclose(diagnostics["source_m"], array.source_position_m, atol=1e-15, rtol=0)
            with np.load(s2 / "clean" / f"{case}.npz") as saved:
                np.testing.assert_array_equal(saved["sensor_ids"], array.sensor_ids)
                np.testing.assert_array_equal(saved["t_s"], np.arange(SAMPLES) / FS)
                np.testing.assert_allclose(saved["matched_static_ac_T"], clean_ac, rtol=1e-9, atol=1e-25)
                np.testing.assert_allclose(saved["static_offset_T"], dc, rtol=0, atol=1e-21)
                clean_ac, dc = saved["matched_static_ac_T"], saved["static_offset_T"]
            path = s2 / "raw_noise" / f"{case}_main_noise_T.npy"
            if self.kind == "auto":
                self.kind = "archived_noise" if path.is_file() else "deterministic_replay"
            if self.kind == "archived_noise":
                archive = read_json(path.parent / "noise_manifest.json")
                [entry] = [item for item in archive["files"] if item["file"] == path.name]
                if entry["unit"] != "T" or input_hashes.get(path) != entry["sha256"]:
                    raise ValueError(f"Original noise hash or unit mismatch: {path}")
                self.array = np.load(path, mmap_mode="r")
                if (self.array.shape != (manifest["settings"]["main_trials"], CHANNELS, SAMPLES)
                        or list(self.array.shape) != entry["shape"] or self.array.dtype.str != entry["dtype"]):
                    raise ValueError(f"Original noise dimensions or dtype mismatch: {path}")
                np.testing.assert_array_equal(archive["sensor_order"], array.sensor_ids)
                for row in read_csv(path.parent / "noise_index.csv"):
                    if row["case"] == case and int(row["draw_id"]) == -1:
                        trial, index = int(row["trial_id"]), int(row["row_index_zero_based"])
                        if (row["file"] != path.name or row["noise_id"] != self.id(trial)
                                or trial in self.noise_rows or not 0 <= index < len(self.array)):
                            raise ValueError(f"Invalid noise mapping {row}")
                        self.noise_rows[trial] = index
                if set(self.noise_rows) != set(range(len(self.array))) or len(set(self.noise_rows.values())) != len(self.array):
                    raise ValueError("Noise index does not uniquely cover the archived trials")
            elif self.kind == "deterministic_replay" and np.__version__ != manifest["software"]["numpy"]:
                raise ValueError(f"S2 noise replay needs NumPy {manifest['software']['numpy']}; got {np.__version__}")
            if settings["trials"] > manifest["settings"]["main_trials"]:
                raise ValueError("Requested more paired trials than the S2 reference archive")
        self.clean = center_filter(clean_ac + dc[:, None], WINDOW)

    def id(self, trial):
        if self.kind == "independent":
            return f"s4/c{self.case_id}/main/{trial}"
        return f"c{self.case_id}/main/{trial}"

    def record(self, trial):
        if self.array is not None:
            noise = center_filter(self.array[self.noise_rows[trial]], WINDOW)
        else:
            _, noise = make_noise(self.seed, self.case_id, -1, trial, CHANNELS, SAMPLES, WINDOW)
        if not np.isfinite(noise).all():
            raise FloatingPointError("Nonfinite analyzed noise")
        return self.clean + noise


def regularize(gram, reg):
    return gram + reg * np.trace(gram, axis1=-2, axis2=-1)[..., None, None] * np.eye(3)


def inverse_trace(gram, reg):
    return np.trace(np.linalg.pinv(regularize(gram, reg)), axis1=-2, axis2=-1)


@dataclass
class LeadBlock:
    lead: np.ndarray
    vectors: np.ndarray
    noise: dict

    def gram(self, inv_C):
        projected = (inv_C @ self.lead).reshape(self.lead.shape[0], -1, 3).transpose(1, 0, 2)
        return np.einsum("nmi,nmj->nij", self.vectors, projected)

    def power(self, inv_C, reg):
        return inverse_trace(self.gram(inv_C), reg) / self.noise[reg]


def prepare_grid(grid, array, weights, regs, chunk):
    axes = array.local_axes
    directions = (axes[:, 1], axes[:, 1] * weights[:, 1:2], np.einsum("ma,maj->mj", weights, axes))
    result = {name: [] for name in MODELS}
    for start in range(0, len(grid), chunk):
        raw = raw_leadfield(array.positions_m, grid[start:start + chunk])
        for model, direction in zip(MODELS, directions):
            lead = np.ascontiguousarray(np.einsum("mi,mnij->mnj", direction, raw).reshape(CHANNELS, -1))
            vectors = lead.reshape(CHANNELS, -1, 3).transpose(1, 0, 2)
            gram = np.einsum("nmi,nmj->nij", vectors, vectors)
            result[model].append(LeadBlock(lead, vectors, {reg: inverse_trace(gram, reg) for reg in regs}))
    return result


def power_map(blocks, inv_C, reg):
    return np.concatenate([block.power(inv_C, reg) for block in blocks])


def locate(power, grid, source, eta):
    if not np.isfinite(power).all() or power.max() <= 0:
        raise FloatingPointError("Nonfinite power or a nonpositive peak")
    peak = int(np.argmax(power))
    cut = eta * power[peak]
    keep = power > cut
    point = power[keep] @ grid[keep] / power[keep].sum()
    if not np.isfinite(point).all():
        raise FloatingPointError("Nonfinite centroid")
    return (dict(zip(("centroid_x_m", "centroid_y_m", "centroid_z_m"), point))
            | dict(zip(("peak_x_m", "peak_y_m", "peak_z_m"), grid[peak]))
            | {"error_mm": float(np.linalg.norm(point - source) * 1000),
               "peak_error_mm": float(np.linalg.norm(grid[peak] - source) * 1000),
               "support_count": int(keep.sum()), "support_fraction": float(keep.mean()),
               "threshold_ties": int(np.count_nonzero(power == cut))})


OUTCOME_FIELDS = ("centroid_x_m", "centroid_y_m", "centroid_z_m", "peak_x_m", "peak_y_m", "peak_z_m",
                  "error_mm", "peak_error_mm", "support_count", "support_fraction", "threshold_ties")


def spectrum(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    ratio = np.divide(singular[..., -1], singular[..., 0],
                      out=np.zeros(singular.shape[:-1]), where=singular[..., 0] > 0)
    rank = (singular > singular[..., :1] * RANK_TOL).sum(axis=-1)
    return singular, ratio, rank


def matrix_diagnostics(data, matrices, grid, prepared, inverses, case, source):
    covariance_rows, lead_rows = [], []
    for reg, inv_C in inverses.items():
        loaded = data + reg * np.trace(data) / len(data) * np.eye(len(data))
        for state, mat in (("unregularized", data), ("regularized", loaded)):
            singular, ratio, rank = spectrum(mat)
            covariance_rows.append({"case": case, "trial_id": 0, "matrix": state, "lambda": reg,
                                    "singular_max_T2": singular[0], "singular_min_T2": singular[-1],
                                    "numerical_rank": int(rank), "ratio": float(ratio),
                                    "condition": float(1 / ratio) if rank == len(data) else "singular_at_rank_tolerance"})
        matrices[f"{case}_lambda_{reg:g}_covariance_loaded_svd"] = np.linalg.svd(loaded, compute_uv=False)
    matrices[f"{case}_covariance_unloaded_svd"] = np.linalg.svd(data, compute_uv=False)
    radial = grid / np.linalg.norm(grid, axis=1, keepdims=True)
    source_index = int(np.argmin(np.linalg.norm(grid - source, axis=1)))
    markers = {source_index: "true_source", 0: "first_grid_point", len(grid)//2: "middle_grid_point"}
    for model, blocks in prepared.items():
        # Audit all coarse-grid points for one preselected noise realization.
        lead = np.concatenate([block.vectors for block in blocks])
        projected = np.einsum("nmi,ni->nm", lead, radial)
        residual = np.linalg.norm(projected, axis=1) / np.linalg.norm(lead, axis=(1, 2))
        prefix = f"{case}_{model}"
        matrices[f"{prefix}_radial_residual"] = residual
        matrices[f"{prefix}_lead_svd"], ratio, rank = spectrum(lead)
        for reg, inv_C in inverses.items():
            gram = np.concatenate([block.gram(inv_C) for block in blocks])
            gram_noise = np.einsum("nmi,nmj->nij", lead, lead)
            _, ratio_raw, rank_raw = spectrum(gram)
            _, ratio_loaded, rank_loaded = spectrum(regularize(gram, reg))
            _, ratio_n, rank_n = spectrum(gram_noise)
            _, ratio_nl, rank_nl = spectrum(regularize(gram_noise, reg))
            suffix = f"_lambda_{reg:g}"
            for metric, values in (("data_gram_ratio", ratio_raw), ("loaded_data_gram_ratio", ratio_loaded),
                                   ("noise_gram_ratio", ratio_n), ("loaded_noise_gram_ratio", ratio_nl)):
                matrices[prefix + suffix + "_" + metric] = values
            for idx, name in markers.items():
                lead_rows.append({"case": case, "trial_id": 0, "model": model, "lambda": reg,
                                  "grid_index": idx, "location": name, "radial_residual": residual[idx],
                                  "lead_ratio": ratio[idx], "lead_rank": rank[idx],
                                  "data_gram_ratio": ratio_raw[idx], "data_gram_rank": rank_raw[idx],
                                  "loaded_data_gram_ratio": ratio_loaded[idx], "loaded_data_gram_rank": rank_loaded[idx],
                                  "noise_gram_ratio": ratio_n[idx], "noise_gram_rank": rank_n[idx],
                                  "loaded_noise_gram_ratio": ratio_nl[idx], "loaded_noise_gram_rank": rank_nl[idx]})
    return covariance_rows, lead_rows


def check_power(data, covs, prepared, grid, source, case, references, obs):
    checks = []
    for reg in covs:
        legacy = LCMVSolver(reg=reg)
        legacy.fit_cov(data)
        np.testing.assert_allclose(covs[reg], legacy.inv_C, rtol=2e-10, atol=1e-3)
        for name, blocks in prepared.items():
            lead = np.concatenate([block.lead for block in blocks], axis=1)
            original_noise = legacy.prepare_noise_trace(lead)
            np.testing.assert_allclose(np.concatenate([block.noise[reg] for block in blocks]),
                                       original_noise, rtol=2e-10, atol=0)
            original = legacy.predict_power(lead, noise_trace=original_noise)
            power = power_map(blocks, covs[reg], reg)
            np.testing.assert_allclose(power, original, rtol=2e-10, atol=0)
            point = locate(power, grid, source, ETA)
            np.testing.assert_allclose([point[f"centroid_{axis}_m"] for axis in "xyz"], centroid(original, grid),
                                       rtol=0, atol=1e-12)
            archived_error_delta = None
            if reg == REG and references is not None:
                archived_error_delta = check_trial_against_s2(point, case, 0, name, references, obs)
            checks.append({"case": case, "model": name, "lambda": reg,
                           "max_relative_power_difference": float(np.max(np.abs((power - original) / original))),
                           "s2_error_abs_difference_mm": archived_error_delta})
    return checks


def check_trial_against_s2(point, case, trial, model, references, obs):
    row = references[2][case, trial, model]
    if row["status"] != "ok" or row["noise_id"] != obs.id(trial):
        raise ValueError(f"S2 reference absent or unpaired for {case}, {trial}, {model}")
    for axis in "xyz":
        np.testing.assert_allclose(point[f"centroid_{axis}_m"], float(row[f"estimated_{axis}_m"]), atol=1e-10, rtol=0)
    delta = abs(point["error_mm"] - float(row["error_mm"]))
    if delta > 1e-7:
        raise ValueError(f"S2 same-noise baseline mismatch: {delta} mm")
    return delta


def check_fine_blocks(data, candidates, inv_C, case, spacing):
    """Compare boundary points from every assembled chunk to the unmodified solver."""
    legacy = LCMVSolver(reg=REG)
    legacy.fit_cov(data)
    results = []
    for model, blocks in candidates.items():
        leads, powers = [], []
        for block in blocks:
            lead = block.lead.reshape(CHANNELS, -1, 3)
            selected = np.unique([0, lead.shape[1] - 1])
            leads.append(lead[:, selected].reshape(CHANNELS, -1))
            powers.extend(block.power(inv_C, REG)[selected])
        reference = legacy.predict_power(np.concatenate(leads, axis=1))
        np.testing.assert_allclose(powers, reference, rtol=2e-10, atol=0)
        results.append({"case": case, "grid_mm": spacing, "model": model,
                        "boundary_points_checked": len(powers),
                        "relative_power_difference": float(np.max(np.abs(powers - reference) / reference))})
    return results


def grid_set(parameters, source, use_2mm):
    grids = {spacing: paper_grid(parameters | {"GRID_SPACING": spacing / 1000})
             for spacing in ((8, 4, 2) if use_2mm else (8, 4))}
    if len(grids[8]) != 994:
        raise ValueError("Original 8 mm grid does not have 994 points")
    previous = set()
    for spacing, grid in grids.items():
        integer_mm = np.round(grid * 1000).astype(int)
        keys = set(map(tuple, integer_mm))
        if len(keys) != len(grid) or not len(previous) < len(keys) or not previous <= keys:
            raise ValueError(f"Nonunique or nonnested {spacing} mm grid")
        if tuple(np.round(source * 1000).astype(int)) not in keys:
            raise ValueError(f"True source missing at {spacing} mm")
        previous = keys
    return grids


def prepare_observations(case, geometry, bloch, field, comsol_history, settings, s2, refs, hashes):
    local = geometry.project(field)
    op = bloch.operating_points(local)
    width_audit = audit_linewidth(geometry, CASES.index(case), op.width, comsol_history)
    if not op.converged.all() or width_audit["status"] != "pass":
        raise ValueError(f"Original working points not reproduced for {case}")
    weights = static_weights(local, op.width, op.rate, bloch, bloch.signed_reference(op.rate))
    checked = check_static_weights(local, op.width, weights)
    peak = (weights * geometry.neural_peak_T).sum(axis=1)
    clean = peak[:, None] * np.sin(2*np.pi*SOURCE_HZ*np.arange(SAMPLES)/FS)
    obs = Observations(case, settings, s2, refs, geometry, clean, local[:, 1], hashes)
    evidence = {"noise_source": obs.kind, "noise_seed": obs.seed, "linewidth_audit": width_audit,
                "legacy_cross_axis_channels_checked": checked,
                "fixed_point_residual_max": float(op.relative_residual.max())}
    return obs, weights, evidence


def calculate(settings, s2, hashes):
    parameters, lines = paper_parameters()
    geometry = build_geometry(parameters)
    validate_frame(geometry.local_axes)
    source = geometry.source_position_m
    np.testing.assert_allclose(source, [0.04, 0, 0.072], rtol=0, atol=1e-14)
    np.testing.assert_allclose(geometry.source_direction, [0, -1, 0], rtol=0, atol=1e-14)
    if len(geometry.sensor_ids) != CHANNELS or parameters["DIPOLE_MOMENT"] != 1e-8:
        raise ValueError("Original channel count or source moment changed")
    grids = grid_set(parameters, source, settings["grid_2mm"])
    refs = None if settings["noise_source"] == "independent" else load_references(s2)
    regs = settings["lambdas"]
    _, comsol_history = archived_results()
    fields, bloch = true_global_fields(geometry), BlochModel(parameters)
    rows, cov_rows, rank_rows, checks, fine_checks, evidence = [], [], [], [], [], {}
    spectra = {"grid_8mm_m": grids[8]}
    for case in CASE_NAMES:
        start = perf_counter()
        spacing_levels = list(grids)
        obs, weights, evidence[case] = prepare_observations(
            case, geometry, bloch, fields[CASES.index(case)], comsol_history, settings, s2, refs, hashes)
        print(f"S4 {case}: {obs.kind}, {settings['trials']} main trials, grids {spacing_levels}", flush=True)
        begin = perf_counter()
        coarse = prepare_grid(grids[8], geometry, weights, regs, settings["chunk_points"])
        grid_times = {8: perf_counter() - begin}
        fine = {}
        for spacing in spacing_levels[1:]:
            begin = perf_counter()
            fine[spacing] = prepare_grid(grids[spacing], geometry, weights, [REG], settings["chunk_points"])
            grid_times[spacing] = perf_counter() - begin
        sweep_times = {"coarse": 0.0} | {f"{g}mm": 0.0 for g in fine}

        for trial in range(settings["trials"]):
            data = obs.record(trial)
            covariance = (data @ data.T) / data.shape[1]
            covs, inverse_errors = {}, {}
            for reg in regs:
                try:
                    covs[reg] = np.linalg.inv(covariance + reg*np.trace(covariance)/CHANNELS*np.eye(CHANNELS))
                except np.linalg.LinAlgError as error:
                    inverse_errors[reg] = str(error)
            if trial == 0:
                if inverse_errors:
                    raise ValueError(f"Preflight covariance inversion failed in {case}: {inverse_errors}")
                checks.extend(check_power(data, covs, coarse, grids[8], source, case, refs, obs))
                for spacing, candidates in fine.items():
                    fine_checks.extend(check_fine_blocks(data, candidates, covs[REG], case, spacing))
                c, l = matrix_diagnostics(covariance, spectra, grids[8], coarse, covs, case, source)
                cov_rows.extend(c)
                rank_rows.extend(l)
            batch_start = perf_counter()
            for model, blocks in coarse.items():
                for reg in regs:
                    config_rows = [("lambda", reg, reg, ETA)]
                    if reg == REG:
                        config_rows += [("threshold", eta, reg, eta) for eta in settings["thresholds"]]
                        if trial < settings["grid_trials"]:
                            config_rows.append(("grid", 8, reg, ETA))
                    current = localize_config(blocks, covs.get(reg), grids[8], source, config_rows, inverse_errors.get(reg))
                    for factor, level, active_reg, eta, point in current:
                        if reg == REG and factor == "lambda" and trial < min(3, settings["trials"]) and refs is not None:
                            check_trial_against_s2(point, case, trial, model, refs, obs)
                        rows.append(make_row(case, trial, model, factor, level, active_reg, eta, 8, obs, grids[8], point))
            sweep_times["coarse"] += perf_counter() - batch_start
            if trial < settings["grid_trials"]:
                for spacing, candidates in fine.items():
                    batch_start = perf_counter()
                    for model, blocks in candidates.items():
                        [(_, _, _, _, point)] = localize_config(blocks, covs.get(REG), grids[spacing], source,
                                                               [("grid", spacing, REG, ETA)], inverse_errors.get(REG))
                        rows.append(make_row(case, trial, model, "grid", spacing, REG, ETA, spacing, obs, grids[spacing], point))
                    sweep_times[f"{spacing}mm"] += perf_counter() - batch_start
        evidence[case].update(grid_points={str(s): len(grids[s]) for s in spacing_levels},
                              prepare_seconds={str(s): t for s, t in grid_times.items()},
                              sweep_seconds_excluding_preflight=sweep_times, total_seconds=perf_counter() - start)
        del coarse, fine
    diagnostics = {"cases": evidence, "source_m": source.tolist(), "source_direction": geometry.source_direction.tolist(),
                   "paper_parameter_lines": lines, "samples": SAMPLES, "analysis_samples": WINDOW, "channels": CHANNELS,
                   "sampling_hz": FS, "source_hz": SOURCE_HZ, "source_moment_Am": parameters["DIPOLE_MOMENT"],
                   "grid_2mm_status": "computed_for_both_fields" if settings["grid_2mm"] else settings["grid_2mm_skip_reason"],
                   "rank_relative_threshold": RANK_TOL, "power_parity": checks,
                   "fine_block_power_parity": fine_checks,
                   "exact_threshold_ties": sum(r["threshold_ties"] or 0 for r in rows),
                   "n_failed": sum(r["status"] != "ok" for r in rows)}
    summary, paired = summarize(rows, settings["bootstrap_replicates"], settings["bootstrap_seed"])
    return rows, summary, paired, cov_rows, rank_rows, spectra, diagnostics


def localize_config(blocks, inv_C, grid, source, configs, failure):
    try:
        if inv_C is None:
            raise FloatingPointError(failure or "Covariance inversion failed")
        power = power_map(blocks, inv_C, configs[0][2])
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        return [(*config, {"status": "failed", "reason": str(error)}) for config in configs]
    results = []
    by_eta = {}
    for config in configs:
        eta = config[3]
        if eta not in by_eta:
            try:
                by_eta[eta] = {"status": "ok", "reason": ""} | locate(power, grid, source, eta)
            except FloatingPointError as error:
                by_eta[eta] = {"status": "failed", "reason": str(error)}
        results.append((*config, by_eta[eta]))
    return results


def make_row(case, trial, model, factor, level, reg, eta, spacing, obs, grid, point):
    fixed = {"case": case, "noise_source": obs.kind, "trial_id": trial, "noise_id": obs.id(trial),
             "model": model, "factor": factor, "level": level, "lambda": reg, "eta": eta,
             "grid_mm": spacing, "n_grid": len(grid)}
    return fixed | dict.fromkeys(OUTCOME_FIELDS) | point


def summarize(rows, reps, seed):
    cells, summary, paired = {}, [], []
    levels = {"lambda": REG, "threshold": ETA, "grid": 8}
    for row in rows:
        key = (row["case"], row["factor"], row["level"])
        trial = cells.setdefault(key, {}).setdefault(row["noise_id"], {})
        if row["model"] in trial:
            raise ValueError(f"Duplicate localization outcome: {key}, {row['noise_id']}")
        trial[row["model"]] = row
    for (case, factor, level), current in sorted(cells.items()):
        if any(set(records) != set(MODELS) for records in current.values()):
            raise ValueError("Trial does not have forced coverage of all models")
        anchor = cells[case, factor, levels[factor]]
        if set(current) != set(anchor):
            raise ValueError(f"Anchor trial mismatch in {case} {factor}")
        info = {"case": case, "factor": factor, "level": level, "n_attempted": len(current),
                "n_grid": next(iter(current.values()))["full"]["n_grid"]}
        for model in MODELS:
            for metric in ("error_mm", "peak_error_mm"):
                samples = [entries[model][metric] for entries in current.values() if entries[model]["status"] == "ok"]
                summary.append(info | {"model": model, "distance": metric, "n_valid": len(samples),
                                      "n_failed": len(current) - len(samples)}
                               | rms_intervals(samples, reps, seed))
            samples = [(trial[model]["error_mm"], anchor[key][model]["error_mm"])
                       for key, trial in current.items()
                       if trial[model]["status"] == anchor[key][model]["status"] == "ok"]
            paired.append(contrast_row(info, model, "level_minus_anchor", samples, reps, seed))
        for left, right in PAIRS:
            samples = [(trial[left]["error_mm"], trial[right]["error_mm"]) for trial in current.values()
                       if trial[left]["status"] == trial[right]["status"] == "ok"]
            paired.append(contrast_row(info, left + "_minus_" + right, "model_RMS_difference", samples, reps, seed))
    return summary, paired


def contrast_row(info, label, contrast, samples, reps, seed):
    return info | {"comparison": label, "contrast": contrast,
                   "n_valid": len(samples), "n_failed": info["n_attempted"] - len(samples)} | rms_intervals(
        samples, reps, seed, contrast=True)

