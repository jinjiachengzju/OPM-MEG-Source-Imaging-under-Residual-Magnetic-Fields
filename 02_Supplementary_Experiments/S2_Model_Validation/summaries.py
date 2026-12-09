"""RMS localization errors and paired percentile bootstrap intervals for S2."""

from collections import defaultdict

import numpy as np


MODELS = ("ideal", "gain", "full")
COMPARISONS = (("ideal", "full"), ("gain", "full"), ("ideal", "gain"))
COMSOL_CASE = "comsol_theta5deg"


def bootstrap_summary(cells, terms, rng, repetitions):
    """Apply one signed sum of model RMS values to the same resampled records.

    Each term identifies the cell, model, and sign. Calibration and generator
    contrasts can therefore use all required errors from each joint draw.
    """
    attempted = set(cells[0])
    if any(set(cell) != attempted for cell in cells):
        raise ValueError("Paired conditions have different trial IDs")
    groups = defaultdict(list)
    for draw, noise in sorted(attempted):
        distances = [cells[index][draw, noise][model] for index, model, _ in terms]
        if all(value is not None for value in distances):
            groups[draw].append(distances)
    n_valid = sum(map(len, groups.values()))
    n_draws = len({draw for draw, _ in attempted})
    out = {
        "status": "ok" if n_valid == len(attempted) else ("partial" if n_valid else "no_valid_trials"),
        "n_trials": len(attempted), "n_valid": n_valid, "n_failed": len(attempted) - n_valid,
        "n_draws": n_draws, "n_valid_draws": len(groups),
        "estimate_mm": None, "ci_lower_mm": None, "ci_upper_mm": None,
    }
    if not n_valid:
        return out

    signs = np.array([sign for _, _, sign in terms])
    squares = [np.square(group) for group in groups.values()]
    out["estimate_mm"] = float(np.sqrt(np.concatenate(squares).mean(axis=0)) @ signs)
    hierarchical = any(draw >= 0 for draw, _ in attempted)
    if n_valid < 2 or (hierarchical and len(squares) < 2):
        return out

    replicates = []
    for start in range(0, repetitions, 256):
        size = min(256, repetitions - start)
        if hierarchical:
            selected = rng.integers(len(squares), size=(len(squares), size))
            sums = np.zeros((size, len(terms)))
            counts = np.zeros(size, dtype=int)
            # Each occurrence of a selected draw gets its own inner resample.
            for draw_indices in selected:
                for i, group in enumerate(squares):
                    use = draw_indices == i
                    indices = rng.integers(len(group), size=(int(use.sum()), len(group)))
                    sums[use] += group[indices].sum(axis=1)
                    counts[use] += len(group)
            mean_squares = sums / counts[:, None]
        else:
            [group] = squares
            indices = rng.integers(len(group), size=(size, len(group)))
            mean_squares = group[indices].mean(axis=1)
        replicates.append(np.sqrt(mean_squares) @ signs)
    out["ci_lower_mm"], out["ci_upper_mm"] = np.percentile(np.concatenate(replicates), [2.5, 97.5]).tolist()
    return out


def organize_trials(rows):
    cells = defaultdict(dict)
    for row in rows:
        cell = (row["case"], row["generator"], row["calibration"], row["level"])
        key = (row["draw_id"], row["noise_id"])
        trial = cells[cell].setdefault(key, {})
        if row["model"] in trial:
            raise ValueError(f"Duplicate localization record in {cell} for {key}")
        value = row["error_mm"] if row["status"] == "ok" else None
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"Invalid localization distance in {cell} for {key}")
        trial[row["model"]] = value

    for cell in cells.values():
        if any(set(trial) != set(MODELS) for trial in cell.values()):
            raise ValueError("Each trial must record the three models, including failures")
    return cells


def summarize(rows, seed, repetitions):
    cells = organize_trials(rows)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 307]))
    tables = {name: [] for name in ("model_summary", "paired_effects", "calibration_summary",
                                   "generator_contrasts", "calibration_absolute_changes",
                                   "generator_absolute_changes")}
    for key, cell in sorted(cells.items()):
        case, generator, kind, level = key
        identity = dict(case=case, generator=generator, calibration=kind, level=level)
        baseline = None
        change_identity = identity
        if case == COMSOL_CASE and generator == "dynamic_bloch":
            axis = "field_bias" if kind == "nominal" else kind
            baseline_key = (case, generator, "orientation" if axis == "orientation" else "nominal", 0.0)
            baseline = cells[baseline_key]
            change_identity = identity | {"calibration": axis, "level_unit": "deg RMS" if axis == "orientation" else "nT"}

        for model in MODELS:
            stats = bootstrap_summary([cell], [(0, model, 1)], rng, repetitions)
            tables["model_summary"].append(identity | {"model": model, "statistic": "RMS"} | stats)
            if baseline is not None:
                change = bootstrap_summary([cell, baseline], [(0, model, 1), (1, model, -1)], rng, repetitions)
                tables["calibration_absolute_changes"].append(
                    change_identity | {"model": model, "statistic": "change_in_RMS"} | change)
        for left, right in COMPARISONS:
            label = {"comparison": f"{left}_minus_{right}", "statistic": "difference_of_RMS"}
            stats = bootstrap_summary([cell], [(0, left, 1), (0, right, -1)], rng, repetitions)
            tables["paired_effects"].append(identity | label | stats)
            if baseline is not None:
                terms = [(0, left, 1), (0, right, -1), (1, left, -1), (1, right, 1)]
                change = bootstrap_summary([cell, baseline], terms, rng, repetitions)
                tables["calibration_summary"].append(change_identity | label | stats | {
                    f"change_{name}": value for name, value in change.items()})

        if generator == "dynamic_bloch" and kind == "nominal":
            matched = cells[case, "matched_static", kind, level]
            for model in MODELS:
                change = bootstrap_summary([cell, matched], [(0, model, 1), (1, model, -1)], rng, repetitions)
                tables["generator_absolute_changes"].append(
                    {"case": case, "model": model, "statistic": "change_in_RMS"} | change)
            for left, right in COMPARISONS:
                terms = [(0, left, 1), (0, right, -1), (1, left, -1), (1, right, 1)]
                change = bootstrap_summary([cell, matched], terms, rng, repetitions)
                tables["generator_contrasts"].append(
                    {"case": case, "comparison": f"{left}_minus_{right}",
                     "statistic": "change_in_RMS_difference"} | change)
    return tables
