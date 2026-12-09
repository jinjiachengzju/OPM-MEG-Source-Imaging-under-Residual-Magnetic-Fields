"""I/O and paired RMS statistics for S4."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
WORKSPACE = DATA.parent
S2 = DATA / "s2_model_validation"
MODELS = ("ideal", "gain", "full")
PAIRS = (("gain", "full"), ("ideal", "full"), ("ideal", "gain"))


def filesystem_path(path):
    path = Path(path).absolute()
    if os.name == "nt" and len(str(path)) >= 248:
        return "\\\\?\\" + str(path)
    return path


def unique(directory, pattern):
    candidates = sorted(directory.glob(pattern))
    if len(candidates) != 1:
        raise ValueError(f"Expected one {pattern} in {directory}, found {len(candidates)}")
    return candidates[0]


def read_csv(path):
    with open(filesystem_path(path), encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    with open(filesystem_path(path), "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rms_intervals(trials, repetitions, seed, contrast=False):
    """Rows are paired trials. Differences subtract the two column RMS values."""
    values = np.asarray(trials, dtype=float)
    count = len(values)
    if not count:
        return {"rms_mm": None, "ci_lower_mm": None, "ci_upper_mm": None}
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Localization distances must be finite and nonnegative")
    squares = values**2
    rng = np.random.default_rng(seed)

    def statistic(squared, axis):
        rms = np.sqrt(squared.mean(axis=axis))
        return rms[..., 0] - rms[..., 1] if contrast else rms

    point = float(statistic(squares, 0))
    low = high = None
    if count > 1:
        replicates = []
        for start in range(0, repetitions, 256):
            ids = rng.integers(count, size=(min(256, repetitions - start), count))
            replicates.append(statistic(squares[ids], 1))
        low, high = np.percentile(np.concatenate(replicates), [2.5, 97.5]).tolist()
    return {"rms_mm": point, "ci_lower_mm": low, "ci_upper_mm": high}

