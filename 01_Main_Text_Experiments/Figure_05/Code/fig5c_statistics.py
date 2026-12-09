"""Shared Figure 5(c) summary and CSV post-processing for paired trial distances."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


K_TRIALS = 500
N_BOOTSTRAP = 10000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED = 20260602

# PCG64 produces different draws for different index dtypes at the same seed.
# Preserve the original Figure 5 mean stream and the historical RMS stream.
MEAN_BOOTSTRAP_INDEX_DTYPE = np.int32
RMS_BOOTSTRAP_INDEX_DTYPE = np.int64


LEGACY_SUMMARY_COLUMNS = [
    "ENVIRONMENT_NAME",
    "COMSOL_ENV_FILE",
    "COMSOL_THETA_AX_DEG",
    "M_CHANNELS",
    "MEAN_LE_centroid_ideal_mm",
    "SD_LE_centroid_ideal_mm",
    "SEM_LE_centroid_ideal_mm",
    "CI95_LOW_MEAN_LE_centroid_ideal_mm",
    "CI95_HIGH_MEAN_LE_centroid_ideal_mm",
    "MEAN_LE_centroid_gain_mm",
    "SD_LE_centroid_gain_mm",
    "SEM_LE_centroid_gain_mm",
    "CI95_LOW_MEAN_LE_centroid_gain_mm",
    "CI95_HIGH_MEAN_LE_centroid_gain_mm",
    "MEAN_LE_centroid_true_mm",
    "SD_LE_centroid_true_mm",
    "SEM_LE_centroid_true_mm",
    "CI95_LOW_MEAN_LE_centroid_true_mm",
    "CI95_HIGH_MEAN_LE_centroid_true_mm",
    "LOCALIZATION_ERROR_SUMMARY_STATISTIC",
    "LOCALIZATION_ERROR_DISPERSION_STATISTIC",
    "LOCALIZATION_ERROR_CI_METHOD",
    "BOOTSTRAP_N_RESAMPLES",
    "BOOTSTRAP_CONFIDENCE_LEVEL",
    "BOOTSTRAP_SEED",
    "N_sources",
    "K_TRIALS",
    "GRID_SPACING",
    "DIPOLE_MOMENT_Am",
    "ENV_BNORM_MEAN_nT",
    "ENV_BNORM_MIN_nT",
    "ENV_BNORM_MAX_nT",
    "ENV_BNORM_STD_nT",
    "ENV_BX_LOCAL_MEAN_nT",
    "ENV_BY_LOCAL_MEAN_nT",
    "ENV_BZ_LOCAL_MEAN_nT",
    "ENV_MAX_SENSOR_COORD_ERROR_m",
    "ENV_MAX_LOCAL_AXIS_ERROR",
    "ENV_MAX_BNORM_CHECK_ERROR_nT",
    "GROUND_TRUTH_MODEL",
    "BLOCH_Q_CONST",
    "BLOCH_GAMMA_RAD_PER_T",
    "BLOCH_TSE",
    "BLOCH_T2_ALLBUT_RSE",
    "BLOCH_NUCLEAR_SPIN",
    "BLOCH_P0_TARGET",
    "BLOCH_RPUMP_RATE",
    "DELTA_B_HWHM_MODE",
    "DELTA_B_HWHM_EFF_MEAN_nT",
    "DELTA_B_HWHM_EFF_MIN_nT",
    "DELTA_B_HWHM_EFF_MAX_nT",
    "DELTA_B_HWHM_EFF_STD_nT",
    "QP_BASELINE_MEAN",
    "QP_BASELINE_MIN",
    "QP_BASELINE_MAX",
    "RTOTAL_BASELINE_MEAN_PER_S",
    "RTOTAL_BASELINE_MIN_PER_S",
    "RTOTAL_BASELINE_MAX_PER_S",
    "P_PARALLEL_MEAN",
    "P_PARALLEL_MIN",
    "P_PARALLEL_MAX",
    "STEADY_STATE_SOLVER",
    "STEADY_STATE_MAX_ITER",
    "STEADY_STATE_ATOL",
    "STEADY_STATE_RTOL",
    "STEADY_STATE_DAMPING",
    "STEADY_STATE_ITERATIONS_USED",
    "STEADY_STATE_MAX_DELTA_P",
    "STEADY_STATE_MAX_RELATIVE_RESIDUAL",
    "STEADY_STATE_CONVERGED",
    "STEADY_STATE_SOLVE_TIME_S",
    "GI_MEAN",
    "GI_MIN",
    "GI_MAX",
    "GY_MEAN",
    "GX_TO_Y_MEAN",
    "GZ_TO_Y_MEAN",
    "NOISE_MODEL",
    "NOISE_ASD_FT_PER_SQRT_HZ",
    "NOISE_STD_FT_PER_SAMPLE",
    "NOISE_ASD_CONVENTION",
    "FILTER_LOW_HZ",
    "FILTER_HIGH_HZ",
    "FILTER_ORDER",
    "FILTER_METHOD",
    "FILTER_TOTAL_DURATION_S",
    "FILTER_EDGE_BUFFER_S",
    "ANALYSIS_DURATION_S",
    "WAVEFORM_DISPLAY_DURATION_S",
    "N_FILTER_SAMPLES",
    "N_ANALYSIS_SAMPLES",
    "N_WAVEFORM_DISPLAY_SAMPLES",
]


TRIAL_COLUMNS = [
    "trial_index",
    "LE_centroid_ideal_mm",
    "LE_centroid_gain_mm",
    "LE_centroid_true_mm",
    "FILTER_LOW_HZ",
    "FILTER_HIGH_HZ",
    "FILTER_ORDER",
    "FILTER_METHOD",
    "FILTER_TOTAL_DURATION_S",
    "FILTER_EDGE_BUFFER_S",
    "ANALYSIS_DURATION_S",
    "WAVEFORM_DISPLAY_DURATION_S",
    "N_FILTER_SAMPLES",
    "N_ANALYSIS_SAMPLES",
    "N_WAVEFORM_DISPLAY_SAMPLES",
]


MODEL_TRIAL_ERROR_COLUMNS = {
    "ideal": "LE_centroid_ideal_mm",
    "gain": "LE_centroid_gain_mm",
    "true": "LE_centroid_true_mm",
}

STATISTIC_PREFIXES = {
    "mean_mm": "MEAN_",
    "std_mm": "SD_",
    "sem_mm": "SEM_",
    "ci95_low_mm": "CI95_LOW_MEAN_",
    "ci95_high_mm": "CI95_HIGH_MEAN_",
    "rms_mm": "RMS_",
    "rms_ci95_low_mm": "CI95_LOW_RMS_",
    "rms_ci95_high_mm": "CI95_HIGH_RMS_",
}
MODEL_SUMMARY_STAT_COLUMNS = {
    model: {stat: prefix + column for stat, prefix in STATISTIC_PREFIXES.items()}
    for model, column in MODEL_TRIAL_ERROR_COLUMNS.items()
}

RMS_SUMMARY_COLUMNS = [
    columns[key]
    for columns in MODEL_SUMMARY_STAT_COLUMNS.values()
    for key in ("rms_mm", "rms_ci95_low_mm", "rms_ci95_high_mm")
]
RMS_METADATA = {
    "RMS_LOCALIZATION_ERROR_CI_METHOD": (
        "paired_nonparametric_bootstrap_percentile_ci_of_rms"
    ),
    "MEAN_BOOTSTRAP_INDEX_DTYPE": np.dtype(MEAN_BOOTSTRAP_INDEX_DTYPE).name,
    "RMS_BOOTSTRAP_INDEX_DTYPE": np.dtype(RMS_BOOTSTRAP_INDEX_DTYPE).name,
}
SUMMARY_COLUMNS = LEGACY_SUMMARY_COLUMNS + RMS_SUMMARY_COLUMNS + list(RMS_METADATA)


def _bootstrap_confidence_interval(
    values, bootstrap_indices, *, root_mean_square=False,
):
    """Use the same paired resample rows for all models of a statistic."""
    replicates = np.empty(N_BOOTSTRAP, dtype=float)
    batch_size = 256 if root_mean_square else 1000
    for start in range(0, N_BOOTSTRAP, batch_size):
        stop = min(start + batch_size, N_BOOTSTRAP)
        replicates[start:stop] = np.mean(
            values[bootstrap_indices[start:stop]], axis=1
        )

    if root_mean_square:
        np.sqrt(replicates, out=replicates)
        tail_percent = (100.0 - BOOTSTRAP_CONFIDENCE_LEVEL * 100.0) / 2.0
        low, high = np.percentile(
            replicates, [tail_percent, 100.0 - tail_percent]
        )
    else:
        alpha = 1.0 - BOOTSTRAP_CONFIDENCE_LEVEL
        low, high = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def summarize_localization_errors(
    errors,
    model_name,
    mean_bootstrap_indices,
    rms_bootstrap_indices,
):
    """Summarize one model's finite, non-negative trial distances in mm."""
    try:
        errors = np.asarray(errors, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Model {model_name}: localization_error input cannot be converted "
            "to a numeric array."
        ) from exc

    if errors.ndim != 1:
        raise ValueError(
            f"Model {model_name}: localization_error input must be one-dimensional; "
            f"got shape {errors.shape}."
        )
    if errors.size != K_TRIALS:
        raise ValueError(
            f"Model {model_name}: localization_error trial count is {errors.size}; "
            f"expected K_TRIALS={K_TRIALS}."
        )
    if not np.all(np.isfinite(errors)):
        bad_count = int(np.count_nonzero(~np.isfinite(errors)))
        raise ValueError(
            f"Model {model_name}: localization_error contains {bad_count} NaN "
            "or Inf value(s)."
        )
    if np.any(errors < 0.0):
        minimum = float(np.min(errors))
        raise ValueError(
            f"Model {model_name}: localization_error must be non-negative; "
            f"minimum={minimum!r} mm."
        )

    mean_error = float(np.mean(errors))
    std_error = float(np.std(errors, ddof=1))
    sem_error = float(std_error / np.sqrt(errors.size))
    ci_low, ci_high = _bootstrap_confidence_interval(errors, mean_bootstrap_indices)
    squared_errors = errors**2
    rms_error = float(np.sqrt(np.mean(squared_errors)))
    rms_ci_low, rms_ci_high = _bootstrap_confidence_interval(
        squared_errors, rms_bootstrap_indices, root_mean_square=True
    )

    scalar_statistics = {
        "mean_mm": mean_error,
        "std_mm": std_error,
        "sem_mm": sem_error,
        "ci95_low_mm": ci_low,
        "ci95_high_mm": ci_high,
        "rms_mm": rms_error,
        "rms_ci95_low_mm": rms_ci_low,
        "rms_ci95_high_mm": rms_ci_high,
    }
    for statistic_name, value in scalar_statistics.items():
        if not np.isfinite(value):
            raise RuntimeError(
                f"Model {model_name}: statistic {statistic_name} is not finite; "
                f"got {value!r}."
            )
    if not ci_low <= mean_error <= ci_high:
        raise RuntimeError(f"Model {model_name}: the mean falls outside its bootstrap CI.")
    if not rms_ci_low <= rms_error <= rms_ci_high:
        raise RuntimeError(f"Model {model_name}: the RMS falls outside its bootstrap CI.")

    return {
        **scalar_statistics,
        "n_trials": int(errors.size),
    }

def _validate_frame(frame, columns, row_count, name):
    if list(frame.columns) != columns or len(frame) != row_count:
        raise ValueError(f"{name} must have {row_count} rows and the expected columns in order.")
    if frame.isna().any(axis=None):
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"{name} has missing values in {bad}.")
    numeric = frame.select_dtypes(include=[np.number])
    valid = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=0)
    if not valid.all():
        raise ValueError(f"{name} has non-finite values in {numeric.columns[~valid].tolist()}.")


def build_localization_summary(trial_df, summary_row):
    """Calculate both statistics from one row per paired trial and retain run metadata."""
    _validate_frame(trial_df, TRIAL_COLUMNS, K_TRIALS, "Trial CSV")
    ordered_trials = trial_df.sort_values("trial_index")
    if not np.array_equal(ordered_trials["trial_index"], np.arange(1, K_TRIALS + 1)):
        raise ValueError(f"Trial IDs must contain each integer from 1 to {K_TRIALS} once.")

    expected_metadata = {
        "K_TRIALS": K_TRIALS,
        "BOOTSTRAP_N_RESAMPLES": N_BOOTSTRAP,
        "BOOTSTRAP_CONFIDENCE_LEVEL": BOOTSTRAP_CONFIDENCE_LEVEL,
        "BOOTSTRAP_SEED": BOOTSTRAP_SEED,
    }
    for column, expected in expected_metadata.items():
        if summary_row.get(column) != expected:
            raise ValueError(f"Summary {column} must be {expected!r}.")
    for column in TRIAL_COLUMNS[4:]:
        if not ordered_trials[column].eq(summary_row.get(column)).all():
            raise ValueError(f"Trial and summary metadata disagree in {column}.")

    shape = (N_BOOTSTRAP, K_TRIALS)
    mean_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        K_TRIALS, size=shape, dtype=MEAN_BOOTSTRAP_INDEX_DTYPE
    )
    rms_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        K_TRIALS, size=shape, dtype=RMS_BOOTSTRAP_INDEX_DTYPE
    )
    stats_by_model = {}
    row = {**summary_row, **RMS_METADATA}
    for model, trial_column in MODEL_TRIAL_ERROR_COLUMNS.items():
        stats = summarize_localization_errors(
            ordered_trials[trial_column].to_numpy(),
            model,
            mean_indices,
            rms_indices,
        )
        stats_by_model[model] = stats
        for key, column in MODEL_SUMMARY_STAT_COLUMNS[model].items():
            row[column] = stats[key]

    missing = sorted(set(SUMMARY_COLUMNS) - row.keys())
    extra = sorted(row.keys() - set(SUMMARY_COLUMNS))
    if missing or extra:
        raise ValueError(f"Summary schema mismatch; missing={missing}, extra={extra}.")
    summary_df = pd.DataFrame([row], columns=SUMMARY_COLUMNS)
    _validate_frame(summary_df, SUMMARY_COLUMNS, 1, "Summary CSV")
    return summary_df, stats_by_model


def _csv_path(path):
    """Allow the original archive names in deep Windows workspaces."""
    absolute = str(Path(path).resolve())
    if os.name == "nt" and len(absolute) >= 260 and not absolute.startswith("\\\\?\\"):
        if absolute.startswith("\\\\"):
            return "\\\\?\\UNC\\" + absolute[2:]
        return "\\\\?\\" + absolute
    return absolute


def read_localization_csv(path):
    return pd.read_csv(_csv_path(path), float_precision="round_trip")


def write_summary_csv(summary_df, path):
    """Verify a round trip before replacing the destination CSV."""
    destination = Path(path)
    with NamedTemporaryFile(
        dir=_csv_path(destination.parent), suffix=".csv", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        summary_df.to_csv(temporary_path, index=False)
        saved = read_localization_csv(temporary_path)
        _validate_frame(saved, SUMMARY_COLUMNS, 1, "Saved summary CSV")
        pd.testing.assert_frame_equal(saved, summary_df, check_dtype=False, check_exact=True)
        os.replace(temporary_path, _csv_path(destination))
    finally:
        temporary_path.unlink(missing_ok=True)


def summarize_saved_trials(trials_path, reference_summary_path, output_path):
    """Regenerate a complete summary using a matching summary as run metadata."""
    output = os.path.normcase(_csv_path(output_path))
    if output in {
        os.path.normcase(_csv_path(trials_path)),
        os.path.normcase(_csv_path(reference_summary_path)),
    }:
        raise ValueError("The output must be separate from both input archives.")

    trials = read_localization_csv(trials_path)
    reference = read_localization_csv(reference_summary_path)
    if list(reference.columns) == SUMMARY_COLUMNS:
        reference = reference[LEGACY_SUMMARY_COLUMNS]
    _validate_frame(reference, LEGACY_SUMMARY_COLUMNS, 1, "Reference summary CSV")
    summary, stats_by_model = build_localization_summary(
        trials, reference.iloc[0].to_dict()
    )
    mean_columns = [
        column
        for columns in MODEL_SUMMARY_STAT_COLUMNS.values()
        for column in columns.values()
        if column in LEGACY_SUMMARY_COLUMNS
    ]
    np.testing.assert_allclose(
        summary[mean_columns].to_numpy(dtype=float),
        reference[mean_columns].to_numpy(dtype=float),
        rtol=0,
        atol=1e-12,
        err_msg="The recomputed mean statistics disagree with the reference summary.",
    )
    write_summary_csv(summary, output_path)
    return stats_by_model


def main():
    parser = argparse.ArgumentParser(description="Rebuild the Figure 5(c) summary from saved trials.")
    parser.add_argument("--trials-csv", type=Path, required=True)
    parser.add_argument(
        "--reference-summary-csv", type=Path,
        help="Matching Figure 5(c) summary supplying the run metadata. "
             "Defaults to the sibling CSV with _trials replaced by _summary.",
    )
    parser.add_argument("--output-summary-csv", type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference_summary_csv
    if reference is None:
        name = args.trials_csv.name
        if not name.endswith("_trials.csv"):
            parser.error("Specify --reference-summary-csv for a nonstandard trial filename.")
        reference = args.trials_csv.with_name(name.removesuffix("_trials.csv") + "_summary.csv")
    summarize_saved_trials(args.trials_csv, reference, args.output_summary_csv)
    print(f"Mean and RMS summary saved to: {args.output_summary_csv}")


if __name__ == "__main__":
    main()
