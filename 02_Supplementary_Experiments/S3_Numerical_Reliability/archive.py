"""Reconcile historical RMS, paired contrasts and the Figure 4 marker."""
import numpy as np

from common import DATA, MODELS, PAIRS, read_csv, rms_intervals, unique, write_csv

FIG3 = DATA / "data" / "fig3" / "fig3d"
FIG4 = DATA / "data" / "fig4"
FIG5 = DATA / "data" / "fig5"
CASES = {
    "bres_0_nT": "0 nT + gradient",
    "bres_4_nT": "4 nT + gradient",
    "bres_8_nT": "8 nT + gradient",
    "bres_12_nT": "12 nT + gradient",
    "comsol_theta5deg": "COMSOL",
}
LEGACY = dict(zip(MODELS, ("ideal", "gain", "true")))
MAIN_TABLE_CASES = ("bres_0_nT", "bres_4_nT", "comsol_theta5deg")


def paths():
    return (
        unique(FIG3, "04*.csv"),
        unique(FIG4, "*typical_xy_power_maps*.npz"),
        unique(FIG5, "*localization_trials*IllustratorReady_v7.csv"),
        unique(FIG5, "*IllustratorReady_v7_summary.csv"),
        unique(FIG5, "*LCMV_centroid*MeanLocalizationError_trials.csv"),
        unique(FIG5, "*LCMV_centroid*MeanLocalizationError_summary.csv"),
    )


def source_evidence():
    """Guard the checked shared-record loops and ordering against source drift."""
    required = {
        "fig3d.py": ("for trial_index in range(batch_size)", "solver.fit_cov(B_analysis_t)",
                     "for name, L_algo", "condition_seed = (", "MC_BATCH_SIZE = 2"),
        "fig4.py": ("solver.fit_cov(analysis_batch[trial_in_batch])", "for model_name in MODEL_KEYS",
                    "trialwise_localization_errors_cm=trialwise_errors_cm", "MC_BATCH_SIZE = 2",
                    "slice_power / slice_peak", "mean_power_display = mean_power_raw / display_peak"),
        "fig5def.py": ("solver.fit_cov(B_analysis_6s_t)", "for name, L_algo in model_leadfields",
                      'errors[name]["centroid"].append(le_centroid_mm)', '"trial_index": np.arange(1, K_TRIALS + 1)'),
    }
    result = {}
    for name, tokens in required.items():
        script = DATA / "scripts" / name
        lines = script.read_text(encoding="utf-8-sig").splitlines()
        result[name] = {}
        for token in tokens:
            matches = [number for number, line in enumerate(lines, 1) if token in line]
            if not matches:
                raise ValueError(f"Recheck archive pairing provenance in {name}: {token}")
            result[name][token] = matches
    return result


def fig5_trials(path):
    trials = sorted(read_csv(path), key=lambda row: int(row["trial_index"]))
    if [int(row["trial_index"]) for row in trials] != list(range(1, 501)):
        raise ValueError(f"Invalid historical trial indices: {path}")
    columns = [f"LE_centroid_{model}_mm" for model in LEGACY.values()]
    return np.array([[float(row[col]) for col in columns] for row in trials])


def read_history(output, repetitions, seed):
    p3, p4, p5, sum5, alternate5, alternate_sum5 = paths()
    evidence = source_evidence()
    history, audits, crosses = {}, [], []
    cached = read_csv(p3)
    with np.load(p4) as file:
        archive_models = file["model_name"].tolist()
        model_ids = [archive_models.index(LEGACY[model]) for model in MODELS]
        coordinates = file["slice_grid_xyz_mm"]
        raw = file["trialwise_localization_errors_cm"]
        fields = file["B_res_nT"].tolist()
        if fields != [0., 4., 8., 12.] or raw.shape != (3, 4, 500) or float(file["GZZ_grad_nT_per_m"]) != 10:
            raise ValueError("Unexpected historical Figure 4 trial axes")
        if int(file["K_TRIALS"]) != 500 or float(file["ETA"]) != 0.5:
            raise ValueError("Unexpected Figure 4 trial count or centroid threshold")
        for i, level in enumerate(fields):
            case = f"bres_{level:g}_nT"
            history[case] = raw[model_ids, i, :].T * 10.0
            [old] = [row for row in cached if float(row["B_res_nT"]) == level
                     and int(row["M_CHANNELS"]) == 128 and float(row["GZZ_grad_nT_per_m"]) == 10]
            if int(old["K_TRIALS"]) != 500 or int(old["N_sources"]) != 994:
                raise ValueError("Unexpected Figure 3(d) baseline")
            for j, model in enumerate(MODELS):
                legacy = LEGACY[model]
                values = history[case][:, j]
                rms = float(np.sqrt(np.mean(values**2)))
                rms_old = float(old[f"LE_centroid_{legacy}"])
                sd_old = float(old[f"STD_centroid_{legacy}"])
                # The old SD is used solely as an archive identity check.
                np.testing.assert_allclose([rms, np.std(values, ddof=0)], [rms_old, sd_old], atol=1e-9, rtol=1e-10)
                audits.append(audit_row(case, model, "Fig3d_RMS", rms_old, rms, rms, p4.name))
                pos = file["estimated_source_xyz_mm"][model_ids[j], i]
                power = file["mean_normalized_power_display"][model_ids[j], i]
                old_mean_map = file["mean_normalized_power_raw"][model_ids[j], i]
                np.testing.assert_allclose(power, old_mean_map / old_mean_map.max(), rtol=1e-12)
                keep = power > 0.5 * power.max()
                calculated = power[keep] @ coordinates[keep] / power[keep].sum()
                np.testing.assert_allclose(calculated, pos, rtol=0, atol=1e-9)
                np.testing.assert_allclose(rms, 10 * file["RMS_localization_error_cm"][model_ids[j], i], atol=1e-9)
                crosses.append({"case": case, "model": model, "cross_x_mm": calculated[0],
                                "cross_y_mm": calculated[1], "cross_z_mm": calculated[2],
                                "coordinate_delta_mm": float(np.linalg.norm(calculated - pos)),
                                "cross_distance_to_true_mm": float(np.linalg.norm(calculated - file["true_source_xyz_mm"])),
                                "shell_trial_rms_mm": rms, "n_trials": 500})
    values = fig5_trials(p5)
    alternate = fig5_trials(alternate5)
    np.testing.assert_allclose(values, alternate, rtol=0, atol=1e-8)
    history["comsol_theta5deg"] = values
    for j, model in enumerate(MODELS):
        old_stat = check_fig5_summary(sum5, model, values[:, j])
        check_fig5_summary(alternate_sum5, model, alternate[:, j])
        audits.append(audit_row("comsol_theta5deg", model, "Fig5c_published_mean", old_stat,
                                float(values[:, j].mean()), float(np.sqrt(np.mean(values[:, j]**2))), p5.name))

    results, trials = [], []
    for case, data in history.items():
        source = "historical_fig5c" if case == "comsol_theta5deg" else "historical_fig4_shell_fig3d_verified"
        k = len(data)
        for i, trial in enumerate(data, 1):
            trials.append({"case": case, "source": source, "trial_index": i, **dict(zip(MODELS, trial))})
        for j, name in enumerate(MODELS):
            results.append({"case": case, "source": source, "comparison": name, "statistic": "RMS",
                            "n_attempted": k, "n_valid": k, "n_failed": 0,
                            **rms_intervals(data[:, j], repetitions, seed)})
        for left, right in PAIRS:
            ids = [MODELS.index(left), MODELS.index(right)]
            results.append({"case": case, "source": source, "comparison": f"{left}_minus_{right}",
                            "statistic": "difference_of_RMS", "n_attempted": k, "n_valid": k, "n_failed": 0,
                            **rms_intervals(data[:, ids], repetitions, seed, contrast=True)})

    write_csv(output / "historical_audit.csv", audits)
    write_csv(output / "fig4_centroid_audit.csv", crosses)
    write_csv(output / "historical_trial_errors.csv", trials)
    write_csv(output / "historical_rms.csv", results)
    main = [row for row in results if row["case"] in MAIN_TABLE_CASES]
    write_csv(output / "table_s1.csv", main)
    write_table(output / "table_s1.tex", main, repetitions)
    (output / "fig4_caption_note.txt").write_text(
        "The black cross denotes the power-weighted centroid above half the peak of the mean "
        "normalized power map in the horizontal slice. Each trial's slice was normalized by "
        "its own slice peak before averaging. The mean map was then normalized by its peak. "
        "The RMS localization error in Figure 3(d) was computed from distances obtained by "
        "localizing each trial separately on the three-dimensional source grid.\n", encoding="utf-8")
    return {"figure3d_rms_sd_checks": 12, "figure4_marker_checks": len(crosses),
            "fig5_archive_max_abs_disagreement_mm": float(np.max(np.abs(values - alternate))),
            "archive_source_lines": evidence}


def audit_row(case, model, historical_metric, published, recomputation, rms, archive):
    return {"case": case, "model": model, "archive": archive, "historical_metric_for_identity_check": historical_metric,
            "historical_reference_mm": published, "recomputed_reference_mm": recomputation,
            "absolute_difference_mm": abs(published - recomputation), "standardized_rms_mm": rms}


def check_fig5_summary(path, model, values):
    rows = read_csv(path)
    legacy = LEGACY[model]
    key = f"MEAN_LE_centroid_{legacy}_mm"
    if key in rows[0]:
        [row] = rows
        old = float(row[key])
        sd = float(row[f"SD_LE_centroid_{legacy}_mm"])
    else:
        raise ValueError(f"Unexpected summary schema: {path.name}")
    np.testing.assert_allclose([values.mean(), values.std(ddof=1)], [old, sd], rtol=1e-9, atol=1e-8)
    return old


def write_table(path, rows, repetitions):
    labels = {"ideal": "ideal", "gain": "gain corrected", "full": "fully corrected",
              "ideal_minus_full": "ideal $-$ fully corrected",
              "gain_minus_full": "gain corrected $-$ fully corrected",
              "ideal_minus_gain": "ideal $-$ gain corrected"}
    buffer = [
        r"\par\addvspace{0.75\baselineskip}", r"\noindent\begin{minipage}{\linewidth}",
        r"\captionsetup{type=table}", r"\centering",
        r"\caption{Historical RMS localization errors and paired RMS differences. "
        r"Each difference subtracts the two model RMS values calculated on the same trials. "
        f"Brackets show pointwise 95\\% percentile bootstrap CIs ({repetitions:,} resamples).}}",
        r"\label{tab:supp_paired_rms}", r"\small", r"\begin{tabular}{llrr}",
        r"\toprule", r"Condition & Model or contrast & $n$ & RMS or difference [95\% CI] (mm) \\",
        r"\midrule",
    ]
    for case in MAIN_TABLE_CASES:
        entries = {row["comparison"]: row for row in rows if row["case"] == case}
        for j, name in enumerate(labels):
            row = entries[name]
            cell = f"{row['rms_mm']:.3f}" + r"\, " + f"[{row['ci_lower_mm']:.3f}, {row['ci_upper_mm']:.3f}]"
            buffer.append(f"{CASES[case] if j == 0 else ''} & {labels[name]} "
                          f"& {row['n_valid']} & " + "$" + cell + "$ " + r"\\")
        if case != MAIN_TABLE_CASES[-1]:
            buffer.append(r"\addlinespace")
    buffer.extend((r"\bottomrule", r"\end{tabular}", r"\end{minipage}\par\addvspace{0.75\baselineskip}"))
    path.write_text("\n".join(buffer) + "\n", encoding="utf-8")

