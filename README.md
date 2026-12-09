# OPM-MEG Source Imaging under Residual Magnetic Fields

## Overview

This repository accompanies *Simulation of Magnetoencephalography Source Imaging under Residual Magnetic Fields: Bloch-Equation-Based OPM Response Modeling*. The study uses a 128-channel optically pumped magnetometer (OPM) array to examine how residual fields and gradients affect magnetoencephalography (MEG) source localization, waveform recovery, and signal-to-noise ratio. It compares the **ideal**, **gain corrected**, and **fully corrected** forward models. The repository contains simulation and analysis code, saved numerical results, plotting sources, figure exports, supplementary statistics, and the COMSOL shield model and field exports.

## Repository Structure

```text
.
├── 01_Main_Text_Experiments/
│   ├── Figure_02/
│   ├── Figure_03/
│   ├── Figure_04/
│   ├── Figure_05/
│   ├── Figure_06/
│   └── Shared_Code/
│       └── src/
├── 02_Supplementary_Experiments/
│   ├── S1_Bloch_Validation/
│   ├── S2_Model_Validation/
│   ├── S3_Numerical_Reliability/
│   └── Table_S1_Statistics/
├── 03_COMSOL_Models/
│   └── convert_environment/
└── README.md
```

Main-text figure folders contain a `Figures/` subfolder with the submitted composite. [Shared code](01_Main_Text_Experiments/Shared_Code/src) implements the Bloch response, forward models, and linearly constrained minimum variance (LCMV) solver.

## Main Text Experiments

Figure 1 is an OPM schematic drawn in Adobe Illustrator and uses no numerical simulations or experimental data.

| Figure | Simulation and plotting sources | Saved results |
| --- | --- | --- |
| [2](01_Main_Text_Experiments/Figure_02/Figures/figure2.png) | [`Fig2a_simulation_geometry.m`](01_Main_Text_Experiments/Figure_02/fig2a/Fig2a_simulation_geometry.m) defines the sensor array and dipole. [`fig2b.nb`](01_Main_Text_Experiments/Figure_02/fig2b/fig2b.nb) calculates and plots the radial magnetic field. | [Geometry exports](01_Main_Text_Experiments/Figure_02/fig2a) and the [field panel](01_Main_Text_Experiments/Figure_02/fig2b/fig2b.pdf). |
| [3](01_Main_Text_Experiments/Figure_03/Figures/figure3.png) | [`fig3abc.py`, `fig3d.py`, and `fig3e.py`](01_Main_Text_Experiments/Figure_03/Code) run the field and gradient sweeps. The Wolfram notebook draws the maps and 1 cm boundary. The MATLAB scripts plot the fixed-gradient and fixed-field sweeps. | Root-mean-square (RMS) centroid error and trial-error standard deviation from 500 trials per condition. Each folder includes the sweep CSV and its plot source. [Panels (a)–(c)](01_Main_Text_Experiments/Figure_03/fig3abc) · [Panel (d)](01_Main_Text_Experiments/Figure_03/fig3d) · [Panel (e)](01_Main_Text_Experiments/Figure_03/fig3e) |
| [4](01_Main_Text_Experiments/Figure_04/Figures/figure4.png) | [`fig4.py`](01_Main_Text_Experiments/Figure_04/Code/fig4.py) computes and plots LCMV power at 0, 4, 8, and 12 nT with a 10 nT/m gradient. | [NPZ with mean maps, slice centroids, and trial-level 3D localization errors](01_Main_Text_Experiments/Figure_04/02_typical_xy_power_maps_Gzz10_Bres0_4_8_12_M128_K500_BluePurpleToOrangeRed.npz). The 3D errors also support Table S1. |
| [5](01_Main_Text_Experiments/Figure_05/Figures/figure5.png) | The COMSOL model provides the geometry for panel (a). The MATLAB field plot uses the COMSOL export for panel (b). `fig5c.py`, `fig5c_statistics.py`, and `fig5c_plot.py` generate, summarize, and plot the localization trials. `fig5def.py` handles waveform recovery. [Python sources](01_Main_Text_Experiments/Figure_05/Code) | Panel (c) uses the [RMS summary with 95% bootstrap intervals](01_Main_Text_Experiments/Figure_05/06_COMSOL_theta5deg_LocalizationError_local_summary.csv). Earlier arithmetic-mean summaries document the historical analysis. The [`IllustratorReady_v7` data and exports](01_Main_Text_Experiments/Figure_05) include waveform trials and panels (d)–(f). |
| [6](01_Main_Text_Experiments/Figure_06/Figures/figure6.png) | [`fig6data.py` and `fig6plot.py`](01_Main_Text_Experiments/Figure_06/Code) calculate and plot effective signal, filtered noise, and array-level SNR. | [Sweep CSV and two-panel PDF](01_Main_Text_Experiments/Figure_06) for 0–20 nT at 10 nT/m. The reported SNR averages the trial-level values in decibels. |

## Supplementary Experiments

| Item | Entry points | Submission data and supporting records |
| --- | --- | --- |
| [Figure S1](02_Supplementary_Experiments/S1_Bloch_Validation/Figures/Figure_S1.pdf) | `run_s1.py` and `plot_s1.py` | [`s1_full`](02_Supplementary_Experiments/S1_Bloch_Validation/runs/s1_full) contains operating points, transfer functions, and small-signal linearity results across four field conditions. |
| [Figure S2](02_Supplementary_Experiments/S2_Model_Validation/Figures/Figure_S2.pdf) | `run_s2.py`, `summaries.py`, and `plot_s2.py` | Plot from [`submission_rms`](02_Supplementary_Experiments/S2_Model_Validation/runs/submission_rms) for the generator, field-bias, and orientation comparisons. [`formal_200_boot10000`](02_Supplementary_Experiments/S2_Model_Validation/runs/formal_200_boot10000) holds the underlying trials, clean signals, noise arrays, and earlier mean-based summaries. |
| [Figure S3](02_Supplementary_Experiments/S3_Numerical_Reliability/Figures/Figure_S3.pdf) | `run_s4.py`, `complete_s3_grid.py`, and `draw.py` | Plot from [`formal_rms_grid_completed`](02_Supplementary_Experiments/S3_Numerical_Reliability/runs/formal_rms_grid_completed) for the regularization, grid spacing, and centroid threshold tests. [`formal_rms`](02_Supplementary_Experiments/S3_Numerical_Reliability/runs/formal_rms) is the base run before the 4 nT case was extended to 2 mm. |
| Table S1 | `run_s4.py` in audit mode, with `archive.py` and `common.py` | [`table_s1.csv`](02_Supplementary_Experiments/Table_S1_Statistics/table_s1.csv) and [`S4_paired_rms.tex`](02_Supplementary_Experiments/Table_S1_Statistics/S4_paired_rms.tex) report RMS and paired differences of RMS, with 95% percentile intervals from 10,000 resamples. The [historical trial records](02_Supplementary_Experiments/Table_S1_Statistics/Historical_Audit) trace the results to Figures 3(d), 4, and 5. |

## COMSOL Models

The [native MPH model](03_COMSOL_Models/five_layer_one_end_closed_shield_v4.mph) contains the geometry, mesh, and saved solution of a five-layer shield modeled with Magnetic Fields, No Currents in COMSOL Multiphysics 6.4 (build 6.4.0.293). The model uses a 50 µT background field at 20° azimuth and −5° elevation (`theta_ax = 5°`).

The [field exports](03_COMSOL_Models/convert_environment) include the `y = 0` plane used by the [Figure 5(b) MATLAB script](03_COMSOL_Models/Magnetic_field_magnitude_distribution_near_the_OPM_array.m), the global field at 128 sensor locations, and the sensor coordinates and axes. `convert_comsol_rowwise_to_local.py` projects the global vector field onto the sensor axes. The saved local field drives Figure 5(c)–(f) and the COMSOL cases in Figures S1–S3. S3 uses observations and noise from S2.

## Software Requirements

The version column describes historical records. The minimum dependency specifications are separate from those records.

| Workflow | Requirements | Recorded versions |
| --- | --- | --- |
| Supplementary Python analyses | Python 3.11 or later per the run documentation. The [requirements file](02_Supplementary_Experiments/S1_Bloch_Validation/requirements.txt) specifies NumPy ≥1.26, SciPy ≥1.11, and Matplotlib ≥3.8. S2 and S3 use the same specifications. | Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1, and Matplotlib 3.11.2 in the formal run manifests. |
| Main-text Python scripts | NumPy, SciPy, pandas, tqdm, and Matplotlib as imported by individual scripts. Several drivers optionally use CuPy with CUDA. | Package and CUDA versions are unrecorded. |
| MATLAB and Wolfram | MATLAB for Figures 2(a), 3(d)–(e), and 5(b). Wolfram notebook support for Figures 2(b) and 3(a)–(c). | MATLAB release unrecorded. The notebooks identify Wolfram 14.1 for 64-bit Windows. |
| COMSOL | COMSOL Multiphysics with access to Magnetic Fields, No Currents to inspect or solve the MPH model. The field CSVs can be read independently. | 6.4, build 6.4.0.293. |

## Usage and Reproduction

### Inspect or redraw saved results

Start with the linked final figure or result folder for each experiment. Use the CSVs for summaries and tabular trials and the NPZ files for maps, signals, and waveform arrays. The S2 noise index identifies records in the associated NPY arrays, which can be accessed with NumPy memory mapping.

Work in a separate copy for operations that write outputs. The Figure 3 notebook accepts the sweep CSV through its file picker. For Figure 3(d)–(e), set MATLAB's working directory to the panel folder containing its CSV. For Figure 5(b), use the folder containing the cut-plane CSV as the working directory when invoking the MATLAB script. For Figure 5(c), pass the linked RMS summary to `fig5c_plot.py` with `--summary-csv` and choose an unused `--output-stem` for the PDF and PNG. `fig6plot.py` locates the sweep CSV alongside the `Code/` directory in the archived layout and writes its exports there.

For supplementary replots, use `--mode plot` and `--input-run` with the saved run in the table above. The entry points are `run_s1.py`, `run_s2.py`, and `run_s4.py` for S1, S2, and S3, respectively. For these drivers, set `--output-dir` to a new subdirectory of the corresponding experiment folder. Restore the layout described below before replotting S1 so the driver can import the shared `src` package.

### Recalculate statistics or run simulations

- **Saved-trial statistics.** For Figure 5(c), use `fig5c_statistics.py` with `--trials-csv` pointing to the Figure 5 localization file ending in `MeanLocalizationError_trials.csv` and `--reference-summary-csv` pointing to its matching summary. Give `--output-summary-csv` a separate destination. For S2, use `run_s2.py --mode rms` with `--input-run` set to `formal_200_boot10000`. For Table S1, use `run_s4.py --mode audit` after restoring the layout below.
- **Restore the simulation layout.** In a separate working directory, copy the main-text `Code/` files into `dataset/scripts/` and `Shared_Code/src/` into `dataset/src/`. Place the experiment data in `dataset/data/fig2/` through `dataset/data/fig6/`, preserving panel subfolders and original basenames. Copy `sensor_B_local_M128_theta5deg.csv` into `dataset/scripts/`. Place the supplementary code, configurations, and needed run folders under `dataset/s1_bloch_validation/`, `dataset/s2_model_validation/`, and `dataset/s3_numerical_reliability/`. Some historical manifests refer to the last directory as `s4_numerical_reliability`.
- **Run in the restored layout.** The main-text drivers expect the restored layout and may append data or create caches under `dataset/`. Start new sweeps in a fresh working copy to keep saved results separate. The S1–S3 drivers provide `--mode full`, `--config`, and `--output-dir`. For S3, `--s2-run` selects the formal S2 run and its saved noise. `complete_s3_grid.py` uses the archived `formal_rms` base run and the S2 path recorded in its manifest. Use the supplied field CSVs for the Python analyses. To recalculate the shield field itself, open the MPH model and use its stored study in COMSOL. Sample the archived sensor locations and the same `y = 0` plane.

The options above were checked against the source. The reconstructed workflows have not been run end to end from this repository.

## Data Integrity and Reproducibility

SHA-256 checks confirmed that the archived research files match their sources. A separate comparison checked the figures and table against the final manuscript and Supplementary Materials. Independent calculations from retained trials reproduced the reported RMS statistics and bootstrap intervals for Figure 5(c), Figures S2–S3, and Table S1. The COMSOL sensor coordinates and global-to-local field projections were also checked against the saved exports. No discrepancies affecting the main scientific conclusions were identified in the audited results.

Figures 3 and 6 retain aggregate data for all conditions. Full trial-level records are missing for most Figure 3 conditions and for Figure 6. Figure 4 retains mean maps and trial localization errors, while the original single-trial power slices are unavailable. Figure 2(b) has no separate numeric field table. The editable Figure 5(a) schematic is unavailable. Exact historical code revisions are missing for some S1–S3 runs. Their manifests document the source hashes. The experiments use `solvers.py`. The role of the retained `solvers（1）.py` remains unverified. Exact historical reruns, the original composite-figure assembly, and a fresh COMSOL solve remain **unverified**.

Four S2 NPY files and the Figure 4 SVG exceed GitHub's 100 MiB limit for regular Git. Git LFS and an external data deposit have yet to be configured for this repository. A release should also review retained file metadata for workstation paths. [GitHub large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## Citation

Jin, Jiacheng, Xiao Yang, Wennuo Jiang, Teng Wu, and Yuanxing Liu. *Simulation of Magnetoencephalography Source Imaging under Residual Magnetic Fields: Bloch-Equation-Based OPM Response Modeling*. Unpublished manuscript.

## License

A public license for the code, data, figures, and model files has yet to be confirmed. Contact the authors for reuse or redistribution permissions.

