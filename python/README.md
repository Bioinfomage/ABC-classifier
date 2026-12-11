# Python scripts

Run in this order (details and run times: [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md)).
All paths, the random seed, the split design and the model settings are defined in `abc_config.py`.

**Setup.** Before the first run, edit the paths at the top of `abc_config.py` (`PROC`, `RESULTS`, …) to your
own folders. Every script reads its input and output locations from there, so scripts run unchanged from any
folder. Script 10 additionally needs `pip install celltypist`.

| Order | Script | Purpose |
|---|---|---|
| — | `abc_config.py` | Paths, seed (42), split design, the nine models, primary model |
| — | `abc_utils.py` | Loading, gene-set slicing, metrics, bootstrap 95 % CI, resumable results writing |
| — | `abc_plotstyle.py` | One publication style for all figures (PDF + 600-dpi PNG, Okabe–Ito colours) |
| 0 | `01b_export_human_soundlife.py` | Export human B cells (Sound Life) for the cross-species test |
| 1 | `01_build_matrices.py` | Gene sets G1/G2/G3, aligned matrices, unified metadata, **all split files** |
| 2 | `02_stage1_TMS.py` | Stage 1 — Tabula Muris: grouped CV, cell-level CV, TMS test |
| 3 | `03_stage2_GSE334868.py` | Stage 2 — GSE334868: before → adapt → after |
| 3b | `03b_stage2_domain_balanced.py` | Stage 2 with domain-balanced adaptation |
| 4 | `04_stage3_GSE307415.py` | Stage 3 — GSE307415: five model versions + back-checks |
| 5 | `05_stage4_human.py` | Stage 4 — human cross-species test, donor ABC % vs age |
| — | `run_ml_pipeline.py` | Runs stages 2 → 2b → 3 → 4 in sequence with a log file |
| 6 | `06_model_ranking.py` | Ranks all nine models over the five external tests; heatmap + before/after figures |
| 7 | `07_roc_pr_curves.py` | ROC and precision–recall curves from saved per-cell predictions (no retraining) |
| 8 | `08_tms_age_sex.py` | True TMS age/sex (from `R/ML_allgenes_03_TMS_age_sex.R`); young vs aged check |
| 9 | `09_stage5_abc_genes.py` | Stage 5 — ABC-associated genes per dataset (signature + model attribution) |
| 10 | `10_benchmark_celltypist.py` | Head-to-head with CellTypist `Immune_All_Low` on the same test cells (`--human-full`: all human genes) |
| 11 | `11_export_release.py` | Packages the trained models and the public training pool as a release zip (for GitHub Releases) |
| — | `abc_predict_adapt.py` | **For users:** `predict` ABCs in your own data, or `adapt` the model with your labelled cells; both also list your dataset's conserved / shared / unique ABC genes (stand-alone; needs only the release zip) |
| F1 | `00_fig_study_design.py` | Figure 1 (study design) |

Every stage is resumable: results are appended row by row to `../results/*.csv`, and re-running a
script skips finished rows and re-uses saved models.

**Windows note.** Run figure scripts (06, 07, 09, 00) from Anaconda Prompt rather than inside Spyder:
`python python\07_roc_pr_curves.py`. Spyder's console can crash while saving high-resolution figures,
and LZW-compressed TIFF crashes some Anaconda builds, so TIFF output is off by default.
