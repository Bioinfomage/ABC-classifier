# Python scripts

Run in this order (details and run times: [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md)).
All paths, the random seed, the split design and the model settings are defined in `abc_config.py`.

| Order | Script | Purpose |
|---|---|---|
| — | `abc_config.py` | Paths, seed (42), split design, the nine models, primary model |
| — | `abc_utils.py` | Loading, gene-set slicing, metrics, bootstrap 95 % CI, resumable results writing |
| — | `abc_plotstyle.py` | One publication style for all figures (PDF + 600-dpi PNG/TIFF, Okabe–Ito colours) |
| 0 | `01b_export_human_soundlife.py` | Export human B cells (Sound Life) for the cross-species test |
| 1 | `01_build_matrices.py` | Gene sets G1/G2/G3, aligned matrices, unified metadata, **all split files** |
| 2 | `02_stage1_TMS.py` | Stage 1 — Tabula Muris: grouped CV, cell-level CV, TMS test |
| 3 | `03_stage2_GSE334868.py` | Stage 2 — GSE334868: before → adapt → after |
| 3b | `03b_stage2_domain_balanced.py` | Stage 2 with domain-balanced adaptation |
| 4 | `04_stage3_GSE307415.py` | Stage 3 — GSE307415: five model versions + back-checks |
| 5 | `05_stage4_human.py` | Stage 4 — human cross-species test, donor ABC % vs age |
| — | `run_ml_pipeline.py` | Runs stages 2 → 2b → 3 → 4 in sequence with a log file |
| F1 | `00_fig_study_design.py` | Figure 1 (study design) |

Every stage is resumable: results are appended row by row to `../results/*.csv`, and re-running a
script skips finished rows and re-uses saved models.
