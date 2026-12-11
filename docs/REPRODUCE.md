# Reproducing the analysis

All steps run on a single workstation (tested on Windows 11, R 4.5.3, Python 3 via Anaconda).
Approximate run times are for a laptop-class CPU.

Paths are set in one place: **`python/abc_config.py`** (Python) and at the top of each R script.
Edit them once for your machine.

---

## 0. Environments

```bash
conda env create -f environment.yml
conda activate abc-classifier
```

R packages (Seurat v5 workflow): `Seurat`, `SeuratObject`, `harmony`, `scDblFinder`,
`SingleCellExperiment`, `celda` (decontX), `GEOquery`, `rhdf5`, `hdf5r`, `schard`, `babelgene`,
`data.table`, `dplyr`, `ggplot2`, `patchwork`, `Matrix`. Exact versions: `R/sessionInfo_R.txt`.

---

## 1. Preprocessing (R) — one folder per dataset

| Order | Script | Output |
|---|---|---|
| **Tabula Muris Senis** | `R/TMS/` (download → QC → clustering → B-cell annotation → ML export) | `ML_input_split/ABC_{train,test}_{matrix.csv.gz,labels.csv}` |
| **GSE334868** | `R/GSE334868/01_…` → `06_ABC_label_export.R` (QC, doublets, decontX, B-cell re-clustering, ABC label) | `06_GSE334868_ABC_vs_nonABC_allB.rds`, labels CSV |
| **GSE307415** | `R/GSE307415/02_load_demux.R` → `03_QC_decontX_export.R` | `03_GSE307415_F5581_clean.rds`, labels CSV |
| **Human** | `R/shared/00_inspect_human_soundlife.R` (inspection) → `python/01b_export_human_soundlife.py` | `Human_SoundLife_data.npz`, labels |
| **All-gene export** | `R/shared/ML_allgenes_01_export.R` | `ML_allgenes/*_data.mtx` |
| **Orthologues** | `R/shared/ML_allgenes_02_orthologs.R` | `mouse_human_orthologs_1to1.csv` |

The export script checks that the exported Tabula Muris values are identical to the original
2,000-gene ML input (maximum absolute difference must be 0).

---

## 2. Machine learning (Python) — run in order

| Script | What it does | Time |
|---|---|---|
| `python/01_build_matrices.py` | Builds gene sets G1/G2/G3, aligns all matrices, unified metadata, **writes all split files** | ~4 min |
| `python/02_stage1_TMS.py` | Stage 1: 9 models × 3 gene sets; CV grouped by library, CV by cell, TMS test | ~1.5 h |
| `python/03_stage2_GSE334868.py` | Stage 2: before → adapt (P2) → after on P1, P3, TMS test | ~1 h |
| `python/03b_stage2_domain_balanced.py` | Stage 2 with domain-balanced adaptation | ~30 min |
| `python/04_stage3_GSE307415.py` | Stage 3: five model versions on GSE307415 P1/P3 + back-checks | ~1.5–2 h |
| `python/05_stage4_human.py` | Stage 4: human cross-species test, subset false calls, donor ABC % vs age | ~1.5–2 h |
| `python/run_ml_pipeline.py` | Runs Stage 2 → 2b → 3 → 4 unattended, with a log file | ~3.7 h total |
| `python/06_model_ranking.py` | Model ranking over five external tests; heatmaps; before/after plots | < 1 min |
| `python/07_roc_pr_curves.py` | ROC / PR curves from saved predictions | ~5–10 min |
| `R/ML_allgenes_03_TMS_age_sex.R` → `python/08_tms_age_sex.py` | True TMS age/sex; young vs aged check | ~3 min |
| `python/09_stage5_abc_genes.py` | Stage 5: ABC-associated genes per dataset | ~3 min |
| `python/10_benchmark_celltypist.py` (+ `--human-full`) | CellTypist baseline on the same test cells (`pip install celltypist`) | ~3 min |
| `python/00_fig_study_design.py` | Figure 1 (study design) | < 1 min |

Every stage script is **resumable**: results are appended row by row to `results/*.csv`; re-running
skips finished rows and re-uses saved models.

Shared modules: `abc_config.py` (paths, seed, split design, models), `abc_utils.py` (loading,
metrics, bootstrap CI, results writing), `abc_plotstyle.py` (figure style).

---

## 3. Outputs

| Folder | Content | In repository |
|---|---|---|
| `results/` | `stage{1..4}_results.csv` (all metrics + 95 % CI), `model_ranking_*.csv/.tex`, `curve_auc_summary.csv`, `tms_*_age_sex.csv`, `benchmark_celltypist.csv`, `stage5/` gene tables, subset table, `dataset_split_summary.csv`, `build_manifest.json`, `pipeline_log.txt` | ✅ |
| `splits/` | Cell IDs of every part | ✅ |
| `features/` | Gene-set lists and orthologue table | ✅ |
| `figures/` | Vector PDF + 600-dpi PNG | ✅ |
| `results/stage4_donor_level.csv`, human cell IDs | Per-donor age/sex and cell IDs of the controlled-access Sound Life cohort | ❌ (controlled access) |
| `ML_allgenes/processed/models/` | Fitted models (`.joblib`) | ❌ (size) |
| `ML_allgenes/processed/predictions/` | Per-cell predictions | ❌ (size) — available on request |

---

## Notes

- Spyder users: run figure scripts from Anaconda Prompt (`python python\07_roc_pr_curves.py`);
  Spyder's console can crash while saving 600-dpi figures. TIFF output is off by default because
  LZW-compressed TIFF crashes some Anaconda builds on Windows.
- Windows: module file names are case-sensitive for Python imports (`abc_config.py`, lower case).
