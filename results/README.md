# Results

| File | Content |
|---|---|
| `dataset_split_summary.csv` | Cells, ABC counts, high-confidence counts and groups for every dataset part |
| `build_manifest.json` | Seed, gene-set sizes, high-confidence threshold, split design |
| `stage1_results.csv` | Stage 1 — 9 models × 3 gene sets × {CV grouped by library, CV by cell, TMS test} |
| `stage2_results.csv` | Stage 2 — GSE334868 P1/P3 and TMS test: `before`, `after`, `after_domain_balanced` |
| `stage3_results.csv` | Stage 3 — GSE307415 P1/P3 (+ back-checks) for five model versions |
| `stage4_results.csv` | Stage 4 — human cross-species test (annotation and high-confidence labels) |
| `stage4_called_ABC_by_subset.csv` | % of each human B subset called ABC |
| `model_ranking_primary.csv`, `model_ranking_highconf.csv` | Ranking of the nine models over five external tests (mean PR-AUC, mean rank, lift, failures, ties) |
| `model_ranking_primary_G1.tex`, `model_ranking_highconf_G1.tex` | The same ranking as LaTeX tables |
| `model_ranking_inventory.csv` | How every results row was mapped to test / model version / scenario |
| `curve_auc_summary.csv` | AUCs recomputed from the ROC / PR curves (cross-check) |
| `tms_composition_age_sex.csv`, `tms_library_age_sex.csv` | True age / sex composition of the Tabula Muris input |
| `tms_test_by_age.csv` | TMS-only models scored per age group on the TMS test set |
| `benchmark_celltypist.csv` | CellTypist `Immune_All_Low` on the same test cells (incl. human, all genes) |
| `stage5/` | ABC-associated genes: `abc_gene_summary.csv`, `top_genes_per_dataset.csv`, `de_<dataset>.csv`, `attribution_<dataset>.csv`, `model_weights.csv` |
| `pipeline_log.txt` | Console log of the unattended Stage 2–4 run |

**Not included:** `stage4_donor_level.csv` (per-donor age and sex of the Sound Life cohort) and human
cell identifiers, because the cohort is controlled-access. Donor-level correlations reported in the paper
can be reproduced from the pipeline by users with data access.

All results files share one column layout:
`stage, gene_set, model, train, eval, test, labels, n, n_ABC, prevalence, PR_AUC, PR_lo, PR_hi,
ROC_AUC, ROC_lo, ROC_hi, precision, recall, F1, TP, FP, FN, TN, fold_sd_PR, fit_s`
(`*_lo`/`*_hi` = stratified bootstrap 95 % CI; precision/recall/F1 at p = 0.5).
