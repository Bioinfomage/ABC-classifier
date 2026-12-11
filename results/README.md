# Results

| File | Content |
|---|---|
| `dataset_split_summary.csv` | Cells, ABC counts, high-confidence counts and groups for every dataset part |
| `build_manifest.json` | Seed, gene-set sizes, high-confidence threshold, split design |
| `stage1_results.csv` | Stage 1 — 9 models × 3 gene sets × {CV grouped by library, CV by cell, TMS test} |
| `stage2_results.csv` | Stage 2 — GSE334868 P1/P3 and TMS test: `before`, `after`, `after_domain_balanced` |
| `stage3_results.csv` | Stage 3 — GSE307415 P1/P3 (+ back-checks) for five model versions |
| `stage4_results.csv` | Stage 4 — human cross-species test (annotation and high-confidence labels) |
| `stage4_donor_level.csv` | Per donor: annotated vs predicted ABC %, age, sex |
| `stage4_called_ABC_by_subset.csv` | % of each human B subset called ABC |
| `overnight_log.txt` | Console log of the unattended run |

All results files share one column layout:
`stage, gene_set, model, train, eval, test, labels, n, n_ABC, prevalence, PR_AUC, PR_lo, PR_hi,
ROC_AUC, ROC_lo, ROC_hi, precision, recall, F1, TP, FP, FN, TN, fold_sd_PR, fit_s`
(`*_lo`/`*_hi` = stratified bootstrap 95 % CI; precision/recall/F1 at p = 0.5).
