# Splits

One file per dataset part, one cell ID per line, written by `python/01_build_matrices.py`
**before any model was trained** (seed 42).

- `TMS_train_train_cells.txt`, `TMS_test_test_cells.txt` — original Tabula Muris split
- `GSE334868_P1/P2/P3_cells.txt` — by mouse: P1 = IA097; P2 = IA069, IA056; P3 = IA060, IA070
- `GSE307415_P1/P2/P3_cells.txt` — random thirds stratified by sorted population
- `Human_test_cells.txt` — all human B cells (test only)
