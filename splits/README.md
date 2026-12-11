# Splits

One file per dataset part, one cell ID per line, written by `python/01_build_matrices.py`
**before any model was trained** (seed 42). Every evaluation in the paper uses exactly these cells,
so the splits can be checked and re-used.

| File | Dataset part | How it was split | Cells | ABC |
|---|---|---|---|---|
| `TMS_train_train_cells.txt` | Tabula Muris training set | Original TMS split (balanced) | 6,434 | 3,217 (50 %) |
| `TMS_test_test_cells.txt` | Tabula Muris test set | Original TMS split | 4,604 | 804 (17.5 %) |
| `GSE334868_P1_cells.txt` | Platform shift, test before adaptation | By mouse: IA097 | 2,561 | 68 (2.7 %) |
| `GSE334868_P2_cells.txt` | Platform shift, adaptation | By mouse: IA069, IA056 | 2,448 | 89 (59 high-confidence ABCs used for training) |
| `GSE334868_P3_cells.txt` | Platform shift, hold-out | By mouse: IA060, IA070 | 3,978 | 116 (2.9 %) |
| `GSE307415_P1_cells.txt` | Condition shift, test before adaptation | Random thirds, stratified by sorted population | 1,984 | 497 (25.1 %) |
| `GSE307415_P2_cells.txt` | Condition shift, adaptation | Random thirds, stratified by sorted population | 1,984 | 497 (25.1 %) |
| `GSE307415_P3_cells.txt` | Condition shift, hold-out | Random thirds, stratified by sorted population | 1,984 | 497 (25.1 %) |
| `Human_test_cells.txt` | Species shift (test only, never trained on) | All human B cells | 124,221 | 7,731 (6.2 %) |

**`Human_test_cells.txt` is not distributed**, because the Sound Life cohort is controlled-access. Users with
data access regenerate it with `python/01_build_matrices.py`.

**Design notes**
- P1 measures performance *before* adaptation, P2 is added to training, and P3 is scored on identical cells
  before and after adaptation.
- GSE334868 is split by mouse, so adaptation and hold-out cells never come from the same animal.
- GSE307415 is split by cell (its cells were pooled across mice by hashing), so P2 and P3 share mice and
  the adaptation gain there may be optimistic; this is stated as a limitation in the paper.
