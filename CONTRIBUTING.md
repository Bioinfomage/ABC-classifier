# Contributing

Thank you for helping make the ABC classifier more general. The most valuable contribution is a
**new dataset** — every additional tissue, condition, platform or species teaches the model what
ABCs look like beyond the original training data.

Contributions of code, bug reports and documentation are also welcome (see the end of this page).

---

## Contributing a dataset

### 1. Check that the dataset fits

| Requirement | Why |
|---|---|
| Single-cell or single-nucleus RNA-seq of **B cells** (or immune cells including B cells) | The classifier works at single-cell resolution |
| Mouse or human | Human genes are mapped to mouse one-to-one orthologues |
| ABCs identifiable — ideally by **protein** (FACS sort, CITE-seq: CD11c⁺ / T-bet⁺ / CD21⁻ CD23⁻), otherwise by clustering + markers (Tbx21/TBX21, Itgax/ITGAX, Zeb2, Fcrl5, Zbtb32; low Cr2/CR2, Fcer2a/FCER2) | Reference labels are needed to test and to adapt |
| Donor / mouse / sample IDs per cell | Splits are made **by individual**, never by cell, to avoid leakage |
| Publicly available, or shareable with a clear license | Results must be reproducible |

### 2. Choose how to contribute

**Route A: run the adaptation yourself (fastest, and your data never leave your computer).**
Download the release zip from the [Releases page](../../releases), restrict your data to B cells, and run:

```
python python/abc_predict_adapt.py adapt --release ABC-classifier_release_v1 --input your_bcells.h5ad \
       --label-col <ABC label column> --positive ABC --sample-col <donor/mouse column> \
       --name <ShortDatasetName> --add-to-pool --out adapt_<ShortDatasetName>
```

This holds out about a third of your samples, scores them with the released model (**before**) and with the
model adapted on the rest of your cells (**after**), and writes `adaptation_report.csv` plus an extended
pool. Open a "New dataset" issue and attach `adaptation_report.csv` and the dataset description below.
If your data are public, we will add them to the next pool version; if they are not, the report alone is
still a valuable independent test.

**Route B: send us the files** (if you prefer we run everything). Open a "New dataset" issue first so we
can confirm fit, then prepare the files described in step 3.

### 2b. Open a "New dataset" issue


Use the [new dataset issue form](../../issues/new/choose). Include the accession (GEO, ArrayExpress,
CELLxGENE, Zenodo …), species, tissue, condition, platform, number of cells and individuals,
and how ABCs were defined. We will confirm fit before you prepare files.

### 3. Prepare the files

Place these in a folder named after the dataset (e.g. `GSEXXXXXX/`):

| File | Content |
|---|---|
| `<name>_data.mtx` (or `.npz`) | Expression matrix, **genes × cells**, **log1p(counts / total × 10,000)** (Seurat `LogNormalize`, scale factor 10,000). Raw counts are also accepted. |
| `<name>_genes.txt` | One gene **symbol** per line, in matrix row order (mouse: `Tbx21`; human: `TBX21`) |
| `<name>_cells.txt` | One cell barcode per line, in matrix column order |
| `<name>_labels.csv` | Columns: `cell`, `label` (`ABC` / `NONABC`), `group` (donor or mouse ID), and if available `sex`, `age`, `subtype` (original annotation), `label_source` (`FACS`, `CITE-seq`, `cluster+markers`) |

Please also describe briefly in the issue:

- QC thresholds and doublet removal used,
- whether ambient-RNA correction was applied (SoupX, decontX, CellBender),
- whether plasma cells were included (they are treated as non-ABC),
- the reference genome / annotation version.

`R/shared/ML_allgenes_01_export.R` shows how our own datasets were exported and can be adapted.

### 4. What we do with it

1. **Independent test**: the current models are applied without any training on the new data.
2. **Split by individual** into an external part, an adaptation part and a final test part
   (written to `splits/` before any model sees the data).
3. **Adaptive training**: the adaptation part is added to the training pool, both as is and
   domain-balanced (each source dataset resampled to 50 % ABC). In our experiments balancing helped
   logistic regression but hurt the RBF SVM, and neither fixed random forest or k-NN when target ABCs were
   few, so both variants are evaluated and the better one is kept per model.
4. **Before vs after** on the final test part, plus back-checks on all earlier datasets, so a new
   dataset never silently degrades performance elsewhere.
5. A new **release** (pool v2, v3 …) is published with the updated models, and the dataset is added to
   `docs/DATA.md`, `results/` and `splits/`, with its before/after scores in `manifest.json`.

Contributors are listed in the acknowledgements and invited as co-authors on resulting
publications where the contribution is substantial.

---

## Other contributions

- **Bugs / questions:** open an issue with the script name, the full error message and your
  operating system, R and Python versions.
- **Code:** fork the repository, create a branch, and open a pull request. Keep the fixed seed (42),
  the fixed split design and the shared results format (`abc_utils.RESULT_COLS`) unchanged so results
  stay comparable.
- **Style:** one script per step, numbered in run order; all paths in `python/abc_config.py`.

## Code of conduct

Be respectful and constructive. Credit the original data generators in every use of their data.
