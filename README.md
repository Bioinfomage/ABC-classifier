# Generalisable classification of age-associated B cells across datasets, platforms and species

**Kanmani**¹ and **Junting Ren**¹
¹ Dalhousie University, Halifax, Nova Scotia, Canada
CSCI 6505 Machine Learning — course project (Fall 2026)

---

## Overview

Age-associated B cells (ABCs; CD11c⁺ T-bet⁺ CD21⁻ CD23⁻) accumulate with age and in autoimmunity,
especially in females. Identifying them in single-cell RNA-seq data usually depends on manual
clustering and marker inspection, which is slow and inconsistent between studies.

This repository trains machine-learning classifiers to recognise ABCs from single-cell
transcriptomes and asks **how well they generalise** beyond the dataset they were trained on:

| Question | How it is tested |
|---|---|
| Does a classifier trained on one atlas recognise ABCs in **independent mouse datasets**? | Train on Tabula Muris Senis; test on a single-nucleus spleen dataset and a FACS-sorted lupus spleen dataset |
| Does **adaptive training** with a small amount of target data help — and at what cost? | Add one part of each external dataset to training; test on held-out parts **before vs after** |
| Does a **mouse-trained** classifier recognise **human** ABCs? | Map human genes to one-to-one mouse orthologues; test on human PBMC B cells |
| Which **genes** mark ABCs in each dataset and condition? | Model attribution and dataset-specific ABC signatures |

Nine classifiers are compared under identical settings, with three pre-specified gene sets.

![Study design](figures/Fig1_study_design.png)

---

## Datasets

| Dataset | Accession / source | Platform | Tissue / condition | Cells used | ABC reference label | Role |
|---|---|---|---|---|---|---|
| Tabula Muris Senis | `s3://czb-tabula-muris-senis/10x` (Tabula Muris Consortium, 2020) | 10x scRNA-seq (3′), whole cells | Mouse spleen, healthy ageing, 1–30 months (5 F / 8 M libraries) | 11,038 B cells (13 libraries) | Clustering + marker genes | Training |
| GSE334868 | GEO GSE334868 (SuperSeries GSE334870) | 10x Multiome, single nuclei | Mouse spleen, control, 4 months, 3 F / 2 M | 8,987 B nuclei (5 mice) | Cluster 9 (+ high-confidence subset) | External test 1 |
| GSE307415 | GEO GSE307415 (Shirai et al., 2026) | 10x scRNA-seq (5′) + cell hashing | Mouse spleen, TLR7-induced lupus | 5,952 sorted cells | **FACS sort** (FoB / GCB / ABC / PB) | External test 2 |
| Sound Life PBMC | *Source and accession to be confirmed* | 10x scRNA-seq | Human blood, 96 healthy donors, 25–65 y | 124,221 B cells | "B Atypical memory" annotation (+ marker-supported subset) | Cross-species test |

Full details — files used, preprocessing, label definitions and split design — are in
[`docs/DATA.md`](docs/DATA.md).

---

## Study design

**Shared feature space.** Human genes were mapped to mouse genes using **one-to-one orthologues**
(HGNC HCOP via `babelgene`, min. support 3). Three gene sets were fixed before any model was trained:

| Gene set | Definition | Genes | Datasets |
|---|---|---|---|
| **G1 Orthologue_all** (primary) | 1:1 orthologues present in all four datasets, detected in ≥ 1 % of TMS training cells | 8,754 | All four |
| **G2 Orthologue_HVG2000** | Top 2,000 highly variable genes within G1, selected on TMS training cells only | 2,000 | All four |
| **G3 Original_HVG2000** | Original 2,000-gene model features | 2,000 | Mouse only |

**Stages** (every stage: 9 models × gene sets; every cell scored only by models that never saw it):

| Stage | Training | Testing |
|---|---|---|
| 1 | Tabula Muris train (6,434 cells, 50 % ABC) | CV grouped by library; CV by cell (inflation check); TMS test (4,604 cells) |
| 2 | + GSE334868 **P2** (2 mice) | GSE334868 **P1** (1 mouse) and **P3** (2 mice), before vs after; TMS test back-check |
| 3 | + GSE307415 **P2** (cumulative) | GSE307415 **P1**, **P3**; back-checks on GSE334868 and TMS |
| 4 | — (test only) | Human PBMC: cell-level metrics, false calls per B subset, donor ABC % vs age |
| 5 | — | ABC-associated genes per dataset (model attribution + dataset signature) |

Adaptive training was run as pre-specified and, after domain–label confounding was observed
(Stage 2), also with **domain-balanced** training (each source dataset resampled to 50 % ABC).
Both are reported.

**Classifiers** (identical hyper-parameters in every stage): logistic regression L2 (C = 0.003,
*primary, pre-specified by grid search on TMS CV*), logistic regression L2 (C = 0.01),
logistic regression L1, linear SVM (calibrated), RBF SVM on 50 PCs, kNN on 50 PCs, random forest,
gradient boosting, multilayer perceptron.

**Metrics:** PR-AUC and ROC-AUC (threshold-free); precision, recall and F1 at p = 0.5;
stratified bootstrap 95 % confidence intervals.

---

## Key results (summary)

> Full tables: [`results/`](results/). Figures: [`figures/`](figures/).

- **Internal validation saturates.** All 9 models × 3 gene sets reach PR-AUC 0.987–0.998 on
  Tabula Muris; CV grouped by library ≈ CV by cell (primary model 0.997 vs 0.998), so internal
  validation cannot discriminate between models.
- **External performance drops, and all shared genes transfer best.** On unseen GSE334868 mice,
  the primary model reaches ROC-AUC 0.946 (G1) vs 0.931 (G2) vs 0.923 (G3) before adaptation.
- **Adaptive training helps linear, kernel and neural models without cost on the original data.**
  Primary model, GSE334868 P3: ROC-AUC 0.946 → 0.965 with precision maintained (0.96 → 0.97);
  TMS test unchanged (PR-AUC ≈ 0.99).
- **Flexible models learn a platform shortcut.** Without per-dataset balancing, random forest
  and kNN predict almost no ABCs in nuclei after adaptation (recall → 0), because nuclei were
  97 % non-ABC in the adaptation data.
- *Stage 3, Stage 4 (human) and Stage 5 (genes): results to be added.*

---

## Repository structure

```
ABC-classifier/
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── CITATION.cff
├── environment.yml          # Python environment
├── docs/
│   ├── DATA.md              # datasets, preprocessing, labels, splits
│   └── REPRODUCE.md         # step-by-step reproduction
├── R/                       # preprocessing (Seurat v5) and exports, one folder per dataset
├── python/                  # matrices, all ML stages, figures
├── features/                # gene-set lists (G1, G2, G3; G1 human symbols)
├── splits/                  # cell IDs of every train / adapt / test part
├── results/                 # all metrics (CSV) and logs
└── figures/                 # paper figures (PDF, 600-dpi PNG and TIFF)
```

Raw and processed expression data are **not** stored in this repository (size limits);
see [`docs/DATA.md`](docs/DATA.md) for download instructions.

---

## Quick start

```bash
git clone https://github.com/<your-username>/ABC-classifier.git
cd ABC-classifier
conda env create -f environment.yml
conda activate abc-classifier
```

Then follow [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In short:
R preprocessing → `python/01_build_matrices.py` → `02_stage1_TMS.py` → `03_stage2_GSE334868.py`
→ `03b_stage2_domain_balanced.py` → `04_stage3_GSE307415.py` → `05_stage4_human.py`
→ figure scripts. All paths are set in `python/abc_config.py`; all stages are resumable.

---

## Reproducibility

- One random seed (`42`) for every split, model and bootstrap.
- All splits written to `splits/` **before** any model was trained.
- Hyper-parameters fixed in advance; the primary model was chosen on TMS cross-validation only.
- Every table and figure is generated from the CSV files in `results/`.
- Package versions: `environment.yml` (Python) and `R/sessionInfo_R.txt` (R).

---

## Contribute a dataset

**This classifier gets better the more varied its training data are.** In our experiments, adding a
small part of a new dataset to training (*adaptive training*) improved recognition of ABCs in
held-out mice from that dataset, without loss on the original data — but flexible models only
benefited when every dataset was balanced for ABC vs non-ABC cells.

We welcome additional single-cell or single-nucleus datasets with annotated ABCs (or the information
needed to annotate them), especially:

- **other tissues** (blood, bone marrow, lymph nodes, kidney, synovium),
- **other conditions** (autoimmunity, infection, vaccination, ageing cohorts, cancer),
- **other platforms** (10x 3′/5′, Multiome, CITE-seq, plate-based methods),
- **human datasets** with ABC / DN2 / atypical memory B-cell labels, ideally protein-based (flow or CITE-seq).

Each new dataset can be used in two ways: as an **independent test** of the current models, and as an
**adaptation set** that makes the next model version more general. Contributors are acknowledged in
the repository and in any resulting publication.

**How:** open a [new dataset issue](../../issues/new/choose) or read [`CONTRIBUTING.md`](CONTRIBUTING.md)
for the required format (gene symbols, log-normalised expression, ABC labels, donor/mouse IDs).

---

## Citation

If you use this code, please cite the repository (see [`CITATION.cff`](CITATION.cff)) and the
original datasets listed in [`docs/DATA.md`](docs/DATA.md).

## License

Code: MIT License (see [`LICENSE`](LICENSE)). Data remain under the terms of their original sources.

## Acknowledgements

This project was carried out by Kanmani and Junting Ren for **CSCI 6505 Machine Learning** (Fall 2026),
Faculty of Computer Science, Dalhousie University, taught by **Dr. Thomas Trappenberg**.

Laboratory for Cancer Biology, Metabolism and Immunotherapy (Dr. Shashi Gujar), Department of
Pathology, Dalhousie University. Public data from the Tabula Muris Consortium, the Icahn School
of Medicine at Mount Sinai (GSE334868), Osaka University (GSE307415) and the Sound Life cohort.
