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
| Sound Life PBMC | Allen Institute for Immunology, Sound Life cohort (Gong et al., 2025); B-cell subsets re-annotated by the authors | 10x scRNA-seq | Human blood, 96 healthy donors, 25–65 y | 124,221 B cells | "B Atypical memory" annotation (+ marker-supported subset) | Cross-species test |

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

## Key results

> Full tables: [`results/`](results/) · figures: [`figures/`](figures/) · course paper: CSCI 6505 (Fall 2026).
> Main numbers below use gene set G1 (8,754 one-to-one orthologues).

**1. In-domain validation cannot choose a model.** All 9 models reach PR-AUC 0.987–0.998 on Tabula
Muris; CV grouped by library ≈ CV by cell (primary model 0.997 vs 0.998).

**2. Which model to use depends on whether you have labelled target cells**
(`results/model_ranking_primary.csv`, `figures/Fig_model_heatmap_G1`):

| Scenario | Best model | Evidence (5 external tests) |
|---|---|---|
| No target labels (trained on TMS only) | **Logistic regression L2, C = 0.003** (pre-specified) | mean rank 2.0, mean PR-AUC 0.585, no failures |
| A few hundred labelled target cells added | **RBF-kernel SVM** (50 PCs) | mean rank 1.2, mean PR-AUC 0.705, best or tied-best on 5/5 tests, no failures |
| Domain-balanced adaptation | Logistic regression L2 | mean rank 2.6 (RBF SVM drops to 7th) |
| Avoid when target ABCs are few | Random forest, kNN | learn a platform shortcut (recall → 0 on nuclei) |

**3. Adaptation helps without forgetting, but can transfer negatively between targets.**
GSE334868 P3: primary 0.63 → 0.70, RBF SVM 0.16 → 0.76. GSE307415 P3 (497 target ABCs): all nine
models improve (primary 0.79 → 0.88; gradient boosting 0.70 → 0.91). TMS test stays at PR-AUC 0.99
at every stage. Adding GSE307415 lowers GSE334868 P1 for some models (primary 0.54 → 0.44).

**4. Shortcut learning.** Adaptation nuclei were 97 % non-ABC vs 50 % ABC in TMS, so random forest
and kNN learned "nucleus → non-ABC". Domain-balanced resampling does not fix this (kNN → chance).

**5. Cross-species transfer works but is bounded.** Human B cells (6.2 % ABC): best PR-AUC 0.396
(adapted RBF SVM, ROC-AUC 0.83, 6.4× chance); donor-level ABC fraction tracked with r up to 0.77.
G1 beats G2 for every model on human. The 0.5 threshold does not transfer (re-estimate it on new data).

**6. Few features transfer** (`results/stage5/`, `figures/Fig_stage5_abc_genes`). 141–830 ABC-up
genes per dataset, but only 23 are up in all four, including *Zeb2*, *Tbx21*, *Fcrl5* and *Zbtb32*;
*Fcer2a* (CD23) is down in all four. Dataset-specific genes reflect the shift (long nuclear genes in
single-nucleus data; an inflammatory/myeloid-like programme in sorted lupus ABCs). These gene lists are
hypothesis-generating, not validated markers.

**7. Comparison with an atlas classifier on mouse data** (`python/10_benchmark_celltypist.py`).
CellTypist's ABC class sits in its human `Immune_All_Low` model, the only off-the-shelf option for mouse
data. On identical mouse test cells it reaches PR-AUC 0.08–0.11 (single nuclei) and 0.55–0.57 (lupus),
labelling most true ABCs as naive B cells, versus 0.50–0.79 for our source-only primary model and 0.56–0.91
for the adapted RBF SVM. (On human cells, its training species, CellTypist scores 0.605; the comparison is
therefore restricted to mouse data, the domain our models are trained for.)

**Limitations.** Reference labels come from clustering or sorting; GSE307415 was split by cell (its
adaptation gains may be optimistic); one split per dataset; 99.4 % of TMS training ABCs come from aged
mice; gene attribution covers linear models only.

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
└── figures/                 # paper figures (vector PDF + 600-dpi PNG)
```

Raw and processed expression data are **not** stored in this repository (size limits);
see [`docs/DATA.md`](docs/DATA.md) for download instructions.

---

## Quick start

```bash
git clone https://github.com/Bioinfomage/ABC-classifier.git
cd ABC-classifier
conda env create -f environment.yml
conda activate abc-classifier
```

Then follow [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In short:
R preprocessing → `python/01_build_matrices.py` → `02_stage1_TMS.py` → `03_stage2_GSE334868.py`
→ `03b_stage2_domain_balanced.py` → `04_stage3_GSE307415.py` → `05_stage4_human.py`
→ `06_model_ranking.py` → `07_roc_pr_curves.py` → `08_tms_age_sex.py` → `09_stage5_abc_genes.py`
→ `10_benchmark_celltypist.py` (needs `pip install celltypist`). All paths are set in `python/abc_config.py`; all stages are resumable.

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

<<<<<<< HEAD
This project was carried out for **CSCI 6505 Machine Learning** (Fall 2026), Faculty of Computer
Science, Dalhousie University, taught by **Dr. Thomas Trappenberg**. It also supports one of the research
focuses of the Laboratory for Cancer Biology, Metabolism and Immunotherapy (**Dr. Shashi Gujar**),
Department of Pathology, Dalhousie University. Public data from the Tabula Muris Consortium, the Icahn
School of Medicine at Mount Sinai (GSE334868), Osaka University (GSE307415) and the Sound Life cohort.
=======
This project was carried out for CSCI 6505 Machine Learning (Fall 2026), Faculty of Computer Science, Dalhousie University, taught by Dr. Thomas Trappenberg. It also supports one of the research focuses of the Laboratory for Cancer Biology, Metabolism and Immunotherapy (Dr. Shashi Gujar), Department of Pathology, Dalhousie University. Public data from the Tabula Muris Consortium, the Icahn School of Medicine at Mount Sinai (GSE334868), Osaka University (GSE307415) and the Sound Life cohort.
>>>>>>> bac6ff239f70701c9acb396771ee86e183136127
