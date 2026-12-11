# ABC-classifier: does a cell-type classifier still work on new data?

**Paper:** *An adaptive classifier for age-associated B cells: nine models under platform, condition and
species shift in single-cell data*

**Kanmani** and **Junting Ren**  
Dalhousie University, Halifax, Nova Scotia, Canada · CSCI 6505 Machine Learning, course project (Fall 2026)

---

## In one paragraph

We taught nine machine-learning models to recognise one rare kind of immune cell, the
**age-associated B cell (ABC)**, from its gene activity. The models learned from one large mouse dataset.
We then asked a practical question: **do they still work on data they have never seen**, produced with a
different lab technique, from a different disease, or even from humans? We also tested whether showing the
models a small number of labelled cells from the new data helps. All models looked almost perfect on data
like their training data, but they behaved very differently on new data. Which model is best depends on
whether you can label a few cells from your own data.

## Why it matters

| If you are a… | This project shows you… |
|---|---|
| **Biologist** | Whether you can trust an automatic ABC label on your own single-cell data, which model to use, and which genes mark ABCs in different tissues, diseases and species. |
| **Machine-learning person** | A clean case study of *dataset shift*: how nine common classifiers fail or recover when the platform, the condition or the species changes, and what a few labelled examples from the new domain buy you. |

![Study design](figures/Fig1_study_design.png)
*Figure 1. Train on one mouse atlas, test on three new datasets, then add a few labelled cells from each new
dataset ("adaptation") and test again on cells no model has seen.*

---

## Key terms (no background needed)

| Term | Meaning |
|---|---|
| **B cell** | An immune cell that makes antibodies. |
| **Age-associated B cell (ABC)** | A B-cell type that builds up with age and in autoimmune diseases such as lupus. Biologists recognise it by markers such as T-bet and CD11c. It is rare: 3–25 % of B cells in our data. |
| **Single-cell RNA sequencing (scRNA-seq)** | A lab method that measures which genes are active in each individual cell. Each cell becomes a row of numbers, one per gene: this is the input to the models. |
| **Single-nucleus sequencing** | A variant that measures only the cell's nucleus. It gives a systematically different picture of the same cell type, a "platform shift". |
| **Orthologue** | The matching gene in another species. We used genes with exactly one match between mouse and human, so the same model can read both. |
| **Classifier** | A model that outputs, for each cell, a probability that it is an ABC. |
| **Dataset shift** | When new data differ from the training data (another lab method, disease or species), so performance measured on the training data no longer predicts real-world performance. |
| **Adaptation** | Adding a small, labelled part of the new dataset to the training data and retraining. |
| **P1 / P2 / P3** | Each new dataset is split into three parts: P1 = test before adaptation, P2 = used for adaptation, P3 = final test before *and* after adaptation, on exactly the same cells. |
| **Shortcut learning** | A model learns an easy but wrong rule, here "nuclei are never ABCs", instead of the real biology. |
| **PR-AUC** | Our main score, from 0 to 1. It measures how well the model ranks true ABCs above other cells; random guessing scores about the fraction of ABCs in the data (the *prevalence*). |
| **ROC-AUC** | A related score where random guessing is 0.5; it can look good even when the model makes many false calls, so we report it second. |

---

## What we found, in plain words

1. **Testing on familiar data says nothing about new data.** All nine models scored 0.99 (almost perfect)
   on data like their training data, yet on new data their scores spread from near-random to very good.
2. **No labels from your own data? Use regularised logistic regression.** This simple linear model, chosen
   in advance, was the most reliable choice out of the box.
3. **Can you label a few hundred cells from your own data? Use an RBF-kernel SVM.** After adaptation it was
   the best model on every one of the five new tests.
4. **Random forest and k-nearest neighbours learned a shortcut.** When the new data came from a different
   lab method, they learned "this kind of sample has no ABCs" and stopped finding ABCs altogether.
5. **Mouse → human works only partly.** Mouse-trained models found human ABCs well above chance, and tracked
   how many ABCs each person has (correlation up to 0.77), but they are not reliable for labelling single
   human cells.
6. **Only 23 genes mark ABCs everywhere.** Each dataset has hundreds of ABC genes, but only 23 are shared by
   all four, including the classic ABC genes *Zeb2*, *Tbx21* (T-bet), *Fcrl5* and *Zbtb32*. This small
   shared core explains why cross-species transfer is limited.
7. **On mouse data our models beat the widely used tool CellTypist** (its ABC label comes from a model
   trained on human cells), which mislabelled most mouse ABCs as naive B cells.

### Which model should I use?

| Your situation | Recommended model | Why |
|---|---|---|
| New dataset, no labelled cells | **Logistic regression (L2, C = 0.003)** | Ranked 1st of 9 without adaptation; never failed |
| You can label a few hundred cells (including ABCs) | **RBF-kernel SVM**, retrained with those cells | Ranked 1st of 9 after adaptation; best or tied-best on all 5 tests |
| Few labelled ABCs, or new data from a very different lab method | Avoid random forest and k-NN | They learn shortcuts and can miss every ABC |
| Using probabilities as yes/no calls | Re-pick the cut-off on your own data | The default 0.5 cut-off did not transfer between datasets |

<details>
<summary><b>Detailed results with numbers (click to expand)</b></summary>

All numbers use gene set G1 (8,754 one-to-one orthologues). Full tables are in [`results/`](results/),
figures in [`figures/`](figures/).

**1. In-domain validation cannot choose a model.** All 9 models reach PR-AUC 0.987–0.998 on Tabula Muris Senis;
cross-validation grouped by library ≈ cross-validation by cell (primary model 0.997 vs 0.998), so there is
no leakage between cells of one sample.

**2. Model ranking over five external tests** (`results/model_ranking_primary.csv`, `figures/Fig_model_heatmap_G1`):

| Scenario | Best model | Evidence |
|---|---|---|
| Trained on TMS only | Logistic regression L2, C = 0.003 (pre-specified) | mean rank 2.0, mean PR-AUC 0.585, no failures |
| After adaptation | RBF-kernel SVM (50 principal components) | mean rank 1.2, mean PR-AUC 0.705, best or tied-best on 5/5 tests, no failures |
| Domain-balanced adaptation | Logistic regression L2 | mean rank 2.6 (RBF SVM drops to 7th) |

**3. Adaptation helps without forgetting, but can transfer negatively between targets.** GSE334868 P3:
primary model 0.63 → 0.70, RBF SVM 0.16 → 0.76. GSE307415 P3 (497 target ABCs): all nine models improve
(primary 0.79 → 0.88; gradient boosting 0.70 → 0.91). The TMS test stays at PR-AUC 0.99 at every stage.
Adding GSE307415 lowers GSE334868 P1 for some models (primary 0.54 → 0.44).

**4. Shortcut learning.** The adaptation nuclei were 97 % non-ABC, while TMS cells were 50 % ABC, so random
forest and kNN learned "nucleus → non-ABC" (recall 0). Domain-balanced resampling does not fix this (kNN
falls to chance).

**5. Cross-species transfer.** Human B cells (6.2 % ABC): best PR-AUC 0.396 (adapted RBF SVM; ROC-AUC 0.83);
donor-level ABC fraction tracked with r up to 0.77. G1 beats G2 for every model on human cells.

**6. Transferable genes** (`results/stage5/`, `figures/Fig_stage5_abc_genes`). 141–830 ABC-up genes per
dataset; 23 up in all four (including *Zeb2*, *Tbx21*, *Fcrl5*, *Zbtb32*); *Fcer2a* (CD23) down in all four.
Dataset-specific genes reflect the shift: long nuclear genes in single-nucleus data and an
inflammatory/myeloid-like programme in sorted lupus ABCs. These lists are hypothesis-generating, not
validated markers.

**7. CellTypist on mouse data** (`python/10_benchmark_celltypist.py`). CellTypist handles mouse data by mapping
its human-trained `Immune_All_Low` model to mouse orthologues. On identical mouse test cells it reaches
PR-AUC 0.08–0.11 (single nuclei) and 0.55–0.57 (lupus), versus 0.50–0.79 for our source-only primary model and
0.56–0.91 for the adapted RBF SVM. On human cells, its training species, CellTypist scores 0.605, so the
comparison is restricted to mouse data, the domain our models are trained for.

**Limitations.** Reference labels come from clustering or sorting and are imperfect; GSE307415 was split by cell
(so its adaptation gains may be optimistic); one split per dataset; 99.4 % of TMS training ABCs come from aged
mice; gene p-values re-use the data that defined the clusters and are therefore optimistic; gene attribution
covers linear models only.

</details>

---

## Use it on your own data, and help it grow

**The goal is an ABC classifier that works on any transcriptomic dataset, whatever the tissue, disease,
platform or species.** Our results show the way there: adding a small, labelled part of a new dataset
("adaptation") improved ABC recognition on held-out samples of that dataset in both mouse tests, without losing
accuracy on the original data. So the classifier is designed to keep learning: each new dataset makes the next
version more general.

**You are welcome to add your training set.** Because adaptation improves prediction, every labelled ABC
dataset you contribute makes the model perform better on more kinds of data, for you and for the next user.
A fixed, pre-trained tool cannot do this: on single-nucleus mouse data, CellTypist (the widely used
pre-trained classifier with an ABC label) missed most ABCs, while our models found them.

**More datasets also mean more biology.** Every dataset added gives its own ABC gene signature, so the
collection shows which ABC genes are **conserved** across tissues, diseases, platforms and species (so far 23
genes, including *Zeb2*, *Tbx21*, *Fcrl5* and *Zbtb32*, are shared by all four datasets) and which are
**unique** to one setting.

**The tool reports these genes for your dataset automatically**, whether you only test (`predict`) or adapt
(`adapt`). It finds the genes higher in ABCs than in other B cells (same rules as the paper: Wilcoxon test,
FDR < 0.05, log2 fold change > 0.25, expressed in ≥ 10 % of ABCs) and compares them with every dataset in the
training pool:

| Class | Meaning |
|---|---|
| **conserved** | ABC-up in your data **and** in all training-pool datasets |
| **shared** | ABC-up in your data and in some pool datasets |
| **unique** | ABC-up only in your data (your tissue, disease, platform or species) |

Output: `abc_genes_<name>.csv` (every gene with its statistics and class) and `abc_genes_summary.txt`.
With labels, ABC vs non-ABC comes from your labels; without labels, from the predicted calls (so treat it as
a first look). Add `--name MyData` to name the files, or `--no-genes` to skip this step.

| You want to… | What to do |
|---|---|
| **Find ABCs in your data** (no labels needed) | Download the release zip from the [Releases page](../../releases), then run `python python/abc_predict_adapt.py predict --release ABC-classifier_release_v1 --input your_bcells.h5ad --sample-col donor --out my_run`. You get an ABC probability for every cell, the ABC % per sample, and your dataset's ABC genes (conserved / unique, see below). Most data are unlabelled, so this is the usual starting point. |
| **Make it work better on your data** (you can label some ABCs) | Run `abc_predict_adapt.py adapt ...` with your labelled cells. It holds out part of your samples, shows the score **before vs after** adaptation, and saves an adapted model for your data. |
| **Make it better for everyone** | Add `--add-to-pool` and share the report, or your data if public, through a [new dataset issue](../../issues/new/choose). Contributed datasets enter the next release (pool v2, v3 …). See [`CONTRIBUTING.md`](CONTRIBUTING.md). |

**How it works.** Your data are converted to the classifier's 8,754 input genes automatically (mouse or human
gene symbols; raw counts or log-normalised). Adaptation retrains the model on the public training pool
(Tabula Muris Senis + the two mouse adaptation sets) plus your cells, with exactly the same settings as in the
paper. With fewer than 200 labelled ABCs it uses logistic regression, otherwise the RBF SVM, following our
results. Your data stay on your computer unless you choose to share them.

**Good to know.** Restrict your data to B cells first. Labels made by protein (flow cytometry, CITE-seq) are
best; cluster-based labels also work. Have at least 3 donors or mice, so the before/after test uses samples the
model has never seen. The default 0.5 cut-off may need adjusting on new data; ranking cells by probability
transfers more reliably. Use the scikit-learn version listed in the release's `manifest.json`, because saved
models are tied to it.

**Roadmap.** v1 (this release): 3 mouse datasets in the pool, cross-species tested on human blood.
Next: more tissues (bone marrow, kidney, synovium), conditions (infection, vaccination, cancer), human training
data with protein-defined ABCs, and domain-invariant models that need fewer labelled cells.

---

## The data

| Dataset | What it is | Role | Cells | How ABCs were labelled |
|---|---|---|---|---|
| **Tabula Muris Senis** (Tabula Muris Consortium, 2020) | Healthy mouse spleen, ages 1–30 months, whole cells (10x 3′) | **Training** | 11,038 B cells, 13 libraries | Clustering + marker genes |
| **GSE334868** (Icahn School of Medicine at Mount Sinai) | Healthy 4-month-old mouse spleen, **single nuclei** (10x Multiome) | New data 1: platform shift | 8,987 B nuclei, 5 mice | One cluster (+ high-confidence subset) |
| **GSE307415** (Osaka University; Shirai et al., 2026) | Mouse spleen with **lupus-like disease**, cells sorted by flow cytometry | New data 2: condition shift | 5,952 sorted cells | The flow-cytometry sort gate |
| **Sound Life cohort** (Allen Institute for Immunology; Gong et al., 2025) | **Human blood**, 96 healthy adults aged 25–65 | New data 3: species shift (test only) | 124,221 B cells | "Atypical memory B cell" annotation |

Expression data are **not** stored here (size, and the Sound Life cohort is controlled-access). Download links,
preprocessing and label definitions: [`docs/DATA.md`](docs/DATA.md).

<details>
<summary><b>Study design details (gene sets, stages, models, metrics)</b></summary>

**Shared feature space.** Human genes were mapped to mouse genes using one-to-one orthologues (HGNC HCOP via
`babelgene`, minimum support 3). Three gene sets were fixed before any model was trained:

| Gene set | Definition | Genes |
|---|---|---|
| **G1** (primary) | One-to-one orthologues present in all four datasets, detected in ≥ 1 % of TMS training cells | 8,754 |
| **G2** | Top 2,000 highly variable genes within G1, selected on TMS training cells only | 2,000 |
| **G3** | The original 2,000-gene mouse model (mouse datasets only) | 2,000 |

**Stages** (each stage runs all 9 models on every gene set; every cell is scored only by models that never saw it):

| Stage | Training | Testing |
|---|---|---|
| 1 | Tabula Muris Senis train (6,434 cells, 50 % ABC) | Cross-validation grouped by library; cross-validation by cell; TMS test (4,604 cells) |
| 2 | + GSE334868 P2 (2 mice) | GSE334868 P1 (1 mouse) and P3 (2 mice), before vs after; TMS back-check |
| 3 | + GSE307415 P2 (cumulative) | GSE307415 P1, P3; back-checks on GSE334868 and TMS |
| 4 | — (test only) | Human cells: scores, false calls per B-cell subset, donor-level ABC % |
| 5 | — | ABC-associated genes per dataset (model weights + ABC vs non-ABC comparison) |

Adaptation was also run **domain-balanced** (each source dataset resampled to 50 % ABC); both are reported.

**Classifiers** (identical settings in every stage): logistic regression L2 (C = 0.003, primary, chosen by grid
search on TMS cross-validation only), logistic regression L2 (C = 0.01), logistic regression L1, linear SVM
(calibrated), RBF SVM on 50 principal components, k-nearest neighbours on 50 principal components, random
forest, gradient boosting, multilayer perceptron (MLP; two hidden layers of 128 and 64 neurons) (scikit-learn).

**Metrics:** PR-AUC (primary) and ROC-AUC; precision, recall and F1 at probability 0.5; stratified bootstrap
95 % confidence intervals; models ranked by mean rank over the five external tests.

</details>

---

## How this repository is organised

```
ABC-classifier/
├── README.md            ← you are here
├── docs/
│   ├── DATA.md          ← where each dataset comes from and how it was prepared
│   └── REPRODUCE.md     ← step-by-step instructions to rerun everything
├── R/                   preprocessing of each dataset (Seurat v5)
├── python/              building the inputs, training and testing all models, figures
│   └── abc_predict_adapt.py   ← use the classifier on your own data / adapt it
├── features/            the gene lists used as model inputs (G1, G2, G3)
├── splits/              which cells were used for training, adaptation and testing
├── results/             every score and table (CSV)
├── figures/             all figures (PDF + 600-dpi PNG)
├── environment.yml      Python packages
├── CONTRIBUTING.md      how to contribute a dataset
├── CITATION.cff         how to cite this work
└── LICENSE              MIT
```

**Just want the results?** Open [`figures/`](figures/) and [`results/`](results/); each folder has a README
that explains every file.

## Run it yourself

```bash
git clone https://github.com/Bioinfomage/ABC-classifier.git
cd ABC-classifier
conda env create -f environment.yml
conda activate abc-classifier
```

1. Download and preprocess the data with the R scripts ([`R/README.md`](R/README.md)).
2. Set your folder paths at the top of `python/abc_config.py`.
3. Run the Python scripts in numbered order ([`python/README.md`](python/README.md)): build the inputs (01),
   run the four test stages (02–05), then the ranking, curves, gene analysis and CellTypist comparison (06–10).

Full instructions, run times and Windows tips: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

**Reproducibility.** One random seed (42) everywhere; all splits written before any model was trained;
model settings fixed in advance; every table and figure generated from the files in `results/`; package
versions in `environment.yml` and `R/sessionInfo_R.txt`.

---

## Contribute a dataset

We welcome single-cell or single-nucleus datasets with annotated ABCs, especially from **other tissues**
(blood, bone marrow, lymph nodes, kidney, synovium), **other conditions** (autoimmunity, infection,
vaccination, ageing, cancer), **other lab methods** (10x 3′/5′, Multiome, CITE-seq, plate-based) and
**humans** (ABC / DN2 / atypical memory B cells, ideally protein-defined). Each dataset serves twice: as an
independent test of the current models, and as adaptation data for the next, more general version.
Contributors are acknowledged here and in any resulting publication.
**How:** run the adaptation yourself with `abc_predict_adapt.py`, or send the data. Both routes are described in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Citation

If you use this code, please cite the repository (GitHub's **"Cite this repository"** button, from
[`CITATION.cff`](CITATION.cff)) and the original datasets listed in [`docs/DATA.md`](docs/DATA.md).

## License

Code: MIT License (see [`LICENSE`](LICENSE)). Data remain under the terms of their original sources.

## Acknowledgements

This project was carried out for **CSCI 6505 Machine Learning** (Fall 2026), Faculty of Computer
Science, Dalhousie University, taught by **Dr. Thomas Trappenberg**, whom we thank for his guidance and feedback. It also supports one of the research
focuses of the Laboratory for Cancer Biology, Metabolism and Immunotherapy (**Dr. Shashi Gujar**),
Department of Pathology, Dalhousie University. Public data from the Tabula Muris Consortium, the Icahn
School of Medicine at Mount Sinai (GSE334868), Osaka University (GSE307415) and the Sound Life cohort.
