# Data

Expression data are not stored in this repository. This page lists exactly what was used and how
each dataset was processed, so that every step can be repeated.

---

## 1. Tabula Muris Senis (training)

| Item | Detail |
|---|---|
| Source | AWS Open Data: `s3://czb-tabula-muris-senis/10x` (no sign-in needed) |
| Reference | Tabula Muris Consortium (2020). A single-cell transcriptomic atlas characterizes ageing tissues in the mouse. *Nature*, 583, 590–595. |
| Platform | 10x Genomics Chromium (3′), droplet, whole cells |
| Libraries (age, sex) | 1 m M: 10X_P5_11 · 3 m M: 10X_P4_7 · 3 m F: 10X_P7_6 · 18 m F: MACA_18m_F_SPLEEN_50, 51 · 21 m F: MACA_21m_F_SPLEEN_54, 55 · 24 m M: MACA_24m_M_SPLEEN_58, 59 · 30 m M: 10X_P1_10, 10X_P1_2, 10X_P2_1, 10X_P3_6 |
| Download script | `R/TMS/01_download_spleen_10x.sh` (and `01_download_spleen_10xmissing.sh` to resume) |
| Files per library | `raw_gene_bc_matrices_h5.h5` (+ GENCODE vM19 matrix/barcodes/genes) |
| Libraries in the ML input | 13 (5 female, 8 male); all 13 contribute cells to both train and test |
| Age / sex source | Seurat object metadata (`R/ML_allgenes_03_TMS_age_sex.R` → `python/08_tms_age_sex.py`); per-library map in `results/tms_library_age_sex.csv` |

**Processing (R, Seurat v5):** ambient-RNA removal (SoupX), doublet removal (scDblFinder),
QC filtering, normalisation (LogNormalize, 10,000), Harmony integration, clustering and
annotation of splenocytes; B-lineage cells retained with a CD19-OR-MS4A1 gate; B cells re-clustered
and annotated into 8 populations (ABC, Atypical/Activated, Proliferating, Marginal zone,
Naive/Follicular, IFN-responsive, Transitional/Immature, Plasma).

**ML input:** `ML_input_split/ABC_train_*` (6,434 cells, 50 % ABC — ABC cells and an equal number of
non-ABC cells) and `ABC_test_*` (4,604 cells, 17.5 % ABC). Label `ABC` = ABC cluster; `NONABC` = all
other B populations including plasma cells.

**Composition of the ML input by age and sex** (true metadata; `results/tms_composition_age_sex.csv`):

| Age | Sex | Train cells | Train ABC | Test cells | Test ABC |
|---|---|---|---|---|---|
| 1 m | M | 347 | 5 | 328 | 1 |
| 3 m | F | 524 | 3 | 658 | 0 |
| 3 m | M | 240 | 11 | 428 | 2 |
| 18 m | F | 992 | 271 | 862 | 68 |
| 21 m | F | 2,362 | 1,843 | 862 | 464 |
| 24 m | M | 290 | 114 | 290 | 39 |
| 30 m | M | 1,679 | 970 | 1,176 | 230 |
| **Total** | | **6,434** | **3,217** | **4,604** | **804** |

Reference ABCs come almost entirely from aged mice: 99.4 % of training ABCs (3,198 / 3,217) are from
18–30-month spleens, so young-versus-aged performance cannot be assessed within TMS (3 young ABCs in
the test set). Sex is confounded with age and batch (18 m and 21 m libraries are female; 24 m and 30 m
are male) and is not analysed separately.

*Correction note:* an earlier version of `01_build_matrices.py` wrote `age = 3m` for all `10X_P*`
libraries and `sex = F` for all TMS cells. These columns were metadata only (never model inputs);
corrected tables are written to `TMS_*_obs_agefixed.csv` by `python/08_tms_age_sex.py`.

---

## 2. GSE334868 (external test 1 — single nuclei)

| Item | Detail |
|---|---|
| Source | GEO GSE334868 (SuperSeries GSE334870), "A single-cell multiomics high-resolution atlas of the mouse spleen (CTL – ISMMS)" |
| Contributors | Zaslavsky E, Cheng W, Rubenstein A — Icahn School of Medicine at Mount Sinai |
| Platform | 10x Multiome (snRNA-seq + snATAC-seq, same nuclei); GEX modality used |
| Samples | IA056, IA060, IA097 (female); IA069, IA070 (male); control; day 120 |
| Files | `GSE334868_<sample>_filtered_feature_bc_matrix.h5` (5 files) |

**Processing (R):**
1. Gene-expression modality loaded from each `.h5`; QC: ≥ 300 genes, ≥ 500 counts, ≤ 3 % mitochondrial,
   per-sample 3-MAD upper limits.
2. Doublets removed per sample (scDblFinder).
3. Ambient RNA removed with **decontX** (cluster-aware, per sample); downstream analysis on decontX counts.
4. Harmony (by sample), clustering; B and plasma clusters selected; per-nucleus CD19-OR-MS4A1 gate.
5. B cells re-clustered; **ABC = cluster 9 at resolution 0.8** (stable at resolutions 1.2–2.0;
   Tbx21, Zeb2, Bhlhe41, Fcrl5, Zbtb32 high; Cr2, Fcer2a low). Plasma (cluster 7) removed.
6. **High-confidence labels:** ABC = cluster 9 with ABC marker score above the 95th percentile of
   non-ABC nuclei; non-ABC = outside cluster 9 and below that threshold; others = ambiguous
   (excluded from high-confidence analyses and from adaptive training).

---

## 3. GSE307415 (external test 2 — FACS-sorted lupus spleen)

| Item | Detail |
|---|---|
| Source | GEO GSE307415 |
| Reference | Shirai T, Kuzuya K, Kishi M, Ichikawa S et al. (2026). Migration-dependent extrafollicular programming of preplasmablast age-associated B cells drives lupus pathogenesis. *J Clin Invest*, 136(16). PMID 42446945 |
| Dataset used | F5581: wild-type C57BL/6 mice treated with the TLR7 agonist resiquimod |
| Design | Follicular B (FoB), germinal-centre B (GCB), ABC and plasmablasts (PB) FACS-sorted, hashed (TotalSeq-C0301–C0304) and pooled in equal numbers |
| File | `GSE307415_F5581_Mouse_filtered_feature_bc_matrix.h5` |

**Processing:** hashtags demultiplexed (`HTODemux`, CLR); Hashtag 1 = FoB, 2 = GCB, 3 = ABC, 4 = PB
(per GEO metadata, confirmed by marker genes); Hashtag 6 (not described) and HTO doublets/negatives
excluded; QC (≥ 300 genes, ≥ 500 counts, ≤ 10 % mitochondrial, 3-MAD limits); decontX with the sorted
population as cluster label. **ABC label = sorted ABC population** (protein-based, independent of the
classifier's RNA features).

---

## 4. Sound Life PBMC (cross-species test, human)

| Item | Detail |
|---|---|
| Source | Allen Institute for Immunology, Sound Life cohort (Gong et al., 2025, *Nature*); **controlled access** (not redistributed here). B-cell subsets re-annotated by the authors (`SoundLife_reannotated.h5ad`) |
| Cohort | 96 healthy donors, age 25–65 years (904,918 cells female / 705,719 male in the full file) |
| Cells used | 124,221 B cells (all B subsets except plasma cells; "Bad quality" excluded) |
| Expression | `.X` verified as log1p(counts / total × 10,000) over all 33,538 genes |
| ABC label | `annotation == "B Atypical memory"` (7,731 cells; 6.2 %) — highest TBX21, ITGAX, FCRL5, ZEB2 and lowest CR2 among B subsets |
| High-confidence | Atypical memory cells with TBX21, ITGAX or FCRL5 detected (4,620); remaining atypical memory cells ambiguous |

Human genes were mapped to mouse genes with the one-to-one orthologue table in
`features/` (built by `R/shared/ML_allgenes_02_orthologs.R`). The human data were used for
**testing only**. Because the cohort is controlled-access, donor-level tables and cell identifiers are not
included in this repository.

---

## 5. Shared feature space

| Step | Result |
|---|---|
| Mouse genes shared by TMS, GSE334868 and GSE307415 | see `features/gene_universe_summary.txt` |
| One-to-one mouse–human orthologues (HCOP, `babelgene`, min. support 3, best match) present in all four datasets | 12,284 |
| Detected in ≥ 1 % of TMS training cells → **G1** | 8,754 |
| Top 2,000 HVGs within G1 (Seurat-style binned dispersion, TMS training cells only) → **G2** | 2,000 |
| Original model features → **G3** (mouse only) | 2,000 (959 in G1) |

Genes absent from a dataset are zero-filled only for G3 (149 in GSE334868, 169 in GSE307415);
G1 and G2 are complete in all datasets.

---

## 6. Splits (fixed before any model was trained; cell IDs in `splits/`)

| Dataset | Part | Content | Cells | ABC |
|---|---|---|---|---|
| TMS | train / test | Original split | 6,434 / 4,604 | 3,217 / 804 |
| GSE334868 | P1 | IA097 — external test | 2,561 | 68 |
| | P2 | IA069, IA056 — adaptive training | 2,448 | 89 |
| | P3 | IA060, IA070 — final test (before vs after) | 3,978 | 116 |
| GSE307415 | P1 / P2 / P3 | Random thirds, stratified by sorted population | 1,984 each | 497 each |
| Human | test | All B cells | 124,221 | 7,731 |

GSE334868 is split **by mouse**; GSE307415 is one pooled library and is split **by cell**
(its held-out results are therefore optimistic relative to GSE334868).

---

## 7. External baseline: CellTypist

| Item | Detail |
|---|---|
| Tool | CellTypist 1.7.1 (Domínguez Conde et al., 2022, *Science*) |
| Model | `Immune_All_Low.pkl`: 98 human immune cell types, 6,639 features; ABC class = "Age-associated B cells" |
| Input | The same test cells and labels as our models; log1p counts per 10,000 (mouse genes mapped to human one-to-one orthologues, as in CellTypist's own model conversion) |
| Feature coverage | Mouse data: 3,157 / 6,639 features (48 %, same gene space as our models); human, all genes: 5,967 / 6,639 |
| Script / output | `python/10_benchmark_celltypist.py` → `results/benchmark_celltypist.csv` |
