# R scripts (preprocessing, Seurat v5)

Each dataset is processed from raw counts to labelled B cells in R, then exported to the Python machine-learning
pipeline. Run the scripts in each folder in numerical order. Paths are set by a `base_dir` variable at the top of
each script (originally `D:/ABC_Project/...`); change that one line to your own folder.

```
R/
├── TMS/                                   Tabula Muris Senis (training data)
│   ├── 01_download_spleen_10x.sh          download the 13 spleen 10x libraries from AWS
│   ├── 01_download_spleen_10xmissing.sh   resume / fetch missing libraries
│   ├── Tabula_muris_QC.R                  QC, ambient RNA (SoupX), doublets (scDblFinder)
│   ├── 02_pipeline_spleen.R               normalisation, Harmony integration, clustering, annotation
│   └── 03_resume_merge.R                  merge checkpoints; later steps produce 10b_Bcell_with_plasma.rds
├── GSE334868/                             single-nucleus Multiome spleen (platform shift)
│   ├── 01_load_QC.R                       load GEX modality, QC
│   ├── 03_filter_doublets.R               scDblFinder per sample
│   ├── 04_cluster_decontX.R               ambient RNA (decontX), clustering
│   ├── 05_Bcell_extract_recluster.R       B-cell gate and re-clustering
│   ├── 06_ABC_label_export.R              ABC = cluster 9; high-confidence labels; export
│   └── 07_cluster9_check.R                stability of cluster 9 across resolutions
├── GSE307415/                             FACS-sorted lupus spleen (condition shift)
│   ├── 02_load_demux.R                    hashtag demultiplexing (HTODemux)
│   └── 03_QC_decontX_export.R             QC, decontX, export with sorted-population labels
├── shared/                                steps used by all datasets
│   ├── 00_inspect_human_soundlife.R       inspect the human Sound Life file (structure, normalisation)
│   ├── ML_allgenes_01_export.R            export all-gene matrices + metadata for Python
│   ├── ML_allgenes_02_orthologs.R         one-to-one mouse–human orthologues (babelgene / HCOP)
│   └── ML_allgenes_03_TMS_age_sex.R       true age and sex of every TMS cell (metadata correction)
└── sessionInfo_R.txt                      R and package versions
```

Next step: the Python pipeline, starting with `python/01_build_matrices.py`
(see [`../python/README.md`](../python/README.md) and [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md)).
