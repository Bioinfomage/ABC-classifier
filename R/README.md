# R scripts

Copy the scripts into these folders before the first commit (file names as used in the analysis):

```
R/
├── TMS/
│   ├── 01_download_spleen_10x.sh
│   ├── 01_download_spleen_10xmissing.sh
│   ├── 02_pipeline_spleen.R
│   ├── 03_resume_merge.R
│   ├── Tabula_muris_QC.R
│   └── …  (later steps up to 10b_Bcell_with_plasma and the ML export to ML_input_split/)
├── GSE334868/
│   ├── 01_load_QC.R                       (QCcheckpoint.R)
│   ├── 03_filter_doublets.R
│   ├── 04_cluster_decontX.R
│   ├── 05_Bcell_extract_recluster.R
│   ├── 06_ABC_label_export.R
│   └── 07_cluster9_check.R
├── GSE307415/
│   ├── 02_load_demux.R
│   └── 03_QC_decontX_export.R
├── shared/
│   ├── 00_inspect_human_soundlife.R
│   ├── ML_allgenes_01_export.R
│   └── ML_allgenes_02_orthologs.R
└── sessionInfo_R.txt                      # writeLines(capture.output(sessionInfo()), "R/sessionInfo_R.txt")
```

Before committing: replace absolute Windows paths (e.g. `D:/ABC_Project/...`) with a single
`base_dir` variable at the top of each script, so others only change one line.
