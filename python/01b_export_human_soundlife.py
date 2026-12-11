# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 16:26:02 2026

@author: ia402785
"""

# =============================================================================
# 01b_export_human_soundlife.py
# Purpose : export SoundLife B cells (plasma & bad quality excluded) for the
#           cross-species test. Uses .X (verified = log1p CP10k, all 33,538 genes,
#           identical normalisation to Seurat LogNormalize used for mouse).
# Output  : D:/ABC_Project/ML_allgenes/Human_SoundLife_data.npz   (cells x genes, CSR)
#           Human_SoundLife_genes.txt, Human_SoundLife_cells.txt, Human_SoundLife_labels.csv
# =============================================================================

# %% Setup
import os, time
import numpy as np, pandas as pd, scipy.sparse as sp
import anndata as ad

H5AD = r"D:\Globaldataset\SoundLife\SoundLife_reannotated.h5ad"
OUT  = r"D:\ABC_Project\ML_allgenes"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()

A = ad.read_h5ad(H5AD, backed="r")
ann = A.obs["annotation"].astype(str)

# %% 1. Select B cells (all B subsets except plasma)
b_labels = sorted([l for l in ann.unique() if l.startswith("B ") and l != "B Plasma cells"])
print("B-cell labels kept:", b_labels)
mask = ann.isin(b_labels).values
print(f"B cells selected: {mask.sum():,} of {A.n_obs:,}")
print(ann[mask].value_counts().to_string())

# %% 2. Load only those cells into memory
B = A[mask].to_memory()
A.file.close()
X = B.X.tocsr().astype(np.float32)
print(f"Loaded: {X.shape[0]:,} cells x {X.shape[1]:,} genes | non-zeros {X.nnz:,} | "
      f"{time.time() - t0:.0f} s")

# %% 3. Gene symbols (use a symbol column if var_names are Ensembl IDs)
genes = pd.Index(B.var_names.astype(str))
if genes[:200].str.startswith("ENSG").mean() > 0.5:
    cand = [c for c in B.var.columns if any(k in c.lower() for k in ["symbol", "feature_name", "gene_name"])]
    assert cand, "var_names are Ensembl IDs and no symbol column found — tell Claude"
    genes = pd.Index(B.var[cand[0]].astype(str))
    print("Using gene symbols from var column:", cand[0])
print("First genes:", list(genes[:10]))
print("Duplicated gene symbols:", int(genes.duplicated().sum()))

# %% 4. Sanity check on values (must match log1p CP10k)
row = X[0].toarray().ravel(); nz = row[row > 0]
print(f"Value check, first cell: sum(expm1) = {np.expm1(nz).sum():.1f} (expect 10000) | "
      f"max over matrix = {X.max():.2f}")

# %% 5. Labels: ABC = 'B Atypical memory'
obs = B.obs
labels = pd.DataFrame({
    "cell":       obs.index.astype(str),
    "label":      np.where(obs["annotation"].astype(str) == "B Atypical memory", "ABC", "NONABC"),
    "annotation": obs["annotation"].astype(str).values,
    "donor_id":   obs["donor_id"].astype(str).values,
    "age":        obs["age"].values,
    "sex":        obs["sex"].astype(str).values,
})
print("\nLabel counts:\n", labels["label"].value_counts().to_string(),
      f"\nABC prevalence: {(labels['label'] == 'ABC').mean():.3f}")
print(f"Donors: {labels['donor_id'].nunique()} | age {labels['age'].min()}–{labels['age'].max()}")

# %% 6. Marker check — does 'B Atypical memory' look like ABC/DN2?
markers = ["TBX21", "ITGAX", "FCRL5", "ZEB2", "FCRL3", "CR2", "CD27", "FCER2", "IGHD"]
gidx = {g: i for i, g in enumerate(genes) if g in markers and not genes[:i].isin([g]).any()}
ann_b = labels["annotation"].values
tab = {}
for g in markers:
    if g in gidx:
        col = X[:, gidx[g]].toarray().ravel() > 0
        tab[g] = pd.Series(col).groupby(ann_b).mean().mul(100).round(1)
print("\n% of cells detecting each marker, by B subset:")
print(pd.DataFrame(tab).to_string())

# %% 7. Save
sp.save_npz(os.path.join(OUT, "Human_SoundLife_data.npz"), X)
pd.Series(genes).to_csv(os.path.join(OUT, "Human_SoundLife_genes.txt"), index=False, header=False)
labels["cell"].to_csv(os.path.join(OUT, "Human_SoundLife_cells.txt"), index=False, header=False)
labels.to_csv(os.path.join(OUT, "Human_SoundLife_labels.csv"), index=False)
print(f"\nSaved to {OUT} | total time {time.time() - t0:.0f} s")