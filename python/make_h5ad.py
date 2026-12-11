"""
make_h5ad.py  -  turn an export folder (counts_cells_x_genes.mtx, genes.txt, obs.csv) into one .h5ad
for python/abc_predict_adapt.py.   Written by R/shared/export_full_genes_for_classifier.R.

Run:  python python/make_h5ad.py D:/ABC_Project/GSE233321_ABC/full_genes_export
Output: <folder>/cells_all_genes.h5ad   (raw counts; abc_predict_adapt.py normalises them itself)
"""
import sys
from pathlib import Path

import pandas as pd
try:                                    # pandas >= 2.1/3.0 stores text as Arrow strings,
    pd.options.future.infer_string = False   # which anndata cannot write -> keep plain objects
except Exception:
    pass
import scipy.io
import scipy.sparse as sp

try:
    import anndata as ad
except ImportError:
    sys.exit("pip install anndata")

d = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
X = sp.csr_matrix(scipy.io.mmread(d / "counts_cells_x_genes.mtx"), dtype="float32")
genes = (d / "genes.txt").read_text().split()
obs = pd.read_csv(d / "obs.csv", dtype={"cell": object}).set_index("cell")
assert X.shape == (len(obs), len(genes)), f"shape {X.shape} vs {len(obs)} cells, {len(genes)} genes"
obs.index = pd.Index([str(i) for i in obs.index], dtype=object, name=None)
for c in obs.columns:                   # text columns -> categorical with plain-object categories
    if not pd.api.types.is_numeric_dtype(obs[c]):
        vals = [str(v) for v in obs[c]]
        obs[c] = pd.Categorical(vals, categories=pd.Index(sorted(set(vals)), dtype=object))
var = pd.DataFrame(index=pd.Index([str(g) for g in genes], dtype=object))
a = ad.AnnData(X=X, obs=obs, var=var)
a.var_names_make_unique()
out = d / "cells_all_genes.h5ad"
a.write_h5ad(out, compression="gzip")
print(f"wrote {out}: {a.n_obs:,} cells x {a.n_vars:,} genes")
