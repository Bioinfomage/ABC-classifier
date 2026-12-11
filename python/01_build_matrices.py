# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:04:16 2026

@author: ia402785
"""

# =============================================================================
# 01_build_matrices.py
# Purpose : (1) define gene sets G1 / G2 / G3
#           (2) align all 5 matrices (TMS train/test, GSE334868, GSE307415, Human)
#               to mouse-symbol columns
#           (3) build unified metadata (label, high-confidence label, part, group)
#           (4) write ALL split files once
# =============================================================================

# %% Setup
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold
import abc_config as C
t0 = time.time()

def load_mtx(tag):                         # R export: genes x cells -> cells x genes (CSR)
    X = scipy.io.mmread(C.DATA_RAW / f"{tag}_data.mtx").T.tocsr().astype(np.float32)
    genes = (C.DATA_RAW / f"{tag}_genes.txt").read_text().splitlines()
    cells = (C.DATA_RAW / f"{tag}_cells.txt").read_text().splitlines()
    assert X.shape == (len(cells), len(genes)), tag
    return X, genes, cells

def align(X, src_genes, target_genes, rename=None):
    """Reorder columns of X to target_genes (missing -> zero column)."""
    src = {g: i for i, g in enumerate(src_genes)}
    if rename is not None:                 # human: target (mouse) symbol -> human symbol
        pairs = [(src[rename[g]], j) for j, g in enumerate(target_genes) if rename.get(g) in src]
    else:
        pairs = [(src[g], j) for j, g in enumerate(target_genes) if g in src]
    si, ti = zip(*pairs)
    S = sp.csr_matrix((np.ones(len(si), np.float32), (si, ti)), shape=(len(src_genes), len(target_genes)))
    return (X @ S).tocsr(), len(target_genes) - len(pairs)

# %% 1. Load the five matrices
Xtr, g_tr, c_tr = load_mtx("TMS_train")
Xte, g_te, c_te = load_mtx("TMS_test")
XG,  g_G,  c_G  = load_mtx("GSE334868")
XS,  g_S,  c_S  = load_mtx("GSE307415")
XH = sp.load_npz(C.DATA_RAW / "Human_SoundLife_data.npz").tocsr().astype(np.float32)
g_H = (C.DATA_RAW / "Human_SoundLife_genes.txt").read_text().splitlines()
c_H = (C.DATA_RAW / "Human_SoundLife_cells.txt").read_text().splitlines()
for n, X in [("TMS_train", Xtr), ("TMS_test", Xte), ("GSE334868", XG), ("GSE307415", XS), ("Human", XH)]:
    print(f"{n:10s} {X.shape[0]:>7,} cells x {X.shape[1]:>6,} genes | max {X.max():.2f}")

# %% 2. Gene sets
orth = pd.read_csv(C.ORTHO)
m2h = dict(zip(orth["mouse_symbol"], orth["human_symbol"]))
idx_tr = {g: i for i, g in enumerate(g_tr)}
cand = [g for g in orth["mouse_symbol"] if g in idx_tr]
det = np.asarray((Xtr[:, [idx_tr[g] for g in cand]] > 0).mean(axis=0)).ravel()
G1 = [g for g, f in zip(cand, det) if f >= C.MIN_DETECT_FRAC]

# G2: Seurat-style binned normalised dispersion on TMS TRAIN only (no test/external data)
Xg = Xtr[:, [idx_tr[g] for g in G1]]
mu = np.asarray(Xg.mean(axis=0)).ravel()
var = np.asarray(Xg.multiply(Xg).mean(axis=0)).ravel() - mu ** 2
disp = np.log(np.maximum(var, 1e-12) / np.maximum(mu, 1e-12))
bins = pd.cut(mu, bins=20)
z = pd.Series(disp).groupby(bins, observed=False).transform(lambda x: (x - x.mean()) / (x.std() if x.std() > 0 else 1))
G2 = [G1[i] for i in np.argsort(-z.fillna(-np.inf).values)[:C.N_HVG]]

G3 = [g for g in pd.read_csv(C.TMS_ML / "ABC_train_matrix.csv.gz", nrows=1, index_col="cell").columns]

print(f"\nG1 Orthologue_all     : {len(G1):,} genes (1:1 orthologues, all 4 datasets, >= {C.MIN_DETECT_FRAC:.0%} TMS train)")
print(f"G2 Orthologue_HVG2000 : {len(G2):,} genes (subset of G1)")
print(f"G3 Original_HVG2000   : {len(G3):,} genes (mouse only) | in G1: {len(set(G3) & set(G1)):,}")
key = ["Tbx21", "Itgax", "Zeb2", "Fcrl5", "Zbtb32", "Bhlhe41", "Cr2", "Fcer2a", "Cd72", "Zbtb20", "Apoe", "Adgre1"]
print("Key genes in G1:", {g: g in G1 for g in key})
print("Key genes in G2:", {g: g in G2 for g in key})

for name, gl in [("G1_Orthologue_all", G1), ("G2_Orthologue_HVG2000", G2), ("G3_Original_HVG2000", G3)]:
    (C.FEATURES / f"{name}_mouse.txt").write_text("\n".join(gl))
(C.FEATURES / "G1_Orthologue_all_human.txt").write_text("\n".join(m2h[g] for g in G1))

# %% 3. Align matrices (mouse: columns = G1 + G3-only genes; human: columns = G1)
U = G1 + [g for g in G3 if g not in set(G1)]
out = {}
for n, X, gl in [("TMS_train", Xtr, g_tr), ("TMS_test", Xte, g_te), ("GSE334868", XG, g_G), ("GSE307415", XS, g_S)]:
    Xa, miss = align(X, gl, U); out[n] = Xa
    print(f"{n:10s} aligned to {len(U):,} columns | missing (zero-filled): {miss}")
XHa, missH = align(XH, g_H, G1, rename=m2h); out["Human"] = XHa
print(f"{'Human':10s} aligned to {len(G1):,} columns (G1, mouse symbols) | missing: {missH}")

# %% 4. Unified metadata
def tms_obs(cells, lab_file):
    lab = pd.read_csv(C.TMS_ML / lab_file).set_index("cell").loc[cells]
    grp = [c.split("_")[0] + "_" + c.split("_")[1] if c.startswith("10X_P") else "_".join(c.split("_")[:5])
           for c in cells]
    age = [("3m" if c.startswith("10X_P") else c.split("_")[1]) for c in cells]
    return pd.DataFrame({"cell": cells, "label": lab["label"].values, "label_hc": lab["label"].values,
                         "group": grp, "sex": "F", "age": age, "subtype": lab["cluster"].astype(str).values})

obs = {"TMS_train": tms_obs(c_tr, "ABC_train_labels.csv"),
       "TMS_test":  tms_obs(c_te, "ABC_test_labels.csv")}

lg = pd.read_csv(C.LABELS["GSE334868"]).set_index("cell").loc[c_G]
thr = np.percentile(lg.loc[lg["label"] == "NONABC", "ABC_score"], 95)
hc = np.where((lg["label"] == "ABC") & (lg["ABC_score"] > thr), "ABC",
     np.where((lg["label"] == "NONABC") & (lg["ABC_score"] <= thr), "NONABC", "ambiguous"))
obs["GSE334868"] = pd.DataFrame({"cell": c_G, "label": lg["label"].values, "label_hc": hc,
                                 "group": lg["sample_id"].values, "sex": lg["Sex"].values, "age": "4m",
                                 "subtype": lg["cluster"].astype(str).values})

ls_ = pd.read_csv(C.LABELS["GSE307415"]).set_index("cell").loc[c_S]
obs["GSE307415"] = pd.DataFrame({"cell": c_S, "label": ls_["label"].values, "label_hc": ls_["label"].values,
                                 "group": "F5581_pool", "sex": "NA", "age": "NA",
                                 "subtype": ls_["population"].values})

lh = pd.read_csv(C.LABELS["Human"]).set_index("cell").loc[c_H]
gH = {g: i for i, g in enumerate(g_H)}
abc_marker = np.asarray((XH[:, [gH["TBX21"], gH["ITGAX"], gH["FCRL5"]]] > 0).sum(axis=1)).ravel() > 0
hc_h = np.where(lh["label"] == "NONABC", "NONABC", np.where(abc_marker, "ABC", "ambiguous"))
obs["Human"] = pd.DataFrame({"cell": c_H, "label": lh["label"].values, "label_hc": hc_h,
                             "group": lh["donor_id"].values, "sex": lh["sex"].values,
                             "age": lh["age"].values, "subtype": lh["annotation"].values})

# %% 5. Parts (splits) — written once
obs["TMS_train"]["part"] = "train"
obs["TMS_test"]["part"] = "test"
part_map = {s: p for p, ss in C.GSE334868_PARTS.items() for s in ss}
obs["GSE334868"]["part"] = obs["GSE334868"]["group"].map(part_map)
assert obs["GSE334868"]["part"].notna().all()
partS = np.empty(len(c_S), dtype=object)
skf = StratifiedKFold(n_splits=C.GSE307415_N_PARTS, shuffle=True, random_state=C.SEED)
for k, (_, idx) in enumerate(skf.split(np.zeros(len(c_S)), obs["GSE307415"]["subtype"])):
    partS[idx] = f"P{k + 1}"
obs["GSE307415"]["part"] = partS
obs["Human"]["part"] = "test"

for n, o in obs.items():
    for p in sorted(o["part"].unique()):
        (C.SPLITS / f"{n}_{p}_cells.txt").write_text("\n".join(o.loc[o["part"] == p, "cell"]))

# %% 6. Save aligned matrices + metadata (processed data, NOT for GitHub)
for n in out:
    sp.save_npz(C.PROC / f"{n}_X.npz", out[n])
    obs[n].to_csv(C.PROC / f"{n}_obs.csv", index=False)
(C.PROC / "mouse_columns.txt").write_text("\n".join(U))
(C.PROC / "human_columns.txt").write_text("\n".join(G1))

# %% 7. Summary (also saved as a manifest for the README)
rows = []
for n, o in obs.items():
    for p, g in o.groupby("part"):
        rows.append({"dataset": n, "part": p, "cells": len(g), "ABC": int((g["label"] == "ABC").sum()),
                     "ABC_prev": round((g["label"] == "ABC").mean(), 3),
                     "ABC_highconf": int((g["label_hc"] == "ABC").sum()),
                     "ambiguous": int((g["label_hc"] == "ambiguous").sum()),
                     "groups": g["group"].nunique()})
summ = pd.DataFrame(rows)
print("\n=== Dataset / split summary ===\n", summ.to_string(index=False))
summ.to_csv(C.RESULTS / "dataset_split_summary.csv", index=False)
json.dump({"seed": C.SEED, "G1": len(G1), "G2": len(G2), "G3": len(G3),
           "GSE334868_highconf_threshold": float(thr), "GSE334868_parts": C.GSE334868_PARTS},
          open(C.RESULTS / "build_manifest.json", "w"), indent=2)
print(f"\nDone in {time.time() - t0:.0f} s")