"""
10_benchmark_celltypist.py  -  head-to-head with CellTypist (Immune_All_Low, human immune model)
--------------------------------------------------------------------------------------------
CellTypist's "Age-associated B cells" probability is scored on EXACTLY the cells our models were
tested on, with the same labels and metrics (PR-AUC, ROC-AUC, recall/precision at its own call):

   Human PBMC (all 124,221 B cells)      -> CellTypist in-species,   our models cross-species
   GSE334868 P1/P3, GSE307415 P1/P3, TMS -> CellTypist cross-species (mouse genes -> human
                                            one-to-one orthologues), our models in-species

Input expression: the same log1p-CP10k matrices (orthologue genes) used by the pipeline, re-scaled
per cell to 10,000 counts over the genes present (CellTypist's required input format).

Setup (once, Anaconda Prompt):   pip install celltypist
Run:                             python python\\10_benchmark_celltypist.py      (~2-30 min)
Best case for CellTypist on human (all genes, native input):
                                 python python\\10_benchmark_celltypist.py --human-full
Output: results/benchmark_celltypist.csv (+ comparison table printed)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abc_config as C                                   # noqa: E402
import abc_utils as U                                    # noqa: E402

try:
    import anndata as ad
    import celltypist
    from celltypist import models
except ImportError:
    sys.exit("Install first:  pip install celltypist   (anndata is installed with it)")

MODEL = os.environ.get("CT_MODEL", "Immune_All_Low.pkl")   # or a path to a .pkl
CHUNK = 20000
OUT = Path(C.RESULTS) / "benchmark_celltypist.csv"
TESTS = [("TMS_test", None, "TMS test"), ("GSE334868", "P1", "GSE334868 P1"),
         ("GSE334868", "P3", "GSE334868 P3"), ("GSE307415", "P1", "GSE307415 P1"),
         ("GSE307415", "P3", "GSE307415 P3"), ("Human", None, "Human PBMC")]


def log(m):
    print(m, flush=True)


# ---- metrics (NumPy, identical to scikit-learn) ----
def _counts(y, p):
    o = np.argsort(-p, kind="mergesort"); y, p = y[o], p[o]
    idx = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tps = np.cumsum(y)[idx].astype(float)
    return tps, (idx + 1) - tps


def pr_auc(y, p):
    tps, fps = _counts(y, p)
    return float(np.sum(np.diff(np.r_[0, tps / tps[-1]]) * tps / (tps + fps)))


def roc_auc(y, p):
    tps, fps = _counts(y, p)
    tpr, fpr = np.r_[0, tps / tps[-1]], np.r_[0, fps / fps[-1]]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def boot_ci(y, p, n=200, seed=42):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    v = [pr_auc(y[i], p[i]) for i in
         (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def human_names(mouse_cols):
    cands = []
    o = getattr(C, "ORTHO", None)
    if o is not None:
        o = Path(o); cands += [o] if o.suffix == ".csv" else [o / "mouse_human_orthologs_1to1.csv"]
    cands.append(Path("D:/ABC_Project/ML_allgenes/resources/mouse_human_orthologs_1to1.csv"))
    f = next((c for c in cands if c.exists()), None)
    if f is None:
        log("  orthologue table not found - using upper-case mouse symbols")
        return [g.upper() for g in mouse_cols]
    t = pd.read_csv(f)
    mc = next(c for c in t.columns if "mouse" in c.lower() or c.lower().startswith("mm"))
    hc = next(c for c in t.columns if "human" in c.lower() or c.lower().startswith("hs"))
    m = t.drop_duplicates(mc).set_index(mc)[hc]
    return [m.get(g, g.upper()) for g in mouse_cols]


def to_cp10k(X):
    """log1p(CP10k on all genes) -> log1p(CP10k over the genes present), sparse, float32."""
    X = X.tocsr().astype(np.float32, copy=True)
    X.data = np.expm1(X.data)
    tot = np.asarray(X.sum(axis=1)).ravel()
    tot[tot == 0] = 1
    X = sp.diags((1e4 / tot).astype(np.float32)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def ct_scores(X, genes, abc_col):
    probs, labs = [], []
    for i in range(0, X.shape[0], CHUNK):
        a = ad.AnnData(X=X[i:i + CHUNK], var=pd.DataFrame(index=genes))
        a.var_names_make_unique()
        r = celltypist.annotate(a, model=MODEL, majority_voting=False)
        probs.append(r.probability_matrix[abc_col].values)
        labs.append(r.predicted_labels["predicted_labels"].astype(str).values)
    return np.concatenate(probs), np.concatenate(labs)


def human_full_genes(abc_col):
    """CellTypist on ALL human genes (Human_SoundLife_data.npz from 01b_export_human_soundlife.py),
    i.e. its native input with every model feature available - its best-case score."""
    base = Path(getattr(C, "DATA_RAW", "D:/ABC_Project/ML_allgenes"))
    cands = [base / "Human_SoundLife_data.npz", Path("D:/ABC_Project/ML_allgenes/Human_SoundLife_data.npz")]
    f = next((c for c in cands if c.exists()), None)
    if f is None:
        sys.exit("Human_SoundLife_data.npz not found in: " + ", ".join(map(str, cands)))
    X = sp.load_npz(f).tocsr().astype(np.float32)
    genes = pd.read_csv(f.with_name("Human_SoundLife_genes.txt"), header=None)[0].astype(str).tolist()
    lab = pd.read_csv(f.with_name("Human_SoundLife_labels.csv"))
    y = (lab["label"] == "ABC").astype(int).values
    log(f"  Human (all genes): {X.shape[0]:,} cells x {X.shape[1]:,} genes | "
        f"row sum check {np.expm1(X[:5].toarray()).sum(1).round(0)}")
    p, labs = ct_scores(X, genes, abc_col)
    call = labs == abc_col
    lo, hi = boot_ci(y, p)
    row = {"test": "Human PBMC (all genes)", "n": len(y), "n_ABC": int(y.sum()),
           "prevalence": round(y.mean(), 4), "PR_AUC": round(pr_auc(y, p), 3), "PR_lo": round(lo, 3),
           "PR_hi": round(hi, 3), "ROC_AUC": round(roc_auc(y, p), 3),
           "recall_call": round(call[y == 1].mean(), 3),
           "precision_call": round(y[call].mean(), 3) if call.any() else np.nan,
           "top_label_of_true_ABC": pd.Series(labs[y == 1]).value_counts().index[0]}
    log(f"    Human PBMC, all genes: PR-AUC {row['PR_AUC']:.3f} [{lo:.3f}-{hi:.3f}] | ROC-AUC "
        f"{row['ROC_AUC']:.3f} | recall {row['recall_call']:.2f} | precision {row['precision_call']}")
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    if len(old):
        old = old[old["test"] != row["test"]]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(OUT, index=False)
    log(f"  appended to {OUT}")


def main():
    t0 = time.time()
    if not Path(MODEL).exists():
        models.download_models(model=MODEL)
    mdl = models.Model.load(model=MODEL)
    abc_col = next((c for c in mdl.cell_types if "age-associated" in c.lower()), None)
    if abc_col is None:
        sys.exit("No 'Age-associated B cells' class in this model. B-cell classes: "
                 + ", ".join(c for c in mdl.cell_types if "B cell" in c or "B cells" in c))
    if "--human-full" in sys.argv:
        human_full_genes(abc_col); return
    feat = set(mdl.features)
    log(f"CellTypist {celltypist.__version__} | {MODEL}: {len(mdl.cell_types)} classes, "
        f"{len(feat)} features | ABC class = '{abc_col}'")

    rows, cache = [], {}
    for set_name, part, label in TESTS:
        if set_name not in cache:
            X, obs, cols = U.load_set(set_name)
            genes = human_names(cols)
            log(f"  {set_name}: {X.shape[0]:,} cells | {len(feat & set(genes)):,}/{len(feat)} "
                f"CellTypist features present")
            cache[set_name] = (to_cp10k(X), obs, genes)
        X, obs, genes = cache[set_name]
        msk = np.ones(len(obs), bool) if part is None else (obs["part"].values == part)
        y = (obs.loc[msk, "label"] == "ABC").astype(int).values
        p, lab = ct_scores(X[np.where(msk)[0]], genes, abc_col)
        call = lab == abc_col
        lo, hi = boot_ci(y, p)
        rows.append({"test": label, "n": int(msk.sum()), "n_ABC": int(y.sum()),
                     "prevalence": round(y.mean(), 4), "PR_AUC": round(pr_auc(y, p), 3),
                     "PR_lo": round(lo, 3), "PR_hi": round(hi, 3), "ROC_AUC": round(roc_auc(y, p), 3),
                     "recall_call": round(call[y == 1].mean(), 3),
                     "precision_call": round(y[call].mean(), 3) if call.any() else np.nan,
                     "top_label_of_true_ABC": pd.Series(lab[y == 1]).value_counts().index[0]})
        log(f"    {label:13s} PR-AUC {rows[-1]['PR_AUC']:.3f} [{lo:.3f}-{hi:.3f}] | ROC-AUC "
            f"{rows[-1]['ROC_AUC']:.3f} | recall {rows[-1]['recall_call']:.2f} "
            f"| most common label for true ABCs: {rows[-1]['top_label_of_true_ABC']}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)

    # ---- side-by-side with our models (PR-AUC, G1) ----
    ours = []
    for f in sorted(Path(C.RESULTS).glob("stage*_results.csv")):
        d = pd.read_csv(f)
        d = d[d.gene_set.astype(str).str.startswith("G1") & ~d["labels"].astype(str).str.contains("high|hc")]
        ours.append(d)
    if not ours:
        log(f"\n  (no stage*_results.csv found for the side-by-side table)\n  wrote {OUT}"); return
    ours = pd.concat(ours)
    ours["test_n"] = ours["test"].astype(str).str.replace("_", " ").str.replace("Human SoundLife", "Human PBMC")
    ver = {"stage1_model": "TMS only", "before": "TMS only"}
    pick = []
    for m in (C.PRIMARY_MODEL, "RBF_SVM_PCA50", "LogReg_L1"):
        for t in res.test:
            q = ours[(ours.model == m) & (ours.test_n == t)]
            src = q[q["eval"].isin(["stage1_model", "before"])]
            ds = t.split()[0]
            adv = {"GSE334868": ["stage2_model", "after"], "GSE307415": ["stage3_model"],
                   "Human": ["stage3_model"], "TMS": []}[ds]
            ada = q[q["eval"].isin(adv)]
            pick.append({"test": t, "model": m,
                         "TMS_only": src.PR_AUC.iloc[0] if len(src) else np.nan,
                         "adapted": ada.PR_AUC.iloc[0] if len(ada) else np.nan})
    tab = pd.DataFrame(pick).pivot_table(index="test", columns="model", values=["TMS_only", "adapted"])
    tab.columns = [f"{m} ({v})" for v, m in tab.columns]
    tab = tab.reindex([t for _, _, t in TESTS])
    tab.insert(0, "CellTypist", res.set_index("test").PR_AUC.reindex(tab.index).values)
    pd.set_option("display.width", 220)
    log("\n=== PR-AUC on identical test cells (G1 for our models) ===")
    log(tab.round(3).to_string())
    log(f"\n  wrote {OUT}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
