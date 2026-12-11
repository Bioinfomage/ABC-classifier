# =============================================================================
# abc_utils.py — shared helpers: loading, gene-set slicing, metrics, bootstrap CI,
#                resumable results writing (fixed column layout for all stages)
# =============================================================================
import numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
import abc_config as C

# ---- Fixed layout for every results file (Stages 1-4) ----
RESULT_COLS = ["stage", "gene_set", "model", "train", "eval", "test", "labels",
               "n", "n_ABC", "prevalence",
               "PR_AUC", "PR_lo", "PR_hi", "ROC_AUC", "ROC_lo", "ROC_hi",
               "precision", "recall", "F1", "TP", "FP", "FN", "TN",
               "fold_sd_PR", "fit_s"]


def load_set(name):
    """Return (X sparse cells x columns, obs DataFrame, column gene list)."""
    X = sp.load_npz(C.PROC / f"{name}_X.npz").tocsr()
    obs = pd.read_csv(C.PROC / f"{name}_obs.csv")
    cols = (C.PROC / ("human_columns.txt" if name == "Human" else "mouse_columns.txt")).read_text().splitlines()
    assert X.shape == (len(obs), len(cols)), name
    return X, obs, cols


def gene_sets():
    """The three pre-specified gene sets (mouse symbols)."""
    return {"G1_Orthologue_all":     (C.FEATURES / "G1_Orthologue_all_mouse.txt").read_text().splitlines(),
            "G2_Orthologue_HVG2000": (C.FEATURES / "G2_Orthologue_HVG2000_mouse.txt").read_text().splitlines(),
            "G3_Original_HVG2000":   (C.FEATURES / "G3_Original_HVG2000_mouse.txt").read_text().splitlines()}


def dense(X, cols, genes, rows=None):
    """Dense float32 matrix of the given genes (columns), optionally a row subset."""
    ci = {g: i for i, g in enumerate(cols)}
    missing = [g for g in genes if g not in ci]
    if missing:
        raise ValueError(f"{len(missing)} genes not available in this dataset (e.g. {missing[:3]})")
    M = X if rows is None else X[rows]
    return M[:, [ci[g] for g in genes]].toarray().astype(np.float32)


def metrics(y, p, thr=0.5):
    """Threshold-free (PR-AUC, ROC-AUC) and threshold-based (0.5) metrics."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": len(y), "n_ABC": int(y.sum()), "prevalence": round(float(y.mean()), 4),
            "PR_AUC": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def bootstrap_ci(y, p, n_boot=1000, seed=C.SEED):
    """Stratified bootstrap 95% CI for PR-AUC and ROC-AUC."""
    y = np.asarray(y).astype(int); p = np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pr, roc = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        pr.append(average_precision_score(y[idx], p[idx]))
        roc.append(roc_auc_score(y[idx], p[idx]))
    return {"PR_lo": np.percentile(pr, 2.5), "PR_hi": np.percentile(pr, 97.5),
            "ROC_lo": np.percentile(roc, 2.5), "ROC_hi": np.percentile(roc, 97.5)}


def already_done(path, **keys):
    """True if a row matching all key=value pairs already exists in the results file."""
    path = Path(path)
    if not path.exists():
        return False
    df = pd.read_csv(path)
    m = np.ones(len(df), bool)
    for k, v in keys.items():
        if k not in df.columns:
            return False
        m &= (df[k].astype(str) == str(v)).values
    return bool(m.any())


def append_row(path, row):
    """Append one result row with a FIXED column layout (blank where not applicable)."""
    path = Path(path)
    extra = [k for k in row if k not in RESULT_COLS]
    if extra:
        raise ValueError(f"Unknown result columns: {extra}")
    pd.DataFrame([row]).reindex(columns=RESULT_COLS).to_csv(
        path, mode="a", header=not path.exists(), index=False)