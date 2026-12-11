"""
abc_predict_adapt.py  -  use the ABC classifier on YOUR data, or adapt it with YOUR labelled cells
------------------------------------------------------------------------------------------------
Works on any single-cell or single-nucleus transcriptomic data (mouse or human), from any tissue, disease
or condition. Needs only the release folder (download ABC-classifier_release_v1.zip from the GitHub
Releases page and unzip it) and an .h5ad file of B cells.

1) PREDICT  -  probability that each cell is an ABC
   python abc_predict_adapt.py predict --release ABC-classifier_release_v1 --input my_bcells.h5ad --out my_run
       options: --model LR|RBFSVM|LR_tmsonly (default LR)   --sample-col donor   --threshold 0.5
                --label-col annotation --positive ABC   (score against labels you already have)
                --drop-col annotation --drop-values Plasma   (remove cells, e.g. plasma cells)

2) ADAPT  -  retrain the classifier with your labelled cells and measure the gain
   python abc_predict_adapt.py adapt --release ABC-classifier_release_v1 --input my_labelled.h5ad \
          --label-col celltype --positive ABC --sample-col mouse --name MyLupusKidney --out my_adapt
       options: --model auto|LR|RBFSVM (auto: RBF SVM if >= 200 ABCs available for training, else LR)
                --holdout 0.33 (fraction of SAMPLES held out for the before/after test)
                --balance (each dataset resampled to 50 % ABC)   --add-to-pool (save an extended pool)

   Your samples are split into an adaptation part (added to training) and a held-out part (never trained
   on). The held-out part is scored by the released model (BEFORE) and the adapted model (AFTER), so you
   see what adaptation buys on your own data. With --add-to-pool, your adaptation cells are added to the
   training pool so they can be contributed back (see CONTRIBUTING.md).

Input .h5ad: cells x genes; gene symbols as var_names (mouse "Tbx21" or human "TBX21"); raw counts or
log1p(CP10k). Restrict it to B cells first (the classifier was trained on B cells, not other immune cells).
Requires: numpy, scipy, pandas, scikit-learn, joblib, anndata.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 42
MODEL_FILES = {"LR": "abc_LR_v1.joblib", "RBFSVM": "abc_RBFSVM_v1.joblib", "LR_tmsonly": "abc_LR_tmsonly.joblib"}


def log(m):
    print(m, flush=True)


# ------------------------------------------------------------------ metrics (same as the paper)
def _counts(y, p):
    o = np.argsort(-p, kind="mergesort"); y, p = y[o], p[o]
    idx = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tps = np.cumsum(y)[idx].astype(float)
    return tps, (idx + 1) - tps


def pr_auc(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    tps, fps = _counts(y, p)
    return float(np.sum(np.diff(np.r_[0, tps / tps[-1]]) * tps / (tps + fps)))


def roc_auc(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    tps, fps = _counts(y, p)
    tpr, fpr = np.r_[0, tps / tps[-1]], np.r_[0, fps / fps[-1]]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def scores(y, p, thr=0.5):
    call = p >= thr
    return {"n": int(len(y)), "n_ABC": int(y.sum()), "prevalence": round(float(y.mean()), 4),
            "PR_AUC": round(pr_auc(y, p), 3), "ROC_AUC": round(roc_auc(y, p), 3),
            "recall": round(float(call[y == 1].mean()), 3) if y.sum() else np.nan,
            "precision": round(float(y[call].mean()), 3) if call.any() else np.nan}


# ------------------------------------------------------------------ input
def read_input(path, layer=None, gene_col=None):
    try:
        import anndata as ad
    except ImportError:
        sys.exit("pip install anndata")
    a = ad.read_h5ad(path)
    X = a.layers[layer] if layer else a.X
    X = sp.csr_matrix(X, dtype=np.float32)
    if gene_col:
        if gene_col not in a.var:
            sys.exit(f"--gene-col '{gene_col}' not in var: {list(a.var.columns)}")
        genes = [str(g) for g in a.var[gene_col]]
    else:
        genes = [str(g) for g in a.var_names]
    if X.shape[1] < 5000:
        log(f"  WARNING: only {X.shape[1]:,} genes in this file (e.g. highly variable genes only). The classifier "
            "needs the full gene set; export all genes for a fair result.")
    return a, X, genes


def drop_cells(ad_, X, col, values):
    """Remove cells whose obs[col] is in the comma-separated list `values` (e.g. plasma cells)."""
    if not col:
        return ad_, X
    if col not in ad_.obs:
        sys.exit(f"--drop-col '{col}' not in obs: {list(ad_.obs.columns)}")
    vals = [v.strip() for v in values.split(",") if v.strip()]
    keep = ~ad_.obs[col].astype(str).isin(vals).values
    log(f"  dropped {int((~keep).sum()):,} cells with {col} in {vals}; {int(keep.sum()):,} cells kept")
    return ad_[keep].copy(), X[np.where(keep)[0]]


def to_log_cp10k(X):
    """Raw counts -> log1p(CP10k) over all genes. Already-normalised data are detected and kept."""
    sample = X[:min(500, X.shape[0])].data
    integer = sample.size > 0 and np.allclose(sample, np.round(sample))   # counts are whole numbers
    if integer:
        tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
        X = sp.diags((1e4 / tot).astype(np.float32)) @ X
        X.data = np.log1p(X.data)
        log("  input: raw counts -> normalised to log1p(counts per 10,000)")
    else:
        log("  input: looks log-normalised already (used as is; it must be log1p counts per 10,000)")
    return X.tocsr()


def align(X, genes_in, release):
    mouse = (release / "genes_G1_mouse.txt").read_text().split()
    human = (release / "genes_G1_human.txt").read_text().split()
    gin = set(genes_in)
    hm, hh = len(gin & set(mouse)), len(gin & set(human))
    ref, species = (human, "human") if hh > hm else (mouse, "mouse")
    pos = {g: i for i, g in enumerate(genes_in)}
    src = [pos.get(g, -1) for g in ref]
    have = np.array([s >= 0 for s in src])
    cov = have.mean()
    log(f"  species detected: {species} | {have.sum():,}/{len(ref):,} model genes found ({100 * cov:.0f} %)")
    if cov < 0.7:
        log("  WARNING: fewer than 70 % of model genes found - check gene symbols; predictions will be weaker.")
    Xc = X.tocsc()
    cols = [Xc[:, s] if s >= 0 else sp.csc_matrix((X.shape[0], 1), dtype=np.float32) for s in src]
    return sp.hstack(cols).tocsr(), species, cov


def predict_proba(model, X, chunk=20000):
    return np.concatenate([model.predict_proba(X[i:i + chunk].toarray())[:, 1]
                           for i in range(0, X.shape[0], chunk)])


def load_model(release, name):
    import joblib
    f = release / "models" / MODEL_FILES[name]
    if not f.exists():
        sys.exit(f"model file not found: {f}")
    return joblib.load(f)


# ------------------------------------------------------------------ commands
def cmd_predict(a):
    release, out = Path(a.release), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ad_, X, genes = read_input(a.input, a.layer, a.gene_col)
    log(f"  {X.shape[0]:,} cells x {X.shape[1]:,} genes")
    ad_, X = drop_cells(ad_, X, a.drop_col, a.drop_values)
    X, species, cov = align(to_log_cp10k(X), genes, release)
    model = load_model(release, a.model)
    p = predict_proba(model, X)
    res = pd.DataFrame({"cell": ad_.obs_names, "p_ABC": p.round(4), "ABC_call": p >= a.threshold})
    if a.sample_col:
        res[a.sample_col] = ad_.obs[a.sample_col].values
        per = res.groupby(a.sample_col).agg(cells=("p_ABC", "size"),
                                            ABC_percent=("ABC_call", lambda s: round(100 * s.mean(), 2)),
                                            mean_p_ABC=("p_ABC", "mean")).round(4)
        per.to_csv(out / "abc_per_sample.csv")
        log(f"\n  ABC % per {a.sample_col}:\n{per.to_string()}")
    if a.label_col:                      # optional: score against your own labels
        y = (ad_.obs[a.label_col].astype(str).values == a.positive).astype(int)
        res["label_ABC"] = y
        sc = scores(y, p, a.threshold)
        pd.DataFrame([dict(model=a.model, **sc)]).to_csv(out / "abc_scores_vs_labels.csv", index=False)
        log(f"\n=== Against your labels ('{a.positive}' in '{a.label_col}'): {sc['n']:,} cells, {sc['n_ABC']:,} ABC, "
            f"chance PR-AUC {sc['prevalence']:.3f} ===\n  PR-AUC {sc['PR_AUC']} | ROC-AUC {sc['ROC_AUC']} | "
            f"recall {sc['recall']} | precision {sc['precision']}")
    res.to_csv(out / "abc_predictions.csv", index=False)
    log(f"\n  {int(res.ABC_call.sum()):,} of {len(res):,} cells called ABC at threshold {a.threshold} "
        f"({100 * res.ABC_call.mean():.1f} %)\n  wrote {out / 'abc_predictions.csv'}")
    log("  Note: the 0.5 threshold may not suit new data. If you can label some cells, run `adapt`, or pick the "
        "threshold on labelled cells. Rank-based use (top-scoring cells) transfers more reliably.")


def domain_balance(parts, rng):
    Xs, ys = [], []
    for X, y in parts:
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        if len(pos) == 0 or len(neg) == 0:
            Xs.append(X); ys.append(y); continue
        n = max(len(pos), len(neg))
        idx = np.r_[rng.choice(pos, n, replace=len(pos) < n), rng.choice(neg, n, replace=len(neg) < n)]
        Xs.append(X[idx]); ys.append(y[idx])
    return sp.vstack(Xs).tocsr(), np.concatenate(ys)


def cmd_adapt(a):
    from sklearn.base import clone
    import joblib
    t0 = time.time()
    release, out = Path(a.release), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    ad_, X, genes = read_input(a.input, a.layer, a.gene_col)
    ad_, X = drop_cells(ad_, X, a.drop_col, a.drop_values)
    if a.label_col not in ad_.obs:
        sys.exit(f"label column '{a.label_col}' not in obs: {list(ad_.obs.columns)}")
    y = (ad_.obs[a.label_col].astype(str).values == a.positive).astype(int)
    log(f"  {X.shape[0]:,} labelled cells, {y.sum():,} ABC ({100 * y.mean():.1f} %) [label '{a.positive}' in '{a.label_col}']")
    if y.sum() < 10:
        sys.exit("Need at least 10 labelled ABCs to adapt.")
    X, species, cov = align(to_log_cp10k(X), genes, release)

    # ---- split by sample (preferred) or by cell ----
    if a.sample_col and ad_.obs[a.sample_col].nunique() >= 3:
        s = ad_.obs[a.sample_col].astype(str).values
        u = np.array(sorted(set(s))); rng.shuffle(u)
        n_hold = max(1, int(round(a.holdout * len(u))))
        hold = np.isin(s, u[:n_hold])
        log(f"  held-out {a.sample_col}s ({n_hold} of {len(u)}): {', '.join(u[:n_hold])}")
        split = "by sample"
    else:
        hold = np.zeros(len(y), bool)
        for cls in (0, 1):
            idx = np.where(y == cls)[0]; rng.shuffle(idx)
            hold[idx[:int(round(a.holdout * len(idx)))]] = True
        split = "by cell"
        log("  WARNING: fewer than 3 samples (or no --sample-col): splitting by cell. Held-out cells share "
            "samples with training cells, so the AFTER score may be optimistic.")
    names_a = np.asarray(ad_.obs_names)[~hold]
    samp_a = ad_.obs[a.sample_col].values[~hold] if a.sample_col else np.array([a.name] * int((~hold).sum()))
    Xa, ya, Xh, yh = X[~hold], y[~hold], X[hold], y[hold]
    if a.max_cells and len(ya) > a.max_cells:     # keep all ABCs, subsample non-ABCs (memory)
        pos, neg = np.where(ya == 1)[0], np.where(ya == 0)[0]
        neg = rng.choice(neg, max(a.max_cells - len(pos), 0), replace=False)
        sel = np.sort(np.r_[pos, neg])
        log(f"  adaptation part subsampled to {len(sel):,} cells (all {len(pos):,} ABC kept; --max-cells {a.max_cells})")
        Xa, ya, names_a, samp_a = Xa[sel], ya[sel], names_a[sel], samp_a[sel]
    log(f"  adaptation part: {len(ya):,} cells ({ya.sum()} ABC) | held-out part: {len(yh):,} cells ({yh.sum()} ABC)")
    if yh.sum() == 0:
        sys.exit("No ABCs in the held-out part - use more samples or a different --holdout.")

    # ---- choose model ----
    name = a.model if a.model != "auto" else ("RBFSVM" if ya.sum() >= 200 else "LR")
    log(f"  model: {name}" + (" (auto: >= 200 ABCs for training)" if a.model == "auto" and name == "RBFSVM"
                                else " (auto: < 200 ABCs for training)" if a.model == "auto" else ""))
    released = load_model(release, name)
    before = scores(yh, predict_proba(released, Xh))

    # ---- pool + your adaptation cells ----
    man = json.loads((release / "manifest.json").read_text())
    v = man["version"]
    Xp = sp.load_npz(release / "pool" / f"abc_pool_{v}.npz").tocsr()
    op = pd.read_csv(release / "pool" / f"abc_pool_{v}_obs.csv")
    yp = op["label"].values.astype(int)
    log(f"  training pool {v}: {Xp.shape[0]:,} cells ({yp.sum():,} ABC) + your {len(ya):,} cells")
    if a.balance:
        parts = [(Xp[np.where(op.dataset.values == d)[0]], yp[op.dataset.values == d]) for d in op.dataset.unique()]
        Xtr, ytr = domain_balance(parts + [(Xa, ya)], rng)
        log(f"  domain-balanced training set: {len(ytr):,} cells")
    else:
        Xtr, ytr = sp.vstack([Xp, Xa]).tocsr(), np.r_[yp, ya]
    model = clone(released)             # identical hyper-parameters to the released model
    log("  training ..." + (" (RBF SVM: this can take several minutes)" if name == "RBFSVM" else ""))
    model.fit(Xtr.toarray(), ytr)
    after = scores(yh, predict_proba(model, Xh))

    rep = pd.DataFrame([dict(model=name, version="released (before)", **before),
                        dict(model=name, version="adapted (after)", **after)])
    rep.to_csv(out / "adaptation_report.csv", index=False)
    joblib.dump(model, out / f"abc_{name}_{v}+{a.name}.joblib")
    log(f"\n=== Held-out {split} ({len(yh):,} cells, {yh.sum()} ABC, chance PR-AUC {yh.mean():.3f}) ===")
    log(rep[["version", "PR_AUC", "ROC_AUC", "recall", "precision"]].to_string(index=False))
    log(f"\n  saved adapted model: {out / f'abc_{name}_{v}+{a.name}.joblib'}"
        + ("" if a.add_to_pool else "  (add --add-to-pool to get a folder usable with `predict --release`)"))

    if a.add_to_pool:                   # extended pool that can be contributed back
        rel2 = out / f"release_{v}+{a.name}"
        (rel2 / "models").mkdir(parents=True, exist_ok=True); (rel2 / "pool").mkdir(exist_ok=True)
        new_obs = pd.DataFrame({"cell": names_a, "dataset": a.name, "sample": samp_a, "label": ya})
        sp.save_npz(rel2 / "pool" / f"abc_pool_{v}.npz", sp.vstack([Xp, Xa]).tocsr().astype(np.float32))
        pd.concat([op, new_obs], ignore_index=True).to_csv(rel2 / "pool" / f"abc_pool_{v}_obs.csv", index=False)
        for f in ("genes_G1_mouse.txt", "genes_G1_human.txt"):
            (rel2 / f).write_text((release / f).read_text())
        for k, fn in MODEL_FILES.items():
            src = out / f"abc_{name}_{v}+{a.name}.joblib" if k == name else release / "models" / fn
            if src.exists():
                (rel2 / "models" / fn).write_bytes(src.read_bytes())
        man["contributions"] = man.get("contributions", []) + [{
            "dataset": a.name, "species": species, "gene_coverage": round(float(cov), 3),
            "cells_added": int(len(ya)), "ABC_added": int(ya.sum()), "split": split,
            "held_out_before": before, "held_out_after": after, "date": time.strftime("%Y-%m-%d")}]
        (rel2 / "manifest.json").write_text(json.dumps(man, indent=2, default=float))
        log(f"  extended pool + adapted model: {rel2}  (can be used as --release, or contributed back)")
    log(f"  done in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description="ABC classifier: predict ABCs or adapt the model with your labelled cells.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "adapt"):
        s = sub.add_parser(name)
        s.add_argument("--release", required=True, help="unzipped release folder (contains manifest.json)")
        s.add_argument("--input", required=True, help=".h5ad file of B cells")
        s.add_argument("--out", required=True, help="output folder")
        s.add_argument("--layer", default=None, help="use this .layers entry instead of .X")
        s.add_argument("--gene-col", default=None, help="var column with gene symbols (default: var_names)")
        s.add_argument("--sample-col", default=None, help="obs column with donor / mouse / sample IDs")
        s.add_argument("--drop-col", default=None, help="obs column used to drop cells (e.g. your annotation)")
        s.add_argument("--drop-values", default="", help="comma-separated values of --drop-col to remove (e.g. Plasma)")
    p = sub.choices["predict"]
    p.add_argument("--model", default="LR", choices=list(MODEL_FILES))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--label-col", default=None, help="optional: score predictions against this label column")
    p.add_argument("--positive", default="ABC", help="value of --label-col that means ABC")
    d = sub.choices["adapt"]
    d.add_argument("--label-col", required=True); d.add_argument("--positive", default="ABC")
    d.add_argument("--model", default="auto", choices=["auto", "LR", "RBFSVM"])
    d.add_argument("--holdout", type=float, default=0.33)
    d.add_argument("--balance", action="store_true"); d.add_argument("--add-to-pool", action="store_true")
    d.add_argument("--name", default="my_dataset", help="short name for your dataset (letters, digits, _)")
    d.add_argument("--max-cells", type=int, default=30000, help="cap on adaptation cells (all ABCs kept); 0 = no cap")
    a = ap.parse_args()
    (cmd_predict if a.cmd == "predict" else cmd_adapt)(a)


if __name__ == "__main__":
    main()
