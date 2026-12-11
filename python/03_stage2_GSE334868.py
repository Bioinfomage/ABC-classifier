# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 19:05:16 2026

@author: ia402785
"""

# =============================================================================
# 03_stage2_GSE334868.py — Stage 2 (Round 1): GSE334868 single-nucleus spleen
#   BEFORE : Stage-1 TMS-only models -> GSE334868 P1, P3, TMS test
#   ADAPT  : TMS train + GSE334868 P2 (high-confidence labels; ambiguous excluded)
#   AFTER  : adapted models -> same P1, P3, TMS test
#   9 models x 3 gene sets | bootstrap 95% CI | per-cell predictions saved | resumable
# =============================================================================

# %% Setup
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
import abc_config as C
import abc_utils as U

RES      = C.RESULTS / "stage2_results.csv"
MOD_DIR  = C.PROC / "models"
PRED_DIR = C.PROC / "predictions"
MOD_DIR.mkdir(exist_ok=True); PRED_DIR.mkdir(exist_ok=True)

Xtr_s, obs_tr, cols = U.load_set("TMS_train")
Xte_s, obs_te, _    = U.load_set("TMS_test")
XG_s,  obs_G,  _    = U.load_set("GSE334868")
ytr = (obs_tr["label"] == "ABC").astype(int).values
yte = (obs_te["label"] == "ABC").astype(int).values

part = obs_G["part"].values
yG_cluster = (obs_G["label"] == "ABC").astype(int).values
hcG = obs_G["label_hc"].values
adapt_rows = (part == "P2") & (hcG != "ambiguous")
y_adapt = (hcG[adapt_rows] == "ABC").astype(int)
print(f"Adapt set (GSE334868 P2, high-confidence): {adapt_rows.sum()} cells, {y_adapt.sum()} ABC")
for p in ["P1", "P3"]:
    m = part == p
    print(f"  {p}: {m.sum()} cells | ABC cluster {yG_cluster[m].sum()} | "
          f"ABC high-conf {(hcG[m] == 'ABC').sum()} | ambiguous {(hcG[m] == 'ambiguous').sum()}")

models_def = C.get_models(balanced=True)
order = [C.PRIMARY_MODEL] + [m for m in models_def if m != C.PRIMARY_MODEL]


def score_and_save(p, gs, model, stage_lbl, train_lbl, test_name, cells, y_cluster, hc=None):
    """Write result rows (cluster labels + high-confidence labels) and per-cell predictions."""
    base = {"stage": "2_GSE334868", "gene_set": gs, "model": model, "train": train_lbl,
            "eval": stage_lbl, "test": test_name}
    if not U.already_done(RES, gene_set=gs, model=model, eval=stage_lbl, test=test_name, labels="cluster"):
        U.append_row(RES, {**base, "labels": "cluster", **U.metrics(y_cluster, p),
                           **U.bootstrap_ci(y_cluster, p)})
    if hc is not None:
        keep = hc != "ambiguous"
        yh = (hc[keep] == "ABC").astype(int)
        if 0 < yh.sum() < len(yh) and not U.already_done(RES, gene_set=gs, model=model, eval=stage_lbl,
                                                         test=test_name, labels="highconf"):
            U.append_row(RES, {**base, "labels": "highconf", **U.metrics(yh, p[keep]),
                               **U.bootstrap_ci(yh, p[keep])})
    pd.DataFrame({"cell": cells, "y_cluster": y_cluster,
                  "label_hc": hc if hc is not None else "", "p": p}).to_csv(
        PRED_DIR / f"stage2_{gs}_{model}_{stage_lbl}_{test_name}.csv", index=False)


# %% Main loop
for gs_name, genes in U.gene_sets().items():
    Xtr = U.dense(Xtr_s, cols, genes)
    Xte = U.dense(Xte_s, cols, genes)
    XG  = U.dense(XG_s,  cols, genes)
    Xad = np.vstack([Xtr, XG[adapt_rows]])
    yad = np.concatenate([ytr, y_adapt])
    tests = {"GSE334868_P1": part == "P1", "GSE334868_P3": part == "P3"}
    print(f"\n================ {gs_name}: {len(genes)} genes ================")

    for name in order:
        t0 = time.time()
        # ---------- BEFORE: Stage-1 TMS-only model ----------
        m1_path = MOD_DIR / f"stage1_{gs_name}_{name}.joblib"
        if m1_path.exists():
            m_before = joblib.load(m1_path)
        else:
            print(f"  (Stage-1 model missing for {name}; fitting TMS-only now)")
            m_before = clone(models_def[name]).fit(Xtr, ytr)
            joblib.dump(m_before, m1_path, compress=3)

        # ---------- AFTER: adapted model ----------
        m2_path = MOD_DIR / f"stage2_{gs_name}_{name}.joblib"
        if m2_path.exists():
            m_after = joblib.load(m2_path)
        else:
            m_after = clone(models_def[name]).fit(Xad, yad)
            joblib.dump(m_after, m2_path, compress=3)

        # ---------- Score both on identical test cells ----------
        for stage_lbl, mdl, train_lbl in [("before", m_before, "TMS"),
                                          ("after",  m_after,  "TMS+GSE334868_P2")]:
            for tname, msk in tests.items():
                score_and_save(mdl.predict_proba(XG[msk])[:, 1], gs_name, name, stage_lbl, train_lbl,
                               tname, obs_G.loc[msk, "cell"].values, yG_cluster[msk], hcG[msk])
            score_and_save(mdl.predict_proba(Xte)[:, 1], gs_name, name, stage_lbl, train_lbl,
                           "TMS_test", obs_te["cell"].values, yte)

        r = pd.read_csv(RES)
        q = r[(r.gene_set == gs_name) & (r.model == name) & (r.test == "GSE334868_P3") & (r.labels == "cluster")]
        b = q.loc[q["eval"] == "before", ["PR_AUC", "recall"]].values.ravel()
        a = q.loc[q["eval"] == "after",  ["PR_AUC", "recall"]].values.ravel()
        print(f"  {name:18s} P3 PR-AUC {b[0]:.3f} -> {a[0]:.3f} | recall {b[1]:.3f} -> {a[1]:.3f} "
              f"({time.time() - t0:.0f} s)")

# %% Summary tables (before -> after)
r = pd.read_csv(RES)
pd.set_option("display.width", 240)
for lbl in ["cluster", "highconf"]:
    sub = r[r.labels == lbl] if lbl == "highconf" else r[(r.labels == "cluster")]
    for metric in ["PR_AUC", "ROC_AUC", "recall", "precision"]:
        t = sub.pivot_table(index=["gene_set", "model"], columns=["test", "eval"], values=metric).round(3)
        t = t.reindex(columns=["before", "after"], level=1)
        print(f"\n========== {metric} | GSE334868 labels = {lbl} ==========")
        print(t.to_string())