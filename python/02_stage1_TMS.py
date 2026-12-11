# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:20:00 2026

@author: ia402785
"""

# =============================================================================
# 02_stage1_TMS.py — Stage 1: Tabula Muris only, 9 models x 3 gene sets
#   (a) CV grouped by mouse/library  (honest internal estimate, all models)
#   (b) CV stratified by cell        (original method, primary model only -> inflation check)
#   (c) fit on full TMS train -> TMS test (with bootstrap 95% CI); model saved for later stages
# Resumable: re-running skips anything already in results/stage1_results.csv
# =============================================================================

# %% Setup
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import average_precision_score
import abc_config as C
import abc_utils as U

RES = C.RESULTS / "stage1_results.csv"
MOD_DIR = C.PROC / "models"; MOD_DIR.mkdir(exist_ok=True)
PRED_DIR = C.PROC / "predictions"; PRED_DIR.mkdir(exist_ok=True)

Xtr_s, obs_tr, cols = U.load_set("TMS_train")
Xte_s, obs_te, _    = U.load_set("TMS_test")
ytr = (obs_tr["label"] == "ABC").astype(int).values
yte = (obs_te["label"] == "ABC").astype(int).values
groups = obs_tr["group"].values
print(f"TMS train {len(ytr)} ({ytr.mean():.2f} ABC, {len(set(groups))} libraries) | "
      f"TMS test {len(yte)} ({yte.mean():.3f} ABC)")
print("Libraries shared between train and test:", len(set(groups) & set(obs_te["group"])))

def run_cv(model, X, y, splitter, grp=None):
    oof, fold_pr = np.zeros(len(y)), []
    for tr, va in splitter.split(X, y, grp):
        m = clone(model).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
        fold_pr.append(average_precision_score(y[va], oof[va]))
    return oof, float(np.std(fold_pr))

models = C.get_models(balanced=True)          # 50/50 TMS train: identical to unweighted
order = [C.PRIMARY_MODEL] + [m for m in models if m != C.PRIMARY_MODEL]

# %% Main loop
for gs_name, genes in U.gene_sets().items():
    Xtr = U.dense(Xtr_s, cols, genes); Xte = U.dense(Xte_s, cols, genes)
    print(f"\n================ {gs_name}: {len(genes)} genes ================")
    for name in order:
        base = {"stage": "1_TMS", "gene_set": gs_name, "model": name, "train": "TMS_train"}

        # (a) grouped CV — all models
        if not U.already_done(RES, gene_set=gs_name, model=name, eval="CV_grouped_by_library"):
            t0 = time.time()
            sgk = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=C.SEED)
            oof, sd = run_cv(models[name], Xtr, ytr, sgk, groups)
            U.append_row(RES, {**base, "eval": "CV_grouped_by_library", **U.metrics(ytr, oof),
                               "fold_sd_PR": sd, "fit_s": round(time.time() - t0)})
            print(f"  {name:18s} grouped CV   PR-AUC {average_precision_score(ytr, oof):.3f} "
                  f"({time.time() - t0:.0f} s)")

        # (b) cell-level CV — primary model only (inflation check)
        if name == C.PRIMARY_MODEL and not U.already_done(RES, gene_set=gs_name, model=name,
                                                          eval="CV_stratified_by_cell"):
            t0 = time.time()
            skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=C.SEED)
            oof, sd = run_cv(models[name], Xtr, ytr, skf)
            U.append_row(RES, {**base, "eval": "CV_stratified_by_cell", **U.metrics(ytr, oof),
                               "fold_sd_PR": sd, "fit_s": round(time.time() - t0)})
            print(f"  {name:18s} cell CV      PR-AUC {average_precision_score(ytr, oof):.3f}")

        # (c) full fit -> TMS test (+ save model and predictions)
        if not U.already_done(RES, gene_set=gs_name, model=name, eval="TMS_test"):
            t0 = time.time()
            mpath = MOD_DIR / f"stage1_{gs_name}_{name}.joblib"
            m = joblib.load(mpath) if mpath.exists() else clone(models[name]).fit(Xtr, ytr)
            joblib.dump(m, mpath, compress=3)
            p = m.predict_proba(Xte)[:, 1]
            pd.DataFrame({"cell": obs_te["cell"], "y": yte, "p": p}).to_csv(
                PRED_DIR / f"stage1_{gs_name}_{name}_TMS_test.csv", index=False)
            U.append_row(RES, {**base, "eval": "TMS_test", **U.metrics(yte, p), **U.bootstrap_ci(yte, p),
                               "fit_s": round(time.time() - t0)})
            print(f"  {name:18s} TMS test     PR-AUC {average_precision_score(yte, p):.3f} "
                  f"({time.time() - t0:.0f} s)")

# %% Summary
r = pd.read_csv(RES)
pd.set_option("display.width", 220)
for metric in ["PR_AUC", "ROC_AUC", "recall", "precision"]:
    print(f"\n==================== {metric} ====================")
    print(r.pivot_table(index="model", columns=["gene_set", "eval"], values=metric).round(3).to_string())