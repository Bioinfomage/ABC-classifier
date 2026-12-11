# =============================================================================
# 03b_stage2_domain_balanced.py — Stage 2 add-on: DOMAIN-BALANCED adaptation
#   Motivation (observed in 03_stage2): in the adapted training set TMS is 50% ABC but
#   GSE334868 P2 is ~2.6% ABC, so "nucleus-like profile" predicts "non-ABC" (domain-label
#   confounding). Flexible models (RF, kNN, GB) learned this shortcut.
#   Fix: within EACH source dataset, oversample the minority class to 50/50
#   (TMS is already 50/50). Same models, settings and test cells as 03_stage2.
#   Results are appended to results/stage2_results.csv with eval = "after_domain_balanced".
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
EVAL     = "after_domain_balanced"
# Full run: all gene sets, all nine models
RUN_GENE_SETS = ["G1_Orthologue_all", "G2_Orthologue_HVG2000", "G3_Original_HVG2000"]
RUN_MODELS = list(C.get_models(balanced=True).keys())
TRAIN    = "TMS+GSE334868_P2 (domain-balanced)"

Xtr_s, obs_tr, cols = U.load_set("TMS_train")
Xte_s, obs_te, _    = U.load_set("TMS_test")
XG_s,  obs_G,  _    = U.load_set("GSE334868")
ytr = (obs_tr["label"] == "ABC").astype(int).values
yte = (obs_te["label"] == "ABC").astype(int).values
part, hcG = obs_G["part"].values, obs_G["label_hc"].values
yG = (obs_G["label"] == "ABC").astype(int).values
adapt_rows = (part == "P2") & (hcG != "ambiguous")
y_adapt = (hcG[adapt_rows] == "ABC").astype(int)


def domain_balance(parts, seed=C.SEED):
    """parts = [(X, y), ...] one per source dataset -> each made 50/50 by oversampling minority."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for X, y in parts:
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        n = max(len(pos), len(neg))
        idx = np.concatenate([rng.choice(pos, n, replace=len(pos) < n),
                              rng.choice(neg, n, replace=len(neg) < n)])
        Xs.append(X[idx]); ys.append(y[idx])
        print(f"    source: {len(y)} cells ({y.sum()} ABC) -> {len(idx)} balanced ({n} ABC / {n} non-ABC)")
    return np.vstack(Xs), np.concatenate(ys)


def score_and_save(p, gs, model, test_name, cells, y_cluster, hc=None):
    base = {"stage": "2_GSE334868", "gene_set": gs, "model": model, "train": TRAIN,
            "eval": EVAL, "test": test_name}
    if not U.already_done(RES, gene_set=gs, model=model, eval=EVAL, test=test_name, labels="cluster"):
        U.append_row(RES, {**base, "labels": "cluster", **U.metrics(y_cluster, p),
                           **U.bootstrap_ci(y_cluster, p)})
    if hc is not None:
        keep = hc != "ambiguous"
        yh = (hc[keep] == "ABC").astype(int)
        if 0 < yh.sum() < len(yh) and not U.already_done(RES, gene_set=gs, model=model, eval=EVAL,
                                                         test=test_name, labels="highconf"):
            U.append_row(RES, {**base, "labels": "highconf", **U.metrics(yh, p[keep]),
                               **U.bootstrap_ci(yh, p[keep])})
    pd.DataFrame({"cell": cells, "y_cluster": y_cluster,
                  "label_hc": hc if hc is not None else "", "p": p}).to_csv(
        PRED_DIR / f"stage2_{gs}_{model}_{EVAL}_{test_name}.csv", index=False)


models_def = C.get_models(balanced=True)
order = [m for m in [C.PRIMARY_MODEL] + [m for m in models_def if m != C.PRIMARY_MODEL] if m in RUN_MODELS]

# %% Main loop
for gs_name, genes in U.gene_sets().items():
    if gs_name not in RUN_GENE_SETS:
        continue
    Xtr = U.dense(Xtr_s, cols, genes); Xte = U.dense(Xte_s, cols, genes); XG = U.dense(XG_s, cols, genes)
    print(f"\n================ {gs_name}: {len(genes)} genes ================")
    Xdb, ydb = domain_balance([(Xtr, ytr), (XG[adapt_rows], y_adapt)])
    tests = {"GSE334868_P1": part == "P1", "GSE334868_P3": part == "P3"}

    for name in order:
        t0 = time.time()
        mpath = MOD_DIR / f"stage2db_{gs_name}_{name}.joblib"
        if mpath.exists():
            m = joblib.load(mpath)
        else:
            m = clone(models_def[name]).fit(Xdb, ydb)
            joblib.dump(m, mpath, compress=3)
        for tname, msk in tests.items():
            score_and_save(m.predict_proba(XG[msk])[:, 1], gs_name, name, tname,
                           obs_G.loc[msk, "cell"].values, yG[msk], hcG[msk])
        score_and_save(m.predict_proba(Xte)[:, 1], gs_name, name, "TMS_test", obs_te["cell"].values, yte)

        r = pd.read_csv(RES)
        q = r[(r.gene_set == gs_name) & (r.model == name) & (r.test == "GSE334868_P3")
              & (r.labels == "cluster")].set_index("eval")
        get = lambda e, k: q.loc[e, k] if e in q.index else np.nan
        print(f"  {name:18s} P3 PR-AUC  before {get('before', 'PR_AUC'):.3f} | after {get('after', 'PR_AUC'):.3f} | "
              f"domain-bal {get(EVAL, 'PR_AUC'):.3f}   recall {get('before', 'recall'):.2f} / "
              f"{get('after', 'recall'):.2f} / {get(EVAL, 'recall'):.2f} ({time.time() - t0:.0f} s)")

# %% Summary: before | after | after_domain_balanced
r = pd.read_csv(RES)
pd.set_option("display.width", 260)
for lbl in ["cluster", "highconf"]:
    sub = r[r.labels == lbl]
    for metric in ["PR_AUC", "recall", "precision"]:
        t = sub.pivot_table(index=["gene_set", "model"], columns=["test", "eval"], values=metric).round(3)
        t = t.reindex(columns=["before", "after", EVAL], level=1)
        print(f"\n========== {metric} | GSE334868 labels = {lbl} ==========")
        print(t.to_string())
