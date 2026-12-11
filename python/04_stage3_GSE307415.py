# =============================================================================
# 04_stage3_GSE307415.py — Stage 3 (Round 2): GSE307415 sorted whole-cell lupus spleen
#   Three model versions scored on identical test cells:
#     stage1_model : TMS only                                (Stage 1)
#     stage2_model : TMS + GSE334868 P2                      (Stage 2, "before" for this round)
#     stage3_model : TMS + GSE334868 P2 + GSE307415 P2       (cumulative adaptation, "after")
#   Tests: GSE307415 P1, P3 (sorted labels) | back-checks: GSE334868 P1, P3, TMS test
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

RES      = C.RESULTS / "stage3_results.csv"
# Full run: all gene sets
RUN_GENE_SETS = ["G1_Orthologue_all", "G2_Orthologue_HVG2000", "G3_Original_HVG2000"]
MOD_DIR  = C.PROC / "models"
PRED_DIR = C.PROC / "predictions"
MOD_DIR.mkdir(exist_ok=True); PRED_DIR.mkdir(exist_ok=True)

Xtr_s, obs_tr, cols = U.load_set("TMS_train")
Xte_s, obs_te, _    = U.load_set("TMS_test")
XG_s,  obs_G,  _    = U.load_set("GSE334868")
XS_s,  obs_S,  _    = U.load_set("GSE307415")
ytr = (obs_tr["label"] == "ABC").astype(int).values
yte = (obs_te["label"] == "ABC").astype(int).values

partG, hcG = obs_G["part"].values, obs_G["label_hc"].values
yG = (obs_G["label"] == "ABC").astype(int).values
adaptG = (partG == "P2") & (hcG != "ambiguous")
y_adaptG = (hcG[adaptG] == "ABC").astype(int)

partS = obs_S["part"].values
yS = (obs_S["label"] == "ABC").astype(int).values
adaptS = partS == "P2"
popS = obs_S["subtype"].values
print(f"Adapt set: TMS {len(ytr)} + GSE334868 P2 {adaptG.sum()} ({y_adaptG.sum()} ABC) "
      f"+ GSE307415 P2 {adaptS.sum()} ({yS[adaptS].sum()} ABC)")

models_def = C.get_models(balanced=True)
order = [C.PRIMARY_MODEL] + [m for m in models_def if m != C.PRIMARY_MODEL]
TRAIN_LBL = {"stage1_model": "TMS",
             "stage2_model": "TMS+GSE334868_P2",
             "stage2db_model": "TMS+GSE334868_P2 (domain-balanced)",
             "stage3_model": "TMS+GSE334868_P2+GSE307415_P2",
             "stage3db_model": "TMS+GSE334868_P2+GSE307415_P2 (domain-balanced)"}


def domain_balance(parts, seed=C.SEED):
    """Each source dataset made 50/50 ABC/non-ABC by oversampling its minority class
    (identical procedure and seed to 03b_stage2_domain_balanced.py)."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for X, y in parts:
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        n = max(len(pos), len(neg))
        idx = np.concatenate([rng.choice(pos, n, replace=len(pos) < n),
                              rng.choice(neg, n, replace=len(neg) < n)])
        Xs.append(X[idx]); ys.append(y[idx])
    return np.vstack(Xs), np.concatenate(ys)


def write(p, y, gs, model, ver, test, labels):
    if 0 < y.sum() < len(y) and not U.already_done(RES, gene_set=gs, model=model, eval=ver,
                                                   test=test, labels=labels):
        U.append_row(RES, {"stage": "3_GSE307415", "gene_set": gs, "model": model,
                           "train": TRAIN_LBL[ver], "eval": ver, "test": test, "labels": labels,
                           **U.metrics(y, p), **U.bootstrap_ci(y, p)})


def load_or_fit(path, X, y, model_name):
    if path.exists():
        return joblib.load(path)
    print(f"    fitting {path.name}")
    m = clone(models_def[model_name]).fit(X, y)
    joblib.dump(m, path, compress=3)
    return m


# %% Main loop
for gs_name, genes in U.gene_sets().items():
    if gs_name not in RUN_GENE_SETS:
        continue
    Xtr = U.dense(Xtr_s, cols, genes); Xte = U.dense(Xte_s, cols, genes)
    XG  = U.dense(XG_s,  cols, genes); XS  = U.dense(XS_s,  cols, genes)
    X1 = Xtr;                                   y1 = ytr
    X2 = np.vstack([Xtr, XG[adaptG]]);          y2 = np.concatenate([ytr, y_adaptG])
    X3 = np.vstack([X2, XS[adaptS]]);           y3 = np.concatenate([y2, yS[adaptS]])
    X2db, y2db = domain_balance([(Xtr, ytr), (XG[adaptG], y_adaptG)])
    X3db, y3db = domain_balance([(Xtr, ytr), (XG[adaptG], y_adaptG), (XS[adaptS], yS[adaptS])])
    print(f"\n================ {gs_name}: {len(genes)} genes ================")

    for name in order:
        t0 = time.time()
        versions = {
            "stage1_model": load_or_fit(MOD_DIR / f"stage1_{gs_name}_{name}.joblib", X1, y1, name),
            "stage2_model": load_or_fit(MOD_DIR / f"stage2_{gs_name}_{name}.joblib", X2, y2, name),
            "stage2db_model": load_or_fit(MOD_DIR / f"stage2db_{gs_name}_{name}.joblib", X2db, y2db, name),
            "stage3_model": load_or_fit(MOD_DIR / f"stage3_{gs_name}_{name}.joblib", X3, y3, name),
            "stage3db_model": load_or_fit(MOD_DIR / f"stage3db_{gs_name}_{name}.joblib", X3db, y3db, name),
        }
        for ver, mdl in versions.items():
            # GSE307415 test parts (sorted labels)
            for pt in ["P1", "P3"]:
                msk = partS == pt
                p = mdl.predict_proba(XS[msk])[:, 1]
                write(p, yS[msk], gs_name, name, ver, f"GSE307415_{pt}", "sorted")
                pd.DataFrame({"cell": obs_S.loc[msk, "cell"].values, "y": yS[msk], "population": popS[msk],
                              "p": p}).to_csv(PRED_DIR / f"stage3_{gs_name}_{name}_{ver}_GSE307415_{pt}.csv",
                                              index=False)
            # Back-check: GSE334868 P1, P3 (cluster + high-confidence)
            for pt in ["P1", "P3"]:
                msk = partG == pt
                p = mdl.predict_proba(XG[msk])[:, 1]
                write(p, yG[msk], gs_name, name, ver, f"GSE334868_{pt}", "cluster")
                keep = hcG[msk] != "ambiguous"
                write(p[keep], (hcG[msk][keep] == "ABC").astype(int), gs_name, name, ver,
                      f"GSE334868_{pt}", "highconf")
                pd.DataFrame({"cell": obs_G.loc[msk, "cell"].values, "y_cluster": yG[msk],
                              "label_hc": hcG[msk], "p": p}).to_csv(
                    PRED_DIR / f"stage3_{gs_name}_{name}_{ver}_GSE334868_{pt}.csv", index=False)
            # Back-check: TMS test
            p = mdl.predict_proba(Xte)[:, 1]
            write(p, yte, gs_name, name, ver, "TMS_test", "cluster")
            pd.DataFrame({"cell": obs_te["cell"].values, "y": yte, "p": p}).to_csv(
                PRED_DIR / f"stage3_{gs_name}_{name}_{ver}_TMS_test.csv", index=False)

        r = pd.read_csv(RES)
        q = r[(r.gene_set == gs_name) & (r.model == name) & (r.test == "GSE307415_P3")].set_index("eval")
        vs = ["stage1_model", "stage2_model", "stage2db_model", "stage3_model", "stage3db_model"]
        print(f"  {name:18s} GSE307415 P3 PR-AUC " + " | ".join(
              f"{v.replace('_model', '')} {q.loc[v, 'PR_AUC']:.3f}" for v in vs) +
              "   recall " + "/".join(f"{q.loc[v, 'recall']:.2f}" for v in vs) +
              f" ({time.time() - t0:.0f} s)")

# %% Summary tables
r = pd.read_csv(RES)
pd.set_option("display.width", 260)
order_ver = ["stage1_model", "stage2_model", "stage2db_model", "stage3_model", "stage3db_model"]
for lbl in ["sorted", "cluster", "highconf"]:
    sub = r[r.labels == lbl]
    if sub.empty:
        continue
    for metric in ["PR_AUC", "ROC_AUC", "recall", "precision"]:
        t = sub.pivot_table(index=["gene_set", "model"], columns=["test", "eval"], values=metric).round(3)
        t = t.reindex(columns=order_ver, level=1)
        print(f"\n========== {metric} | labels = {lbl} ==========")
        print(t.to_string())

# Per-population false-positive rate on GSE307415 P3 (primary model, G1)
f = PRED_DIR / f"stage3_G1_Orthologue_all_{C.PRIMARY_MODEL}_{{}}_GSE307415_P3.csv"
print("\n% called ABC per sorted population, GSE307415 P3 (primary model, G1):")
print(pd.DataFrame({v: pd.read_csv(str(f).format(v)).assign(call=lambda d: d.p > 0.5)
                    .groupby("population")["call"].mean().mul(100).round(1) for v in order_ver}))
