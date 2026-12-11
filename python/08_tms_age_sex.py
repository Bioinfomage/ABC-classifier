"""
08_tms_age_sex.py
-----------------
Corrects TMS age/sex metadata and re-runs the young vs aged analysis.

Background: 01_build_matrices.py set age = "3m" for every 10X_P* library and
sex = "F" for every TMS cell. That only affected metadata (never a model input),
but any statement about age in TMS was wrong. This script uses the true values
exported from the Seurat object by R/ML_allgenes_03_TMS_age_sex.R.

Reads   <ORTHO or resources>/TMS_cell_age_sex.csv      (cell, library, age, sex)
        <PROC>/TMS_train_obs.csv, TMS_test_obs.csv
        <PROC>/predictions/stage3_<GS>_<model>_stage1_model_TMS_test.csv  (cell, y, p)
Writes  <PROC>/TMS_train_obs_agefixed.csv, TMS_test_obs_agefixed.csv
        results/tms_composition_age_sex.csv      - cells / ABCs per split x age x sex
        results/tms_library_age_sex.csv          - library -> age / sex map (for DATA.md)
        results/tms_test_by_age.csv              - TMS-only models scored per age group

Run:  python python/08_tms_age_sex.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abc_config as C                                   # noqa: E402

PROC, RES = Path(C.PROC), Path(C.RESULTS)
PRED = PROC / "predictions"
CANDIDATES = [Path(getattr(C, "ORTHO", PROC)) / "TMS_cell_age_sex.csv",
              PROC.parent / "resources" / "TMS_cell_age_sex.csv",
              Path("D:/ABC_Project/ML_allgenes/resources/TMS_cell_age_sex.csv")]
MODELS = ["LogReg_L2_C0.003", "LogReg_L2_C0.01", "LogReg_L1", "LinearSVM",
          "RBF_SVM_PCA50", "kNN_PCA50", "RandomForest", "GradientBoosting", "MLP"]
GENE_SETS = ["G1_Orthologue_all", "G2_Orthologue_HVG2000", "G3_Original_HVG2000"]
YOUNG_MAX, AGED_MIN = 3, 18          # months: young = 1-3 m, aged = 18-30 m


# ---- metrics (NumPy; same formulas as scikit-learn) ----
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


def months(a):
    m = re.search(r"(\d+)", str(a))
    return int(m.group(1)) if m else np.nan


def main():
    src = next((f for f in CANDIDATES if f.exists()), None)
    if src is None:
        sys.exit("TMS_cell_age_sex.csv not found - run R/ML_allgenes_03_TMS_age_sex.R first.\n"
                 "Looked in:\n  " + "\n  ".join(map(str, CANDIDATES)))
    truth = pd.read_csv(src)
    truth["age_m"] = truth["age"].map(months)
    truth["sex"] = truth["sex"].astype(str).str.strip().str[0].str.upper()      # female/F -> F
    print(f"  true metadata: {src}  ({len(truth)} cells)")

    comp, fixed = [], {}
    for split in ("TMS_train", "TMS_test"):
        obs = pd.read_csv(PROC / f"{split}_obs.csv")
        m = obs.drop(columns=[c for c in ("age", "sex") if c in obs.columns]).merge(
            truth[["cell", "library", "age", "age_m", "sex"]], on="cell", how="left")
        miss = m["age"].isna().sum()
        print(f"  {split}: {len(obs)} cells, matched {len(obs) - miss} ({100 * (1 - miss / len(obs)):.1f}%)")
        if miss:
            print("    WARNING unmatched cell IDs, e.g.", m.loc[m["age"].isna(), "cell"].head(3).tolist())
        m["age_group"] = np.where(m["age_m"] <= YOUNG_MAX, "young (1-3 m)",
                                  np.where(m["age_m"] >= AGED_MIN, "aged (18-30 m)", "other"))
        m.to_csv(PROC / f"{split}_obs_agefixed.csv", index=False)
        fixed[split] = m
        c = (m.groupby(["age", "sex"]).agg(cells=("cell", "size"),
                                           ABC=("label", lambda s: int((s == "ABC").sum())))
             .reset_index().assign(split=split))
        comp.append(c)
    comp = pd.concat(comp)[["split", "age", "sex", "cells", "ABC"]]
    comp["age_m"] = comp["age"].map(months)
    comp = comp.sort_values(["split", "age_m", "sex"]).drop(columns="age_m")
    comp.to_csv(RES / "tms_composition_age_sex.csv", index=False)
    lib = (pd.concat(fixed.values()).groupby(["library", "age", "sex"]).size()
           .rename("cells").reset_index())
    lib.to_csv(RES / "tms_library_age_sex.csv", index=False)
    print("\n=== TMS composition (true age / sex) ===")
    print(comp.to_string(index=False))
    print("\n=== Library -> age / sex ===")
    print(lib.to_string(index=False))

    # ---- TMS-only models on the TMS test set, per age group and per age ----
    te = fixed["TMS_test"][["cell", "age", "age_m", "age_group", "sex"]]
    rows = []
    for gs in GENE_SETS:
        for mdl in MODELS:
            f = PRED / f"stage3_{gs}_{mdl}_stage1_model_TMS_test.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f).merge(te, on="cell", how="left")
            groups = [("all", d)] + [(g, x) for g, x in d.groupby("age_group")] + \
                     [(f"{a}", x) for a, x in d.groupby("age")]
            for g, x in groups:
                y, p = x["y"].astype(int).values, x["p"].values
                nA = int(y.sum())
                ok = 5 <= nA < len(y)
                call = p > 0.5
                rows.append({"gene_set": gs, "model": mdl, "group": g, "n": len(y), "n_ABC": nA,
                             "prevalence": round(nA / len(y), 3),
                             "PR_AUC": round(pr_auc(y, p), 3) if ok else np.nan,
                             "ROC_AUC": round(roc_auc(y, p), 3) if ok else np.nan,
                             "recall": round(call[y == 1].mean(), 3) if nA else np.nan,
                             "missed_ABC": int(((~call) & (y == 1)).sum()),
                             "false_calls": int((call & (y == 0)).sum())})
    r = pd.DataFrame(rows)
    r.to_csv(RES / "tms_test_by_age.csv", index=False)
    print("\n=== TMS test, TMS-only models, G1: recall at 0.5 by age group ===")
    g1 = r[(r.gene_set == GENE_SETS[0]) & r.group.isin(["all", "young (1-3 m)", "aged (18-30 m)"])]
    print(g1.pivot_table(index="model", columns="group", values="recall").reindex(MODELS).to_string())
    print("\n=== same, PR-AUC (NaN = fewer than 5 ABCs in the group) ===")
    print(g1.pivot_table(index="model", columns="group", values="PR_AUC").reindex(MODELS).to_string())
    pm = r[(r.gene_set == GENE_SETS[0]) & (r.model == MODELS[0]) & ~r.group.str.contains("young|aged|all")]
    print(f"\n=== {MODELS[0]} (G1) per age ===")
    pm = pm.assign(_m=pm["group"].map(months)).sort_values("_m")
    print(pm[["group", "n", "n_ABC", "recall", "missed_ABC", "false_calls", "PR_AUC"]].to_string(index=False))
    print("\n  wrote results/tms_composition_age_sex.csv, tms_library_age_sex.csv, tms_test_by_age.csv")


if __name__ == "__main__":
    main()
