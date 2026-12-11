# =============================================================================
# 05_stage4_human.py — Stage 4: cross-species test on human PBMC B cells (Sound Life)
#   Mouse-trained models (TMS-only = stage1, final adapted = stage3) applied to human
#   B cells mapped to mouse orthologues (G1). Test only — no human data used in training.
#   Outputs: cell-level metrics (+ bootstrap CI), % called ABC per B subset,
#            donor-level predicted vs annotated ABC % and association with age.
# =============================================================================

# %% Setup
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr, pearsonr
import abc_config as C
import abc_utils as U

# Full run: human-compatible gene sets (G1, G2), all nine models, three model versions
RUN_GENE_SETS = ["G1_Orthologue_all", "G2_Orthologue_HVG2000"]
RUN_MODELS = list(C.get_models(balanced=True).keys())
VERSIONS = {"stage1_model": "TMS",
            "stage3_model": "TMS+GSE334868_P2+GSE307415_P2",
            "stage3db_model": "TMS+GSE334868_P2+GSE307415_P2 (domain-balanced)"}
CHUNK = 20000

RES      = C.RESULTS / "stage4_results.csv"
DONOR    = C.RESULTS / "stage4_donor_level.csv"
SUBSET   = C.RESULTS / "stage4_called_ABC_by_subset.csv"
MOD_DIR  = C.PROC / "models"
PRED_DIR = C.PROC / "predictions"

t_all = time.time()
XH_s, obs_H, colsH = U.load_set("Human")          # columns = G1 (mouse symbols)
y   = (obs_H["label"] == "ABC").astype(int).values
hc  = obs_H["label_hc"].values
keep_hc = hc != "ambiguous"
y_hc = (hc[keep_hc] == "ABC").astype(int)
print(f"Human B cells: {len(y):,} | ABC (atypical memory) {y.sum():,} ({y.mean():.3f}) | "
      f"high-conf ABC {(hc == 'ABC').sum():,} | donors {obs_H['group'].nunique()}")

donor_rows, subset_rows = [], []
for gs_name, genes in U.gene_sets().items():
    if gs_name not in RUN_GENE_SETS:
        continue
    for name in RUN_MODELS:
        for ver, train_lbl in VERSIONS.items():
            mpath = MOD_DIR / f"{ver.split('_')[0]}_{gs_name}_{name}.joblib"
            if not mpath.exists():
                print(f"  skip {mpath.name} (not found)"); continue
            t0 = time.time()
            m = joblib.load(mpath)
            p = np.concatenate([m.predict_proba(U.dense(XH_s, colsH, genes,
                                                        rows=slice(i, min(i + CHUNK, len(y)))))[:, 1]
                                for i in range(0, len(y), CHUNK)])
            base = {"stage": "4_Human", "gene_set": gs_name, "model": name, "train": train_lbl,
                    "eval": ver, "test": "Human_SoundLife"}
            if not U.already_done(RES, gene_set=gs_name, model=name, eval=ver, labels="annotation"):  # resumable
                U.append_row(RES, {**base, "labels": "annotation", **U.metrics(y, p),
                                   **U.bootstrap_ci(y, p, n_boot=200)})
            if not U.already_done(RES, gene_set=gs_name, model=name, eval=ver, labels="highconf"):
                U.append_row(RES, {**base, "labels": "highconf", **U.metrics(y_hc, p[keep_hc]),
                                   **U.bootstrap_ci(y_hc, p[keep_hc], n_boot=200)})

            d = obs_H.assign(p=p, call=(p > 0.5).astype(int), y=y)
            d[["cell", "group", "age", "sex", "subtype", "y", "p"]].to_csv(
                PRED_DIR / f"stage4_{gs_name}_{name}_{ver}_Human.csv", index=False)

            # % called ABC per annotated B subset
            sb = d.groupby("subtype").agg(n=("call", "size"), pct_called_ABC=("call", "mean"),
                                          mean_p=("p", "mean")).reset_index()
            sb["pct_called_ABC"] *= 100
            subset_rows.append(sb.assign(gene_set=gs_name, model=name, version=ver))

            # Donor level: predicted vs annotated ABC %, association with age
            dn = d.groupby("group").agg(age=("age", "first"), sex=("sex", "first"), n_B=("y", "size"),
                                        annot_ABC_pct=("y", "mean"), pred_ABC_pct=("call", "mean"),
                                        mean_p=("p", "mean")).reset_index()
            dn[["annot_ABC_pct", "pred_ABC_pct"]] *= 100
            r_pa, p_pa = pearsonr(dn["annot_ABC_pct"], dn["pred_ABC_pct"])
            rho_a, p_a = spearmanr(dn["age"], dn["annot_ABC_pct"])
            rho_p, p_p = spearmanr(dn["age"], dn["pred_ABC_pct"])
            donor_rows.append(dn.assign(gene_set=gs_name, model=name, version=ver))

            mt = U.metrics(y, p)
            print(f"  {name:18s} {ver:13s} PR-AUC {mt['PR_AUC']:.3f} | ROC-AUC {mt['ROC_AUC']:.3f} | "
                  f"prec {mt['precision']:.2f} rec {mt['recall']:.2f} | donor r(pred,annot) {r_pa:.2f} | "
                  f"age rho annot {rho_a:.2f} (p={p_a:.1e}) pred {rho_p:.2f} (p={p_p:.1e}) "
                  f"({time.time() - t0:.0f} s)")

pd.concat(donor_rows).to_csv(DONOR, index=False)
pd.concat(subset_rows).to_csv(SUBSET, index=False)

# %% Summary
r = pd.read_csv(RES)
pd.set_option("display.width", 220)
for metric in ["PR_AUC", "ROC_AUC", "precision", "recall"]:
    t = r.pivot_table(index=["gene_set", "model"], columns=["labels", "eval"], values=metric).round(3)
    print(f"\n========== {metric} (human; prevalence annotation {y.mean():.3f}) ==========")
    print(t.to_string())

s = pd.concat(subset_rows)
prim = s[(s.model == C.PRIMARY_MODEL) & (s.gene_set == "G1_Orthologue_all")].pivot_table(
    index="subtype", columns="version", values="pct_called_ABC").round(1)
print("\n% called ABC per annotated B subset (primary model):\n", prim.to_string())
print(f"\nDone in {(time.time() - t_all) / 60:.1f} min")
