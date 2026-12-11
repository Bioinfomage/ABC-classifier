"""
06_model_ranking.py
-------------------
Fair comparison of all nine classifiers across every EXTERNAL test.

Reads   results/stage*_results.csv   (fixed RESULT_COLS layout from abc_utils)
Writes  results/model_ranking_<labels>.csv / .tex   - ranking table per scenario x gene set
        results/model_ranking_inventory.csv         - every (stage, train, eval, test, labels) seen,
                                                      with the scenario/test it was mapped to (CHECK THIS)
        figures/Fig_model_heatmap_<gs>.{pdf,png,tiff}   - models x tests PR-AUC (out-of-box | adapted)
        figures/Fig_before_after_<gs>.{pdf,png,tiff}    - PR-AUC + 95% CI, TMS-only vs adapted

Scenarios
  out_of_box : model trained on TMS only (stage1_model)
  adapted    : best-matched adapted model for each test
                 GSE334868 P1/P3 -> stage2_model   (TMS + GSE334868 P2)
                 GSE307415 P1/P3 -> stage3_model   (TMS + GSE334868 P2 + GSE307415 P2)
                 Human           -> stage3_model   (mouse-adapted; no human cells in training)
  adapted_db : same, domain-balanced versions (stage2db_model / stage3db_model)

Ranking metrics per scenario (computed over the external tests):
  mean PR-AUC, mean lift (PR-AUC / prevalence; makes datasets with different
  prevalence comparable), mean rank (1 = best, per test), worst-case lift,
  n_failures (recall < 0.05 at 0.5, or PR-AUC < 2 x prevalence),
  n_tied_best (95% CI overlaps the best model's CI on that test).
Final order = mean rank (ties broken by mean lift).

Run from the repo root or from python/ :   python python/06_model_ranking.py
"""
import re
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # no GUI -> no Spyder kernel crash
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import abc_config as C                                   # noqa: E402  (same paths as the pipeline)
RES = str(C.RESULTS)
FIG = str(getattr(C, "FIGURES", Path(C.RESULTS).parent / "figures"))
os.makedirs(FIG, exist_ok=True)
print(f"  results folder: {RES}\n  figures folder: {FIG}")

# ----------------------------------------------------------------- settings
TEST_ORDER = ["GSE334868 P1", "GSE334868 P3", "GSE307415 P1", "GSE307415 P3", "Human PBMC"]
ADAPTED_VERSION = {"GSE334868": "stage2_model", "GSE307415": "stage3_model", "Human": "stage3_model"}
ADAPTED_DB_VERSION = {"GSE334868": "stage2db_model", "GSE307415": "stage3db_model", "Human": "stage3db_model"}
FAIL_RECALL = 0.05
FAIL_LIFT = 2.0

MODEL_ORDER = ["LogReg_L2_C0.003", "LogReg_L2_C0.01", "LogReg_L1", "LinearSVM",
               "RBF_SVM_PCA50", "kNN_PCA50", "RandomForest", "GradientBoosting", "MLP"]
MODEL_LABEL = {"LogReg_L2_C0.003": "LogReg L2 (C=0.003)*", "LogReg_L2_C0.01": "LogReg L2 (C=0.01)",
               "LogReg_L1": "LogReg L1", "LinearSVM": "Linear SVM", "RBF_SVM_PCA50": "RBF SVM",
               "kNN_PCA50": "kNN", "RandomForest": "Random forest",
               "GradientBoosting": "Gradient boosting", "MLP": "MLP"}
GS_LABEL = {"G1": "Orthologue_all", "G2": "Orthologue_HVG2000", "G3": "Original_HVG2000"}

# Okabe-Ito
C_BEFORE, C_AFTER, C_DB = "#999999", "#0072B2", "#E69F00"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})
MM = 1 / 25.4


def save_fig(fig, stem):
    for ext in ("pdf", "png", "tiff"):
        kw = {"dpi": 600, "bbox_inches": "tight"}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), **kw)
    plt.close(fig)
    print("  saved figures/" + stem + ".{pdf,png,tiff}")


# ----------------------------------------------------------------- load
def load_results():
    files = sorted(glob.glob(os.path.join(RES, "stage*_results.csv")))
    if not files:
        sys.exit(f"No stage*_results.csv in {RES} - check RESULTS in abc_config.py")
    dfs = []
    for f in files:
        d = pd.read_csv(f)
        d["source_file"] = os.path.basename(f)
        dfs.append(d)
        print(f"  read {os.path.basename(f):35s} {len(d):5d} rows")
    return pd.concat(dfs, ignore_index=True)


def norm_test(t):
    t = str(t)
    if re.search("tms|tabula", t, re.I):
        return None                                   # not external
    for ds in ("GSE334868", "GSE307415"):
        if ds in t:
            m = re.search(r"P([123])", t)
            return f"{ds} P{m.group(1)}" if m else None
    if re.search("human|soundlife|pbmc", t, re.I):
        return "Human PBMC"
    return None


def version_of(row):
    """Model version from the 'train' or 'eval' column, else from stage + eval."""
    for col in ("train", "eval"):
        v = str(row.get(col, ""))
        m = re.search(r"stage\d(db)?_model", v)
        if m:
            return m.group(0)
    ev, st = str(row.get("eval", "")).lower(), str(row.get("stage", "")).lower()
    if "domain_balanced" in ev or ev.endswith("_db"):
        return "stage2db_model" if "2" in st else "stage3db_model"
    if ev.startswith("before"):
        return "stage1_model"
    if ev.startswith("after"):
        return "stage2_model" if "2" in st else ("stage3_model" if "3" in st else None)
    if st in ("stage1", "1"):
        return "stage1_model"
    return None


def is_highconf(lbl):
    return bool(re.search(r"hc|high", str(lbl), re.I))


def scenario_of(test, version):
    ds = test.split()[0].replace("PBMC", "")
    ds = "Human" if test.startswith("Human") else ds
    if version == "stage1_model":
        return "out_of_box"
    if version == ADAPTED_VERSION.get(ds):
        return "adapted"
    if version == ADAPTED_DB_VERSION.get(ds):
        return "adapted_db"
    return None                                        # e.g. stage2 model on GSE307415 (kept in inventory)


def tidy(raw):
    d = raw.copy()
    d["gene_set"] = d["gene_set"].astype(str).str.split("_").str[0]     # G1_Orthologue_all -> G1
    d["test_n"] = d["test"].map(norm_test)
    d["version"] = d.apply(version_of, axis=1)
    d["label_set"] = np.where(d["labels"].map(is_highconf), "highconf", "primary")
    d["scenario"] = [scenario_of(t, v) if (isinstance(t, str) and isinstance(v, str)) else None
                     for t, v in zip(d["test_n"], d["version"])]
    inv = (d.groupby(["source_file", "stage", "train", "eval", "test", "labels",
                      "test_n", "version", "label_set", "scenario"], dropna=False)
             .size().rename("n_rows").reset_index())
    inv.to_csv(os.path.join(RES, "model_ranking_inventory.csv"), index=False)
    print("  wrote results/model_ranking_inventory.csv  <- check the test/version/scenario mapping")
    d = d.dropna(subset=["test_n", "scenario"])
    # the same model/test is evaluated in more than one stage (back-checks) -> keep one
    d = d.drop_duplicates(subset=["gene_set", "model", "version", "test_n", "label_set"], keep="first")
    d["lift"] = d["PR_AUC"] / d["prevalence"]
    d["failed"] = (d["recall"] < FAIL_RECALL) | (d["lift"] < FAIL_LIFT)
    return d


# ----------------------------------------------------------------- ranking
def rank_table(d):
    rows = []
    for (gs, sc, ls), g in d.groupby(["gene_set", "scenario", "label_set"]):
        g = g.copy()
        g["rank"] = g.groupby("test_n")["PR_AUC"].rank(ascending=False, method="min")
        best_lo = g.loc[g.groupby("test_n")["PR_AUC"].idxmax()].set_index("test_n")["PR_lo"]
        g["tied_best"] = g["PR_hi"] >= g["test_n"].map(best_lo)
        n_tests = g["test_n"].nunique()
        for m, gm in g.groupby("model"):
            rows.append({
                "gene_set": gs, "scenario": sc, "label_set": ls, "model": m,
                "n_tests": gm["test_n"].nunique(), "of_tests": n_tests,
                "mean_PR_AUC": gm["PR_AUC"].mean(), "mean_ROC_AUC": gm["ROC_AUC"].mean(),
                "mean_lift": gm["lift"].mean(), "worst_lift": gm["lift"].min(),
                "sd_PR_AUC": gm["PR_AUC"].std(ddof=0),
                "mean_rank": gm["rank"].mean(), "n_tied_best": int(gm["tied_best"].sum()),
                "n_failures": int(gm["failed"].sum()),
                "failed_on": "; ".join(gm.loc[gm["failed"], "test_n"]),
            })
    t = pd.DataFrame(rows)
    t = t.sort_values(["label_set", "gene_set", "scenario", "mean_rank", "mean_lift"],
                      ascending=[True, True, True, True, False])
    t["overall_rank"] = t.groupby(["label_set", "gene_set", "scenario"]).cumcount() + 1
    return t


def write_tables(t):
    for ls, tl in t.groupby("label_set"):
        out = tl.round(3)
        out.to_csv(os.path.join(RES, f"model_ranking_{ls}.csv"), index=False)
        # compact LaTeX: G1, out_of_box vs adapted side by side
        g1 = tl[tl.gene_set == "G1"]
        piv = g1.pivot_table(index="model", columns="scenario",
                             values=["mean_PR_AUC", "mean_rank", "n_failures"])
        piv = piv.reindex([m for m in MODEL_ORDER if m in piv.index])
        piv.index = [MODEL_LABEL.get(m, m) for m in piv.index]
        with open(os.path.join(RES, f"model_ranking_{ls}_G1.tex"), "w") as fh:
            fh.write(piv.round(3).to_latex(float_format="%.3f", multicolumn=True))
        print(f"  wrote results/model_ranking_{ls}.csv and _G1.tex")


# ----------------------------------------------------------------- figures
def fig_heatmap(d, gs, label_set="primary"):
    sub = d[(d.gene_set == gs) & (d.label_set == label_set) &
            d.scenario.isin(["out_of_box", "adapted"])]
    if sub.empty:
        return
    tests = [t for t in TEST_ORDER if t in set(sub.test_n)]
    models = [m for m in MODEL_ORDER if m in set(sub.model)]
    blocks, col_lab = [], []
    for sc, title in (("out_of_box", "TMS-only"), ("adapted", "Adapted")):
        p = (sub[sub.scenario == sc].pivot_table(index="model", columns="test_n", values="PR_AUC")
             .reindex(index=models, columns=tests))
        blocks.append(p.values)
        col_lab += [f"{t}" for t in tests]
    M = np.hstack(blocks)
    prev = sub.groupby("test_n")["prevalence"].first().reindex(tests).values

    fig, ax = plt.subplots(figsize=(180 * MM, (28 + 6.2 * len(models)) * MM))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.6 else "black")
    # best per column outlined
    for j in range(M.shape[1]):
        if np.all(np.isnan(M[:, j])):
            continue
        i = np.nanargmax(M[:, j])
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=1.2, ec="black"))
    ax.axvline(len(tests) - .5, color="white", lw=3)
    ax.set_yticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models])
    xt = [t.replace(" ", "\n", 1) + f"\nprev. {p:.3f}" for t, p in zip(tests, prev)] * 2
    ax.set_xticks(range(M.shape[1]), xt, rotation=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for k, title in enumerate(("Trained on TMS only", "After adaptation")):
        ax.text(k * len(tests) + (len(tests) - 1) / 2, -0.9, title, ha="center",
                va="bottom", fontsize=7.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("PR-AUC")
    cb.outline.set_visible(False)
    save_fig(fig, f"Fig_model_heatmap_{gs}{'' if label_set == 'primary' else '_' + label_set}")


def fig_before_after(d, gs, label_set="primary"):
    sub = d[(d.gene_set == gs) & (d.label_set == label_set)]
    tests = [t for t in TEST_ORDER if t in set(sub.test_n)]
    models = [m for m in MODEL_ORDER if m in set(sub.model)]
    if not tests:
        return
    fig, axes = plt.subplots(1, len(tests), sharey=True,
                             figsize=(180 * MM, (22 + 6 * len(models)) * MM))
    axes = np.atleast_1d(axes)
    y = np.arange(len(models))
    for ax, t in zip(axes, tests):
        st = sub[sub.test_n == t].set_index(["scenario", "model"])
        for sc, col, dy, lab in (("out_of_box", C_BEFORE, -0.18, "TMS only"),
                                 ("adapted", C_AFTER, 0.18, "Adapted"),
                                 ("adapted_db", C_DB, -0.18, None)):
            if sc == "adapted_db":
                continue                                    # keep the plot to two series
            vals = [st.loc[(sc, m)] if (sc, m) in st.index else None for m in models]
            for k, r in enumerate(vals):
                if r is None:
                    continue
                ax.plot([r.PR_lo, r.PR_hi], [y[k] + dy] * 2, color=col, lw=1.2,
                        solid_capstyle="round")
                ax.plot(r.PR_AUC, y[k] + dy, "o", ms=3.4, color=col, mec="white", mew=0.5,
                        label=lab if k == 0 else None)
        prev = sub.loc[sub.test_n == t, "prevalence"].iloc[0]
        ax.axvline(prev, color="black", lw=0.6, ls=(0, (2, 2)))
        ax.set_title(t, fontsize=7)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, .5, 1])
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [MODEL_LABEL.get(m, m) for m in models])
    axes[0].invert_yaxis()
    axes[len(axes) // 2].set_xlabel("PR-AUC (95% bootstrap CI); dashed line = prevalence (chance)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.04))
    save_fig(fig, f"Fig_before_after_{gs}{'' if label_set == 'primary' else '_' + label_set}")


# ----------------------------------------------------------------- main
def main():
    raw = load_results()
    d = tidy(raw)
    print(f"  {len(d)} external-test rows after mapping; tests: {sorted(d.test_n.unique())}")
    t = rank_table(d)
    write_tables(t)

    print("\n=== Model ranking, primary labels, G1 (mean rank over external tests; 1 = best) ===")
    show = ["overall_rank", "model", "mean_PR_AUC", "mean_lift", "worst_lift",
            "mean_rank", "n_tied_best", "n_failures", "of_tests"]
    for sc in ("out_of_box", "adapted", "adapted_db"):
        x = t[(t.label_set == "primary") & (t.gene_set == "G1") & (t.scenario == sc)]
        if len(x):
            print(f"\n-- {sc} --")
            print(x[show].round(3).to_string(index=False))

    for gs in sorted(d.gene_set.unique()):
        fig_heatmap(d, gs)
        fig_before_after(d, gs)
    fig_heatmap(d, "G1", "highconf")


if __name__ == "__main__":
    main()