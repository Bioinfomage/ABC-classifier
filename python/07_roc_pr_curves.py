"""
07_roc_pr_curves.py
-------------------
ROC and precision-recall (PR) curves, TMS-only vs adapted, from the per-cell
prediction files the pipeline already saved (no retraining).

Reads  <PROC>/predictions/
         stage3_<GS>_<model>_<version>_TMS_test.csv          (y, p)
         stage3_<GS>_<model>_<version>_GSE334868_P3.csv      (y_cluster, label_hc, p)
         stage3_<GS>_<model>_<version>_GSE307415_P3.csv      (y, p)
         stage4_<GS>_<model>_<version>_Human.csv             (y, p)

Writes figures/
  Fig_curves_<model>_<G>.{pdf,png,tiff}
        2 x 4 panels: ROC (top) and PR (bottom) for TMS test, GSE334868 P3,
        GSE307415 P3 and human PBMC; grey dashed = TMS only, blue = adapted.
        Filled circle on each curve = operating point at probability 0.5.
  Fig_PR_allmodels_<G>.{...}  and  Fig_ROC_allmodels_<G>.{...}
        small multiples, 9 models (rows) x 3 external tests (columns) - supplement.
  results/curve_auc_summary.csv   - AUCs recomputed from the curves (cross-check
        against the results CSVs; should match to 3 decimals).

Run (after the pipeline has finished):   python python/07_roc_pr_curves.py
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # avoid MKL/OpenMP clashes on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import faulthandler
faulthandler.enable()
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# ROC/PR computed with NumPy (identical formulas to scikit-learn) - no sklearn import needed


def _curve_counts(y, p):
    y = np.asarray(y).astype(np.int64); p = np.asarray(p, dtype=np.float64)
    o = np.argsort(-p, kind="mergesort")
    y, p = y[o], p[o]
    idx = np.r_[np.where(np.diff(p))[0], len(p) - 1]     # last index of each distinct score
    tps = np.cumsum(y)[idx].astype(float)
    fps = (idx + 1) - tps
    return tps, fps, p[idx]


def roc_curve(y, p):
    tps, fps, thr = _curve_counts(y, p)
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]], np.r_[np.inf, thr]


def roc_auc_score(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(tpr, fpr))


def precision_recall_curve(y, p):
    tps, fps, thr = _curve_counts(y, p)
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    # sklearn order: recall decreasing, ending at (recall 0, precision 1)
    return np.r_[prec[::-1], 1.0], np.r_[rec[::-1], 0.0], thr[::-1]


def average_precision_score(y, p):
    tps, fps, _ = _curve_counts(y, p)
    prec = tps / (tps + fps); rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abc_config as C                                   # noqa: E402

PRED = C.PROC / "predictions"
RES = Path(C.RESULTS)
FIG = Path(getattr(C, "FIGURES", RES.parent / "figures"))
FIG.mkdir(exist_ok=True)
print(f"  predictions: {PRED}\n  figures folder: {FIG}", flush=True)

# ----------------------------------------------------------------- settings
GENE_SETS = ["G1_Orthologue_all", "G2_Orthologue_HVG2000"]       # G3 has no human file
MAIN_MODELS = None            # None = one main figure per model (all 9); or e.g. ["LogReg_L1", "RBF_SVM_PCA50"]
GSE334868_LABELS = "cluster"
SAVE_TIFF = False             # True = also write uncompressed 600-dpi TIFF (large files)  # or "highconf" (ambiguous nuclei dropped)

# test -> (file stem, TMS-only version, adapted version, label column)
TESTS = {
    "TMS test":     ("stage3_{gs}_{m}_{v}_TMS_test.csv",     "stage1_model", None,           "y"),
    "GSE334868 P3": ("stage3_{gs}_{m}_{v}_GSE334868_P3.csv", "stage1_model", "stage2_model", "y_cluster"),
    "GSE307415 P3": ("stage3_{gs}_{m}_{v}_GSE307415_P3.csv", "stage1_model", "stage3_model", "y"),
    "Human PBMC":   ("stage4_{gs}_{m}_{v}_Human.csv",        "stage1_model", "stage3_model", "y"),
}
SUBTITLE = {"TMS test": "held-out TMS (training domain)",
            "GSE334868 P3": "mouse spleen, single-nucleus",
            "GSE307415 P3": "mouse lupus spleen, FACS-sorted",
            "Human PBMC": "human, cross-species"}

MODEL_ORDER = ["LogReg_L2_C0.003", "LogReg_L2_C0.01", "LogReg_L1", "LinearSVM",
               "RBF_SVM_PCA50", "kNN_PCA50", "RandomForest", "GradientBoosting", "MLP"]
MODEL_LABEL = {"LogReg_L2_C0.003": "LogReg L2 (C=0.003)", "LogReg_L2_C0.01": "LogReg L2 (C=0.01)",
               "LogReg_L1": "LogReg L1", "LinearSVM": "Linear SVM", "RBF_SVM_PCA50": "RBF SVM",
               "kNN_PCA50": "kNN", "RandomForest": "Random forest",
               "GradientBoosting": "Gradient boosting", "MLP": "MLP"}

C_BEFORE, C_AFTER, C_CHANCE = "#999999", "#0072B2", "#000000"      # Okabe-Ito grey / blue
MM = 1 / 25.4
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False,          # ASCII only: no font fallback needed
})


def save_fig(fig, stem):
    """PDF (vector) + 600-dpi PNG. TIFF is optional and written UNCOMPRESSED:
    LZW-compressed TIFF goes through libtiff, which crashes this Anaconda build on Windows."""
    exts = ["pdf", "png"] + (["tiff"] if SAVE_TIFF else [])
    for ext in exts:
        kw = {"dpi": 600, "bbox_inches": "tight"}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "raw"}
        fig.savefig(FIG / f"{stem}.{ext}", **kw)
    plt.close(fig)
    print(f"  saved figures/{stem}.{{{','.join(exts)}}}", flush=True)


# ----------------------------------------------------------------- data
_cache = {}


def load_pred(test, gs, model, version):
    """(y, p) for one test / gene set / model / version, or None if the file is missing."""
    if version is None:
        return None
    stem, _, _, ycol = TESTS[test]
    f = PRED / stem.format(gs=gs, m=model, v=version)
    if f not in _cache:
        if not f.exists():
            print(f"    (missing) {f.name}", flush=True)
            _cache[f] = None
        else:
            d = pd.read_csv(f)
            if test == "GSE334868 P3" and GSE334868_LABELS == "highconf":
                d = d[d["label_hc"] != "ambiguous"]
                y = (d["label_hc"] == "ABC").astype(int).values
            else:
                y = d[ycol].astype(int).values
            _cache[f] = (y, d["p"].values)
    return _cache[f]


def thin(x, y, n=1500):
    """Keep at most n points (first and last always) - small vector files, same curve."""
    if len(x) <= n:
        return x, y
    idx = np.unique(np.r_[0, np.linspace(0, len(x) - 1, n).astype(int), len(x) - 1])
    return x[idx], y[idx]


def roc_xy(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    i05 = max(int(np.sum(thr >= 0.5)) - 1, 0)          # last point with score >= 0.5
    return (*thin(fpr, tpr), (fpr[i05], tpr[i05]), roc_auc_score(y, p))


def pr_xy(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    i05 = int(np.searchsorted(thr, 0.5))                 # first threshold >= 0.5 (thr increasing)
    i05 = min(i05, len(thr) - 1)
    r, pr = thin(rec[::-1], prec[::-1])
    return r, pr, (rec[i05], prec[i05]), average_precision_score(y, p)


# ----------------------------------------------------------------- panels
def draw_pair(ax_roc, ax_pr, test, gs, model, summary, small=False):
    _, v_before, v_after, _ = TESTS[test]
    series = [("TMS only", v_before, C_BEFORE, (0, (3, 1.5))),
              ("Adapted", v_after, C_AFTER, "-")]
    prev = None
    aucs = {"roc": [], "pr": []}
    lw = 0.9 if small else 1.2
    for name, ver, col, ls in series:
        yp = load_pred(test, gs, model, ver)
        if yp is None:
            continue
        y, p = yp
        prev = y.mean()
        if ax_roc is not None:
            fx, ty, op, auc = roc_xy(y, p)
            ax_roc.plot(fx, ty, color=col, lw=lw, ls=ls, label=name)
            aucs["roc"].append((name, auc))
            ax_roc.plot(*op, "o", ms=3 if small else 3.6, color=col, mec="white", mew=0.5)
        if ax_pr is not None:
            rx, py, op, ap = pr_xy(y, p)
            ax_pr.plot(rx, py, color=col, lw=lw, ls=ls, label=name)
            aucs["pr"].append((name, ap))
            ax_pr.plot(*op, "o", ms=3 if small else 3.6, color=col, mec="white", mew=0.5)
        summary.append({"gene_set": gs, "model": model, "test": test, "version": ver,
                        "n": len(y), "prevalence": round(prev, 4),
                        "ROC_AUC": round(roc_auc_score(y, p), 4),
                        "PR_AUC": round(average_precision_score(y, p), 4)})
    for ax, kind in ((ax_roc, "roc"), (ax_pr, "pr")):
        if ax is None:
            continue
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
        ax.set_aspect("equal")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=C_CHANCE, lw=0.5, ls=(0, (1, 2)))
        elif prev is not None:
            ax.axhline(prev, color=C_CHANCE, lw=0.5, ls=(0, (1, 2)))
        vals = aucs[kind]
        if vals:
            txt = ("ROC-AUC " if kind == "roc" else "PR-AUC ") + " -> ".join(f"{v:.3f}" for _, v in vals)
            ax.text(0, 1.04, txt, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=5.2 if small else 6)


def add_legend(fig, title):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C_BEFORE, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=3.4, mec="white"),
         Line2D([], [], color=C_AFTER, lw=1.2, marker="o", ms=3.4, mec="white"),
         Line2D([], [], color=C_CHANCE, lw=0.5, ls=(0, (1, 2)))]
    fig.legend(h, ["Trained on TMS only", "After adaptation", "Chance (ROC diagonal / PR prevalence)"],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
               title=f"{title}   |   AUC shown as TMS only -> adapted   |   circle = probability threshold 0.5", title_fontsize=6.5)


def fig_main(gs, model, summary):
    tests = list(TESTS)
    fig, axes = plt.subplots(2, len(tests), figsize=(180 * MM, 95 * MM))
    for j, t in enumerate(tests):
        draw_pair(axes[0, j], axes[1, j], t, gs, model, summary)
        axes[0, j].set_title(f"{t}\n{SUBTITLE[t]}", fontsize=7, pad=12)
        axes[0, j].set_xlabel("False positive rate")
        axes[1, j].set_xlabel("Recall")
    axes[0, 0].set_ylabel("True positive rate (recall)")
    axes[1, 0].set_ylabel("Precision")
    for k, ax in enumerate(axes.ravel()):
        ax.text(-0.28, 1.08, "abcdefgh"[k], transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    add_legend(fig, f"{MODEL_LABEL.get(model, model)}  |  {gs}")
    save_fig(fig, f"Fig_curves_{model}_{gs.split('_')[0]}")


def fig_allmodels(gs, kind, summary):
    tests = [t for t in TESTS if TESTS[t][2] is not None]          # external tests only
    models = MODEL_ORDER
    fig, axes = plt.subplots(len(models), len(tests),
                             figsize=(120 * MM, 34 * MM * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, t in enumerate(tests):
            ax = axes[i, j]
            draw_pair(ax if kind == "ROC" else None, ax if kind == "PR" else None,
                      t, gs, m, summary, small=True)
            if i == 0:
                ax.set_title(f"{t}\n{SUBTITLE[t]}", fontsize=6.5, pad=10)
            if j == 0:
                ax.set_ylabel(f"{MODEL_LABEL[m]}\n" + ("TPR" if kind == "ROC" else "Precision"))
            if i == len(models) - 1:
                ax.set_xlabel("FPR" if kind == "ROC" else "Recall")
            else:
                ax.set_xticklabels([])
            if j:
                ax.set_yticklabels([])
    fig.tight_layout(w_pad=0.6, h_pad=1.2)
    add_legend(fig, gs)
    save_fig(fig, f"Fig_{kind}_allmodels_{gs.split('_')[0]}")


def main():
    if not PRED.exists():
        sys.exit(f"Prediction folder not found: {PRED}")
    summary = []
    for gs in GENE_SETS:
        print(f"\n== {gs} ==")
        for m in (MAIN_MODELS or MODEL_ORDER):
            print(f"  drawing {m} ...", flush=True)
            fig_main(gs, m, summary)
        for kind in ("PR", "ROC"):
            fig_allmodels(gs, kind, summary)
    s = pd.DataFrame(summary).drop_duplicates(["gene_set", "model", "test", "version"])
    s.to_csv(RES / "curve_auc_summary.csv", index=False)
    print(f"\n  wrote results/curve_auc_summary.csv ({len(s)} rows) - should match the results CSVs")


if __name__ == "__main__":
    main()
