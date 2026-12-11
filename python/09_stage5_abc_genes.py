"""
09_stage5_abc_genes.py  -  Stage 5: ABC-associated genes per dataset (hypothesis-generating)
-----------------------------------------------------------------------------------------
Two independent lines of evidence, G1 gene space (8,754 one-to-one orthologues):

 A. Dataset signature  - ABC vs non-ABC within each dataset (Wilcoxon rank-sum, BH-FDR),
                          Seurat-style avg_log2FC, % expressing, AUC.
 B. Model attribution  - linear models (LogReg L2 C=0.003 = primary, LogReg L1 = sparse),
                          TMS-only (stage1) and final adapted (stage3):
                            weight_j      = effective coefficient on log1p-CP10k expression
                            contribution_j(dataset) = weight_j x (mean_ABC_j - mean_nonABC_j)
                          i.e. how much gene j pushes ABCs above non-ABCs in that dataset.

Flags per gene: up in how many datasets (conserved / mouse-conserved / dataset-specific),
model gene (top positive weight), L1-selected, transcription factor (curated immune list),
canonical ABC marker.  RBF SVM is not attributed here (kernel model; no per-gene weights).

Outputs  results/stage5/
   de_<dataset>.csv                one row per gene (signature statistics)
   model_weights.csv               gene weights, 4 linear models
   attribution_<dataset>.csv       per-dataset contribution, primary adapted model
   abc_gene_summary.csv            everything merged + flags  (main table)
   top_genes_per_dataset.csv       top 25 per dataset (paper / README table)
 figures/Fig_stage5_abc_genes.{pdf,png}

Run:  python python/09_stage5_abc_genes.py      (about 5-15 min; human is subsampled)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abc_config as C                                   # noqa: E402
import abc_utils as U                                    # noqa: E402

GS = "G1_Orthologue_all"
OUT = Path(C.RESULTS) / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
FIG = Path(getattr(C, "FIGURES", Path(C.RESULTS).parent / "figures"))
FIG.mkdir(exist_ok=True)
MOD_DIR = Path(C.PROC) / "models"

DATASETS = {                       # name -> (load_set names, label rule description)
    "TMS":       (["TMS_train", "TMS_test"], "ABC cluster vs other B (plasma included)"),
    "GSE334868": (["GSE334868"], "cluster 9 vs other B nuclei"),
    "GSE307415": (["GSE307415"], "sorted ABC vs FoB + GCB + PB"),
    "Human":     (["Human"], "atypical memory vs other B"),
}
HUMAN_NONABC_MAX = 20000           # all human ABCs + this many random non-ABCs (memory)
CHUNK = 400                        # genes per block (memory)
FDR, MIN_LFC, MIN_PCT = 0.05, 0.25, 0.10
TOP_N = 25

TF = set("""Tbx21 Zeb2 Zbtb32 Zbtb20 Batf Batf3 Irf1 Irf2 Irf4 Irf5 Irf7 Irf8 Irf9 Prdm1 Xbp1
Bhlhe40 Bhlhe41 Klf2 Klf3 Klf4 Klf6 Tox Tox2 Nr4a1 Nr4a2 Nr4a3 Egr1 Egr2 Egr3 Fos Fosb Jun Junb
Jund Atf3 Atf4 Bcl6 Bcl11a Pax5 Ebf1 Spib Spi1 Ikzf1 Ikzf2 Ikzf3 Foxo1 Foxp1 Mef2b Mef2c Pou2af1
Pou2f2 Bach2 Id2 Id3 Tcf3 Tcf4 Tcf7 Lef1 Runx1 Runx2 Runx3 Stat1 Stat2 Stat3 Stat4 Stat5a Stat6
Hif1a Myc Mxd4 Nfkb1 Nfkb2 Rel Rela Relb Nfatc1 Nfatc2 Maf Mafb Hes1 Eomes Gata3 Rorc Ets1 Etv6
Elk3 Cebpa Cebpb Ahr Nfil3 Hhex Sox4 Sox5 Ybx3 Zfp36 Zfp36l1 Arid3a Aff3 Plagl1 Hmgb2 E2f1 E2f2""".split())
MARKERS_UP = {"Itgax", "Tbx21", "Fcrl5", "Zbtb32", "Zeb2", "Itgam", "Cd86", "Fcgr2b", "Cd80"}
MARKERS_DOWN = {"Cr2", "Fcer2a", "Cd22"}


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ data
def load_dataset(name, genes, rng):
    Xs, obs = [], []
    for s in DATASETS[name][0]:
        X, o, cols = U.load_set(s)
        Xs.append((X, cols)); obs.append(o)
    y = np.concatenate([(o["label"] == "ABC").astype(int).values for o in obs])
    rows = None
    if name == "Human":
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        neg = rng.choice(neg, min(HUMAN_NONABC_MAX, len(neg)), replace=False)
        rows = np.sort(np.r_[pos, neg])
        y = y[rows]
    return Xs, y, rows


def gene_block(Xs, genes_blk, rows):
    mats = [U.dense(X, cols, genes_blk) for X, cols in Xs]
    M = np.vstack(mats) if len(mats) > 1 else mats[0]
    return M if rows is None else M[rows]


def signature(name, genes, rng):
    t0 = time.time()
    Xs, y, rows = load_dataset(name, genes, rng)
    a, b = y == 1, y == 0
    log(f"  {name}: {a.sum():,} ABC vs {b.sum():,} non-ABC ({DATASETS[name][1]})")
    out = []
    mu_a, mu_b = np.empty(len(genes)), np.empty(len(genes))
    for i in range(0, len(genes), CHUNK):
        g = genes[i:i + CHUNK]
        M = gene_block(Xs, g, rows).astype(np.float64)
        A, B = M[a], M[b]
        U1, p = mannwhitneyu(A, B, axis=0, alternative="two-sided", method="asymptotic")
        ea, eb = np.expm1(A).mean(0), np.expm1(B).mean(0)
        mu_a[i:i + len(g)], mu_b[i:i + len(g)] = A.mean(0), B.mean(0)
        out.append(pd.DataFrame({
            "gene": g, "avg_log2FC": np.log2(ea + 1) - np.log2(eb + 1),
            "pct_ABC": (A > 0).mean(0), "pct_nonABC": (B > 0).mean(0),
            "AUC": U1 / (a.sum() * b.sum()), "p": np.nan_to_num(p, nan=1.0)}))
    d = pd.concat(out, ignore_index=True)
    d["padj"] = bh(d["p"].values)
    d["up"] = (d.padj < FDR) & (d.avg_log2FC > MIN_LFC) & (d.pct_ABC >= MIN_PCT)
    d["down"] = (d.padj < FDR) & (d.avg_log2FC < -MIN_LFC) & (d.pct_nonABC >= MIN_PCT)
    d.sort_values(["up", "avg_log2FC"], ascending=[False, False]).to_csv(OUT / f"de_{name}.csv", index=False)
    log(f"    up {d.up.sum()} | down {d.down.sum()} genes  ({time.time() - t0:.0f} s)")
    return d.set_index("gene"), pd.Series(mu_a - mu_b, index=genes)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


# ------------------------------------------------------------------ model weights
def linear_weights(model, n_features):
    """Effective weights on the raw (log1p CP10k) features for a sklearn linear model or a
    Pipeline of StandardScaler / PCA / linear classifier (incl. CalibratedClassifierCV)."""
    steps = model.steps if hasattr(model, "steps") else [("clf", model)]
    clf = steps[-1][1]
    if hasattr(clf, "calibrated_classifiers_"):
        ws = [cc.estimator.coef_.ravel() for cc in clf.calibrated_classifiers_]
        w = np.mean(ws, axis=0)
    elif hasattr(clf, "coef_"):
        w = clf.coef_.ravel().astype(float)
    else:
        raise TypeError(f"no linear coefficients in {type(clf).__name__}")
    for _, st in reversed(steps[:-1]):
        nm = type(st).__name__
        if nm == "StandardScaler":
            if getattr(st, "scale_", None) is not None:
                w = w / st.scale_
        elif nm in ("PCA", "TruncatedSVD"):
            w = st.components_.T @ w
        elif st in (None, "passthrough"):
            pass
        else:
            raise TypeError(f"cannot back-propagate weights through {nm}")
    assert len(w) == n_features
    return w


def scaled_weights(model, w_raw):
    """Weight per 1 SD of expression (comparable across genes)."""
    steps = model.steps if hasattr(model, "steps") else []
    for _, st in steps:
        if type(st).__name__ == "StandardScaler" and getattr(st, "scale_", None) is not None:
            return w_raw * st.scale_
    return w_raw


# ------------------------------------------------------------------ figure
def figure(summary, sig, top_genes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 6.5, "axes.unicode_minus": False})
    ds = list(DATASETS)
    L = np.array([[sig[d].loc[g, "avg_log2FC"] for d in ds] for g in top_genes])
    S = np.array([[bool(sig[d].loc[g, "up"] or sig[d].loc[g, "down"]) for d in ds] for g in top_genes])
    W = summary.loc[top_genes, "w_LR_primary_stage3_perSD"].values
    lim = np.nanpercentile(np.abs(L), 98)
    fig, (ax, axw) = plt.subplots(1, 2, figsize=(85 / 25.4, (20 + 3.1 * len(top_genes)) / 25.4),
                                  gridspec_kw={"width_ratios": [4, 1.3], "wspace": 0.08})
    im = ax.imshow(L, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    yy, xx = np.where(S)
    ax.scatter(xx, yy, s=4, c="black", marker="o", linewidths=0)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(ds)), ds, rotation=30, ha="left", rotation_mode="anchor")
    labels = []
    for g in top_genes:
        tag = " (TF)" if g in TF else ""
        hs = summary.loc[g, "human_symbol"]
        labels.append(f"{g} / {hs}{tag}" if isinstance(hs, str) and hs.upper() != g.upper() else f"{g}{tag}")
    ax.set_yticks(range(len(top_genes)), labels)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cax = ax.inset_axes([0.05, -0.6 / len(top_genes) - 0.02, 0.9, 0.25 / len(top_genes)])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("avg log2FC, ABC vs non-ABC\n(dot = FDR < 0.05)")
    cb.outline.set_visible(False)
    axw.barh(range(len(top_genes)), W, color=np.where(W > 0, "#0072B2", "#999999"), height=0.7)
    axw.set_ylim(len(top_genes) - 0.5, -0.5)
    axw.set_yticks([])
    axw.axvline(0, color="black", lw=0.5)
    axw.set_xlabel("LR weight\n(per SD)")
    for s_ in ("top", "right", "left"):
        axw.spines[s_].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"Fig_stage5_abc_genes.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    log("  saved figures/Fig_stage5_abc_genes.{pdf,png}")


# ------------------------------------------------------------------ main
def human_symbols(genes):
    cands = []
    o = getattr(C, "ORTHO", None)
    if o is not None:
        o = Path(o)
        cands += [o] if o.suffix == ".csv" else [o / "mouse_human_orthologs_1to1.csv"]
    cands.append(Path("D:/ABC_Project/ML_allgenes/resources/mouse_human_orthologs_1to1.csv"))
    f = next((c for c in cands if c.exists()), None)
    if f is None:
        log("  (orthologue table not found - human symbols left blank)")
        return pd.Series(np.nan, index=genes)
    t = pd.read_csv(f)
    mc = next(c for c in t.columns if "mouse" in c.lower() or c.lower().startswith("mm"))
    hc = next(c for c in t.columns if "human" in c.lower() or c.lower().startswith("hs"))
    return t.drop_duplicates(mc).set_index(mc)[hc].reindex(genes)


def main():
    t_all = time.time()
    rng = np.random.default_rng(C.SEED)
    genes = U.gene_sets()[GS]
    log(f"Stage 5 | {GS}: {len(genes)} genes")

    # A. signatures
    sig, dmu = {}, {}
    for d in DATASETS:
        sig[d], dmu[d] = signature(d, genes, rng)

    # B. model weights (4 linear models)
    W = pd.DataFrame(index=genes)
    wanted = {"LR_primary_stage1": ("stage1", C.PRIMARY_MODEL),
              "LR_primary_stage3": ("stage3", C.PRIMARY_MODEL),
              "LR_L1_stage1": ("stage1", "LogReg_L1"),
              "LR_L1_stage3": ("stage3", "LogReg_L1")}
    models = {}
    for key, (ver, name) in wanted.items():
        f = MOD_DIR / f"{ver}_{GS}_{name}.joblib"
        if not f.exists():
            log(f"  (missing model {f.name})"); continue
        m = joblib.load(f)
        try:
            w = linear_weights(m, len(genes))
        except Exception as e:                       # unexpected pipeline -> skip, keep going
            log(f"  (skip {f.name}: {e})"); continue
        W[f"w_{key}"] = w
        W[f"w_{key}_perSD"] = scaled_weights(m, w)
        models[key] = m
    W.index.name = "gene"
    W.to_csv(OUT / "model_weights.csv")
    log(f"  model weights: {[c for c in W.columns if not c.endswith('perSD')]}")

    # per-dataset contribution, primary adapted model
    key = "LR_primary_stage3" if "w_LR_primary_stage3" in W else "LR_primary_stage1"
    for d in DATASETS:
        a = pd.DataFrame({"weight": W[f"w_{key}"], "mean_diff_ABC_minus_non": dmu[d]})
        a["contribution"] = a.weight * a.mean_diff_ABC_minus_non
        a.sort_values("contribution", ascending=False).to_csv(OUT / f"attribution_{d}.csv")
        W[f"contrib_{d}"] = a["contribution"]

    # summary + flags
    S = W.copy()
    S.insert(0, "human_symbol", human_symbols(genes).values)
    for d in DATASETS:
        S[f"log2FC_{d}"] = sig[d]["avg_log2FC"]
        S[f"AUC_{d}"] = sig[d]["AUC"]
        S[f"padj_{d}"] = sig[d]["padj"]
        S[f"up_{d}"] = sig[d]["up"]
    mouse = ["TMS", "GSE334868", "GSE307415"]
    S["n_up"] = S[[f"up_{d}" for d in DATASETS]].sum(axis=1)
    S["n_up_mouse"] = S[[f"up_{d}" for d in mouse]].sum(axis=1)
    S["up_in"] = S.apply(lambda r: ",".join(d for d in DATASETS if r[f"up_{d}"]), axis=1)
    S["class"] = np.select(
        [S.n_up == 4, S.n_up_mouse == 3, S.n_up >= 2, S.n_up == 1],
        ["conserved (all 4)", "mouse-conserved (3 mouse)", "shared (2-3)", "dataset-specific"], "not DE")
    wcol = f"w_{key}_perSD"
    S["model_gene"] = S[wcol].rank(ascending=False) <= 100
    for k in ("LR_L1_stage1", "LR_L1_stage3"):
        if f"w_{k}" in S:
            S[f"L1_selected_{k.split('_')[-1]}"] = S[f"w_{k}"].abs() > 1e-8
    S["TF"] = S.index.isin(TF)
    S["known_marker"] = np.where(S.index.isin(MARKERS_UP), "ABC up",
                                 np.where(S.index.isin(MARKERS_DOWN), "ABC down", ""))
    S["evidence_score"] = S.n_up + S.model_gene.astype(int) + S.get("L1_selected_stage3", False).astype(int)
    S = S.sort_values(["evidence_score", "n_up", wcol], ascending=False)
    S.to_csv(OUT / "abc_gene_summary.csv")

    # top per dataset (by model contribution, among DE-up genes)
    rows = []
    for d in DATASETS:
        t = S[S[f"up_{d}"]].sort_values(f"contrib_{d}", ascending=False).head(TOP_N)
        for r, (g, x) in enumerate(t.iterrows(), 1):
            rows.append({"dataset": d, "rank": r, "gene": g, "human_symbol": x.human_symbol,
                         "log2FC": round(x[f"log2FC_{d}"], 2), "AUC": round(x[f"AUC_{d}"], 3),
                         "contribution": round(x[f"contrib_{d}"], 3), "class": x["class"],
                         "TF": x.TF, "known_marker": x.known_marker})
    top = pd.DataFrame(rows)
    top.to_csv(OUT / "top_genes_per_dataset.csv", index=False)

    # console report
    pd.set_option("display.width", 200)
    log("\n=== Genes up in ABCs per dataset ===")
    log("  " + " | ".join(f"{d}: {int(S[f'up_{d}'].sum())}" for d in DATASETS))
    log(f"  conserved in all 4: {(S['class'] == 'conserved (all 4)').sum()} | "
        f"all 3 mouse: {(S.n_up_mouse == 3).sum()} | dataset-specific: {(S['class'] == 'dataset-specific').sum()}")
    cons = S[S["class"] == "conserved (all 4)"]
    log("\n=== Conserved ABC genes (up in all 4), ranked by evidence ===")
    log(cons[["human_symbol", wcol] + [f"log2FC_{d}" for d in DATASETS] + ["TF", "known_marker"]]
        .head(30).round(2).to_string())
    log("\n=== Transcription factors up in >= 2 datasets ===")
    log(S[S.TF & (S.n_up >= 2)][["human_symbol", "up_in", wcol]].round(3).to_string())
    log("\n=== Canonical markers (sanity check) ===")
    km = S[S.known_marker != ""][["known_marker"] + [f"log2FC_{d}" for d in DATASETS] + [wcol]]
    log(km.round(2).to_string())
    for d in DATASETS:
        log(f"\n=== Top 10 {d}-specific genes (up only here) ===")
        x = S[(S["class"] == "dataset-specific") & S[f"up_{d}"]].sort_values(f"log2FC_{d}", ascending=False)
        log(", ".join(x.index[:10]) or "(none)")

    # figure: top conserved + top model genes (max 30)
    fig_genes = list(dict.fromkeys(
        list(cons.index[:18]) + list(S[S.model_gene].sort_values(wcol, ascending=False).index[:12])))[:30]
    if fig_genes:
        figure(S, sig, fig_genes)
    log(f"\n  wrote results/stage5/  ({time.time() - t_all:.0f} s total)")


if __name__ == "__main__":
    main()
