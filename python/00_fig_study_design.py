# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 18:19:02 2026

@author: ia402785
"""

# =============================================================================
# 00_fig_study_design.py — Figure 1: study design schematic (double column)
#   Output: figures/Fig1_study_design.pdf / .png / .tiff
# =============================================================================
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import abc_plotstyle as S

S.set_style()
OUT = Path(__file__).resolve().parent.parent / "figures" / "Fig1_study_design"

W, H = 180, 173                                   # canvas in mm
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

INK, MUTED, LIGHT = "#222222", "#555555", "#F4F4F4"
PART = {"ext": S.OI["skyblue"], "adapt": S.OI["orange"], "final": S.OI["vermillion"]}


def box(x, y, w, h, fc="white", ec="#BBBBBB", lw=0.6, r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def txt(x, y, s, size=6, weight="normal", color=INK, ha="left", va="top", style="normal", z=5):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            fontstyle=style, zorder=z, linespacing=1.25)


def arrow(x1, y1, x2, y2, color=MUTED, lw=0.8, style="-|>", ms=6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, zorder=3, shrinkA=0, shrinkB=0))


def panel(letter, x, y, title):
    txt(x, y, letter, size=9, weight="bold")
    txt(x + 4.2, y + 0.4, title, size=7.5, weight="bold")


# ---------------------------------------------------------------- a. Datasets
panel("a", 2, 2, "Datasets and ABC reference labels")
ds = [("TMS", "Tabula Muris Senis", "Training reference",
       ["10x scRNA-seq (3′), whole cells", "Mouse spleen, healthy ageing",
        "3–24 months, female", "11,038 B cells (12 libraries)", "ABC label: clustering + markers"]),
      ("GSE334868", "GSE334868", "External test 1",
       ["10x Multiome, single nuclei", "Mouse spleen, untreated",
        "4 months, 3 F / 2 M", "8,987 B nuclei (5 mice)", "ABC label: cluster 9 (+ high-conf.)"]),
      ("GSE307415", "GSE307415", "External test 2",
       ["10x scRNA-seq (5′) + hashtags", "Mouse spleen, TLR7 lupus model",
        "Sorted FoB / GCB / ABC / PB", "5,952 cells (pooled)", "ABC label: FACS sort"]),
      ("Human", "Sound Life PBMC", "Cross-species test",
       ["10x scRNA-seq, human blood", "96 healthy donors, 25–65 y",
        "124,221 B cells", "ABC label: atypical memory", "Test only"])]
bx, bw, gap, by, bh = 2, 41.75, 3, 9, 31
for i, (key, name, role, lines) in enumerate(ds):
    x = bx + i * (bw + gap)
    col = S.DATASET_COLORS[key]
    box(x, by, bw, bh, fc="white", ec=col, lw=0.9)
    ax.add_patch(FancyBboxPatch((x, by), bw, 7.2, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=col, ec=col, lw=0.9, zorder=2))
    ax.add_patch(Rectangle((x, by + 4), bw, 3.2, fc=col, ec=col, lw=0, zorder=2))
    txt(x + 2, by + 1.3, name, size=6.8, weight="bold", color="white")
    txt(x + 2, by + 4.4, role, size=5.6, color="white", style="italic")
    for j, l in enumerate(lines):
        txt(x + 2, by + 9.2 + j * 4.25, l, size=5.8)
    arrow(x + bw / 2, by + bh + 0.3, x + bw / 2, 45.3)

# ---------------------------------------------------------------- b. Feature space
panel("b", 2, 46.5, "Harmonised preprocessing and shared feature space")
fy, fh = 53, 21
box(2, fy, 176, fh, fc=LIGHT, ec="#CCCCCC")
txt(5, fy + 2.4, "Per dataset", size=6.2, weight="bold")
txt(5, fy + 6.6, "QC and doublet removal\nAmbient-RNA correction\n(decontX; GSE334868, GSE307415)\n"
                 "log1p(CP10k) normalisation", size=5.8)
arrow(47, fy + fh / 2, 53, fy + fh / 2)
txt(55, fy + 2.4, "Gene universe", size=6.2, weight="bold")
txt(55, fy + 6.6, "1:1 mouse–human orthologues\n(HGNC HCOP) present in all\nfour datasets: 12,284 genes\n"
                  "→ detected in ≥ 1% of TMS\n    training cells", size=5.8)
arrow(98, fy + fh / 2, 104, fy + fh / 2)
txt(106, fy + 2.4, "Pre-specified gene sets", size=6.2, weight="bold")
gs = [("G1", "Orthologue_all", 8754, "all 4 datasets (primary)", S.GENESET_COLORS["G1_Orthologue_all"]),
      ("G2", "Orthologue_HVG2000", 2000, "top HVGs in G1 (TMS train only)", S.GENESET_COLORS["G2_Orthologue_HVG2000"]),
      ("G3", "Original_HVG2000", 2000, "original model genes, mouse only", S.GENESET_COLORS["G3_Original_HVG2000"])]
for k, (tag, nm, n, desc, col) in enumerate(gs):
    yy = fy + 7.0 + k * 4.6
    blen = 22 * n / 8754
    ax.add_patch(Rectangle((106, yy), blen, 2.6, fc=col, ec="none", zorder=4))
    txt(106 + blen + 1.2, yy - 0.15, f"{tag}  {n:,} genes", size=5.8, weight="bold")
    txt(147.5, yy - 0.15, desc, size=5.4, color=MUTED)
arrow(90, fy + fh + 0.3, 90, 78.6)

# ---------------------------------------------------------------- c. Stages
panel("c", 2, 79.8, "Training, external testing and adaptive training (9 models × 3 gene sets per stage)")
sy, sh, sw, sg = 86.5, 42, 41.5, 3.33
stage_x = [2 + i * (sw + sg) for i in range(4)]


def stage_box(i, num, title, key):
    x = stage_x[i]; col = S.DATASET_COLORS[key]
    box(x, sy, sw, sh, fc="white", ec="#BBBBBB", lw=0.6)
    ax.add_patch(Rectangle((x, sy + 1.2), 1.1, sh - 2.4, fc=col, ec="none", zorder=4))
    txt(x + 2.8, sy + 1.6, f"Stage {num}", size=6.4, weight="bold", color=col)
    txt(x + 2.8, sy + 5.0, title, size=6.0, weight="bold")
    return x


def part_bar(x, y, segs, w):
    """segs: list of (label, sub, kind, fraction)."""
    cx = x
    for lab, sub, kind, frac in segs:
        sw_ = w * frac
        ax.add_patch(Rectangle((cx, y), sw_ - 0.5, 3.2, fc=PART[kind], ec="none", zorder=4))
        txt(cx + (sw_ - 0.5) / 2, y + 1.6, lab, size=5.6, weight="bold", color="white", ha="center", va="center")
        txt(cx + (sw_ - 0.5) / 2, y + 4.1, sub, size=4.9, color=MUTED, ha="center")
        cx += sw_


# Stage 1
x = stage_box(0, 1, "Train on Tabula Muris", "TMS")
txt(x + 2.8, sy + 10.2, "Train: 6,434 cells (50% ABC)\nTest:  4,604 cells (17.5% ABC)", size=5.8)
txt(x + 2.8, sy + 18.5, "Internal evaluation", size=5.8, weight="bold")
txt(x + 2.8, sy + 22.4, "• 4-fold CV grouped by library\n• 4-fold CV by cell (inflation\n   check, primary model)\n"
                         "• Held-out TMS test set", size=5.6)
txt(x + 2.8, sy + 37.2, "→ TMS-only models", size=5.6, style="italic", color=MUTED)

# Stage 2
x = stage_box(1, 2, "Round 1 · GSE334868", "GSE334868")
txt(x + 2.8, sy + 10.2, "Split by mouse", size=5.8, weight="bold")
part_bar(x + 2.8, sy + 14.2, [("P1", "IA097", "ext", 0.30), ("P2", "IA069, IA056", "adapt", 0.35),
                              ("P3", "IA060, IA070", "final", 0.35)], sw - 5.6)
txt(x + 2.8, sy + 23.4, "• Before: TMS-only → P1, P3\n• Adapt: TMS + P2\n"
                         "• After: same P1, P3, TMS test\n• Labels: cluster + high-conf.", size=5.6)
txt(x + 2.8, sy + 37.2, "→ Round-1 adapted models", size=5.6, style="italic", color=MUTED)

# Stage 3
x = stage_box(2, 3, "Round 2 · GSE307415", "GSE307415")
txt(x + 2.8, sy + 10.2, "Split by cell (stratified)", size=5.8, weight="bold")
part_bar(x + 2.8, sy + 14.2, [("P1", "1,984", "ext", 1 / 3), ("P2", "1,984", "adapt", 1 / 3),
                              ("P3", "1,984", "final", 1 / 3)], sw - 5.6)
txt(x + 2.8, sy + 23.4, "• Before: round-1 model → P1, P3\n• Adapt: TMS + both P2 parts\n"
                         "• After: P3 + back-checks on\n   TMS test, GSE334868 P3", size=5.6)
txt(x + 2.8, sy + 37.2, "→ Final adapted models", size=5.6, style="italic", color=MUTED)

# Stage 4
x = stage_box(3, 4, "Cross-species · human", "Human")
txt(x + 2.8, sy + 10.2, "Test only (no adaptation)", size=5.8, weight="bold")
txt(x + 2.8, sy + 14.4, "Human genes → mouse\northologues (G1 / G2)", size=5.6)
txt(x + 2.8, sy + 23.4, "• TMS-only and final\n   adapted models\n• Cell-level metrics\n"
                         "• Donor ABC % vs age", size=5.6)

for i in range(3):
    arrow(stage_x[i] + sw + 0.2, sy + sh / 2, stage_x[i + 1] - 0.2, sy + sh / 2, color=INK, lw=0.9)

# Split legend
ly = sy + sh + 2.2
for k, (kind, lab) in enumerate([("ext", "External test (before adaptation)"),
                                 ("adapt", "Added to training (adaptation)"),
                                 ("final", "Final test: before vs after, same cells")]):
    lx = 2 + k * 52
    ax.add_patch(Rectangle((lx, ly), 3.5, 2.4, fc=PART[kind], ec="none"))
    txt(lx + 4.8, ly - 0.1, lab, size=5.6)

# ---------------------------------------------------------------- d. Models, evaluation, interpretation
panel("d", 2, 136, "Classifiers, evaluation and interpretation")
dy, dh = 142.5, 25.5
box(2, dy, 64, dh, fc=LIGHT, ec="#CCCCCC")
txt(4.5, dy + 2.2, "Nine classifiers (identical settings in every stage)", size=6.0, weight="bold")
txt(4.5, dy + 6.4, "Linear", size=5.6, weight="bold", color=MUTED)
txt(4.5, dy + 10.0, "LogReg L2 (C=0.003)*\nLogReg L2 (C=0.01)\nLogReg L1\nLinear SVM", size=5.6)
txt(34, dy + 6.4, "Non-linear", size=5.6, weight="bold", color=MUTED)
txt(34, dy + 10.0, "RBF SVM (50 PCs)\nkNN (50 PCs)\nRandom forest\nGradient boosting\nMLP", size=5.6)

box(69, dy, 46, dh, fc=LIGHT, ec="#CCCCCC")
txt(71.5, dy + 2.2, "Evaluation", size=6.0, weight="bold")
txt(71.5, dy + 6.4, "• PR-AUC, ROC-AUC (threshold-free)\n• Precision, recall, F1 at p = 0.5\n"
                    "• Stratified bootstrap 95% CI\n• Every cell scored by a model that\n   never saw it", size=5.6)

box(118, dy, 60, dh, fc=LIGHT, ec="#CCCCCC")
txt(120.5, dy + 2.2, "Stage 5 · ABC-associated genes per dataset", size=6.0, weight="bold")
txt(120.5, dy + 6.4, "• Model attribution (weight × scaled expression;\n   SHAP for tree models)\n"
                     "• Dataset ABC signature (ABC vs non-ABC)\n• Evidence tiers: donor consistency →\n"
                     "   cross-dataset → chromatin → wet lab", size=5.6)

txt(2, H - 1.2, "* Primary model, pre-specified by grid search on TMS cross-validation only.", size=5.2,
    color=MUTED, va="bottom")

S.save_fig(fig, OUT)