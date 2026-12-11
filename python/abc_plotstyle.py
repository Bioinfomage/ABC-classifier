# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 18:20:37 2026

@author: ia402785
"""

# =============================================================================
# abc_plotstyle.py — one publication style for ALL paper figures
#   Vector PDF + 600-dpi PNG + 600-dpi TIFF | editable fonts | Okabe-Ito palette
# =============================================================================
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path

MM = 1 / 25.4                      # millimetres -> inches
SINGLE_COL = 85 * MM               # journal single-column width
DOUBLE_COL = 180 * MM              # journal double-column width

# Okabe-Ito colour-blind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
      "grey": "#999999"}

DATASET_COLORS = {"TMS": OI["green"], "GSE334868": OI["purple"],
                  "GSE307415": OI["orange"], "Human": OI["blue"]}
STAGE_COLORS = {"before": OI["grey"], "after": OI["vermillion"]}
GENESET_COLORS = {"G1_Orthologue_all": OI["blue"], "G2_Orthologue_HVG2000": OI["skyblue"],
                  "G3_Original_HVG2000": OI["grey"]}
MODEL_ORDER = ["LogReg_L2_C0.003", "LogReg_L2_C0.01", "LogReg_L1", "LinearSVM",
               "RBF_SVM_PCA50", "kNN_PCA50", "RandomForest", "GradientBoosting", "MLP"]
MODEL_LABELS = {"LogReg_L2_C0.003": "LogReg L2 (C=0.003)", "LogReg_L2_C0.01": "LogReg L2 (C=0.01)",
                "LogReg_L1": "LogReg L1", "LinearSVM": "Linear SVM", "RBF_SVM_PCA50": "RBF SVM (50 PCs)",
                "kNN_PCA50": "kNN (50 PCs)", "RandomForest": "Random forest",
                "GradientBoosting": "Gradient boosting", "MLP": "MLP"}
MODEL_COLORS = dict(zip(MODEL_ORDER, [OI["black"], OI["grey"], OI["skyblue"], OI["blue"],
                                      OI["green"], OI["yellow"], OI["orange"], OI["vermillion"],
                                      OI["purple"]]))


def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "legend.frameon": False,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # editable text
        "figure.dpi": 150, "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.facecolor": "white",
    })


def save_fig(fig, stem):
    """Save as PDF (vector) + PNG (600 dpi) + TIFF (600 dpi, LZW)."""
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("Saved:", stem.with_suffix(".pdf").name, "+ .png + .tiff")