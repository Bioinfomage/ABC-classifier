# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:01:46 2026

@author: ia402785
"""

# =============================================================================
# abc_config.py — single source of truth for paths, seed, splits and models
# =============================================================================
from pathlib import Path

SEED = 42

# ---- Paths ----
REPO      = Path(r"D:/ABC_Project/ABC-classifier-generalization")   # GitHub repo
DATA_RAW  = Path(r"D:/ABC_Project/ML_allgenes")                     # exports (not on GitHub)
PROC      = DATA_RAW / "processed"                                  # aligned matrices (not on GitHub)
TMS_ML    = Path(r"D:/ABC_Project/TabulaMuris/ML_input_split")
ORTHO     = DATA_RAW / "resources" / "mouse_human_orthologs_1to1.csv"
LABELS = {
    "GSE334868": Path(r"D:/ABC_Project/GSE334868/ML_external_test/GSE334868_allB_labels.csv"),
    "GSE307415": Path(r"D:/ABC_Project/GSE307415/ML_external_test/GSE307415_F5581_labels.csv"),
    "Human":     DATA_RAW / "Human_SoundLife_labels.csv",
}
SPLITS   = REPO / "splits"
FEATURES = REPO / "features"
RESULTS  = REPO / "results"
FIGURES  = REPO / "figures"
for _d in (PROC, SPLITS, FEATURES, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Gene-set rules ----
MIN_DETECT_FRAC = 0.01        # gene detected in >= 1% of TMS training cells
N_HVG = 2000                  # size of G2

# ---- Fixed split design ----
GSE334868_PARTS = {           # by mouse
    "P1": ["IA097MKND120SPWT"],                         # external test
    "P2": ["IA069MKND120SPWT", "IA056MKND120SPWT"],     # adapt
    "P3": ["IA060MKND120SPWT", "IA070MKND120SPWT"],     # final test (before vs after)
}
GSE307415_N_PARTS = 3         # by cell, stratified by sorted population -> P1 / P2 / P3

# ---- The nine models (identical settings in every stage) ----
def get_models(balanced: bool):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC, SVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    cw = "balanced" if balanced else None
    return {
        "LogReg_L2_C0.01":  make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight=cw)),
        "LogReg_L2_C0.003": make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000, class_weight=cw)),
        "LogReg_L1":        make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", C=0.01, solver="liblinear",
                                                                               max_iter=3000, class_weight=cw)),
        "LinearSVM":        make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(C=0.001, max_iter=5000,
                                                                                             class_weight=cw))),
        "RBF_SVM_PCA50":    make_pipeline(StandardScaler(), PCA(50, random_state=SEED),
                                          SVC(probability=True, random_state=SEED, class_weight=cw)),
        "kNN_PCA50":        make_pipeline(StandardScaler(), PCA(50, random_state=SEED), KNeighborsClassifier(n_neighbors=15)),
        "RandomForest":     RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED, class_weight=cw),
        "GradientBoosting": HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=SEED,
                                                           class_weight=cw),
        "MLP":              make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                                          early_stopping=True, n_iter_no_change=10, max_iter=200, random_state=SEED)),
    }
PRIMARY_MODEL = "LogReg_L2_C0.003"   # chosen by grid search on TMS CV only (pre-specified)