"""
11_export_release.py  -  package the trained models and the training pool for public release
---------------------------------------------------------------------------------------------
Creates  <RESULTS>/../release/ABC-classifier_release_v1/  and a zip of it, to attach to a GitHub Release
(Releases -> Draft a new release -> attach the zip). Users then need only this zip plus
python/abc_predict_adapt.py to predict ABCs in their own data or to adapt the model with their own labels.

Contents
  models/abc_LR_v1.joblib          logistic regression L2 (C=0.003), trained on the whole pool (Stage 3)
  models/abc_RBFSVM_v1.joblib      RBF-kernel SVM (50 PCs), trained on the whole pool (Stage 3)
  models/abc_LR_tmsonly.joblib     logistic regression L2 trained on Tabula Muris only (Stage 1)
  pool/abc_pool_v1.npz             training pool: cells x G1 genes, log1p CP10k (sparse, float32)
  pool/abc_pool_v1_obs.csv         cell, dataset, sample, label (1 = ABC)
  genes_G1_mouse.txt / genes_G1_human.txt   the 8,754 input genes, same order
  manifest.json                    versions, datasets, cell counts, package versions, licences

The pool contains PUBLIC mouse data only (Tabula Muris Senis train, GSE334868 P2, GSE307415 P2).
No human (Sound Life) data are included.

Run:  python python/11_export_release.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abc_config as C                                   # noqa: E402
import abc_utils as U                                    # noqa: E402

VERSION = "v1"
GS = "G1_Orthologue_all"
OUT = Path(C.RESULTS).parent / "release" / f"ABC-classifier_release_{VERSION}"
MODELS = {"abc_LR_v1": f"stage3_{GS}_{C.PRIMARY_MODEL}.joblib",
          "abc_RBFSVM_v1": f"stage3_{GS}_RBF_SVM_PCA50.joblib",
          "abc_LR_tmsonly": f"stage1_{GS}_{C.PRIMARY_MODEL}.joblib"}


def col_slice(X, cols, genes):
    idx = {g: i for i, g in enumerate(cols)}
    miss = [g for g in genes if g not in idx]
    if miss:
        raise ValueError(f"{len(miss)} G1 genes missing from a dataset, e.g. {miss[:3]}")
    return X.tocsc()[:, [idx[g] for g in genes]].tocsr().astype(np.float32)


def human_names(genes):
    cands = []
    o = getattr(C, "ORTHO", None)
    if o is not None:
        o = Path(o); cands += [o] if o.suffix == ".csv" else [o / "mouse_human_orthologs_1to1.csv"]
    cands.append(Path("D:/ABC_Project/ML_allgenes/resources/mouse_human_orthologs_1to1.csv"))
    f = next((c for c in cands if c.exists()), None)
    if f is None:
        sys.exit("Orthologue table not found - needed for genes_G1_human.txt")
    t = pd.read_csv(f)
    mc = next(c for c in t.columns if "mouse" in c.lower() or c.lower().startswith("mm"))
    hc = next(c for c in t.columns if "human" in c.lower() or c.lower().startswith("hs"))
    m = t.drop_duplicates(mc).set_index(mc)[hc]
    return [str(m.get(g, g.upper())) for g in genes]


def main():
    t0 = time.time()
    genes = list(U.gene_sets()[GS])
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "models").mkdir(parents=True); (OUT / "pool").mkdir()

    # ---- training pool (exactly the Stage-3 training data) ----
    parts, obs_all = [], []
    X, o, cols = U.load_set("TMS_train")
    parts.append(col_slice(X, cols, genes))
    obs_all.append(pd.DataFrame({"cell": o["cell"], "dataset": "TabulaMurisSenis_train",
                                 "sample": o.get("group", "TMS"), "label": (o["label"] == "ABC").astype(int)}))
    X, o, cols = U.load_set("GSE334868")
    keep = (o["part"].values == "P2") & (o["label_hc"].values != "ambiguous")
    parts.append(col_slice(X, cols, genes)[np.where(keep)[0]])
    obs_all.append(pd.DataFrame({"cell": o["cell"].values[keep], "dataset": "GSE334868_P2",
                                 "sample": o["group"].values[keep] if "group" in o else "GSE334868",
                                 "label": (o["label_hc"].values[keep] == "ABC").astype(int)}))
    X, o, cols = U.load_set("GSE307415")
    keep = o["part"].values == "P2"
    parts.append(col_slice(X, cols, genes)[np.where(keep)[0]])
    obs_all.append(pd.DataFrame({"cell": o["cell"].values[keep], "dataset": "GSE307415_P2",
                                 "sample": o["group"].values[keep] if "group" in o else "GSE307415",
                                 "label": (o["label"].values[keep] == "ABC").astype(int)}))
    Xp = sp.vstack(parts).tocsr()
    obs = pd.concat(obs_all, ignore_index=True)
    sp.save_npz(OUT / "pool" / f"abc_pool_{VERSION}.npz", Xp, compressed=True)
    obs.to_csv(OUT / "pool" / f"abc_pool_{VERSION}_obs.csv", index=False)
    summ = obs.groupby("dataset").agg(cells=("label", "size"), ABC=("label", "sum"))
    print(f"  pool: {Xp.shape[0]:,} cells x {Xp.shape[1]:,} genes\n{summ.to_string()}")

    # ---- genes ----
    (OUT / "genes_G1_mouse.txt").write_text("\n".join(genes) + "\n")
    (OUT / "genes_G1_human.txt").write_text("\n".join(human_names(genes)) + "\n")

    # ---- models ----
    for new, old in MODELS.items():
        f = Path(C.PROC) / "models" / old
        if not f.exists():
            sys.exit(f"model not found: {f}")
        shutil.copy(f, OUT / "models" / f"{new}.joblib")
        print(f"  model {new:16s} <- {old}")

    import sklearn
    manifest = {
        "name": "ABC-classifier", "version": VERSION, "created": time.strftime("%Y-%m-%d"),
        "repository": "https://github.com/Bioinfomage/ABC-classifier",
        "input": {"genes": len(genes), "gene_order": "genes_G1_mouse.txt (mouse) / genes_G1_human.txt (human)",
                  "expression": "log1p(counts / total counts per cell x 10,000), computed on ALL genes"},
        "models": {"abc_LR_v1": "Logistic regression L2 (C=0.003), trained on the whole pool. Recommended without own labels.",
                   "abc_RBFSVM_v1": "RBF-kernel SVM on 50 PCs, trained on the whole pool. Best after adaptation.",
                   "abc_LR_tmsonly": "Logistic regression L2 (C=0.003), Tabula Muris only (paper's source-only model)."},
        "pool": {d: {"cells": int(r.cells), "ABC": int(r.ABC)} for d, r in summ.iterrows()},
        "packages": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": __import__("scipy").__version__, "scikit-learn": sklearn.__version__},
        "data_licences": "Tabula Muris Senis: CC BY 4.0; GSE334868, GSE307415: public GEO data. "
                         "Cite the original datasets (see docs/DATA.md). No human data included.",
        "contributions": [],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    z = shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
    print(f"\n  wrote {OUT}\n  zip:  {z}  ({Path(z).stat().st_size / 1e6:.1f} MB)  ({time.time() - t0:.0f} s)")
    print("  -> attach the zip to a GitHub Release (do not commit it to the repository)")


if __name__ == "__main__":
    main()
