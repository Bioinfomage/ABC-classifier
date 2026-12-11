# Feature (gene) sets

The three gene sets were fixed **before any external evaluation** and are used identically by every model and stage.

| File | Content |
|---|---|
| `G1_Orthologue_all_mouse.txt` | **G1 (primary)**: 8,754 one-to-one orthologues present in all four datasets and detected in ≥ 1 % of TMS training cells |
| `G1_Orthologue_all_human.txt` | The same 8,754 genes as human symbols, in the same order |
| `G2_Orthologue_HVG2000_mouse.txt` | **G2**: the 2,000 most variable genes within G1, selected on TMS training cells only |
| `G3_Original_HVG2000_mouse.txt` | **G3**: the 2,000 genes of the original mouse-only model (959 of them in G1) |
| `mouse_human_orthologs_1to1.csv` | One-to-one mouse–human orthologue table (HGNC HCOP via `babelgene`, minimum support 3, best match); 12,284 pairs |
| `gene_universe_summary.txt` | Number of genes left after each filtering step |

Built by `R/shared/ML_allgenes_02_orthologs.R` (orthologues) and `python/01_build_matrices.py` (gene sets).
