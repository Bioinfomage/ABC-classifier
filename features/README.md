# Feature (gene) sets

- `G1_Orthologue_all_mouse.txt` — 8,754 genes (primary); `G1_Orthologue_all_human.txt` — same genes, human symbols, same order
- `G2_Orthologue_HVG2000_mouse.txt` — 2,000 HVGs within G1 (TMS training cells only)
- `G3_Original_HVG2000_mouse.txt` — original 2,000-gene model features (mouse only)
- `mouse_human_orthologs_1to1.csv` — one-to-one orthologue table (HGNC HCOP via `babelgene`, min. support 3)
- `gene_universe_summary.txt` — counts at each filtering step

Copy the orthologue table and summary from `ML_allgenes/resources/` into this folder before committing.
