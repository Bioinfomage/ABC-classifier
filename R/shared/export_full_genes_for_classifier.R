# =============================================================================
# export_full_genes_for_classifier.R
# Export B cells with ALL genes (raw counts) + metadata from a Seurat object, so they can be
# scored by the ABC classifier (python/abc_predict_adapt.py). Writes a small folder that
# python/make_h5ad.py turns into one .h5ad file.
#
# Edit the two paths below, then run the whole script (Ctrl+Shift+Enter).
# =============================================================================
suppressPackageStartupMessages({ library(Seurat); library(Matrix) })

in_file <- "D:/ABC_Project/GSE233321_ABC/GSE233321_0826/workspace_checkpoints/stage4_clustered_all5cohorts.RData"
                                          # the checkpoint to export (set "" to search in_dir instead)
in_dir  <- "D:/ABC_Project/GSE233321_ABC/GSE233321_0826/workspace_checkpoints"   # searched only if in_file is ""
out_dir <- "D:/ABC_Project/GSE233321_ABC/full_genes_export"
label_col <- "Final_annotations"          # the column holding B_ABC etc.

# ---- 1. find the checkpoint that contains an annotated Seurat object ----
files <- if (nzchar(in_file)) in_file else
  list.files(in_dir, pattern = "\\.(RData|rda|rds)$", full.names = TRUE, ignore.case = TRUE)
cat("Checkpoint files found:\n"); print(basename(files))
pick <- NULL
for (f in rev(files)) {                    # newest-named files last in the list -> try them first
  env <- new.env()
  objs <- tryCatch({
    if (grepl("\\.rds$", f, ignore.case = TRUE)) { assign("obj", readRDS(f), envir = env); "obj" }
    else load(f, envir = env)
  }, error = function(e) character(0))
  for (o in objs) {
    x <- get(o, envir = env)
    if (inherits(x, "Seurat") && label_col %in% colnames(x@meta.data)) { pick <- x; cat("\nUsing object '", o, "' from ", basename(f), "\n", sep = ""); break }
  }
  if (!is.null(pick)) break
  rm(env); gc()
}
if (is.null(pick)) stop("No Seurat object with column '", label_col, "' found in ", in_dir,
                        " - set in_dir to the folder with your annotated object")

# ---- 2. raw counts, all genes ----
if (inherits(pick[[DefaultAssay(pick)]], "Assay5")) pick <- JoinLayers(pick)   # Seurat v5 assays only
cnt <- tryCatch(LayerData(pick, assay = DefaultAssay(pick), layer = "counts"),          # works for v4 and v5
                error = function(e) GetAssayData(pick, assay = DefaultAssay(pick), slot = "counts"))
cat(sprintf("Cells: %s | genes: %s\n", format(ncol(cnt), big.mark = ","), format(nrow(cnt), big.mark = ",")))
if (nrow(cnt) < 10000) warning("Fewer than 10,000 genes - this may still be a variable-gene subset.")
print(table(pick@meta.data[[label_col]]))

# ---- 3. write files ----
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
writeMM(t(cnt), file.path(out_dir, "counts_cells_x_genes.mtx"))          # cells x genes
writeLines(rownames(cnt), file.path(out_dir, "genes.txt"))
meta_cols <- intersect(c("sample_id", "Study", label_col, "Age_in_yrs", "Age_groups", "Sex"), colnames(pick@meta.data))
meta <- data.frame(cell = colnames(cnt), pick@meta.data[, meta_cols, drop = FALSE], check.names = FALSE)
write.csv(meta, file.path(out_dir, "obs.csv"), row.names = FALSE)
cat("\nWrote", out_dir, "\nNext: python python/make_h5ad.py", out_dir, "\n")
