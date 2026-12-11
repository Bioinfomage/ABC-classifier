# =============================================================================
# ML_allgenes_03_TMS_age_sex.R
# Export the TRUE age and sex of every TMS B cell from the Seurat object used to
# build the ML matrices (fixes the metadata bug in 01_build_matrices.py, which set
# all 10X_P* cells to "3m" and all cells to "F"). Metadata only - models unaffected.
#
# Output: D:/ABC_Project/ML_allgenes/resources/TMS_cell_age_sex.csv
#         columns: cell, library, age, sex
# =============================================================================
suppressPackageStartupMessages(library(Seurat))

tms_path <- "D:/ABC_Project/ML_allgenes/10b_Bcell_with_plasma.rds"   # same file as ML_allgenes_01_export.R
out_csv  <- "D:/ABC_Project/ML_allgenes/resources/TMS_cell_age_sex.csv"

if (!file.exists(tms_path)) stop("Edit tms_path - file not found: ", tms_path)
seu  <- readRDS(tms_path)
meta <- seu@meta.data
cat("Metadata columns:\n"); print(colnames(meta))

# ---- find the columns automatically (edit here if the guess is wrong) ----
pick <- function(patterns) {
  hit <- grep(paste(patterns, collapse = "|"), colnames(meta), ignore.case = TRUE, value = TRUE)
  if (length(hit) == 0) NA_character_ else hit[1]
}
age_col <- pick(c("^age$", "^age_", "age\\.", "^Age"))
sex_col <- pick(c("^sex$", "^sex_", "sex\\.", "gender"))
lib_col <- pick(c("^orig\\.ident$", "^library", "^channel", "^sample", "mouse\\.id"))
cat(sprintf("\nUsing  age = %s | sex = %s | library = %s\n", age_col, sex_col, lib_col))
if (is.na(age_col) || is.na(sex_col)) stop("Age/sex column not found - set age_col / sex_col by hand from the list above")

df <- data.frame(cell    = colnames(seu),
                 library = if (is.na(lib_col)) NA else as.character(meta[[lib_col]]),
                 age     = as.character(meta[[age_col]]),
                 sex     = as.character(meta[[sex_col]]),
                 stringsAsFactors = FALSE)

cat("\nCells per age x sex:\n");      print(table(df$age, df$sex, useNA = "ifany"))
if (!is.na(lib_col)) {
  cat("\nLibrary -> age / sex (each library should map to ONE age and ONE sex):\n")
  tab <- as.data.frame(table(library = df$library, age = df$age, sex = df$sex))
  print(tab[tab$Freq > 0, ], row.names = FALSE)
}

dir.create(dirname(out_csv), showWarnings = FALSE, recursive = TRUE)
write.csv(df, out_csv, row.names = FALSE)
cat("\nWrote", nrow(df), "cells to", out_csv, "\n")
