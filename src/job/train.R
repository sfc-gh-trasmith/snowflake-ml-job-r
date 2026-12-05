#!/usr/bin/env Rscript
# R ML workload: trains a tidymodels random forest on data handed over by the Python entrypoint
# (Parquet in, Parquet + JSON + RDS out). Pure R; no Snowflake credentials needed here.
#
# Usage: Rscript train.R <input.parquet> <output_dir> <target_col> [trees]

suppressPackageStartupMessages({
  library(tidymodels)
  library(arrow)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
input_path <- args[1]
output_dir <- args[2]
target <- args[3]
trees <- if (length(args) >= 4) as.integer(args[4]) else 300L

set.seed(42)
df <- as.data.frame(read_parquet(input_path))
df[[target]] <- factor(df[[target]])
cat(sprintf("Loaded %d rows x %d cols; target=%s\n", nrow(df), ncol(df), target))

split <- initial_split(df, prop = 0.8, strata = all_of(target))
train <- training(split)
test <- testing(split)

# Fit on feature columns only (ID kept aside) so the model's inference signature is features-only
rec <- recipe(as.formula(paste(target, "~ .")), data = train |> select(-any_of("ID"))) |>
  step_normalize(all_numeric_predictors())

spec <- rand_forest(trees = trees, mtry = 3, min_n = 5) |>
  set_engine("ranger", importance = "impurity") |>
  set_mode("classification")

wf <- workflow() |> add_recipe(rec) |> add_model(spec)
fit_wf <- fit(wf, train |> select(-any_of("ID")))

pos <- levels(df[[target]])[2]
preds <- bind_cols(
  test |> select(any_of("ID"), all_of(target)),
  predict(fit_wf, test),
  predict(fit_wf, test, type = "prob") |> select(PROB = all_of(paste0(".pred_", pos)))
)

metrics <- list(
  accuracy = accuracy(preds, truth = !!sym(target), estimate = .pred_class)$.estimate,
  roc_auc = roc_auc(preds, truth = !!sym(target), PROB, event_level = "second")$.estimate,
  n_train = nrow(train),
  n_test = nrow(test),
  trees = trees,
  r_version = R.version.string
)
print(metrics)

dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
names(preds) <- toupper(gsub("^\\.pred_class$", "PREDICTED", names(preds)))
preds$PREDICTED <- as.character(preds$PREDICTED)
preds[[toupper(target)]] <- as.character(preds[[toupper(target)]])
write_parquet(preds, file.path(output_dir, "predictions.parquet"))
write_json(metrics, file.path(output_dir, "metrics.json"), auto_unbox = TRUE)
saveRDS(fit_wf, file.path(output_dir, "model.rds"))
cat("R training complete\n")
