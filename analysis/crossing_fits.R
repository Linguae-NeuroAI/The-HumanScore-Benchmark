# Regression of Table 1 with the two model features exchanged (2026-12-28).
# Input: data/crossing_scores.csv (kind, dataset, feature, model_id, norm) and data/own_bench_seedmean.csv (model properties).
#   reading times, 20 measures, 113 models: surprisal (benchmark) and embeddings (exchanged)
#       score ~ memory * data + log10 params + (1 | dataset) + (1 | model)
#   neural data, nine datasets, 113 models: embeddings (benchmark) and surprisal (exchanged; build_crossing_scores.py), same formula
# Each fit on the normalized scores (as Table 1) and on scores standardized within dataset. Random terms with zero variance are dropped.
# Run from analysis/: Rscript crossing_fits.R -> data/crossing_coef.csv
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.conv.singular = "ignore")
x <- fread("data/crossing_scores.csv"); b <- unique(fread("data/own_bench_seedmean.csv")[, .(model_id, family, memory, data, log_params)])
x <- merge(x, b, by = "model_id"); out <- list()
for (k in c("reading", "neural")) for (f in c("surprisal", "embedding")) for (sc in c("raw", "z")) {
  d <- x[kind == k & feature == f & is.finite(norm)]
  d[, y := norm]; if (sc == "z") d[, y := (norm - mean(norm)) / sd(norm), by = dataset]
  rhs <- "memory * data + log_params"
  m <- suppressMessages(suppressWarnings(lmer(as.formula(paste("y ~", rhs, "+ (1 | dataset) + (1 | model_id)")), data = d, REML = TRUE, control = ctrl)))
  s <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(s, c("term", "beta", "se", "df", "t", "p")); s <- s[term != "(Intercept)"]
  s[, `:=`(kind = k, feature = f, scale = sc, n_models = uniqueN(d$model_id), n_datasets = uniqueN(d$dataset), n_rows = nrow(d), singular = isSingular(m))]
  out[[length(out) + 1]] <- s
}
r <- rbindlist(out); fwrite(r, "data/crossing_coef.csv"); options(width = 200)
# ---- minimal pairs with the features exchanged: the functions and fits of matched_fits.R (level by level) on
#      data/crossing_matched_input.csv (198 networks; 20 reading measures and 9 neural datasets; score = exchanged feature,
#      score_benchmark = feature of the benchmark), on the normalized scores and on scores standardized within dataset
src <- readLines("matched_fits.R"); eval(parse(text = src[seq_len(grep("^out <- list\\(\\)", src)[1] - 1)]))
mm <- prep(fread("data/crossing_matched_input.csv")); mm[, ms := paste(dataset, corpus, size, seed)]
mo <- list()
for (ax in c("reading", "brain")) for (f in c("exchanged", "benchmark")) for (sc in c("raw", "z")) {
  d <- mm[axis == ax]; d[, y := if (f == "exchanged") score else score_benchmark]; if (sc == "z") d[, y := (y - mean(y)) / sd(y), by = dataset]
  q <- levels_of(d, c("dataset", "dt", "arch", "key", "ms"), TRUE); q[, `:=`(axis = ax, feature = f, scale = sc)]; mo[[length(mo) + 1]] <- q
}
mr <- rbindlist(mo, fill = TRUE); fwrite(mr, "data/crossing_matched_coef.csv")
print(mr[level %in% c("fx_type", "fx_cls", "noisy", "ngram") & !grepl(":", term), .(axis, feature, scale, level, term, beta = round(beta, 4), se = round(se, 4), p = signif(p, 2), n_models, n_measures, singular)], nrows = 400)
print(r[, .(kind, feature, scale, term, beta = round(beta, 4), se = round(se, 4), p = signif(p, 2), n_models, n_datasets, n_rows, singular)], nrows = 200)
