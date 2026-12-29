# Table 1 and the minimal pairs on the behavioral track with a conventional surprisal regression in place of the RDM regression
# (2026-12-28). Input: data/lme_spillover_scores.csv, data/lme_matched_input.csv (build_lme_scores.py). The conventional gain has no
# split-half reference, so scores are standardized within measure (the benchmark scores are refitted the same way for comparison).
# Run from analysis/: Rscript lme_spillover_fits.R -> data/lme_spillover_coef.csv, data/lme_matched_coef.csv
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.conv.singular = "ignore")
x <- fread("data/lme_spillover_scores.csv"); out <- list()
for (f in c("conventional", "benchmark")) {
  d <- copy(x); d[, y := if (f == "conventional") dll else score_norm]; d[, y := (y - mean(y)) / sd(y), by = dataset]
  m <- suppressMessages(suppressWarnings(lmer(y ~ memory * data + log_params + (1 | dataset) + (1 | model_id), data = d, REML = TRUE, control = ctrl)))
  s <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(s, c("term", "beta", "se", "df", "t", "p")); s <- s[term != "(Intercept)"]
  s[, `:=`(score = f, n_models = uniqueN(d$model_id), n_measures = uniqueN(d$dataset), singular = isSingular(m))]; out[[f]] <- s
}
r <- rbindlist(out); fwrite(r, "data/lme_spillover_coef.csv"); options(width = 200)
src <- readLines("matched_fits.R"); eval(parse(text = src[seq_len(grep("^out <- list\\(\\)", src)[1] - 1)]))
mm <- prep(fread("data/lme_matched_input.csv")); mm[, ms := paste(dataset, corpus, size, seed)]; mo <- list()
for (f in c("conventional", "benchmark")) {
  d <- copy(mm); d[, y := if (f == "conventional") score else score_benchmark]; d[, y := (y - mean(y)) / sd(y), by = dataset]
  q <- levels_of(d, c("dataset", "dt", "arch", "key", "ms"), TRUE); q[, score := f]; mo[[f]] <- q
}
mr <- rbindlist(mo, fill = TRUE); fwrite(mr, "data/lme_matched_coef.csv")
print(mr[level %in% c("fx_type", "fx_cls", "noisy", "ngram") & !grepl(":", term), .(score, level, term, beta = round(beta, 3), se = round(se, 3), p = signif(p, 2), n_models, n_measures, singular)], nrows = 200)
print(r[, .(score, term, beta = round(beta, 3), se = round(se, 3), p = signif(p, 2), n_models, n_measures, singular)])
