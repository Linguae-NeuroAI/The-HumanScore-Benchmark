# Direct test of whether an effect differs between the demanding and the undemanding word class (2026-12-28, supervisor TODO:
# "the BabyLM effect is +.078 on rare words and +.031 on frequent words; can the difference be tested directly?").
# For every network and measure, d = score on any-hard (any-rare) pairs - score on easy-easy (frequent-frequent) pairs; the
# regression of matched_fits.R (level fx_type: type * corpus + log10 size, soft constraints and their standard twins; same random
# intercepts, never dropped, as for the word classes) is then fitted on d. Each coefficient is the difference between the
# coefficients of the two per-class fits of data/matched_coef.csv, with its own standard error.
# Run from paperwriting/: Rscript class_diff_fits.R -> data/class_diff_coef.csv
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.rankX = "silent.drop.cols", check.conv.singular = "ignore")
SOFT <- c("alibi", "forgetting", "stickbreaking"); out <- list()
for (an in c("dlt", "freq")) {
  b <- fread(sprintf("data/bins/%s/own_fit_input.csv", an))[n_class >= 250 & is.finite(score)]
  w <- dcast(b, key + dataset + ptype + type + corpus + size + seed + arch + log_size ~ axis, value.var = "score")
  setnames(w, c("any-hard", "easy-easy"), c("hard", "easy")); w <- w[is.finite(hard) & is.finite(easy)]
  w[, `:=`(y = hard - easy, ty = relevel(factor(ptype), ref = "vanilla"), co = relevel(factor(corpus), ref = "pile"), cell = paste(corpus, size),
           dt = paste(dataset, ptype), ms = paste(dataset, corpus, size, seed))]
  s <- w[ptype %in% c("vanilla", SOFT)]; s <- s[cell %in% unique(s[ptype %in% SOFT, cell])]; s[, ty := droplevels(ty)]
  m <- suppressMessages(suppressWarnings(lmer(y ~ ty * co + log_size + (1 | dataset) + (1 | dt) + (1 | arch) + (1 | key) + (1 | ms), data = s, REML = TRUE, control = ctrl)))
  cf <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(cf, c("term", "beta", "se", "df", "t", "p"))
  cf <- cf[term != "(Intercept)"]; cf[, term := sub("^ty", "", term)]; cf[, term := gsub("(^|:)co", "\\1data:", term)]
  cf[, `:=`(analysis = an, n_models = uniqueN(s$key), n_measures = uniqueN(s$dataset), n_rows = nrow(s), singular = isSingular(m),
            lo = beta - qt(.975, df) * se, hi = beta + qt(.975, df) * se)]
  out[[an]] <- cf
}
r <- rbindlist(out); fwrite(r, "data/class_diff_coef.csv"); options(width = 200)
print(r[, .(analysis, term, beta = round(beta, 4), se = round(se, 4), df = round(df, 1), lo = round(lo, 3), hi = round(hi, 3), p = signif(p, 3), n_models, n_measures, n_rows, singular)])
