"""Conventional surprisal regression on the 20 reading measures (2026-12-28) -> data/lme_spillover_scores.csv, data/lme_matched_input.csv.

For each of the 278 networks and each measure, a linear mixed-effects regression on single reading times (not averaged over readers):
    baseline  rt ~ len0 + frq0 + len1 + frq1 + len2 + frq2 + (1 | subject) + (1 | item)
    full      baseline + surp0 + surp1 + surp2
(word length, log frequency and surprisal of the current word and of the two preceding words), five-fold cross-validation over
items; the score is the held-out gain in log likelihood per reading time of the full model over the baseline (dll). Fitted in the
benchmark repository (scripts/tools/behavioral_lme_spillover.py; side tree $SCRATCH/review_checks/behavioral_lme).
Run: python analysis/build_lme_scores.py   (needs $SCRATCH and BENCHMARK_ROOT)
"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; ROOT = Path(os.environ["BENCHMARK_ROOT"])
fs = glob.glob(os.environ["SCRATCH"] + "/review_checks/behavioral_lme/scores/*_raw_*of10.csv")
d = pd.concat(pd.read_csv(f, dtype={"revision": str}) for f in fs).drop_duplicates(["dataset", "model_id"])
cfg = pd.read_csv(H / "data/model_to_config.csv").set_index("model_id").config
d = d[d.model_id.isin(cfg.index)]; d["config"] = d.model_id.map(cfg)
n = d.groupby("dataset").model_id.nunique(); print(n.to_dict()); assert (n == 278).all() and len(n) == 20 and d.dll.notna().all()
print("fits with warnings:", int((d.n_warn > 0).sum()), " singular:", int((d.n_singular > 0).sum()), " of", len(d),
      "| surprisal coefficient > 0 (lag 0, 1, 2): %.2f %.2f %.2f" % tuple((d[c] > 0).mean() for c in ("surp0", "surp1", "surp2")))
S = d.groupby(["dataset", "config"]).dll.mean().reset_index().rename(columns={"config": "model_id"})
B = pd.read_csv(H / "data/own_bench_seedmean.csv"); B = B[B.modality != "neural"]
S = S.merge(B[["dataset", "model_id", "score_norm", "memory", "data", "log_params", "family"]], on=["dataset", "model_id"]); assert len(S) == 113 * 20
S.to_csv(H / "data/lme_spillover_scores.csv", index=False)
print("Spearman correlation across the 113 models, conventional gain vs benchmark score, per measure:")
for u, g in S.groupby("dataset"):
    print(f"  {u:20s} rho={spearmanr(g.dll, g.score_norm).statistic:+.2f}   size: conventional {spearmanr(g.log_params, g.dll).statistic:+.2f}, benchmark {spearmanr(g.log_params, g.score_norm).statistic:+.2f}")
z = lambda v: (v - v.mean()) / v.std()
S["z"] = S.groupby("dataset").dll.transform(z); m = S.groupby("model_id").agg(z=("z", "median"), lp=("log_params", "first"))
b = B.pivot(index="model_id", columns="dataset", values="score_norm").median(axis=1)
print("median standardized conventional gain vs Behavioral Similarity: rho=%+.2f ; vs size: rho=%+.2f" % (spearmanr(m.z, b[m.index]).statistic, spearmanr(m.lp, m.z).statistic))
M = pd.read_csv(H / "data/matched_input.csv"); M = M[M.axis == "reading"].copy()
L = pd.read_csv(ROOT / "reports/suite/report/own_report/own_long.csv").drop_duplicates("model_key").set_index("model_key").model_id
sc = d.set_index(["dataset", "model_id"]).dll; M["score_benchmark"] = M.score
M["score"] = [sc.get((a, L[k]), np.nan) for a, k in zip(M.dataset, M.key)]; assert M.score.notna().all()
M.to_csv(H / "data/lme_matched_input.csv", index=False); print("minimal pairs:", M.key.nunique(), "networks x", M.dataset.nunique(), "measures")
