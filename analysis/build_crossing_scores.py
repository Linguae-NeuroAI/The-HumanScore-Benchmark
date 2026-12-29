"""Scores with the two model features exchanged (2026-12-28) -> data/crossing_scores.csv and data/crossing_matched_input.csv.

Neural data from surprisal, all 278 networks on the nine neural datasets: model RDM = |s_i - s_j|, with the items, folds, controls and
split-half reference of the embedding score of the same dataset. Podcast, MEG-MASC, Broderick, Pereira, Tuckute and the two N400
studies were scored on 2026-12-28 from the current surprisal caches (benchmark repo, scripts/tools/neural_surprisal_scores.py, side
tree $SCRATCH/review_checks/neural_surprisal); Le Petit Prince and Natural Stories fMRI are the surprisal rows of the results tree.
Normalization as for the embedding scores (scripts/analysis/matched_scale_checkpoints.py): score / split-half reference; Pereira:
pair-weighted mean of the two sentence sets; Tuckute: median over the language regions with a positive reference.
Reading times from embeddings, all 278 networks on the 20 reading measures: model RDM = correlation distance between whole-network
embeddings (as on the neural track), with the items, folds, controls (length, frequency) and split-half reference of the surprisal
score of the same measure. Scored on 2026-12-28 (side tree $SCRATCH/review_checks/scores: behavioral_emb_half for eight corpora,
embeddings extracted with a sliding-window step of half the window; behavioral_emb for Provo, whose passages fit in one window).
Needs the benchmark repository and its results tree:  BENCHMARK_ROOT=<benchmark> python analysis/build_crossing_scores.py
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; ROOT = Path(os.environ["BENCHMARK_ROOT"])
RES = Path(os.environ.get("NEUROAI_RESULTS", Path(os.environ["SCRATCH"]) / "results")) / "rsa"
SIDE = Path(os.environ["SCRATCH"]) / "review_checks/neural_surprisal/scores_merged"
rd = lambda f: pd.read_csv(f, dtype={"revision": str})
out = {}
for ds, cf in (("podcast", "ceiling_lang.csv"), ("megmasc", "ceiling.csv"), ("broderick", "ceiling.csv")):
    s = rd(SIDE / f"{ds}.csv"); c = float(pd.read_csv(RES / "wholenet/wholebrain" / ds / cf).dll_ceiling.iloc[0])
    out[ds] = s.set_index("model_id").delta_ll_per_obs / c
p = rd(SIDE / "pereira.csv"); c = pd.read_csv(RES / "wholenet/wholebrain/pereira/ceiling_lang.csv").set_index("passage_set").dll_ceiling
p["n"] = p.delta_ll_per_obs / p.passage_set.map(c); p["w"] = p.n_pairs.astype(float)
out["pereira"] = p.groupby("model_id").apply(lambda g: float((g.n * g.w).sum() / g.w.sum()))
t = rd(SIDE / "tuckute.csv"); t = t[(t.subject == "GROUP") & (t.atlas == "lang")]
c = pd.read_csv(RES / "regression/rdm_ceiling_units/ceilings_tuckute.csv"); c = c[(c.atlas == "lang") & (c.dll_ceiling > 0)].set_index("roi").dll_ceiling
t = t[t.roi.isin(c.index)]; t["n"] = t.delta_ll_per_obs / t.roi.map(c); out["tuckute"] = t.groupby("model_id").n.median()
print("Tuckute language regions with a positive reference:", len(c))
for k in ("f2007", "h2019"):
    s = rd(SIDE / f"{k}.csv"); s = s[s.subject == "GROUP"]; c = float(pd.read_csv(RES / f"regression/rdm_ceiling_units/ceilings_{k}.csv").dll_ceiling.iloc[0])
    out[f"szewczyk_{k}"] = s.set_index("model_id").delta_ll_per_obs / c
for ds, sf, cf in (("lpp", "lpp/scores_lag5_xrun_md0.1_merged.csv", "lpp/ceiling_lag5_xrun_md0.1_merged.csv"),
                   ("ns_fmri", "ns_fmri/scores_lag5_xstory.csv", "ns_fmri/ceiling_lag5_xstory.csv")):
    s = rd(RES / sf); s = s[(s.network == "lang") & (s.representation == "surprisal")].drop_duplicates("model_id")
    c = float(pd.read_csv(RES / cf).set_index("network").loc["lang"].dll_ceiling); out[ds] = s.set_index("model_id").delta_ll_per_obs / c
N = pd.concat(out, names=["dataset", "model_id"]).rename("norm").reset_index()
cfg = pd.read_csv(H / "data/model_to_config.csv").set_index("model_id").config
N = N[N.model_id.isin(cfg.index)]; N["config"] = N.model_id.map(cfg)
print(N.groupby("dataset").model_id.nunique().to_dict()); assert (N.groupby("dataset").model_id.nunique() == 278).all() and N.norm.notna().all()
# ---- model level (seed means, 113 models)
S = N.groupby(["dataset", "config"]).norm.mean().reset_index().rename(columns={"config": "model_id"}); S.insert(0, "kind", "neural"); S.insert(2, "feature", "surprisal")
B = pd.read_csv(H / "data/own_bench_seedmean.csv"); BN = {"podcast_ieeg": "podcast", "pereira_fmri": "pereira", "tuckute_fmri": "tuckute", "lpp_fmri": "lpp"}
E = B[B.modality == "neural"][["dataset", "model_id", "score_norm"]].rename(columns={"score_norm": "norm"}); E["dataset"] = E.dataset.replace(BN)
E.insert(0, "kind", "neural"); E.insert(2, "feature", "embedding")
# ---- reading times from embeddings (network level, then seed means)
import glob
RV = Path(os.environ["SCRATCH"]) / "review_checks/scores"
UNIT = {("naturalstories", "SPR"): "naturalstories_spr", ("brown_spr", "SPR"): "brown_spr", ("ucl_reading", "SPR"): "ucl_reading",
        ("provo", "FP"): "provo", ("provo", "GP"): "provo_gp", ("provo", "SP"): "provo_sp", ("meco", "FP"): "meco", ("meco", "GP"): "meco_gp",
        ("meco", "SP"): "meco_sp", ("geco", "FP"): "geco", ("geco", "GP"): "geco_gp", ("dundee", "FP"): "dundee_fp", ("dundee", "GP"): "dundee_gp",
        ("dundee", "TT"): "dundee_tt", ("onestop", "FP"): "onestop_fp", ("onestop", "GP"): "onestop_gp", ("onestop", "SP"): "onestop_sp",
        ("zuco_reading", "NR"): "zuco_reading", ("zuco_reading", "SR"): "zuco_reading_sr", ("zuco_reading", "TSR"): "zuco_reading_tsr"}
fs = glob.glob(str(RV / "behavioral_emb_half/*/embedding/*/*/*/rdm_regression_*.csv")) + glob.glob(str(RV / "behavioral_emb/provo/embedding/*/*/*/rdm_regression_*.csv"))
R = pd.concat(rd(f) for f in fs); R = R[(R.confounds == "len_freq") & (R.layer == -2) & R.model_id.isin(cfg.index)].copy()
R["dataset"] = [UNIT[(a, b)] for a, b in zip(R.dataset, R.measure)]; R["config"] = R.model_id.map(cfg)
ceil = B[B.modality != "neural"].drop_duplicates("dataset").set_index("dataset").ceiling; R["norm"] = R.delta_ll_per_obs / R.dataset.map(ceil)
assert len(R) == 278 * 20 and not R.duplicated(["dataset", "model_id"]).any() and R.norm.notna().all()
RE = R.groupby(["dataset", "config"]).norm.mean().reset_index().rename(columns={"config": "model_id"}); RE.insert(0, "kind", "reading"); RE.insert(2, "feature", "embedding")
RS = B[B.modality != "neural"][["dataset", "model_id", "score_norm"]].rename(columns={"score_norm": "norm"}); RS.insert(0, "kind", "reading"); RS.insert(2, "feature", "surprisal")
cols = ["kind", "dataset", "feature", "model_id", "norm"]; X = pd.concat([RS[cols], RE[cols], S[cols], E[cols]], ignore_index=True)
X.to_csv(H / "data/crossing_scores.csv", index=False); print(X.groupby(["kind", "feature"]).agg(models=("model_id", "nunique"), datasets=("dataset", "nunique")))
# ---- network level, for the minimal pairs: the brain rows of data/matched_input.csv with the surprisal score in place of the embedding score
#      (reading rows: the embedding score in place of the surprisal score; the column score_benchmark then holds the benchmark score)
M = pd.read_csv(H / "data/matched_input.csv")
L = pd.read_csv(ROOT / "reports/suite/report/own_report/own_long.csv").drop_duplicates("model_key").set_index("model_key").model_id
M["model_id"] = M.key.map(L); assert M.model_id.notna().all()
sc = pd.concat([N.assign(dataset=N.dataset.replace({v: k for k, v in BN.items()})), R]).set_index(["dataset", "model_id"]).norm
M["score_benchmark"] = M.score; M["score"] = [sc.get((d, m), np.nan) for d, m in zip(M.dataset, M.model_id)]
assert M.score.notna().all(), M[M.score.isna()].dataset.value_counts()
M.drop(columns="model_id").to_csv(H / "data/crossing_matched_input.csv", index=False)   # local paths stay out of the saved tables
print("minimal pairs:", M.groupby("axis").agg(networks=("key", "nunique"), datasets=("dataset", "nunique")).to_dict("index"))
