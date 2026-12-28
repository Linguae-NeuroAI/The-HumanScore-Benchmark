"""Cosine versus correlation distance for the whole-network embedding RDM (2026-12-28, supervisor TODO), on the Tuckute sentences
(988 items; the smallest embedding cache). For each benchmark model: every layer but layer 0, each feature z-scored across items,
layers concatenated (via Gram matrices); Pearson and Spearman correlation between the two RDMs (upper triangles)."""
import os, re, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
E = Path(os.environ["SCRATCH"]) / "results/embeddings/tuckute"
B = pd.read_csv(Path(os.environ["BENCHMARK_ROOT"]) / "reports/suite/report/own_report/own_bench_all.csv")   # benchmark repository
ids = B.drop_duplicates("model_id")[["model_id", "family", "n_params", "revision"]]
rows = []
for r in ids.itertuples():
    cand = [E / r.model_id.replace("/", "_"), E / r.model_id.strip("/").replace("/", "_")]
    hits = [f for c in cand for f in glob.glob(str(c / "*" / "embeddings.npz"))]
    if len(hits) > 1:   # several revisions cached (training checkpoints): the benchmark revision
        rev = str(r.revision).replace("/", "_"); hits = [h for h in hits if h.split("/")[-2] in (rev, rev.replace("_", "-"), "main")][:1]
    if len(hits) != 1:
        print("SKIP", r.model_id, len(hits), flush=True)
        continue
    z = np.load(hits[0]); k = "embeddings" if "embeddings" in z.files else z.files[0]; X = z[k]
    if X.ndim != 3: continue
    n = X.shape[0]; G = np.zeros((n, n)); s = np.zeros(n); D = 0
    for l in range(1, X.shape[1]):
        x = X[:, l, :].astype(np.float64); sd = x.std(0); keep = sd > 0
        x = (x[:, keep] - x[:, keep].mean(0)) / sd[keep]
        G += x @ x.T; s += x.sum(1); D += x.shape[1]
    iu = np.triu_indices(n, 1)
    d = np.sqrt(np.diag(G)); cos = 1 - (G / np.outer(d, d))[iu]
    Gc = G - np.outer(s, s) / D; dc = np.sqrt(np.diag(Gc)); cor = 1 - (Gc / np.outer(dc, dc))[iu]
    rows.append(dict(model_id=re.sub(r"^/.*?/attnc/", "attnc/", r.model_id),   # local paths stay out of the saved table
                      family=r.family, n_params=r.n_params, n_features=D, pearson=np.corrcoef(cos, cor)[0, 1],
                     spearman=spearmanr(cos, cor).statistic, max_abs_diff=np.abs(cos - cor).max()))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(Path(__file__).resolve().parent / "data/cosine_check.csv", index=False)
print(len(R), "models"); print(R[["pearson", "spearman", "max_abs_diff"]].describe().to_string())
