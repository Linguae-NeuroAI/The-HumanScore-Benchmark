"""Real example values for panel C of Figure 1 (2026-12-28) -> data/fig1_example.json, read by make_fig1.py.

Model: GPT-2 (openai-community/gpt2). Behavioral row: four consecutive words of Natural Stories (story 1, "a thousand spinning
jennies"): the model's surprisal and the mean self-paced reading time over participants, and their absolute differences.
Neural row: four consecutive words of the Podcast story ("monkey in the middle"): the whole-network embedding (every layer but
layer 0, features z-scored over all words) and the ECoG pattern of the benchmark (language electrodes x samples from 0 to 600 ms,
z-scored within participant, participants concatenated), and 1 - Pearson correlation between words, computed on the full patterns.
The strips of the figure show 14 features taken at regular intervals from each pattern.

Needs the benchmark repository and its results tree:  BENCHMARK_ROOT=<benchmark> python analysis/make_fig1_data.py
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent
ROOT = Path(os.environ["BENCHMARK_ROOT"]); sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
RES = Path(os.environ.get("NEUROAI_RESULTS", Path(os.environ["SCRATCH"]) / "results"))
MODEL = "openai-community/gpt2"; NSTRIP = 14
out = {"model": MODEL}

# ---- behavioral row: Natural Stories
P = RES / "surprisal/naturalstories/per_word/gpt2/openai-community_gpt2"
w = pd.read_parquet(P / "ns_lme_word_base_main.parquet"); w["S"] = np.load(P / "ns_lme_surprisal_main.npy")[:, 0]
t = pd.read_parquet(P / "ns_lme_trials_base_main.parquet", columns=["story_id", "zone", "rt", "word_x"])
g = t.groupby(["story_id", "zone"]).agg(rt=("rt", "mean"), n=("rt", "size"), word=("word_x", "first")).reset_index()
d = w.merge(g, on=["story_id", "zone"]); d = d[(d.story_id == 1) & d.zone.between(41, 44)].sort_values("zone")
assert list(d.word) == ["a", "thousand", "spinning", "jennies"], list(d.word)
S, RT = d.S.to_numpy(float), d.rt.to_numpy(float)
out["behavior"] = dict(dataset="Natural Stories, self-paced reading", words=list(d.word), surprisal=S.tolist(), rt_ms=RT.tolist(),
                       n_participants=d.n.astype(int).tolist(), model_rdm=np.abs(S[:, None] - S[None]).tolist(),
                       human_rdm=np.abs(RT[:, None] - RT[None]).tolist())

# ---- neural row: Podcast ECoG
from scripts.analysis import rdm_wholebrain as W
W.DS = "podcast"; W.CHANNELS = "language"
words, wlen, freq, subs = W.load_patterns("0:0.6")
Y = np.concatenate([x for s, x in sorted(subs.items())], axis=1)
tr = pd.read_csv(ROOT / "data/podcast/stimuli/podcast_transcript.csv")
idx = [2, 3, 4, 5]; lab = [str(tr.word.iloc[i]).strip(".,").lower() for i in idx]
assert lab == ["monkey", "in", "the", "middle"], lab
pos = {int(v): i for i, v in enumerate(words)}; rows = [pos[i] for i in idx]
z = np.load(RES / "embeddings/podcast/openai-community_gpt2__main__en__sec00__fulltext_ml1024__sdelta64__all.npz")["features"]
X = np.concatenate([z[np.asarray(words), l, :] for l in range(1, z.shape[1])], axis=1).astype(np.float64)
X = (X - X.mean(0)) / X.std(0)
def rdm(M):
    return (1 - np.corrcoef(M)).tolist()
def strip(M):
    return M[:, np.linspace(0, M.shape[1] - 1, NSTRIP).round().astype(int)].tolist()
out["neural"] = dict(dataset="Podcast, electrocorticography", words=lab, n_model_features=int(X.shape[1]), n_human_features=int(Y.shape[1]),
                     model_strip=strip(X[rows]), human_strip=strip(Y[rows]), model_rdm=rdm(X[rows]), human_rdm=rdm(Y[rows]))
# consistency with the benchmark's stored human RDM (upper triangle, row-major)
D = np.load(RES / "rsa/wholenet/wholebrain/podcast/brain_rdm_lang.npy"); n = len(words)
def entry(i, j):
    i, j = sorted((i, j)); return float(D[i * n - i * (i + 1) // 2 + (j - i - 1)])
chk = max(abs(entry(rows[a], rows[b]) - out["neural"]["human_rdm"][a][b]) for a in range(4) for b in range(a + 1, 4))
print("max |stored RDM - recomputed| over the six pairs:", chk); assert chk < 1e-4
(H / "data/fig1_example.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if "strip" not in a}) for k, v in out.items()}, indent=1))
