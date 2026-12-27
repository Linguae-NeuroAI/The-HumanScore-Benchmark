"""Single-column versions of Figure 2 (Pareto front) and Figure 4 (model size), and the
two-dataset Pareto front for the appendix. Same data and conventions as make_figs.py
(data/own_bench_seedmean.csv; track score = median normalized score over datasets).

Run:  python analysis/make_main_figs.py
Writes figures/fig_pareto_a.pdf, figures/fig_pareto_b.pdf, figures/fig_scaling_col.pdf
"""
import re
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import linregress, spearmanr

H = Path(__file__).resolve().parent
# group -> (name used in the text, colour, marker); colours as in Figure 1B
GROUPS = {"LLM": ("Standard", "#2F6FD0", "o"), "Memory-Constrained": ("Memory-constrained", "#C8452F", "s"),
          "BabyLM": ("Data-constrained", "#3E9B4F", "^"), "Constrained-BabyLM": ("Memory- and data-constrained", "#7B55C7", "D")}
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]


def load():
    B = pd.read_csv(H / "data/own_bench_seedmean.csv")
    B["axis"] = B.modality.map({"behavioral": "reading", "neural": "brain"})
    # Ministral-3 on LPP excluded, as in make_figs.py (embeddings extracted without the language-model weights)
    B = B[~((B.dataset == "lpp_fmri") & B.model_id.str.startswith("mistralai/Ministral-3"))]
    C = B.groupby(["model_id", "axis"]).score_norm.median().unstack("axis")
    meta = B.drop_duplicates("model_id").set_index("model_id")[["group", "n_params"]]
    C = C.join(meta)
    C["lp"] = np.log10(C.n_params)
    # a median over 8 datasets is not comparable with one over 9: Ministral-3 has no Neural Similarity
    C.loc[C.index.str.startswith("mistralai/Ministral-3"), "brain"] = np.nan
    return B, C, meta


def short(m):
    """Short model name; networks trained for this study end with a dagger."""
    s = m.rstrip("/").split("/")[-1]
    if re.fullmatch(r"[a-z0-9]+:[a-z]+:\d+M", m):
        st, t, z = m.split(":")
        name = {"vanilla": "Standard", "alibi": "ALiBi", "forget": "Forgetting", "stickbreaking": "StickBreaking",
                "noisy": "Noisy", "ngram": "Window"}[t]
        return f"{name}-{z}" + ("-BabyLM" if st.startswith("b") else "") + "\u2020"
    for a, b in (("babylm-baseline-", "BabyLM-"), ("-longcrawl64-48b", ""), ("-deduped", ""), ("-hf", ""), ("-pile", ""),
                 ("gpt-bert", "GPTBERT"), ("rwkv-4-", "RWKV4-"), ("_", "-")):
        s = s.replace(a, b)
    return s


def front(x, y):
    o = np.argsort(-x.to_numpy()); best = -np.inf; keep = []
    for k in o:
        if y.iloc[k] > best:
            keep.append(k); best = y.iloc[k]
    return keep


def place_labels(ax, F, fs):
    """Label the Pareto-front points; each label takes the first offset whose box clears those already placed."""
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer()
    offs = [(7, 5, "left"), (7, -7, "left"), (14, 12, "left"), (14, -14, "left"), (22, 3, "left"), (26, 16, "left"),
            (30, -6, "left"), (34, 24, "left"), (40, 8, "left"), (44, -16, "left"), (48, 30, "left"), (56, 16, "left"),
            (-7, 5, "right"), (-7, -9, "right"), (-12, -20, "right"), (60, 38, "left"), (70, 24, "left")]
    taken = []; box = ax.get_window_extent(rend)
    for mid, r in F.iterrows():
        for dx, dy, ha in offs:
            t = ax.annotate(short(mid), (r.x, r.y), xytext=(dx, dy), textcoords="offset points", fontsize=fs, ha=ha, va="center",
                            zorder=6, path_effects=HALO, arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555", shrinkA=0, shrinkB=3))
            t.update_positions(rend)
            bb = matplotlib.text.Text.get_window_extent(t, rend).expanded(1.03, 1.15)      # the text alone, without its leader
            if box.contains(bb.x0, bb.y0) and box.contains(bb.x1, bb.y1) and not any(bb.overlaps(o) for o in taken):
                taken.append(bb); break
            t.remove()
        else:
            t = ax.annotate(short(mid), (r.x, r.y), xytext=offs[0][:2], textcoords="offset points", fontsize=fs, ha="left", va="center",
                            zorder=6, path_effects=HALO)
            t.update_positions(rend); taken.append(matplotlib.text.Text.get_window_extent(t, rend))


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "legend.frameon": False})


def pareto(which="all"):
    """which='all': track scores over all datasets (Figure 2). which='two': Natural Stories SPR and Le Petit Prince fMRI (appendix)."""
    B, C, meta = load(); style()
    if which == "all":
        P = C.dropna(subset=["reading", "brain"]).rename(columns={"brain": "x", "reading": "y"})
        xl, yl = "Neural Similarity", "Behavioral Similarity"
    else:
        W = B[B.dataset.isin(["lpp_fmri", "naturalstories_spr"])].pivot_table(index="model_id", columns="dataset", values="score_norm")
        P = W.dropna().rename(columns={"lpp_fmri": "x", "naturalstories_spr": "y"}).join(meta)
        xl, yl = "Normalized score, Le Petit Prince fMRI", "Normalized score, Natural Stories SPR"
    fig, ax = plt.subplots(figsize=(3.4, 3.75), layout="constrained")
    sz = 9 + 20 * (np.log10(P.n_params) - 7).clip(lower=0)
    for g, (name, col, mk) in GROUPS.items():
        m = P.group == g
        ax.scatter(P.x[m], P.y[m], s=sz[m], color=col, marker=mk, alpha=.65, lw=.3, edgecolors="white")
    F = P.iloc[front(P.x, P.y)].sort_values("x")
    ax.plot(F.x, F.y, color="#222222", lw=1.0, zorder=3)
    ax.scatter(F.x, F.y, s=30, facecolors="none", edgecolors="#111111", lw=1.0, zorder=4)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_ylim(top=P.y.max() + 0.16 * (P.y.max() - P.y.min())); ax.set_xlim(right=P.x.max() * 1.25)
    h1 = [Line2D([], [], marker=mk, ls="", color=c, label=n, ms=4.5) for n, c, mk in GROUPS.values()]
    h2 = [Line2D([], [], marker="o", ls="", color="#aaaaaa", label=l, ms=np.sqrt(9 + 20 * (e - 7))) for e, l in ((8, "100M"), (9, "1B"), (10, "10B"))]
    fig.legend(handles=h1 + h2, fontsize=7, loc="outside lower center", ncols=2, columnspacing=1.0, handletextpad=.3, labelspacing=.3)
    fig.canvas.draw(); place_labels(ax, F, 6.5)
    info = dict(n=len(P), rho=float(spearmanr(P.x, P.y).statistic), front=[short(m) for m in F.index],
                groups=P.group.value_counts().to_dict())
    return fig, info


def scaling():
    B, C, meta = load(); style()
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.15), layout="constrained")
    info = {}
    for ax, a, lab, let in zip(axes, ("reading", "brain"), ("Behavioral Similarity", "Neural Similarity"), "AB"):
        q = C.dropna(subset=[a])
        for g, (name, col, mk) in GROUPS.items():
            s = q[q.group == g]
            ax.scatter(s.n_params, s[a], s=9, color=col, marker=mk, alpha=.75, lw=0)
        r = linregress(q.lp, q[a]); xs = np.array([q.lp.min(), q.lp.max()])
        ax.plot(10 ** xs, r.intercept + r.slope * xs, color="k", lw=0.9)
        rho = spearmanr(q.lp, q[a]).statistic
        ax.set_xscale("log"); ax.set_xticks([1e7, 1e8, 1e9, 1e10]); ax.set_xlabel("Parameters"); ax.set_title(lab, fontsize=8)
        ax.text(.96 if a == "reading" else .04, .93, f"$\\rho$ = {rho:+.2f}", transform=ax.transAxes, fontsize=7,
                ha="right" if a == "reading" else "left", va="top")
        ax.text(-0.02, 1.06, let, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
        ax.margins(0.05)
        info[a] = dict(n=len(q), rho=float(rho))
    h = [Line2D([], [], marker=mk, ls="", color=c, label=n, ms=4) for n, c, mk in GROUPS.values()]
    fig.legend(handles=h, fontsize=7, loc="outside lower center", ncols=2, columnspacing=1.0, handletextpad=.3, labelspacing=.3)
    return fig, info


if __name__ == "__main__":
    out = H.parent / "figures"
    for name, (fig, info) in {"fig_pareto_a.pdf": pareto("all"), "fig_pareto_b.pdf": pareto("two"), "fig_scaling_col.pdf": scaling()}.items():
        fig.savefig(out / name); plt.close(fig); print(name, info)
