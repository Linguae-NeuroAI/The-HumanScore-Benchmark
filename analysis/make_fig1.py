"""Figure 1 (overview schematic). Hand-drawn with matplotlib; only panel D reads data.

Run:  python analysis/make_fig1.py          -> figures/fig_overview.png
The bars, patterns and matrices of panel C are a real example (GPT-2; four words of Natural Stories and four words of the
Podcast story), read from data/fig1_example.json, which make_fig1_data.py writes from the results tree. The dots of panel D are the 113 models of the
benchmark, coloured by group (median normalized score per track, analysis/data/own_bench_seedmean.csv, as in Figure 2).
Group names and counts are those of the manuscript text (Section 3).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

H = Path(__file__).resolve().parent
# Colours: four model groups (as in Figures 2-4), plus one colour for each side of panel C.
G = {"std": "#2F6FD0", "mem": "#C8452F", "dat": "#3E9B4F", "both": "#7B55C7"}
GREY, LG = "#6B6B6B", "#C9C9C9"
MODEL, HUMAN, HUMAN_TXT = "#12808F", "#D9791A", "#A85A0B"
FW, FH = 7.1, 5.45          # inches: full page width
EX = json.loads((H / "data/fig1_example.json").read_text())   # real example of panel C


def tint(color, v):
    c = np.array(to_rgb(color))
    return tuple(1 - v * (1 - c))


def draw():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(FW, FH))
    letters = iter("ABCD")

    def panel(rect):
        ax = fig.add_axes(rect)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.asp = (rect[2] * FW) / (rect[3] * FH)
        ax.text(-0.01 * 3.0 / (rect[2] * FW), 1.10, next(letters), fontsize=11, fontweight="bold", va="bottom", ha="left")
        return ax

    def arrow(ax, p, q, color="black", lw=1.1, ms=7):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0))

    # ------------------------------------------------------------ A: Marr's levels
    A = panel([0.025, 0.555, 0.43, 0.365])
    YC, YA, YI = 0.86, 0.63, 0.40
    for y, lab in [(YC, "Computation"), (YA, "Algorithm"), (YI, "Implementation")]:
        A.text(0.5, y, lab, fontsize=7, color=GREY, ha="center", va="center")

    def node(x, y, on, r=0.034):
        A.add_patch(Ellipse((x, y), r, r * A.asp, fc=("#4D4D4D" if on else "white"), ec=("#4D4D4D" if on else LG), lw=0.9, zorder=3))

    def tree(x0, w, brain, model, head, foot, gap):
        A.text(x0 + w / 2, 0.985, head, fontsize=8, ha="center", va="center")
        xi = x0 + np.arange(8) * w / 7
        xa = xi.reshape(4, 2).mean(1)
        xc = x0 + w / 2
        used_i, used_a = {brain, model}, {brain // 2, model // 2}
        for k in range(4):
            on = k in used_a
            A.plot([xc, xa[k]], [YC, YA], color=("#4D4D4D" if on else LG), lw=(1.1 if on else 0.7), zorder=1 + on)
            node(xa[k], YA, on)
            for i in (2 * k, 2 * k + 1):
                oni = i in used_i
                A.plot([xa[k], xi[i]], [YA, YI], color=("#4D4D4D" if oni else LG), lw=(1.1 if oni else 0.7), zorder=1 + oni)
                node(xi[i], YI, oni, r=0.028)
        node(xc, YC, True)
        adj = model - brain == 1
        # brain and chip icons of the earlier version of the figure (figures/icons, cropped from _attic/fig_overview_page.png)
        for xx, name in ((xi[brain] - (0.028 if adj else 0), "brain"), (xi[model] + (0.028 if adj else 0), "chip")):
            A.add_artist(AnnotationBbox(OffsetImage(plt.imread(H.parent / "figures/icons" / f"{name}.png"), zoom=0.14, resample=True),
                                        (xx, YI - 0.082), frameon=False, pad=0, zorder=4))
        yb = YI - 0.15                     # bracket: distance between the two implementations
        A.plot([xi[brain], xi[model]], [yb, yb], color="black", lw=0.9)
        for xx in (xi[brain], xi[model]):
            A.plot([xx, xx], [yb - 0.018, yb + 0.018], color="black", lw=0.9)
        A.text((xi[brain] + xi[model]) / 2, yb - 0.085, gap, fontsize=7, ha="center", va="center", linespacing=1.0)
        A.text(x0 + w / 2, 0.03, foot, fontsize=7, ha="center", va="center", color=GREY)

    tree(0.03, 0.29, 0, 7, "Pessimistic case", "different algorithms", "implementations\nfar apart")
    tree(0.68, 0.29, 2, 3, "Optimistic case", "shared algorithm", "implementations\nclose")
    arrow(A, (0.39, 0.25), (0.61, 0.25), lw=1.4, ms=10)
    A.text(0.5, 0.215, "cognitive\nconstraints", fontsize=8, ha="center", va="top", linespacing=0.95)

    # ------------------------------------------------------------ B: 2 x 2 design
    B = panel([0.505, 0.555, 0.485, 0.365])
    B.text(0.585, 0.985, "Training data", fontsize=8, ha="center", va="center")
    B.text(0.375, 0.905, "large-scale", fontsize=7, ha="center", va="center", color=GREY)
    B.text(0.795, 0.905, "child-scale (BabyLM)", fontsize=7, ha="center", va="center", color=GREY)
    B.text(0.015, 0.44, "Memory", fontsize=8, ha="center", va="center", rotation=90)
    B.text(0.10, 0.655, "full", fontsize=7, ha="center", va="center", color=GREY, rotation=90)
    B.text(0.10, 0.225, "limited", fontsize=7, ha="center", va="center", color=GREY, rotation=90)

    def att_icon(x, y, w, color, limited):
        n = 5; cw = w / n; ch = cw * B.asp
        for i in range(n):
            for j in range(i + 1):
                a = 1.0 if not limited else max(0.0, 1 - 0.45 * (i - j))
                B.add_patch(Rectangle((x + j * cw, y + (n - 1 - i) * ch), cw, ch, fc=color, alpha=0.9 * a, ec="none"))
            for j in range(n):
                B.add_patch(Rectangle((x + j * cw, y + (n - 1 - i) * ch), cw, ch, fc="none", ec=LG, lw=0.3))

    def cylinder(x, y, w, discs, color):
        h = 0.052
        for k in range(discs):
            yy = y + k * h
            B.add_patch(Rectangle((x, yy), w, h, fc=color, ec="none", alpha=0.35, zorder=2 + k))
            B.add_patch(Ellipse((x + w / 2, yy), w, 0.036, fc=color, ec="white", lw=0.4, zorder=2 + k))
            B.add_patch(Ellipse((x + w / 2, yy + h), w, 0.036, fc=color, ec="white", lw=0.4, zorder=3 + k))

    cells = [(0.16, 0.45, "std", "Standard", "62\nmodels", False, 3),
             (0.585, 0.45, "dat", "Data-constrained", "14\nmodels", False, 1),
             (0.16, 0.02, "mem", "Memory-constrained", "25\nmodels", True, 3),
             (0.585, 0.02, "both", "Memory- and data-\nconstrained", "12\nmodels", True, 1)]
    for x, y, k, name, n, lim, discs in cells:
        B.add_patch(FancyBboxPatch((x, y), 0.405, 0.40, boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec=G[k], lw=1.3))
        B.text(x + 0.03, y + 0.375, name, fontsize=8, ha="left", va="top", linespacing=0.95)
        cylinder(x + 0.145, y + 0.08, 0.095, discs, G[k])
        att_icon(x + 0.272, y + 0.065, 0.112, G[k], lim)
        B.text(x + 0.03, y + 0.11, n, fontsize=7, ha="left", va="center", color=GREY, linespacing=1.0)   # count on two lines: room for the icons
        B.text(x + 0.1925, y + 0.03, "data", fontsize=7, ha="center", va="center", color=GREY)
        B.text(x + 0.328, y + 0.03, "attention", fontsize=7, ha="center", va="center", color=GREY)

    # ------------------------------------------------------------ C: two tracks, one procedure
    C = panel([0.025, 0.03, 0.725, 0.42])

    def matrix(x, y, w, M, color):
        """4 x 4 dissimilarity matrix of the example, shaded from its smallest to its largest off-diagonal entry."""
        m = np.asarray(M, float); n = len(m); o = m[~np.eye(n, dtype=bool)]
        m = 0.25 + 0.75 * (m - o.min()) / (o.max() - o.min()); np.fill_diagonal(m, 0)
        cw = w / n; ch = cw * C.asp
        for i in range(n):
            for j in range(n):
                C.add_patch(Rectangle((x + j * cw, y + (n - 1 - i) * ch), cw, ch, fc=tint(color, 0.08 + 0.92 * m[i, j]), ec="white", lw=0.5))

    def hbars(x, y, w, h, raw, color, words=None, fmt="{:.1f}"):
        vals = np.asarray(raw, float) / np.max(raw); n = len(vals); rh = h / n   # bar length relative to the largest value
        for i, v in enumerate(vals):
            yy = y + (n - 1 - i) * rh
            C.add_patch(Rectangle((x, yy + rh * 0.18), w * v, rh * 0.64, fc=color, ec="none"))
            # the value itself: inside the bar when it fits, after it otherwise
            if v > 0.45:
                C.text(x + w * v - 0.004, yy + rh / 2, fmt.format(raw[i]), fontsize=5.5, ha="right", va="center", color="white")
            else:
                C.text(x + w * v + 0.004, yy + rh / 2, fmt.format(raw[i]), fontsize=5.5, ha="left", va="center", color=GREY)
            if words:
                C.text(x - 0.008, yy + rh / 2, words[i], fontsize=7, ha="right", va="center")
        C.plot([x, x], [y, y + h], color="black", lw=0.6)

    def strips(x, y, w, h, M, color, words=None):
        """Feature values of the example (z-scores), shaded from -2 to +2."""
        M = np.asarray(M, float); n, ncol = M.shape; rh = h / n; cw = w / ncol
        for i in range(n):
            yy = y + (n - 1 - i) * rh
            for j in range(ncol):
                v = 0.08 + 0.92 * float(np.clip((M[i, j] + 2) / 4, 0, 1))
                C.add_patch(Rectangle((x + j * cw, yy + rh * 0.12), cw, rh * 0.76, fc=tint(color, v), ec="none"))
            if words:
                C.text(x - 0.008, yy + rh / 2, words[i], fontsize=7, ha="right", va="center")

    C.text(0.175, 0.975, "Model", fontsize=9, ha="center", va="center", color=MODEL)
    C.text(0.515, 0.975, "Dissimilarity between words", fontsize=8, ha="center", va="center")
    C.text(0.855, 0.975, "Human", fontsize=9, ha="center", va="center", color=HUMAN_TXT)
    MW, HH, XM, XH = 0.105, 0.22, 0.315, 0.61
    rows = [(0.62, "Behavioral track", "output: surprisal (S, nats)", "reading times (RT)",
             ("surprisal distance", "|S(i) \u2212 S(j)|"), ("reading-time distance", "|RT(i) \u2212 RT(j)|"),
             "self-paced reading (3)\neye tracking (17)", "bars", "Behavioral\nSimilarity"),
            (0.15, "Neural track", "embeddings (all layers)", "brain activity (language network)",
             ("embedding distance", "1 \u2212 corr(i, j)"), ("neural distance", "1 \u2212 corr(i, j)"),
             "fMRI (4), EEG/MEG (4),\nECoG (1)", "strips", "Neural\nSimilarity")]
    for y, track, mtop, htop, mlab, hlab, hsets, kind, score in rows:
        C.text(-0.032, y + HH / 2, track, fontsize=8, ha="center", va="center", rotation=90)
        C.text(0.175, y + HH + 0.045, mtop, fontsize=7, ha="center", va="center", color=GREY)
        C.text(0.855, y + HH + 0.045, htop, fontsize=7, ha="center", va="center", color=GREY)
        ex = EX["behavior" if kind == "bars" else "neural"]
        if kind == "bars":
            hbars(0.095, y, 0.16, HH, ex["surprisal"], MODEL, words=ex["words"])
            hbars(0.775, y, 0.16, HH, ex["rt_ms"], HUMAN, fmt="{:.0f} ms")
        else:
            strips(0.095, y, 0.16, HH, ex["model_strip"], MODEL, words=ex["words"])
            strips(0.775, y, 0.16, HH, ex["human_strip"], HUMAN)
        matrix(XM, y + 0.012, MW, ex["model_rdm"], MODEL)
        matrix(XH, y + 0.012, MW, ex["human_rdm"], HUMAN)
        arrow(C, (0.268, y + HH / 2), (XM - 0.01, y + HH / 2))
        arrow(C, (0.765, y + HH / 2), (XH + MW + 0.01, y + HH / 2))
        arrow(C, (XM + MW + 0.015, y + HH / 2 + 0.05), (XH - 0.015, y + HH / 2 + 0.05), lw=1.4, ms=9)
        C.text(0.515, y + HH / 2 + 0.08, "predicts?", fontsize=7, ha="center", va="bottom")
        C.text(0.515, y + HH / 2 + 0.01, score, fontsize=8, fontweight="bold", ha="center", va="top", linespacing=0.95)
        for xx, (l1, l2), col in [(XM + MW / 2, mlab, MODEL), (XH + MW / 2, hlab, HUMAN_TXT)]:
            C.text(xx, y - 0.04, l1, fontsize=7, ha="center", va="center", color=col)
            C.text(xx, y - 0.09, l2, fontsize=7, ha="center", va="center", color=GREY)
        C.text(0.885, y - 0.10, hsets, fontsize=7, ha="center", va="center", color=GREY, linespacing=1.0)

    # ------------------------------------------------------------ D: the plane of the two scores
    D = panel([0.765, 0.03, 0.225, 0.42])
    px, py, pw, ph = 0.19, 0.20, 0.79, 0.68
    for q in [(px, py + ph), (px + pw, py)]:
        D.add_patch(FancyArrowPatch((px, py), q, arrowstyle="-|>", mutation_scale=7, lw=1.0, color="black", shrinkA=0, shrinkB=0))
    D.text(px + pw / 2, py - 0.06, "Neural Similarity", fontsize=8, fontweight="bold", ha="center", va="center")
    D.text(px - 0.09, py + ph / 2, "Behavioral Similarity", fontsize=8, fontweight="bold", ha="center", va="center", rotation=90)
    # the 113 models of the benchmark: median normalized score per track (the two scores of Figure 2), both axes from 0,
    # with room above the best model on each axis for the ideal model
    B = pd.read_csv(H / "data/own_bench_seedmean.csv")
    S = B.groupby(["model_id", "modality"]).score_norm.median().unstack()
    assert len(S) == 113 and S.notna().all().all()
    grp = B.drop_duplicates("model_id").set_index("model_id").group.reindex(S.index)
    xs = px + pw * S.neural / (1.22 * S.neural.max())
    ys = py + ph * S.behavioral / (1.22 * S.behavioral.max())
    # coloured by group, with the colours of panel B and of Figures 2-4 (standard models first, so the smaller groups stay visible)
    for g, k in (("LLM", "std"), ("Memory-Constrained", "mem"), ("BabyLM", "dat"), ("Constrained-BabyLM", "both")):
        m = (grp == g).to_numpy(); assert m.any()
        D.scatter(xs[m], ys[m], s=8, fc=G[k], ec="white", lw=0.25, alpha=0.9, zorder=3)
    D.text(px + pw * 0.33, py + ph * 0.10, "the 113 models", fontsize=7, ha="center", va="center", color=GREY, linespacing=1.0)
    D.scatter([px + pw * 0.92], [py + ph * 0.92], marker="*", s=110, fc="black", ec="none", zorder=4)
    D.text(px + pw * 0.88, py + ph * 0.77, "ideal\nmodel", fontsize=7, ha="center", va="center", linespacing=1.0)
    return fig


if __name__ == "__main__":
    out = H.parent / "figures" / "fig_overview.png"
    draw().savefig(out)
    print("wrote", out)
