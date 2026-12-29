"""Appendix table tab:crossing: the regressions of Table 1 and of the minimal pairs with another model feature or another scoring.

Columns: reading times scored with the surprisal RDM (benchmark), with the whole-network embedding RDM, and with a conventional
mixed-effects regression on surprisal with spillover; neural data scored with the embedding RDM (benchmark) and the surprisal RDM.
All scores standardized within measure or dataset, so that coefficients are comparable across columns (the conventional gain has
no split-half reference). Inputs: data/crossing_coef.csv, crossing_matched_coef.csv (crossing_fits.R), lme_spillover_coef.csv,
lme_matched_coef.csv (lme_spillover_fits.R).   Run: python analysis/crossing_table.py -> tables/crossing_table.tex
"""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; D = H / "data"
star = lambda p: "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""
def cell(r):
    assert len(r) == 1, r
    r = r.iloc[0]; f = lambda v, s: (f"{v:+.2f}" if s else f"{v:.2f}").replace("0.", ".")
    return f"${f(r.beta, True)}{star(r.p)}$ ({f(r.se, False)})"
c = pd.read_csv(D / "crossing_coef.csv"); c = c[c.scale == "z"]; l = pd.read_csv(D / "lme_spillover_coef.csv"); l = l[l.score == "conventional"]
m = pd.read_csv(D / "crossing_matched_coef.csv"); m = m[m.scale == "z"]; lm = pd.read_csv(D / "lme_matched_coef.csv"); lm = lm[lm.score == "conventional"]
POOL = [("Memory constraint", "memory"), ("Data constraint", "data"), (r"Memory $\times$ data", "memory:data"), (r"Size ($\log_{10}$ parameters)", "log_params")]
PAIR = [("Soft constraints", "fx_cls", "Memory"), ("Noisy attention", "noisy", "Memory"), ("Hard window", "ngram", "Memory"),
        ("BabyLM corpus", "fx_cls", "Data"), (r"Size ($\log_{10}$ parameters)", "fx_cls", "log_size")]
L = [r"\multicolumn{6}{@{}l}{\textit{All 113 models (regression of Table~\ref{tab:pooled})}} \\"]
for name, t in POOL:
    q = lambda k, f: cell(c[(c.kind == k) & (c.feature == f) & (c.term == t)])
    L.append(rf"\quad {name} & {q('reading', 'surprisal')} & {q('reading', 'embedding')} & {cell(l[l.term == t])} & {q('neural', 'embedding')} & {q('neural', 'surprisal')} \\")
L.append(r"\addlinespace"); L.append(r"\multicolumn{6}{@{}l}{\textit{Minimal pairs among the networks trained for this study (regressions of Table~\ref{tab:matched})}} \\")
for name, lev, t in PAIR:
    q = lambda a, f: cell(m[(m.axis == a) & (m.feature == f) & (m.level == lev) & (m.term == t)])
    L.append(rf"\quad {name} & {q('reading', 'benchmark')} & {q('reading', 'exchanged')} & {cell(lm[(lm.level == lev) & (lm.term == t)])} & {q('brain', 'benchmark')} & {q('brain', 'exchanged')} \\")
(H.parent / "tables/crossing_table.tex").write_text("\n".join(L) + "\n"); print("\n".join(L))
