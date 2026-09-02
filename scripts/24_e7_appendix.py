"""
24_e7_appendix.py  —  T1: E7 appendix recomputations A1-A3 (M6 primary seed-42, zero compute)
============================================================================================
A1  tau sensitivity of universal-theme counts, tau in {0.10,0.15,0.20,0.25}, on the TOP-15
    keyword sets (the CSV only exports top-10 -> only computable locally). Reports BOTH criteria:
      - code criterion (12_cross_city_themes.py line 95): J_nyc_chi >= tau AND J_nyc_la >= tau
      - mean criterion (what Claude AI could compute from the CSV): mean_jaccard >= tau
    -> diagnoses whether the manuscript's "8/7/6/6" (computed from mean_jaccard) matches the code.
A2  Hungarian optimal matching (per polarity 5x5, scipy linear_sum_assignment) NYC<->Chi and
    NYC<->LA on top-15 sets -> triples, pair Jaccards, universal counts at the 4 tau values,
    and agreement with the greedy triples.
A3  NYC primary-seed c-TF-IDF top-10 keywords WITH scores for the Fig-5 bar-chart replacement.

Verification (assert before writing):
  - replicated greedy J values (rounded 3dp) == E7_theme_matching.csv rows (exact)
  - A1 tau=0.15 code-criterion == E7_theme_matching.csv universal flags
  - A3 keyword order and cluster sizes == E7_cross_city_themes.csv (nyc)
Outputs: outputs/E7_tau_sensitivity.csv, E7_hungarian_matching.csv, E7_nyc_ctfidf_scores.csv
"""
import os, sys, io
import importlib.util
import numpy as np
import pandas as pd

_ORIG = sys.stdout; _KEEP = []
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sys.stdout is not _ORIG:
        _KEEP.append(sys.stdout); sys.stdout = _ORIG
    return m

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m12 = _load("m12", os.path.join(BASE, "scripts", "12_cross_city_themes.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from scipy.optimize import linear_sum_assignment

OUT = os.path.join(BASE, "outputs")
E0RUNS = os.path.join(BASE, "runs", "E0")
TAUS = [0.10, 0.15, 0.20, 0.25]
jac = m12.jaccard

allc = {c: m12.load_clusters(c) for c in ["nyc", "chicago", "la"]}   # top-15 sets, V2-reuse
e7m = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
e7t = pd.read_csv(os.path.join(OUT, "E7_cross_city_themes.csv"))


def greedy_triples():
    """verbatim replication of 12_cross_city_themes.main matching loop (no-reuse greedy)."""
    triples = []
    for pol in ["positive", "negative"]:
        nyc_cl = [x for x in allc["nyc"] if x["polarity"] == pol]
        chi_cl = [x for x in allc["chicago"] if x["polarity"] == pol]
        la_cl = [x for x in allc["la"] if x["polarity"] == pol]
        used_chi, used_la = set(), set()
        for a in sorted(nyc_cl, key=lambda x: -x["size"]):
            bc = max([x for x in chi_cl if x["cluster"] not in used_chi],
                     key=lambda x: jac(a["kwset"], x["kwset"]), default=None)
            bl = max([x for x in la_cl if x["cluster"] not in used_la],
                     key=lambda x: jac(a["kwset"], x["kwset"]), default=None)
            jc = jac(a["kwset"], bc["kwset"]) if bc else 0.0
            jl = jac(a["kwset"], bl["kwset"]) if bl else 0.0
            jcl = jac(bc["kwset"], bl["kwset"]) if (bc and bl) else 0.0
            used_chi.add(bc["cluster"]); used_la.add(bl["cluster"])
            triples.append({"polarity": pol, "nyc_cl": a["cluster"], "chicago_cl": bc["cluster"],
                            "la_cl": bl["cluster"], "J_nyc_chi": jc, "J_nyc_la": jl, "J_chi_la": jcl,
                            "mean_jaccard": float(np.mean([jc, jl, jcl]))})
    return pd.DataFrame(triples)


g = greedy_triples()
# regression vs the shipped E7_theme_matching.csv (rounded 3dp)
chkcols = ["polarity", "nyc_cl", "chicago_cl", "la_cl"]
mrg = g.merge(e7m, on=chkcols, suffixes=("", "_csv"))
assert len(mrg) == 10, "greedy replication FAIL: triples differ from E7_theme_matching.csv"
for a, b in [("J_nyc_chi", "J_nyc_chi_csv"), ("J_nyc_la", "J_nyc_la_csv")]:
    assert (mrg[a].round(3) == mrg[b]).all(), f"greedy replication FAIL: {a} mismatch"
print("[V] greedy replication == E7_theme_matching.csv (10/10 triples, J values exact at 3dp)")

# ── A2: Hungarian optimal matching per polarity ─────────────────────────────
hrows = []
for pol in ["positive", "negative"]:
    nyc_cl = [x for x in allc["nyc"] if x["polarity"] == pol]
    chi_cl = [x for x in allc["chicago"] if x["polarity"] == pol]
    la_cl = [x for x in allc["la"] if x["polarity"] == pol]
    Jc = np.array([[jac(a["kwset"], b["kwset"]) for b in chi_cl] for a in nyc_cl])
    Jl = np.array([[jac(a["kwset"], b["kwset"]) for b in la_cl] for a in nyc_cl])
    ric, cic = linear_sum_assignment(-Jc)
    ril, cil = linear_sum_assignment(-Jl)
    chi_of = {nyc_cl[i]["cluster"]: chi_cl[j]["cluster"] for i, j in zip(ric, cic)}
    la_of = {nyc_cl[i]["cluster"]: la_cl[j]["cluster"] for i, j in zip(ril, cil)}
    for i, a in enumerate(nyc_cl):
        bc = next(x for x in chi_cl if x["cluster"] == chi_of[a["cluster"]])
        bl = next(x for x in la_cl if x["cluster"] == la_of[a["cluster"]])
        jc_, jl_ = jac(a["kwset"], bc["kwset"]), jac(a["kwset"], bl["kwset"])
        jcl_ = jac(bc["kwset"], bl["kwset"])
        grow = g[(g.polarity == pol) & (g.nyc_cl == a["cluster"])].iloc[0]
        hrows.append({"polarity": pol, "nyc_cl": a["cluster"], "chicago_cl": bc["cluster"],
                      "la_cl": bl["cluster"], "J_nyc_chi": round(jc_, 3), "J_nyc_la": round(jl_, 3),
                      "J_chi_la": round(jcl_, 3), "mean_jaccard": round(float(np.mean([jc_, jl_, jcl_])), 3),
                      "same_triple_as_greedy": bool(bc["cluster"] == grow.chicago_cl and
                                                    bl["cluster"] == grow.la_cl)})
h = pd.DataFrame(hrows)
h.to_csv(os.path.join(OUT, "E7_hungarian_matching.csv"), index=False, encoding="utf-8")
print(f"[A2] Hungarian triples == greedy: {int(h.same_triple_as_greedy.sum())}/10")

# ── A1: tau sensitivity, both criteria, both matchings ──────────────────────
trows = []
for tau in TAUS:
    for method, df in (("greedy", g), ("hungarian", h)):
        both = df[(df.J_nyc_chi >= tau) & (df.J_nyc_la >= tau)]
        meanc = df[df.mean_jaccard >= tau]
        trows.append({"tau": tau, "matching": method,
                      "n_universal_code_criterion": len(both),
                      "universal_nyc_ids": ",".join(str(int(x)) for x in sorted(both.nyc_cl)),
                      "n_universal_mean_criterion": len(meanc)})
t = pd.DataFrame(trows)
t.to_csv(os.path.join(OUT, "E7_tau_sensitivity.csv"), index=False, encoding="utf-8")
print(t.to_string(index=False))
# assert tau=0.15 code criterion == shipped universal flags
n15 = int(t[(t.tau == 0.15) & (t.matching == "greedy")].n_universal_code_criterion.iloc[0])
assert n15 == int(e7m.universal.sum()), f"A1 FAIL: tau=.15 {n15} != CSV {int(e7m.universal.sum())}"
print(f"[A1] tau=0.15 (greedy, code criterion) = {n15}/10 == E7_theme_matching.csv universal flags OK")

# ── A3: NYC c-TF-IDF top-10 keywords with scores ────────────────────────────
kw = pd.read_csv(os.path.join(E0RUNS, "nyc", "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8")
a3 = kw[kw["rank"] <= 10][["cluster", "polarity_majority", "cluster_size", "rank", "keyword", "ctfidf_score"]]
a3 = a3.rename(columns={"polarity_majority": "polarity", "cluster_size": "size", "ctfidf_score": "score"})
a3 = a3.sort_values(["cluster", "rank"]).reset_index(drop=True)
# asserts vs E7_cross_city_themes.csv (nyc)
nyc7 = e7t[e7t.city == "nyc"].set_index("cluster")
for cl, gk in a3.groupby("cluster"):
    assert int(gk["size"].iloc[0]) == int(nyc7.loc[cl, "size"]), f"A3 FAIL: size mismatch cl{cl}"
    assert ", ".join(gk.sort_values("rank").keyword) == nyc7.loc[cl, "top_keywords"], \
        f"A3 FAIL: keyword order mismatch cl{cl}"
a3.to_csv(os.path.join(OUT, "E7_nyc_ctfidf_scores.csv"), index=False, encoding="utf-8")
print(f"[A3] E7_nyc_ctfidf_scores.csv ({len(a3)} rows) — sizes & top-10 keyword order == E7 CSV (10/10 clusters)")
print("[DONE] T1 A1-A3")
