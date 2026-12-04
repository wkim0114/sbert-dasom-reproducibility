"""
63_e12_7_c6_theme_definitions.py  —  E12-7 code check C6: the definitions behind every "universal theme" count
==============================================================================================================
The reported cross-city "universal theme" counts were produced by TWO matching rules and TWO keyword-set sizes.
This script recomputes every count under all four combinations (top-N in {10, 15} x rule in {A, B}) and four
thresholds tau in {0.10, 0.15, 0.20, 0.25}, and regresses each stored number against the definition that produced it.
No GPU, no DASOM training, nothing existing is modified (the script only writes its own four CSV files).

KEYWORD SET (top-N).  Keyword set of a merged cluster = the terms with c-TF-IDF rank <= N in the table returned by
  05_evaluation_v2.extract_cluster_keywords_ctfidf (uni- and bigrams of text_processed, max_features 5000; terms with
  score <= 0 are not listed, so a cluster with fewer than N positive-score terms keeps the smaller set).
    N = 15 : 12_cross_city_themes.py (TOP_K = 15, line 33; load_clusters line 47) and 24_e7_appendix.py (line 43 calls
             12.load_clusters)  -> E7: the "7 of 10", E7_theme_matching.csv, the tau series of E7_tau_sensitivity.csv.
    N = 10 : every other count — kwsets(top=10) in 23 (lines 119-120), 26 (99-100), 28 (58-59), 38 (76-77) and
             e12_common.py (116-117; used by 52 through theme_jaccard, lines 134-140, and by 57 through kw_of, 48-49).
             23 / 26 / 28 build the table with top_n=15 and cut at rank <= 10, 38 / 52 / 57 call top_n=10; both give the
             same sets because 05 ranks by one full argsort and truncates afterwards (checked here on the E0 files).
RULE A  "A_one_to_one"  (12 lines 73-102; replicated in 24 lines 48-68).  Within a polarity group (positive first, then
  negative), the NYC clusters are taken in DESCENDING CLUSTER SIZE (stable sort: equal sizes stay in ascending cluster
  id).  Each takes the Chicago cluster with the largest Jaccard among the Chicago clusters of that polarity group that
  are NOT YET USED and, independently, the LA cluster with the largest Jaccard among the not-yet-used LA clusters; both
  partners are then removed from their pools (one-to-one, no reuse).  Exact ties -> the first maximum in ascending
  cluster id (Python max over the list order of 12.load_clusters).  A pool that is exhausted gives J = 0.
  universal  iff  J(nyc, chicago partner) >= tau  AND  J(nyc, la partner) >= tau   (line 95; J(chi, la) plays no role).
  12 takes the polarity group and the size from the saved keyword table (polarity_majority, cluster_size; lines 49-50).
RULE B  "B_reuse"  (23 lines 219-230, 26 lines 142-153, 28 lines 72-80, 38 lines 87-101, 52 lines 49-63, 57 lines 31-45).
  For each NYC cluster (ascending id): the best Chicago cluster of the same polarity group and, separately, the best LA
  cluster of the same polarity group; a partner may serve several NYC clusters (reuse allowed), so the count depends
  neither on an order nor on tie-breaking.  universal iff both maxima >= tau.  Polarity group from the merged cluster id
  (ids 1..K positive, K+1..2K negative).
tau = 0.15 (12 line 34) in every stored count; 24 (line 40) adds 0.10, 0.20, 0.25 for E7 only.  Jaccard = 12.jaccard.

RULE A ON SAMPLES OTHER THAN E0.  Rule A needs a cluster size and a polarity group.  As script 12 does, both are taken from
  05's keyword table of the run: polarity_majority and cluster_size (cluster_size == number of reviews with that merged
  label, asserted).  polarity_majority can differ from the id group ("positive" iff merged id <= K) that rule B uses: 05's
  merge puts a cluster with an exactly 50 % positive share into the positive group, while 05's keyword table may name its
  majority "negative".  Every such run is listed in the console; the by-run file gives for it the number of clusters
  concerned (polarity_group_mismatch) and the rule-A count under the id grouping (n_universal_id_grouping).  On the E0
  files (S1) the two groupings are identical.

SITES (all four definitions x four tau; stored value = the project's number under ITS OWN definition)
  S1 E0_seed42        M6PM primary run, saved keyword tables (15 ranks).  Rule A / N=15 must reproduce E7_theme_matching.csv
                      (triples, J at 3 dp, flags) and the greedy rows of E7_tau_sensitivity.csv.  The saved table is also
                      rebuilt from the saved merged labels + texts with 05's function and compared.
  S2 E3_resample      resample sets 0-19: M6PM (runs/E3 labels + model.pt), AF (runs/E9 uniform-alpha labels + model.pt),
                      M10 (deterministic CPU re-fit of 26.fit_m10, accepted only if the PM purity reproduces
                      E11_M10_seeded.csv within 1e-4 in all 60 city-seeds = the test of 57).  5+5 merge (05).  Rule B / N=10
                      vs E12_7_universal_themes_by_seed.csv (all three models) and E11_seed_representativeness.csv (M6PM).
  S3 E10_armA_seed0   = the AF run of resample set 0 (23: PRIMARY = 0, same artefacts, same 5+5 merge); rule B / N=10
                      vs E10_theme_matching_armA.csv (cross_city rows).
  S4 E11_M10_seed0    = the M10 run of resample set 0 (26: PRIMARY = 0, M10_km, same fit and merge); rule B / N=10
                      vs E11_M10_themes.csv.
  S5 E12_3_grid       AF and M6PM, saved merged labels runs/E12/E12_3/{model}/{city}/G{6|10|15}/seed{42|0|1|2|3}/merged_K{k}.npy
                      with the E0 texts; rule B / N=10 vs universal_themes of E12_3_gridK_metrics.csv.
  S6 E12_3_grid_M10   M10 on the fixed E0 sets, 21 init seeds x 3 cities per grid, CPU re-fit with 38.fit_m10 and 05's merge.
                      10x10 first; a grid is accepted (and written) only if rule B / N=10 reproduces the stored
                      universal_themes in every (K, seed) cell and the PM purity is within 1e-4 of the stored merged_purity
                      in every (city, K, seed) cell.  6x6, 8x8, 12x12 and 15x15 (all grids of 38) follow only while the
                      run-time budget allows; a grid that is not computed gets a regression row with 0 comparisons.
  E11 SUMMARY ROW     outputs/E11_seed_representativeness.csv, section universal_summary: mean / sd / min / max are regressed
                      (rule B / N=10); its seed42_value (7) is the E7 count (rule A / N=15, hard-coded in 28 line 88) placed
                      in the rule B / N=10 distribution, so percentile_of_seed42 mixes the two definitions.  It is neither
                      counted as reproduced nor as failed; the like-for-like positions are printed and written into the note.
OUTPUTS (outputs/E12/)
  E12_7_C6_universal_by_run.csv    one row per (site, model, sample, seed, grid, K, top_n, rule, tau); polarity_group_mismatch
                                   and n_universal_id_grouping as described under RULE A ON SAMPLES OTHER THAN E0
  E12_7_C6_universal_summary.csv   per (site, model, grid, K, top_n, rule, tau): n_runs, mean, sd (ddof=1), min, max (+ note)
  E12_7_C6_regression.csv          stored numbers vs their own definition (runs compared / equal, file + column)
  E12_7_C6_tie_resolutions.csv     E0 seed 42, rule A, N = 10 and 15: exact ties of the greedy loop and the tau series of
                                   every combination of tie resolutions (flag = the resolution the code takes)
Console diagnostics per site: clusters with fewer than N positive-score keywords (listed), runs in which the rule-A loop met
  an exact tie on the path the code takes (all ties, and ties at J > 0), runs with fewer than 2K clusters in a city.
Determinism: no unseeded randomness (the only random pieces are the seeded KMeans / MiniSom of 26 / 38).  Independent
  runs are farmed out to worker processes (--workers, default 6; each worker has the project's thread cap of 8); the
  results are assembled in a fixed order, so the files do not depend on the number of workers.  Which M10 grids are
  included depends on the run-time budget (--budget-min, default 90) and is written into the summary note.
Usage: python scripts/63_e12_7_c6_theme_definitions.py [--workers 6] [--budget-min 90] [--sites S1,S2,S5,S6] [--out-dir DIR]
       (a run restricted with --sites must write to an --out-dir other than outputs/E12, so the official files stay complete)
"""
import os, sys, time, json, argparse, itertools, traceback, warnings
sys.dont_write_bytecode = True                                    # never add .pyc files to scripts/__pycache__
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
warnings.filterwarnings("ignore", message="Pandas requires version")
import multiprocessing                                            # imported before the chdir below (spawn records the start dir)
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
SCR = os.path.dirname(os.path.abspath(__file__))
_CWD0 = os.getcwd()                                               # a relative --out-dir is resolved against the caller's directory
_WORKER = __name__ == "__mp_main__"
if _WORKER:                                                       # worker process: its import-time prints go to NUL
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
os.chdir(BASE)                                                    # 05 runs os.makedirs("figures") in the cwd at import:
_HAD_FIG = os.path.isdir("figures")                               # BASE/figures already exists -> no new folder
sys.path.insert(0, SCR)
import numpy as np
import pandas as pd
import e12_common as C                                            # the project's import pattern (as 57): 05 / 06 / 12 / 26 by file path
m38 = C._load("m38", os.path.join(SCR, "38_e12_3_m10_grid.py"))   # fit_m10(Xn, seed, G) and n_universal of the stored M10 grid
C.utf8_stdout()
if not _HAD_FIG and os.path.isdir("figures") and not os.listdir("figures"):
    os.rmdir("figures")
assert os.path.normcase(C.BASE) == os.path.normcase(BASE)

OUT0 = os.path.join(C.BASE, "outputs")
CITIES = C.CITIES
TAUS = [0.10, 0.15, 0.20, 0.25]            # 24 line 40
TOPNS = [10, 15]
RULES = ["A_one_to_one", "B_reuse"]
KS = [3, 4, 5, 6, 8]
SEEDS_DASOM_GRID = [42, 0, 1, 2, 3]
SEEDS_M10_GRID = [42] + list(range(20))    # 38 line 47
M10_GRIDS = (10, 6, 8, 12, 15)             # 38 line 45 (GRIDS), 10x10 first
OWN = ("E12_7_C6_universal_by_run.csv", "E12_7_C6_universal_summary.csv", "E12_7_C6_regression.csv", "E12_7_C6_tie_resolutions.csv")
SITE = {"S1": "E0_seed42", "S2": "E3_resample", "S3": "E10_armA_seed0", "S4": "E11_M10_seed0", "S5": "E12_3_grid", "S6": "E12_3_grid_M10"}
F_E7M, F_E7T = "outputs/E7_theme_matching.csv", "outputs/E7_tau_sensitivity.csv"
F_57, F_28 = "outputs/E12/E12_7_universal_themes_by_seed.csv", "outputs/E11_seed_representativeness.csv"
F_E10, F_E11T, F_E11S = "outputs/E10_theme_matching_armA.csv", "outputs/E11_M10_themes.csv", "outputs/E11_M10_seeded.csv"
F_GK = "outputs/E12/E12_3_gridK_metrics.csv"
jac = C.jac                                # 12.jaccard (same function object)
merge = C.m05.polarity_aware_merge
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 90)


def rd(rel):
    return pd.read_csv(os.path.join(C.BASE, *rel.split("/")), encoding="utf-8")


# ══════════════════════════════ the two rules ══════════════════════════════
def pol_by_id(sets, k):
    return {c: {cl: ("positive" if cl <= k else "negative") for cl in sets[c]} for c in CITIES}


def rule_a(sets, sizes, pol):
    """RULE A = 12_cross_city_themes.py lines 73-102 (see the module docstring).
    sets[city][cluster] = keyword set, sizes[city][cluster] = cluster size, pol[city][cluster] = 'positive' | 'negative'.
    Returns the matched triples in the order of the loop and the exact ties met on the path the code takes."""
    rows, ties = [], []
    for p in ("positive", "negative"):
        nyc = [c for c in sorted(sets["nyc"]) if pol["nyc"][c] == p]            # list order of load_clusters = ascending id
        pool = {o: [c for c in sorted(sets[o]) if pol[o][c] == p] for o in ("chicago", "la")}
        used = {"chicago": set(), "la": set()}
        for step, a in enumerate(sorted(nyc, key=lambda c: -sizes["nyc"][c]), 1):   # descending size, stable
            A = sets["nyc"][a]
            best, j = {}, {}
            for o in ("chicago", "la"):
                cand = [x for x in pool[o] if x not in used[o]]                  # greedy, no reuse
                best[o] = max(cand, key=lambda x: jac(A, sets[o][x]), default=None)   # first maximum in list order
                j[o] = jac(A, sets[o][best[o]]) if best[o] is not None else 0.0
                tied = [x for x in cand if jac(A, sets[o][x]) == j[o]]
                if len(tied) > 1:
                    ties.append({"polarity": p, "partner_city": o, "step": step, "nyc_cl": a, "tied": tuple(tied), "J": j[o]})
            jcl = jac(sets["chicago"][best["chicago"]], sets["la"][best["la"]]) if (best["chicago"] is not None and best["la"] is not None) else 0.0
            for o in ("chicago", "la"):
                if best[o] is not None:
                    used[o].add(best[o])
            rows.append({"polarity": p, "step": step, "nyc_cl": a, "chicago_cl": best["chicago"], "la_cl": best["la"],
                         "jc": j["chicago"], "jl": j["la"], "jcl": jcl})
    return rows, ties


def rule_b(sets, k):
    """RULE B = 57 lines 31-45 (= 38 lines 87-101, 52 lines 49-63; same counts as 23 / 26 / 28): best same-polarity
    Chicago cluster and, separately, best same-polarity LA cluster, reuse allowed; polarity group from the cluster id."""
    pol_of = lambda cl: "positive" if cl <= k else "negative"
    rows = []
    for cl in sorted(sets["nyc"]):
        pc = [x for x in sorted(sets["chicago"]) if pol_of(x) == pol_of(cl)]
        pl = [x for x in sorted(sets["la"]) if pol_of(x) == pol_of(cl)]
        if not pc or not pl:
            continue
        bc = max(pc, key=lambda x: jac(sets["nyc"][cl], sets["chicago"][x]))
        bl = max(pl, key=lambda x: jac(sets["nyc"][cl], sets["la"][x]))
        rows.append({"nyc_cl": cl, "chicago_cl": bc, "la_cl": bl,
                     "jc": jac(sets["nyc"][cl], sets["chicago"][bc]), "jl": jac(sets["nyc"][cl], sets["la"][bl])})
    return rows


def n_univ(rows, tau):
    return sum(1 for r in rows if r["jc"] >= tau and r["jl"] >= tau)


def top_sets(kwl, n):
    """kwl[city][cluster] = keywords in rank order (ranks 1..m without gaps) -> the rank <= n sets."""
    return {c: {cl: set(l[:n]) for cl, l in kwl[c].items()} for c in CITIES}


def defs_for(kwl, sizes, k, pol_a=None):
    """One run -> {(top_n, rule, tau): count} for the four definitions, plus diagnostics.
    pol_a: polarity grouping for rule A (default: by merged id); sizes: cluster sizes for rule A."""
    out, diag = {}, {"ties": {}, "ties_pos": {}, "short": {}, "nsets": 0}
    for n in TOPNS:
        sets = top_sets(kwl, n)
        ra, ties = rule_a(sets, sizes, pol_a if pol_a is not None else pol_by_id(sets, k))
        rb = rule_b(sets, k)
        assert n_univ(rb, C.TAU) == m38.n_universal(sets, k), "rule B differs from the project's n_universal (38)"
        for t in TAUS:
            out[(n, "A_one_to_one", t)] = n_univ(ra, t)
            out[(n, "B_reuse", t)] = n_univ(rb, t)
        diag["ties"][n] = len(ties)
        diag["ties_pos"][n] = sum(1 for x in ties if x["J"] > 0)          # ties between partners that share at least one keyword
        diag["short"][n] = sum(1 for c in CITIES for l in kwl[c].values() if len(l) < n)
    diag["nsets"] = sum(len(kwl[c]) for c in CITIES)
    return out, diag


# ── rule A: every resolution of exact ties ──────────────────────────────────────────────────────────
def _branches(order, pool, sets, o, used, i):
    if i == len(order):
        yield []
        return
    a = order[i]
    cand = [x for x in pool if x not in used]
    if not cand:
        for rest in _branches(order, pool, sets, o, used, i + 1):
            yield [{"step": i + 1, "nyc_cl": a, "partner": None, "J": 0.0, "tied": ()}] + rest
        return
    js = [jac(sets["nyc"][a], sets[o][x]) for x in cand]
    mx = max(js)
    tied = tuple(x for x, v in zip(cand, js) if v == mx)
    for x in tied:                                                 # first = the one Python's max (the code) takes
        for rest in _branches(order, pool, sets, o, used | {x}, i + 1):
            yield [{"step": i + 1, "nyc_cl": a, "partner": x, "J": mx, "tied": tied if len(tied) > 1 else ()}] + rest


def tie_table(sets, sizes, pol, top_n):
    """Chicago and LA pools are independent chains per polarity group -> enumerate each chain, then combine."""
    keys = [(p, o) for p in ("positive", "negative") for o in ("chicago", "la")]
    chains = {}
    for p, o in keys:
        order = sorted([c for c in sorted(sets["nyc"]) if pol["nyc"][c] == p], key=lambda c: -sizes["nyc"][c])
        chains[(p, o)] = list(_branches(order, [c for c in sorted(sets[o]) if pol[o][c] == p], sets, o, frozenset(), 0))
    rows, seen = [], set()
    for key in keys:
        code = [(s["nyc_cl"], s["partner"]) for s in chains[key][0]]
        for br in chains[key]:
            prior = []
            for s in br:
                if s["tied"] and (key, s["step"], tuple(prior)) not in seen:
                    seen.add((key, s["step"], tuple(prior)))
                    rows.append({"record": "tie", "top_n": top_n, "polarity": key[0], "partner_city": key[1], "step": s["step"],
                                 "nyc_cl": s["nyc_cl"], "tied_partners": "|".join(map(str, s["tied"])), "code_takes": s["tied"][0],
                                 "J": round(s["J"], 6), "prior_assignments_in_chain": "; ".join(f"NYC{a}->{b}" for a, b in prior),
                                 "on_code_path": prior == code[:len(prior)]})
                prior.append((s["nyc_cl"], s["partner"]))
    n_tie = len(rows)
    series = []
    for rid, combo in enumerate(itertools.product(*[range(len(chains[k])) for k in keys]), 1):
        br = {k: chains[k][i] for k, i in zip(keys, combo)}
        jc = {s["nyc_cl"]: s["J"] for p in ("positive", "negative") for s in br[(p, "chicago")]}
        jl = {s["nyc_cl"]: s["J"] for p in ("positive", "negative") for s in br[(p, "la")]}
        ch = [f"{k[0]}/{k[1]}: NYC{s['nyc_cl']}->{s['partner']} (tied {'|'.join(map(str, s['tied']))})" for k in keys for s in br[k] if s["tied"]]
        r = {"record": "resolution", "top_n": top_n, "resolution_id": rid, "is_code_resolution": all(i == 0 for i in combo),
             "tie_choices": "; ".join(ch) if ch else "(no exact tie on this path)",
             "match_chicago": "|".join(f"{s['nyc_cl']}>{s['partner']}" for p in ("positive", "negative") for s in br[(p, "chicago")]),
             "match_la": "|".join(f"{s['nyc_cl']}>{s['partner']}" for p in ("positive", "negative") for s in br[(p, "la")])}
        for t in TAUS:
            ids = sorted(a for a in jc if jc[a] >= t and jl[a] >= t)
            r[f"n_universal_tau_{t:.2f}"] = len(ids); r[f"universal_nyc_ids_tau_{t:.2f}"] = ",".join(map(str, ids))
        rows.append(r); series.append(tuple(r[f"n_universal_tau_{t:.2f}"] for t in TAUS))
    return rows, n_tie, series


# ══════════════════════════════ worker tasks (no printing; plain python objects back) ══════════════════════════════
_E0 = {}


def _e0(city):
    if city not in _E0:
        meta, X = C.load_set(city, "seed42")
        _E0[city] = (meta[["polarity", "text_processed"]].copy(), X, meta["polarity"].values)
    return _E0[city]


def _payload(meta2, merged):
    """05's c-TF-IDF table (top_n=15; the function object every project script uses) -> ranked keyword lists + label counts."""
    kw = C.m05.extract_cluster_keywords_ctfidf(meta2, merged, text_col="text_processed", top_n=15)
    lists = {}
    for cl, g in kw.groupby("cluster"):
        g = g.sort_values("rank")
        assert g["rank"].tolist() == list(range(1, len(g) + 1)), "ranks with gaps"
        lists[int(cl)] = [str(x) for x in g["keyword"]]
    ids, cnt = np.unique(merged, return_counts=True)
    sizes = {int(i): int(c) for i, c in zip(ids, cnt)}
    assert all(sizes[int(c)] == int(s) for c, s in kw.groupby("cluster").cluster_size.first().items()), "size mismatch"
    pol = {int(c): str(v) for c, v in kw.groupby("cluster").polarity_majority.first().items()}
    assert set(pol.values()) <= {"positive", "negative"}, f"unexpected polarity_majority values {set(pol.values())}"
    return {"kw": lists, "size": sizes, "pol": pol}


def task_e3(seed, city):
    """Resample set `seed`: M6PM (runs/E3), AF (runs/E9 uniform alpha), M10 (CPU re-fit as 57 lines 126-138)."""
    meta, X = C.load_set(city, f"seed{seed}")
    pol_str = meta["polarity"].values
    pol = (pol_str == "positive").astype(int)
    meta2 = meta[["polarity", "text_processed"]]
    out = {"n": int(len(meta))}
    d6 = os.path.join(C.E3R, city, f"seed{seed}")
    lab = np.load(os.path.join(d6, "dasom_sbert_cluster_labels.npy")); W = C.m05.load_som_weights(os.path.join(d6, "dasom_sbert_model.pt"))
    pm, _, _ = merge(W, lab, pol, k_pos=5, k_neg=5); out["M6PM"] = _payload(meta2, pm)
    dm = os.path.join(C.BASE, "models", "E3", city, f"seed{seed}")          # the inputs 28 read: same arrays?
    f28 = [os.path.join(dm, x) for x in ("stage1_labels.npy", "som_weights.npy", "pol_int.npy")]
    out["same_inputs_as_28"] = (bool(np.array_equal(lab, np.load(f28[0])) and np.array_equal(W, np.load(f28[1]))
                                     and np.array_equal(pol, np.load(f28[2]).astype(int))) if all(map(os.path.exists, f28)) else None)
    da = os.path.join(C.BASE, "runs", "E9", city, f"seed{seed}", "no_attention_uniform_l2")
    lab = np.load(os.path.join(da, "dasom_sbert_uniAlpha_cluster_labels.npy")); W = C.m05.load_som_weights(os.path.join(da, "dasom_sbert_uniAlpha_model.pt"))
    pm, _, _ = merge(W, lab, pol, k_pos=5, k_neg=5); out["AF"] = _payload(meta2, pm)
    lab, W, _ = C.fit_m10(C.unit_rows(X), seed)                              # 26.fit_m10(Xn, seed, "M10_km")
    pm, _, _ = merge(W, lab, pol, k_pos=5, k_neg=5)
    out["M10"] = _payload(meta2, pm)
    out["M10"]["purity"] = float(C.m06.compute_metrics(X, pm, pol_str)["purity"])
    return out


def task_grid(model, city, G, seed):
    """Saved E12-3 merged labels (52) of one map with the E0 texts; also compares with the top-10 sets 52 saved (kw_K{k}.json)."""
    meta2, _, _ = _e0(city)
    wd = os.path.join(C.RUNS, "E12_3", model, city, f"G{G}", f"seed{seed}")
    out = {}
    for k in KS:
        p = os.path.join(wd, f"merged_K{k}.npy")
        if not os.path.exists(p):
            out[k] = None
            continue
        pm = np.load(p)
        assert len(pm) == len(meta2), f"{p}: {len(pm)} labels vs {len(meta2)} reviews"
        pay = _payload(meta2, pm)
        js = os.path.join(wd, f"kw_K{k}.json")
        pay["json_equal"] = None
        if os.path.exists(js):
            with open(js, encoding="utf-8") as f:
                saved = {int(c): set(v) for c, v in json.load(f).items()}
            pay["json_equal"] = bool(saved == {c: set(l[:10]) for c, l in pay["kw"].items()})
        out[k] = pay
    return out


def task_m10grid(G, city, seed):
    """38's M10 on the fixed E0 set: fit (38 lines 55-63), 05 merge for every K, PM purity with 06.compute_metrics (38 line 129)."""
    meta2, X, pol_str = _e0(city)
    pol = (pol_str == "positive").astype(int)
    lab, W, _ = m38.fit_m10(C.unit_rows(X), seed, G)
    out = {}
    for k in KS:
        pm, _, _ = merge(W, lab, pol, k_pos=k, k_neg=k)
        pay = _payload(meta2, pm)
        pay["purity"] = float(C.m06.compute_metrics(X, pm, pol_str)["purity"])
        out[k] = pay
    return out


_TASKS = {"e3": task_e3, "grid": task_grid, "m10grid": task_m10grid}


def _run_task(task):
    try:
        return task, _TASKS[task[0]](*task[1:])
    except Exception:
        return task, {"__error__": traceback.format_exc()}


def run_tasks(label, tasks, pool, t0, every):
    t = time.time(); res = {}
    it = map(_run_task, tasks) if pool is None else (f.result() for f in as_completed([pool.submit(_run_task, x) for x in tasks]))
    for i, (task, r) in enumerate(it, 1):
        res[task] = r
        if isinstance(r, dict) and "__error__" in r:
            print(f"  [{label}] task {task} FAILED:\n{r['__error__']}", flush=True)
        if i % every == 0 or i == len(tasks):
            print(f"  [{label}] {i}/{len(tasks)} tasks done ({(time.time() - t) / 60:.1f} min; script {(time.time() - t0) / 60:.1f} min)", flush=True)
    return res


def bad(x):
    return x is None or (isinstance(x, dict) and "__error__" in x)


# ══════════════════════════════ bookkeeping ══════════════════════════════
class Book:
    def __init__(self):
        self.rows, self.reg, self.diag, self.short, self.polmix = [], [], {}, [], []

    def add_run(self, site, model, sample, seed, grid, k, kwl, sizes, source, stored=None, pol_a=None):
        assert pol_a is not None, "rule A needs the polarity_majority of the keyword table (script 12's grouping)"
        res, d = defs_for(kwl, sizes, k, pol_a)
        mism = [f"{c} {cl}" for c in CITIES for cl in sorted(kwl[c]) if pol_a[c][cl] != ("positive" if cl <= k else "negative")]
        res_id = defs_for(kwl, sizes, k, None)[0] if mism else None      # rule A under the id grouping, only where the groupings differ
        if mism:
            dif = [f"N={n} tau {t:.2f}: {res[(n, r_, t)]} vs id grouping {res_id[(n, r_, t)]}" for (n, r_, t) in res
                   if r_ == "A_one_to_one" and res[(n, r_, t)] != res_id[(n, r_, t)]]
            self.polmix.append((site, model, grid, k, seed, mism, dif))
        ncl = "/".join(str(len(kwl[c])) for c in CITIES)
        for (n, rule, t), v in res.items():
            sv, sf = (stored or {}).get((n, rule, t), (None, ""))
            self.rows.append({"site": site, "model": model, "sample": sample, "seed": seed, "grid": grid, "K": f"{k}+{k}", "top_n": n,
                              "rule": rule, "tau": t, "n_universal": v, "n_clusters_per_city": ncl, "source": source,
                              "stored_value": sv, "stored_file": sf, "polarity_group_mismatch": len(mism),
                              "n_universal_id_grouping": res_id[(n, rule, t)] if (mism and rule == "A_one_to_one") else None})
        g = self.diag.setdefault(site, {"runs": 0, "nsets": 0, "short": {n: 0 for n in TOPNS}, "tie_runs": {n: 0 for n in TOPNS},
                                        "tie_runs_pos": {n: 0 for n in TOPNS}, "not_full_k": 0})
        g["runs"] += 1; g["nsets"] += d["nsets"]; g["not_full_k"] += int(any(len(kwl[c]) != 2 * k for c in CITIES))
        for n in TOPNS:
            g["short"][n] += d["short"][n]; g["tie_runs"][n] += int(d["ties"][n] > 0); g["tie_runs_pos"][n] += int(d["ties_pos"][n] > 0)
        self.short += [f"{site} {model} grid {grid} {k}+{k} seed {seed} {c} cluster {cl}: {len(l)} keywords"
                       for c in CITIES for cl, l in sorted(kwl[c].items()) if len(l) < max(TOPNS)]
        return res

    def add_reg(self, site, model, top_n, rule, tau, scope, stored_file, stored_column, n_cmp, n_eq, note=""):
        self.reg.append({"site": site, "model": model, "top_n": top_n, "rule": rule, "tau": tau, "scope": scope, "stored_file": stored_file,
                         "stored_column": stored_column, "n_runs_compared": int(n_cmp), "n_equal": int(n_eq),
                         "all_equal": bool(n_cmp > 0 and n_cmp == n_eq), "note": note})


# ══════════════════════════════ S1 ══════════════════════════════
def load_saved_clusters(city, top):
    """12.load_clusters (lines 43-53) with the cut as a parameter."""
    df = pd.read_csv(os.path.join(C.E0R, city, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8")
    out = []
    for cl, g in df.groupby("cluster"):
        g = g.sort_values("rank").head(top)
        out.append({"city": city, "cluster": int(cl), "polarity": g["polarity_majority"].iloc[0], "size": int(g["cluster_size"].iloc[0]),
                    "keywords": [str(x) for x in g["keyword"].tolist()], "kwset": set(str(x) for x in g["keyword"].tolist())})
    return out


def site_s1(B):
    site = SITE["S1"]
    print("\n=== S1 E0_seed42 (M6PM primary run; saved keyword tables, 15 ranks)", flush=True)
    c15 = {c: load_saved_clusters(c, 15) for c in CITIES}
    assert all(c15[c] == C.m12.load_clusters(c) for c in CITIES), "loader differs from 12.load_clusters"
    kwl = {c: {x["cluster"]: x["keywords"] for x in c15[c]} for c in CITIES}
    size_tab = {c: {x["cluster"]: x["size"] for x in c15[c]} for c in CITIES}
    pol_tab = {c: {x["cluster"]: x["polarity"] for x in c15[c]} for c in CITIES}
    n_na = sum(int(pd.read_csv(os.path.join(C.E0R, c, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8").keyword.isna().sum()) for c in CITIES)
    print(f"  saved tables: clusters per city {'/'.join(str(len(kwl[c])) for c in CITIES)}, ranks per cluster "
          f"{sorted({len(l) for c in CITIES for l in kwl[c].values()})}; loader == 12.load_clusters (same dict lists): True; "
          f"keywords that the CSV reader of 12 turns into NaN (tokens such as 'na' / 'null'): {n_na}")
    # (a) rebuild the saved table from the saved merged labels + texts with 05's function
    size_cnt, n_rows = {}, 0
    eq = {x: 0 for x in ("cluster", "rank", "keyword", "ctfidf_score", "polarity_majority", "polarity_ratio", "cluster_size")}
    prefix_ok = 0
    for c in CITIES:
        d = os.path.join(C.E0R, c)
        res = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_result.csv"), encoding="utf-8", usecols=["polarity", "text_processed", "cluster"])
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        assert len(res) == len(meta) and (res.polarity.values == meta.polarity.values).all() and \
            (res.text_processed.fillna("").values == meta.text_processed.fillna("").values).all(), f"{c}: result.csv is not aligned with hotel_preprocessed.csv"
        lab = res["cluster"].values
        reb = C.m05.extract_cluster_keywords_ctfidf(meta[["polarity", "text_processed"]], lab, text_col="text_processed", top_n=15).reset_index(drop=True)
        sav = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8", keep_default_na=False)
        assert len(reb) == len(sav), f"{c}: rebuilt table {len(reb)} rows vs saved {len(sav)}"
        n_rows += len(sav)
        for x in eq:
            eq[x] += int((reb[x].astype(str).values == sav[x].astype(str).values).sum()) if x in ("keyword", "polarity_majority") \
                else int(np.sum(reb[x].values == sav[x].values))
        r10 = C.m05.extract_cluster_keywords_ctfidf(meta[["polarity", "text_processed"]], lab, text_col="text_processed", top_n=10).reset_index(drop=True)
        prefix_ok += int(r10.equals(reb[reb["rank"] <= 10].reset_index(drop=True)))
        ids, cnt = np.unique(lab, return_counts=True)
        size_cnt[c] = {int(i): int(n) for i, n in zip(ids, cnt)}
    print("  rebuild of the saved keyword tables (saved merged labels + hotel_preprocessed.csv, 05 top_n=15): rows identical per column — "
          + ", ".join(f"{x} {v}/{n_rows}" for x, v in eq.items()))
    assert all(eq[x] == n_rows for x in ("cluster", "rank", "keyword", "polarity_majority", "cluster_size")), "rebuilt ranking != saved table"
    print(f"  ASSERT passed: rebuilt (cluster, rank, keyword, polarity_majority, cluster_size) == saved table in all {n_rows} rows")
    print(f"  top_n=10 call == rank <= 10 rows of the top_n=15 call (whole frame): {prefix_ok}/3 cities")
    # (b) grouping used by rule A: table (12) vs merged id / label count (this script, other samples)
    n_cl = sum(len(pol_tab[c]) for c in CITIES)
    same_pol = sum(int(pol_tab[c][cl] == ("positive" if cl <= 5 else "negative")) for c in CITIES for cl in pol_tab[c])
    same_size = sum(int(size_tab[c][cl] == size_cnt[c].get(cl)) for c in CITIES for cl in size_tab[c])
    size_ties = sum(len(v) - len(set(v)) for v in ([size_tab["nyc"][cl] for cl in size_tab["nyc"] if pol_tab["nyc"][cl] == p] for p in ("positive", "negative")))
    print(f"  grouping check: polarity_majority == (id <= 5) in {same_pol}/{n_cl} clusters; cluster_size == label count in {same_size}/{n_cl}; "
          f"NYC clusters with equal size inside a polarity group: {size_ties}")
    same_tri = 0
    for n in TOPNS:
        s = top_sets(kwl, n)
        ra_tab, _ = rule_a(s, size_tab, pol_tab)
        ra_id, _ = rule_a(s, size_cnt, pol_by_id(s, 5))
        same_tri += int(ra_tab == ra_id)
    print(f"  rule A with (polarity_majority, cluster_size) == rule A with (id <= 5, label count): identical triples and J for {same_tri}/2 top-N")
    # (c) regression: rule A / N=15 vs E7_theme_matching.csv and E7_tau_sensitivity.csv
    s15 = top_sets(kwl, 15)
    ra, _ = rule_a(s15, size_tab, pol_tab)
    mine = pd.DataFrame([{"polarity": r["polarity"], "nyc_cl": r["nyc_cl"], "chicago_cl": r["chicago_cl"], "la_cl": r["la_cl"],
                          "J_nyc_chi": round(r["jc"], 3), "J_nyc_la": round(r["jl"], 3), "J_chi_la": round(r["jcl"], 3),
                          "mean_jaccard": round(float(np.mean([r["jc"], r["jl"], r["jcl"]])), 3),
                          "universal": bool(r["jc"] >= C.TAU and r["jl"] >= C.TAU),
                          "shared_keywords": ", ".join(sorted(s15["nyc"][r["nyc_cl"]] & s15["chicago"][r["chicago_cl"]] & s15["la"][r["la_cl"]])),
                          "nyc_top": ", ".join(kwl["nyc"][r["nyc_cl"]][:6])} for r in ra])
    e7m = rd(F_E7M); e7m["shared_keywords"] = e7m["shared_keywords"].fillna("")
    same_len = len(mine) == len(e7m)
    cmp = {col: (int((mine[col].values == e7m[col].values).sum()) if same_len else 0) for col in mine.columns}
    tri = int(((mine[["polarity", "nyc_cl", "chicago_cl", "la_cl"]].values == e7m[["polarity", "nyc_cl", "chicago_cl", "la_cl"]].values).all(axis=1)).sum()) if same_len else 0
    exact = same_len and all(v == len(e7m) for v in cmp.values())
    det = (f"rows {len(mine)} vs {len(e7m)} stored; triples in the same row order {tri}/{len(e7m)}; "
           + "; ".join(f"{col} {cmp[col]}/{len(e7m)}" for col in ("J_nyc_chi", "J_nyc_la", "J_chi_la", "mean_jaccard", "universal", "shared_keywords", "nyc_top")))
    print(f"  regression rule A / N=15 vs {F_E7M}: {'EXACT' if exact else 'NOT EXACT'} — {det}")
    n15 = n_univ(ra, C.TAU)
    B.add_reg(site, "M6PM", 15, "A_one_to_one", "0.15", "E0 primary, 10x10, 5+5, 1 run (10 matched rows)", F_E7M, "universal (number of True rows)",
              1, int(n15 == int(e7m.universal.sum()) and exact), "whole table: " + det)
    e7t = rd(F_E7T); e7t = e7t[e7t.matching == "greedy"].set_index("tau")
    n_code = n_ids = n_mean = 0
    stored = {}
    for t in TAUS:
        ids = ",".join(str(r["nyc_cl"]) for r in sorted(ra, key=lambda r: r["nyc_cl"]) if r["jc"] >= t and r["jl"] >= t)
        n_code += int(n_univ(ra, t) == int(e7t.loc[t, "n_universal_code_criterion"]))
        n_ids += int(ids == str(e7t.loc[t, "universal_nyc_ids"]))
        n_mean += int(sum(1 for r in ra if float(np.mean([r["jc"], r["jl"], r["jcl"]])) >= t) == int(e7t.loc[t, "n_universal_mean_criterion"]))
        stored[(15, "A_one_to_one", t)] = (int(e7t.loc[t, "n_universal_code_criterion"]), F_E7T + ("; " + F_E7M if t == C.TAU else ""))
    print(f"  regression rule A / N=15 vs {F_E7T} (matching = greedy): n_universal_code_criterion {n_code}/4 tau, universal_nyc_ids {n_ids}/4, "
          f"n_universal_mean_criterion (mean of the three J >= tau; not one of the four definitions) {n_mean}/4")
    B.add_reg(site, "M6PM", 15, "A_one_to_one", "0.10|0.15|0.20|0.25", "E0 primary, 10x10, 5+5, 1 run x 4 tau", F_E7T,
              "n_universal_code_criterion (rows matching = greedy)", 4, n_code,
              f"universal_nyc_ids equal {n_ids}/4; n_universal_mean_criterion equal {n_mean}/4; the hungarian rows are a third matching, not recomputed here")
    # (d) rows: rule A as 12 computes it (table grouping); rule B by merged id (as every rule-B script)
    res = B.add_run(site, "M6PM", "E0_primary_set", 42, 10, 5, kwl, size_tab, "saved_keywords", stored, pol_a=pol_tab)
    print("  counts (tau 0.10 / 0.15 / 0.20 / 0.25): " + "; ".join(
        f"rule {rule[0]} N={n}: " + "/".join(str(res[(n, rule, t)]) for t in TAUS) for rule in RULES for n in TOPNS))
    # (e) exact ties of the greedy loop and every resolution
    tie_rows = []
    for n in TOPNS:
        s = top_sets(kwl, n)
        rows, n_tie, series = tie_table(s, size_tab, pol_tab, n)
        code = [r for r in rows if r["record"] == "resolution" and r["is_code_resolution"]]
        assert len(code) == 1 and all(code[0][f"n_universal_tau_{t:.2f}"] == res[(n, "A_one_to_one", t)] for t in TAUS), "code resolution != rule A"
        tie_rows += rows
        print(f"  rule A / N={n}: exact ties {n_tie}" + "".join(
            f" [{r['polarity']} NYC{r['nyc_cl']} -> {r['partner_city']} {r['tied_partners']} at J={r['J']:.4f}, step {r['step']}"
            f"{', after ' + r['prior_assignments_in_chain'] if r['prior_assignments_in_chain'] else ''}{'' if r['on_code_path'] else ' (off the code path)'}]"
            for r in rows if r["record"] == "tie")
            + f"; resolutions {len(series)}; tau series: " + ", ".join(
            "/".join(map(str, sr)) + (" (as coded)" if i == 0 else "") for i, sr in enumerate(series)))
    return pd.DataFrame(tie_rows)


# ══════════════════════════════ S2 / S3 / S4 ══════════════════════════════
def site_s2(B, pool, t0):
    print("\n=== S2 E3_resample (sets 0-19; M6PM / AF saved labels, M10 CPU re-fit) + S3 E10_armA_seed0 + S4 E11_M10_seed0", flush=True)
    res = run_tasks("S2", [("e3", s, c) for s in range(20) for c in CITIES], pool, t0, 6)
    st57 = rd(F_57)
    st57 = st57[st57.seed_system.str.startswith("resample")]
    st57 = {(r.model, int(r.seed)): int(r.n_universal) for r in st57.itertuples()}
    st28 = rd(F_28); st28 = st28[st28.section == "per_seed_universal"]
    st28 = {int(r.seed): int(r.n_universal) for r in st28.itertuples()}
    e11 = rd(F_E11S)
    e11 = e11[(e11.condition == "M10_km") & (e11.stage.astype(str).str.upper().str.startswith("PM"))].set_index(["city", "seed"]).purity
    ok_seeds = [s for s in range(20) if not any(bad(res[("e3", s, c)]) for c in CITIES)]
    if len(ok_seeds) < 20:
        print(f"  NOT COMPUTED (task failure): resample sets {sorted(set(range(20)) - set(ok_seeds))} — no rows are written for them")
    same28 = [res[("e3", s, c)]["same_inputs_as_28"] for s in ok_seeds for c in CITIES]
    print(f"  M6PM inputs: runs/E3 labels / SOM weights / polarity == the models/E3 arrays script 28 read in {sum(1 for x in same28 if x)}/"
          f"{sum(1 for x in same28 if x is not None)} city-seeds" + (f" ({sum(1 for x in same28 if x is None)} without models/E3 files)" if any(x is None for x in same28) else ""))
    pur_ok = sum(int(abs(res[("e3", s, c)]["M10"]["purity"] - float(e11[(c, s)])) < 1e-4) for s in ok_seeds for c in CITIES)
    m10_accept = (len(ok_seeds) == 20 and pur_ok == 60)
    print(f"  M10 acceptance (57's test): re-fit PM purity == {F_E11S} (M10_km, PM) within 1e-4 in {pur_ok}/{3 * len(ok_seeds)} city-seeds -> "
          f"{'ACCEPTED' if m10_accept else 'NOT ACCEPTED: no M10 rows are written for S2 / S4'}")
    got = {}
    for model in ("M6PM", "AF", "M10"):
        if model == "M10" and not m10_accept:
            B.add_reg(SITE["S2"], "M10", 10, "B_reuse", "0.15", "resample sets 0-19, 10x10, 5+5", F_57, "n_universal (seed_system = resample)", 0, 0,
                      f"re-fit NOT accepted (purity equal in {pur_ok}/60 city-seeds) - nothing written")
            continue
        n_eq57 = n_eq28 = 0
        for s in ok_seeds:
            kwl = {c: res[("e3", s, c)][model]["kw"] for c in CITIES}
            sizes = {c: res[("e3", s, c)][model]["size"] for c in CITIES}
            polm = {c: res[("e3", s, c)][model]["pol"] for c in CITIES}
            files = F_57 + ("; " + F_28 if model == "M6PM" else "")
            stored = {(10, "B_reuse", C.TAU): (st57[(model, s)], files)} if (model, s) in st57 else {}
            r = B.add_run(SITE["S2"], model, f"E3_resample_set_{s}", s, 10, 5, kwl, sizes, "cpu_refit" if model == "M10" else "saved_labels", stored, pol_a=polm)
            v = r[(10, "B_reuse", C.TAU)]; got[(model, s)] = (kwl, sizes, v, polm, r)
            n_eq57 += int(v == st57.get((model, s)))
            n_eq28 += int(model == "M6PM" and v == st28.get(s))
        B.add_reg(SITE["S2"], model, 10, "B_reuse", "0.15", "resample sets 0-19, 10x10, 5+5", F_57, "n_universal (seed_system = resample)",
                  len(ok_seeds), n_eq57, f"M10 = CPU re-fit; PM purity == {F_E11S} within 1e-4 in {pur_ok}/60 city-seeds" if model == "M10" else "")
        if model == "M6PM":
            B.add_reg(SITE["S2"], model, 10, "B_reuse", "0.15", "resample sets 0-19, 10x10, 5+5", F_28, "n_universal (section = per_seed_universal)",
                      len(ok_seeds), n_eq28, f"script 28 read models/E3 arrays; identical to the runs/E3 arrays in {sum(1 for x in same28 if x)}/{len(same28)} city-seeds; "
                      f"{F_57} and {F_28} agree with each other in {sum(int(st57.get(('M6PM', s)) == st28.get(s)) for s in range(20))}/20 seeds")
        print(f"  {model}: rule B / N=10 == {F_57} in {n_eq57}/{len(ok_seeds)} sets" + (f"; == {F_28} in {n_eq28}/{len(ok_seeds)}" if model == "M6PM" else ""))
        if model == "M6PM" and len(ok_seeds) == 20:       # the summary row of 28: distribution (like for like) and the seed-42 position (definition mix)
            us = rd(F_28); us = us[us.section == "universal_summary"].iloc[0]
            b10 = np.array([got[("M6PM", s_)][4][(10, "B_reuse", C.TAU)] for s_ in range(20)])
            a15 = np.array([got[("M6PM", s_)][4][(15, "A_one_to_one", C.TAU)] for s_ in range(20)])
            eqs = [round(float(b10.mean()), 2) == float(us.e3_mean), round(float(b10.std(ddof=1)), 2) == float(us.e3_sd),
                   int(b10.min()) == int(us.e3_min), int(b10.max()) == int(us.e3_max)]
            e0 = {(r_["top_n"], r_["rule"]): r_["n_universal"] for r_ in B.rows if r_["site"] == SITE["S1"] and abs(r_["tau"] - C.TAU) < 1e-9}
            mix = (f"DEFINITION MIX in the stored row: seed42_value {us.seed42_value:g} is the E7 count (rule A / N=15; hard-coded in 28 line 88) while the "
                   f"distribution is rule B / N=10; the stored percentile_of_seed42 {us.percentile_of_seed42:g} = share of the 20 rule-B / N=10 values <= 7 "
                   f"(recomputed {100 * float((b10 <= 7).mean()):g}). Not counted as reproduced or failed.")
            if e0:
                v_b, v_a = e0[(10, "B_reuse")], e0[(15, "A_one_to_one")]
                mix += (f" Like for like — rule B / N=10: seed 42 = {v_b}; resample sets below / equal / above: {int((b10 < v_b).sum())} / "
                        f"{int((b10 == v_b).sum())} / {int((b10 > v_b).sum())} (share <= {v_b}: {100 * float((b10 <= v_b).mean()):g} %). "
                        f"Rule A / N=15: seed 42 = {v_a}; resample sets min {int(a15.min())}, max {int(a15.max())}, mean {a15.mean():.2f}; "
                        f"sets reaching {v_a}: {int((a15 >= v_a).sum())} of 20.")
            B.add_reg(SITE["S2"], "M6PM", 10, "B_reuse", "0.15", "universal_summary row: e3_mean / e3_sd / e3_min / e3_max of the 20 resample sets", F_28,
                      "e3_mean, e3_sd, e3_min, e3_max (section = universal_summary)", 4, sum(map(int, eqs)), mix)
            print(f"  {F_28} universal_summary: mean / sd / min / max reproduced {sum(map(int, eqs))}/4. " + mix)
    # S3 / S4 = the AF / M10 runs of resample set 0 (23 and 26: PRIMARY = 0, same artefacts / fit, 5+5, top_n=15 table cut at rank <= 10)
    for key, model, f, cols, label in (("S3", "AF", F_E10, ("armA_cluster", "chicago_match", "la_match", "j_chicago", "j_la"), "E10 cross_city rows"),
                                       ("S4", "M10", F_E11T, ("nyc_cl", "chicago_match", "la_match", "j_chicago", "j_la"), "E11_M10_themes rows")):
        if (model, 0) not in got:
            print(f"  {SITE[key]}: NOT COMPUTED (the {model} run of resample set 0 is not available) — nothing written")
            continue
        kwl, sizes, v, polm, _ = got[(model, 0)]
        st = rd(f)
        if key == "S3":
            st = st[st.type == "cross_city"]
        st = st.reset_index(drop=True)
        rb = rule_b(top_sets(kwl, 10), 5)
        same = len(rb) == len(st)
        n_row = sum(int(int(st.loc[i, cols[0]]) == r["nyc_cl"] and int(st.loc[i, cols[1]]) == r["chicago_cl"] and int(st.loc[i, cols[2]]) == r["la_cl"]
                        and float(st.loc[i, cols[3]]) == round(r["jc"], 3) and float(st.loc[i, cols[4]]) == round(r["jl"], 3)
                        and bool(st.loc[i, "universal"]) == bool(r["jc"] >= C.TAU and r["jl"] >= C.TAU)) for i, r in enumerate(rb)) if same else 0
        sv = int(st.universal.astype(bool).sum())
        B.add_run(SITE[key], model, "E3_resample_set_0", 0, 10, 5, kwl, sizes, "cpu_refit" if model == "M10" else "saved_labels",
                  {(10, "B_reuse", C.TAU): (sv, f)}, pol_a=polm)
        B.add_reg(SITE[key], model, 10, "B_reuse", "0.15", "resample set 0 (PRIMARY = 0), 10x10, 5+5, 1 run", f,
                  "universal (number of True rows" + (", type = cross_city)" if key == "S3" else ")"), 1, int(v == sv),
                  f"same sample / seed / merge as S2 {model} set 0 (identical keyword sets); stored rows reproduced (nyc id, both partners, both J at 3 dp, flag): {n_row}/{len(st)}")
        print(f"  {SITE[key]} ({model}, set 0): rule B / N=10 = {v}, stored {sv}/{len(st)} in {f}; {label} reproduced {n_row}/{len(st)}")


# ══════════════════════════════ S5 ══════════════════════════════
def stored_grid(gk, model, G, k, seed):
    q = gk[(gk.model == model) & (gk.grid == G) & (gk.K == f"{k}+{k}") & (gk.seed == seed)]
    return q


def site_s5(B, pool, t0, gk, st57i):
    print("\n=== S5 E12_3_grid (AF, M6PM; saved merged labels of 52, E0 texts)", flush=True)
    tasks = [("grid", m, c, G, s) for m in ("AF", "M6PM") for G in (6, 10, 15) for s in SEEDS_DASOM_GRID for c in CITIES]
    res = run_tasks("S5", tasks, pool, t0, 15)
    for model in ("AF", "M6PM"):
        n_cmp = n_eq = n_js = n_js_eq = n_cells = n_incons = 0
        missing = []
        n57 = e57 = 0
        for G in (6, 10, 15):
            for seed in SEEDS_DASOM_GRID:
                per = {c: res[("grid", model, c, G, seed)] for c in CITIES}
                for k in KS:
                    if any(bad(per[c]) or per[c][k] is None for c in CITIES):
                        missing.append(f"G{G}/seed{seed}/K{k}")
                        continue
                    kwl = {c: per[c][k]["kw"] for c in CITIES}; sizes = {c: per[c][k]["size"] for c in CITIES}
                    for c in CITIES:
                        if per[c][k]["json_equal"] is not None:
                            n_js += 1; n_js_eq += int(per[c][k]["json_equal"])
                    q = stored_grid(gk, model, G, k, seed)
                    vals = sorted(set(int(x) for x in q.universal_themes.dropna()))
                    n_incons += int(len(vals) > 1)
                    stored = {(10, "B_reuse", C.TAU): (vals[0], F_GK)} if len(vals) == 1 else {}
                    r = B.add_run(SITE["S5"], model, "E0_primary_set", seed, G, k, kwl, sizes, "saved_labels", stored,
                                  pol_a={c: per[c][k]["pol"] for c in CITIES})
                    n_cells += 1
                    if len(vals) == 1:
                        n_cmp += 1; n_eq += int(r[(10, "B_reuse", C.TAU)] == vals[0])
                    if G == 10 and k == 5 and (model, seed) in st57i:
                        n57 += 1; e57 += int(r[(10, "B_reuse", C.TAU)] == st57i[(model, seed)])
        note = f"cells with saved labels in all three cities: {n_cells}; top-10 sets recomputed from merged_K*.npy == the kw_K*.json 52 saved in {n_js_eq}/{n_js} (cell, city)"
        if missing:
            note += f"; NOT COMPUTED (a merged_K file is missing): {', '.join(missing)}"
        if n_incons:
            note += f"; {n_incons} cells whose three city rows hold different stored universal_themes (not compared)"
        B.add_reg(SITE["S5"], model, 10, "B_reuse", "0.15", "grids 6/10/15 x K 3+3..8+8 x init seeds 42,0,1,2,3 (E0 sets)", F_GK, "universal_themes", n_cmp, n_eq, note)
        B.add_reg(SITE["S5"], model, 10, "B_reuse", "0.15", "10x10, 5+5, init seeds 42,0,1,2,3 (E0 sets)", F_57, "n_universal (seed_system = init; copied from E12_3_gridK_metrics.csv by 57)", n57, e57, "")
        print(f"  {model}: rule B / N=10 == {F_GK} universal_themes in {n_eq}/{n_cmp} cells; {note}; == init rows of {F_57} in {e57}/{n57}")


# ══════════════════════════════ S6 ══════════════════════════════
def site_s6(B, pool, t0, gk, st57i, budget_min):
    print("\n=== S6 E12_3_grid_M10 (M10 CPU re-fit on the fixed E0 sets, 21 init seeds x 3 cities per grid)", flush=True)
    status, t10 = {}, None
    for G in M10_GRIDS:
        el = (time.time() - t0) / 60
        if G != 10:
            est = t10 * {6: 1.0, 8: 1.0, 12: 1.6, 15: 2.2}[G]
            if el + est > budget_min:
                status[G] = f"not computed (run-time budget: {el:.1f} min elapsed + about {est:.1f} min estimated > {budget_min:g} min)"
                print(f"  grid {G}x{G}: SKIPPED — {status[G]}", flush=True)
                B.add_reg(SITE["S6"], "M10", 10, "B_reuse", "0.15", f"grid {G}x{G}, K 3+3..8+8, 21 init seeds (E0 sets)", F_GK, "universal_themes", 0, 0, status[G])
                continue
            print(f"  grid {G}x{G}: {el:.1f} min elapsed + about {est:.1f} min estimated <= {budget_min:g} min -> run", flush=True)
        tg = time.time()
        res = run_tasks(f"S6 G{G}", [("m10grid", G, c, s) for s in SEEDS_M10_GRID for c in CITIES], pool, t0, 9)
        if G == 10:
            t10 = (time.time() - tg) / 60
        if any(bad(r) for r in res.values()):
            status[G] = "not computed (task failure)"
            print(f"  grid {G}x{G}: NOT COMPUTED (task failure) — nothing written", flush=True)
            B.add_reg(SITE["S6"], "M10", 10, "B_reuse", "0.15", f"grid {G}x{G}, K 3+3..8+8, 21 init seeds (E0 sets)", F_GK, "universal_themes", 0, 0, status[G])
            continue
        cells, n_u = [], 0
        n_p = n_pc = 0
        for seed in SEEDS_M10_GRID:
            for k in KS:
                kwl = {c: res[("m10grid", G, c, seed)][k]["kw"] for c in CITIES}; sizes = {c: res[("m10grid", G, c, seed)][k]["size"] for c in CITIES}
                q = stored_grid(gk, "M10", G, k, seed)
                vals = sorted(set(int(x) for x in q.universal_themes.dropna()))
                u10 = n_univ(rule_b(top_sets(kwl, 10), k), C.TAU)
                n_u += int(len(vals) == 1 and u10 == vals[0])
                for c in CITIES:
                    sp = q[q.city == c].merged_purity
                    n_pc += 1; n_p += int(len(sp) == 1 and abs(res[("m10grid", G, c, seed)][k]["purity"] - float(sp.iloc[0])) < 1e-4)
                cells.append((seed, k, kwl, sizes, vals, {c: res[("m10grid", G, c, seed)][k]["pol"] for c in CITIES}))
        accept = (n_u == len(cells) and n_p == n_pc)
        n57 = e57 = 0
        if accept:
            for seed, k, kwl, sizes, vals, polm in cells:
                r = B.add_run(SITE["S6"], "M10", "E0_primary_set", seed, G, k, kwl, sizes, "cpu_refit", {(10, "B_reuse", C.TAU): (vals[0], F_GK)}, pol_a=polm)
                if G == 10 and k == 5 and ("M10", seed) in st57i:
                    n57 += 1; e57 += int(r[(10, "B_reuse", C.TAU)] == st57i[("M10", seed)])
        status[G] = ("computed, ACCEPTED" if accept else "computed, NOT ACCEPTED (nothing written)") + \
            f": rule B / N=10 == stored universal_themes in {n_u}/{len(cells)} (K, seed) cells, PM purity within 1e-4 in {n_p}/{n_pc} (city, K, seed) cells"
        B.add_reg(SITE["S6"], "M10", 10, "B_reuse", "0.15", f"grid {G}x{G}, K 3+3..8+8, 21 init seeds (E0 sets)", F_GK, "universal_themes", len(cells), n_u,
                  f"CPU re-fit (38.fit_m10); PM purity == merged_purity within 1e-4 in {n_p}/{n_pc} (city, K, seed) cells; "
                  + ("accepted" if accept else "NOT accepted - no rows written for this grid"))
        if accept and G == 10:
            B.add_reg(SITE["S6"], "M10", 10, "B_reuse", "0.15", "10x10, 5+5, 21 init seeds (E0 sets)", F_57,
                      "n_universal (seed_system = init; copied from E12_3_gridK_metrics.csv by 57)", n57, e57, "")
        print(f"  grid {G}x{G}: {status[G]} ({(time.time() - tg) / 60:.1f} min)", flush=True)
    return status


# ══════════════════════════════ main ══════════════════════════════
def write_own(df, out_dir, name):
    """The only write path of this script: one of its own four file names, atomically."""
    assert name in OWN, f"refusing to write {name}: not one of this script's outputs"
    p = os.path.join(out_dir, name)
    df.to_csv(p + ".tmp", index=False, encoding="utf-8")
    os.replace(p + ".tmp", p)
    print(f"[out] {p} ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-min", type=float, default=90.0)
    ap.add_argument("--sites", default="S1,S2,S5,S6", help="subset of S1,S2,S5,S6 (S3 / S4 come with S2); a subset needs --out-dir")
    ap.add_argument("--out-dir", default=C.OUT)
    args = ap.parse_args()
    sites = [x.strip().upper() for x in args.sites.split(",") if x.strip()]
    assert set(sites) <= {"S1", "S2", "S5", "S6"}, "sites: S1,S2,S5,S6"
    out_dir = os.path.abspath(os.path.join(_CWD0, args.out_dir))
    assert os.path.isdir(out_dir), f"output folder does not exist (it is never created here): {out_dir}"
    official = os.path.normcase(out_dir) == os.path.normcase(os.path.abspath(C.OUT))
    assert not (official and set(sites) != {"S1", "S2", "S5", "S6"}), "a partial run (--sites) must not write into outputs/E12; give --out-dir"
    t0 = time.time()
    import sklearn, scipy, minisom
    print(f"[C6] python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, scipy {scipy.__version__}; "
          f"thread cap {os.environ['OMP_NUM_THREADS']} per process, {args.workers} worker process(es); sites {sites}; out {out_dir}", flush=True)
    B = Book()
    gk = rd(F_GK)
    st57 = rd(F_57); st57 = st57[st57.seed_system.str.startswith("init")]
    st57i = {(r.model, int(r.seed)): int(r.n_universal) for r in st57.itertuples()}
    incons = int((gk.groupby(["model", "grid", "K", "seed"]).universal_themes.nunique() > 1).sum())
    print(f"[C6] {F_GK}: {len(gk)} rows; (model, grid, K, seed) cells whose city rows hold different universal_themes: {incons}")
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) if args.workers > 1 else None
    ties, status = None, {}
    try:
        if "S1" in sites:
            ties = site_s1(B)
        if "S2" in sites:
            site_s2(B, pool, t0)
        if "S5" in sites:
            site_s5(B, pool, t0, gk, st57i)
        if "S6" in sites:
            status = site_s6(B, pool, t0, gk, st57i, args.budget_min)
    finally:
        if pool is not None:
            pool.shutdown()
    # ── assemble ──
    order = {v: i for i, v in enumerate(SITE.values())}
    by = pd.DataFrame(B.rows)
    by["_s"] = by.site.map(order); by["_k"] = by.K.str.split("+").str[0].astype(int)
    by = by.sort_values(["_s", "model", "grid", "_k", "seed", "top_n", "rule", "tau"], kind="mergesort").drop(columns=["_s", "_k"]).reset_index(drop=True)
    by["stored_value"] = pd.array([None if pd.isna(v) else int(v) for v in by.stored_value], dtype="Int64")   # empty = not this row's definition
    by["n_universal_id_grouping"] = pd.array([None if pd.isna(v) else int(v) for v in by.n_universal_id_grouping], dtype="Int64")
    assert not by.duplicated(["site", "model", "sample", "seed", "grid", "K", "top_n", "rule", "tau"]).any()
    sm = by.groupby(["site", "model", "grid", "K", "top_n", "rule", "tau"], sort=False).n_universal.agg(
        n_runs="count", mean="mean", sd=lambda x: x.std(ddof=1), min="min", max="max").reset_index()
    sm["mean"] = sm["mean"].round(4); sm["sd"] = sm["sd"].round(4)
    m10note = ""
    if "S6" in sites:
        done = [G for G in M10_GRIDS if status.get(G, "").startswith("computed, ACCEPTED")]
        m10note = ("M10 CPU re-fit; grids written in this run: " + (", ".join(f"{G}x{G}" for G in done) if done else "none") + " | "
                   + " | ".join(f"{G}x{G}: {status.get(G, 'not reached')}" for G in M10_GRIDS))
    sm["note"] = np.where(sm.site == SITE["S6"], m10note, "")
    reg = pd.DataFrame(B.reg)
    # ── console summary ──
    print("\n=== REGRESSION (stored number vs its own definition)")
    print(reg.drop(columns=["note"]).to_string(index=False))
    print("  notes:")
    for r in reg.itertuples():
        if r.note:
            print(f"   - {r.site} {r.model} [{r.stored_file}] {r.note}")
    bad_reg = reg[(reg.n_runs_compared > 0) & ~reg.all_equal]
    no_cmp = reg[reg.n_runs_compared == 0]
    print(f"  stored counts reproduced under their own definition: {int(reg.n_equal.sum())}/{int(reg.n_runs_compared.sum())} comparisons in {len(reg)} rows; "
          f"rows NOT fully reproduced: {len(bad_reg)}" + ("" if bad_reg.empty else " -> " + "; ".join(f"{r.site}/{r.model}/{r.stored_file} {r.n_equal}/{r.n_runs_compared}" for r in bad_reg.itertuples()))
          + f"; rows without any comparison (not computed): {len(no_cmp)}" + ("" if no_cmp.empty else " -> " + "; ".join(f"{r.site}/{r.model}/{r.scope}" for r in no_cmp.itertuples())))
    print("\n=== DIAGNOSTICS per site (runs; cluster keyword sets; sets with fewer than N positive-score keywords; runs where the rule-A path met an exact tie; runs with a city below 2K clusters)")
    for s, g in B.diag.items():
        print(f"  {s}: runs {g['runs']}, cluster sets {g['nsets']}, short sets N=10: {g['short'][10]}, N=15: {g['short'][15]}; "
              f"rule-A exact tie on the code path N=10: {g['tie_runs'][10]} runs (tie at J > 0: {g['tie_runs_pos'][10]}), "
              f"N=15: {g['tie_runs'][15]} runs (tie at J > 0: {g['tie_runs_pos'][15]}); runs with fewer than 2K clusters in a city: {g['not_full_k']}")
    print(f"  clusters with fewer than {max(TOPNS)} positive-score keywords (they keep the smaller set): {len(B.short)}")
    for x in B.short[:40]:
        print("   -", x)
    if len(B.short) > 40:
        print(f"   ... and {len(B.short) - 40} more")
    print(f"\n=== RULE A GROUPING: runs in which a cluster's polarity_majority (script 12's grouping, used here) differs from its id group: {len(B.polmix)}; "
          f"runs in which a rule-A count differs between the two groupings: {sum(1 for x in B.polmix if x[6])}")
    for site_, model_, grid_, k_, seed_, mism_, dif_ in B.polmix:
        print(f"   - {site_} {model_} grid {grid_} {k_}+{k_} seed {seed_}: clusters {', '.join(mism_)}; " + ("counts differ — " + "; ".join(dif_) if dif_ else "rule-A counts identical"))
    if "S6" in sites:
        print("\n=== M10 GRIDS (S6)")
        for G in M10_GRIDS:
            print(f"  {G}x{G}: {status.get(G, 'not reached')}")
    print("\n=== SUMMARY at tau = 0.15: mean (sd, ddof=1) [n runs] per definition")
    q = sm[sm.tau == C.TAU].copy()
    q["cell"] = [f"{m:.2f}" + (f" ({s:.2f})" if s == s else "") for m, s in zip(q["mean"], q["sd"])]
    q["def"] = q.rule.str[0] + "/N" + q.top_n.astype(str)
    lines = []
    for key, g in q.groupby(["site", "model", "grid", "K", "n_runs"], sort=False):      # same order as the summary file
        cell = dict(zip(g["def"], g["cell"]))
        lines.append({**dict(zip(["site", "model", "grid", "K", "n_runs"], key)), **{d: cell.get(d, "") for d in ("A/N15", "A/N10", "B/N10", "B/N15")}})
    print(pd.DataFrame(lines).to_string(index=False))
    # ── write (own four files only) ──
    print()
    write_own(by, out_dir, OWN[0]); write_own(sm, out_dir, OWN[1]); write_own(reg, out_dir, OWN[2])
    if ties is not None:
        for col in ["step", "nyc_cl", "code_takes", "resolution_id"] + [f"n_universal_tau_{t:.2f}" for t in TAUS]:
            ties[col] = pd.array([None if pd.isna(v) else int(v) for v in ties[col]], dtype="Int64")   # integers stay integers next to empty cells
        write_own(ties, out_dir, OWN[3])
    else:
        print(f"[out] {OWN[3]} NOT written (S1 was not run)")
    print(f"[DONE] C6 theme definitions — run time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
