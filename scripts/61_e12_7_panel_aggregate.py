"""
61_e12_7_panel_aggregate.py  —  E12-7 §5: aggregation of the boundary panel (round 3). Analysis plan fixed before rating.
=========================================================================================================================
No decision rule: the round-2 rule on the recommended configuration is not reopened; results are reported whatever their direction.

GATE (all must hold, otherwise the script stops before any statistic):
  * design freeze (62) exists and no pinned file changed: item table, rater orders, distributed workbooks, round-2 baseline, scripts
  * for every rater: exactly one active receipt; SHA-256 of the stored workbook == receipt == extraction manifest
  * the stored workbook passes the strict validation of scripts/60 again, and the session log row is complete
  * the ratings that are aggregated are parsed HERE from the very bytes that were hashed; panel3_responses_rK.csv must be
    identical to them and to the hash in the manifest (a response file edited after extraction stops the run)

AGGREGATION (keyed by code P/Q; the key file is not opened in this stage):
  agreement         Fleiss kappa of the labels, ICC(2,k) and ICC(2,1) per scale — the functions of scripts/50
  anchor            the same rater's round-3 minus round-2 rating on the 12 anchor items x 4 raters: mean, mean absolute
                    difference, share identical, per scale; share of identical labels
  session shift s   anchor item mean (round 3) − the same item's mean (round 2), per scale; bootstrap 95% CI over the 12 items
  main analysis     per code: boundary item mean (round 3) − random item mean of the same cluster (round 2), 30 paired clusters,
                    per scale: paired bootstrap 95% CI (10,000, seed 42), Wilcoxon signed-rank (same call as round 2), d_z;
                    robustness rows: Pratt zero handling, exact conditional p (sign-flip distribution with tied ranks)
  corrected         main difference − s, CI from resampling the 30 pairs and the 12 anchors independently — EXPLORATORY; the
                    interval is approximate (6 of the 30 round-2 partners are also anchors; the same raters enter both)
  model comparison  code P − code Q on the 30 + 30 boundary items: cluster bootstrap CI, Mann–Whitney U, Cliff's delta — DESCRIPTIVE
  order             slope of the presentation index, crossed random intercepts for rater and item (plus a rater-only model)
FREEZE, THEN KEY: the complete table is saved, a frozen copy E12_7_panel_stats_blind.csv is written and its SHA-256 logged;
ONLY THEN the key is read (the time is logged BEFORE the file is opened) and the rows of section 'unblinded' are appended
(per-model rows, AF − M6PM). A later run must reproduce the frozen table byte for byte, otherwise it stops; a snapshot can
be replaced only with --refreeze "<reason>" and only while no key read has been logged.
AFTER THE KEY (section 'sensitivity_margin', 42 rows, every row labelled "SENSITIVITY, specified before rating"): the three
sensitivity analyses of author decision D2 (2026-11-14) on the distance of the selected reviews from the boundary — see
sensitivity_margin(). They are keyed by model name (the margin tables are), hence computed after the key read; their
specification is fixed by the run-log entry of 2026-11-14 and by the design freeze, which pins this script before the first
workbook is registered (14 reports it if scripts/50 or 61 differ from the FIRST freeze). They use their own random-number
children and do not touch the frozen table. The SHA-256 of the 42 rows is logged when the key stage completes for the first
time ('key stage complete'); a later run must reproduce them or it stops without rewriting the final table. The tables they
need are tested before the freeze stage (margin_tables()).
WHAT THIS STAGE IS NOT: analyst blinding. Every round-3 item is linked to a round-2 item whose model is public since the
round-2 unblinding (r2_random_item_id; anchors are round-2 items verbatim) and the code draw uses a documented seed, so the
code-to-model mapping is recoverable from the design files. The stage freezes the analysis before the key is opened; the
raters' blinding rests on the workbooks. The console of this stage does not print by-code level rows.
Random numbers: SeedSequence(seed).spawn(4) -> session shift | pairs | anchors (corrected) | model comparison. The index
matrices are shared by both codes and all scales, so a code's interval does not depend on its letter or on the order of analyses.
Usage: python 61_e12_7_panel_aggregate.py [--data_dir D] [--r2_dir D] [--items F] [--key F] [--log F] [--no_unblind]
                                          [--refreeze "<reason>"] [--n_boot 10000] [--seed 42]
       A --data_dir other than outputs/E12 is a test: the real key and the real run log are refused, no design freeze is required.
"""
import os, re, sys, io, json, stat, hashlib, argparse, datetime, importlib.util
import numpy as np
import pandas as pd
from scipy import stats
if hasattr(sys.stdout, "buffer") and (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BASE, "scripts", fn))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


m50 = _load("m50", "50_panel_aggregate.py")            # add, icc_rows, fleiss, cliffs_delta, normalize_label
m60 = _load("m60", "60_e12_7_register_extract.py")     # check_workbook = the extraction rules; session_issues
m62 = _load("m62", "62_e12_7_design_freeze.py")        # check() of the design freeze
LOG_HEAD = m62.HEAD                                    # "- <timestamp> [E12-7] " at the start of a line (re.M)
SCALES, RATERS = m50.SCALES, m50.RATERS
ROWS = m50.ROWS                                        # m50.add() appends to this list
add = m50.add
REAL_KEY, REAL_LOG = os.path.join(OUT, "E12_7_key.csv"), os.path.join(OUT, "E12_run_log.md")
_n = lambda q: os.path.normcase(os.path.realpath(q))
LEVEL_METRICS = ["mean_boundary_r3", "mean_random_r2"]   # by-code levels: equal to published round-2 per-model values -> not printed


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _versions():
    """Numerical environment for the log line: a later run on another machine can then be told apart."""
    import scipy, statsmodels, pingouin
    return (f"python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}, numpy {np.__version__}, scipy {scipy.__version__}, "
            f"pandas {pd.__version__}, statsmodels {statsmodels.__version__}, pingouin {pingouin.__version__}")


def stop(msg):
    raise SystemExit(f"[61] STOP: {msg}")


def pct(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def wilcoxon_exact_conditional(d):
    """Two-sided exact p of the signed-rank statistic given the observed |d| (average ranks for ties, zeros dropped):
    the full sign-flip distribution by dynamic programming over doubled ranks. Returns (p, n_eff)."""
    d = np.asarray(d, dtype=float); d = d[d != 0]
    n = len(d)
    if n == 0:
        return np.nan, 0
    r2 = np.rint(2 * stats.rankdata(np.abs(d))).astype(int)
    tot = int(r2.sum())
    cnt = np.zeros(tot + 1, dtype=np.float64); cnt[0] = 1.0             # counts up to 2**30: exact in float64
    for r in r2:
        new = cnt.copy(); new[r:] += cnt[:tot + 1 - r]; cnt = new
    obs = int(r2[d > 0].sum())
    dev = np.abs(np.arange(tot + 1) - tot / 2.0)
    return float(cnt[dev >= abs(obs - tot / 2.0) - 1e-9].sum() / cnt.sum()), n


def gate(p, items_full):
    """Receipt == stored workbook == manifest; strict validation again; ratings parsed from the hashed bytes; response CSV identical."""
    for f in ("receipts", "manifest"):
        if not os.path.exists(p[f]):
            stop(f"{os.path.basename(p[f])} missing — register the workbooks and run 60 --extract first")
    rec = m60.load_receipts(p)
    man = pd.read_csv(p["manifest"], dtype=str, keep_default_na=False)
    if "responses_sha256" not in man.columns:
        stop("extraction manifest has no responses_sha256 column — re-run 60 --extract")
    man = man.set_index("rater")
    if "session_log_sha256" not in man.columns:
        stop("extraction manifest has no session_log_sha256 column — re-run 60 --extract")
    hashes, frames, same_person = {}, [], {}
    for r in RATERS:
        act = rec[(rec.rater == r) & (rec.status == "active")]
        if len(act) != 1:
            stop(f"{r}: {len(act)} active receipts")
        op = m60.registry_order_problems(p, rec, r)
        if op:
            stop(op[0])
        path = os.path.join(p["returned"], f"E12_7_panel_workbook_{r}.xlsx")
        if not os.path.exists(path):
            stop(f"{r}: stored workbook missing")
        raw = open(path, "rb").read()
        h = hashlib.sha256(raw).hexdigest()
        if h != act.sha256.iloc[0]:
            stop(f"{r}: stored workbook hash differs from the receipt")
        if r not in man.index or man.loc[r, "workbook_sha256"] != h:
            stop(f"{r}: the extraction manifest was written for a different workbook — re-run 60 --extract")
        rows, issues = m60.check_workbook(path, r, items_full, raw=raw)
        si, srow = m60.session_issues(p, r)
        if issues or si:
            stop(f"{r}: registered workbook / session log fails the strict validation: {(issues + si)[:3]}")
        if man.loc[r, "session_log_sha256"] != sha256(p["session"]):
            stop(f"{r}: the session log changed after the extraction — re-run 60 --extract (it re-validates the log and records its hash)")
        same_person[r] = srow["same_person_as_round2"].strip().lower() == "yes"
        wb = pd.DataFrame(rows, columns=m60.RESPONSE_COLS)
        cp = os.path.join(p["data_dir"], f"panel3_responses_{r}.csv")
        if not os.path.exists(cp):
            stop(f"{r}: {os.path.basename(cp)} missing — run 60 --extract")
        hc = sha256(cp)
        if man.loc[r, "responses_sha256"] != hc:
            stop(f"{r}: {os.path.basename(cp)} changed after extraction (response files are never edited; re-run 60 --extract)")
        csv = pd.read_csv(cp, dtype=str, keep_default_na=False, encoding="utf-8")
        if list(csv.columns) != m60.RESPONSE_COLS or len(csv) != len(wb) or not all((csv[c] == wb[c].astype(str)).all() for c in m60.RESPONSE_COLS):
            stop(f"{r}: {os.path.basename(cp)} differs from the registered workbook")
        frames.append(wb); hashes[r] = (h, hc)
    return hashes, pd.concat(frames, ignore_index=True), same_person


ORDER_NOTE = "REML; the fit with the highest log-likelihood among three optimiser sequences (default, powell/lbfgs, nm/lbfgs); BLAS pinned to one thread"


def fit_order(d, kw):
    """statsmodels' 'converged' flag is not a reliable validity test (a stalled fit can carry it, and it flips with the BLAS
    thread count), so three optimiser sequences are run and the fit with the highest finite REML log-likelihood is reported.
    Returns (fit, diagnostics); the diagnostics go to the console, not into the frozen table."""
    import warnings
    import statsmodels.formula.api as smf
    fits, diag = [], []
    for meth in (None, ["powell", "lbfgs"], ["nm", "lbfgs"]):
        name = "/".join(meth) if meth else "default"
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                m = smf.mixedlm("y ~ order_index", d, **kw).fit(reml=True, method=meth)
            except Exception as e:
                diag.append(f"{name}: failed ({str(e)[:60]})"); continue
        diag.append(f"{name}: llf={m.llf:.6f} converged={m.converged} warnings={len(W)}")
        if np.isfinite(m.llf):
            fits.append((float(m.llf), m))
    if not fits:
        raise RuntimeError("no optimiser sequence returned a finite REML log-likelihood")
    return max(fits, key=lambda t: t[0])[1], diag


SENS = "sensitivity_margin"
SENS_NOTE = "SENSITIVITY, specified before rating (author decision D2 of 2026-11-14)"
SENS_ABS_M_MAX = 0.01                 # set after the margin audit table had been seen, at a time when no rating existed (run log 2026-11-14)
SENS_N_SUBSET = {"AF": 20, "M6PM": 27}   # clusters whose 8 selected reviews all have |m| <= 0.01 — the counts named in the decision


def margin_tables():
    """The two margin tables of scripts/58 joined on (model, city, cluster): 60 clusters, 30 per model, mean |m| > 0, and the subset
    sizes named in decision D2. None of this needs a rating or the key, so main() runs it before the freeze stage: a problem
    with these pinned tables stops the run before anything is frozen and long before the key is read."""
    au = pd.read_csv(os.path.join(OUT, "E12_7_margin_audit.csv"))[["model", "city", "cluster_id", "selected_abs_m_max"]]
    ck = pd.read_csv(os.path.join(OUT, "E12_7_selection_checks.csv"))[["model", "city", "cluster_id", "mean_abs_m_boundary"]]
    mg = au.merge(ck, on=["model", "city", "cluster_id"], validate="1:1")
    n_sub = mg[mg.selected_abs_m_max <= SENS_ABS_M_MAX].groupby("model").size().to_dict()
    if not (len(au) == len(ck) == len(mg) == 60 and mg.groupby("model").size().to_dict() == {"AF": 30, "M6PM": 30}
            and mg.mean_abs_m_boundary.notna().all() and (mg.mean_abs_m_boundary > 0).all()):
        stop("the margin tables (E12_7_margin_audit.csv, E12_7_selection_checks.csv) do not hold 60 clusters, 30 per model, with mean |m| > 0")
    if n_sub != SENS_N_SUBSET:
        stop(f"clusters with largest selected |m| <= {SENS_ABS_M_MAX}: {n_sub} — decision D2 names {SENS_N_SUBSET}")
    return mg


def sensitivity_margin(bnd, r2m, model_of, seed, B, sn):
    """Author decision D2 (2026-11-14, before any rating): does the result depend on how close the selected reviews lie to a
    boundary? The AF sets lie farther from it than the M6PM sets (E12_7_margin_audit.csv), which mixes into AF − M6PM.
      (i)   descriptives, per model, of the cluster-level mean |m| of the 8 selected reviews (30 clusters);
      (ii)  the main analysis (boundary r3 − random r2, paired by cluster) and the model comparison (AF − M6PM on the boundary
            items) repeated on the clusters whose largest selected |m| is <= 0.01 (AF 20, M6PM 27 clusters);
      (iii) Spearman correlation, per scale, between the cluster-level difference boundary(r3) − random(r2) and
            log10(mean |m|): per model (30 clusters) and pooled (60; pooled is confounded with the model).
    Runs after the key read because the margin tables are keyed by model name; nothing here feeds back into the frozen table.
    Random numbers: children 4, 5, 6 of SeedSequence(seed) (children 0-3 belong to the frozen stage and are not touched):
    M6PM subset pairs | AF subset pairs | model comparison (index matrix of M6PM first, then AF)."""
    def sadd(metric, value, scale="", scope="", ci=(np.nan, np.nan), p=np.nan, n=np.nan, note="", nd=4):
        ROWS.append({"section": SENS, "metric": metric, "scale": scale, "scope": scope, "value": round(float(value), nd),
                     "ci_lo": round(float(ci[0]), 4) if ci[0] == ci[0] else np.nan, "ci_hi": round(float(ci[1]), 4) if ci[1] == ci[1] else np.nan,
                     "p": round(float(p), 6) if p == p else np.nan, "n": n, "note": (SENS_NOTE + ("; " + note if note else ""))})
    mg = margin_tables()
    x = (bnd.assign(model=bnd.model_code.map(model_of)).merge(mg, on=["model", "city", "cluster_id"], how="left", validate="1:1")
         .sort_values("item_id").reset_index(drop=True))
    if not (len(x) == 60 and x.mean_abs_m_boundary.notna().all() and x.groupby("model").size().to_dict() == {"AF": 30, "M6PM": 30}):
        stop("the margin tables do not cover the 60 boundary items (30 per model)")
    x["in_subset"] = x.selected_abs_m_max <= SENS_ABS_M_MAX
    n_sub = x[x["in_subset"]].groupby("model").size().to_dict()
    if n_sub != SENS_N_SUBSET:
        stop(f"clusters with largest selected |m| <= {SENS_ABS_M_MAX}: {n_sub} — the decision names {SENS_N_SUBSET}")
    src = "cluster-level mean |m| of the 8 selected reviews (E12_7_selection_checks.csv, mean_abs_m_boundary, as stored at 6 decimals)"
    for model in ("M6PM", "AF"):                                                    # (i)
        v = x[x.model == model].mean_abs_m_boundary
        for met, val in (("mean_abs_m_cluster_mean", v.mean()), ("mean_abs_m_cluster_sd", v.std(ddof=1)), ("mean_abs_m_cluster_median", v.median()),
                         ("mean_abs_m_cluster_min", v.min()), ("mean_abs_m_cluster_max", v.max())):
            sadd(met, val, "", model, n=30, note="(i) " + src + "; no rating enters this row", nd=6)
        sadd("n_clusters_max_abs_m_le_0.01", int(x[x.model == model]["in_subset"].sum()), "", model, n=30,
             note="(i) clusters whose largest selected |m| is <= 0.01 (E12_7_margin_audit.csv, selected_abs_m_max); no rating enters this row")
    kids = np.random.SeedSequence(seed).spawn(7)[4:]
    gen = {"M6PM": np.random.default_rng(kids[0]), "AF": np.random.default_rng(kids[1])}
    g_cmp = np.random.default_rng(kids[2])
    sub = {}
    for model in ("M6PM", "AF"):                                                    # (ii) main analysis on the subset
        g = x[(x.model == model) & x["in_subset"]].reset_index(drop=True); n = len(g)
        I = gen[model].integers(0, n, size=(B, n))
        sub[model] = g
        for s in SCALES:
            a, b = g[s].values, r2m.loc[g.r2_random_item_id, s].values
            d = a - b
            nz = int((d == 0).sum())
            w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided") if np.any(d != 0) else None
            sadd("boundary_r3_minus_random_r2_subset", d.mean(), s, model, ci=pct(d[I].mean(axis=1)), p=w.pvalue if w else np.nan, n=n,
                 note=f"(ii) clusters with largest selected |m| <= {SENS_ABS_M_MAX}; paired by cluster; p = Wilcoxon signed-rank, zero_method=wilcox "
                      f"(zeros {nz}, n_eff {n - nz}); paired bootstrap {B}, seed {seed}" + sn(s))
            sadd("d_z_subset", d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, s, model, n=n, note="(ii)")
    nM, nA = len(sub["M6PM"]), len(sub["AF"])
    IM, IA = g_cmp.integers(0, nM, size=(B, nM)), g_cmp.integers(0, nA, size=(B, nA))
    for s in SCALES:                                                                # (ii) model comparison on the subset
        a, b = sub["AF"][s].values, sub["M6PM"][s].values
        u, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
        sadd("diff_AF_minus_M6PM_boundary_subset", a.mean() - b.mean(), s, "boundary", ci=pct(a[IA].mean(axis=1) - b[IM].mean(axis=1)), p=pv, n=nA + nM,
             note=f"(ii) DESCRIPTIVE; clusters with largest selected |m| <= {SENS_ABS_M_MAX} (AF {nA}, M6PM {nM}); p = Mann-Whitney U; "
                  f"independent cluster-level bootstrap {B}, seed {seed}" + sn(s))
        sadd("cliffs_delta_AF_vs_M6PM_boundary_subset", m50.cliffs_delta(a, b), s, "boundary", n=nA + nM, note="(ii)")
        sadd("mannwhitney_U_AF_subset", u, s, "boundary", p=pv, n=nA + nM, note=f"(ii) U of AF against M6PM ({nA} x {nM})")
    for scope, g in (("M6PM", x[x.model == "M6PM"]), ("AF", x[x.model == "AF"]), ("pooled_60", x)):   # (iii)
        for s in SCALES:
            d = g[s].values - r2m.loc[g.r2_random_item_id, s].values
            rho, pv = stats.spearmanr(np.log10(g.mean_abs_m_boundary.values), d) if len(np.unique(d)) > 1 else (np.nan, np.nan)
            sadd("spearman_diff_vs_log10_mean_abs_m", rho, s, scope, p=pv, n=len(g),
                 note="(iii) Spearman correlation of the cluster-level difference boundary(r3) − random(r2) with log10(mean |m|); mean |m| as stored "
                      "at 6 decimals in E12_7_selection_checks.csv; p from scipy (t approximation; ties in the differences)" + ("; pooled over both models: confounded with the model" if scope == "pooled_60" else "") + sn(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=OUT)
    ap.add_argument("--r2_dir", default=OUT)
    ap.add_argument("--items", default=os.path.join(OUT, "E12_7_panel_items.csv"))
    ap.add_argument("--key", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--no_unblind", action="store_true")
    ap.add_argument("--refreeze", default="")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    real = _n(args.data_dir) == _n(OUT)
    if args.log is None:
        args.log = REAL_LOG if real else os.path.join(args.data_dir, "E12_run_log.md")
    if args.key is None:
        if real:
            args.key = REAL_KEY
        else:
            args.no_unblind = True
            print("[61] data_dir is not outputs/E12 and no --key was given -> aggregation without the key stage")
    if real != (_n(args.log) == _n(REAL_LOG)) or (args.key and real != (_n(args.key) == _n(REAL_KEY))):
        raise SystemExit("[61] REFUSED: with --data_dir = outputs/E12 only outputs/E12/E12_run_log.md and E12_7_key.csv are accepted; "
                         "a test directory may use neither")
    if real and (_n(args.items) != _n(os.path.join(OUT, "E12_7_panel_items.csv")) or _n(args.r2_dir) != _n(OUT) or args.seed != 42 or args.n_boot != 10000):
        raise SystemExit("[61] REFUSED: the registered run on outputs/E12 uses the pinned item table, the round-2 responses in outputs/E12, "
                         "seed 42 and 10,000 resamples; --items / --r2_dir / --seed / --n_boot are for test directories only")
    nondefault = [k for k, v, dflt in (("data_dir", args.data_dir, OUT), ("r2_dir", args.r2_dir, OUT), ("items", args.items, os.path.join(OUT, "E12_7_panel_items.csv")),
                                       ("key", args.key or "", REAL_KEY), ("seed", args.seed, 42), ("n_boot", args.n_boot, 10000))
                  if (_n(str(v)) != _n(str(dflt)) if isinstance(dflt, str) else v != dflt) and not (k == "key" and args.no_unblind)]
    trace = (("NON-DEFAULT RUN (" + ", ".join(nondefault) + "); " if nondefault else "") +
             f"seed={args.seed}; n_boot={args.n_boot}; items sha256={sha256(args.items)[:16]}; script61 sha256={sha256(os.path.abspath(__file__))[:16]}; argv={sys.argv[1:]}; " + _versions())
    p = m60.paths(args.data_dir, args.log)
    out_stats = os.path.join(args.data_dir, "E12_7_panel_stats.csv")
    out_blind = p["blind"]
    B = args.n_boot

    # ---- gate ---------------------------------------------------------------------------------------------------------
    if real:
        diff = m62.status(args.log)
        if diff:
            stop("design freeze: " + "; ".join(diff[:6]))
        print("[61] design freeze clean (table == logged hash, logged before the first registration, no pinned file changed)")
    else:
        print("[61] test data dir: design freeze not required")
    items_full = pd.read_csv(args.items, encoding="utf-8-sig")
    hashes, r3, same_person = gate(p, items_full)
    margin_tables()                                       # D2 preconditions: tested here, before the freeze and the key
    if not os.path.exists(os.path.join(OUT, "E12_5_key.csv")):
        stop("E12_5_key.csv (public round-2 key, needed for the consistency test of the key stage) is missing")
    not_same = [r for r in RATERS if not same_person[r]]
    print("[61] gate passed:", ", ".join(f"{r} {h[:12]}…" for r, (h, _) in hashes.items()))
    items = items_full[["item_id", "model_code", "city", "cluster_id", "polarity", "set_type", "r2_random_item_id"]]
    if not (len(items) == 72 and sorted(items.model_code.unique()) == ["P", "Q"] and items.item_id.is_unique):
        stop("item table is not 72 unique items with codes P/Q")
    # links: every item points to the round-2 RANDOM item of the same city and cluster (round-2 code column not read here)
    r2it = pd.read_csv(os.path.join(OUT, "E12_5_panel_items.csv"), encoding="utf-8-sig", usecols=["item_id", "set_type", "city", "cluster_id"]).set_index("item_id")
    lk = items.join(r2it, on="r2_random_item_id", rsuffix="_r2")
    if not ((lk.set_type_r2 == "random").all() and (lk.city_r2 == lk.city).all() and (lk.cluster_id_r2 == lk.cluster_id).all()
            and items[items.set_type == "boundary"].r2_random_item_id.is_unique and items[items.set_type == "anchor"].r2_random_item_id.is_unique
            and items.groupby(["model_code", "set_type"]).size().to_dict() == {("P", "anchor"): 6, ("P", "boundary"): 30, ("Q", "anchor"): 6, ("Q", "boundary"): 30}):
        stop("item links to the round-2 random items are not aligned / unique, or the composition is not 30 + 6 per code")
    r3 = r3.merge(items, on="item_id", how="left", validate="m:1")
    if not (len(r3) == 4 * 72 and (r3.groupby("item_id").size() == 4).all() and (r3.groupby("rater").item_id.nunique() == 72).all()
            and r3.model_code.notna().all() and r3[SCALES].isin([1, 2, 3, 4, 5]).all().all() and (r3.theme_label.astype(str).str.len() > 0).all()):
        stop("round-3 ratings are not 4 raters x 72 items with scales 1-5 and labels")
    r3["theme_label"] = r3.theme_label.map(m50.normalize_label)
    r2 = pd.concat([pd.read_csv(os.path.join(args.r2_dir, f"panel_responses_{r}.csv"), keep_default_na=False).assign(rater=r) for r in RATERS], ignore_index=True)
    for s in SCALES:
        r2[s] = pd.to_numeric(r2[s], errors="coerce")
    if not (len(r2) == 360 and (r2.groupby("item_id").size() == 4).all() and r2[SCALES].isin([1, 2, 3, 4, 5]).all().all()):
        stop("round-2 responses are not 4 raters x 90 items with scales 1-5")
    r2["theme_label"] = r2.theme_label.map(m50.normalize_label)
    r2m = r2.groupby("item_id")[SCALES].mean()                                    # round-2 item means (4 raters)
    im = r3.groupby(["item_id", "model_code", "city", "cluster_id", "set_type", "r2_random_item_id"])[SCALES].mean().reset_index()
    if not im.r2_random_item_id.isin(r2m.index).all():
        stop("a linked round-2 item has no round-2 ratings")
    variant = {}
    bj = os.path.join(OUT, "E12_7_workbook_build.json")
    if os.path.exists(bj):
        variant = json.load(open(bj, encoding="utf-8"))
    dis_note = ("" if variant.get("partition_code", False) else
                "; SCOPE: Distinctiveness was rated without a partition code (round 2: same City and same Model code) — not on the round-2 scope")
    sn = lambda s: dis_note if s == "distinctiveness" else ""

    ss = np.random.SeedSequence(args.seed).spawn(4)
    g_shift, g_pairs, g_anch, g_model = [np.random.default_rng(x) for x in ss]
    IA_S = g_shift.integers(0, 12, size=(B, 12))
    IP, IA_C = g_pairs.integers(0, 30, size=(B, 30)), g_anch.integers(0, 12, size=(B, 12))
    IPm, IQm = g_model.integers(0, 30, size=(B, 30)), g_model.integers(0, 30, size=(B, 30))

    # ---- descriptives ------------------------------------------------------------------------------------------------
    for (code, st), g in im.groupby(["model_code", "set_type"]):
        for s in SCALES:
            add("descriptives", "item_mean_mean", g[s].mean(), s, f"{code}/{st}", n=len(g))
            add("descriptives", "item_mean_sd", g[s].std(ddof=1), s, f"{code}/{st}", n=len(g))
    for r in RATERS:
        for s in SCALES:
            add("descriptives", "rater_mean", r3[r3.rater == r][s].mean(), s, r, n=72)

    # ---- agreement (same functions as round 2) --------------------------------------------------------------------
    for s in SCALES:
        m50.icc_rows(r3, s, "all_72")
        m50.icc_rows(r3[r3.set_type == "boundary"], s, "boundary_60")
    m50.fleiss(r3, "all_72"); m50.fleiss(r3[r3.set_type == "boundary"], "boundary_60")

    # ---- anchor reproducibility: the same rater code, round 3 − round 2 ---------------------------------------------
    anc = r3[r3.set_type == "anchor"].merge(r2[["item_id", "rater", "theme_label"] + SCALES], left_on=["r2_random_item_id", "rater"],
                                            right_on=["item_id", "rater"], suffixes=("", "_r2"), validate="1:1")
    if len(anc) != 48:
        stop("anchor pairs: expected 12 items x 4 raters")
    idn = ("same rater CODE in both rounds; the session log confirms the same person for all four codes" if not not_same else
           "same rater CODE in both rounds; according to the session log the holder of " + ", ".join(not_same) + " is NOT the person who held that code in round 2 — "
           "for that code this is not a within-rater difference (no rater is excluded" + ("; see the rows 'confirmed_only')" if len(not_same) < 4 else ")"))
    for s in SCALES:
        d = anc[s] - anc[f"{s}_r2"]
        add("anchor", "same_rater_mean_diff_r3_minus_r2", d.mean(), s, "12 items x 4 raters", n=48,
            note=idn + "; per rater: " + ", ".join(f"{r}:{d[anc.rater == r].mean():+.3f}" for r in RATERS) + sn(s))
        add("anchor", "same_rater_mean_abs_diff", d.abs().mean(), s, "12 items x 4 raters", n=48)
        add("anchor", "same_rater_share_identical", (d == 0).mean(), s, "12 items x 4 raters", n=48)
        add("anchor", "same_rater_share_within_1", (d.abs() <= 1).mean(), s, "12 items x 4 raters", n=48)
        if not_same and len(not_same) < 4:                # labelled sensitivity; the planned rows above keep all four codes
            ok = ~anc.rater.isin(not_same)
            add("anchor", "same_rater_mean_diff_confirmed_only", d[ok].mean(), s, f"12 items x {4 - len(not_same)} raters", n=int(ok.sum()),
                note="SENSITIVITY: codes whose holder is the same person in both rounds according to the session log")
            add("anchor", "same_rater_mean_abs_diff_confirmed_only", d[ok].abs().mean(), s, f"12 items x {4 - len(not_same)} raters", n=int(ok.sum()), note="SENSITIVITY")
    add("anchor", "same_rater_share_same_label", (anc.theme_label == anc.theme_label_r2).mean(), "", "12 items x 4 raters", n=48)

    # ---- session shift s: anchor item means, round 3 − round 2 -----------------------------------------------------
    am = im[im.set_type == "anchor"].sort_values("item_id").reset_index(drop=True)
    if len(am) != 12:
        stop("expected 12 anchor items")
    shift, shift_items = {}, {}
    for s in SCALES:
        d = am[s].values - r2m.loc[am.r2_random_item_id, s].values
        shift_items[s] = d
        shift[s] = float(d.mean())
        add("session_shift", "s_anchor_item_mean_r3_minus_r2", shift[s], s, "12 anchors", ci=pct(d[IA_S].mean(axis=1)), n=12,
            note=f"percentile bootstrap over the 12 anchor items, {B} resamples, seed {args.seed} (12 units: the interval tends to be too narrow); by code: " +
                 ", ".join(f"{c}:{d[(am.model_code == c).values].mean():+.3f}" for c in ("P", "Q")) +
                 ("" if not not_same else f"; NOTE {', '.join(not_same)}: not the same person as in round 2 (session log)") + sn(s))

    # ---- main analysis per code: boundary (round 3) − random (round 2), 30 paired clusters ---------------------------
    bnd = im[im.set_type == "boundary"].sort_values("item_id")
    for code in ("P", "Q"):
        g = bnd[bnd.model_code == code].reset_index(drop=True)
        if len(g) != 30:
            stop(f"code {code}: expected 30 boundary items")
        for s in SCALES:
            a, b = g[s].values, r2m.loc[g.r2_random_item_id, s].values
            d = a - b
            bm = d[IP].mean(axis=1)
            nz = int((d == 0).sum()); ties = len(np.unique(np.abs(d[d != 0]))) < (30 - nz)
            has = bool(np.any(d != 0))
            w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided") if has else None      # the round-2 call (scripts/50)
            wp = stats.wilcoxon(a, b, zero_method="pratt", alternative="two-sided") if has else None
            pe, neff = wilcoxon_exact_conditional(d)
            add("main", "boundary_r3_minus_random_r2", d.mean(), s, code, ci=pct(bm), p=w.pvalue if w else np.nan, n=30,
                note=f"paired by cluster; p = Wilcoxon signed-rank, zero_method=wilcox, scipy method=auto -> {'asymptotic' if (nz or ties) else 'exact'} "
                     f"(zeros {nz}, n_eff {30 - nz}); paired bootstrap {B}, seed {args.seed}" + sn(s))
            add("main", "wilcoxon_W", w.statistic if w else np.nan, s, code, p=w.pvalue if w else np.nan, n=30 - nz, note="n = n_eff (zeros dropped)")
            add("main", "wilcoxon_W_pratt", wp.statistic if wp else np.nan, s, code, p=wp.pvalue if wp else np.nan, n=30, note="ROBUSTNESS: zero_method=pratt (zeros kept)")
            add("main", "wilcoxon_exact_conditional_p", pe, s, code, p=pe, n=neff, note="ROBUSTNESS: exact sign-flip distribution given |d| (average ranks, zeros dropped)")
            add("main", "d_z", d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, s, code, n=30)
            add("main", "mean_boundary_r3", a.mean(), s, code, n=30)
            add("main", "mean_random_r2", b.mean(), s, code, n=30)
            add("corrected_exploratory", "boundary_minus_random_minus_s", d.mean() - shift[s], s, code,
                ci=pct(bm - shift_items[s][IA_C].mean(axis=1)), n=30,
                note="EXPLORATORY: main difference minus the session shift s; CI from independent resampling of the 30 pairs and the 12 anchors "
                     "(approximate: 6 of the 30 round-2 partners are also anchors and the same raters enter both)" + sn(s))

    # ---- model comparison on the boundary items (descriptive) -----------------------------------------------------
    P, Q = bnd[bnd.model_code == "P"], bnd[bnd.model_code == "Q"]
    # which code gets which index matrix is decided by a rule that does not depend on the letters (the code holding the smallest
    # boundary item id gets the first matrix), so the interval of AF − M6PM is the same whichever letter a model received
    I_of_P, I_of_Q = (IPm, IQm) if P.item_id.min() < Q.item_id.min() else (IQm, IPm)
    for s in SCALES:
        a, b = P[s].values, Q[s].values
        bd = a[I_of_P].mean(axis=1) - b[I_of_Q].mean(axis=1)
        u, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
        add("model_comparison_descriptive", "diff_P_minus_Q_boundary", a.mean() - b.mean(), s, "P-Q", ci=pct(bd), p=pv, n=60,
            note=f"DESCRIPTIVE; p = Mann-Whitney U; independent cluster-level bootstrap {B}, seed {args.seed}; the boundary sets of the two "
                 "models differ in how close they lie to a boundary (E12_7_margin_audit.csv)" + sn(s))
        add("model_comparison_descriptive", "mannwhitney_U", u, s, "P-Q", p=pv, n=60)
        add("model_comparison_descriptive", "cliffs_delta_P_vs_Q", m50.cliffs_delta(a, b), s, "P-Q", n=60)

    # ---- order effect ---------------------------------------------------------------------------------------------------
    from threadpoolctl import threadpool_limits
    order_diag = []
    with threadpool_limits(limits=1):                     # the optimiser path depends on the summation order of threaded BLAS
        for s in SCALES:
            d = r3[["rater", "item_id", "order_index", s]].rename(columns={s: "y"}).copy()
            d["y"] = d["y"].astype(float); d["order_index"] = d["order_index"].astype(float)
            d["item_id"] = d["item_id"].astype(str); d["_g"] = 1
            for tag, kw in (("crossed_rater_item", dict(groups=d["_g"], vc_formula={"rater": "0 + C(rater)", "item": "0 + C(item_id)"})),
                            ("rater_only", dict(groups=d["rater"]))):
                role = "; PRIMARY (plan: crossed rater x item)" if tag.startswith("crossed") else "; secondary"
                if d.y.nunique() < 2:
                    add("order", f"mixedlm_slope_order_index_{tag}", None, s, "all_72", n=len(d), note="not fitted: the scale has no variance" + role); continue
                try:
                    m, diag = fit_order(d, kw)
                    order_diag.append(f"{s}/{tag}: " + " | ".join(diag))
                    add("order", f"mixedlm_slope_order_index_{tag}", m.params["order_index"], s, "all_72",
                        ci=tuple(m.conf_int().loc["order_index"]), p=m.pvalues["order_index"], n=len(d), note=ORDER_NOTE + role)
                except Exception as e:
                    add("order", f"mixedlm_slope_order_index_{tag}", None, s, "all_72", n=len(d), note=f"failed: {' '.join(str(e).split())[:80]}" + role)

    # ---- save, freeze, hash -------------------------------------------------------------------------------------------
    blind = pd.DataFrame(ROWS)
    n_blind = len(blind)
    cur = out_blind + ".current.tmp"; blind.to_csv(cur, index=False, encoding="utf-8", lineterminator="\n")
    log_txt = open(args.log, encoding="utf-8").read() if os.path.exists(args.log) else ""
    ts0 = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    wbh = ", ".join(f"{r}={h}" for r, (h, _) in hashes.items()); rsh = ", ".join(f"{r}={hc[:16]}" for r, (_, hc) in hashes.items())
    # Whether this is the first freeze is decided from the RUN LOG (and the final table), not from the presence of the snapshot file.
    # Markers are whole log lines written by this script ("- <timestamp> [E12-7] ..."); the same words quoted in a narrative entry do not count.
    prev = re.findall(LOG_HEAD + r"blind aggregates saved \(\d+ rows\); frozen snapshot " + re.escape(os.path.basename(out_blind)) + r" sha256=([0-9a-f]{64})", log_txt, re.M)
    first_key = re.search(r"^- (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[E12-7\] KEY READ \(", log_txt, re.M)
    key_read = bool(first_key)
    stage_done = bool(re.search(LOG_HEAD + r"key stage complete: final table ", log_txt, re.M))
    if os.path.exists(out_stats):
        try:
            key_read = key_read or bool((pd.read_csv(out_stats, usecols=["section"]).section == "unblinded").any())
        except Exception:
            key_read = True                               # an unreadable final table is treated as 'key stage reached'
    new_sha = sha256(cur)
    freeze_line = lambda h: (f"- {ts0} [E12-7] blind aggregates saved ({n_blind} rows); frozen snapshot {os.path.basename(out_blind)} sha256={h}; "
                             f"workbook hashes {wbh}; response-file hashes {rsh}; {trace}\n")

    def log_now(text):
        m62.append_log(args.log, text)
    have = os.path.exists(out_blind)
    old_sha = sha256(out_blind) if have else (prev[-1] if prev else "")
    if have and prev and old_sha != prev[-1]:
        os.remove(cur)
        stop(f"{os.path.basename(out_blind)} does not have the SHA-256 of the last freeze line in the run log. Nothing was written; the key was not read.")
    line = ""
    if not prev and not key_read and not have:            # genuine first freeze: the line is logged BEFORE the file is put in place
        log_now(freeze_line(new_sha))                     # (a run that ends in between leaves a logged hash that the next run reproduces)
        os.replace(cur, out_blind); os.chmod(out_blind, stat.S_IREAD)
    elif new_sha == old_sha and (have or prev):           # the table reproduces the frozen one
        if have and not prev:                             # a snapshot on disk without its freeze line (an earlier run ended in between)
            os.remove(cur)
            if key_read:
                stop("the frozen snapshot has no freeze line in the run log although a key read has happened. Nothing was written; the key "
                     "was not read again. Report the discrepancy.")
            line = freeze_line(old_sha)[:-1] + "; FREEZE LINE WRITTEN BY A LATER RUN: the snapshot existed without its log line and this run's table is identical to it\n"
        elif have:
            os.remove(cur)
            line = f"- {ts0} [E12-7] aggregation re-run: table identical to the frozen snapshot sha256={old_sha}; {trace}\n"
        else:
            os.replace(cur, out_blind); os.chmod(out_blind, stat.S_IREAD)
            line = f"- {ts0} [E12-7] snapshot file was absent; re-created from a table identical to the last logged snapshot sha256={old_sha}; {trace}\n"
    else:                                                 # the table differs from what was frozen (or a freeze is implied but cannot be compared)
        if key_read:
            os.remove(cur)
            stop("the table of this run does not reproduce the frozen snapshot and a key read has already happened for round 3 (run log / final "
                 "table). Nothing was written, the key was not read again, and --refreeze is not available. Report the discrepancy.")
        if not args.refreeze:
            os.remove(cur)
            stop(f"{os.path.basename(out_blind)} " + ("exists and differs from" if have else "is missing although a freeze was logged, and is not reproduced by")
                 + " the table of this run (inputs, code, --seed or --n_boot changed since the freeze). Nothing was written and the key was not read. "
                 "A snapshot is replaced only with --refreeze \"<reason>\".")
        if have:
            sup = os.path.join(args.data_dir, f"E12_7_panel_stats_blind__superseded_{old_sha[:8]}.csv")
            os.chmod(out_blind, stat.S_IWRITE | stat.S_IREAD)
            if os.path.exists(sup):
                os.chmod(sup, stat.S_IWRITE | stat.S_IREAD)
            os.replace(out_blind, sup); os.chmod(sup, stat.S_IREAD)
        log_now(f"- {ts0} [E12-7] RE-FREEZE: snapshot sha256={old_sha or 'unknown (file absent)'} replaced; reason: "
                f"{' '.join(str(args.refreeze).split())}\n" + freeze_line(new_sha))
        os.replace(cur, out_blind); os.chmod(out_blind, stat.S_IREAD)
    sha = sha256(out_blind)
    if line:
        log_now(line)
    for x in order_diag:
        print("[61] order model:", x)
    im.to_csv(os.path.join(args.data_dir, "E12_7_item_means.csv"), index=False, encoding="utf-8")
    if key_read and os.path.exists(out_stats):            # a final table of a completed key stage is replaced only at the end of a key stage
        if args.no_unblind:
            print("[61] --no_unblind after the key stage: the final table (with its 'unblinded' rows) is left as it is")
    elif stage_done and not os.path.exists(out_stats):    # the final table of a completed key stage is missing: it is restored by the key stage of
        print("[61] the run log records a completed key stage but the final table is missing: no blind-only table is written under its "
              "name; the key stage of a full run restores it")       # this run (after the D2 comparison), never replaced by a blind-only table
    else:
        tmp = out_stats + ".tmp"; blind.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n"); os.replace(tmp, out_stats)
    print((f"[61] aggregation saved: {out_stats} ({n_blind} rows)" if os.path.exists(out_stats) else f"[61] blind table verified ({n_blind} rows; no final table on disk)")
          + f"; frozen snapshot sha256={sha[:16]}…")
    show = blind[blind.section.isin(["anchor", "session_shift", "main", "corrected_exploratory", "model_comparison_descriptive"]) & ~blind.metric.isin(LEVEL_METRICS)]
    print(show.drop(columns="note").to_string(index=False))
    if args.no_unblind:
        print("[61] --no_unblind: stopping before the key is read"); return

    # ---- key ------------------------------------------------------------------------------------------------------------
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_now(f"- {ts} [E12-7] KEY READ ({os.path.basename(args.key)}) after saving {n_blind} blind rows; blind snapshot sha256={sha}\n")   # logged BEFORE the file is opened
    ts_first = first_key.group(1) if first_key else ts    # 'unblinded_at' = the FIRST logged key read (a re-run does not move it)
    key = pd.read_csv(args.key, encoding="utf-8")
    code_of = dict(zip(key.model, key.model_code))
    if not (set(code_of) == {"M6PM", "AF"} and set(code_of.values()) == {"P", "Q"}):
        stop("key file does not map M6PM / AF to P / Q")
    # consistency with the unblinded round-2 key through the item links
    k2 = pd.read_csv(os.path.join(OUT, "E12_5_key.csv"))
    r2model = pd.read_csv(os.path.join(OUT, "E12_5_panel_items.csv"), encoding="utf-8-sig").set_index("item_id").model_code.map(dict(zip(k2.model_code, k2.model)))
    chk = items.assign(model_r2=items.r2_random_item_id.map(r2model), model_key=items.model_code.map({v: k for k, v in code_of.items()}))
    if not (chk.model_r2 == chk.model_key).all():
        stop("the key contradicts the round-2 link of the items")
    for model in ("M6PM", "AF"):
        c = code_of[model]
        for sec, met in (("main", "boundary_r3_minus_random_r2"), ("main", "wilcoxon_W"), ("main", "wilcoxon_W_pratt"), ("main", "wilcoxon_exact_conditional_p"),
                         ("main", "d_z"), ("main", "mean_boundary_r3"), ("main", "mean_random_r2"), ("corrected_exploratory", "boundary_minus_random_minus_s")):
            for s in SCALES:
                r = blind[(blind.section == sec) & (blind.metric == met) & (blind.scale == s) & (blind.scope == c)].iloc[0]
                add("unblinded", f"{model}:{met}", r.value, s, model, ci=(r.ci_lo, r.ci_hi), p=r.p, n=r.n, note=str(r.note) if r.note == r.note else "")
    sign = 1 if code_of["AF"] == "P" else -1
    for s in SCALES:
        r = blind[(blind.section == "model_comparison_descriptive") & (blind.metric == "diff_P_minus_Q_boundary") & (blind.scale == s)].iloc[0]
        lo, hi = sorted([sign * r.ci_lo, sign * r.ci_hi])
        add("unblinded", "diff_AF_minus_M6PM_boundary", sign * r.value, s, "boundary", ci=(lo, hi), p=r.p, n=60, note="DESCRIPTIVE" + sn(s))
        cd = blind[(blind.section == "model_comparison_descriptive") & (blind.metric == "cliffs_delta_P_vs_Q") & (blind.scale == s)].value.iloc[0]
        add("unblinded", "cliffs_delta_AF_vs_M6PM_boundary", sign * cd, s, "boundary", n=60)
        ru = blind[(blind.section == "model_comparison_descriptive") & (blind.metric == "mannwhitney_U") & (blind.scale == s)].iloc[0]
        add("unblinded", "mannwhitney_U_AF", ru.value if sign == 1 else 900 - ru.value, s, "boundary", p=ru.p, n=60, note="U of AF against M6PM (30 x 30)")
    add("unblinded", "code_to_model", f"P={[m for m, c in code_of.items() if c == 'P'][0]}, Q={[m for m, c in code_of.items() if c == 'Q'][0]}", "", "key")
    add("unblinded", "unblinded_at", ts_first, "", "", note=f"key read after {n_blind} rows were saved and frozen; snapshot sha256={sha[:16]}")
    sensitivity_margin(bnd, r2m, {c: m for m, c in code_of.items()}, args.seed, B, sn)
    full = pd.DataFrame(ROWS)
    n_sens = int((full.section == SENS).sum())
    lines = full.to_csv(index=False, lineterminator="\n").split("\n")
    if not (n_sens == 42 and lines[-1] == "" and (full.section.iloc[-n_sens:] == SENS).all() and len(lines) == len(full) + 2):
        stop("the sensitivity rows are not the last 42 single-line rows of the final table")
    sens_sha = hashlib.sha256("\n".join(lines[-1 - n_sens:-1]).encode("utf-8")).hexdigest()      # the 42 CSV lines exactly as written to the file
    done = re.findall(LOG_HEAD + r"key stage complete: final table [^\n]*?sensitivity_margin rows \d+ sha256=([0-9a-f]{64})", open(args.log, encoding="utf-8").read(), re.M)
    if done and done[0] != sens_sha:
        stop("the D2 sensitivity rows of this run do not reproduce the rows logged at the first completed key stage "
             f"(logged sha256={done[0][:16]}…, now {sens_sha[:16]}…). The final table was not rewritten. Report the discrepancy.")
    tmp = out_stats + ".tmp"; full.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n"); os.replace(tmp, out_stats)
    if not done:
        log_now(f"- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [E12-7] key stage complete: final table {os.path.basename(out_stats)} "
                f"({len(full)} rows = {n_blind} frozen + {int((full.section == 'unblinded').sum())} unblinded + {n_sens} sensitivity_margin); "
                f"sensitivity_margin rows {n_sens} sha256={sens_sha}; a later run must reproduce these rows; {trace}\n")
    print(full[full.section.isin(["unblinded", SENS])].drop(columns="note").to_string(index=False))
    print("[DONE] E12-7 aggregation (key stage complete)")


if __name__ == "__main__":
    main()
