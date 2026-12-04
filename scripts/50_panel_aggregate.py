"""
50_panel_aggregate.py  —  E12-6: aggregate the blind panel ratings (R3-7), then unblind (E12-B task 4)
======================================================================================================
Inputs : outputs/E12/panel_responses_r{1..4}.csv (49), E12_5_panel_items.csv (item_id, model_code, city, cluster_id,
         polarity, set_type), optional outputs/E8_ratings_anonymized.csv (round-1 centroid ratings, footnote comparison).
Blind stage (everything keyed by model code A/B; written BEFORE the key is read):
  descriptives   model_code × set_type: mean / sd of item means and of raw ratings, 3 scales
  agreement      ICC(2,k) and ICC(2,1) per scale (pingouin, two-way random, absolute agreement; labelled ICC(A,k)/ICC(A,1)),
                 overall and per set_type; Fleiss κ on theme_label (round-1 normalisation), majority (≥3/4) and unanimous shares
  main contrast  random items only (30 A vs 30 B): cluster-level bootstrap 95% CI (10,000 resamples of the 30 items per code,
                 seed 42) of mean A, mean B, A−B; Mann–Whitney U (two-sided); Cliff's δ (A vs B)
  exemplar effect boundary items paired with the random item of the same (code, city, cluster): Wilcoxon signed-rank, d_z,
                 paired bootstrap CI
  order / fatigue MixedLM rating ~ order_index (+ C(set_type) adjusted variant), random intercept per rater; first-45 vs last-45
                 mean difference (per rater, averaged)
Outputs: E12_6_panel_stats.csv (long format: section, metric, scale, scope, value, ci_lo, ci_hi, p, n, note),
         E12_6_item_means.csv (per item, blind), both saved before unblinding.
Unblind stage (skipped with --no_unblind): E12_5_key.csv -> model names; appends rows with section 'unblinded' (AF−M6PM contrasts,
the PRE-REGISTERED decision rule: AF is the recommended default iff neither coherence nor distinctiveness shows a significant
inferiority, i.e. CI95 of AF−M6PM has upper bound ≥ 0 on both; otherwise keep M6PM and report the cost–interpretability trade-off),
plus the round-1 centroid comparison for M6PM random items (footnote: round 1 was non-blind, fixed order). Logs the unblinding
time in E12_run_log.md.
Usage: python 50_panel_aggregate.py [--responses_dir D] [--items F] [--out F] [--key F] [--no_unblind] [--n_boot 10000]
"""
import os, sys, io, re, argparse, datetime
import numpy as np
import pandas as pd
from scipy import stats
if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
SCALES = ["coherence", "actionability", "distinctiveness"]
RATERS = ["r1", "r2", "r3", "r4"]
ROWS = []


def add(section, metric, value, scale="", scope="", ci=(np.nan, np.nan), p=np.nan, n=np.nan, note=""):
    ROWS.append({"section": section, "metric": metric, "scale": scale, "scope": scope,
                 "value": None if value is None else (round(float(value), 4) if isinstance(value, (int, float, np.floating, np.integer)) else value),
                 "ci_lo": round(float(ci[0]), 4) if ci[0] == ci[0] else np.nan,
                 "ci_hi": round(float(ci[1]), 4) if ci[1] == ci[1] else np.nan,
                 "p": round(float(p), 6) if p == p else np.nan, "n": n, "note": note})


def normalize_label(theme):
    s = " ".join(str(theme).split())
    return re.sub(r"\s*/\s*", " / ", s)


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def boot_ci(values_a, values_b, rng, n_boot, paired=False):
    """95% percentile CI of mean(a) − mean(b) (and of each mean); items resampled with replacement (cluster level)."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if paired:
        d = a - b
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        m = d[idx].mean(axis=1)
        return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))), None, None
    ia = rng.integers(0, len(a), size=(n_boot, len(a))); ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    ma, mb = a[ia].mean(axis=1), b[ib].mean(axis=1)
    pc = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return pc(ma - mb), pc(ma), pc(mb)


def icc_rows(long, scale, scope):
    import pingouin as pg
    d = long[["item_id", "rater", scale]].rename(columns={scale: "y"}).dropna()
    icc = pg.intraclass_corr(data=d, targets="item_id", raters="rater", ratings="y")
    for typ, name in (("ICC(A,k)", "ICC2k"), ("ICC(A,1)", "ICC21")):
        r = icc[icc.Type == typ].iloc[0]
        add("agreement", name, r["ICC"], scale, scope, ci=tuple(r["CI95"]), p=r["pval"], n=int(d.item_id.nunique()),
            note="two-way random, absolute agreement (pingouin label %s; CI95 reported by pingouin at 2 dp)" % typ)


def fleiss(long, scope):
    from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
    w = long.pivot(index="item_id", columns="rater", values="theme_label")
    cats = sorted(set(w.values.ravel()))
    codes = w.apply(lambda col: col.map({c: i for i, c in enumerate(cats)}))
    table, _ = aggregate_raters(codes.values, n_cat=len(cats))
    k = float(fleiss_kappa(table))
    maj = (table.max(axis=1) >= 3).mean(); una = (table.max(axis=1) == len(RATERS)).mean()
    add("agreement", "fleiss_kappa_theme_label", k, "", scope, n=int(len(w)), note=f"{len(cats)} distinct labels")
    add("agreement", "majority_label_share_ge3of4", maj, "", scope, n=int(len(w)))
    add("agreement", "unanimous_label_share", una, "", scope, n=int(len(w)))


def mixed_order(long, scale):
    import statsmodels.formula.api as smf
    d = long[["rater", "item_id", "order_index", "set_type", scale]].rename(columns={scale: "y"}).dropna()
    d["item_id"] = d["item_id"].astype(str)
    for formula, tag in (("y ~ order_index", "raw"), ("y ~ order_index + C(set_type)", "adjusted_for_set_type")):
        try:
            m = smf.mixedlm(formula, d, groups=d["rater"]).fit(reml=True)
            add("order", f"mixedlm_slope_order_index_{tag}", m.params["order_index"], scale, "all",
                ci=tuple(m.conf_int().loc["order_index"]), p=m.pvalues["order_index"], n=len(d),
                note=f"random intercept per rater; converged={m.converged}; order_index is aliased with block within rater")
        except Exception as e:
            add("order", f"mixedlm_slope_order_index_{tag}", None, scale, "all", note=f"failed: {str(e)[:80]}")
    # primary fatigue estimate (review fix): crossed random intercepts for rater AND item, set_type adjusted
    try:
        d["_g"] = 1
        m = smf.mixedlm("y ~ order_index + C(set_type)", d, groups=d["_g"],
                        vc_formula={"rater": "0 + C(rater)", "item": "0 + C(item_id)"}).fit(reml=True)
        add("order", "mixedlm_slope_order_index_crossed_rater_item", m.params["order_index"], scale, "all",
            ci=tuple(m.conf_int().loc["order_index"]), p=m.pvalues["order_index"], n=len(d),
            note=f"PRIMARY: crossed random intercepts (rater, item) + C(set_type); converged={m.converged}")
    except Exception as e:
        add("order", "mixedlm_slope_order_index_crossed_rater_item", None, scale, "all", note=f"failed: {str(e)[:80]}")
    half = d.assign(h=np.where(d.order_index <= 45, "first45", "last45")).groupby(["rater", "h"]).y.mean().unstack()
    diff = (half["last45"] - half["first45"])
    add("order", "last45_minus_first45_mean", diff.mean(), scale, "all", n=len(diff),
        note="per-rater means, ALL items (confounded with block composition: r1/r3 last45 = 15 random + 30 boundary; r2/r4 mirrored); "
             + ", ".join(f"{r}:{v:+.3f}" for r, v in diff.items()))
    dr = d[d.set_type == "random"]
    halfr = dr.assign(h=np.where(dr.order_index <= 45, "first45", "last45")).groupby(["rater", "h"]).y.mean().unstack()
    if {"first45", "last45"} <= set(halfr.columns):
        diffr = (halfr["last45"] - halfr["first45"]).dropna()
        add("order", "last45_minus_first45_mean_random_only", diffr.mean(), scale, "random", n=len(diffr),
            note="per-rater means on random items only; " + ", ".join(f"{r}:{v:+.3f}" for r, v in diffr.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses_dir", default=OUT)
    ap.add_argument("--items", default=os.path.join(OUT, "E12_5_panel_items.csv"))
    ap.add_argument("--out", default=os.path.join(OUT, "E12_6_panel_stats.csv"))
    ap.add_argument("--key", default=os.path.join(OUT, "E12_5_key.csv"))
    ap.add_argument("--e8", default=os.path.join(BASE, "outputs", "E8_ratings_anonymized.csv"))
    ap.add_argument("--log", default=os.path.join(OUT, "E12_run_log.md"))
    ap.add_argument("--no_unblind", action="store_true")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    items = pd.read_csv(args.items, encoding="utf-8-sig")[["item_id", "model_code", "city", "cluster_id", "polarity", "set_type"]]
    parts = []
    for r in RATERS:
        p = os.path.join(args.responses_dir, f"panel_responses_{r}.csv")
        assert os.path.exists(p), f"missing {p} (run 49 first)"
        d = pd.read_csv(p, encoding="utf-8"); d["rater"] = r; parts.append(d)
    long = pd.concat(parts, ignore_index=True).merge(items, on="item_id", how="left", validate="m:1")
    assert long.model_code.notna().all(), "unknown item ids in responses"
    assert len(long) == 4 * 90 and (long.groupby("item_id").size() == 4).all(), "expected 4 raters x 90 items"
    assert long[SCALES].isin([1, 2, 3, 4, 5]).all().all(), "scales outside 1..5 (49 should have refused)"
    assert long.theme_label.notna().all() and (long.theme_label.astype(str).str.strip() != "").all(), \
        "missing theme labels (49 --allow-partial output?) — Fleiss kappa needs complete labels"
    long["theme_label"] = long.theme_label.map(normalize_label)
    codes = sorted(long.model_code.unique()); assert codes == ["A", "B"]
    bcode = long[long.set_type == "boundary"].model_code.unique(); assert len(bcode) == 1; bcode = bcode[0]

    # ---- item means (blind) --------------------------------------------------------------------------
    im = long.groupby(["item_id", "model_code", "city", "cluster_id", "polarity", "set_type"])[SCALES].mean().reset_index()
    im["n_raters"] = 4
    im.to_csv(args.out.replace("panel_stats", "item_means"), index=False, encoding="utf-8")

    # ---- descriptives ---------------------------------------------------------------------------------
    for (code, st), g in im.groupby(["model_code", "set_type"]):
        raw = long[(long.model_code == code) & (long.set_type == st)]
        for s in SCALES:
            add("descriptives", "item_mean_mean", g[s].mean(), s, f"{code}/{st}", n=len(g))
            add("descriptives", "item_mean_sd", g[s].std(ddof=1), s, f"{code}/{st}", n=len(g))
            add("descriptives", "rating_mean", raw[s].mean(), s, f"{code}/{st}", n=len(raw))
            add("descriptives", "rating_sd", raw[s].std(ddof=1), s, f"{code}/{st}", n=len(raw))
    for r in RATERS:
        for s in SCALES:
            add("descriptives", "rater_mean", long[long.rater == r][s].mean(), s, r, n=90)

    # ---- agreement -------------------------------------------------------------------------------------
    for s in SCALES:
        icc_rows(long, s, "all_90")
        for st in ("random", "boundary"):
            icc_rows(long[long.set_type == st], s, st)
    fleiss(long, "all_90"); fleiss(long[long.set_type == "random"], "random"); fleiss(long[long.set_type == "boundary"], "boundary")

    # ---- main contrast: A vs B on random items --------------------------------------------------------
    rnd = im[im.set_type == "random"]
    A, B = rnd[rnd.model_code == "A"], rnd[rnd.model_code == "B"]
    assert len(A) == 30 and len(B) == 30
    raw_ci = {}     # unrounded bootstrap bounds of A−B, used by the pre-registered rule (review fix)
    for s in SCALES:
        ci_d, ci_a, ci_b = boot_ci(A[s], B[s], rng, args.n_boot)
        raw_ci[s] = ci_d
        u, p = stats.mannwhitneyu(A[s], B[s], alternative="two-sided")
        add("main_random", "mean", A[s].mean(), s, "A", ci=ci_a, n=30)
        add("main_random", "mean", B[s].mean(), s, "B", ci=ci_b, n=30)
        add("main_random", "diff_A_minus_B", A[s].mean() - B[s].mean(), s, "A-B", ci=ci_d, n=60,
            note=f"cluster-level bootstrap {args.n_boot} resamples, seed {args.seed}")
        add("main_random", "mannwhitney_U", u, s, "A-B", p=p, n=60)
        add("main_random", "cliffs_delta_A_vs_B", cliffs_delta(A[s], B[s]), s, "A-B", n=60)

    # ---- exemplar effect: boundary vs random, same cluster, boundary code ----------------------------
    bnd = im[im.set_type == "boundary"].set_index(["city", "cluster_id"])
    rnd_b = im[(im.set_type == "random") & (im.model_code == bcode)].set_index(["city", "cluster_id"])
    common = bnd.index.intersection(rnd_b.index); assert len(common) == 30, len(common)
    for s in SCALES:
        a, b = rnd_b.loc[common, s].values, bnd.loc[common, s].values
        d = a - b
        n_zero = int((d == 0).sum())
        w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided") if np.any(d != 0) else None
        wp = stats.wilcoxon(a, b, zero_method="pratt", alternative="two-sided") if np.any(d != 0) else None
        ci, _, _ = boot_ci(a, b, rng, args.n_boot, paired=True)
        add("exemplar_effect", "random_minus_boundary_mean", d.mean(), s, bcode, ci=ci, n=30, note="paired bootstrap CI; 30 same-cluster pairs")
        add("exemplar_effect", "d_z", d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, s, bcode, n=30)
        add("exemplar_effect", "wilcoxon_W", w.statistic if w else np.nan, s, bcode, p=w.pvalue if w else np.nan, n=30 - n_zero,
            note=f"zero_method=wilcox; n_zero={n_zero}, n_eff={30 - n_zero}")
        add("exemplar_effect", "wilcoxon_W_pratt", wp.statistic if wp else np.nan, s, bcode, p=wp.pvalue if wp else np.nan, n=30,
            note="zero_method=pratt (zeros kept), robustness")

    # ---- order / fatigue --------------------------------------------------------------------------------
    for s in SCALES:
        mixed_order(long, s)

    blind = pd.DataFrame(ROWS)
    tmp = args.out + ".tmp"; blind.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, args.out)
    # frozen blind snapshot (never overwritten) + its SHA-256, so the blind-before-key order is verifiable afterwards
    import hashlib
    blind_path = args.out.replace("panel_stats", "panel_stats_blind")
    if not os.path.exists(blind_path):
        blind.to_csv(blind_path, index=False, encoding="utf-8")
    sha = hashlib.sha256(open(blind_path, "rb").read()).hexdigest()
    n_blind = len(blind)
    print(f"[50] blind aggregates saved: {args.out} ({n_blind} rows); snapshot {os.path.basename(blind_path)} sha256={sha[:16]}…; "
          f"item means: {args.out.replace('panel_stats', 'item_means')}")
    print(blind[blind.section.isin(["main_random", "exemplar_effect"])].to_string(index=False))
    if args.no_unblind:
        print("[50] --no_unblind: stopping before the key is read"); return

    # ---- unblind (only now is the key read; the read is logged immediately) ---------------------------
    key = pd.read_csv(args.key, encoding="utf-8")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(f"- {ts} [E12-6] KEY READ ({os.path.basename(args.key)}) after saving {n_blind} blind rows; blind snapshot "
                f"{os.path.basename(blind_path)} sha256={sha}\n")
    code_of = dict(zip(key.model, key.model_code))
    assert set(code_of) == {"M6PM", "AF"} and set(code_of.values()) == {"A", "B"}
    assert code_of["M6PM"] == bcode, "boundary items must be the M6PM code (design)"
    sign = 1 if code_of["AF"] == "A" else -1          # AF − M6PM = sign × (A − B)
    verdict_ok = True
    for s in SCALES:
        r = blind[(blind.section == "main_random") & (blind.metric == "diff_A_minus_B") & (blind.scale == s)].iloc[0]
        lo, hi = sorted([sign * raw_ci[s][0], sign * raw_ci[s][1]])       # unrounded bounds
        add("unblinded", "diff_AF_minus_M6PM", sign * r.value, s, "random", ci=(lo, hi), n=60)
        add("unblinded", "cliffs_delta_AF_vs_M6PM", sign * blind[(blind.section == "main_random") & (blind.metric == "cliffs_delta_A_vs_B") & (blind.scale == s)].value.iloc[0], s, "random", n=60)
        u_a = blind[(blind.section == "main_random") & (blind.metric == "mannwhitney_U") & (blind.scale == s)].iloc[0]
        add("unblinded", "mannwhitney_U_AF", u_a.value if sign == 1 else 30 * 30 - u_a.value, s, "random", p=u_a.p, n=60)
        if s in ("coherence", "distinctiveness") and hi < 0:
            verdict_ok = False
    for m in ("M6PM", "AF"):
        for s in SCALES:
            r = blind[(blind.section == "main_random") & (blind.metric == "mean") & (blind.scale == s) & (blind.scope == code_of[m])].iloc[0]
            add("unblinded", "mean_random", r.value, s, m, ci=(r.ci_lo, r.ci_hi), n=30)
    add("unblinded", "code_to_model", f"A={[m for m, c in code_of.items() if c == 'A'][0]}, B={[m for m, c in code_of.items() if c == 'B'][0]}",
        "", "key", note="exemplar_effect rows (scope = code) refer to the M6PM code")
    add("unblinded", "preregistered_decision",
        "AF recommended default (no significant inferiority on coherence/distinctiveness)" if verdict_ok
        else "keep M6PM; report cost-interpretability trade-off (significant inferiority on >=1 scale)",
        "", "rule", note="rule fixed before data collection (E12 spec, E12-6); evaluated on unrounded bootstrap bounds")
    add("unblinded", "unblinded_at", ts, "", "", note=f"key read after {n_blind} blind rows were saved; snapshot sha256={sha[:16]}")
    # round-1 centroid ratings (non-blind, fixed order) vs round-2 M6PM random items, same (city, cluster)
    if os.path.exists(args.e8):
        try:
            e8 = pd.read_csv(args.e8, encoding="utf-8")      # wide: city, cluster, polarity, <rater>_<scale> ...
            cols = {s: [c for c in e8.columns if c.endswith(f"_{s}")] for s in SCALES}
            assert all(len(v) >= 3 for v in cols.values()), cols
            e8m = pd.DataFrame({s: e8[cols[s]].astype(float).mean(axis=1) for s in SCALES})
            e8m.index = pd.MultiIndex.from_frame(e8[["city", "cluster"]].rename(columns={"cluster": "cluster_id"}))
            r2 = im[(im.set_type == "random") & (im.model_code == code_of["M6PM"])].set_index(["city", "cluster_id"])
            idx = e8m.index.intersection(r2.index)
            assert len(idx) == 30, f"round-1/round-2 cluster alignment: {len(idx)} of 30"
            pol1 = e8.set_index(pd.MultiIndex.from_frame(e8[["city", "cluster"]].rename(columns={"cluster": "cluster_id"}))).polarity
            assert (pol1.loc[idx].values == r2.loc[idx, "polarity"].values).all(), "polarity mismatch between rounds"
            for s in SCALES:
                d = r2.loc[idx, s].values - e8m.loc[idx, s].values
                add("unblinded", "M6PM_random_minus_round1_centroid", d.mean(), s, "M6PM", n=len(idx),
                    note="footnote: round 1 was non-blind, fixed order, centroid exemplars")
        except Exception as e:
            add("unblinded", "M6PM_random_minus_round1_centroid", None, "", "M6PM", note=f"skipped: {str(e)[:80]}")
    full = pd.DataFrame(ROWS)
    tmp = args.out + ".tmp"; full.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, args.out)
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(f"- {ts} [E12-6] panel aggregates saved blind ({n_blind} rows) then UNBLINDED via {os.path.basename(args.key)}; "
                f"decision: {full[full.metric == 'preregistered_decision'].value.iloc[0]}\n")
    print(full[full.section == "unblinded"].to_string(index=False))
    print("[DONE] E12-6 aggregation (unblinded)")


if __name__ == "__main__":
    main()
