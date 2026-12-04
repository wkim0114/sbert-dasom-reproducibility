"""
55_e12_6_sensitivity.py  —  E12-6 SENSITIVITY ANALYSIS (NOT the registered analysis; saved separately)
======================================================================================================
The registered analysis is 50_panel_aggregate.py on all four raters (E12_6_panel_stats.csv). This script re-computes the
headline contrasts on rater SUBSETS, after unblinding, to show how much each conclusion depends on any single rater:
  all4        r1 r2 r3 r4 (must reproduce the registered numbers exactly — checked)
  drop_r1 … drop_r4   leave-one-rater-out
  r3_r4       raters r3 and r4 only (a two-rater subset, as a further check on dependence on the rater set)
Per subset and scale: AF − M6PM on the 30 + 30 random items (item means over the subset's raters; cluster-level bootstrap
95% CI, 10,000 resamples, seed 42 — the same functions as 50, imported; Mann–Whitney U p; Cliff's delta), M6PM boundary −
random on the 30 same-cluster pairs (mean, Wilcoxon p, d_z), ICC(2,k) / ICC(2,1) over all 90 items, Fleiss kappa of the theme
labels, and the pre-registered rule evaluated on that subset (labelled as sensitivity).
Inputs : outputs/E12/panel_responses_r{1..4}.csv, E12_5_panel_items.csv, E12_5_key.csv (allowed: run only after 50 unblinded).
Output : outputs/E12/E12_6_panel_sensitivity.csv (long format; column `analysis` = "SENSITIVITY — not the registered analysis").
"""
import os, sys, io, importlib.util
import numpy as np
import pandas as pd
from scipy import stats
if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
SCALES = ["coherence", "actionability", "distinctiveness"]
ALL = ["r1", "r2", "r3", "r4"]
SUBSETS = {"all4": ALL, "drop_r1": ["r2", "r3", "r4"], "drop_r2": ["r1", "r3", "r4"], "drop_r3": ["r1", "r2", "r4"],
           "drop_r4": ["r1", "r2", "r3"], "r3_r4": ["r3", "r4"]}
TAG = "SENSITIVITY — not the registered analysis"

spec = importlib.util.spec_from_file_location("m50", os.path.join(BASE, "scripts", "50_panel_aggregate.py"))
m50 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m50)      # boot_ci, cliffs_delta, normalize_label (no side effects on import)


def main():
    st = pd.read_csv(os.path.join(OUT, "E12_6_panel_stats.csv"), encoding="utf-8")
    assert (st.section == "unblinded").any(), "run 50 (unblinding) first"
    key = pd.read_csv(os.path.join(OUT, "E12_5_key.csv"), encoding="utf-8")
    model_of = dict(zip(key.model_code, key.model))
    items = pd.read_csv(os.path.join(OUT, "E12_5_panel_items.csv"), encoding="utf-8-sig")[["item_id", "model_code", "city", "cluster_id", "set_type"]]
    items["model"] = items.model_code.map(model_of)
    long = pd.concat([pd.read_csv(os.path.join(OUT, f"panel_responses_{r}.csv"), encoding="utf-8").assign(rater=r) for r in ALL],
                     ignore_index=True).merge(items, on="item_id", validate="m:1")
    long["theme_label"] = long.theme_label.map(m50.normalize_label)
    rows = []
    add = lambda subset, section, metric, value, scale="", ci=(np.nan, np.nan), p=np.nan, n=np.nan, note="": rows.append(
        {"analysis": TAG, "subset": subset, "raters": " ".join(SUBSETS[subset]), "section": section, "metric": metric, "scale": scale,
         "value": value if isinstance(value, str) else round(float(value), 4), "ci_lo": round(float(ci[0]), 4) if ci[0] == ci[0] else np.nan,
         "ci_hi": round(float(ci[1]), 4) if ci[1] == ci[1] else np.nan, "p": round(float(p), 6) if p == p else np.nan, "n": n, "note": note})
    import pingouin as pg
    from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
    for name, raters in SUBSETS.items():
        d = long[long.rater.isin(raters)]
        im = d.groupby(["item_id", "model", "city", "cluster_id", "set_type"])[SCALES].mean().reset_index()
        rng = np.random.default_rng(42)                      # same seed and call order as 50 -> all4 reproduces its CIs exactly
        rnd = im[im.set_type == "random"]
        AF, M6 = rnd[rnd.model == "AF"], rnd[rnd.model == "M6PM"]
        assert len(AF) == 30 and len(M6) == 30
        code_sign = 1 if model_of["A"] == "AF" else -1       # 50 bootstraps A − B; keep its resampling order, then orient to AF − M6PM
        A, B = (AF, M6) if code_sign == 1 else (M6, AF)
        ok = True
        for s in SCALES:
            ci_d, _, _ = m50.boot_ci(A[s], B[s], rng, 10000)
            lo, hi = sorted([code_sign * ci_d[0], code_sign * ci_d[1]])
            u, p = stats.mannwhitneyu(AF[s], M6[s], alternative="two-sided")
            add(name, "main_random", "diff_AF_minus_M6PM", AF[s].mean() - M6[s].mean(), s, ci=(lo, hi), p=p, n=60, note="p = Mann-Whitney U (two-sided)")
            add(name, "main_random", "cliffs_delta_AF_vs_M6PM", m50.cliffs_delta(AF[s], M6[s]), s, n=60)
            if s in ("coherence", "distinctiveness") and hi < 0:
                ok = False
        add(name, "rule", "preregistered_rule_on_subset",
            "AF recommended default (no significant inferiority on coherence/distinctiveness)" if ok
            else "keep M6PM (significant inferiority on >=1 scale)", note="rule applied to a rater subset = sensitivity only")
        bnd = im[im.set_type == "boundary"].set_index(["city", "cluster_id"])
        rb = im[(im.set_type == "random") & (im.model == "M6PM")].set_index(["city", "cluster_id"])
        common = bnd.index.intersection(rb.index); assert len(common) == 30
        for s in SCALES:
            x = bnd.loc[common, s].values - rb.loc[common, s].values          # boundary − random
            ci, _, _ = m50.boot_ci(bnd.loc[common, s].values, rb.loc[common, s].values, rng, 10000, paired=True)
            w = stats.wilcoxon(bnd.loc[common, s].values, rb.loc[common, s].values, zero_method="wilcox") if np.any(x != 0) else None
            add(name, "exemplar_effect", "M6PM_boundary_minus_random", x.mean(), s, ci=ci, p=w.pvalue if w else np.nan, n=30,
                note=f"p = Wilcoxon signed-rank; d_z {x.mean() / x.std(ddof=1):.3f}; zeros {int((x == 0).sum())}")
        for s in SCALES:
            icc = pg.intraclass_corr(data=d[["item_id", "rater", s]].rename(columns={s: "y"}), targets="item_id", raters="rater", ratings="y")
            for typ, lab in (("ICC(A,k)", "ICC2k"), ("ICC(A,1)", "ICC21")):
                r = icc[icc.Type == typ].iloc[0]
                add(name, "agreement", lab, r["ICC"], s, ci=tuple(r["CI95"]), n=90, note=f"{len(raters)} raters")
        w_ = d.pivot(index="item_id", columns="rater", values="theme_label")
        cats = sorted(set(w_.values.ravel()))
        table, _ = aggregate_raters(w_.apply(lambda c: c.map({c_: i for i, c_ in enumerate(cats)})).values, n_cat=len(cats))
        add(name, "agreement", "fleiss_kappa_theme_label", fleiss_kappa(table), n=90, note=f"{len(raters)} raters, {len(cats)} labels")
        add(name, "agreement", "all_raters_same_label_share", (table.max(axis=1) == len(raters)).mean(), n=90)
    out = pd.DataFrame(rows)
    # all4 must reproduce the registered analysis
    reg = st[(st.section == "unblinded") & (st.metric == "diff_AF_minus_M6PM")].set_index("scale")
    mine = out[(out.subset == "all4") & (out.metric == "diff_AF_minus_M6PM")].set_index("scale")
    for s in SCALES:
        assert abs(float(reg.loc[s, "value"]) - float(mine.loc[s, "value"])) < 1e-9, s
        assert abs(float(reg.loc[s, "ci_lo"]) - mine.loc[s, "ci_lo"]) < 1e-9 and abs(float(reg.loc[s, "ci_hi"]) - mine.loc[s, "ci_hi"]) < 1e-9, s
    tmp = os.path.join(OUT, "E12_6_panel_sensitivity.csv.tmp")
    out.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, os.path.join(OUT, "E12_6_panel_sensitivity.csv"))
    pd.set_option("display.width", 220)
    print("[55] all4 reproduces the registered AF−M6PM differences and CIs exactly; saved E12_6_panel_sensitivity.csv", len(out), "rows")
    t = out[out.metric == "diff_AF_minus_M6PM"].pivot(index="subset", columns="scale", values=["value", "ci_lo", "ci_hi", "p"]).reindex(SUBSETS)
    print(t.swaplevel(axis=1).sort_index(axis=1).reindex(columns=SCALES, level=0).round(3).to_string())
    print(out[out.metric == "preregistered_rule_on_subset"][["subset", "value"]].to_string(index=False))
    e = out[out.metric == "M6PM_boundary_minus_random"].pivot(index="subset", columns="scale", values=["value", "p"]).reindex(SUBSETS)
    print(e.round(4).to_string())
    a = out[out.metric.isin(["ICC2k", "fleiss_kappa_theme_label", "all_raters_same_label_share"])].assign(k=lambda x: x.metric + ":" + x.scale)
    print(a.pivot(index="subset", columns="k", values="value").reindex(SUBSETS).round(3).to_string())
    print("[DONE] E12-6 sensitivity")


if __name__ == "__main__":
    main()
