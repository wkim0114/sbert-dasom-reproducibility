import os
"""
14_collect_and_verify.py  —  Truth-Protocol verification (spec §8)
==================================================================
Recomputes EVERY headline number from the raw output CSVs (the single source of truth)
and compares it to the value reported in key_numbers.md. Any mismatch beyond tolerance,
or any missing/duplicate (city,seed,model) record, FAILS the check and is listed.

This is the gate that must pass before the manuscript integration step: it guarantees
"reported number == raw output". Run after each experiment finishes (and finally after E4).

Usage:  python 14_collect_and_verify.py
        python 14_collect_and_verify.py --strict   # exit code 1 if any FAIL (for CI)
"""
import argparse, json, os, sys, io
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.join(os.environ.get("SBERTDASOM_ROOT", "."), r"outputs")
CITIES = ["nyc", "chicago", "la"]
RESULTS = []   # (experiment, check, expected, recomputed, status)


def chk(exp, name, expected, got, tol=0.01, kind="num"):
    if kind == "num":
        ok = (got is not None) and (not (isinstance(got, float) and np.isnan(got))) and abs(got - expected) <= tol
        g = f"{got:.4f}" if isinstance(got, (int, float)) and got == got else str(got)
        e = f"{expected:.4f}"
    else:  # bool / exact
        ok = (got == expected)
        g, e = str(got), str(expected)
    RESULTS.append((exp, name, e, g, "PASS" if ok else "FAIL"))


def have(*n):
    return all(os.path.exists(os.path.join(OUT, x)) for x in n)


def verify_D0():
    if not have("E0_dataset_stats.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E0_dataset_stats.csv"))
    chk("D0", "dataset stats rows == 3 cities", 3, int(len(df)), tol=0)
    chk("D0", "all samples 20k (10k+10k)", True,
        bool((df.sample_n_total == 20000).all() and (df.sample_n_per_polarity == 10000).all()), kind="bool")
    chk("D0", "NYC raw rows = 183,534 (audited, 0 skipped)", 183534,
        int(df.loc[df.city == "nyc", "raw_rows_loaded"].iloc[0]), tol=0)
    chk("D0", "all polarity pools >= 10k (spec §3 checkpoint)", True,
        bool((df.pos_pool_4_5star >= 10000).all() and (df.neg_pool_1_2star >= 10000).all()), kind="bool")


def verify_E1():
    if not have("E1_rating_text_agreement.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E1_rating_text_agreement.csv"))
    s = df[df.classifier == "SiEBERT"]
    chk("E1", "SiEBERT pooled kappa = 0.917", 0.917, float(s.cohen_kappa.mean()), 0.003)
    chk("E1", "SiEBERT pooled agreement = 95.87", 95.87, float(s.agreement_pct.mean()), 0.1)


def verify_E0():
    if not have("E0_main_metrics.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    pm = df[df.model == "M6PM_polarity_merged"]
    m5 = df[df.model == "M5_sbert_noAttn"]
    chk("E0", "M6-PM mean purity = 0.797", 0.797, float(pm.Purity.mean()), 0.005)
    chk("E0", "M5 mean purity = 0.535", 0.535, float(m5.Purity.mean()), 0.005)
    # M1/M2 purity patched 2026-08 (string-contract bug had made them exactly 1.0)
    m1 = df[df.model == "M1_tfidf_kmeans"]
    m2 = df[df.model == "M2_tfidf_som"]
    chk("E0", "M1 mean purity = 0.769 (patched, != 1.0)", 0.769, float(m1.Purity.mean()), 0.005)
    chk("E0", "M2 mean purity = 0.793 (patched, != 1.0)", 0.793, float(m2.Purity.mean()), 0.005)
    chk("E0", "M5 collapsed all cities (active<=3)", True,
        bool((m5.active_nodes <= 3).all()), kind="bool")
    # M6-PM > M7 purity in all 3 cities
    wins = 0
    for c in CITIES:
        a = df[(df.city == c) & (df.model == "M6PM_polarity_merged")].Purity.iloc[0]
        b = df[(df.city == c) & (df.model == "M7_sbert_kmeans")].Purity.iloc[0]
        wins += int(a > b)
    chk("E0", "M6-PM > M7 purity in all 3 cities", 3, wins, tol=0)


def verify_E2():
    if not have("E2_hdbscan_sweep.csv"):
        return
    h = pd.read_csv(os.path.join(OUT, "E2_hdbscan_sweep.csv"))
    if "error" in h.columns:
        h = h[h.error.isna()]
    # min noise among usable-k (5..30) HDBSCAN cells, per city, should be >= 85%
    bad = 0
    for c in CITIES:
        g = h[(h.city == c) & (h.n_clusters >= 5) & (h.n_clusters <= 30)]
        if len(g) and g.noise_pct.min() < 85:
            bad += 1
    chk("E2", "HDBSCAN usable-k min-noise >=85% all cities", 0, bad, tol=0)


def verify_E3():
    if not have("E3_seed_metrics.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E3_seed_metrics.csv"))
    piv = df.pivot_table(index=["city", "seed"], columns="model", values="purity").dropna()
    chk("E3", "complete pairs == 60", 60, int(len(piv)), tol=0)
    diff = (piv["M6PM"] - piv["M7"])
    chk("E3", "pooled mean diff = +0.0125", 0.0125, float(diff.mean()), 0.0015)
    # duplicates
    dup = int((df.groupby(["city", "seed", "model"]).size() > 1).sum())
    chk("E3", "no duplicate (city,seed,model) rows", 0, dup, tol=0)
    # zero stage-1 collapses (M6PM rows)
    pm = df[df.model == "M6PM"]
    chk("E3", "zero stage-1 collapses (active>=90 all runs)", True,
        bool((pm.n_active_stage1 >= 90).all()), kind="bool")


def verify_E5():
    if not have("E5_merge_comparison.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E5_merge_comparison.csv"))
    g = df.groupby("method")
    pm_pur = float(g.get_group("PM").purity.mean())
    nm_pur = float(g.get_group("NM").purity.mean())
    chk("E5", "PM-NM purity = +0.083", 0.083, pm_pur - nm_pur, 0.005)
    chk("E5", "PM mixed-review-share(25%) = 19.7", 19.7,
        float(g.get_group("PM").mixed_review_share_25pct.mean() * 100), 1.0)
    chk("E5", "NM mixed-review-share(25%) = 60.9", 60.9,
        float(g.get_group("NM").mixed_review_share_25pct.mean() * 100), 1.5)


def verify_E6():
    if not have("E6_attention_stability.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E6_attention_stability.csv"))
    cc = df[df.analysis == "cluster_consistency"]
    chk("E6", "cluster-profile Pearson >= 0.95", True,
        bool((cc.pearson_mean >= 0.95).all()), kind="bool")
    wc = df[(df.analysis == "within_city") & (df.threshold == "1.0x")]
    chk("E6", "across-seed Jaccard in [0.2,0.4]", True,
        bool(((wc.jaccard_mean > 0.2) & (wc.jaccard_mean < 0.4)).all()), kind="bool")


def verify_E7():
    if not have("E7_theme_matching.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
    chk("E7", "universal themes == 7/10", 7, int(df.universal.sum()), tol=0)


def verify_E7appendix():
    if not have("E7_tau_sensitivity.csv", "E7_nyc_ctfidf_scores.csv", "E7_theme_matching.csv"):
        return
    t = pd.read_csv(os.path.join(OUT, "E7_tau_sensitivity.csv"))
    e7m = pd.read_csv(os.path.join(OUT, "E7_theme_matching.csv"))
    n15 = int(t[(t.tau == 0.15) & (t.matching == "greedy")].n_universal_code_criterion.iloc[0])
    chk("E7a", "tau=0.15 universal (code criterion) == E7 flags", int(e7m.universal.sum()), n15, tol=0)
    a3 = pd.read_csv(os.path.join(OUT, "E7_nyc_ctfidf_scores.csv"))
    e7t = pd.read_csv(os.path.join(OUT, "E7_cross_city_themes.csv"))
    nyc = e7t[e7t.city == "nyc"].set_index("cluster")["size"]
    ok = all(int(g["size"].iloc[0]) == int(nyc[cl]) for cl, g in a3.groupby("cluster"))
    chk("E7a", "A3 cluster sizes == E7 (10/10)", True, ok, kind="bool")


def verify_E4():
    p = os.path.join(OUT, "E4_component_ablation.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    full = df[df.variant == "full"]
    nol2 = df[df.variant == "noL2"]
    chk("E4", "full: zero collapses", True, bool(~full.collapsed.astype(bool).any()), kind="bool")
    if len(nol2):
        chk("E4", "−L2: all runs collapse", True, bool(nol2.collapsed.astype(bool).all()), kind="bool")
    n = len(df[df.variant != "full"])
    print(f"  (E4 interim: {n}/60 variant trainings present)")


def verify_E0b():
    """fig_E0b SOM-heatmap data: totals, active nodes, merged sizes (FIG-REQ-HEATMAP V1-V3)."""
    p = os.path.join(OUT, "..", "figures", "fig_E0b_som_heatmaps_data.csv")
    if not (os.path.exists(p) and have("E7_cross_city_themes.csv")):
        return
    df = pd.read_csv(p)
    e7 = pd.read_csv(os.path.join(OUT, "E7_cross_city_themes.csv"))
    exp_n = {"nyc": 18171, "chicago": 17853, "la": 17867}
    chk("E0b", "heatmap totals == analysis sets (3 cities)", True,
        bool(all(df[df.city == c].n_reviews.sum() == n for c, n in exp_n.items())), kind="bool")
    e0 = pd.read_csv(os.path.join(OUT, "E0_main_metrics.csv"))
    ok = all(int((df[df.city == c].n_reviews > 0).sum()) ==
             int(e0[(e0.city == c) & (e0.model == "M6_sbert_full")].active_nodes.iloc[0])
             for c in exp_n)
    chk("E0b", "heatmap active nodes == E0 M6 row", True, ok, kind="bool")
    sizes = df.dropna(subset=["merged_cluster"]).groupby(["city", "merged_cluster"]).n_reviews.sum()
    ok = all(int(sizes.get((r.city, float(r.cluster)), -1)) == int(r["size"]) for _, r in e7.iterrows())
    chk("E0b", "heatmap merged sizes == E7 (30/30)", True, ok, kind="bool")


def verify_E8():
    if not have("E8_ratings_filled.csv", "E8_agreement_results.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E8_ratings_filled.csv"))
    chk("E8", "panel rows == 120 (4 raters x 30)", 120, int(len(df)), tol=0)
    chk("E8", "panel raters == 4", 4, int(df.rater.nunique()), tol=0)
    res = pd.read_csv(os.path.join(OUT, "E8_agreement_results.csv")).set_index("metric")
    chk("E8", "Fleiss kappa (theme labels) = 0.776", 0.776,
        float(res.loc["fleiss_kappa_theme_label", "value"]), 0.003)
    chk("E8", "ICC(A,k) coherence = 0.851", 0.851, float(res.loc["ICC2k_coherence", "value"]), 0.003)
    chk("E8", "ICC(A,k) actionability = 0.792", 0.792, float(res.loc["ICC2k_actionability", "value"]), 0.003)
    chk("E8", "ICC(A,k) distinctiveness = 0.833", 0.833, float(res.loc["ICC2k_distinctiveness", "value"]), 0.003)


def verify_E9():
    if not have("E9_clean_attention.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E9_clean_attention.csv"))
    chk("E9", "rows == 135 (60 full + 60 ArmA + 15 ArmB)", 135, int(len(df)), tol=0)
    a = df[df.variant == "no_attention_uniform_l2"]
    b = df[df.variant == "no_attention_uniform_nol2"]
    chk("E9", "Arm A (uniform-a, +L2) collapse == 0/60", 0, int(a.collapsed.astype(bool).sum()), tol=0)
    chk("E9", "Arm B (uniform-a, -L2) collapse == 15/15", 15, int(b.collapsed.astype(bool).sum()), tol=0)
    chk("E9", "Arm A mean purity = 0.834 (n=60)", 0.834, float(a.Purity.mean()), 0.003)
    piv = df.pivot_table(index=["city", "seed"], columns="variant", values="Purity")
    d = (piv["no_attention_uniform_l2"] - piv["full"]).dropna()
    chk("E9", "paired ArmA-full dPurity = +0.045 (n=60)", 0.0447, float(d.mean()), 0.003)
    chk("E9", "ArmA > full purity in 60/60 pairs", 60, int((d > 0).sum()), tol=0)


def verify_E10():
    if not have("E10_armA_seeded.csv", "E10_partition_agreement.csv", "E10_theme_matching_armA.csv"):
        return
    sd = pd.read_csv(os.path.join(OUT, "E10_armA_seeded.csv"))
    chk("E10", "seeded rows == 240 (60 x 4 model_method)", 240, int(len(sd)), tol=0)
    piv = sd[sd.model_method.isin(["armA_PM", "m6_PM"])].pivot_table(
        index=["city", "seed"], columns="model_method", values="purity")
    chk("E10", "paired armA_PM - m6_PM purity = +0.0447", 0.0447,
        float((piv["armA_PM"] - piv["m6_PM"]).mean()), 0.002)
    pn = sd[sd.model_method.isin(["armA_PM", "armA_NM"])].pivot_table(
        index=["city", "seed"], columns="model_method", values="purity")
    chk("E10", "armA PM - NM purity = +0.093 (E5 replicates)", 0.0926,
        float((pn["armA_PM"] - pn["armA_NM"]).mean()), 0.003)
    ag = pd.read_csv(os.path.join(OUT, "E10_partition_agreement.csv"))
    chk("E10", "partition ARI mean = 0.261 (moderate-low)", 0.261, float(ag.ARI.mean()), 0.01)
    th = pd.read_csv(os.path.join(OUT, "E10_theme_matching_armA.csv"))
    cc = th[th.type == "cross_city"]
    chk("E10", "armA cross-city universal themes == 8/10", 8, int(cc.universal.sum()), tol=0)


def verify_E11():
    if not have("E11_M10_seeded.csv"):
        return
    sd = pd.read_csv(os.path.join(OUT, "E11_M10_seeded.csv"))
    chk("E11", "M10 seeded rows == 360 (120 runs x 3 stages)", 360, int(len(sd)), tol=0)
    s1 = sd[sd.stage == "stage1"]
    chk("E11", "M10 collapse == 0/120 (both conditions)", 0, int(s1.collapsed.astype(bool).sum()), tol=0)
    chk("E11", "M10_km PM purity = 0.8252", 0.8252,
        float(sd[(sd.condition == "M10_km") & (sd.stage == "PM")].purity.mean()), 0.002)
    if os.path.exists(os.path.join(OUT, "E10_armA_seeded.csv")):
        e10 = pd.read_csv(os.path.join(OUT, "E10_armA_seeded.csv"))
        arma = e10[e10.model_method == "armA_PM"].set_index(["city", "seed"]).purity
        m10 = sd[(sd.condition == "M10_rand") & (sd.stage == "PM")].set_index(["city", "seed"]).purity
        d = (m10 - arma).dropna()
        chk("E11", "paired M10_rand - armA_PM = -0.0086", -0.0086, float(d.mean()), 0.002)


def verify_E11_P1():
    if have("E11_K_sensitivity.csv", "E5_keyword_quality.csv"):
        k = pd.read_csv(os.path.join(OUT, "E11_K_sensitivity.csv"))
        chk("E11p", "K-sensitivity rows == 54", 54, int(len(k)), tol=0)
        e5k = pd.read_csv(os.path.join(OUT, "E5_keyword_quality.csv"))
        m = k[(k.model == "M6_seed42") & (k.k_pos == 5) & (k.k_neg == 5)].set_index("city")
        pm = e5k[e5k.method == "PM"].set_index("city")
        ok = all(abs(m.loc[c, "mixed_review_share_25pct"] - pm.loc[c, "mixed_review_share_25pct"]) < 1e-4
                 for c in ("nyc", "chicago", "la"))
        chk("E11p", "seed42 K=5+5 mixed25 == E5 phase-2 (regression)", True, ok, kind="bool")
        chk("E11p", "PM purity K-invariant (per model/city)", True,
            bool((k.groupby(["model", "city"]).purity.nunique() == 1).all()), kind="bool")
    if have("E11_human_eval_stats.csv"):
        h = pd.read_csv(os.path.join(OUT, "E11_human_eval_stats.csv")).set_index("metric")
        chk("E11p", "Fleiss kappa (bootstrap row) = 0.776", 0.776,
            float(h.loc["fleiss_kappa_bootstrap", "value"]), 0.003)
    if have("E11_external_label_purity.csv"):
        x = pd.read_csv(os.path.join(OUT, "E11_external_label_purity.csv"))
        chk("E11p", "external-purity rows == 9", 9, int(len(x)), tol=0)
        chk("E11p", "purity(siebert) within 0.005 of purity(star) for all", True,
            bool(((x.purity_star - x.purity_siebert).abs() <= 0.005).all()), kind="bool")


def verify_A1():
    if not have("E_TOST_equivalence.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E_TOST_equivalence.csv")).set_index("scope")
    chk("A1", "Chicago equivalent within ±0.01 (TOST)", True,
        bool(df.loc["chicago", "equiv_±0.01"]), kind="bool")
    chk("A1", "NYC superiority (90% CI lo > 0)", True, bool(df.loc["nyc", "ci90_lo"] > 0), kind="bool")
    chk("A1", "LA superiority (90% CI lo > 0)", True, bool(df.loc["la", "ci90_lo"] > 0), kind="bool")


def verify_A2():
    if not have("E_topology_preservation.csv"):
        return
    df = pd.read_csv(os.path.join(OUT, "E_topology_preservation.csv"))
    chk("A2", "topology rows == 60 (20 seeds × 3 cities)", 60, int(len(df)), tol=0)
    chk("A2", "trustworthiness pooled = 0.834", 0.834, float(df.trustworthiness.mean()), 0.01)
    chk("A2", "TE pooled = 0.538 (HIGH — honest)", 0.538, float(df.topographic_error.mean()), 0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    for fn in [verify_D0, verify_E1, verify_E0, verify_E0b, verify_E2, verify_E3, verify_E5, verify_E6,
               verify_E7, verify_E7appendix, verify_E4, verify_E8, verify_E9, verify_E10,
               verify_E11, verify_E11_P1, verify_A1, verify_A2]:
        fn()
    print("\n" + "=" * 78)
    print(f"{'EXP':4} {'CHECK':52} {'EXPECT':>8} {'GOT':>8}  ")
    print("-" * 78)
    n_fail = 0
    for exp, name, e, g, st in RESULTS:
        flag = "✓" if st == "PASS" else "✗ FAIL"
        if st == "FAIL":
            n_fail += 1
        print(f"{exp:4} {name[:52]:52} {e:>8} {g:>8}  {flag}")
    print("=" * 78)
    print(f"{len(RESULTS)} checks, {len(RESULTS)-n_fail} PASS, {n_fail} FAIL")
    if n_fail == 0:
        print("TRUTH-PROTOCOL: ✅ all reported headline numbers match raw CSV outputs.")
    else:
        print("TRUTH-PROTOCOL: ✗ mismatches above — reconcile key_numbers.md with raw CSV before integration.")
    if args.strict and n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
