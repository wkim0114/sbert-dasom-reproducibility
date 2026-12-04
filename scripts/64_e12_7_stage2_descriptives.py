"""
64_e12_7_stage2_descriptives.py  —  E12-7 stage 2: POST HOC descriptives for the stage-2 report
=================================================================================================
Everything here was computed AFTER the round-3 key was read (2026-11-20) and is NOT part of the frozen analysis of
61_e12_7_panel_aggregate.py. With one exception (the leave-one-rater-out table, which the analysis side added and which was not requested)
it was asked for by the manuscript-writing side on 2026-11-20 (note of that date, section 4)
after that side had looked at key-free descriptives of the returned workbooks. Every output row carries the label POST_HOC.
The script reads the registered responses and the frozen tables, changes none of them, and refuses to run before the run
log holds the key-read line and the line of the completed key stage of round 3.

Outputs (outputs/E12/):
  E12_7_stage2_agreement.csv          agreement by round and scope: ICC(2,1), ICC(2,k), Fleiss kappa of the labels (functions
                                      of scripts/50), pairwise exact / within-1 agreement and Pearson r for the six rater pairs,
                                      SD of item means and pooled within-item SD. Scopes: round 2 all_90 / random_60 /
                                      most_separated_30 / anchors_12; round 3 all_72 / boundary_60 / anchors_12. The 12 anchors
                                      are the same items and the same raters in both rounds.
  E12_7_stage2_duplicate_reviews.csv  review texts that occur more than once among the 576 exemplar reviews of round 3
                                      (text given as a SHA-256 prefix, never as text): which items, which model, which set.
  E12_7_stage2_item_notes.csv         (a) the items whose keywords overlap the input example of the instruction sheet;
                                      (b) the cross-code pairs of the same City that share 10-14 of their 15 keywords:
                                      row distance and rating differences per rater.
  E12_7_stage2_rater_sensitivity.csv  (added by the analysis side, not requested) leave-one-rater-out versions of the main contrast (boundary of round 3 minus random
                                      of round 2, paired by cluster) and of the session shift on the anchors. No rater is
                                      excluded from the registered analysis; these rows only show how much one rater moves it.
  E12_7_stage2_session_facts.csv      per rater code: logged session, internal last-saved time of the registered file,
                                      registration, hashes. No names.
Regression inside the script (stops on a mismatch): ICC and kappa of round 3 == E12_7_panel_stats.csv; ICC of round 2 ==
E12_6_panel_stats.csv; the full-panel main contrast and session shift == E12_7_panel_stats.csv.
Usage: python 64_e12_7_stage2_descriptives.py
"""
import os, re, sys, io, zipfile, hashlib, itertools, datetime, importlib.util, warnings
sys.dont_write_bytecode = True
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
LOG = os.path.join(OUT, "E12_run_log.md")
SCALES = ["coherence", "actionability", "distinctiveness"]
RATERS = ["r1", "r2", "r3", "r4"]
LABEL = "POST_HOC: computed after the key read of 2026-11-20; requested by the writing side on 2026-11-20; not part of the frozen analysis"
# the leave-one-rater-out table was NOT asked for by the manuscript-writing side (it had asked for a sensitivity by the raters' knowledge
# of the round-2 results, for which the session log leaves nothing to compute: all four raters "no"); the analysis side added it
LABEL_OWN = "POST_HOC: computed after the key read of 2026-11-20; added by the analysis side, not requested; not part of the frozen analysis"
HEAD = r"^- \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[E12-7\] "
EXAMPLE_ITEMS = [84749998, 29262821, 64335343]          # keywords overlap the input example of the instruction sheet (stage-1b report, section 6)
if hasattr(sys.stdout, "buffer") and (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, os.path.join(BASE, "scripts", fn))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def rd(name, **kw):
    return pd.read_csv(os.path.join(OUT, name), encoding="utf-8-sig", **kw)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(df, name):
    assert name.startswith("E12_7_stage2_")
    p = os.path.join(OUT, name)
    df.to_csv(p + ".tmp", index=False, encoding="utf-8", lineterminator="\n"); os.replace(p + ".tmp", p)
    print(f"[out] {name} ({len(df)} rows)")


def icc(long, scale):
    import pingouin as pg
    d = long[["item_id", "rater", scale]].rename(columns={scale: "y"})
    t = pg.intraclass_corr(data=d, targets="item_id", raters="rater", ratings="y").set_index("Type")
    return float(t.loc["ICC(A,1)", "ICC"]), float(t.loc["ICC(A,k)", "ICC"])


def kappa(long):
    from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
    w = long.pivot(index="item_id", columns="rater", values="theme_label")
    cats = sorted(set(w.values.ravel()))
    table, _ = aggregate_raters(w.apply(lambda c: c.map({x: i for i, x in enumerate(cats)})).values, n_cat=len(cats))
    return float(fleiss_kappa(table)), float((table.max(axis=1) >= 3).mean()), float((table.max(axis=1) == 4).mean())


def main():
    log = open(LOG, encoding="utf-8").read()
    if not (re.search(HEAD + r"KEY READ \(", log, re.M) and re.search(HEAD + r"key stage complete: final table ", log, re.M)):
        raise SystemExit("[64] REFUSED: the run log holds no completed key stage of round 3; this script runs only after the frozen aggregation")
    m50 = _load("m50", "50_panel_aggregate.py")
    r3 = pd.concat([rd(f"panel3_responses_{r}.csv") for r in RATERS], ignore_index=True)
    r2 = pd.concat([rd(f"panel_responses_{r}.csv") for r in RATERS], ignore_index=True)
    for d in (r2, r3):
        d["theme_label"] = d.theme_label.map(m50.normalize_label)
    it3, it2 = rd("E12_7_panel_items.csv"), rd("E12_5_panel_items.csv")
    k3 = rd("E12_7_key.csv"); model3 = dict(zip(k3.model_code, k3.model))        # opened after the logged key read only (see the guard above)
    k2 = rd("E12_5_key.csv"); model2 = dict(zip(k2.model_code, k2.model))
    assert len(r3) == 288 and len(r2) == 360 and set(model3.values()) == {"AF", "M6PM"}
    it3["model"] = it3.model_code.map(model3); it2["model"] = it2.model_code.map(model2)
    r3 = r3.merge(it3[["item_id", "model", "city", "cluster_id", "set_type", "r2_random_item_id"]], on="item_id", validate="m:1")
    r2 = r2.merge(it2[["item_id", "model", "city", "cluster_id", "set_type"]], on="item_id", validate="m:1")
    anchors2 = set(it3[it3.set_type == "anchor"].r2_random_item_id.astype(int))
    assert len(anchors2) == 12 and anchors2 <= set(it2[it2.set_type == "random"].item_id)
    st3, st2 = rd("E12_7_panel_stats.csv"), rd("E12_6_panel_stats.csv")
    scopes = [("round2", "all_90", r2), ("round2", "random_60", r2[r2.set_type == "random"]),
              ("round2", "most_separated_30", r2[r2.set_type == "boundary"]), ("round2", "anchors_12", r2[r2.item_id.isin(anchors2)]),
              ("round3", "all_72", r3), ("round3", "boundary_60", r3[r3.set_type == "boundary"]), ("round3", "anchors_12", r3[r3.set_type == "anchor"])]

    # ---------------------------------------------------------------- agreement
    A = []
    aadd = lambda rnd, scope, n, metric, value, scale="", pair="", note="": A.append(
        {"round": rnd, "scope": scope, "n_items": n, "scale": scale, "rater_pair": pair, "metric": metric, "value": value, "note": note, "label": LABEL})
    for rnd, scope, d in scopes:
        n = int(d.item_id.nunique())
        assert len(d) == 4 * n
        for s in SCALES:
            i1, ik = icc(d, s)
            aadd(rnd, scope, n, "ICC21", round(i1, 4), s, note="two-way random, absolute agreement, single rater (pingouin ICC(A,1))")
            aadd(rnd, scope, n, "ICC2k", round(ik, 4), s, note="two-way random, absolute agreement, mean of 4 raters (pingouin ICC(A,k))")
            w = d.pivot(index="item_id", columns="rater", values=s)[RATERS]
            aadd(rnd, scope, n, "sd_item_means", round(float(w.mean(axis=1).std(ddof=1)), 4), s, note="SD (ddof=1) over items of the 4-rater item mean")
            aadd(rnd, scope, n, "pooled_within_item_sd", round(float(np.sqrt(w.var(axis=1, ddof=1).mean())), 4), s,
                 note="square root of the mean within-item variance across the 4 raters (ddof=1)")
            aadd(rnd, scope, n, "mean_rating", round(float(w.values.mean()), 4), s)
        kp, maj, una = kappa(d)
        aadd(rnd, scope, n, "fleiss_kappa_theme_label", round(kp, 4)); aadd(rnd, scope, n, "majority_label_share_ge3of4", round(maj, 4))
        aadd(rnd, scope, n, "unanimous_label_share", round(una, 4))
        W = {s: d.pivot(index="item_id", columns="rater", values=s)[RATERS] for s in SCALES}
        for a, b in itertools.combinations(RATERS, 2):
            xa = np.concatenate([W[s][a].values for s in SCALES]); xb = np.concatenate([W[s][b].values for s in SCALES])
            note = f"{len(xa)} cells = {n} items x 3 scales"
            aadd(rnd, scope, n, "pair_exact_agreement", round(float((xa == xb).mean()), 4), "all_three", f"{a}-{b}", note)
            aadd(rnd, scope, n, "pair_within_1", round(float((np.abs(xa - xb) <= 1).mean()), 4), "all_three", f"{a}-{b}", note)
            aadd(rnd, scope, n, "pair_pearson_r", round(float(np.corrcoef(xa, xb)[0, 1]), 4), "all_three", f"{a}-{b}", note)
            for s in SCALES:
                aadd(rnd, scope, n, "pair_exact_agreement", round(float((W[s][a] == W[s][b]).mean()), 4), s, f"{a}-{b}")
                aadd(rnd, scope, n, "pair_within_1", round(float(((W[s][a] - W[s][b]).abs() <= 1).mean()), 4), s, f"{a}-{b}")
    A = pd.DataFrame(A)
    # regression against the frozen / registered tables
    g = lambda d, **k: d[np.logical_and.reduce([d[c] == v for c, v in k.items()])]
    for s in SCALES:
        for sc3, mine in (("all_72", "all_72"), ("boundary_60", "boundary_60")):
            for met in ("ICC21", "ICC2k"):
                a_ = float(g(A, round="round3", scope=mine, scale=s, metric=met).value.iloc[0]); b_ = float(g(st3, section="agreement", metric=met, scale=s, scope=sc3).value.iloc[0])
                assert abs(a_ - b_) < 6e-5, ("round 3", s, met, a_, b_)
        for sc2, mine in (("all_90", "all_90"), ("random", "random_60"), ("boundary", "most_separated_30")):
            for met in ("ICC21", "ICC2k"):
                a_ = float(g(A, round="round2", scope=mine, scale=s, metric=met).value.iloc[0]); b_ = float(g(st2, section="agreement", metric=met, scale=s, scope=sc2).value.iloc[0])
                assert abs(a_ - b_) < 6e-5, ("round 2", s, met, a_, b_)
    for sc in ("all_72", "boundary_60"):
        a_ = float(g(A, round="round3", scope=sc, metric="fleiss_kappa_theme_label").value.iloc[0])
        b_ = float(st3[(st3.section == "agreement") & (st3.metric == "fleiss_kappa_theme_label") & (st3.scope == sc)].value.iloc[0])
        assert abs(a_ - b_) < 6e-5, (sc, a_, b_)
    print("[64] regression: ICC of round 3 (2 scopes) and round 2 (3 scopes), kappa of round 3 == stored tables")
    write(A, "E12_7_stage2_agreement.csv")

    # ---------------------------------------------------------------- duplicate review texts
    ix3 = rd("E12_7_exemplar_indices.csv"); ix2 = rd("E12_5_exemplar_indices.csv")
    rows_of = {}
    for r in it3.itertuples():
        if r.set_type == "boundary":
            q = ix3[(ix3.city == r.city) & (ix3.model == r.model) & (ix3.cluster_id == r.cluster_id) & (ix3.set_type == "boundary")]
        else:
            q = ix2[(ix2.city == r.city) & (ix2.model == r.model) & (ix2.cluster_id == r.cluster_id) & (ix2.set_type == "random")]
        assert len(q) == 1, (r.item_id, len(q))
        rows_of[int(r.item_id)] = [int(x) for x in str(q.row_indices.iloc[0]).split(",")]
    cells = []
    for r in it3.itertuples():
        for k in range(1, 9):
            cells.append({"item_id": int(r.item_id), "k": k, "text": str(getattr(r, f"review_{k}")).strip(), "city": r.city, "model": r.model, "code": r.model_code,
                          "set_type": r.set_type, "cluster_id": int(r.cluster_id), "row_index": rows_of[int(r.item_id)][k - 1]})
    C = pd.DataFrame(cells)
    assert len(C) == 576
    D = []
    for txt, gdf in C.groupby("text"):
        if len(gdf) < 2:
            continue
        for (i, a), (j, b) in itertools.combinations(list(gdf.iterrows()), 2):
            same_row = bool(a.city == b.city and a.row_index == b.row_index)
            kind = ("same review in the boundary sets of both models" if (a.set_type == b.set_type == "boundary" and a.model != b.model and same_row)
                    else "same review in an anchor (round-2 random set) and a boundary set" if ({a.set_type, b.set_type} == {"anchor", "boundary"} and same_row)
                    else "same review in two anchors" if (a.set_type == b.set_type == "anchor" and same_row)
                    else "same review in two boundary sets of one model" if (a.set_type == b.set_type == "boundary" and same_row)
                    else "different reviews with the same masked text")
            D.append({"text_sha256_16": sha(txt.encode("utf-8"))[:16], "text_len_chars": len(txt), "occurrences_of_text": len(gdf), "city_a": a.city, "city_b": b.city,
                      "item_a": a.item_id, "model_a": a.model, "code_a": a.code, "set_a": a.set_type, "cluster_a": a.cluster_id, "review_no_a": a.k, "row_index_a": a.row_index,
                      "item_b": b.item_id, "model_b": b.model, "code_b": b.code, "set_b": b.set_type, "cluster_b": b.cluster_id, "review_no_b": b.k, "row_index_b": b.row_index,
                      "same_review_row": same_row, "kind": kind, "label": LABEL})
    D = pd.DataFrame(D)
    print(f"[64] review cells 576, distinct texts {C.text.nunique()}, duplicate pairs {len(D)}; by kind: {D.kind.value_counts().to_dict() if len(D) else {}}")
    write(D, "E12_7_stage2_duplicate_reviews.csv")

    # ---------------------------------------------------------------- item notes: example-overlap items, near-identical keyword pairs
    order = pd.concat([rd(f"E12_7_rater_order_{r}.csv").assign(rater=r) for r in RATERS])
    pos = {(r_.rater, int(r_.item_id)): int(r_.order_index) for r_ in order.itertuples()}
    N = []
    im3 = r3.groupby("item_id")[SCALES].mean()
    for iid in EXAMPLE_ITEMS:
        row = it3[it3.item_id == iid].iloc[0]
        peers = r3[(r3.model == row.model) & (r3.set_type == row.set_type) & (r3.item_id != iid)].groupby("item_id")[SCALES].mean()
        for s in SCALES:
            vals = r3[r3.item_id == iid].set_index("rater")[s].reindex(RATERS)
            N.append({"note_type": "example_overlap_item", "item_a": iid, "item_b": "", "city": row.city, "model_a": row.model, "model_b": "", "set_a": row.set_type, "set_b": "",
                      "shared_keywords_of_15": "", "scale": s, "item_mean_a": round(float(im3.loc[iid, s]), 4), "item_mean_b": "",
                      "per_rater_a": " ".join(f"{r}:{int(vals[r])}" for r in RATERS), "per_rater_b": "",
                      "position_or_distance": " ".join(f"{r}:{pos[(r, iid)]}" for r in RATERS),
                      "context": f"mean of the other {len(peers)} {row.model} {row.set_type} items {peers[s].mean():.4f} (SD {peers[s].std(ddof=1):.4f}); "
                                 f"percentile of this item among them {100 * float((peers[s] <= im3.loc[iid, s]).mean()):.0f}",
                      "label": LABEL})
        labs = r3[r3.item_id == iid].set_index("rater").theme_label.reindex(RATERS)
        N.append({"note_type": "example_overlap_item", "item_a": iid, "item_b": "", "city": row.city, "model_a": row.model, "model_b": "", "set_a": row.set_type, "set_b": "",
                  "shared_keywords_of_15": "", "scale": "theme_label", "item_mean_a": "", "item_mean_b": "", "per_rater_a": " | ".join(f"{r}:{labs[r]}" for r in RATERS),
                  "per_rater_b": "", "position_or_distance": "", "context": f"distinct labels among the 4 raters: {labs.nunique()}", "label": LABEL})
    kw = {int(r.item_id): set(str(r.top15_keywords).split(", ")) for r in it3.itertuples()}
    info = it3.set_index("item_id")
    pairs = []
    for a, b in itertools.combinations(sorted(kw), 2):
        if info.loc[a, "city"] == info.loc[b, "city"] and info.loc[a, "model_code"] != info.loc[b, "model_code"] and 10 <= len(kw[a] & kw[b]) <= 14:
            pairs.append((a, b, len(kw[a] & kw[b])))
    print(f"[64] cross-code pairs of one City sharing 10-14 of 15 keywords: {len(pairs)} (shared counts {sorted(p[2] for p in pairs)})")
    R3 = {s: r3.pivot(index="item_id", columns="rater", values=s)[RATERS] for s in SCALES}
    close = sum(1 for a, b, _ in pairs for r in RATERS if abs(pos[(r, a)] - pos[(r, b)]) < 12)
    adj = [(r, a, b) for a, b, _ in pairs for r in RATERS if abs(pos[(r, a)] - pos[(r, b)]) == 1]
    for a, b, n_sh in pairs:
        for s in SCALES:
            N.append({"note_type": "near_identical_keyword_pair", "item_a": a, "item_b": b, "city": info.loc[a, "city"], "model_a": info.loc[a, "model"], "model_b": info.loc[b, "model"],
                      "set_a": info.loc[a, "set_type"], "set_b": info.loc[b, "set_type"], "shared_keywords_of_15": n_sh, "scale": s,
                      "item_mean_a": round(float(im3.loc[a, s]), 4), "item_mean_b": round(float(im3.loc[b, s]), 4),
                      "per_rater_a": " ".join(f"{r}:{int(R3[s].loc[a, r])}" for r in RATERS), "per_rater_b": " ".join(f"{r}:{int(R3[s].loc[b, r])}" for r in RATERS),
                      "position_or_distance": " ".join(f"{r}:{abs(pos[(r, a)] - pos[(r, b)])}" for r in RATERS),
                      "context": "row distance between the two items per rater; ratings as entered", "label": LABEL})
    # summary rows: identical ratings within a pair, by row distance
    for s in SCALES + ["all_three"]:
        for name, cond in (("distance_lt_12", lambda d_: d_ < 12), ("distance_ge_12", lambda d_: d_ >= 12), ("adjacent", lambda d_: d_ == 1)):
            eq, ab, n_ = [], [], 0
            for a, b, _ in pairs:
                for r in RATERS:
                    if cond(abs(pos[(r, a)] - pos[(r, b)])):
                        for s_ in (SCALES if s == "all_three" else [s]):
                            eq.append(R3[s_].loc[a, r] == R3[s_].loc[b, r]); ab.append(abs(R3[s_].loc[a, r] - R3[s_].loc[b, r])); n_ += 1
            N.append({"note_type": "near_identical_keyword_pair_summary", "item_a": "", "item_b": "", "city": "", "model_a": "", "model_b": "", "set_a": "", "set_b": "",
                      "shared_keywords_of_15": "", "scale": s, "item_mean_a": "", "item_mean_b": "", "per_rater_a": "", "per_rater_b": "", "position_or_distance": name,
                      "context": f"rater x pair x scale cells {n_}; identical rating in {int(np.sum(eq))} ({(100 * np.mean(eq) if n_ else float('nan')):.1f} %); mean absolute difference "
                                 f"{(np.mean(ab) if n_ else float('nan')):.3f}", "label": LABEL})
    print(f"[64] rater x pair cases closer than 12 rows: {close} of {4 * len(pairs)}; adjacent: {len(adj)} {[(r, a, b) for r, a, b in adj]}")
    write(pd.DataFrame(N), "E12_7_stage2_item_notes.csv")

    # ---------------------------------------------------------------- leave-one-rater-out
    S = []
    bnd = it3[it3.set_type == "boundary"][["item_id", "model", "r2_random_item_id"]]
    anc = it3[it3.set_type == "anchor"][["item_id", "r2_random_item_id"]]
    for drop in [None] + RATERS:
        keep = [r for r in RATERS if r != drop]
        m3 = r3[r3.rater.isin(keep)].groupby("item_id")[SCALES].mean(); m2 = r2[r2.rater.isin(keep)].groupby("item_id")[SCALES].mean()
        tag = "all four raters" if drop is None else f"without {drop}"
        for s in SCALES:
            sh = (m3.loc[anc.item_id, s].values - m2.loc[anc.r2_random_item_id.astype(int), s].values)
            S.append({"subset": tag, "n_raters": len(keep), "model": "", "scale": s, "metric": "s_anchor_item_mean_r3_minus_r2", "value": round(float(sh.mean()), 4),
                      "p_wilcoxon": "", "n": 12, "label": LABEL_OWN})
            for model in ("M6PM", "AF"):
                q = bnd[bnd.model == model]
                d = m3.loc[q.item_id, s].values - m2.loc[q.r2_random_item_id.astype(int), s].values
                nz = d[d != 0]
                p = float(stats.wilcoxon(nz).pvalue) if len(nz) else float("nan")
                S.append({"subset": tag, "n_raters": len(keep), "model": model, "scale": s, "metric": "boundary_r3_minus_random_r2", "value": round(float(d.mean()), 4),
                          "p_wilcoxon": round(p, 6), "n": 30, "label": LABEL_OWN})
                S.append({"subset": tag, "n_raters": len(keep), "model": model, "scale": s, "metric": "boundary_minus_random_minus_s", "value": round(float(d.mean() - sh.mean()), 4),
                          "p_wilcoxon": "", "n": 30, "label": LABEL_OWN})
    S = pd.DataFrame(S)
    full = S[S.subset == "all four raters"]
    for s in SCALES:
        a_ = float(full[(full.metric == "s_anchor_item_mean_r3_minus_r2") & (full.scale == s)].value.iloc[0])
        b_ = float(st3[(st3.section == "session_shift") & (st3.scale == s)].value.iloc[0]); assert abs(a_ - b_) < 6e-5, ("s", s, a_, b_)
        for model in ("M6PM", "AF"):
            a_ = float(full[(full.metric == "boundary_r3_minus_random_r2") & (full.scale == s) & (full.model == model)].value.iloc[0])
            u = st3[(st3.section == "unblinded") & (st3.metric == f"{model}:boundary_r3_minus_random_r2") & (st3.scale == s)].iloc[0]
            assert abs(a_ - float(u.value)) < 6e-5, (model, s, a_, u.value)
            p_ = float(full[(full.metric == "boundary_r3_minus_random_r2") & (full.scale == s) & (full.model == model)].p_wilcoxon.iloc[0])
            assert abs(p_ - float(u.p)) < 2e-6, (model, s, p_, u.p)
    print("[64] regression: full-panel main contrast (value, Wilcoxon p) and session shift == E12_7_panel_stats.csv")
    write(S, "E12_7_stage2_rater_sensitivity.csv")

    # ---------------------------------------------------------------- session facts (no names)
    rec = rd("E12_7_workbook_receipts.csv", dtype=str, keep_default_na=False); rec = rec[rec.status == "active"].set_index("rater")
    man = rd("E12_7_extraction_manifest.csv", dtype=str, keep_default_na=False).set_index("rater")
    ses = rd("E12_7_session_log.csv", dtype=str, keep_default_na=False).set_index("rater")
    F, ACC = [], {}
    for r in RATERS:
        p = os.path.join(OUT, "panel3_returned", f"E12_7_panel_workbook_{r}.xlsx")
        raw = open(p, "rb").read()
        assert sha(raw) == rec.loc[r, "sha256"] == man.loc[r, "workbook_sha256"]
        z = zipfile.ZipFile(io.BytesIO(raw))
        wbx = z.read("xl/workbook.xml").decode("utf-8", "replace"); core = z.read("docProps/core.xml").decode("utf-8", "replace")
        lmb = re.search(r"<cp:lastModifiedBy>([^<]*)<", core)
        mod = datetime.datetime.strptime(rec.loc[r, "wb_modified_utc"][:19], "%Y-%m-%dT%H:%M:%S") + datetime.timedelta(hours=9)
        end = datetime.datetime.strptime(ses.loc[r, "date"] + " " + ses.loc[r, "end_time"], "%Y-%m-%d %H:%M")
        d = r3[r3.rater == r].sort_values("item_id")
        canon = "\n".join(f"{int(x.item_id)}|{x.theme_label}|{int(x.coherence)}|{int(x.actionability)}|{int(x.distinctiveness)}" for x in d.itertuples())
        F.append({"rater": r, "session_date": ses.loc[r, "date"], "session_start": ses.loc[r, "start_time"], "session_end": ses.loc[r, "end_time"], "mode": ses.loc[r, "mode"],
                  "supervisor": ses.loc[r, "supervisor"], "same_person_as_round2": ses.loc[r, "same_person_as_round2"],
                  "round2_materials_closed": ses.loc[r, "round2_materials_closed"], "round2_results_known_to_rater": ses.loc[r, "round2_results_known_to_rater"],
                  "workbook_last_saved_kst": mod.strftime("%Y-%m-%d %H:%M:%S"), "minutes_last_saved_after_session_end": int(round((mod - end).total_seconds() / 60)),
                  "registered_at": rec.loc[r, "registered_at"], "workbook_sha256": rec.loc[r, "sha256"], "workbook_bytes": rec.loc[r, "bytes"],
                  "responses_sha256": man.loc[r, "responses_sha256"], "response_content_digest": sha(canon.encode("utf-8")),
                  "last_saved_by_account": ("" if not lmb else ACC.setdefault(lmb.group(1), f"account_{len(ACC) + 1}")),   # grouping only: no name, no hash of a name
                  "excel_window": " ".join(re.findall(r'(?:xWindow|yWindow|windowWidth|windowHeight)="-?\d+"', wbx)),
                  "revIDLastSave": (re.search(r'revIDLastSave="(\d+)"', wbx) or [None, ""])[1],
                  "session_log_entry": "dictated by the corresponding author on 2026-11-20, entered by Claude Code", "label": LABEL})
    write(pd.DataFrame(F), "E12_7_stage2_session_facts.csv")
    print("[DONE] 64 stage-2 descriptives (post hoc)")


if __name__ == "__main__":
    main()
