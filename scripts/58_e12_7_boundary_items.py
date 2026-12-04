"""
58_e12_7_boundary_items.py  —  E12-7: boundary exemplars (corrected definition), anchors, blinding, rater orders
=================================================================================================================
Background: the E12-5 "boundary" set took the 8 SMALLEST SIGNED margins and therefore holds the most-separated reviews.
Definition used here (fixed before running, E12-7 instruction §1; same space and centroids as E12-5 = scripts/36):
    E = unit-normalised SBERT input embeddings, centroid(c) = normalised mean of the members of merged cluster c,
    d = cosine distance,  m(x) = d(x, c_own) - min over o != c in the same polarity group of d(x, c_o),
    boundary(c) = the 8 members with the smallest |m(x)|; ties broken by ascending row index; no other filter.
Verification right after selection (ALL must pass; a V2 failure stops the script with exit code 2):
    V1  an independent recomputation (different code path: sklearn normalisation, scipy cdist, argpartition) returns the
        same 8 ids in every one of the 60 clusters
    V2  mean |m| of the selected set is smaller than that of the E12-5 random, centroid and most-separated sets of the cluster
    V3  per-cluster distribution of m and the 8 selected values -> E12_7_margin_audit.csv
    V4  overlap of the selected reviews with the round-2 random / most-separated / centroid exemplars (allowed, reported)
Items (72, composition fixed by the corresponding author 2026-11-13): 30 M6PM + 30 AF boundary items (3 cities x 10
clusters, same runs and keyword profiles as E12-5) + 6 + 6 anchors = round-2 random items re-presented unchanged, two per
city x model stratum, drawn with default_rng(20261113) (strata in the order M6PM, AF x nyc, chicago, la; items of a
stratum sorted by cluster id).  Codes P/Q: default_rng(20261114), written to E12_7_key.csv (this script never prints the
mapping; no other script may read the key before the blind aggregation is saved).  New 8-digit item ids, disjoint from the
E12-5 ids.  Rater orders: permutations of the 72 ids are drawn one after another from default_rng([43, r]) and the first
that meets four constraints is used (the number of draws is written to E12_7_rater_order_draws.csv): no City and no code
4 times in a row (instruction §3.3); 6 anchors in positions 1-36 and 6 in 37-72; the two items of each of the 12 pairs
with the same keyword list (an anchor and the boundary item of the same cluster) at least 12 rows apart (the last two:
decision D3 of the corresponding author, 2026-11-14 — the first version of the orders used the first two only and was never
distributed).  No blocks.  PII masking = scripts/36 mask() (v4, the final round-2 rule,
unchanged), per-city corpus gate, followed by the corrections of the independent post-masking review (instruction §3.5):
E12_7_mask_review_overrides.csv lists, for a review (city, row index), the character spans of the rule's output that the
review found to be residual personal names; each span becomes [NAME].  The table holds positions and a SHA-256 of the
rule's output only (no names); a hash mismatch stops the script.  Anchors are round-2 items and are not re-masked.
Outputs (outputs/E12/, new names only; E12-5 / E12-6 files are read, never written):
  E12_7_margin_audit.csv, E12_7_selection_checks.csv, E12_7_exemplar_indices.csv, E12_7_exemplar_auto.csv,
  E12_7_panel_items.csv (72 rows), E12_7_key.csv, E12_7_rater_order_r1..r4.csv, E12_7_rater_order_draws.csv
Usage: python 58_e12_7_boundary_items.py [--verify_only] [--after_freeze "<reason>"]
  --verify_only    recomputes V1-V4 and COMPARES the four tables with the files on disk; writes no project file (importing the
                   evaluation code through scripts/36 creates an empty folder "figures" in the current directory if there is none).
  Once a design freeze exists (62) the script refuses to regenerate the design files; --after_freeze "<reason>" (logged) lifts
  that for a change decided by the corresponding author, and 62 --write --reason must follow before any registration.
"""
import os, sys, io, re, hashlib, argparse, datetime, importlib.util
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
import pandas as pd

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
_spec = importlib.util.spec_from_file_location("m36", os.path.join(BASE, "scripts", "36_e12_5_exemplars.py"))
m36 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(m36)       # load_model, unit, mask, set_corpus (utf-8 stdout set there)

OUT = os.path.join(BASE, "outputs", "E12")
CITIES, MODELS, N_EX = m36.CITIES, m36.MODELS, 8
SEED_ANCHOR, SEED_CODE, SEED_ID, SEED_ROWS = 20261113, 20261114, 20261115, 20261116
pol_of = lambda c: "positive" if c <= 5 else "negative"


OVERRIDE_CSV = os.path.join(OUT, "E12_7_mask_review_overrides.csv")
OVERRIDES, OVERRIDE_USED = {}, {}
if os.path.exists(OVERRIDE_CSV):
    for _r in pd.read_csv(OVERRIDE_CSV, dtype={"spans": str, "masked_sha256": str}).itertuples():
        _sp = [tuple(int(v) for v in s.split("-")) for s in _r.spans.split(";")]
        assert len(_sp) == int(_r.n_spans) and all(a < b for a, b in _sp) and all(x[1] <= y[0] for x, y in zip(_sp, _sp[1:]))
        OVERRIDES[(_r.city, int(_r.row_index))] = (_r.masked_sha256, _sp)


def mask_reviewed(city, i, text):
    """scripts/36 mask() (unchanged round-2 rule), then the position overrides of the independent post-masking review."""
    t = m36.mask(text)
    ov = OVERRIDES.get((city, int(i)))
    if ov is None:
        return t
    sha, spans = ov
    if hashlib.sha256(t.encode("utf-8")).hexdigest() != sha:
        raise SystemExit(f"[58] STOP: mask output of {city} row {i} differs from the text the review override was made for")
    for s, e in reversed(spans):
        t = t[:s] + "[NAME]" + t[e:]
    OVERRIDE_USED[(city, int(i))] = len(spans)
    return t


def margins(E, merged, c, cl_ids, cent):
    """Signed margin m(x) for the members of cluster c — the computation of scripts/36 (lines 319-327), unchanged."""
    idx = np.where(merged == c)[0]
    d_own = 1 - E[idx] @ cent[c]
    others = [o for o in cl_ids if o != c and pol_of(o) == pol_of(c)]
    d_oth = np.min(np.stack([1 - E[idx] @ cent[o] for o in others], axis=1), axis=1)
    return idx, d_own - d_oth, E[idx] @ cent[c]


def select_boundary(idx, m):
    """8 smallest |m|; ties -> ascending row index (idx is ascending, lexsort's last key is the primary one)."""
    order = np.lexsort((idx, np.abs(m)))
    return idx[order[:N_EX]], m[order[:N_EX]]


def select_boundary_independent(emb, merged, c):
    """V1: separate code path — sklearn normalisation, scipy cosine cdist, argpartition; never calls margins()."""
    from sklearn.preprocessing import normalize
    from scipy.spatial.distance import cdist
    X = normalize(np.asarray(emb, dtype=np.float64))
    ids = np.array(sorted(set(merged.tolist())))
    cents = normalize(np.vstack([X[merged == k].mean(axis=0) for k in ids]))
    rows = np.flatnonzero(merged == c)
    D = cdist(X[rows], cents, metric="cosine")
    own = int(np.flatnonzero(ids == c)[0])
    same = np.array([(k != c) and ((k <= 5) == (c <= 5)) for k in ids])
    a = np.abs(D[:, own] - D[:, same].min(axis=1))
    part = np.argpartition(a, N_EX - 1)[:N_EX]
    thr = a[part].max()
    cand = np.flatnonzero(a <= thr)                       # all members up to the 8th value, so ties are resolved explicitly
    cand = cand[np.lexsort((rows[cand], a[cand]))][:N_EX]
    return rows[cand]


HALF, MIN_PAIR_DISTANCE, MAX_RUN, MAX_DRAWS = 36, 12, 3, 100_000_000


def order_tables(it):
    """Lookup tables for the order constraints, aligned with the ascending item ids.
    'Same-keyword pair' = an anchor and the boundary item of the same cluster: both link to the same round-2 random item and
    carry the same City and the same 15 keywords (asserted); there are 12 such pairs, and no other two items share a list."""
    ids = it.item_id.values.astype(np.int64)
    srt = np.argsort(ids)
    sid = ids[srt]
    kw = it.groupby(["city", "top15_keywords"]).item_id.apply(lambda s: tuple(sorted(int(v) for v in s)))
    lk = it.groupby("r2_random_item_id").item_id.apply(lambda s: tuple(sorted(int(v) for v in s)))
    pairs = sorted(v for v in lk if len(v) == 2)
    assert len(pairs) == 12 and sorted(v for v in kw if len(v) == 2) == pairs and max(len(v) for v in kw) == 2 and max(len(v) for v in lk) == 2
    st = it.set_index("item_id").set_type
    assert all(sorted([st[a], st[b]]) == ["anchor", "boundary"] for a, b in pairs)
    return {"ids": it.item_id.values, "sid": sid, "city": pd.factorize(it.city.values[srt])[0], "code": pd.factorize(it.model_code.values[srt])[0],
            "anchor": (it.set_type.values[srt] == "anchor"), "pa": np.searchsorted(sid, [a for a, _ in pairs]), "pb": np.searchsorted(sid, [b for _, b in pairs])}


def _run4(v):
    """True if a value occurs 4 times in a row."""
    return bool(((v[:-3] == v[1:-2]) & (v[1:-2] == v[2:-1]) & (v[2:-1] == v[3:])).any())


def draw_order(r, it, A):
    """Permutations are drawn one after another from default_rng([43, r]) (the generator and the call of the first version of
    the orders); the first one that meets all four constraints is used. Returns (item ids in presentation order, number of draws).
    Constraints: (1) no City 4 times in a row, (2) no code 4 times in a row [instruction §3.3]; (3) 6 anchors in positions 1-36
    and 6 in 37-72, (4) the two items of each of the 12 same-keyword pairs at least 12 rows apart [author decision D3, 2026-11-14]."""
    orng = np.random.default_rng([43, r])
    pos = np.empty(72, dtype=np.int64); ar = np.arange(72)
    for n in range(1, MAX_DRAWS + 1):
        seq = orng.permutation(A["ids"])
        k = np.searchsorted(A["sid"], seq)                # row of every presented item in the sorted-id tables
        if int(A["anchor"][k[:HALF]].sum()) != 6:
            continue
        pos[k] = ar
        if int(np.abs(pos[A["pa"]] - pos[A["pb"]]).min()) < MIN_PAIR_DISTANCE:
            continue
        if _run4(A["city"][k]) or _run4(A["code"][k]):
            continue
        return [int(v) for v in seq], n
    raise RuntimeError(f"rater {r}: no permutation met the four constraints in {MAX_DRAWS:,} draws")


def order_facts(seq, A):
    """The four constrained quantities of a stored order, computed without the vectorised tests of draw_order (plain loops)."""
    k = [int(np.flatnonzero(A["sid"] == v)[0]) for v in seq]
    where = {kk: p for p, kk in enumerate(k)}

    def longest(vals):
        best = run = 1
        for a, b in zip(vals, vals[1:]):
            run = run + 1 if a == b else 1
            best = max(best, run)
        return best
    apos = [p + 1 for p, kk in enumerate(k) if A["anchor"][kk]]
    f = {"anchors_pos_1_36": sum(p <= HALF for p in apos), "anchors_pos_37_72": sum(p > HALF for p in apos),
         "min_pair_distance": min(abs(where[int(a)] - where[int(b)]) for a, b in zip(A["pa"], A["pb"])),
         "max_run_city": longest([int(A["city"][kk]) for kk in k]), "max_run_code": longest([int(A["code"][kk]) for kk in k]),
         "anchor_positions": " ".join(map(str, apos))}
    assert f["anchors_pos_1_36"] == 6 and f["anchors_pos_37_72"] == 6 and f["min_pair_distance"] >= MIN_PAIR_DISTANCE
    assert f["max_run_city"] <= MAX_RUN and f["max_run_code"] <= MAX_RUN
    return f


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--verify_only", action="store_true")
    ap.add_argument("--after_freeze", default="", metavar="REASON")
    args = ap.parse_args()
    verify_only = args.verify_only
    if not verify_only and (os.path.exists(os.path.join(OUT, "E12_7_workbook_receipts.csv")) or os.path.isdir(os.path.join(OUT, "panel3_returned")) or
                            any(os.path.exists(os.path.join(OUT, f"panel3_responses_r{k}.csv")) for k in range(1, 5))):
        raise SystemExit("[58] ABORT: round-3 workbooks have been registered / extracted — the item set is frozen")
    _lp = os.path.join(OUT, "E12_run_log.md")
    if not verify_only and (os.path.exists(os.path.join(OUT, "E12_7_design_freeze.csv"))
                            or (os.path.exists(_lp) and re.search(r"^- \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[E12-7\] " + "DESIGN (RE-)?FREEZE: ",
                                                                     open(_lp, encoding="utf-8").read(), re.M))):
        if not args.after_freeze.strip():
            raise SystemExit("[58] REFUSED: a design freeze exists — item table, exemplar tables and rater orders are pinned. --verify_only checks them "
                             "without writing. A regeneration needs --after_freeze \"<reason>\" and then 62 --write --reason (before any registration).")
        _glue = ""                                        # a marker must start a line
        if os.path.exists(_lp) and os.path.getsize(_lp) > 0:
            with open(_lp, "rb") as f:
                f.seek(-1, 2); _glue = "" if f.read(1) == b"\n" else "\n"
        with open(_lp, "a", encoding="utf-8") as f:
            f.write(_glue + f"- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [E12-7] 58: design files REGENERATED AFTER THE DESIGN FREEZE; reason: "
                    f"{' '.join(args.after_freeze.split())} (the freeze must be renewed with 62 --write --reason before any registration)\n")
    r2ix = pd.read_csv(os.path.join(OUT, "E12_5_exemplar_indices.csv"))
    r2auto = pd.read_csv(os.path.join(OUT, "E12_5_exemplar_auto.csv")).set_index(["model", "city", "cluster_id", "set_type"]).mean_margin
    r2set = {(r.model, r.city, int(r.cluster_id), r.set_type): np.array(list(map(int, r.row_indices.split(",")))) for r in r2ix.itertuples()}
    audit, checks, ix_rows, auto_rows, boundary_items = [], [], [], [], []
    v1_ok = v2_ok = 0
    reg_max = 0.0
    for mi, model in enumerate(MODELS):
        for ci, city in enumerate(CITIES):
            merged, meta, emb, kw = m36.load_model(model, city)
            m36.set_corpus(meta["text"])
            E = m36.unit(emb)
            cl_ids = sorted(np.unique(merged))
            assert cl_ids == list(range(1, 11)), (model, city, cl_ids)
            cent = {c: m36.unit(E[merged == c].mean(axis=0)) for c in cl_ids}
            kws = {int(c): g.sort_values("rank").keyword.astype(str).tolist() for c, g in kw.groupby("cluster")}
            for c in cl_ids:
                idx, m, cos = margins(E, merged, c, cl_ids, cent)
                m = m.astype(np.float64)
                sel, sel_m = select_boundary(idx, m)
                pos = {int(i): k for k, i in enumerate(idx)}
                # regression: this m reproduces the mean margins stored by 36 for its three sets (same space, same centroids)
                for st in ("centroid", "random", "boundary"):
                    mm = float(np.mean([m[pos[i]] for i in r2set[(model, city, c, st)]]))
                    reg_max = max(reg_max, abs(round(mm, 4) - float(r2auto[(model, city, c, st)])))
                # V1
                ind = select_boundary_independent(emb, merged, c)
                same_set = set(ind.tolist()) == set(sel.tolist()); same_order = ind.tolist() == sel.tolist()
                v1_ok += int(same_set)
                # V2
                absm = lambda rows: float(np.mean([abs(m[pos[i]]) for i in rows]))
                a_sel = float(np.abs(sel_m).mean())
                a_rnd, a_cen, a_sep = absm(r2set[(model, city, c, "random")]), absm(r2set[(model, city, c, "centroid")]), absm(r2set[(model, city, c, "boundary")])
                ok2 = a_sel < a_rnd and a_sel < a_cen and a_sel < a_sep
                v2_ok += int(ok2)
                # V4
                ov = {st: len(set(sel.tolist()) & set(r2set[(model, city, c, st)].tolist())) for st in ("random", "boundary", "centroid")}
                checks.append({"model": model, "city": city, "cluster_id": int(c), "polarity": pol_of(c), "n_members": int(len(idx)),
                               "V1_same_ids": bool(same_set), "V1_same_order": bool(same_order),
                               "mean_abs_m_boundary": round(a_sel, 6), "mean_abs_m_r2_random": round(a_rnd, 6),
                               "mean_abs_m_r2_centroid": round(a_cen, 6), "mean_abs_m_r2_most_separated": round(a_sep, 6), "V2_smaller_than_all": bool(ok2),
                               "V4_overlap_r2_random": ov["random"], "V4_overlap_r2_most_separated": ov["boundary"], "V4_overlap_r2_centroid": ov["centroid"]})
                # V3
                q = np.percentile(m, [5, 25, 50, 75, 95])
                audit.append({"model": model, "city": city, "cluster_id": int(c), "polarity": pol_of(c), "n_members": int(len(idx)),
                              "m_min": round(float(m.min()), 6), "m_p5": round(float(q[0]), 6), "m_p25": round(float(q[1]), 6), "m_p50": round(float(q[2]), 6),
                              "m_p75": round(float(q[3]), 6), "m_p95": round(float(q[4]), 6), "m_max": round(float(m.max()), 6),
                              "share_m_gt_0": round(float((m > 0).mean()), 4),
                              "selected_m": "; ".join(f"{v:+.6f}" for v in sel_m), "selected_abs_m_max": round(float(np.abs(sel_m).max()), 6),
                              "n_selected_m_gt_0": int((sel_m > 0).sum())})
                ix_rows.append({"city": city, "model": model, "cluster_id": int(c), "set_type": "boundary", "row_indices": ",".join(map(str, sel.tolist()))})
                # automatic indices of the four sets (new boundary + the three round-2 sets), all with THIS m
                top10 = kws[c][:10]
                for st, rows in (("boundary", sel), ("random_r2", r2set[(model, city, c, "random")]),
                                 ("centroid_r2", r2set[(model, city, c, "centroid")]), ("most_separated_r2", r2set[(model, city, c, "boundary")])):
                    tp = meta.loc[rows, "text_processed"].fillna("").astype(str)
                    auto_rows.append({"city": city, "model": model, "cluster_id": int(c), "polarity": pol_of(c), "set_type": st, "n": int(len(rows)),
                                      "mean_m": round(float(np.mean([m[pos[i]] for i in rows])), 4),
                                      "mean_abs_m": round(float(np.mean([abs(m[pos[i]]) for i in rows])), 4),
                                      "mean_cos_to_centroid": round(float(np.mean([cos[pos[i]] for i in rows])), 4),
                                      "keyword_hit_rate": round(float(np.mean([any(k in t for k in top10) for t in tp])), 3),
                                      "mean_len_words": round(float(meta.loc[rows, "text"].astype(str).str.split().str.len().mean()), 1)})
                if not verify_only:
                    boundary_items.append({"model": model, "city": city, "cluster_id": int(c), "polarity": pol_of(c), "set_type": "boundary",
                                           "top10_keywords": ", ".join(kws[c][:10]), "top15_keywords": ", ".join(kws[c][:15]),
                                           **{f"review_{k + 1}": mask_reviewed(city, i, meta.loc[i, "text"]) for k, i in enumerate(sel)}})
            print(f"  [{model} {city}] 10 clusters selected", flush=True)

    ck = pd.DataFrame(checks); au = pd.DataFrame(audit); auto = pd.DataFrame(auto_rows)
    n_diff = 0
    for fn, df in (("E12_7_margin_audit.csv", au), ("E12_7_selection_checks.csv", ck), ("E12_7_exemplar_indices.csv", pd.DataFrame(ix_rows)),
                   ("E12_7_exemplar_auto.csv", auto)):
        if verify_only:                                   # read-only: the recomputed table is compared with the file, nothing is written
            buf = io.StringIO(); df.to_csv(buf, index=False)
            fp = os.path.join(OUT, fn)
            same = os.path.exists(fp) and buf.getvalue().encode("utf-8").replace(b"\r\n", b"\n") == open(fp, "rb").read().replace(b"\r\n", b"\n")
            n_diff += int(not same)
            print(f"[verify_only] {fn}: {'identical to the file on disk' if same else 'DIFFERS from the file on disk (or the file is missing)'}")
        else:
            df.to_csv(os.path.join(OUT, fn), index=False, encoding="utf-8")
    print(f"[regression] margins reproduce the stored E12-5 mean margins: max |difference| = {reg_max:.6f} (rounded to 4 dp)")
    print(f"[V1] independent recomputation gives the same 8 ids in {v1_ok}/60 clusters (same order in {int(ck.V1_same_order.sum())}/60)")
    print(f"[V2] mean |m| smaller than the round-2 random, centroid and most-separated sets in {v2_ok}/60 clusters")
    print(f"[V3] E12_7_margin_audit.csv: selected m in [{au.selected_abs_m_max.max():.4f} max |m|]; clusters with members m > 0: "
          f"{int((au.share_m_gt_0 > 0).sum())}/60 (mean share {au.share_m_gt_0.mean():.3f}); selected reviews with m > 0: {int(au.n_selected_m_gt_0.sum())}/480")
    print(f"[V4] overlap with round-2 exemplars: random {int(ck.V4_overlap_r2_random.sum())}, most-separated {int(ck.V4_overlap_r2_most_separated.sum())}, "
          f"centroid {int(ck.V4_overlap_r2_centroid.sum())} of 480 selected reviews")
    print(auto.groupby(["model", "set_type"])[["mean_m", "mean_abs_m", "mean_cos_to_centroid", "keyword_hit_rate", "mean_len_words"]].mean().round(4).to_string())
    assert reg_max <= 0.00011, "margin computation does not reproduce scripts/36"
    if v1_ok != 60:
        raise SystemExit("[58] STOP: V1 failed")
    if v2_ok != 60:
        print(ck[~ck.V2_smaller_than_all].to_string(index=False))
        sys.exit(2)                                           # instruction: stop and report to Claude AI
    if verify_only:
        print(f"[58] --verify_only: V1-V4 recomputed, nothing written; {4 - n_diff}/4 tables identical to the files on disk")
        sys.exit(0 if n_diff == 0 else 3)

    # ── anchors: round-2 random items, 2 per city x model stratum ────────────────────────────────────
    r2 = pd.read_csv(os.path.join(OUT, "E12_5_panel_items.csv"), encoding="utf-8-sig")
    key2 = pd.read_csv(os.path.join(OUT, "E12_5_key.csv"))                       # round-2 key: public since the unblinding of 2026-11-13
    r2["model"] = r2.model_code.map(dict(zip(key2.model_code, key2.model)))
    rnd2 = r2[r2.set_type == "random"]
    rng = np.random.default_rng(SEED_ANCHOR)
    anchors = []
    for model in MODELS:
        for city in CITIES:
            st = rnd2[(rnd2.model == model) & (rnd2.city == city)].sort_values("cluster_id").reset_index(drop=True)
            assert len(st) == 10
            for j in sorted(rng.choice(10, size=2, replace=False).tolist()):
                a = st.loc[j]
                anchors.append({"model": model, "city": city, "cluster_id": int(a.cluster_id), "polarity": a.polarity, "set_type": "anchor",
                                "top10_keywords": a.top10_keywords, "top15_keywords": a.top15_keywords,
                                **{f"review_{k}": a[f"review_{k}"] for k in range(1, 9)}})
    it = pd.DataFrame(boundary_items + anchors)
    # link to the round-2 random item of the same model / city / cluster (pairing for the main analysis; the anchor itself)
    link = rnd2.set_index(["model", "city", "cluster_id"]).item_id
    it["r2_random_item_id"] = [int(link[(r.model, r.city, r.cluster_id)]) for r in it.itertuples()]
    # ── blinding: codes P/Q, new ids, shuffled rows ─────────────────────────────────────────────────
    krng = np.random.default_rng(SEED_CODE)
    codes = ["P", "Q"] if krng.random() < 0.5 else ["Q", "P"]
    key = {"M6PM": codes[0], "AF": codes[1]}
    pd.DataFrame([{"model": mdl, "model_code": cd} for mdl, cd in key.items()]).to_csv(os.path.join(OUT, "E12_7_key.csv"), index=False, encoding="utf-8")
    old_ids = set(r2.item_id.astype(int))
    irng = np.random.default_rng(SEED_ID); ids = []
    while len(ids) < len(it):
        v = int(irng.integers(10_000_000, 99_999_999))
        if v not in old_ids and v not in ids:
            ids.append(v)
    it.insert(0, "item_id", ids)
    it.insert(1, "model_code", it["model"].map(key))
    it = it.drop(columns=["model"]).sample(frac=1, random_state=SEED_ROWS).reset_index(drop=True)
    assert len(it) == 72 and it.item_id.nunique() == 72 and not (set(it.item_id) & old_ids)
    assert it.groupby("model_code").size().tolist() == [36, 36] and it.set_type.value_counts().to_dict() == {"boundary": 60, "anchor": 12}
    assert it.groupby(["model_code", "set_type"]).size().to_dict() == {("P", "anchor"): 6, ("P", "boundary"): 30, ("Q", "anchor"): 6, ("Q", "boundary"): 30}
    it.to_csv(os.path.join(OUT, "E12_7_panel_items.csv"), index=False, encoding="utf-8-sig")

    # ── rater orders (four constraints; author decision D3 of 2026-11-14) ───────────────────────────────
    draws = []
    A = order_tables(it)
    for r in range(1, 5):
        seq, n_draws = draw_order(r, it, A)
        pd.DataFrame({"order_index": range(1, 73), "item_id": seq}).to_csv(os.path.join(OUT, f"E12_7_rater_order_r{r}.csv"), index=False, encoding="utf-8")
        f = order_facts(seq, A)
        draws.append({"rater": f"r{r}", "generator": f"default_rng([43, {r}])", "draws": n_draws, **f})
        print(f"  rater r{r}: permutation no. {n_draws:,} of the generator is the first that meets all four constraints; anchors at positions {f['anchor_positions']} "
              f"({f['anchors_pos_1_36']} + {f['anchors_pos_37_72']}); smallest distance within a same-keyword pair {f['min_pair_distance']}; "
              f"longest run city {f['max_run_city']}, code {f['max_run_code']}")
    pd.DataFrame(draws).to_csv(os.path.join(OUT, "E12_7_rater_order_draws.csv"), index=False, encoding="utf-8")
    unused = sorted(set(OVERRIDES) - set(OVERRIDE_USED))
    if unused:
        raise SystemExit(f"[58] STOP: review overrides for reviews that are not boundary exemplars: {unused}")
    print(f"  [mask] post-review position overrides: {len(OVERRIDE_USED)} reviews, {sum(OVERRIDE_USED.values())} spans -> [NAME] "
          f"({os.path.basename(OVERRIDE_CSV)}; boundary items only, anchors are round-2 items shown unchanged)")
    print(f"  [mask] slot/surname-rule fallbacks applied: {len(m36.FALLBACK_LOG)} (shown for spot check)")
    for tok, ctx in m36.FALLBACK_LOG[:40]:
        print(f"     {tok!r:14} | ...{ctx}...")
    from collections import Counter
    sk = Counter(m36.NER_SKIPPED)
    print(f"  [mask] NER PERSON spans left unmasked as frequent words/brands: {len(m36.NER_SKIPPED)} (distinct {len(sk)}): "
          + ", ".join(f"{k}x{v}" for k, v in sk.most_common(40)))
    txt = " ".join(it[[f"review_{k}" for k in range(1, 9)]].astype(str).values.ravel())
    print(f"[out] E12_7_panel_items.csv 72 rows (60 boundary + 12 anchors; codes 36/36); [NAME] {txt.count('[NAME]')}, [ROOM] {txt.count('[ROOM]')}, "
          f"[EMAIL] {txt.count('[EMAIL]')}, [PHONE] {txt.count('[PHONE]')}; key written (not shown); 4 rater orders")
    print("[DONE] E12-7 items")


if __name__ == "__main__":
    main()
