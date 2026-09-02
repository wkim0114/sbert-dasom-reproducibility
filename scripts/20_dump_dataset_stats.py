"""
20_dump_dataset_stats.py  —  corpus-construction stats for the revision Table (§3/§4.1)
=======================================================================================
Dumps per-city dataset-construction statistics to outputs/E0_dataset_stats.csv:
raw N -> each filter stage -> English fraction -> polarity pools (3* excluded) ->
20k stratified sample star composition (within-polarity %) + mean word count per polarity.

SOURCES (Truth Protocol):
  primary  : data_proc/{city}_build_log_seed42.json  (written DURING the actual build)
  cross-chk: data_proc/{city}_sample_20000_seed42.csv (star comp / word counts / pool sizes
             recomputed and ASSERTED equal to the log before writing the CSV)
  extra    : NYC raw file re-read with a bad-line COUNTER to quantify rows silently skipped
             by 00_build_city_dataset.robust_read(on_bad_lines="skip")  [submission-figure audit]

NOTE (manuscript audit): the SUBMITTED manuscript reports NYC 184,755 raw -> 129,175 filtered.
The revision pipeline is a DIFFERENT chain by design (spec section 3: ftfy repair, exact-dedup,
>=4 words, English filter, 3* EXCLUDED) so its stage counts are not expected to match the
submission; this script reports both facts side by side rather than forcing agreement.
"""
import csv
import io
import json
import os
import sys

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE26 = os.environ.get("SBERTDASOM_DATA", "./data_raw")
PROC = os.path.join(BASE26, "revision_knosys", "data_proc")
OUT = os.path.join(BASE26, "revision_knosys", "outputs")
CITIES = ["nyc", "chicago", "la"]
NYC_RAW = os.path.join(BASE26, r"ny\Hotel_NY_final.csv")
SUBMITTED_NYC = {"raw": 184755, "filtered": 129175}   # figures claimed in the submitted manuscript


def count_nyc_raw():
    """Re-read the NYC raw csv counting rows pandas' on_bad_lines='skip' silently drops.
    Encoding: latin-1 — the file contains 0x8f (undefined in cp1252), so 00_build's
    robust_read() fell through utf-8 -> cp1252 -> latin-1 for this file (ftfy repairs later)."""
    bad = []
    def _on_bad(line):
        bad.append(1)
        return None
    df = pd.read_csv(NYC_RAW, engine="python", on_bad_lines=_on_bad, encoding="latin-1")
    return len(df), len(bad)


def main():
    rows = []
    for city in CITIES:
        log = json.load(open(os.path.join(PROC, f"{city}_build_log_seed42.json"), encoding="utf-8"))
        s = log["steps"]
        samp = pd.read_csv(os.path.join(PROC, f"{city}_sample_20000_seed42.csv"), encoding="utf-8")

        # ── cross-check the log against the actual shipped sample ──
        star = samp.rating.value_counts().sort_index()
        assert len(samp) == log["final_n"] == 20000, f"{city}: final_n mismatch"
        assert {str(k): int(v) for k, v in star.items()} == log["star_composition"], \
            f"{city}: star composition mismatch vs build log"
        for pol, key in (("positive", "positive"), ("negative", "negative")):
            m = round(float(samp.loc[samp.polarity == pol, "word_count"].mean()), 2)
            assert abs(m - log["avg_word_count"][key]) < 0.01, f"{city}: avg word count mismatch ({pol})"
        n_pos = int((samp.polarity == "positive").sum())
        n_neg = int((samp.polarity == "negative").sum())
        assert n_pos == n_neg == 10000, f"{city}: sample not 10k+10k"

        neg_n = star.get(1, 0) + star.get(2, 0)
        pos_n = star.get(4, 0) + star.get(5, 0)
        rows.append({
            "city": city,
            "raw_rows_loaded": s["raw_rows"],
            "after_null_blank_rating_clean": s["after_text_rating_clean"],
            "after_exact_dedup": s["after_dedup"],
            "after_min4_words": s["after_min4words"],
            "lang_filter_method": s["lang_method"],
            "english_fraction": s["en_frac"],
            "after_english_only": s["after_english"],
            "three_star_excluded_n": s["after_english"] - s["pos_pool"] - s["neg_pool"],
            "pos_pool_4_5star": s["pos_pool"],
            "neg_pool_1_2star": s["neg_pool"],
            "sample_n_total": log["final_n"],
            "sample_n_per_polarity": 10000,
            "star1_n": int(star.get(1, 0)), "star2_n": int(star.get(2, 0)),
            "star4_n": int(star.get(4, 0)), "star5_n": int(star.get(5, 0)),
            "star1_pct_within_neg": round(100 * star.get(1, 0) / neg_n, 2),
            "star2_pct_within_neg": round(100 * star.get(2, 0) / neg_n, 2),
            "star4_pct_within_pos": round(100 * star.get(4, 0) / pos_n, 2),
            "star5_pct_within_pos": round(100 * star.get(5, 0) / pos_n, 2),
            "avg_words_positive": log["avg_word_count"]["positive"],
            "avg_words_negative": log["avg_word_count"]["negative"],
        })
        print(f"[stats] {city}: log == sample csv (star comp, word counts, 10k+10k) VERIFIED")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT, "E0_dataset_stats.csv")
    tmp = out_csv + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, out_csv)
    print(f"[stats] wrote {out_csv}")
    print(df.to_string(index=False))

    # ── NYC submitted-figure audit ──
    print("\n[NYC raw audit] re-reading raw csv with bad-line counter (a few minutes)...")
    loaded, skipped = count_nyc_raw()
    print(f"  loaded={loaded:,}  malformed_rows_skipped={skipped:,}  loaded+skipped={loaded+skipped:,}")
    print(f"  build-log raw_rows={df.loc[df.city=='nyc','raw_rows_loaded'].iloc[0]:,}")
    print(f"  submitted manuscript claim: raw {SUBMITTED_NYC['raw']:,} -> filtered {SUBMITTED_NYC['filtered']:,}")


if __name__ == "__main__":
    main()
