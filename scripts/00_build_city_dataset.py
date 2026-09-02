import os
"""
00_build_city_dataset.py
========================
KNOSYS revision (KNOSYS-D-26-06423) — Step 0: 3-city raw -> analysis-set builder.

Resolves spec gaps:
  - A1 schema harmonization (NYC 7-col w/ place_id, no lang;  Chicago/LA 6-col w/ lang, no place_id, 2 split files)
  - A2 missing §3 build step (English filter + encoding repair + dedup + 4-word min + polarity label + stratified 20k sample)
  - A7 encoding repair (ftfy) + language filter (lang col for Chi/LA; langdetect for NYC)

Implements spec §3 filter pipeline (city-identical), outputs a file in the schema that the
existing 01_preprocessing.py expects:  columns = [datetime, rating, polarity, text, word_count]

Spec §3 decisions applied:
  - polarity: 4-5* = positive, 1-2* = negative, 3* EXCLUDED  (note: original paper put 3* in negative;
    spec §3 step5 excludes 3* -> revision value, professor-confirmed §9; logged as a deviation)
  - stratified sample: 10,000 positive + 10,000 negative, preserving the natural star ratio WITHIN each polarity
  - non-overlap: exact-duplicate text removed before sampling; sampling is without replacement

Usage:
  python 00_build_city_dataset.py --city nyc     --seed 42
  python 00_build_city_dataset.py --city chicago --seed 42
  python 00_build_city_dataset.py --city la      --seed 42
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import ftfy

BASE = os.environ.get("SBERTDASOM_DATA", "./data_raw")
OUT_PROC = os.path.join(BASE, "revision_knosys", "data_proc")
OUT_LOG  = os.path.join(BASE, "revision_knosys", "outputs")

CITY_FILES = {
    "nyc":     [r"ny\Hotel_NY_final.csv"],
    "chicago": [r"Hotel_Chicago_1.csv", r"Hotel_Chicago_2.csv"],
    "la":      [r"la\Hotel_LA_1.csv", r"la\Hotel_LA_2.csv"],
}

N_PER_POLARITY = 10000


def robust_read(path):
    """Raw Google-review CSVs are cp1252/latin-1 with malformed quoting; read defensively."""
    last = None
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, engine="python", on_bad_lines="skip", encoding=enc)
        except Exception as e:
            last = e
    # latin-1 maps every byte, so this should never be reached
    return pd.read_csv(path, engine="python", on_bad_lines="skip",
                       encoding="latin-1", encoding_errors="replace")


def detect_english_mask(texts, seed=0):
    """langdetect for files without a lang column (NYC). Deterministic via DetectorFactory.seed."""
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = seed
    out = np.zeros(len(texts), dtype=bool)
    for i, t in enumerate(texts):
        try:
            out[i] = (detect(t) == "en")
        except Exception:
            out[i] = False
    return out


def stratified_sample(df, n_target, seed):
    """Sample n_target rows preserving the natural per-star proportions within this polarity."""
    counts = df["rating"].value_counts()
    total = int(counts.sum())
    if total <= n_target:
        return df.copy()
    # proportional allocation per star, with largest-remainder rounding to hit n_target exactly
    raw = {s: counts[s] / total * n_target for s in counts.index}
    alloc = {s: int(np.floor(v)) for s, v in raw.items()}
    rem = n_target - sum(alloc.values())
    for s in sorted(raw, key=lambda s: raw[s] - alloc[s], reverse=True)[:rem]:
        alloc[s] += 1
    parts = []
    for s, k in alloc.items():
        sub = df[df["rating"] == s]
        parts.append(sub.sample(n=min(k, len(sub)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=list(CITY_FILES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_per_polarity", type=int, default=N_PER_POLARITY)
    args = ap.parse_args()
    os.makedirs(OUT_PROC, exist_ok=True); os.makedirs(OUT_LOG, exist_ok=True)
    t0 = time.time()
    log = {"city": args.city, "seed": args.seed, "n_per_polarity": args.n_per_polarity, "steps": {}}

    # 1) load + merge split files
    df = pd.concat([robust_read(os.path.join(BASE, f)) for f in CITY_FILES[args.city]], ignore_index=True)
    log["steps"]["raw_rows"] = int(len(df))

    # 2) harmonize schema -> [text, rating, datetime, place_name, lang?]
    df = df.rename(columns={"score": "rating", "published_at_datetime": "datetime"})
    keep = [c for c in ["text", "rating", "datetime", "place_name", "lang"] if c in df.columns]
    df = df[keep].copy()
    has_lang = "lang" in df.columns

    # 3) encoding repair (ftfy) on text
    df["text"] = df["text"].astype(str).map(lambda s: ftfy.fix_text(s).strip())

    # 4) drop null/blank text; numeric rating
    df = df[~df["text"].isin(["", "nan", "None"])]
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df[df["rating"].notna()].copy()
    df["rating"] = df["rating"].astype(int)
    log["steps"]["after_text_rating_clean"] = int(len(df))

    # 5) exact-duplicate text removal (non-overlap guarantee)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    log["steps"]["after_dedup"] = int(len(df))

    # 6) word-count filter (>= 4 words)  [spec §3 step4]
    df["word_count"] = df["text"].str.split().map(len)
    df = df[df["word_count"] >= 4].reset_index(drop=True)
    log["steps"]["after_min4words"] = int(len(df))

    # 7) English-only filter  [spec §3 step1]
    if has_lang:
        before = len(df)
        df = df[df["lang"] == "en"].reset_index(drop=True)
        log["steps"]["lang_method"] = "lang_column"
        log["steps"]["en_frac"] = round(len(df) / max(before, 1), 4)
    else:
        print(f"[{args.city}] langdetect on {len(df):,} rows (no lang column)...", flush=True)
        mask = detect_english_mask(df["text"].tolist(), seed=0)
        log["steps"]["lang_method"] = "langdetect"
        log["steps"]["en_frac"] = round(float(mask.mean()), 4)
        df = df[mask].reset_index(drop=True)
    log["steps"]["after_english"] = int(len(df))

    # 8) polarity label: 4-5 pos, 1-2 neg, 3 EXCLUDED  [spec §3 step5]
    df = df[df["rating"] != 3].copy()
    df["polarity"] = np.where(df["rating"] >= 4, "positive", "negative")
    pos_pool = int((df["polarity"] == "positive").sum())
    neg_pool = int((df["polarity"] == "negative").sum())
    log["steps"]["pos_pool"] = pos_pool
    log["steps"]["neg_pool"] = neg_pool

    # validation checkpoint: each polarity pool >= n_per_polarity (no arbitrary fill; reduce+log if short)
    n_target = args.n_per_polarity
    short = (pos_pool < n_target) or (neg_pool < n_target)
    if short:
        n_target = min(pos_pool, neg_pool)
        log["steps"]["QUOTA_SHORTFALL"] = True
        log["steps"]["reduced_n_per_polarity"] = n_target
        print(f"[{args.city}] WARNING quota shortfall -> n_per_polarity reduced to {n_target}", flush=True)

    # 9) stratified sample within polarity (preserve natural star ratio)
    pos = stratified_sample(df[df["polarity"] == "positive"], n_target, args.seed)
    neg = stratified_sample(df[df["polarity"] == "negative"], n_target, args.seed)
    out = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # 10) final schema for 01_preprocessing.py: [datetime, rating, polarity, text, word_count]
    if "datetime" not in out.columns:
        out["datetime"] = ""
    out = out[["datetime", "rating", "polarity", "text", "word_count"]]

    # star composition (for §3 stats table) + avg word count per polarity
    log["final_n"] = int(len(out))
    log["star_composition"] = {str(k): int(v) for k, v in out["rating"].value_counts().sort_index().items()}
    log["avg_word_count"] = {
        "positive": round(float(out.loc[out.polarity == "positive", "word_count"].mean()), 2),
        "negative": round(float(out.loc[out.polarity == "negative", "word_count"].mean()), 2),
    }
    log["elapsed_sec"] = round(time.time() - t0, 1)

    out_csv = os.path.join(OUT_PROC, f"{args.city}_sample_20000_seed{args.seed}.csv")
    out.to_csv(out_csv, index=False, encoding="utf-8")
    log["output_csv"] = out_csv
    with open(os.path.join(OUT_PROC, f"{args.city}_build_log_seed{args.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(json.dumps(log, ensure_ascii=False, indent=2))
    print(f"[DONE] {out_csv}  ({len(out):,} rows, {log['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
