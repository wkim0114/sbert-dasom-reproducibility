"""
29_e11_data_facts.py  —  E11 P1-e (hotel concentration) + P1-g (preprocessing facts)
====================================================================================
P1-e: per-city unique hotels (raw & analysis set), per-cluster (E0 seed42 M6-PM) top-1/top-5
      hotel share + HHI, review date ranges. place_name recovered by ftfy(text)->place_name map
      rebuilt from the raw files (analysis sets dropped the column; text after ftfy is the key
      the build's dedup used). Output: outputs/E11_hotel_concentration.csv
P1-g: SBERT input path facts (code lines), tokenizer-overflow ratios (measured with the actual
      MiniLM tokenizer at the model's real max_seq_length), sigma=0.5 vs embedding-component-SD.
      Output: outputs/E11_preprocessing_facts.md
"""
import os, sys, io
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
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

BASE26 = os.environ.get("SBERTDASOM_DATA", "./data_raw")
BASE = os.path.join(BASE26, "revision_knosys")
m00 = _load("m00", os.path.join(BASE, "scripts", "00_build_city_dataset.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import ftfy

OUT = os.path.join(BASE, "outputs")
E0R = os.path.join(BASE, "runs", "E0")
CITIES = ["nyc", "chicago", "la"]

# ── P1-e: hotel concentration ───────────────────────────────────────────────
rows = []
for city in CITIES:
    raw = pd.concat([m00.robust_read(os.path.join(BASE26, f)) for f in m00.CITY_FILES[city]],
                    ignore_index=True)
    raw = raw.rename(columns={"score": "rating", "published_at_datetime": "datetime"})
    raw["text_f"] = raw["text"].astype(str).map(lambda s: ftfy.fix_text(s).strip())
    tmap = raw.drop_duplicates(subset=["text_f"]).set_index("text_f")["place_name"]
    n_raw_hotels = int(raw["place_name"].nunique())

    meta = pd.read_csv(os.path.join(E0R, city, "hotel_preprocessed.csv"), encoding="utf-8")
    merged = pd.read_csv(os.path.join(E0R, city, "dasom_sbert_polarity_merged_result.csv"),
                         encoding="utf-8")["cluster"].values
    hotels = meta["text"].map(tmap)
    match_rate = float(hotels.notna().mean())
    n_ana_hotels = int(hotels.nunique())
    dt = pd.to_datetime(meta["datetime"], errors="coerce", utc=True)
    rows.append({"section": "city", "city": city, "n_raw_reviews": len(raw),
                 "n_raw_hotels": n_raw_hotels, "n_analysis_reviews": len(meta),
                 "n_analysis_hotels": n_ana_hotels, "hotel_match_rate": round(match_rate, 4),
                 "date_min": str(dt.min().date()) if dt.notna().any() else "",
                 "date_max": str(dt.max().date()) if dt.notna().any() else "",
                 "date_median": str(dt.dropna().median().date()) if dt.notna().any() else "",
                 "date_parse_rate": round(float(dt.notna().mean()), 4)})
    print(f"  [{city}] raw {len(raw):,} rows / {n_raw_hotels} hotels; analysis {len(meta):,} rows / "
          f"{n_ana_hotels} hotels (match {match_rate:.1%}); dates {rows[-1]['date_min']}..{rows[-1]['date_max']}", flush=True)

    dfc = pd.DataFrame({"cluster": merged, "hotel": hotels.values}).dropna()
    for cl, g in dfc.groupby("cluster"):
        sh = g.hotel.value_counts(normalize=True)
        rows.append({"section": "cluster", "city": city, "cluster": int(cl), "n_reviews": len(g),
                     "n_hotels": int(sh.shape[0]), "top1_hotel_share": round(float(sh.iloc[0]), 4),
                     "top5_hotel_share": round(float(sh.iloc[:5].sum()), 4),
                     "hhi": round(float((sh ** 2).sum()), 4)})

df = pd.DataFrame(rows)
p = os.path.join(OUT, "E11_hotel_concentration.csv")
df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)
cl = df[df.section == "cluster"]
print(f"[out] E11_hotel_concentration.csv ({len(df)} rows) — cluster HHI mean {cl.hhi.mean():.4f}, "
      f"top1 share mean {cl.top1_hotel_share.mean():.3f}, max {cl.top1_hotel_share.max():.3f}")

# ── P1-g: preprocessing facts ───────────────────────────────────────────────
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
max_seq = int(st.max_seq_length)
tok = st.tokenizer
glines = []
for city in CITIES:
    meta = pd.read_csv(os.path.join(E0R, city, "hotel_preprocessed.csv"), encoding="utf-8")
    texts = meta["text_processed"].fillna("").astype(str).tolist()
    lens = np.array([len(tok(t, truncation=False)["input_ids"]) for t in texts])
    emb = np.load(os.path.join(E0R, city, "sbert_embeddings_processed.npy")).astype(np.float32)
    sd = emb.std(axis=0)
    glines.append({"city": city, "n": len(texts),
                   "pct_over_maxseq": round(100 * float((lens > max_seq).mean()), 2),
                   "pct_over_512": round(100 * float((lens > 512).mean()), 2),
                   "token_len_median": int(np.median(lens)), "token_len_p95": int(np.percentile(lens, 95)),
                   "emb_comp_sd_mean": round(float(sd.mean()), 4),
                   "sigma_over_sd": round(0.5 / float(sd.mean()), 1)})
    print(f"  [{city}] >max_seq({max_seq}): {glines[-1]['pct_over_maxseq']}%  >512: {glines[-1]['pct_over_512']}%  "
          f"med_len {glines[-1]['token_len_median']}  comp SD {glines[-1]['emb_comp_sd_mean']}  "
          f"sigma/SD {glines[-1]['sigma_over_sd']}x", flush=True)

gd = pd.DataFrame(glines)
md = f"""# E11 P1-g — preprocessing-path facts (code-cited, measured)  — 2026-09-02

## 1. What text does SBERT embed? (code citation)
- **SBERT input = `text_processed`** — the spaCy-processed text (lowercased lemmas, stopword +
  hotel-stopword filtered, negation-handled), NOT raw/minimally-normalized text.
  Evidence: `03_sbert_embedding.py:171-176` ("임베딩 A: text_processed — DASOM 주 입력";
  saved as `sbert_embeddings_processed.npy`, the file every experiment loads) and `:209`
  (`"text_col_used": "text_processed"`); lemmatization pipeline at `01_preprocessing.py:132-156`
  (`tok.lemma_.lower()`, `is_stop`/HOTEL_STOPWORDS filters), assembled at `:233-238`.
  The E0 chain calls 03 with `--skip_clean`, so the alternative `text_clean` embedding is not produced.

## 2. Tokenizer overflow (measured with the actual model tokenizer)
- SentenceTransformer **all-MiniLM-L6-v2 actual max_seq_length = {max_seq}** (model truncates there;
  note this is the ST model default, i.e. the effective input limit — not 512).

| city | n | % tokens > {max_seq} (= truncated) | % > 512 | median len | p95 |
|---|---|---|---|---|---|
""" + "\n".join(f"| {r.city} | {r.n:,} | {r.pct_over_maxseq}% | {r.pct_over_512}% | {r.token_len_median} | {r.token_len_p95} |"
                for r in gd.itertuples()) + f"""

## 3. Denoising sigma vs embedding scale
- Gaussian noise sigma = 0.5 (training only, reconstruction branch only).
- Measured per-component SD of the SBERT embeddings (E0 sets): mean SD = {gd.emb_comp_sd_mean.mean():.4f}
  -> **sigma ~= {0.5 / gd.emb_comp_sd_mean.mean():.0f}x the average component SD** (strong corruption;
  state as a deliberate heavy-denoising choice inherited from the prior work's sigma=0.5).
"""
with open(os.path.join(OUT, "E11_preprocessing_facts.md"), "w", encoding="utf-8") as f:
    f.write(md)
print("[out] E11_preprocessing_facts.md")
print("[DONE] P1-e + P1-g")
