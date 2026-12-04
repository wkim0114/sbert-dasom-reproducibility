"""
39_e12_2_build_sample.py  —  E12-2 steps 1 (sample) + spaCy preprocessing (R3-2)
================================================================================
Natural-distribution sample WITH 3-star reviews:
  pool3 : 07's pool recipe (ftfy, drop null/blank/non-numeric rating, exact-dedup, >=4 words, English)
          but WITHOUT the 3-star exclusion  -> runs/E12/E12_2/{city}/pool3.csv  (built once)
  sample: 20,000 uniformly at random from pool3 (pandas sample, random_state=42), star distribution
          preserved as-is; polarity = positive(4-5) / neutral(3) / negative(1-2)
          -> runs/E12/E12_2/{city}/sample_natural_20000_seed42.csv
  stats : outputs/E12/E12_2_sample_stats.csv (city, stage[pool3/sample], star 1..5 n and share, n)
  then 01_preprocessing.py (unchanged, subprocess) -> runs/E12/E12_2/{city}/hotel_preprocessed.csv
SBERT embeddings + 3-class validator labels are GPU steps run separately (after U3 timing runs).
"""
import os, sys, io, subprocess, datetime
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

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE26 = os.environ.get("SBERTDASOM_DATA", "./data_raw")
BASE = os.path.join(BASE26, "revision_knosys")
m00 = _load("m00", os.path.join(BASE, "scripts", "00_build_city_dataset.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import ftfy

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
R = os.path.join(BASE, "runs", "E12", "E12_2")
CITIES = ["nyc", "chicago", "la"]
LOG = os.path.join(OUT, "E12_run_log.md")

def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    print(msg, flush=True)


def build_pool3(city):
    d = os.path.join(R, city); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "pool3.csv")
    if os.path.exists(p):
        return pd.read_csv(p, encoding="utf-8")
    df = pd.concat([m00.robust_read(os.path.join(BASE26, f)) for f in m00.CITY_FILES[city]], ignore_index=True)
    df = df.rename(columns={"score": "rating", "published_at_datetime": "datetime"})
    df = df[[c for c in ["text", "rating", "datetime", "lang"] if c in df.columns]].copy()
    df["text"] = df["text"].astype(str).map(lambda s: ftfy.fix_text(s).strip())
    df = df[~df["text"].isin(["", "nan", "None"])]
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df[df["rating"].notna()].copy(); df["rating"] = df["rating"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["word_count"] = df["text"].str.split().map(len)
    df = df[df["word_count"] >= 4].reset_index(drop=True)
    if "lang" in df.columns:
        df = df[df["lang"] == "en"].reset_index(drop=True)
    else:
        log(f"[E12-2] {city}: langdetect on {len(df):,} rows ...")
        mask = m00.detect_english_mask(df["text"].tolist(), seed=0)
        df = df[mask].reset_index(drop=True)
    df["polarity"] = np.select([df["rating"] >= 4, df["rating"] == 3], ["positive", "neutral"], default="negative")
    if "datetime" not in df.columns:
        df["datetime"] = ""
    df = df[["datetime", "rating", "polarity", "text", "word_count"]]
    df.to_csv(p, index=False, encoding="utf-8")
    log(f"[E12-2] {city}: pool3 {len(df):,} rows (3-star kept) -> pool3.csv")
    return df


def main():
    stats = []
    for city in CITIES:
        pool = build_pool3(city)
        samp = pool.sample(n=20000, random_state=42).reset_index(drop=True)
        d = os.path.join(R, city)
        sp = os.path.join(d, "sample_natural_20000_seed42.csv")
        samp.to_csv(sp, index=False, encoding="utf-8")
        for stage, df in (("pool3", pool), ("sample", samp)):
            vc = df["rating"].value_counts()
            row = {"city": city, "stage": stage, "n": len(df)}
            for s in range(1, 6):
                row[f"star{s}_n"] = int(vc.get(s, 0)); row[f"star{s}_share"] = round(float(vc.get(s, 0) / len(df)), 4)
            row["neutral_share"] = row["star3_share"]
            stats.append(row)
        log(f"[E12-2] {city}: sample 20,000 (3★ share {stats[-1]['star3_share']:.1%}); running 01_preprocessing ...")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with open(os.path.join(d, "preprocess.log"), "a", encoding="utf-8") as lf:
            r = subprocess.run([sys.executable, os.path.join(SRC, "01_preprocessing.py"),
                                "--input", sp, "--output", "hotel_preprocessed.csv"],
                               cwd=d, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            log(f"[E12-2] {city}: 01_preprocessing FAILED rc={r.returncode}"); raise RuntimeError(city)
        n_pre = len(pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8"))
        log(f"[E12-2] {city}: hotel_preprocessed.csv {n_pre:,} rows")
    pd.DataFrame(stats).to_csv(os.path.join(OUT, "E12_2_sample_stats.csv"), index=False, encoding="utf-8")
    log("[E12-2] sample stats -> E12_2_sample_stats.csv ; next: SBERT embed + 3-class labels (GPU)")
    print("[DONE] E12-2 build")


if __name__ == "__main__":
    main()
