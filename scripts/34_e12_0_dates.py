"""
34_e12_0_dates.py  —  E12-0: review date ranges (R3-5)
=======================================================
Per city, min/max date and reviews-by-year at two stages:
  raw      = the raw platform files exactly as 00_build_city_dataset reads them (robust_read, both split files)
  analysis = the E0 primary-seed analysis sets (runs/E0/{city}/hotel_preprocessed.csv, 'datetime' column)
Outputs (outputs/E12/): E12_0_date_range.csv (city, stage, min_date, max_date, n, n_dated, parse_rate)
                        E12_0_reviews_by_year.csv (city, stage, year, n)
"""
import os, sys, io
import importlib.util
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

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
CITIES = ["nyc", "chicago", "la"]

rng_rows, year_rows = [], []
for city in CITIES:
    raw = pd.concat([m00.robust_read(os.path.join(BASE26, f)) for f in m00.CITY_FILES[city]], ignore_index=True)
    raw = raw.rename(columns={"published_at_datetime": "datetime"})
    ana = pd.read_csv(os.path.join(BASE, "runs", "E0", city, "hotel_preprocessed.csv"), encoding="utf-8")
    for stage, df in (("raw", raw), ("analysis", ana)):
        dt = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
        rng_rows.append({"city": city, "stage": stage,
                         "min_date": str(dt.min().date()), "max_date": str(dt.max().date()),
                         "n": int(len(df)), "n_dated": int(dt.notna().sum()),
                         "parse_rate": round(float(dt.notna().mean()), 4)})
        for y, n in dt.dt.year.value_counts().sort_index().items():
            year_rows.append({"city": city, "stage": stage, "year": int(y), "n": int(n)})
        print(f"  [{city}/{stage}] {rng_rows[-1]['min_date']} .. {rng_rows[-1]['max_date']}  "
              f"n={len(df):,} dated={rng_rows[-1]['n_dated']:,} ({rng_rows[-1]['parse_rate']:.1%})", flush=True)

pd.DataFrame(rng_rows).to_csv(os.path.join(OUT, "E12_0_date_range.csv"), index=False, encoding="utf-8")
pd.DataFrame(year_rows).to_csv(os.path.join(OUT, "E12_0_reviews_by_year.csv"), index=False, encoding="utf-8")
yr = pd.DataFrame(year_rows)
print("\nraw reviews by year (all cities):")
print(yr[yr.stage == "raw"].groupby("year").n.sum().to_string())
print("[DONE] E12-0 -> outputs/E12/E12_0_date_range.csv, E12_0_reviews_by_year.csv")
