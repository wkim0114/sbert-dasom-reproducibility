"""
37_e12_1_rawtext.py  —  E12-1 step 1: raw text extraction (R3-1)
================================================================
raw text := the ftfy-repaired original review text ('text' column of hotel_preprocessed.csv) with ONLY
URLs, e-mail addresses and runs of whitespace removed. No lowercasing, stopword removal, lemmatization,
POS filtering or negation handling. One file per analysis set:
  runs/E12/E12_1/{city}/seed42/text_raw.csv            (E0 primary set)
  runs/E12/E12_1/{city}/seed{0..19}/text_raw.csv       (E3 resample sets)
columns: review_id (= row index of the analysis set, aligns with the embeddings), text_raw, n_words
"""
import os, re, sys, io
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUTR = os.path.join(BASE, "runs", "E12", "E12_1")
CITIES = ["nyc", "chicago", "la"]
RX_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
RX_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
RX_WS = re.compile(r"\s+")

def raw(t):
    t = RX_URL.sub(" ", str(t)); t = RX_EMAIL.sub(" ", t)
    return RX_WS.sub(" ", t).strip()

n_files = 0
for city in CITIES:
    sets = [("seed42", os.path.join(BASE, "runs", "E0", city, "hotel_preprocessed.csv"))]
    sets += [(f"seed{s}", os.path.join(BASE, "runs", "E3", city, f"seed{s}", "hotel_preprocessed.csv")) for s in range(20)]
    for tag, p in sets:
        meta = pd.read_csv(p, encoding="utf-8")
        df = pd.DataFrame({"review_id": range(len(meta)), "text_raw": meta["text"].map(raw)})
        df["n_words"] = df.text_raw.str.split().str.len()
        d = os.path.join(OUTR, city, tag); os.makedirs(d, exist_ok=True)
        df.to_csv(os.path.join(d, "text_raw.csv"), index=False, encoding="utf-8")
        n_files += 1
    print(f"  [{city}] 21 sets written; seed42 n={len(pd.read_csv(os.path.join(OUTR, city, 'seed42', 'text_raw.csv'))):,}, "
          f"mean words {df.n_words.mean():.1f}", flush=True)
print(f"[DONE] E12-1 raw text: {n_files} files under runs/E12/E12_1/")
