"""
35_e12_u3_runtime.py  —  E12-U3: measured wall-clock per model (nyc, seed 42) + AF seed-42 artifacts
====================================================================================================
Runs, on the E0 primary analysis set (runs/E0/nyc), each ONCE with seed 42 and records wall-clock:
  M6PM : 04_dasom_v2.py (full) 3000 ep  + polarity merge (05)            -> runs/E12/U3/nyc/seed42/M6PM
  AF   : 04_dasom_v2.py --uniform_alpha 3000 ep + polarity merge           -> runs/E12/U3/nyc/seed42/AF
  M10  : 26_e11_m10_baseline.fit_m10 (KM-init) + merge                     (in-process)
Then (--extra_af) trains AF seed 42 for chicago & la too (needed by E12-5 exemplar sets).
Outputs: outputs/E12/E12_runtime.csv (model, city, seed, stage, seconds, epochs, device);
         appends to outputs/E12/E12_run_log.md.
"""
import os, sys, io, time, subprocess, datetime, argparse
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

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m05 = _load("m05", os.path.join(SRC, "05_evaluation_v2.py"))
m26 = _load("m26", os.path.join(BASE, "scripts", "26_e11_m10_baseline.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import torch

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
E0R = os.path.join(BASE, "runs", "E0")
U3 = os.path.join(BASE, "runs", "E12", "U3")
PY = sys.executable
SEED = 42
LOG = os.path.join(OUT, "E12_run_log.md")
DEV = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    print(msg, flush=True)


def append_rt(rows):
    p = os.path.join(OUT, "E12_runtime.csv")
    df = pd.DataFrame(rows)
    if os.path.exists(p):
        df = pd.concat([pd.read_csv(p), df], ignore_index=True)
    df.to_csv(p + ".tmp", index=False, encoding="utf-8"); os.replace(p + ".tmp", p)


def train_dasom(city, tag, extra_flags):
    wd = os.path.join(U3, city, f"seed{SEED}", tag); os.makedirs(wd, exist_ok=True)
    prefix = "dasom_sbert_uniAlpha" if "--uniform_alpha" in extra_flags else "dasom_sbert"
    sentinel = os.path.join(wd, f"{prefix}_cluster_labels.npy")
    if os.path.exists(sentinel):
        log(f"[U3] {tag} {city} seed{SEED}: artifacts exist, skip training (resume)")
        return wd, prefix, None
    cmd = [PY, os.path.join(SRC, "04_dasom_v2.py"), "--mode", "sbert",
           "--input_emb", os.path.join(E0R, city, "sbert_embeddings_processed.npy"),
           "--meta", os.path.join(E0R, city, "hotel_preprocessed.csv"),
           "--gamma", "1.0", "--joint_epochs", "3000", "--seed", str(SEED)] + extra_flags
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(os.path.join(wd, "run.log"), "a", encoding="utf-8") as lf:
        r = subprocess.run(cmd, cwd=wd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    sec = round(time.time() - t0, 1)
    if r.returncode != 0:
        log(f"[U3] {tag} {city} FAILED rc={r.returncode} after {sec}s (see {wd}\\run.log)")
        raise RuntimeError(f"{tag} {city} failed")
    log(f"[U3] {tag} {city} seed{SEED}: training wall-clock {sec}s (3000 ep, {DEV})")
    return wd, prefix, sec


def merge_time(wd, prefix, city):
    meta = pd.read_csv(os.path.join(E0R, city, "hotel_preprocessed.csv"), encoding="utf-8")
    pol_int = (meta["polarity"] == "positive").astype(int).values
    lab = np.load(os.path.join(wd, f"{prefix}_cluster_labels.npy"))
    W = m05.load_som_weights(os.path.join(wd, f"{prefix}_model.pt"))
    t0 = time.time()
    pm, _, _ = m05.polarity_aware_merge(W, lab, pol_int, k_pos=5, k_neg=5)
    sec = round(time.time() - t0, 2)
    np.save(os.path.join(wd, f"{prefix}_merged_labels.npy"), pm)
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra_af", action="store_true", help="also train AF seed42 for chicago, la (E12-5 input)")
    args = ap.parse_args()
    log(f"[U3] start — device {DEV}")
    rows = []
    for tag, flags in (("M6PM", []), ("AF", ["--uniform_alpha"])):
        wd, prefix, tsec = train_dasom("nyc", tag, flags)
        msec = merge_time(wd, prefix, "nyc")
        if tsec is not None:
            rows += [{"model": tag, "city": "nyc", "seed": SEED, "stage": "train_3000ep", "seconds": tsec, "device": DEV},
                     {"model": tag, "city": "nyc", "seed": SEED, "stage": "polarity_merge", "seconds": msec, "device": "cpu"}]
    # M10 in-process
    emb = np.load(os.path.join(E0R, "nyc", "sbert_embeddings_processed.npy")).astype(np.float32)
    n = np.linalg.norm(emb, axis=1, keepdims=True); n[n == 0] = 1e-8
    Xn = (emb / n).astype(np.float64)
    lab, W, fsec = m26.fit_m10(Xn, SEED, "M10_km")
    meta = pd.read_csv(os.path.join(E0R, "nyc", "hotel_preprocessed.csv"), encoding="utf-8")
    pol_int = (meta["polarity"] == "positive").astype(int).values
    t0 = time.time(); m05.polarity_aware_merge(W, lab, pol_int, 5, 5); msec = round(time.time() - t0, 2)
    rows += [{"model": "M10", "city": "nyc", "seed": SEED, "stage": "fit_kmeans+som", "seconds": fsec, "device": "cpu"},
             {"model": "M10", "city": "nyc", "seed": SEED, "stage": "polarity_merge", "seconds": msec, "device": "cpu"}]
    log(f"[U3] M10 nyc seed{SEED}: fit {fsec}s + merge {msec}s (cpu)")
    append_rt(rows)
    log("[U3] E12_runtime.csv written")
    if args.extra_af:
        for city in ("chicago", "la"):
            wd, prefix, tsec = train_dasom(city, "AF", ["--uniform_alpha"])
            msec = merge_time(wd, prefix, city)
            if tsec is not None:
                append_rt([{"model": "AF", "city": city, "seed": SEED, "stage": "train_3000ep", "seconds": tsec, "device": DEV},
                           {"model": "AF", "city": city, "seed": SEED, "stage": "polarity_merge", "seconds": msec, "device": "cpu"}])
        log("[U3] AF seed42 chicago/la done (E12-5 inputs ready)")
    print("[DONE] E12-U3")


if __name__ == "__main__":
    main()
