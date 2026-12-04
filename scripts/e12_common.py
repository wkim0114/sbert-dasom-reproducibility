"""
e12_common.py  —  shared helpers for the E12 (R2 round) scripts 44-47
=====================================================================
Reuses the project modules BY FILE PATH so every metric is the same function object as in E0-E11:
  05_evaluation_v2      : polarity_aware_merge (binary), extract_cluster_keywords_ctfidf, load_som_weights
  06_sbert_baselines    : compute_metrics (STRING polarity contract: "positive"/"negative")
  12_cross_city_themes  : TAU (0.15), jaccard
  26_e11_m10_baseline   : fit_m10  (E11 / T6-1 M10 protocol: KMeans-init MiniSom 10x10, sigma 1.0, lr 0.5, 10,000 random steps)
Adds the E12-specific pieces: 8-neighbour TE / QE (16's rule), Hungarian theme Jaccard vs the E0 primary M6PM themes,
three-class node polarity + group-wise merge (E12-2), neutral-node boundary share, paired statistics, atomic CSV append.
"""
import os, sys, io, datetime, importlib.util
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import wilcoxon
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
FIG = os.path.join(BASE, "figures", "E12")
RUNS = os.path.join(BASE, "runs", "E12")
E0R = os.path.join(BASE, "runs", "E0")
E3R = os.path.join(BASE, "runs", "E3")
LOG = os.path.join(OUT, "E12_run_log.md")
CITIES = ["nyc", "chicago", "la"]
G = 10
POL3 = ["positive", "neutral", "negative"]
for _d in (OUT, FIG):
    os.makedirs(_d, exist_ok=True)

_ORIG = sys.stdout; _KEEP = []


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sys.stdout is not _ORIG:          # project modules wrap stdout; keep the wrapper alive, restore ours
        _KEEP.append(sys.stdout); sys.stdout = _ORIG
    return m


m05 = _load("m05", os.path.join(SRC, "05_evaluation_v2.py"))
m06 = _load("m06", os.path.join(SRC, "06_sbert_baselines.py"))
m12 = _load("m12", os.path.join(BASE, "scripts", "12_cross_city_themes.py"))
m26 = _load("m26", os.path.join(BASE, "scripts", "26_e11_m10_baseline.py"))
TAU = m12.TAU
jac = m12.jaccard


_STDOUT_WRAPPED = False


def utf8_stdout():
    """Idempotent: scripts import each other (45->44, 47->45/46), and wrapping the same buffer twice lets the first
    wrapper's GC close it ("I/O operation on closed file"). Skip when stdout is already UTF-8 (PYTHONIOENCODING)."""
    global _STDOUT_WRAPPED
    enc = (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "")
    if _STDOUT_WRAPPED or enc == "utf8":
        return
    _KEEP.append(sys.stdout)
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    _STDOUT_WRAPPED = True


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    print(msg, flush=True)


# ── data ───────────────────────────────────────────────────────────────────────────────────────────
def unit_rows(emb):
    """L2-normalise rows exactly as 35/38 do (float64 for MiniSom)."""
    n = np.linalg.norm(emb, axis=1, keepdims=True); n[n == 0] = 1e-8
    return (emb / n).astype(np.float64)


def set_dir(city, tag):
    """tag 'seed42' = E0 primary set; 'seed0'..'seed19' = E3 resample sets."""
    return os.path.join(E0R, city) if tag == "seed42" else os.path.join(E3R, city, tag)


def load_set(city, tag):
    d = set_dir(city, tag)
    meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
    emb = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
    assert len(meta) == len(emb), f"{city}/{tag}: meta {len(meta)} vs emb {len(emb)}"
    return meta, emb


def fit_m10(Xn, seed):
    """E11 / T6-1 protocol (same function object)."""
    return m26.fit_m10(Xn, seed, "M10_km")


# ── metrics ────────────────────────────────────────────────────────────────────────────────────────
def stage1_diag(lab, grid=G):
    vc = pd.Series(lab).value_counts()
    return {"active_nodes": int(vc.shape[0]), "rho": round(vc.shape[0] / (grid * grid), 4),
            "kappa": round(float(vc.iloc[0] / len(lab)), 4), "max_node_pct": round(float(100 * vc.iloc[0] / len(lab)), 2)}


def topo_qe(X, W, grid=G):
    """TE = share of samples whose 2nd BMU is not within the 8-neighbourhood of the BMU (16's rule); QE = mean BMU distance."""
    d = cdist(X, W)
    order = np.argsort(d, axis=1)[:, :2]
    b1, b2 = order[:, 0], order[:, 1]
    cheb = np.maximum(np.abs(b1 // grid - b2 // grid), np.abs(b1 % grid - b2 % grid))
    return round(float((cheb > 1).mean()), 4), round(float(d[np.arange(len(X)), b1].mean()), 4)


def kwsets(kw, top=10):
    return {int(c): set(g[g["rank"] <= top].keyword) for c, g in kw.groupby("cluster")}


_REF = {}
def ref_sets(city):
    if city not in _REF:
        _REF[city] = kwsets(pd.read_csv(os.path.join(E0R, city, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8"))
    return _REF[city]


def hungarian_mean_jaccard(sets_a, sets_b):
    ca, cb = sorted(sets_a), sorted(sets_b)
    J = np.array([[jac(sets_a[x], sets_b[y]) for y in cb] for x in ca])
    ri, ci = linear_sum_assignment(-J)
    return float(J[ri, ci].mean())


def theme_jaccard(meta, merged, city, keep_ids=None):
    """c-TF-IDF on LEMMATISED tokens (explanation path unchanged) -> Hungarian mean Jaccard vs E0 primary M6PM top-10."""
    kw = m05.extract_cluster_keywords_ctfidf(meta, merged, text_col="text_processed", top_n=10)
    ks = kwsets(kw)
    if keep_ids is not None:
        ks = {c: s for c, s in ks.items() if c in keep_ids}
    return round(hungarian_mean_jaccard(ks, ref_sets(city)), 4), ks


def sil_dbi_chi(X, labels):
    """06 compute_metrics protocol for the three geometric indices (cosine silhouette on a 10k RandomState(42) sample)."""
    if len(np.unique(labels)) < 2:
        return np.nan, np.nan, np.nan
    if len(X) > 10000:
        idx = np.random.RandomState(42).choice(len(X), 10000, replace=False)
        si = silhouette_score(X[idx], labels[idx], metric="cosine")
    else:
        si = silhouette_score(X, labels, metric="cosine")
    return round(float(si), 4), round(float(davies_bouldin_score(X, labels)), 4), round(float(calinski_harabasz_score(X, labels)), 2)


def purity(labels, y):
    tot = 0
    for cl in np.unique(labels):
        m = labels == cl
        tot += pd.Series(y[m]).value_counts().iloc[0]
    return round(float(tot / len(labels)), 4)


# ── three-class protocol (E12-2) ─────────────────────────────────────────────────────────────────
def node_polarity3(lab, pol3, grid=G):
    """Majority polarity per active node over {positive, neutral, negative}; ties -> neutral (spec E12-2 step 3)."""
    counts = np.zeros((grid * grid, 3), dtype=int)
    for k, p in enumerate(POL3):
        np.add.at(counts[:, k], lab[pol3 == p], 1)
    node_pol = {}
    for node in np.unique(lab):
        c = counts[node]
        top = np.flatnonzero(c == c.max())
        node_pol[int(node)] = POL3[top[0]] if len(top) == 1 else "neutral"
    return node_pol, counts


def neighbours8(node, grid=G):
    i, j = node // grid, node % grid
    out = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if (di or dj) and 0 <= i + di < grid and 0 <= j + dj < grid:
                out.append((i + di) * grid + (j + dj))
    return out


def absorb_neutral(node_pol, counts, grid=G):
    """5+0+5 variant: each neutral node joins the majority polarity among its ACTIVE pos/neg 8-neighbours;
    no such neighbours or a tie -> the node's own positive-vs-negative review majority (tie -> positive)."""
    out = dict(node_pol)
    for node, p in node_pol.items():
        if p != "neutral":
            continue
        nb = [node_pol[q] for q in neighbours8(node, grid) if q in node_pol and node_pol[q] != "neutral"]
        n_pos, n_neg = nb.count("positive"), nb.count("negative")
        if n_pos != n_neg:
            out[node] = "positive" if n_pos > n_neg else "negative"
        else:
            out[node] = "positive" if counts[node, 0] >= counts[node, 2] else "negative"
    return out


def merge3(W, lab, node_pol, k_pos, k_neu, k_neg):
    """Group-wise average-linkage / cosine on node prototypes (05's convention), maxclust per group.
    Cluster ids: positive 1..k_pos, neutral k_pos+1..k_pos+k_neu, negative k_pos+k_neu+1..; a group with fewer
    nodes than its K yields fewer clusters (as 05 does). Returns merged labels and {cluster_id: group}."""
    full_map, group_of, offset = {}, {}, 0
    for grp, k in (("positive", k_pos), ("neutral", k_neu), ("negative", k_neg)):
        nodes = sorted(n for n, p in node_pol.items() if p == grp)
        assert not nodes or k > 0, f"{grp}: {len(nodes)} nodes but K=0"
        if len(nodes) >= 2:
            cl = fcluster(linkage(W[nodes], method="average", metric="cosine"), t=min(k, len(nodes)), criterion="maxclust")
        else:
            cl = np.array([1] * len(nodes))
        for n, c in zip(nodes, cl):
            full_map[n] = int(c) + offset; group_of[int(c) + offset] = grp
        offset += k            # id ranges are fixed per group even when a group is empty (ids 1-4 / 5-6 / 7-10 for 4+2+4)
    merged = np.array([full_map[l] for l in lab])
    return merged, group_of


def neu_boundary(node_pol, grid=G):
    """Among neutral nodes: share whose active 8-neighbourhood contains BOTH a positive and a negative node
    (= sitting on the pos-neg boundary), and share with at least one non-neutral neighbour."""
    neu = [n for n, p in node_pol.items() if p == "neutral"]
    if not neu:
        return 0, np.nan, np.nan
    both = any_nn = 0
    for n in neu:
        nb = {node_pol[q] for q in neighbours8(n, grid) if q in node_pol}
        both += ("positive" in nb) and ("negative" in nb)
        any_nn += bool(nb & {"positive", "negative"})
    return len(neu), round(both / len(neu), 4), round(any_nn / len(neu), 4)


# ── statistics / io ────────────────────────────────────────────────────────────────────────────────
def wilcoxon_exact_p(d, max_n=21):
    """Exact two-sided Wilcoxon signed-rank p by full sign-flip enumeration (zeros dropped, average ranks for ties):
    p = min(1, 2 * min(P(W+ <= w), P(W+ >= w))). NaN when more than max_n non-zero differences (2**n enumeration).
    Agrees with scipy's method='exact' when there are no ties; unlike scipy it stays exact when ties are present."""
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0 or len(d) > max_n:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.abs(d))
    w_obs = float(r[d > 0].sum())
    sums = np.zeros(1)
    for x in r:
        sums = np.concatenate([sums, sums + x])
    return float(min(1.0, 2 * min(np.mean(sums <= w_obs + 1e-9), np.mean(sums >= w_obs - 1e-9))))


def paired_stats(a, b, n_boot=10000, seed=42):
    """Paired a-b: mean, sd, Cohen d_z, two-sided Wilcoxon signed-rank, bootstrap 95% CI of the mean (RandomState 42).
    wilcoxon_p is scipy's default (method='auto': exact only for n <= 50 without zeros or ties, otherwise the normal
    approximation) — the method actually used is recorded in wilcoxon_method, and wilcoxon_p_exact is the exact
    sign-flip enumeration value (n <= 21 non-zero differences), which is the one to quote when ties forced the approximation."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b; n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else np.nan
    dz = float(d.mean() / sd) if sd and sd > 0 else np.nan
    try:
        p = float(wilcoxon(a, b).pvalue) if n >= 5 and np.any(d != 0) else np.nan
    except ValueError:
        p = np.nan
    nz = d[d != 0]
    if p != p:
        wmethod, p_exact = "", np.nan
    else:
        ties = len(np.unique(np.abs(nz))) < len(nz)
        wmethod = "exact" if (len(nz) == n and n <= 50 and not ties) else             "normal approximation (" + ", ".join(x for x, c in (("zeros", len(nz) < n), ("ties", ties), ("n > 50", n > 50)) if c) + ")"
        p_exact = wilcoxon_exact_p(d)
    rs = np.random.RandomState(seed)
    boots = np.array([d[rs.randint(0, n, n)].mean() for _ in range(n_boot)]) if n > 1 else np.array([d.mean()])
    return {"n": n, "mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4),
            "mean_diff": round(float(d.mean()), 4), "sd_diff": round(sd, 4) if sd == sd else np.nan,
            "d_z": round(dz, 3) if dz == dz else np.nan, "wilcoxon_p": p,
            "wilcoxon_method": wmethod, "wilcoxon_p_exact": p_exact,
            "ci95_lo": round(float(np.percentile(boots, 2.5)), 4), "ci95_hi": round(float(np.percentile(boots, 97.5)), 4)}


def append_csv(path, df_new, key_cols):
    """Atomic upsert: rows of an existing file with the same key are replaced, everything else kept."""
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8")
        if len(old):
            k_old = old[key_cols].astype(str).agg("|".join, axis=1)
            k_new = df_new[key_cols].astype(str).agg("|".join, axis=1)
            old = old[~k_old.isin(set(k_new))]
            df_new = pd.concat([old, df_new], ignore_index=True)
    df_new.to_csv(path + ".tmp", index=False, encoding="utf-8")
    os.replace(path + ".tmp", path)
    return df_new
