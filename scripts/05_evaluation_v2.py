"""
05_evaluation_v2.py
====================
SBERT-DASOM — 수정된 평가 + XAI (v2)
======================================

v1 대비 핵심 변경:
  [FIX-3] c-TF-IDF 키워드 추출:
          per-cluster TF-IDF → 클러스터 대비 전체 코퍼스 상대 빈도
          (BERTopic의 c-TF-IDF 개념 차용, 키워드 중복 문제 해결)
  
  [NEW]   Cross-condition Validation:
          M6(SBERT-DASOM) 키워드 vs M3(TF-IDF-DASOM) attention 키워드
          Jaccard similarity 계산

출력:
  - {prefix}_evaluation_metrics.csv  : 정량 지표
  - {prefix}_cluster_keywords.csv    : c-TF-IDF 기반 클러스터 키워드
  - {prefix}_cluster_summary.csv     : 클러스터별 통계
  - figures/                         : 시각화

실행:
  python 05_evaluation_v2.py --result dasom_sbert_result.csv \
         --preprocessed hotel_preprocessed.csv \
         --input_emb sbert_embeddings_processed.npy
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.sparse as sp

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from scipy.cluster.hierarchy import linkage, fcluster

os.makedirs("figures", exist_ok=True)


# ════════════════════════════════════════════════════════════
#  정량 평가
# ════════════════════════════════════════════════════════════
def compute_cluster_metrics(X, labels, sample_size=5000, seed=42):
    n = len(X)
    if n > sample_size:
        np.random.seed(seed)
        idx = np.random.choice(n, sample_size, replace=False)
        X_s, lbl_s = X[idx], labels[idx]
    else:
        X_s, lbl_s = X, labels
    
    n_unique = len(np.unique(lbl_s))
    if n_unique < 2:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    
    return {
        "silhouette": round(silhouette_score(X_s, lbl_s, metric="cosine"), 4),
        "davies_bouldin": round(davies_bouldin_score(X_s, lbl_s), 4),
        "calinski_harabasz": round(calinski_harabasz_score(X_s, lbl_s), 2),
        "n_active_clusters": int(n_unique),
        "n_samples": int(n),
    }


def compute_purity(labels, polarity):
    total = len(labels)
    purity_sum = 0.0
    for cl in np.unique(labels):
        mask = labels == cl
        if mask.sum() == 0:
            continue
        cl_pol = polarity[mask]
        majority = np.bincount(cl_pol).max()
        purity_sum += majority
    return round(purity_sum / total, 4)


# ════════════════════════════════════════════════════════════
#  [FIX-3] c-TF-IDF 키워드 추출
# ════════════════════════════════════════════════════════════
def extract_cluster_keywords_ctfidf(
    df: pd.DataFrame,
    labels: np.ndarray,
    text_col: str = "text_processed",
    top_n: int = 15,
    max_feats: int = 5000,
    min_df: int = 5,
) -> pd.DataFrame:
    """
    c-TF-IDF (class-based TF-IDF):
      1) 각 클러스터의 모든 리뷰를 하나의 "클러스터 문서"로 합침
      2) 전체 코퍼스 대비 클러스터에서의 상대 빈도를 계산
      → "service"처럼 모든 클러스터에 등장하는 단어는 점수가 낮아지고,
         특정 클러스터에만 집중된 단어가 상위에 올라옴
    
    수식: c-TF-IDF(t, c) = (f_{t,c} / |c|) × log(1 + A / f_t)
      f_{t,c} = 클러스터 c 내 단어 t의 빈도
      |c|     = 클러스터 c의 총 단어 수
      A       = 평균 클러스터 크기 (단어 수)
      f_t     = 전체 코퍼스에서 단어 t의 빈도
    """
    df = df.copy()
    df["cluster"] = labels
    
    unique_clusters = sorted(np.unique(labels))
    
    # ── Step 1: 클러스터별 문서 합치기 ──
    cluster_docs = []
    cluster_ids = []
    cluster_sizes = []
    cluster_polarities = []
    
    for cl in unique_clusters:
        cl_mask = df["cluster"] == cl
        cl_texts = df.loc[cl_mask, text_col].fillna("").tolist()
        if len(cl_texts) < 2:
            continue
        
        # 극성 다수결
        cl_pol = df.loc[cl_mask, "polarity"].value_counts()
        majority_pol = cl_pol.index[0]
        pol_ratio = round(cl_pol.iloc[0] / cl_pol.sum(), 3)
        
        cluster_docs.append(" ".join(cl_texts))
        cluster_ids.append(cl)
        cluster_sizes.append(int(cl_mask.sum()))
        cluster_polarities.append((majority_pol, pol_ratio))
    
    if not cluster_docs:
        return pd.DataFrame()
    
    # ── Step 2: CountVectorizer로 클러스터-단어 빈도 행렬 ──
    count_vec = CountVectorizer(
        max_features=max_feats,
        min_df=1,            # 클러스터 문서 수가 적으므로 min_df=1
        ngram_range=(1, 2),
        token_pattern=r"[a-zA-Z_][a-zA-Z_]+",
    )
    count_matrix = count_vec.fit_transform(cluster_docs)  # (n_clusters, vocab)
    vocab = count_vec.get_feature_names_out()
    
    # ── Step 3: c-TF-IDF 계산 ──
    # f_{t,c}: 클러스터별 단어 빈도
    tf = count_matrix.toarray().astype(float)  # (n_clusters, vocab)
    
    # |c|: 각 클러스터 총 단어 수
    cluster_word_counts = tf.sum(axis=1, keepdims=True)  # (n_clusters, 1)
    cluster_word_counts[cluster_word_counts == 0] = 1
    
    # 정규화된 TF
    tf_norm = tf / cluster_word_counts
    
    # f_t: 전체 코퍼스에서 단어 빈도
    total_freq = tf.sum(axis=0)  # (vocab,)
    total_freq[total_freq == 0] = 1
    
    # A: 평균 클러스터 크기 (단어 수)
    A = cluster_word_counts.mean()
    
    # c-TF-IDF = tf_norm × log(1 + A / f_t)
    idf = np.log(1 + A / total_freq)  # (vocab,)
    ctfidf = tf_norm * idf  # (n_clusters, vocab)
    
    # ── Step 4: 키워드 추출 ──
    rows = []
    for i, cl in enumerate(cluster_ids):
        scores = ctfidf[i]
        top_idx = scores.argsort()[::-1][:top_n]
        
        maj_pol, pol_rat = cluster_polarities[i]
        
        for rank, idx in enumerate(top_idx, 1):
            if scores[idx] <= 0:
                continue
            rows.append({
                "cluster": int(cl),
                "rank": rank,
                "keyword": vocab[idx],
                "ctfidf_score": round(float(scores[idx]), 5),
                "polarity_majority": maj_pol,
                "polarity_ratio": pol_rat,
                "cluster_size": cluster_sizes[i],
            })
    
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════
#  Cross-condition Validation (M6 vs M3 키워드 비교)
# ════════════════════════════════════════════════════════════
def cross_condition_jaccard(
    kw_df_sbert: pd.DataFrame,
    kw_df_tfidf: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    두 모델의 클러스터 키워드 간 Jaccard similarity 계산.
    클러스터 1:1 매칭이 어렵기 때문에 최대 유사도 매칭 사용.
    """
    # 각 클러스터의 top-K 키워드 셋 추출
    def get_keyword_sets(kw_df, k):
        sets = {}
        for cl in kw_df["cluster"].unique():
            kws = kw_df[kw_df["cluster"] == cl].head(k)["keyword"].tolist()
            sets[cl] = set(kws)
        return sets
    
    sbert_sets = get_keyword_sets(kw_df_sbert, top_k)
    tfidf_sets = get_keyword_sets(kw_df_tfidf, top_k)
    
    rows = []
    for s_cl, s_kw in sbert_sets.items():
        best_jaccard = 0.0
        best_match = -1
        for t_cl, t_kw in tfidf_sets.items():
            if len(s_kw | t_kw) == 0:
                continue
            j = len(s_kw & t_kw) / len(s_kw | t_kw)
            if j > best_jaccard:
                best_jaccard = j
                best_match = t_cl
        
        rows.append({
            "sbert_cluster": s_cl,
            "best_tfidf_cluster": best_match,
            "jaccard_similarity": round(best_jaccard, 4),
            "shared_keywords": ", ".join(sorted(
                s_kw & tfidf_sets.get(best_match, set())
            )) if best_match >= 0 else "",
        })
    
    result = pd.DataFrame(rows)
    print(f"\n  [Cross-condition Validation]")
    print(f"    평균 Jaccard: {result['jaccard_similarity'].mean():.4f}")
    print(f"    중앙값 Jaccard: {result['jaccard_similarity'].median():.4f}")
    print(f"    최대 Jaccard: {result['jaccard_similarity'].max():.4f}")
    return result


# ════════════════════════════════════════════════════════════
#  [NEW] Stage 2: Hierarchical SOM Node Merging
# ════════════════════════════════════════════════════════════
def load_som_weights(model_path: str) -> np.ndarray:
    """DASOM 모델 파일에서 SOM weights 로드"""
    import torch
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    for key in state:
        if "som" in key.lower() and "weight" in key.lower():
            return state[key].numpy()
    return None


def compute_z_som(input_emb: np.ndarray, attn_weights: np.ndarray) -> np.ndarray:
    """z_som = L2_normalize(alpha * x)"""
    z = attn_weights * input_emb
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    return z / norms


def hierarchical_merge_som(
    som_weights: np.ndarray,
    labels: np.ndarray,
    merge_targets: list = None,
) -> dict:
    """
    SOM 노드 가중치를 계층적 병합하여 최적 K 탐색.

    Returns:
        dict: {K: merged_labels} for each target K
    """
    if merge_targets is None:
        merge_targets = [5, 8, 10, 15, 20, 25, 30]

    Z = linkage(som_weights, method="average", metric="cosine")

    results = {}
    for k in merge_targets:
        node_clusters = fcluster(Z, t=k, criterion="maxclust")
        merged = np.array([node_clusters[l] for l in labels])
        results[k] = merged

    return results, Z


def polarity_aware_merge(
    som_weights: np.ndarray,
    labels: np.ndarray,
    pol_arr: np.ndarray,
    k_pos: int = 5,
    k_neg: int = 5,
) -> np.ndarray:
    """
    Polarity-Aware Hierarchical Merging.

    SOM 노드를 다수 극성(POS/NEG) 기준으로 분리한 후,
    각 그룹 내에서 계층적 병합 수행.

    이점:
      - 극성이 다른 노드가 같은 클러스터로 병합되는 것을 방지
      - Purity 완전 보존 + SI 양수 전환

    Args:
        som_weights: SOM 노드 가중치 (n_nodes, dim)
        labels: 원본 SOM 노드 할당 레이블
        pol_arr: 이진 극성 배열 (1=positive, 0=negative)
        k_pos: POS 그룹 병합 클러스터 수
        k_neg: NEG 그룹 병합 클러스터 수

    Returns:
        merged_labels: 병합된 클러스터 레이블
    """
    n_nodes = som_weights.shape[0]

    # Step 1: 각 노드의 다수 극성 판별
    node_pol = {}
    for node in range(n_nodes):
        mask = labels == node
        if mask.sum() > 0:
            node_pol[node] = "pos" if pol_arr[mask].mean() >= 0.5 else "neg"

    pos_nodes = sorted([n for n, p in node_pol.items() if p == "pos"])
    neg_nodes = sorted([n for n, p in node_pol.items() if p == "neg"])

    # Step 2: 각 그룹 내 계층적 병합
    full_map = {}

    # POS 그룹
    if len(pos_nodes) >= 2:
        pos_w = som_weights[pos_nodes]
        Z_p = linkage(pos_w, method="average", metric="cosine")
        kp = min(k_pos, len(pos_nodes))
        pm = fcluster(Z_p, t=kp, criterion="maxclust")
        for i, node in enumerate(pos_nodes):
            full_map[node] = int(pm[i])  # 1 ~ k_pos
    elif pos_nodes:
        full_map[pos_nodes[0]] = 1

    # NEG 그룹 (offset by k_pos to avoid ID collision)
    if len(neg_nodes) >= 2:
        neg_w = som_weights[neg_nodes]
        Z_n = linkage(neg_w, method="average", metric="cosine")
        kn = min(k_neg, len(neg_nodes))
        nm = fcluster(Z_n, t=kn, criterion="maxclust")
        for i, node in enumerate(neg_nodes):
            full_map[node] = int(nm[i]) + k_pos  # k_pos+1 ~ k_pos+k_neg
    elif neg_nodes:
        full_map[neg_nodes[0]] = k_pos + 1

    # Step 3: 전체 샘플에 병합 레이블 적용
    merged_labels = np.array([full_map.get(l, 0) for l in labels])

    return merged_labels, pos_nodes, neg_nodes


def scan_polarity_merge(
    X_eval: np.ndarray,
    labels: np.ndarray,
    pol_arr: np.ndarray,
    som_weights: np.ndarray,
    k_range: list = None,
    sample_size: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    다양한 (k_pos, k_neg) 조합을 스캔하여 최적 병합 K 탐색.

    최적 기준: SI 최대 (SI > 0 필수)
    """
    if k_range is None:
        k_range = [3, 5, 8, 10]

    n = len(X_eval)
    if n > sample_size:
        np.random.seed(seed)
        idx = np.random.choice(n, sample_size, replace=False)
    else:
        idx = np.arange(n)

    rows = []
    merged_dict = {}

    for kp in k_range:
        for kn in k_range:
            merged, pos_nodes, neg_nodes = polarity_aware_merge(
                som_weights, labels, pol_arr, k_pos=kp, k_neg=kn,
            )
            n_actual = len(np.unique(merged))
            if n_actual < 2:
                continue

            merged_s = merged[idx]
            si = silhouette_score(X_eval[idx], merged_s, metric="cosine")
            dbi = davies_bouldin_score(X_eval, merged)
            chi = calinski_harabasz_score(X_eval, merged)

            purity_sum = 0
            for cl in np.unique(merged):
                mask = merged == cl
                if mask.sum() > 0:
                    purity_sum += np.bincount(pol_arr[mask]).max()
            purity = purity_sum / len(merged)

            key = (kp, kn)
            rows.append({
                "k_pos": kp, "k_neg": kn,
                "total_K": n_actual,
                "n_pos_nodes": len(pos_nodes),
                "n_neg_nodes": len(neg_nodes),
                "silhouette": round(si, 4),
                "davies_bouldin": round(dbi, 4),
                "calinski_harabasz": round(chi, 2),
                "purity": round(purity, 4),
            })
            merged_dict[key] = merged

    return pd.DataFrame(rows), merged_dict


def find_optimal_merge_k(
    X_eval: np.ndarray,
    labels_orig: np.ndarray,
    pol_arr: np.ndarray,
    som_weights: np.ndarray,
    merge_targets: list = None,
    sample_size: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Naive merge: 여러 K에 대해 병합 후 지표를 계산.
    (참고용 — Polarity-Aware Merge와 비교)
    """
    if merge_targets is None:
        merge_targets = [5, 8, 10, 15, 20, 25, 30]

    merged_dict, Z = hierarchical_merge_som(som_weights, labels_orig, merge_targets)

    n = len(X_eval)
    if n > sample_size:
        np.random.seed(seed)
        idx = np.random.choice(n, sample_size, replace=False)
    else:
        idx = np.arange(n)

    rows = []
    for k, merged_labels in merged_dict.items():
        n_actual = len(np.unique(merged_labels))
        merged_s = merged_labels[idx]

        if n_actual < 2:
            continue

        si = silhouette_score(X_eval[idx], merged_s, metric="cosine")
        dbi = davies_bouldin_score(X_eval, merged_labels)
        chi = calinski_harabasz_score(X_eval, merged_labels)

        purity_sum = 0
        for cl in np.unique(merged_labels):
            mask = merged_labels == cl
            if mask.sum() > 0:
                purity_sum += np.bincount(pol_arr[mask]).max()
        purity = purity_sum / len(merged_labels)

        rows.append({
            "merged_K": k,
            "n_actual": n_actual,
            "silhouette": round(si, 4),
            "davies_bouldin": round(dbi, 4),
            "calinski_harabasz": round(chi, 2),
            "purity": round(purity, 4),
        })

    return pd.DataFrame(rows), merged_dict, Z


def plot_merge_analysis(merge_df: pd.DataFrame, prefix: str = ""):
    """병합 K에 따른 지표 변화 시각화"""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))

    metrics = [
        ("silhouette", "Silhouette Index", True),
        ("davies_bouldin", "Davies-Bouldin Index", False),
        ("calinski_harabasz", "Calinski-Harabasz Index", True),
        ("purity", "Purity", True),
    ]

    for ax, (col, title, higher_better) in zip(axes, metrics):
        ax.plot(merge_df["merged_K"], merge_df[col], "o-", linewidth=2, markersize=6)
        best_idx = merge_df[col].idxmax() if higher_better else merge_df[col].idxmin()
        best_k = merge_df.loc[best_idx, "merged_K"]
        best_val = merge_df.loc[best_idx, col]
        ax.axvline(best_k, color="red", linestyle="--", alpha=0.5)
        ax.annotate(f"K={best_k}\n{best_val:.4f}",
                   xy=(best_k, best_val), fontsize=8,
                   textcoords="offset points", xytext=(10, 10),
                   arrowprops=dict(arrowstyle="->", color="red"))
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Merged K")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Hierarchical Merge Analysis [{prefix}]", fontweight="bold", fontsize=13)
    plt.tight_layout()
    fpath = f"figures/{prefix}_merge_analysis.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {fpath}")


def plot_merged_som_heatmap(df, merged_labels, som_size, merge_k, prefix=""):
    """병합 후 SOM 히트맵 (원래 그리드에 병합 클러스터 색상)"""
    import torch

    n_nodes = som_size ** 2
    orig_labels = df["cluster"].values

    # 각 원래 노드가 어떤 merged cluster에 속하는지
    node_to_merged = {}
    for i in range(len(orig_labels)):
        node = orig_labels[i]
        if node not in node_to_merged:
            node_to_merged[node] = merged_labels[i]

    # Polarity ratio per merged cluster
    pol_arr = (df["polarity"] == "positive").values
    merged_pol = {}
    merged_cnt = {}
    for mc in np.unique(merged_labels):
        mask = merged_labels == mc
        merged_pol[mc] = pol_arr[mask].mean()
        merged_cnt[mc] = mask.sum()

    # Create grid
    grid_pol = np.full((som_size, som_size), np.nan)
    grid_cnt = np.zeros((som_size, som_size), dtype=int)
    grid_mc = np.full((som_size, som_size), -1, dtype=int)

    for node in range(n_nodes):
        r, c = node // som_size, node % som_size
        if node in node_to_merged:
            mc = node_to_merged[node]
            grid_pol[r, c] = merged_pol[mc]
            grid_mc[r, c] = mc
            grid_cnt[r, c] = (orig_labels == node).sum()

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Left: Polarity ratio
    im = axes[0].imshow(grid_pol, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=axes[0], label="Positive Ratio")
    for r in range(som_size):
        for c in range(som_size):
            cnt = grid_cnt[r, c]
            if cnt > 0:
                axes[0].text(c, r, str(cnt), ha="center", va="center",
                           fontsize=7, color="black", fontweight="bold")
    axes[0].set_title(f"Merged K={merge_k} - Polarity Ratio", fontweight="bold")
    axes[0].set_xlabel("SOM Column"); axes[0].set_ylabel("SOM Row")

    # Right: Merged cluster ID
    cmap = plt.cm.get_cmap("tab20", merge_k)
    im2 = axes[1].imshow(grid_mc, cmap=cmap, vmin=0.5, vmax=merge_k+0.5, aspect="auto")
    plt.colorbar(im2, ax=axes[1], label="Merged Cluster ID")
    for r in range(som_size):
        for c in range(som_size):
            mc = grid_mc[r, c]
            if mc >= 0:
                axes[1].text(c, r, str(mc), ha="center", va="center",
                           fontsize=7, color="white", fontweight="bold")
    axes[1].set_title(f"Merged K={merge_k} - Cluster Assignment", fontweight="bold")
    axes[1].set_xlabel("SOM Column"); axes[1].set_ylabel("SOM Row")

    fig.suptitle(f"Hierarchical Merge SOM Heatmap [{prefix}]", fontweight="bold", fontsize=13)
    plt.tight_layout()
    fpath = f"figures/{prefix}_merged_K{merge_k}_heatmap.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {fpath}")


# ════════════════════════════════════════════════════════════
#  시각화 (v1에서 개선)
# ════════════════════════════════════════════════════════════
def plot_som_heatmap(df, som_size=10, prefix=""):
    """SOM 그리드 극성 비율 히트맵"""
    n_nodes = som_size ** 2
    polarity_ratio = np.full(n_nodes, np.nan)
    node_counts = np.zeros(n_nodes)
    
    for cl in df["cluster"].unique():
        cl_df = df[df["cluster"] == cl]
        if cl < n_nodes:
            polarity_ratio[cl] = (cl_df["polarity"] == "positive").mean()
            node_counts[cl] = len(cl_df)
    
    grid_pol = polarity_ratio.reshape(som_size, som_size)
    grid_cnt = node_counts.reshape(som_size, som_size)
    
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(grid_pol, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Positive Ratio")
    
    for r in range(som_size):
        for c in range(som_size):
            cnt = int(grid_cnt[r, c])
            if cnt > 0:
                ax.text(c, r, str(cnt), ha="center", va="center",
                       fontsize=7, color="black", fontweight="bold")
    
    ax.set_title(f"SOM Grid — Positive Ratio per Node\n{prefix}", fontweight="bold")
    ax.set_xlabel("SOM Column"); ax.set_ylabel("SOM Row")
    plt.tight_layout()
    fpath = f"figures/{prefix}_som_heatmap.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ {fpath}")


def plot_top_cluster_keywords(kw_df, top_clusters=6, prefix=""):
    """c-TF-IDF 기반 키워드 차트 (중복 해소 확인용)"""
    top_cls = (
        kw_df.groupby("cluster")["cluster_size"].first()
        .nlargest(top_clusters).index.tolist()
    )
    
    n_cols = 3
    n_rows = (len(top_cls) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for i, cl in enumerate(top_cls):
        cl_kw = kw_df[kw_df["cluster"] == cl].head(10)
        pol = cl_kw["polarity_majority"].iloc[0]
        color = "#1565c0" if pol == "positive" else "#d32f2f"
        
        axes[i].barh(
            cl_kw["keyword"][::-1],
            cl_kw["ctfidf_score"][::-1],
            color=color, edgecolor="white", alpha=0.85,
        )
        size = cl_kw["cluster_size"].iloc[0]
        axes[i].set_title(
            f"Cluster {cl}  [{pol.upper()}]  n={size:,}",
            fontweight="bold", fontsize=10,
        )
        axes[i].set_xlabel("c-TF-IDF Score")
    
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle(f"Top {top_clusters} Clusters — c-TF-IDF Keywords\n{prefix}",
                fontsize=13, fontweight="bold")
    plt.tight_layout()
    fpath = f"figures/{prefix}_cluster_keywords_ctfidf.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ {fpath}")


def plot_cluster_distribution(df, prefix=""):
    """클러스터 크기 분포 + 극성 구성"""
    cl_stats = (
        df.groupby(["cluster", "polarity"]).size()
        .unstack(fill_value=0).reset_index()
    )
    cl_stats["total"] = cl_stats.get("positive", 0) + cl_stats.get("negative", 0)
    cl_stats = cl_stats.sort_values("total", ascending=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(cl_stats["total"], bins=20, color="#5c6bc0", edgecolor="white")
    axes[0].set_title("Cluster Size Distribution")
    axes[0].set_xlabel("Cluster Size"); axes[0].set_ylabel("Frequency")
    axes[0].axvline(cl_stats["total"].mean(), color="red", linestyle="--",
                   label=f"Mean={cl_stats['total'].mean():.0f}")
    axes[0].legend()
    
    top20 = cl_stats.head(20)
    x = range(len(top20))
    bottom = np.zeros(len(top20))
    if "positive" in top20.columns:
        axes[1].bar(x, top20["positive"], label="Positive", color="#1565c0")
        bottom = top20["positive"].values
    if "negative" in top20.columns:
        axes[1].bar(x, top20["negative"], bottom=bottom, label="Negative", color="#d32f2f")
    axes[1].set_title("Top 20 — Polarity Composition")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([str(c) for c in top20["cluster"]], rotation=45, fontsize=8)
    axes[1].legend()
    
    fig.suptitle(f"Cluster Size Distribution [{prefix}]", fontweight="bold")
    plt.tight_layout()
    fpath = f"figures/{prefix}_cluster_distribution.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ {fpath}")


def plot_training_history(history_path: str, prefix: str = ""):
    """학습 곡선 시각화"""
    import json
    if not os.path.exists(history_path):
        return
    
    with open(history_path) as f:
        history = json.load(f)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    if "L_tot" in history:
        axes[0].plot(history["L_tot"], linewidth=0.5)
        axes[0].set_title("Total Loss (L_clu + γ·L_rec)")
        axes[0].set_xlabel("Epoch")
    
    if "T" in history:
        axes[1].plot(history["T"], color="orange")
        axes[1].set_title("Temperature T")
        axes[1].set_xlabel("Epoch")
        axes[1].set_yscale("log")
    
    if "QE" in history and history["QE"]:
        qe_epochs = list(range(99, len(history.get("L_tot", [])), 100))
        if len(qe_epochs) < len(history["QE"]):
            qe_epochs.append(len(history.get("L_tot", [])) - 1)
        qe_epochs = qe_epochs[:len(history["QE"])]
        axes[2].plot(qe_epochs, history["QE"], "o-", color="green")
        axes[2].set_title("Quantization Error")
        axes[2].set_xlabel("Epoch")
    
    fig.suptitle(f"Training History [{prefix}]", fontweight="bold")
    plt.tight_layout()
    fpath = f"figures/{prefix}_training_history.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ {fpath}")


# ════════════════════════════════════════════════════════════
#  main
# ════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True)
    parser.add_argument("--preprocessed", default="hotel_preprocessed.csv")
    parser.add_argument("--attn", default=None)
    parser.add_argument("--input_emb", default=None)
    parser.add_argument("--input_matrix", default=None)
    parser.add_argument("--som_size", type=int, default=10)
    parser.add_argument("--top_n_kw", type=int, default=15)
    # Cross-condition validation
    parser.add_argument("--compare_kw", default=None,
                       help="M3 TF-IDF 키워드 CSV (cross-condition validation용)")
    # Stage 2: Hierarchical Merging
    parser.add_argument("--merge_targets", nargs="+", type=int,
                       default=[5, 8, 10, 15, 20, 25, 30],
                       help="Hierarchical merge target K values")
    parser.add_argument("--optimal_k", type=int, default=None,
                       help="Force specific merge K (skip auto-selection)")
    args = parser.parse_args()
    
    prefix = os.path.splitext(os.path.basename(args.result))[0].replace("_result", "")
    
    print("=" * 65)
    print(f"Evaluation v2  [{prefix}]")
    print("=" * 65)
    
    # ── 데이터 로드 ──
    df = pd.read_csv(args.result, encoding="utf-8")
    pre_df = pd.read_csv(args.preprocessed, encoding="utf-8")
    pre_df["text_processed"] = pre_df["text_processed"].fillna("").astype(str)
    labels = df["cluster"].values
    
    # ── 정량 지표 ──
    print("\n[정량 평가]")
    X = None
    if args.input_emb and os.path.exists(args.input_emb):
        X = np.load(args.input_emb).astype(np.float32)
    elif args.input_matrix and os.path.exists(args.input_matrix):
        X = sp.load_npz(args.input_matrix).toarray().astype(np.float32)
    
    metrics = {}
    if X is not None and len(X) == len(labels):
        metrics = compute_cluster_metrics(X, labels)
        for k, v in metrics.items():
            print(f"  {k:25s}: {v}")
    
    pol_map = {"positive": 1, "negative": 0}
    pol_arr = df["polarity"].map(pol_map).fillna(0).astype(int).values
    metrics["purity"] = compute_purity(labels, pol_arr)
    print(f"  {'purity':25s}: {metrics['purity']}")
    
    n_active = len(np.unique(labels))
    n_total = args.som_size ** 2
    metrics["active_node_ratio"] = round(n_active / n_total, 3)
    print(f"  {'active_node_ratio':25s}: {metrics['active_node_ratio']}")
    
    # ── [FIX-3] c-TF-IDF 키워드 추출 ──
    print("\n[c-TF-IDF 키워드 추출]")
    kw_df = extract_cluster_keywords_ctfidf(
        df=pre_df.assign(cluster=labels, polarity=df["polarity"].values),
        labels=labels,
        text_col="text_processed",
        top_n=args.top_n_kw,
    )
    print(f"  {len(kw_df['cluster'].unique())}개 클러스터 × {args.top_n_kw} keywords")
    
    # 미리보기
    print("\n  [상위 5개 클러스터 c-TF-IDF 키워드]")
    top5 = kw_df.groupby("cluster")["cluster_size"].first().nlargest(5).index
    for cl in top5:
        cl_row = kw_df[kw_df["cluster"] == cl]
        pol = cl_row["polarity_majority"].iloc[0]
        kws = ", ".join(cl_row["keyword"].head(7).tolist())
        print(f"    Cl {cl:3d} [{pol:8s}] n={cl_row['cluster_size'].iloc[0]:4d} | {kws}")
    
    # ── Cross-condition Validation ──
    jaccard_df = None
    if args.compare_kw and os.path.exists(args.compare_kw):
        print("\n[Cross-condition Validation]")
        kw_tfidf = pd.read_csv(args.compare_kw)
        jaccard_df = cross_condition_jaccard(kw_df, kw_tfidf, top_k=10)
        jaccard_df.to_csv(f"{prefix}_jaccard_validation.csv", index=False)
        print(f"  ✅ {prefix}_jaccard_validation.csv")
    
    # ── 저장 ──
    print("\n[저장]")
    metrics_df = pd.DataFrame([{"model": prefix, **metrics}])
    metrics_df.to_csv(f"{prefix}_evaluation_metrics.csv", index=False)
    kw_df.to_csv(f"{prefix}_cluster_keywords.csv", index=False)
    print(f"  ✅ {prefix}_evaluation_metrics.csv")
    print(f"  ✅ {prefix}_cluster_keywords.csv")
    
    # ── 시각화 ──
    print("\n[시각화]")
    plot_som_heatmap(df, args.som_size, prefix)
    plot_top_cluster_keywords(kw_df, top_clusters=6, prefix=prefix)
    plot_cluster_distribution(df, prefix)
    plot_training_history(f"{prefix}_history.json", prefix)

    # ════════════════════════════════════════════════════════
    #  Stage 2: Polarity-Aware Hierarchical SOM Node Merging
    # ════════════════════════════════════════════════════════
    model_path = f"{prefix}_model.pt"
    attn_path = args.attn or f"{prefix}_attention_weights.npy"

    has_model = os.path.exists(model_path)
    has_emb = args.input_emb and os.path.exists(args.input_emb)
    has_attn = os.path.exists(attn_path)

    if has_model and has_emb:
        print(f"\n{'=' * 65}")
        print(f"  Stage 2: Polarity-Aware Hierarchical Merging")
        print(f"{'=' * 65}")

        som_weights = load_som_weights(model_path)
        if som_weights is not None:
            # Evaluation space: z_som if attention available, else raw SBERT
            emb_raw = np.load(args.input_emb).astype(np.float32)
            if has_attn:
                attn_w = np.load(attn_path).astype(np.float32)
                # Shape check: attention must match embedding dim
                if attn_w.shape[1] == emb_raw.shape[1]:
                    X_eval = compute_z_som(emb_raw, attn_w)
                    print(f"  Eval space: z_som = L2norm(alpha * x)")
                else:
                    X_eval = emb_raw
                    has_attn = False
                    print(f"  Eval space: raw SBERT (attn shape mismatch: "
                          f"{attn_w.shape[1]} vs {emb_raw.shape[1]})")
            else:
                X_eval = emb_raw
                print(f"  Eval space: raw SBERT (no attention weights)")

            # ── 2A: Polarity-Aware Merge Scan ──
            print(f"\n  [2A] Polarity-Aware Merge Scan")
            pa_scan_df, pa_merged_dict = scan_polarity_merge(
                X_eval, labels, pol_arr, som_weights,
                k_range=[3, 5, 8, 10],
            )

            if not pa_scan_df.empty:
                # Sort by SI descending
                pa_scan_df = pa_scan_df.sort_values("silhouette", ascending=False)
                print(f"  {'Kp':>3s}+{'Kn':>3s} {'Tot':>4s} {'SI':>8s} "
                      f"{'DBI':>8s} {'CHI':>10s} {'Purity':>8s}")
                print(f"  {'-'*50}")
                for _, row in pa_scan_df.head(12).iterrows():
                    print(f"  {int(row['k_pos']):3d}+{int(row['k_neg']):3d} "
                          f"{int(row['total_K']):4d} {row['silhouette']:+8.4f} "
                          f"{row['davies_bouldin']:8.4f} "
                          f"{row['calinski_harabasz']:10.2f} "
                          f"{row['purity']:8.4f}")

                # Select optimal: maximize SI
                if args.optimal_k:
                    # Use forced K (split evenly)
                    kp_opt = args.optimal_k // 2
                    kn_opt = args.optimal_k - kp_opt
                else:
                    best_row = pa_scan_df.iloc[0]  # highest SI
                    kp_opt = int(best_row["k_pos"])
                    kn_opt = int(best_row["k_neg"])

                opt_key = (kp_opt, kn_opt)
                opt_merged = pa_merged_dict.get(opt_key)
                if opt_merged is None:
                    # Fallback: compute it
                    opt_merged, _, _ = polarity_aware_merge(
                        som_weights, labels, pol_arr,
                        k_pos=kp_opt, k_neg=kn_opt,
                    )

                opt_row = pa_scan_df[
                    (pa_scan_df["k_pos"] == kp_opt) &
                    (pa_scan_df["k_neg"] == kn_opt)
                ].iloc[0]
                total_k = int(opt_row["total_K"])

                print(f"\n  >>> Optimal: K_pos={kp_opt}, K_neg={kn_opt} "
                      f"(Total K={total_k})")
                print(f"      SI={opt_row['silhouette']:+.4f}  "
                      f"DBI={opt_row['davies_bouldin']:.4f}  "
                      f"CHI={opt_row['calinski_harabasz']:.2f}  "
                      f"Purity={opt_row['purity']:.4f}")

                # Save polarity-aware merged metrics (PRIMARY)
                pa_metrics = {
                    "model": f"{prefix}_polarity_merged",
                    "merge_type": "polarity_aware",
                    "k_pos": kp_opt,
                    "k_neg": kn_opt,
                    "total_K": total_k,
                    "silhouette": opt_row["silhouette"],
                    "davies_bouldin": opt_row["davies_bouldin"],
                    "calinski_harabasz": opt_row["calinski_harabasz"],
                    "purity": opt_row["purity"],
                    "n_active_clusters": total_k,
                    "n_samples": len(labels),
                    "eval_space": "z_som" if has_attn else "raw_sbert",
                }

                pa_metrics_df = pd.DataFrame([pa_metrics])
                pa_metrics_df.to_csv(
                    f"{prefix}_merged_evaluation_metrics.csv", index=False
                )
                print(f"  [OK] {prefix}_merged_evaluation_metrics.csv")

                # Save scan results
                pa_scan_df.to_csv(f"{prefix}_polarity_merge_scan.csv", index=False)
                print(f"  [OK] {prefix}_polarity_merge_scan.csv")

                # Save merged result CSV
                df_merged = df.copy()
                df_merged["cluster_original"] = df_merged["cluster"]
                df_merged["cluster"] = opt_merged
                df_merged.to_csv(
                    f"{prefix}_polarity_merged_result.csv",
                    index=False, encoding="utf-8",
                )
                print(f"  [OK] {prefix}_polarity_merged_result.csv")

                # c-TF-IDF on polarity-merged clusters
                print(f"\n  [Polarity-Merged c-TF-IDF keywords "
                      f"(K={kp_opt}+{kn_opt}={total_k})]")
                kw_merged = extract_cluster_keywords_ctfidf(
                    df=pre_df.assign(
                        cluster=opt_merged,
                        polarity=df["polarity"].values,
                    ),
                    labels=opt_merged,
                    text_col="text_processed",
                    top_n=args.top_n_kw,
                )
                kw_merged.to_csv(
                    f"{prefix}_polarity_merged_keywords.csv", index=False
                )
                print(f"  [OK] {prefix}_polarity_merged_keywords.csv")

                # Preview keywords
                all_mcl = sorted(kw_merged["cluster"].unique())
                for cl in all_mcl:
                    cl_row = kw_merged[kw_merged["cluster"] == cl]
                    pol = cl_row["polarity_majority"].iloc[0]
                    kws = ", ".join(cl_row["keyword"].head(7).tolist())
                    size = cl_row["cluster_size"].iloc[0]
                    print(f"    MCl {cl:3d} [{pol:8s}] "
                          f"n={size:5d} | {kws}")

                # Visualizations
                print(f"\n  [Polarity-Merged visualizations]")
                plot_merged_som_heatmap(
                    df, opt_merged, args.som_size, total_k, prefix,
                )
                plot_top_cluster_keywords(
                    kw_merged,
                    top_clusters=min(6, total_k),
                    prefix=f"{prefix}_polarity_merged",
                )
                plot_cluster_distribution(
                    df_merged,
                    prefix=f"{prefix}_polarity_merged",
                )

            # ── 2B: Naive Merge Scan (참고용) ──
            print(f"\n  [2B] Naive Merge Scan (reference)")
            merge_df, naive_dict, Z = find_optimal_merge_k(
                X_eval, labels, pol_arr, som_weights,
                merge_targets=args.merge_targets,
            )
            if not merge_df.empty:
                print(f"  {'K':>4s} {'SI':>8s} {'DBI':>8s} "
                      f"{'CHI':>10s} {'Purity':>8s}")
                print(f"  {'-'*42}")
                for _, row in merge_df.iterrows():
                    print(f"  {int(row['merged_K']):4d} "
                          f"{row['silhouette']:+8.4f} "
                          f"{row['davies_bouldin']:8.4f} "
                          f"{row['calinski_harabasz']:10.2f} "
                          f"{row['purity']:8.4f}")

                merge_df.to_csv(f"{prefix}_naive_merge_scan.csv", index=False)
                plot_merge_analysis(merge_df, prefix)
        else:
            print("  SOM weights not found in model file. Skipping merge.")

    print(f"\n{'=' * 65}")
    print("Complete!")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
