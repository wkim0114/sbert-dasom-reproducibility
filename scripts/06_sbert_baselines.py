# -*- coding: utf-8 -*-
"""
06_sbert_baselines.py
=====================
SBERT 기반 baseline 3개: K-means, HDBSCAN, BERTopic
기존 SBERT 임베딩(.npy)을 로드하여 클러스터링만 수행.

사용법:
  python 06_sbert_baselines.py --set_dir set1
  python 06_sbert_baselines.py --set_dir set2
  python 06_sbert_baselines.py --set_dir set3
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def compute_metrics(X, labels, polarity_arr):
    """SI, DBI, CHI, Purity 계산"""
    unique_labels = np.unique(labels)
    # 노이즈(-1) 제외
    valid_mask = labels >= 0
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask]
    pol_valid = polarity_arr[valid_mask]

    n_clusters = len(set(labels_valid))

    if n_clusters < 2 or n_clusters >= len(X_valid):
        return {
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
            "purity": float("nan"),
            "n_clusters": n_clusters,
            "n_noise": int((~valid_mask).sum()),
            "n_valid": int(valid_mask.sum()),
        }

    # 샘플링 (SI 계산 속도)
    if len(X_valid) > 10000:
        idx = np.random.RandomState(42).choice(len(X_valid), 10000, replace=False)
        si = silhouette_score(X_valid[idx], labels_valid[idx], metric="cosine")
    else:
        si = silhouette_score(X_valid, labels_valid, metric="cosine")

    dbi = davies_bouldin_score(X_valid, labels_valid)
    chi = calinski_harabasz_score(X_valid, labels_valid)

    # Purity
    pol_map = {"positive": 1, "negative": 0}
    pol_int = np.array([pol_map.get(p, 0) for p in pol_valid])
    purity_sum = 0
    for cl in np.unique(labels_valid):
        mask = labels_valid == cl
        if mask.sum() > 0:
            purity_sum += np.bincount(pol_int[mask], minlength=2).max()
    purity = purity_sum / len(labels_valid)

    return {
        "silhouette": round(si, 4),
        "davies_bouldin": round(dbi, 4),
        "calinski_harabasz": round(chi, 2),
        "purity": round(purity, 4),
        "n_clusters": n_clusters,
        "n_noise": int((~valid_mask).sum()),
        "n_valid": int(valid_mask.sum()),
    }


def run_m7_kmeans(X, df):
    """M7: SBERT + K-means (K=10)"""
    print("\n=== M7: SBERT + K-means (K=10) ===")
    t0 = time.time()

    km = KMeans(n_clusters=10, random_state=42, n_init=10, max_iter=300)
    labels = km.fit_predict(X)

    elapsed = time.time() - t0
    metrics = compute_metrics(X, labels, df["polarity"].values)
    metrics["model"] = "M7_sbert_kmeans"
    metrics["time_sec"] = round(elapsed, 1)

    print(f"  SI={metrics['silhouette']:.4f}  DBI={metrics['davies_bouldin']:.4f}  "
          f"CHI={metrics['calinski_harabasz']:.2f}  Purity={metrics['purity']:.4f}  "
          f"K={metrics['n_clusters']}  Time={elapsed:.1f}s")

    df["cluster"] = labels
    return metrics, df


def run_m8_hdbscan(X, df):
    """M8: SBERT + HDBSCAN"""
    print("\n=== M8: SBERT + HDBSCAN ===")
    t0 = time.time()

    import hdbscan
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=100,
        min_samples=10,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    labels = clusterer.fit_predict(X)

    elapsed = time.time() - t0
    n_noise = (labels == -1).sum()
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    print(f"  Clusters: {n_clusters}, Noise: {n_noise} ({n_noise/len(X)*100:.1f}%)")

    metrics = compute_metrics(X, labels, df["polarity"].values)
    metrics["model"] = "M8_sbert_hdbscan"
    metrics["time_sec"] = round(elapsed, 1)

    print(f"  SI={metrics['silhouette']:.4f}  DBI={metrics['davies_bouldin']:.4f}  "
          f"CHI={metrics['calinski_harabasz']:.2f}  Purity={metrics['purity']:.4f}  "
          f"K={metrics['n_clusters']}  Noise={metrics['n_noise']}  Time={elapsed:.1f}s")

    df["cluster"] = labels
    return metrics, df


def run_m9_bertopic(X, df):
    """M9: BERTopic (SBERT + HDBSCAN + c-TF-IDF)"""
    print("\n=== M9: BERTopic ===")
    t0 = time.time()

    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer

    # BERTopic은 텍스트 + 임베딩 모두 필요
    if "text_processed" in df.columns:
        docs = df["text_processed"].fillna("").tolist()
    elif "text" in df.columns:
        docs = df["text"].fillna("").tolist()
    else:
        docs = df.iloc[:, 0].fillna("").tolist()

    # 사전 계산된 SBERT 임베딩 사용 (재계산 방지)
    vectorizer = CountVectorizer(
        stop_words="english",
        min_df=10,
        ngram_range=(1, 2),
    )

    topic_model = BERTopic(
        embedding_model=None,  # 사전 계산된 임베딩 사용
        hdbscan_model=None,    # 기본 HDBSCAN 사용
        vectorizer_model=vectorizer,
        min_topic_size=100,
        nr_topics="auto",
        verbose=False,
    )

    topics, probs = topic_model.fit_transform(docs, embeddings=X)

    elapsed = time.time() - t0

    labels = np.array(topics)
    n_topics = len(set(topics)) - (1 if -1 in topics else 0)
    n_noise = (labels == -1).sum()

    print(f"  Topics: {n_topics}, Noise: {n_noise} ({n_noise/len(X)*100:.1f}%)")

    # 토픽별 키워드 출력
    topic_info = topic_model.get_topic_info()
    print(f"  Topic info:")
    for _, row in topic_info.head(15).iterrows():
        tid = row["Topic"]
        count = row["Count"]
        if tid == -1:
            print(f"    Topic {tid} (noise): n={count}")
        else:
            keywords = topic_model.get_topic(tid)
            kw_str = ", ".join([w for w, _ in keywords[:5]])
            print(f"    Topic {tid}: n={count} | {kw_str}")

    metrics = compute_metrics(X, labels, df["polarity"].values)
    metrics["model"] = "M9_bertopic"
    metrics["time_sec"] = round(elapsed, 1)
    metrics["n_topics"] = n_topics

    print(f"  SI={metrics['silhouette']:.4f}  DBI={metrics['davies_bouldin']:.4f}  "
          f"CHI={metrics['calinski_harabasz']:.2f}  Purity={metrics['purity']:.4f}  "
          f"K={metrics['n_clusters']}  Noise={metrics['n_noise']}  Time={elapsed:.1f}s")

    df["cluster"] = labels

    # 키워드 저장
    kw_rows = []
    for tid in range(n_topics):
        keywords = topic_model.get_topic(tid)
        for rank, (word, score) in enumerate(keywords[:10], 1):
            topic_reviews = df[df["cluster"] == tid]
            pol_majority = topic_reviews["polarity"].mode().iloc[0] if len(topic_reviews) > 0 else "unknown"
            kw_rows.append({
                "topic": tid, "rank": rank, "keyword": word,
                "score": round(score, 5), "polarity_majority": pol_majority,
                "topic_size": len(topic_reviews),
            })
    kw_df = pd.DataFrame(kw_rows)

    return metrics, df, kw_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_dir", type=str, required=True, help="세트 디렉토리 (e.g., set1)")
    args = parser.parse_args()

    set_dir = args.set_dir
    print(f"=" * 60)
    print(f"  SBERT Baselines -- {set_dir}")
    print(f"=" * 60)

    # 데이터 로드
    emb_path = os.path.join(set_dir, "sbert_embeddings_processed.npy")
    meta_path = os.path.join(set_dir, "hotel_preprocessed.csv")

    X = np.load(emb_path).astype(np.float32)
    df = pd.read_csv(meta_path, encoding="utf-8")

    print(f"  Embeddings: {X.shape}")
    print(f"  Reviews: {len(df)}")

    all_metrics = []

    # -- M7: K-means --
    m7_metrics, m7_df = run_m7_kmeans(X.copy(), df.copy())
    all_metrics.append(m7_metrics)
    m7_df.to_csv(os.path.join(set_dir, "M7_sbert_kmeans_result.csv"), index=False)

    # -- M8: HDBSCAN --
    m8_metrics, m8_df = run_m8_hdbscan(X.copy(), df.copy())
    all_metrics.append(m8_metrics)
    m8_df.to_csv(os.path.join(set_dir, "M8_sbert_hdbscan_result.csv"), index=False)

    # -- M9: BERTopic --
    try:
        m9_metrics, m9_df, m9_kw = run_m9_bertopic(X.copy(), df.copy())
        all_metrics.append(m9_metrics)
        m9_df.to_csv(os.path.join(set_dir, "M9_bertopic_result.csv"), index=False)
        m9_kw.to_csv(os.path.join(set_dir, "M9_bertopic_keywords.csv"), index=False)
    except Exception as e:
        print(f"  BERTopic failed: {e}")
        all_metrics.append({"model": "M9_bertopic", "error": str(e)})

    # -- 결과 저장 --
    metrics_df = pd.DataFrame(all_metrics)
    out_path = os.path.join(set_dir, "sbert_baseline_metrics.csv")
    metrics_df.to_csv(out_path, index=False)

    print(f"\n{'=' * 60}")
    print(f"  Results saved: {out_path}")
    cols = ["model", "silhouette", "davies_bouldin", "calinski_harabasz", "purity", "n_clusters"]
    available_cols = [c for c in cols if c in metrics_df.columns]
    print(metrics_df[available_cols].to_string(index=False))
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
