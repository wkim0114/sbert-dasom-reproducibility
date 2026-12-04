"""
02_tfidf_vectorizer.py
=======================
SBERT-DASOM Hybrid Pipeline — Step 2A: TF-IDF 벡터화 (베이스라인)
-------------------------------------------------------------------
입력 : hotel_preprocessed.csv
출력 : tfidf_matrix.npz        (scipy sparse matrix)
       tfidf_vocab.csv         (어휘 목록 + IDF 값)
       tfidf_vectorizer.pkl    (재사용용 피클)

설계 근거:
  - sublinear_tf=True  : log(1+tf) → 고빈도 단어 과중 억제
  - ngram_range=(1,2)  : bigram 추가 ("check_in", "front_desk" 등 포착)
  - max_features=5000  : DASOM 입력 차원 제어 (Paper 2 설정 계승)
  - min_df=5           : 희귀 어휘 제거 (노이즈 감소)

실행:
  python 02_tfidf_vectorizer.py --input hotel_preprocessed.csv
"""

import argparse
import pickle
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


# ────────────────────────────────────────────────────────────
#  설정값
# ────────────────────────────────────────────────────────────
CONFIG = {
    "input_file"    : "hotel_preprocessed.csv",
    "output_matrix" : "tfidf_matrix.npz",
    "output_vocab"  : "tfidf_vocab.csv",
    "output_pkl"    : "tfidf_vectorizer.pkl",
    # TF-IDF 파라미터
    "max_features"  : 5000,
    "ngram_range"   : (1, 2),
    "min_df"        : 5,
    "max_df"        : 0.95,
    "sublinear_tf"  : True,
}


def build_tfidf(texts: list, config: dict):
    """TF-IDF 행렬 생성"""
    print(f"\n  파라미터:")
    print(f"    max_features = {config['max_features']}")
    print(f"    ngram_range  = {config['ngram_range']}")
    print(f"    min_df       = {config['min_df']}")
    print(f"    max_df       = {config['max_df']}")
    print(f"    sublinear_tf = {config['sublinear_tf']}")

    vectorizer = TfidfVectorizer(
        max_features = config["max_features"],
        ngram_range  = config["ngram_range"],
        min_df       = config["min_df"],
        max_df       = config["max_df"],
        sublinear_tf = config["sublinear_tf"],
        analyzer     = "word",
        token_pattern= r"[a-zA-Z_][a-zA-Z_]+",   # 언더스코어 포함 토큰 허용
    )

    print("\n  TF-IDF 행렬 생성 중...")
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def analyze_vocab(vectorizer, df: pd.DataFrame):
    """어휘 분석: 극성별 상위 어휘 출력"""
    vocab     = vectorizer.get_feature_names_out()
    idf_vals  = vectorizer.idf_
    matrix    = vectorizer.transform(df["text_processed"].tolist())

    vocab_df = pd.DataFrame({
        "term": vocab,
        "idf" : idf_vals,
    })

    # 극성별 평균 TF-IDF
    pos_idx = df[df["polarity"] == "positive"].index.tolist()
    neg_idx = df[df["polarity"] == "negative"].index.tolist()

    pos_mean = np.asarray(matrix[pos_idx].mean(axis=0)).flatten()
    neg_mean = np.asarray(matrix[neg_idx].mean(axis=0)).flatten()

    vocab_df["tfidf_positive"] = pos_mean
    vocab_df["tfidf_negative"] = neg_mean
    vocab_df["polarity_diff"]  = pos_mean - neg_mean   # 양수 = 긍정 편향

    return vocab_df


def print_top_terms(vocab_df: pd.DataFrame, top_n: int = 20):
    """극성별 대표 어휘 출력 (논문 Table 초안)"""
    print("\n" + "=" * 65)
    print(f"  극성별 상위 {top_n}개 TF-IDF 어휘 (논문 Table 초안)")
    print("=" * 65)

    pos_top = vocab_df.nlargest(top_n, "tfidf_positive")[["term", "tfidf_positive"]]
    neg_top = vocab_df.nlargest(top_n, "tfidf_negative")[["term", "tfidf_negative"]]

    print(f"\n  [긍정(4-5★) 상위 어휘]")
    for i, (_, row) in enumerate(pos_top.iterrows(), 1):
        print(f"    {i:2}. {row['term']:<25} (avg TF-IDF: {row['tfidf_positive']:.4f})")

    print(f"\n  [부정(1-3★) 상위 어휘]")
    for i, (_, row) in enumerate(neg_top.iterrows(), 1):
        print(f"    {i:2}. {row['term']:<25} (avg TF-IDF: {row['tfidf_negative']:.4f})")

    # 긍정/부정 구별력 높은 어휘
    print(f"\n  [긍정 편향 어휘 Top 10] (긍정-부정 TF-IDF 차이 기준)")
    for i, (_, row) in enumerate(vocab_df.nlargest(10, "polarity_diff").iterrows(), 1):
        print(f"    {i:2}. {row['term']:<25} (diff: +{row['polarity_diff']:.4f})")

    print(f"\n  [부정 편향 어휘 Top 10]")
    for i, (_, row) in enumerate(vocab_df.nsmallest(10, "polarity_diff").iterrows(), 1):
        print(f"    {i:2}. {row['term']:<25} (diff: {row['polarity_diff']:.4f})")

    print("=" * 65)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",       default=CONFIG["input_file"])
    parser.add_argument("--max_features",type=int, default=CONFIG["max_features"])
    args = parser.parse_args()
    CONFIG["input_file"]   = args.input
    CONFIG["max_features"] = args.max_features

    t0 = time.time()
    print("=" * 65)
    print("Step 2A : TF-IDF Vectorization (Baseline)")
    print("=" * 65)

    # ── 로드 ──
    print(f"\n[Load] {args.input}")
    df = pd.read_csv(args.input, encoding="utf-8")
    df["text_processed"] = df["text_processed"].fillna("").astype(str)
    texts = df["text_processed"].tolist()
    print(f"  행 수: {len(df):,}")

    # ── TF-IDF ──
    print("\n[TF-IDF 생성]")
    vectorizer, matrix = build_tfidf(texts, CONFIG)

    print(f"\n  행렬 크기: {matrix.shape[0]:,} 문서 × {matrix.shape[1]:,} 어휘")
    print(f"  밀도(density): {matrix.nnz / (matrix.shape[0]*matrix.shape[1]):.4f}")

    # ── 어휘 분석 ──
    print("\n[어휘 분석]")
    vocab_df = analyze_vocab(vectorizer, df)
    print_top_terms(vocab_df, top_n=20)

    # ── 저장 ──
    sp.save_npz(CONFIG["output_matrix"], matrix)
    vocab_df.to_csv(CONFIG["output_vocab"], index=False, encoding="utf-8")
    with open(CONFIG["output_pkl"], "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\n✅ 저장:")
    print(f"   {CONFIG['output_matrix']}  ({matrix.shape})")
    print(f"   {CONFIG['output_vocab']}")
    print(f"   {CONFIG['output_pkl']}")
    print(f"⏱  소요: {time.time()-t0:.1f}초\n")


if __name__ == "__main__":
    main()
