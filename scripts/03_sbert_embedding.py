"""
03_sbert_embedding.py
======================
SBERT-DASOM Hybrid Pipeline — Step 2B: SBERT 임베딩 생성
----------------------------------------------------------
입력 : hotel_preprocessed.csv
출력 : sbert_embeddings.npy     (shape: N × 384 또는 N × 768)
       sbert_config.json        (임베딩 설정 기록)

모델 선택:
  - all-MiniLM-L6-v2   → 384d, 빠름  (권장: 20,000건 GPU ~2분)
  - all-mpnet-base-v2  → 768d, 정확  (GPU ~5분)
  - paraphrase-MiniLM-L6-v2 → 384d, 감성 태스크에 강점

입력 텍스트 전략:
  - text_processed (전처리 완료본) 사용 → 불필요 어휘 제거 후 임베딩
  - 또는 text_clean (원문 정제본) 사용 → SBERT 문맥 정보 최대 활용
  → 본 스크립트는 두 가지 모두 생성하여 Ablation 비교 가능하게 구성

실행:
  python 03_sbert_embedding.py --input hotel_preprocessed.csv --model all-MiniLM-L6-v2
"""

import argparse
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ────────────────────────────────────────────────────────────
#  설정값
# ────────────────────────────────────────────────────────────
CONFIG = {
    "input_file"        : "hotel_preprocessed.csv",
    # 모델 옵션
    "model_name"        : "all-MiniLM-L6-v2",     # 기본값 (빠름)
    # "model_name"      : "all-mpnet-base-v2",     # 정밀도 우선
    # 배치 크기 (GPU VRAM에 따라 조정)
    "batch_size"        : 256,                     # 8GB VRAM 기준, 4GB면 128
    # 입력 텍스트 컬럼
    "text_col_processed": "text_processed",        # 전처리 완료본
    "text_col_clean"    : "text_clean",            # 원문 정제본 (비교용)
    # 출력
    "output_processed"  : "sbert_embeddings_processed.npy",
    "output_clean"      : "sbert_embeddings_clean.npy",
    "output_config"     : "sbert_config.json",
    # 최대 토큰 길이 (SBERT 기본 256 또는 512)
    "max_seq_length"    : 256,
}


def check_gpu():
    """GPU 환경 확인 및 출력"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {gpu_name}  ({vram_gb:.1f} GB VRAM)")
        return "cuda"
    else:
        print("  ⚠️  GPU 없음 → CPU 모드 (20,000건 기준 약 20–40분)")
        return "cpu"


def generate_embeddings(
    texts: list,
    model: SentenceTransformer,
    batch_size: int = 256,
    desc: str = "임베딩 생성",
) -> np.ndarray:
    """배치 단위 임베딩 생성 (진행바 포함)"""
    all_embeddings = []

    for i in tqdm(
        range(0, len(texts), batch_size),
        desc=f"  {desc}",
        ncols=80,
    ):
        batch = texts[i : i + batch_size]
        emb   = model.encode(
            batch,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,   # 코사인 유사도 사용 시 정규화
        )
        all_embeddings.append(emb)

    return np.vstack(all_embeddings)


def print_embedding_stats(embeddings: np.ndarray, label: str):
    """임베딩 기본 통계"""
    print(f"\n  [{label}]")
    print(f"    Shape     : {embeddings.shape}")
    print(f"    dtype     : {embeddings.dtype}")
    print(f"    평균 norm : {np.linalg.norm(embeddings, axis=1).mean():.4f}")
    print(f"    차원 mean : {embeddings.mean():.4f} ± {embeddings.std():.4f}")

    # 코사인 유사도 샘플 (긍정-긍정 vs 긍정-부정)
    # 전체 계산 대신 샘플 100쌍
    if len(embeddings) >= 200:
        sample_a = embeddings[:100]
        sample_b = embeddings[100:200]
        sims = (sample_a * sample_b).sum(axis=1)
        print(f"    샘플 코사인 유사도 (100쌍 평균): {sims.mean():.4f}")


def similarity_sanity_check(embeddings: np.ndarray, df: pd.DataFrame, n: int = 3):
    """유사도 상식 검증: 같은 극성끼리 더 유사한지 확인"""
    print("\n  [유사도 상식 검증]")
    pos_emb = embeddings[df["polarity"].values == "positive"]
    neg_emb = embeddings[df["polarity"].values == "negative"]

    # 랜덤 긍정 → 가장 유사한 5개가 대부분 긍정인지
    np.random.seed(42)
    query_idx = np.random.choice(len(pos_emb), n, replace=False)

    for i, qi in enumerate(query_idx, 1):
        query   = pos_emb[qi]
        # 전체 임베딩과 코사인 유사도
        all_emb = embeddings
        sims    = (all_emb * query).sum(axis=1)
        top5    = np.argsort(sims)[::-1][1:6]  # 자기 자신 제외
        top5_pol= df["polarity"].values[top5]
        pos_cnt = (top5_pol == "positive").sum()
        print(f"    쿼리 {i} (긍정): 상위 5개 중 긍정 {pos_cnt}개 / 부정 {5-pos_cnt}개")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",     default=CONFIG["input_file"])
    parser.add_argument("--model",     default=CONFIG["model_name"])
    parser.add_argument("--batch",     type=int, default=CONFIG["batch_size"])
    parser.add_argument("--max_len",   type=int, default=CONFIG["max_seq_length"])
    parser.add_argument("--skip_clean", action="store_true",
                        help="text_clean 임베딩 생성 건너뜀 (시간 절약)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 65)
    print("Step 2B : SBERT Embedding Generation")
    print("=" * 65)

    # ── GPU 확인 ──
    print("\n[환경 확인]")
    device = check_gpu()

    # ── 데이터 로드 ──
    print(f"\n[Load] {args.input}")
    df = pd.read_csv(args.input, encoding="utf-8")
    df["text_processed"] = df["text_processed"].fillna("").astype(str)
    df["text_clean"]     = df["text_clean"].fillna("").astype(str)
    print(f"  행 수: {len(df):,}")

    # ── 모델 로드 ──
    print(f"\n[Model] {args.model} 로드 중...")
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = args.max_len
    emb_dim = model.get_sentence_embedding_dimension()
    print(f"  임베딩 차원: {emb_dim}d")
    print(f"  최대 토큰 길이: {args.max_len}")
    print(f"  배치 크기: {args.batch}")

    # ── 임베딩 생성 A: text_processed (전처리 완료본) ──
    print(f"\n[임베딩 A] text_processed (전처리 완료본) — DASOM 주 입력")
    texts_proc = df["text_processed"].tolist()
    t1 = time.time()
    emb_processed = generate_embeddings(
        texts_proc, model, args.batch, desc="text_processed"
    )
    t_proc = time.time() - t1
    print(f"  소요: {t_proc:.1f}초 ({t_proc/len(df)*1000:.1f}ms/건)")
    print_embedding_stats(emb_processed, "text_processed 임베딩")
    np.save(CONFIG["output_processed"], emb_processed)
    print(f"  ✅ 저장: {CONFIG['output_processed']}")

    # ── 임베딩 생성 B: text_clean (원문 정제본, Ablation용) ──
    if not args.skip_clean:
        print(f"\n[임베딩 B] text_clean (원문 정제본) — Ablation 비교용")
        texts_clean = df["text_clean"].tolist()
        t2 = time.time()
        emb_clean = generate_embeddings(
            texts_clean, model, args.batch, desc="text_clean"
        )
        t_clean = time.time() - t2
        print(f"  소요: {t_clean:.1f}초")
        print_embedding_stats(emb_clean, "text_clean 임베딩")
        np.save(CONFIG["output_clean"], emb_clean)
        print(f"  ✅ 저장: {CONFIG['output_clean']}")

    # ── 유사도 검증 ──
    print("\n[유사도 상식 검증]")
    similarity_sanity_check(emb_processed, df, n=3)

    # ── 설정 저장 ──
    config_record = {
        "model_name"      : args.model,
        "embedding_dim"   : int(emb_dim),
        "max_seq_length"  : args.max_len,
        "batch_size"      : args.batch,
        "n_samples"       : len(df),
        "normalize"       : True,
        "text_col_used"   : "text_processed",
        "output_processed": CONFIG["output_processed"],
        "output_clean"    : CONFIG["output_clean"] if not args.skip_clean else "skipped",
        "elapsed_sec"     : round(time.time() - t0, 1),
    }
    with open(CONFIG["output_config"], "w") as f:
        json.dump(config_record, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 설정 저장: {CONFIG['output_config']}")
    print(f"⏱  총 소요: {time.time()-t0:.1f}초\n")

    print("─" * 65)
    print("다음 단계:")
    print("  python 04_dasom.py --tfidf tfidf_matrix.npz")
    print("  python 04_dasom.py --sbert sbert_embeddings_processed.npy")
    print("─" * 65)


if __name__ == "__main__":
    main()
