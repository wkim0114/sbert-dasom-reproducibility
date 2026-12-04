"""
01_preprocessing.py
====================
SBERT-DASOM Hybrid Pipeline — Step 1: 텍스트 전처리
------------------------------------------------------
입력 : hotel_sample_20000.csv  (columns: datetime, rating, polarity, text, word_count)
출력 : hotel_preprocessed.csv  (+ text_clean, text_processed, token_count 컬럼 추가)

처리 순서:
  1) 기본 정제  : URL/HTML/이메일/특수문자 제거, 축약형 확장
  2) 부정어 처리: "not clean" → "not_clean" (단어 의미 보존)
  3) spaCy      : 표제어 추출, 품사 필터(NOUN/ADJ/VERB/ADV), 불용어 제거
  4) 도메인 불용어 제거: 호텔 리뷰 편재어(hotel, room, stay 등) 제거

실행 예시:
  python 01_preprocessing.py --input hotel_sample_20000.csv --output hotel_preprocessed.csv
"""

import re
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import spacy
from tqdm import tqdm


# ────────────────────────────────────────────────────────────
#  설정값
# ────────────────────────────────────────────────────────────
CONFIG = {
    "input_file"  : "hotel_sample_20000.csv",
    "output_file" : "hotel_preprocessed.csv",
    "spacy_model" : "en_core_web_sm",    # 정확도 우선 시 en_core_web_lg
    "min_word_len": 2,
    "min_tokens"  : 3,                   # 전처리 후 토큰 수 미달 행 제거
    "batch_size"  : 512,
}

# ────────────────────────────────────────────────────────────
#  도메인 맞춤 불용어 (호텔 편재어 — 변별력 낮은 단어)
# ────────────────────────────────────────────────────────────
HOTEL_STOPWORDS = {
    # 장소/숙박 편재어
    "hotel", "hotels", "room", "rooms", "stay", "stayed", "staying",
    "night", "nights", "check", "checkin", "checkout",
    "guest", "guests", "visit", "visited", "visiting",
    # 시간
    "day", "days", "week", "time", "year", "month",
    # 일반 동사 (의미 약함)
    "get", "got", "go", "went", "come", "came",
    "make", "made", "know", "think", "want", "need", "use",
    # 광범위 형용사
    "good", "great", "nice", "bad", "okay", "ok",
    # 리뷰 메타 표현
    "would", "recommend", "definitely", "overall",
    "experience", "place", "area", "way",
    # 기타 고빈도 무의미 어휘
    "also", "really", "very", "just", "even",
    "still", "back", "little", "lot", "quite", "pretty",
}


# ────────────────────────────────────────────────────────────
#  Step 1-A : 축약형 확장
# ────────────────────────────────────────────────────────────
CONTRACTION_MAP = {
    r"can't"   : "can not",  r"cannot"   : "can not",
    r"won't"   : "will not", r"n't\b"    : " not",
    r"didn't"  : "did not",  r"wasn't"   : "was not",
    r"isn't"   : "is not",   r"aren't"   : "are not",
    r"doesn't" : "does not", r"don't"    : "do not",
    r"wouldn't": "would not",r"couldn't" : "could not",
    r"shouldn't":"should not",r"weren't" : "were not",
    r"haven't" : "have not", r"hasn't"   : "has not",
    r"hadn't"  : "had not",
}

def expand_contractions(text: str) -> str:
    for pattern, replacement in CONTRACTION_MAP.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ────────────────────────────────────────────────────────────
#  Step 1-B : 부정어 처리
# ────────────────────────────────────────────────────────────
def handle_negation(text: str) -> str:
    """
    부정어 + 다음 단어를 언더스코어로 연결
    예: "not clean" → "not_clean", "never helpful" → "never_helpful"
    """
    text = re.sub(
        r'\b(not|no|never|without)\s+([a-zA-Z]+)',
        lambda m: f"{m.group(1)}_{m.group(2)}",
        text, flags=re.IGNORECASE
    )
    return text


# ────────────────────────────────────────────────────────────
#  Step 1-C : 기본 정제
# ────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub(r'http\S+|www\.\S+', ' ', text)          # URL
    text = re.sub(r'<.*?>',             ' ', text)          # HTML
    text = re.sub(r'\S+@\S+',           ' ', text)          # 이메일
    text = re.sub(r'(\w)-(\w)',         r'\1_\2', text)     # 하이픈 연결어 보존
    text = re.sub(r'[^a-zA-Z0-9_\s]',  ' ', text)          # 나머지 특수문자
    text = re.sub(r'\s+',               ' ', text).strip()
    return text


# ────────────────────────────────────────────────────────────
#  Step 2 : spaCy 전처리 (표제어 + 품사 필터 + 불용어)
# ────────────────────────────────────────────────────────────
ALLOWED_POS = {"NOUN", "ADJ", "VERB", "ADV"}

def spacy_process(texts: list, nlp, min_len: int = 2, batch_size: int = 512) -> list:
    processed = []
    for doc in tqdm(
        nlp.pipe(texts, batch_size=batch_size),
        total=len(texts),
        desc="  spaCy 처리",
        ncols=80,
    ):
        tokens = []
        for tok in doc:
            t = tok.text.lower()

            # 부정어 연결 토큰 → 그대로 보존
            if t.startswith(("not_", "no_", "never_", "without_")):
                tokens.append(t)
                continue

            # 기본 필터
            if tok.is_space or len(t) < min_len:
                continue
            if not re.match(r'^[a-zA-Z_]+$', t):
                continue

            lemma = tok.lemma_.lower()

            # 품사 필터
            if tok.pos_ not in ALLOWED_POS:
                continue

            # 불용어
            if tok.is_stop or lemma in HOTEL_STOPWORDS or t in HOTEL_STOPWORDS:
                continue

            if len(lemma) >= min_len:
                tokens.append(lemma)

        processed.append(" ".join(tokens))
    return processed


# ────────────────────────────────────────────────────────────
#  전처리 통계 출력
# ────────────────────────────────────────────────────────────
def print_stats(df: pd.DataFrame):
    print("\n" + "=" * 65)
    print("전처리 결과 통계")
    print("=" * 65)
    print(f"  최종 데이터: {len(df):,}건\n")

    print("  [별점별 원문 → 처리후 평균 단어 수]")
    grp = df.groupby("rating")[["word_count","token_count"]].mean().round(1)
    grp.columns = ["원문 평균", "처리후 평균"]
    print(grp.to_string())
    print()

    print("  [처리후 토큰 수 구간 분포]")
    bins   = [0, 5, 10, 20, 50, 100, 9999]
    labels = ["1-5", "6-10", "11-20", "21-50", "51-100", "100+"]
    df["tgrp"] = pd.cut(df["token_count"], bins=bins, labels=labels)
    tg = df["tgrp"].value_counts().sort_index()
    for k, v in tg.items():
        print(f"    {k:>8}토큰: {v:>6,}건  ({v/len(df)*100:.1f}%)")
    print("=" * 65)


def print_samples(df: pd.DataFrame, n: int = 5):
    print("\n" + "=" * 65)
    print("전처리 전/후 비교 샘플")
    print("=" * 65)
    for _, row in df.sample(n, random_state=42).iterrows():
        print(f"\n  [{row['rating']}★ / {row['polarity']}]")
        print(f"  원문  : {str(row['text'])[:110]}")
        print(f"  처리후: {str(row['text_processed'])[:110]}")
        print(f"  단어수: {row['word_count']} → {row['token_count']} tokens")
    print("=" * 65)


# ────────────────────────────────────────────────────────────
#  main
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default=CONFIG["input_file"])
    parser.add_argument("--output", default=CONFIG["output_file"])
    parser.add_argument("--model",  default=CONFIG["spacy_model"])
    parser.add_argument("--batch",  type=int, default=CONFIG["batch_size"])
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 65)
    print("Step 1 : Preprocessing Pipeline")
    print("=" * 65)

    # ── 로드 ──
    print(f"\n[Load] {args.input}")
    df = pd.read_csv(args.input, encoding="utf-8")
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    print(f"  유효 행: {len(df):,}")

    # ── 텍스트 정제 ──
    print("\n[1/3] 텍스트 정제 (축약형 확장 + 부정어 처리 + 특수문자 제거)")
    texts = df["text"].tolist()
    texts = [expand_contractions(t) for t in tqdm(texts, desc="  축약형 확장", ncols=80)]
    texts = [handle_negation(t)      for t in tqdm(texts, desc="  부정어 처리", ncols=80)]
    texts = [clean_text(t)           for t in tqdm(texts, desc="  특수문자 제거", ncols=80)]
    df["text_clean"] = texts

    # ── spaCy ──
    print(f"\n[2/3] spaCy 처리 (모델: {args.model})")
    nlp = spacy.load(args.model, disable=["parser", "ner"])
    df["text_processed"] = spacy_process(
        df["text_clean"].tolist(), nlp,
        min_len=CONFIG["min_word_len"],
        batch_size=args.batch,
    )
    df["token_count"] = df["text_processed"].apply(lambda x: len(x.split()))

    # ── 최소 토큰 필터 ──
    print(f"\n[3/3] 최소 토큰({CONFIG['min_tokens']}) 미만 행 제거")
    before = len(df)
    df = df[df["token_count"] >= CONFIG["min_tokens"]].reset_index(drop=True)
    print(f"  제거: {before - len(df)}건 → 최종 {len(df):,}건")

    # ── 출력 ──
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"\n[DONE] saved: {args.output}  ({len(df):,})")

    try:
        print_samples(df, n=5)
    except UnicodeEncodeError:
        print("\n(샘플 출력 생략: 콘솔 인코딩 제한)")
    print_stats(df)

    print(f"Time: {time.time()-t0:.1f}s\n")


if __name__ == "__main__":
    main()
