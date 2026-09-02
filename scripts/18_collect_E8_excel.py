"""
18_collect_E8_excel.py  —  E8 (R3-M8): collect filled rater workbooks -> E8_ratings_filled.csv
==============================================================================================
Reads the 4 returned Excel workbooks (built by 17_build_E8_excel.py), validates them,
and writes the combined CSV that 13_human_eval_prep.py --analyze expects:
  columns: rater, city, cluster, polarity, theme_label,
           coherence_1to5, actionability_1to5, distinctiveness_1to5, notes

Validation (strict by default; --allow-partial to override):
  - every rater file present, 30 rows each
  - theme_label non-empty; three scales integer 1..5
  - rater id embedded in 평가표!M1 matches the filename
Atomic write (tmp + os.replace). Prints a per-rater completeness report.

Usage:
  python 18_collect_E8_excel.py                # outputs/E8_excel -> outputs/E8_ratings_filled.csv
  python 18_collect_E8_excel.py --dir D --out F [--allow-partial]
Then run:  13_human_eval_prep.py --analyze
"""
import argparse
import os
import re
import sys
import io
import pandas as pd
from openpyxl import load_workbook

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
DEFAULT_DIR = os.path.join(BASE, "outputs", "E8_excel")
DEFAULT_OUT = os.path.join(BASE, "outputs", "E8_ratings_filled.csv")

RATERS = ["author1", "author2", "author3", "hotel_prof"]
CITY_MAP = {"NYC": "nyc", "Chicago": "chicago", "LA": "la"}
DATA_ROW0, N_ROWS = 4, 30
SHEET = "평가표"
DIMS = ["coherence_1to5", "actionability_1to5", "distinctiveness_1to5"]
# labels that pandas' read_csv would coerce to NaN (killing Fleiss kappa) or that
# are not a real theme label — treated as missing so the rater is asked again.
# Matched on a key with whitespace/slash/#/./- stripped, so "N/A", "n / a",
# "#N/A", "N.A.", "-" are all caught regardless of typography.
NA_KEYS = {"na", "none", "null", "nan", ""}


def na_key(label):
    return re.sub(r"[\s/\\#.\-]+", "", label).lower()


def normalize_label(theme):
    """Typographic canonicalization ONLY (declared in the paper): collapse all
    whitespace runs (incl. Alt+Enter newlines, tabs, ideographic spaces) to one
    space, and normalize spacing around '/' so free-typed 'Bed Bugs/Pests'
    matches the dropdown's 'Bed Bugs / Pests'. No semantic merging."""
    s = " ".join(str(theme).split())
    s = re.sub(r"\s*/\s*", " / ", s)
    return s


def read_rater(path, rater, issues):
    try:
        wb = load_workbook(path, data_only=True)
    except Exception as e:
        issues.append(f"[{rater}] 파일을 열 수 없음 (손상되었거나 .xlsx가 아님): {type(e).__name__}: {e}")
        return []
    if SHEET not in wb.sheetnames:
        issues.append(f"[{rater}] sheet '{SHEET}' missing"); return []
    ws = wb[SHEET]
    embedded = ws["M1"].value
    if not embedded or not str(embedded).strip():
        issues.append(f"[{rater}] 평가표!M1의 평가자 ID가 비어 있음 — 원본 워크북이 아닐 수 있음")
    elif str(embedded).strip() != rater:
        issues.append(f"[{rater}] embedded rater id '{embedded}' != filename rater '{rater}' "
                      f"(파일이 뒤바뀌었을 수 있음)")
    rows = []
    for i in range(N_ROWS):
        r = DATA_ROW0 + i
        city_disp = ws.cell(row=r, column=2).value
        city = CITY_MAP.get(str(city_disp).strip() if city_disp else "", None)
        cluster = ws.cell(row=r, column=3).value
        polarity = str(ws.cell(row=r, column=4).value or "").strip().lower()
        theme = ws.cell(row=r, column=7).value
        theme = normalize_label(theme) if theme is not None else ""
        if na_key(theme) in NA_KEYS:
            if theme:
                issues.append(f"[{rater}] row {r} ({city_disp} c{cluster}): theme_label='{theme}' — "
                              f"유효한 주제 라벨이 아님 (실제 라벨 입력 필요)")
            theme = ""
        scales = []
        for j, dim in zip((8, 9, 10), DIMS):
            v = ws.cell(row=r, column=j).value
            if v is None or str(v).strip() == "":
                issues.append(f"[{rater}] row {r} ({city_disp} c{cluster}): {dim} 미입력")
                scales.append(None); continue
            try:
                if isinstance(v, bool):   # pasted TRUE/FALSE would coerce to 1/0
                    raise ValueError
                f = float(v)
                if f != int(f) or not 1 <= int(f) <= 5:
                    raise ValueError
                scales.append(int(f))
            except (ValueError, TypeError):
                issues.append(f"[{rater}] row {r} ({city_disp} c{cluster}): {dim}='{v}' (1-5 정수 아님)")
                scales.append(None)
        if city is None or cluster is None:
            issues.append(f"[{rater}] row {r}: city/cluster 셀 손상 ('{city_disp}'/'{cluster}')")
            continue
        if theme == "":
            issues.append(f"[{rater}] row {r} ({city_disp} c{cluster}): theme_label 미입력")
        notes = ws.cell(row=r, column=11).value
        rows.append({"rater": rater, "city": city, "cluster": int(cluster), "polarity": polarity,
                     "theme_label": theme,
                     **dict(zip(DIMS, scales)),
                     "notes": str(notes).strip() if notes is not None else ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--allow-partial", action="store_true",
                    help="검증 실패가 있어도 CSV를 기록 (기본: 거부)")
    args = ap.parse_args()

    all_rows, issues, missing_files = [], [], []
    for rater in RATERS:
        path = os.path.join(args.dir, f"E8_rating_workbook_{rater}.xlsx")
        if not os.path.exists(path):
            missing_files.append(rater)
            issues.append(f"[{rater}] 파일 없음: {path}")
            continue
        rows = read_rater(path, rater, issues)
        n_complete = sum(1 for x in rows
                         if x["theme_label"] and all(x[d] is not None for d in DIMS))
        print(f"  {rater:<11} rows={len(rows):>2}  complete={n_complete:>2}/30")
        all_rows.extend(rows)

    print(f"\n[collect] issues: {len(issues)}")
    for msg in issues[:40]:
        print("   -", msg)
    if len(issues) > 40:
        print(f"   ... (+{len(issues) - 40} more)")

    if issues and not args.allow_partial:
        print("\n[collect] 검증 실패 — CSV를 기록하지 않았습니다. "
              "미입력을 채우거나 --allow-partial로 강제 기록하세요.")
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    tmp = args.out + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    try:
        os.replace(tmp, args.out)
    except PermissionError:
        print(f"\n[collect] '{args.out}' 파일이 다른 프로그램(Excel 등)에서 열려 있어 "
              f"기록할 수 없습니다. 닫고 다시 실행하세요. (임시본: {tmp})")
        sys.exit(1)
    print(f"\n[collect] wrote {args.out}  ({len(df)} rows = "
          f"{df['rater'].nunique() if len(df) else 0} raters x 30 clusters expected 120)")
    print("[collect] next:  python 13_human_eval_prep.py --analyze")


if __name__ == "__main__":
    main()
