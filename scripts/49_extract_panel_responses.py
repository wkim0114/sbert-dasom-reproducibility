"""
49_extract_panel_responses.py  —  E12-5/6: collect the returned panel workbooks -> panel_responses_r{k}.csv
==========================================================================================================
Reads outputs/E12/panel_returned/E12_panel_workbook_r{k}.xlsx (built by 51), validates each file and writes
outputs/E12/panel_responses_r{k}.csv with the columns the E12-6 spec names:
    item_id, rater, theme_label, coherence, actionability, distinctiveness, order_index  (+ notes)
Validation (per rater; strict by default, --allow-partial writes anyway):
  - file present, marker + hidden rater id (평가표!M1) match the filename, exactly 90 data rows
  - item ids and their order equal E12_5_rater_order_r{k}.csv; Model/City/Polarity cells equal the items file
  - theme_label non-empty after the round-1 typographic normalisation (18_collect_E8_excel rules; N/A-like -> missing)
  - the three scales are integers 1..5 (bool / text / 0 / 6 / 3.5 are rejected and listed)
Prints a per-rater completeness report and every issue (row, item). Atomic writes. No key file is touched.
Usage: python 49_extract_panel_responses.py [--dir D] [--out_dir D] [--raters r1 r2 r3 r4] [--allow-partial]
"""
import os, re, sys, io, argparse
import pandas as pd
from openpyxl import load_workbook

if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
DEFAULT_DIR = os.path.join(OUT, "panel_returned")
ITEMS_CSV = os.path.join(OUT, "E12_5_panel_items.csv")
SHEET = "평가표"; DATA_ROW0 = 4; N_ROWS = 90; HIDDEN_COL = "M"
CITY_MAP = {"NYC": "nyc", "Chicago": "chicago", "LA": "la"}
COL = {"no": 1, "item_id": 2, "model": 3, "city": 4, "polarity": 5, "theme": 8, "coh": 9, "act": 10, "dis": 11, "memo": 12}
DIMS = [("coherence", "coh"), ("actionability", "act"), ("distinctiveness", "dis")]
NA_KEYS = {"na", "none", "null", "nan", ""}


def na_key(label):
    return re.sub(r"[\s/\\#.\-]+", "", label).lower()


def normalize_label(theme):
    """Typographic canonicalisation only (declared in the paper): collapse whitespace runs, normalise spacing around '/'."""
    s = " ".join(str(theme).split())
    return re.sub(r"\s*/\s*", " / ", s)


def read_rater(path, rater, items, order, issues):
    try:
        wb = load_workbook(path, data_only=True)
    except Exception as e:
        issues.append(f"[{rater}] 파일을 열 수 없음: {type(e).__name__}: {e}"); return []
    if SHEET not in wb.sheetnames:
        issues.append(f"[{rater}] sheet '{SHEET}' missing"); return []
    ws = wb[SHEET]
    emb = ws[f"{HIDDEN_COL}1"].value
    if not emb or str(emb).strip() != rater:
        issues.append(f"[{rater}] embedded rater id '{emb}' != filename rater '{rater}' (파일이 뒤바뀌었을 수 있음)")
    if not str(ws[f"{HIDDEN_COL}2"].value or "").startswith("E12-5 panel workbook"):
        issues.append(f"[{rater}] workbook marker (M2) missing — not an original E12-5 workbook")
    if ws[f"{HIDDEN_COL}3"].value != N_ROWS:
        issues.append(f"[{rater}] row-count marker (M3) = {ws[f'{HIDDEN_COL}3'].value}, expected {N_ROWS}")
    if ws.cell(row=DATA_ROW0 + N_ROWS, column=COL["item_id"]).value is not None:
        issues.append(f"[{rater}] more than {N_ROWS} data rows")
    info = items.set_index("item_id")
    expect = order.sort_values("order_index").item_id.astype(int).tolist()
    rows, seen = [], set()
    for i in range(N_ROWS):
        r = DATA_ROW0 + i
        iid = ws.cell(row=r, column=COL["item_id"]).value
        try:
            iid = int(iid)
        except (TypeError, ValueError):
            issues.append(f"[{rater}] row {r}: item id cell damaged ('{iid}')"); continue
        if iid != expect[i]:
            issues.append(f"[{rater}] row {r}: item {iid} out of order (expected {expect[i]})")
        if iid not in info.index:
            issues.append(f"[{rater}] row {r}: unknown item {iid}"); continue
        if iid in seen:
            issues.append(f"[{rater}] row {r}: duplicate item {iid} (would be double-counted)"); continue
        seen.add(iid)
        it = info.loc[iid]
        if str(ws.cell(row=r, column=COL["model"]).value).strip() != str(it["model_code"]) or \
           CITY_MAP.get(str(ws.cell(row=r, column=COL["city"]).value).strip()) != it["city"] or \
           str(ws.cell(row=r, column=COL["polarity"]).value).strip().lower() != it["polarity"]:
            issues.append(f"[{rater}] row {r} (item {iid}): Model/City/Polarity cells altered")
        theme = ws.cell(row=r, column=COL["theme"]).value
        theme = normalize_label(theme) if theme is not None else ""
        if na_key(theme) in NA_KEYS or not re.search(r"[A-Za-z가-힣]", theme):
            if theme:
                issues.append(f"[{rater}] row {r} (item {iid}): theme_label='{theme}' — 유효한 주제 라벨이 아님")
            theme = ""
        if theme == "":
            issues.append(f"[{rater}] row {r} (item {iid}): theme_label 미입력")
        scales = {}
        for dim, key in DIMS:
            v = ws.cell(row=r, column=COL[key]).value
            if v is None or str(v).strip() == "":
                issues.append(f"[{rater}] row {r} (item {iid}): {dim} 미입력"); scales[dim] = None; continue
            try:
                if isinstance(v, bool):
                    raise ValueError
                f = float(v)
                if f != f or f in (float("inf"), float("-inf")) or f != int(f) or not 1 <= int(f) <= 5:
                    raise ValueError
                scales[dim] = int(f)
            except (ValueError, TypeError, OverflowError):
                issues.append(f"[{rater}] row {r} (item {iid}): {dim}='{v}' (1-5 정수 아님)"); scales[dim] = None
        notes = ws.cell(row=r, column=COL["memo"]).value
        rows.append({"item_id": iid, "rater": rater, "theme_label": theme, **scales, "order_index": i + 1,
                     "notes": str(notes).strip() if notes is not None else ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--out_dir", default=OUT)
    ap.add_argument("--raters", nargs="+", default=["r1", "r2", "r3", "r4"])
    ap.add_argument("--allow-partial", action="store_true", help="검증 실패가 있어도 CSV를 기록 (기본: 거부)")
    args = ap.parse_args()
    items = pd.read_csv(ITEMS_CSV, encoding="utf-8-sig")
    n_written = 0
    for rater in args.raters:
        issues = []
        path = os.path.join(args.dir, f"E12_panel_workbook_{rater}.xlsx")
        if not os.path.exists(path):
            print(f"  {rater}: 파일 없음 ({path})"); continue
        order = pd.read_csv(os.path.join(OUT, f"E12_5_rater_order_{rater}.csv"), encoding="utf-8-sig")
        rows = read_rater(path, rater, items, order, issues)
        n_complete = sum(1 for x in rows if x["theme_label"] and all(x[d] is not None for d, _ in DIMS))
        print(f"  {rater}: rows={len(rows)}  complete={n_complete}/{N_ROWS}  issues={len(issues)}")
        for msg in issues[:40]:
            print("     -", msg)
        if len(issues) > 40:
            print(f"     ... (+{len(issues) - 40} more)")
        if issues and not args.allow_partial:
            print(f"  {rater}: 검증 실패 — CSV를 기록하지 않음 (--allow-partial로 강제 가능)")
            continue
        df = pd.DataFrame(rows, columns=["item_id", "rater", "theme_label", "coherence", "actionability",
                                         "distinctiveness", "order_index", "notes"])
        for d, _ in DIMS:
            df[d] = df[d].astype("Int64")      # keeps 3 as '3' (not '3.0') even when a partial file has blanks
        out = os.path.join(args.out_dir, f"panel_responses_{rater}.csv")
        tmp = out + ".tmp"; df.to_csv(tmp, index=False, encoding="utf-8")
        try:
            os.replace(tmp, out)
        except PermissionError:
            print(f"  {rater}: '{out}' 파일이 열려 있어 기록 불가 (임시본 {tmp})"); continue
        n_written += 1
        print(f"  {rater}: wrote {out} ({len(df)} rows)")
    print(f"[49] {n_written}/{len(args.raters)} response files written; next: python 50_panel_aggregate.py")
    sys.exit(0 if n_written == len(args.raters) else 1)


if __name__ == "__main__":
    main()
