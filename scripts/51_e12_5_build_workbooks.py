"""
51_e12_5_build_workbooks.py  —  E12-5 step 7 (revised 2026-10-28, E12-B ③): blind-panel rating workbooks (xlsx)
================================================================================================================
Replaces the docx step. Re-uses the round-1 generator (17_build_E8_excel.py) layout, colour rules, theme-label
dropdown, card sheets and protection, adapted to the approved round-2 design:
  * 90 items per rater (E12_5_panel_items.csv), presented in the rater's counterbalanced order
    (E12_5_rater_order_r{k}.csv); block boundaries (main / boundary) are NOT shown; raters are r1..r4 (no names).
  * 평가표 columns: No · Item ID · Model (A/B) · City · Polarity · Top-15 Keywords · 카드 link · Theme Label ·
    Coherence · Actionability · Distinctiveness · 메모.  cluster_id and set_type are never written.
  * Top-15 keywords regenerated from the SAME keyword sources as 36 (E0 primary keyword CSV / U3 AF c-TF-IDF top-15)
    by matching each item's stored top-10 string — the blind key file (E12_5_key.csv) is NEVER read.
  * Card sheets per city: one card per item ("대표 리뷰 8건", PII-masked v4 texts), back-link to the rating row.
  * 안내: round-1 text + the four round-2 changes + a 10-minute break after item 45 (row 45 marked).
    Scale definitions are verbatim round-1.
  * _labels (hidden): the 20 candidates from E12_5_label_candidates.csv (= label_candidates.csv from Claude AI).
Outputs: outputs/E12/panel_workbooks/E12_panel_workbook_r{1..4}.xlsx, README_배포안내.md;
         E12_5_panel_items.csv gains column top15_keywords (all other columns byte-identical).
Self-test (--test, also run after building): 90 rows in rater order, Model/City/Polarity consistent with the items
file, no cluster/set_type leakage, card links and back-links resolve, validations and protection in place,
hidden rater id, 20 labels, no e-mail / phone pattern in any card text, review texts identical to the items file.
Collection: scripts/49_extract_panel_responses.py -> outputs/E12/panel_responses_r{k}.csv -> 50_panel_aggregate.py.
"""
import os, sys, re, argparse, importlib.util
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.workbook.protection import WorkbookProtection
from openpyxl.worksheet.hyperlink import Hyperlink

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
WB_DIR = os.path.join(OUT, "panel_workbooks")
ITEMS_CSV = os.path.join(OUT, "E12_5_panel_items.csv")
LABELS_CSV = os.path.join(OUT, "E12_5_label_candidates.csv")
CITIES = ["nyc", "chicago", "la"]
CITY_DISPLAY = {"nyc": "NYC", "chicago": "Chicago", "la": "LA"}
RATERS = ["r1", "r2", "r3", "r4"]
N_ROWS = 90
DATA_ROW0 = 4
BREAK_AFTER = 45
KOR = "Malgun Gothic"
HEADERS = ["No", "Item ID", "Model", "City", "Polarity", "Top-15 Keywords", "카드",
           "Theme Label", "Coherence\n(1-5)", "Actionability\n(1-5)", "Distinctiveness\n(1-5)", "메모 (선택)"]
COL = {h: i + 1 for i, h in enumerate(["no", "item_id", "model", "city", "polarity", "kw", "card",
                                        "theme", "coh", "act", "dis", "memo"])}
HIDDEN_COL = "M"          # M1 = rater id (machine-readable, as in round 1), M2 = file marker, M3 = n items
MARKER = "E12-5 panel workbook v1 (2026-10-28)"

NAVY = "1F3864"; GOLD_IN = "FFF2CC"; RED_BLANK = "F8CBAD"; BAND = "EEF3FA"; BREAK_FILL = "E2F0D9"
POS_TXT, NEG_TXT = "1E7B34", "C0392B"; POS_FILL, NEG_FILL = "E2EFDA", "FBE2DD"
THIN = Side(style="thin", color="BFBFBF"); BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
ILLEGAL = re.compile(r"[\000-\010]|[\013-\014]|[\016-\037]")
RX_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
RX_PHONE = re.compile(r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}")


def clean(txt):
    return ILLEGAL.sub("", str(txt))


def set_text(ws, row, col, value, **style):
    c = ws.cell(row=row, column=col, value=clean(value) if isinstance(value, str) else value)
    if isinstance(value, str) and value.startswith("="):
        c.data_type = "s"
    for k, v in style.items():
        setattr(c, k, v)
    return c


def load_labels():
    lab = pd.read_csv(LABELS_CSV, encoding="utf-8-sig")["label"].dropna().astype(str).str.strip().tolist()
    assert len(lab) == 20 and len(set(lab)) == 20, f"expected 20 distinct labels, got {len(lab)}"
    return lab


# ── top-15 regeneration (no key file involved) ─────────────────────────────────────────────────────
def regenerate_top15(items):
    """Candidate keyword lists for every (city, cluster_id) of BOTH models come from the same sources 36 used; an
    item is matched by its stored top-10 string, so its 15-keyword list follows without consulting the blind key."""
    # tripwire (review fix): any attempt to open the blind key while the keyword tables are rebuilt raises
    import builtins, numpy as _np
    _open, _read_csv, _np_load = builtins.open, pd.read_csv, _np.load

    def _guard(fn):
        def w(path, *a, **k):
            if "E12_5_key" in str(path).replace("\\", "/"):
                raise PermissionError("blind key must not be read during top-15 regeneration")
            return fn(path, *a, **k)
        return w
    builtins.open, pd.read_csv, _np.load = _guard(_open), _guard(_read_csv), _guard(_np_load)
    try:
        spec = importlib.util.spec_from_file_location("m36", os.path.join(BASE, "scripts", "36_e12_5_exemplars.py"))
        m36 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m36)
        tables = {(model, city): m36.load_model(model, city)[3] for model in ("M6PM", "AF") for city in CITIES}
    finally:
        builtins.open, pd.read_csv, _np.load = _open, _read_csv, _np_load
    cand = {}
    for model in ("M6PM", "AF"):
        for city in CITIES:
            kw = tables[(model, city)]
            for c, g in kw.groupby("cluster"):
                g = g.sort_values("rank")
                words = g.keyword.astype(str).tolist()
                assert len(words) >= 15, f"{city} cluster {c}: only {len(words)} keywords"
                key = (city, int(c), ", ".join(words[:10]))
                val = ", ".join(words[:15])
                assert cand.get(key, val) == val, f"ambiguous top-10 -> top-15 for {key}"
                cand[key] = val
    out = []
    for _, r in items.iterrows():
        key = (r["city"], int(r["cluster_id"]), r["top10_keywords"])
        if key not in cand:
            raise KeyError(f"item {r['item_id']}: stored top-10 not found among regenerated keyword lists")
        out.append(cand[key])
    return out


def ensure_top15(items):
    if "top15_keywords" in items.columns and items["top15_keywords"].notna().all():
        return items
    before = items.copy()
    top15 = regenerate_top15(items)
    items = items.drop(columns=[c for c in ["top15_keywords"] if c in items.columns])
    pos = list(items.columns).index("top10_keywords") + 1
    items.insert(pos, "top15_keywords", top15)
    assert all(t.startswith(s) for s, t in zip(items.top10_keywords, items.top15_keywords))
    old_cols = [c for c in before.columns if c != "top15_keywords"]
    assert items[old_cols].equals(before[old_cols]), "regeneration must not alter any existing column"
    tmp = ITEMS_CSV + ".tmp"
    items.to_csv(tmp, index=False, encoding="utf-8-sig")
    try:
        os.replace(tmp, ITEMS_CSV)
    except PermissionError:
        raise SystemExit(f"[51] {ITEMS_CSV} is open in another program (Excel?) — close it and rerun (tmp: {tmp})")
    print(f"[51] top15_keywords added to {os.path.basename(ITEMS_CSV)} (90 rows; other columns value-identical)")
    return items


# ── sheets ─────────────────────────────────────────────────────────────────────────────────────────
def build_labels_sheet(wb, labels):
    ws = wb.create_sheet("_labels")
    ws["A1"] = "theme_label_candidates"
    for i, lab in enumerate(labels, start=2):
        ws.cell(row=i, column=1, value=lab)
    ws.sheet_state = "hidden"
    ws.protection.sheet = True
    wb.defined_names["theme_labels"] = DefinedName("theme_labels", attr_text=f"'_labels'!$A$2:$A${1 + len(labels)}")


def build_instructions(wb, rater):
    ws = wb.create_sheet("안내", 0)
    ws.sheet_properties.tabColor = "808080"
    ws.column_dimensions["A"].width = 4
    for col, w in zip("BCDEFGH", (22, 14, 12, 14, 34, 14, 16)):
        ws.column_dimensions[col].width = w

    def line(r, text, size=11, bold=False, color="000000", fill=None, height=None):
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        c = ws.cell(row=r, column=2, value=text)
        c.font = Font(name=KOR, size=size, bold=bold, color=color)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if fill:
            for col in range(2, 9):
                ws.cell(row=r, column=col).fill = PatternFill("solid", fgColor=fill)
        if height:
            ws.row_dimensions[r].height = height
        return c

    r = 2
    line(r, "호텔 리뷰 클러스터 품질 평가 안내 (2차 패널)", 16, True, NAVY); r += 1
    line(r, f"평가자 ID: {rater}", 12, True); r += 2

    line(r, "1. 과제 개요", 13, True, NAVY); r += 1
    line(r, "호텔 온라인 리뷰를 자동 군집화한 결과의 품질을 평가합니다. 이번 평가는 3개 도시(NYC·Chicago·LA)의 "
            "클러스터를 두 모델(A·B)에서 가져와 총 90개 항목으로 제시하며, 각 항목은 상위 키워드 15개와 대표 리뷰 8건으로 "
            "구성됩니다. 리뷰 원문은 영어이며 오탈자·구어체가 있을 수 있고, 개인정보는 [NAME]·[ROOM] 등으로 가려져 있습니다.",
         height=60); r += 2

    line(r, "2. 독립 평정 원칙 (중요)", 13, True, NAVY); r += 1
    line(r, "다른 평가자와 상의하지 말고 독립적으로 평정해 주세요. 평가자 간 일치도(Fleiss κ, ICC)를 "
            "산출하므로 상의 시 통계가 무효화됩니다.", height=30); r += 2

    line(r, "3. 평가 절차", 13, True, NAVY); r += 1
    for step in (
        "①  [평가표] 시트에서 각 행(항목)의 키워드를 확인합니다.",
        "②  '보기 →' 링크를 클릭해 카드 시트에서 대표 리뷰 8건을 읽습니다.",
        "③  Theme Label: 항목의 주제를 나타내는 짧은 영어 라벨을 부여합니다. "
        "드롭다운의 후보 목록에서 고르는 것을 우선하고(평가자 간 비교에 유리), 적절한 후보가 없을 때만 직접 입력하세요(2–4단어 영어 명사구).",
        "④  세 가지 척도를 각각 1–5로 평정합니다 (아래 4번 정의 참조).",
        "⑤  필요하면 '메모' 칸에 자유롭게 기록합니다 (선택 사항).",
        "⑥  노란 입력 칸 360개(90행 × 4칸)가 모두 채워지면(빨간 칸이 남아 있지 않으면) 저장 후 회신합니다.",
    ):
        line(r, step, height=28); r += 1
    r += 1

    line(r, "4. 척도 정의 (각 1–5점)", 13, True, NAVY); r += 1
    scale_rows = [   # verbatim round 1 (17_build_E8_excel.py)
        ("Coherence (주제 일관성)", "클러스터의 키워드와 대표 리뷰들이 하나의 일관된 주제로 묶이는 정도",
         "1 = 서로 무관한 내용이 혼재  ·  3 = 주제가 보이나 잡음이 상당함  ·  5 = 단일 주제로 명확함"),
        ("Actionability (실행 가능성)", "호텔 운영자가 이 클러스터로부터 구체적인 개선·유지 조치를 도출할 수 있는 정도",
         "1 = 조치 도출 불가  ·  3 = 방향은 있으나 모호함  ·  5 = 구체적 조치를 즉시 도출 가능"),
        ("Distinctiveness (구별성)", "같은 도시의 다른 클러스터들과 겹치지 않는 고유한 주제인 정도",
         "1 = 다른 클러스터와 사실상 동일  ·  3 = 부분적으로 겹침  ·  5 = 명확히 구별됨"),
    ]
    for name, desc, anchor in scale_rows:
        line(r, f"■ {name}", 11, True); r += 1
        line(r, desc, height=26); r += 1
        line(r, anchor, 10, color="555555"); r += 2

    line(r, "5. 1차 평가와 달라진 점 (2차)", 13, True, NAVY); r += 1
    for chg in (
        "①  항목 수가 90개입니다(1차 30개). 3개 도시 × 두 모델(A·B)의 클러스터가 모두 포함됩니다.",
        "②  각 항목의 대표 리뷰 8건은 1차처럼 클러스터 중심에 가까운 리뷰가 아니라, 클러스터에서 무작위로 뽑았거나 "
        "경계에 가까운 리뷰입니다. 리뷰들이 덜 일관되게 보이면 보이는 그대로 평정해 주세요.",
        "③  모델 A와 B의 항목이 섞여 있으며, 어느 쪽이 어떤 모델인지는 공개되지 않습니다(블라인드). 각 항목을 그 자체로 평정해 주세요.",
        "④  1번부터 90번까지 순서대로 진행하고, 이미 평정한 항목으로 되돌아가 보거나 수정하지 마세요.",
        "⑤  일부 항목은 앞서 나온 항목과 키워드 목록이 같지만 대표 리뷰 8건이 다른 별개의 항목입니다(오류가 아닙니다). "
        "각 항목은 그 항목에 제시된 키워드와 리뷰 8건만으로 평정하고, 앞 항목의 점수를 찾아보거나 복사하지 마세요.",
        "⑥  Distinctiveness의 '다른 클러스터'는 같은 City·같은 Model 코드의 다른 항목들을 뜻합니다(1차와 같은 비교 범위). "
        "키워드 목록이 앞서 본 항목과 완전히 같은 항목은 같은 클러스터의 다른 리뷰 표본이므로 '다른 클러스터'로 간주하지 말고, "
        "그 클러스터가 같은 City·Model의 나머지 클러스터들과 구별되는 정도로 평정하세요.",
        f"☕  {BREAK_AFTER}번 항목을 마친 뒤 10분간 휴식해 주세요([평가표]의 {BREAK_AFTER}번 행 번호가 연두색으로 표시되어 있습니다).",
    ):
        line(r, chg, height=34); r += 1
    r += 1

    line(r, "6. 입력 예시 (참고용 — 실제 평정은 [평가표] 시트에)", 13, True, NAVY); r += 1
    ex_head = ["Item ID", "Model", "City", "Polarity", "Theme Label", "Coherence", "Actionability", "Distinctiveness"]
    ex_val = ["(예시)", "–", "NYC", "POSITIVE", "View / Rooftop / Bar", 5, 3, 5]
    for j, (h, v) in enumerate(zip(ex_head, ex_val)):
        hc = ws.cell(row=r, column=2 + j, value=h)
        hc.font = Font(name=KOR, size=10, bold=True, color="FFFFFF"); hc.fill = PatternFill("solid", fgColor=NAVY); hc.border = BORDER
        vc = ws.cell(row=r + 1, column=2 + j, value=v)
        vc.font = Font(name=KOR, size=10); vc.fill = PatternFill("solid", fgColor=GOLD_IN); vc.border = BORDER
    ws.column_dimensions["I"].width = 16
    r += 2
    line(r, "(예시 해석: 키워드 rooftop/view/bar → 루프탑 바 클러스터. 주제가 명확(5), 운영 조치는 "
            "제한적(3), 다른 클러스터와 뚜렷이 구별(5).)", 10, color="555555", height=28); r += 2

    line(r, "7. 색 안내", 13, True, NAVY); r += 1
    line(r, "노란 칸 = 입력할 칸  ·  빨간 칸 = 아직 미입력  ·  흰 칸 = 수정 불필요(보호됨)  ·  연두색 번호 = 휴식 지점", height=24)
    ws.protection.sheet = True
    return ws


def build_card_sheets(wb, rows):
    """rows: items in the rater's order. Returns anchors item_id -> header row on its city's card sheet."""
    anchors = {}
    for city in CITIES:
        ws = wb.create_sheet(f"카드_{CITY_DISPLAY[city]}")
        ws.sheet_properties.tabColor = "4472C4"
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 110
        r = 1
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
        c = ws.cell(row=r, column=1, value=f"{CITY_DISPLAY[city]} 항목 카드 — 항목별 대표 리뷰 8건")
        c.font = Font(name=KOR, size=13, bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor=NAVY)
        ws.row_dimensions[r].height = 24
        r += 2
        for no, row in rows:
            if row["city"] != city:
                continue
            pol = row["polarity"]
            anchors[int(row["item_id"])] = r
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            h = ws.cell(row=r, column=1,
                        value=f"■ No. {no} · Item {int(row['item_id'])} · {CITY_DISPLAY[city]} · Model {row['model_code']} · {pol.upper()}")
            h.font = Font(name=KOR, size=11, bold=True, color=POS_TXT if pol == "positive" else NEG_TXT)
            h.fill = PatternFill("solid", fgColor=POS_FILL if pol == "positive" else NEG_FILL)
            ws.row_dimensions[r].height = 20
            r += 1
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            kw = set_text(ws, r, 1, f"키워드: {row['top15_keywords']}")
            kw.font = Font(name=KOR, size=9.5, italic=True, color="404040"); kw.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 28
            r += 1
            for j in range(1, 9):
                txt = row.get(f"review_{j}", "")
                if pd.isna(txt) or str(txt).strip() == "":
                    continue
                lab = ws.cell(row=r, column=1, value=f"R{j}")
                lab.font = Font(name=KOR, size=9, bold=True, color="808080"); lab.alignment = Alignment(horizontal="center", vertical="top")
                body = set_text(ws, r, 2, str(txt))
                body.font = Font(name="Calibri", size=10); body.alignment = Alignment(wrap_text=True, vertical="top")
                ws.row_dimensions[r].height = min(409, 14 * max(1, len(str(txt)) // 105 + 1) + 4)   # Excel max 409.5 pt
                r += 1
            b = ws.cell(row=r, column=2, value="▲ 평가표로 돌아가기")
            b.hyperlink = Hyperlink(ref=f"B{r}", location=f"'평가표'!H{DATA_ROW0 + no - 1}")
            b.font = Font(name=KOR, size=9, color="0563C1", underline="single")
            r += 2
        ws.protection.sheet = True
    return anchors


def build_rating_sheet(wb, rows, rater, anchors):
    ws = wb.create_sheet("평가표")
    ws.sheet_properties.tabColor = "FFC000"
    for col, w in {"A": 5, "B": 11, "C": 7, "D": 9, "E": 11, "F": 56, "G": 8, "H": 32, "I": 13, "J": 14, "K": 15, "L": 30}.items():
        ws.column_dimensions[col].width = w
    ws.column_dimensions[HIDDEN_COL].hidden = True

    ws.merge_cells("A1:L1")
    t = ws["A1"]; t.value = f"E12 클러스터 품질 평가표 (2차 패널) — 평가자 {rater}"
    t.font = Font(name=KOR, size=14, bold=True, color="FFFFFF"); t.fill = PatternFill("solid", fgColor=NAVY)
    t.alignment = Alignment(horizontal="center", vertical="center"); ws.row_dimensions[1].height = 26
    ws.merge_cells("A2:L2")
    lg = ws["A2"]
    lg.value = ("노란 칸이 입력 칸입니다 (행당 4칸: Theme Label + 세 척도). 빨간 칸 = 미입력. '보기 →'를 누르면 대표 리뷰 8건 카드로 "
                f"이동합니다. 척도: 1(매우 낮음) – 5(매우 높음). 1번부터 순서대로 진행하고 {BREAK_AFTER}번 행(연두색 번호) 뒤 10분 휴식. "
                "같은 키워드 목록이 다시 나와도 별개 항목이므로 제시된 리뷰만으로 평정하세요(앞 점수 참고 금지).")
    lg.font = Font(name=KOR, size=9.5, color="404040"); lg.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 42
    for j, h in enumerate(HEADERS, start=1):
        c = ws.cell(row=3, column=j, value=h)
        c.font = Font(name=KOR, size=10, bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2E5597")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = BORDER
    ws.row_dimensions[3].height = 34
    ws[f"{HIDDEN_COL}1"] = rater; ws[f"{HIDDEN_COL}2"] = MARKER; ws[f"{HIDDEN_COL}3"] = N_ROWS

    for no, row in rows:
        r = DATA_ROW0 + no - 1
        city, pol = row["city"], row["polarity"]
        band = PatternFill("solid", fgColor=BAND) if no % 2 == 0 else None
        vals = [no, int(row["item_id"]), row["model_code"], CITY_DISPLAY[city], pol.upper(), row["top15_keywords"]]
        for j, v in enumerate(vals, start=1):
            c = set_text(ws, r, j, v)
            c.font = Font(name=KOR, size=10, bold=(j in (COL["model"], COL["polarity"])),
                          color=(POS_TXT if pol == "positive" else NEG_TXT) if j == COL["polarity"] else "000000")
            c.alignment = Alignment(vertical="top", wrap_text=(j == COL["kw"]), horizontal="left" if j == COL["kw"] else "center")
            c.border = BORDER
            if band:
                c.fill = band
        if no == BREAK_AFTER:
            ws.cell(row=r, column=COL["no"]).fill = PatternFill("solid", fgColor=BREAK_FILL)
        link = ws.cell(row=r, column=COL["card"], value="보기 →")
        link.hyperlink = Hyperlink(ref=f"G{r}", location=f"'카드_{CITY_DISPLAY[city]}'!A{anchors[int(row['item_id'])]}")
        link.font = Font(name=KOR, size=10, color="0563C1", underline="single")
        link.alignment = Alignment(horizontal="center", vertical="top"); link.border = BORDER
        for j in range(COL["theme"], COL["memo"] + 1):
            c = ws.cell(row=r, column=j)
            c.protection = Protection(locked=False); c.border = BORDER; c.font = Font(name=KOR, size=10)
            c.alignment = Alignment(vertical="top", wrap_text=True, horizontal="center" if COL["coh"] <= j <= COL["dis"] else "left")
            if j <= COL["dis"]:
                c.fill = PatternFill("solid", fgColor=GOLD_IN)
        ws.row_dimensions[r].height = 58

    last = DATA_ROW0 + N_ROWS - 1
    dv_scale = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, showErrorMessage=True, errorStyle="stop",
                              errorTitle="1–5만 입력", error="1~5의 정수만 입력할 수 있습니다.")
    dv_scale.add(f"I{DATA_ROW0}:K{last}"); ws.add_data_validation(dv_scale)
    dv_theme = DataValidation(type="list", formula1="theme_labels", allow_blank=True, showErrorMessage=True, errorStyle="warning",
                              errorTitle="후보 목록 외 라벨", error="후보 목록에 없는 라벨입니다. 직접 입력하려면 '예'를 누르세요.")
    dv_theme.add(f"H{DATA_ROW0}:H{last}"); ws.add_data_validation(dv_theme)
    red = PatternFill("solid", start_color=RED_BLANK, end_color=RED_BLANK)
    ws.conditional_formatting.add(f"H{DATA_ROW0}:K{last}", FormulaRule(formula=[f"LEN(TRIM(H{DATA_ROW0}))=0"], fill=red, stopIfTrue=False))
    ws.freeze_panes = f"A{DATA_ROW0}"
    ws.protection.sheet = True; ws.protection.formatColumns = False; ws.protection.formatRows = False
    return ws


def build_workbook(items, order, rater, labels, out_path):
    info = items.set_index("item_id", drop=False)
    rows = [(int(o.order_index), info.loc[int(o.item_id)]) for o in order.itertuples()]
    assert [n for n, _ in rows] == list(range(1, N_ROWS + 1))
    wb = Workbook(); wb.remove(wb.active)
    build_labels_sheet(wb, labels)
    anchors = build_card_sheets(wb, rows)
    build_rating_sheet(wb, rows, rater, anchors)
    build_instructions(wb, rater)
    wb._sheets = [wb[s] for s in ["안내", "평가표", "카드_NYC", "카드_Chicago", "카드_LA", "_labels"]]
    wb.active = 0
    wb.security = WorkbookProtection(lockStructure=True)
    wb.properties.creator = "hotel review clustering evaluation (round 2)"      # neutral: no method / journal name for raters
    wb.properties.title = f"panel rating — {rater}"
    wb.save(out_path)


# ── self-test ──────────────────────────────────────────────────────────────────────────────────────
def verify_workbook(path, rater, items, order, labels):
    fails = []
    wb = load_workbook(path)
    chk = lambda cond, msg: None if cond else fails.append(msg)
    chk(wb.sheetnames == ["안내", "평가표", "카드_NYC", "카드_Chicago", "카드_LA", "_labels"], f"sheet order {wb.sheetnames}")
    chk(wb.security is not None and wb.security.lockStructure, "workbook structure not locked")
    ws = wb["평가표"]
    chk(ws[f"{HIDDEN_COL}1"].value == rater, "hidden rater id mismatch")
    chk(ws.column_dimensions[HIDDEN_COL].hidden, "hidden column visible")
    chk([ws.cell(row=3, column=j).value for j in range(1, 13)] == HEADERS, "rating headers differ")
    chk(ws.cell(row=3, column=13).value == N_ROWS and ws.cell(row=2, column=13).value == MARKER, "hidden marker cells")
    info = items.set_index("item_id", drop=False)
    expect = order.sort_values("order_index").item_id.astype(int).tolist()
    got = [ws.cell(row=DATA_ROW0 + i, column=COL["item_id"]).value for i in range(N_ROWS)]
    chk(got == expect, "item order differs from rater order CSV")
    chk(ws.cell(row=DATA_ROW0 + N_ROWS, column=COL["item_id"]).value is None, "more than 90 data rows")
    for i, iid in enumerate(expect):
        r = DATA_ROW0 + i; row = info.loc[iid]
        chk(ws.cell(row=r, column=COL["no"]).value == i + 1, f"row {r}: No")
        chk(ws.cell(row=r, column=COL["model"]).value == row["model_code"], f"row {r}: model code")
        chk(ws.cell(row=r, column=COL["city"]).value == CITY_DISPLAY[row["city"]], f"row {r}: city")
        chk(ws.cell(row=r, column=COL["polarity"]).value == row["polarity"].upper(), f"row {r}: polarity")
        chk(ws.cell(row=r, column=COL["kw"]).value == row["top15_keywords"], f"row {r}: keywords")
        chk(len(str(ws.cell(row=r, column=COL["kw"]).value).split(", ")) == 15, f"row {r}: not 15 keywords")
        link = ws.cell(row=r, column=COL["card"]).hyperlink
        chk(link is not None and link.location.startswith(f"'카드_{CITY_DISPLAY[row['city']]}'!A"), f"row {r}: card link")
        if link is not None:
            cs, arow = link.location.split("!A")
            hdr = str(wb[cs.strip("'")].cell(row=int(arow), column=1).value)
            chk(f"Item {iid} " in hdr and f"Model {row['model_code']}" in hdr, f"row {r}: card header mismatch")
        for j in range(COL["theme"], COL["memo"] + 1):
            chk(ws.cell(row=r, column=j).protection.locked is False, f"row {r}: input cell {j} locked")
            chk(ws.cell(row=r, column=j).value is None, f"row {r}: input cell {j} pre-filled")
        for j in range(1, COL["theme"]):
            chk(ws.cell(row=r, column=j).protection.locked is not False, f"row {r}: fixed cell {j} unlocked")
    chk(ws.protection.sheet, "rating sheet unprotected")
    rngs = {str(dv.sqref): dv.formula1 for dv in ws.data_validations.dataValidation}
    chk(rngs.get(f"I{DATA_ROW0}:K{DATA_ROW0 + N_ROWS - 1}") == '"1,2,3,4,5"', f"scale validation {rngs}")
    chk(rngs.get(f"H{DATA_ROW0}:H{DATA_ROW0 + N_ROWS - 1}") == "theme_labels", "theme validation")
    chk(sum(1 for _ in ws.conditional_formatting) >= 1, "no conditional formatting")
    lab = wb["_labels"]
    chk(lab.sheet_state == "hidden" and lab.protection.sheet, "_labels visible or unprotected")
    chk([lab.cell(row=i, column=1).value for i in range(2, 22)] == labels and lab.cell(row=22, column=1).value is None, "label list differs")
    chk("theme_labels" in wb.defined_names, "defined name theme_labels missing")
    # leakage + PII + text fidelity on the card sheets
    leak = re.compile(r"cluster_id|set_type|a_main|b_boundary|\bCluster\s+\d|\bboundary\b|\bcentroid\b", re.I)
    n_reviews = 0
    for city in CITIES:
        cs = wb[f"카드_{CITY_DISPLAY[city]}"]
        chk(cs.protection.sheet, f"card sheet {city} unprotected")
        texts = []
        for rr in cs.iter_rows(min_row=1, max_row=cs.max_row, max_col=2):
            for cell in rr:
                if isinstance(cell.value, str):
                    texts.append(cell.value)
                    if cell.column == 1 and cell.value.startswith("■"):
                        chk(leak.search(cell.value) is None, f"card header leaks design info: {cell.value[:60]}")
                    if cell.column == 1 and cell.value.startswith("키워드"):
                        chk(leak.search(cell.value) is None, f"keyword line leaks: {cell.value[:60]}")
        joined = "\n".join(texts)
        chk(RX_EMAIL.search(joined) is None, f"e-mail pattern on card sheet {city}")
        chk(RX_PHONE.search(joined) is None, f"phone pattern on card sheet {city}")
        # review bodies must equal the items file (masked v4 texts) — collected by walking each card block
        bodies = [str(c.value) for rr in cs.iter_rows(min_col=2, max_col=2) for c in rr
                  if isinstance(c.value, str) and not c.value.startswith("▲")]
        n_reviews += len(bodies)
        wanted = [clean(str(info.loc[iid][f"review_{j}"])) for iid in expect if info.loc[iid]["city"] == city
                  for j in range(1, 9) if str(info.loc[iid][f"review_{j}"]).strip() not in ("", "nan")]
        chk(bodies == wanted, f"card review texts differ from items file ({city}: {len(bodies)} vs {len(wanted)})")
    chk(n_reviews == 8 * N_ROWS, f"{n_reviews} review cells (expected {8 * N_ROWS})")
    ins = wb["안내"]
    ins_txt = "\n".join(str(c.value) for rr in ins.iter_rows() for c in rr if isinstance(c.value, str))
    chk(rater in ins_txt and "10분" in ins_txt and "순서대로" in ins_txt and "블라인드" in ins_txt
        and "별개의 항목" in ins_txt and "같은 City·같은 Model" in ins_txt, "instruction text incomplete")
    chk(ins.protection.sheet, "instruction sheet unprotected")
    # study / method identifiers must not appear anywhere outside the review bodies (card column B), nor in properties
    ident = re.compile(r"M6PM|uniAlpha|DASOM|SBERT|KNOSYS|Arm ?A\b|set_type|cluster_id|a_main|b_boundary")
    meta_txt = []
    for s in wb.worksheets:
        for rr in s.iter_rows():
            for c in rr:
                if isinstance(c.value, str) and not (s.title.startswith("카드_") and c.column == 2):
                    meta_txt.append(c.value)
    meta_txt.append(str(wb.properties.creator) + " " + str(wb.properties.title))
    chk(ident.search("\n".join(meta_txt)) is None, "study / method identifier in sheet metadata or properties")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="verify existing workbooks only")
    args = ap.parse_args()
    os.makedirs(WB_DIR, exist_ok=True)
    labels = load_labels()
    items = pd.read_csv(ITEMS_CSV, encoding="utf-8-sig")
    assert len(items) == 90 and items.item_id.nunique() == 90
    if not args.test:
        items = ensure_top15(items)
    else:
        assert "top15_keywords" in items.columns, "run without --test first (top15 missing)"
    all_ok = True
    for rater in RATERS:
        order = pd.read_csv(os.path.join(OUT, f"E12_5_rater_order_{rater}.csv"))
        assert len(order) == N_ROWS and set(order.item_id.astype(int)) == set(items.item_id.astype(int))
        path = os.path.join(WB_DIR, f"E12_panel_workbook_{rater}.xlsx")
        if not args.test:
            build_workbook(items, order, rater, labels, path)
            print(f"[51] wrote {path}")
        fails = verify_workbook(path, rater, items, order, labels)
        print(f"[51] verify {rater}: {'PASS' if not fails else 'FAIL'} ({len(fails)} issues)")
        for f in fails[:20]:
            print("     -", f)
        all_ok &= not fails
    if not args.test:
        with open(os.path.join(WB_DIR, "README_배포안내.md"), "w", encoding="utf-8") as f:
            f.write(README)
    print("[DONE] 51 workbooks", "ALL PASS" if all_ok else "FAILURES")
    sys.exit(0 if all_ok else 1)


README = f"""# E12-5 2차 패널 평가 워크북 — 배포·회수 안내 (R3-6)

**생성:** 2026-10-28, `scripts/51_e12_5_build_workbooks.py` (자료: `outputs/E12/E12_5_panel_items.csv`, 순서 `E12_5_rater_order_r1..r4.csv`)

## 파일 (평가자별 1개, 블라인드 독립 평정)

| 파일 | 평가자 |
|---|---|
| `E12_panel_workbook_r1.xlsx` | 평가자 r1 |
| `E12_panel_workbook_r2.xlsx` | 평가자 r2 |
| `E12_panel_workbook_r3.xlsx` | 평가자 r3 |
| `E12_panel_workbook_r4.xlsx` | 평가자 r4 |

각 워크북: **[안내]**(과제·척도 정의·2차 변경점·예시) → **[평가표]**(90행 × 입력 4칸: Theme Label + Coherence/Actionability/Distinctiveness 1–5 드롭다운)
→ **[카드_NYC/Chicago/LA]**(항목별 대표 리뷰 8건, '보기 →' 링크로 이동). 입력 칸 외에는 시트 보호(비밀번호 없음). 미입력 칸은 빨갛게 표시됨.
평가자별 제시 순서가 다르며(역균형), 블록 경계는 표시되지 않음. {BREAK_AFTER}번 항목 뒤 10분 휴식(행 번호 연두색).
안내 5절에는 2차 변경점 4가지 외에 두 줄이 추가되어 있음(독립 검토 반영): ⑤ 같은 키워드 목록이 다시 나와도 별개 항목이며 앞 점수를 참고·복사하지 말 것,
⑥ Distinctiveness의 비교 범위 = 같은 City·같은 Model 코드의 다른 항목(1차와 동일 범위; 키워드가 같은 항목은 같은 클러스터로 간주). 척도 정의(4절)는 1차와 동일.

## 배포 시 주의

1. **파일명을 바꾸지 말 것** — 취합 스크립트가 파일명(r1–r4)으로 평가자를 식별 (내부 ID와 교차 확인). 평가자 실명은 어디에도 기록하지 않는다.
2. 평가자 간 **상의 금지**, **순서대로 진행·되돌아가 수정 금지** 안내 필수.
3. 반드시 **.xlsx 형식 그대로** 저장·회신. 한 번의 세션에서 완료(90항목 + 휴식 10분 ≈ 90–120분).
4. 모델 코드 A/B의 의미는 평가자·집필자 모두에게 비공개(`E12_5_key.csv`는 집계 저장 후에만 열람).

## 회수 후 처리 (Claude Code)

```
1) 회신된 4개 파일을 outputs/E12/panel_returned/ 에 원래 파일명으로 저장
2) python scripts/49_extract_panel_responses.py   → outputs/E12/panel_responses_r{{k}}.csv (완전성·범위 검증 포함)
3) python scripts/50_panel_aggregate.py            → outputs/E12/E12_6_panel_stats.csv (블라인드 집계 → 저장 후 해제)
```
"""

if __name__ == "__main__":
    main()
