"""
17_build_E8_excel.py  —  E8 (R3-M8): Excel rating workbooks for the 4 human raters
==================================================================================
Builds one self-contained .xlsx per rater (author1..3, hotel_prof) from the already-
generated E8 materials (outputs/E8_cluster_cards.csv). No model computation involved.

Workbook layout (per rater):
  [안내]        instructions: task, independence rule, 1-5 scale anchors, example row
  [평가표]      30 rows (nyc/chicago/la x cluster 1..10):
                  keywords + hyperlink to card block + 4 input columns
                  - theme_label: dropdown of 20 candidate labels (warning-style ->
                    free text still allowed; candidates make Fleiss-kappa meaningful)
                  - coherence / actionability / distinctiveness: strict 1-5 dropdown
                  sheet protected (no password), only input cells unlocked;
                  conditional formatting marks empty required cells red
  [카드_*]      3 card sheets: per cluster, header + top-15 keywords + 8 centroid-
                nearest representative reviews + back-link to the rating row
  [_labels]     hidden: theme-label candidates (defined name 'theme_labels')

NO cell formulas anywhere (this box has no LibreOffice for recalc; Excel-side
formulas are not needed - conditional formatting handles progress signalling).

Collection: raters return the files -> scripts/18_collect_E8_excel.py builds
outputs/E8_ratings_filled.csv -> 13_human_eval_prep.py --analyze (unchanged).

Output: outputs/E8_excel/E8_rating_workbook_{rater}.xlsx  (4 files)
"""
import os
import re
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.workbook.protection import WorkbookProtection
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.utils import get_column_letter

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
CARDS_CSV = os.path.join(BASE, "outputs", "E8_cluster_cards.csv")
OUT_DIR = os.path.join(BASE, "outputs", "E8_excel")

CITIES = ["nyc", "chicago", "la"]
CITY_DISPLAY = {"nyc": "NYC", "chicago": "Chicago", "la": "LA"}
RATERS = {"author1": "저자 1", "author2": "저자 2", "author3": "저자 3",
          "hotel_prof": "호텔경영 교수"}
N_ROWS = 30
DATA_ROW0 = 4                     # first data row on 평가표
KOR = "Malgun Gothic"

# 20 candidate theme labels (derived from cluster keywords + E7 theme skeleton).
# Raters may still type a free label (validation is warning-style, not blocking).
THEME_LABELS = [
    "Location & Accessibility",
    "Staff Friendliness & Service",
    "Cleanliness & Comfort",
    "Bed & Room Comfort",
    "Breakfast & Food",
    "View / Rooftop / Bar",
    "Overall Charm & Experience",
    "Customer Service Excellence",
    "Airport / Parking Convenience",
    "Neighborhood & Beach Vibe",
    "Billing / Fees / Charges",
    "Front Desk Service Problems",
    "Noise & Elevator Issues",
    "Dirtiness & Room Condition",
    "Bed Bugs / Pests",
    "Poor Value / Overpriced",
    "Water / Heating / Utility Failures",
    "Safety & Security Concerns",
    "Parking Fees & Costs",
    "Mixed / General Complaints",
]

# ---- styling constants -------------------------------------------------------
NAVY = "1F3864"
GOLD_IN = "FFF2CC"          # unlocked input cells
RED_BLANK = "F8CBAD"        # conditional format: required cell still empty
BAND = "EEF3FA"             # city zebra band
POS_TXT, NEG_TXT = "1E7B34", "C0392B"
POS_FILL, NEG_FILL = "E2EFDA", "FBE2DD"
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

ILLEGAL = re.compile(r"[\000-\010]|[\013-\014]|[\016-\037]")


def clean(txt):
    """Make arbitrary review text safe for openpyxl (control chars, leading '=')."""
    s = ILLEGAL.sub("", str(txt))
    return s


def set_text(ws, row, col, value, **style):
    c = ws.cell(row=row, column=col, value=clean(value) if isinstance(value, str) else value)
    if isinstance(value, str) and value.startswith("="):
        c.data_type = "s"   # never interpret review text as a formula
    for k, v in style.items():
        setattr(c, k, v)
    return c


def build_labels_sheet(wb):
    ws = wb.create_sheet("_labels")
    ws["A1"] = "theme_label_candidates"
    for i, lab in enumerate(THEME_LABELS, start=2):
        ws.cell(row=i, column=1, value=lab)
    ws.sheet_state = "hidden"
    ws.protection.sheet = True
    ref = f"'_labels'!$A$2:$A${1 + len(THEME_LABELS)}"
    wb.defined_names["theme_labels"] = DefinedName("theme_labels", attr_text=ref)


def build_instructions(wb, rater_id):
    ws = wb.create_sheet("안내", 0)
    ws.sheet_properties.tabColor = "808080"
    ws.column_dimensions["A"].width = 4
    for col, w in zip("BCDEFG", (26, 34, 16, 16, 16, 30)):
        ws.column_dimensions[col].width = w

    def line(r, text, size=11, bold=False, color="000000", fill=None, merge=True, height=None):
        if merge:
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=7)
        c = ws.cell(row=r, column=2, value=text)
        c.font = Font(name=KOR, size=size, bold=bold, color=color)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if fill:
            for col in range(2, 8):
                ws.cell(row=r, column=col).fill = PatternFill("solid", fgColor=fill)
        if height:
            ws.row_dimensions[r].height = height
        return c

    r = 2
    line(r, "호텔 리뷰 클러스터 품질 평가 안내", 16, True, NAVY); r += 1
    line(r, f"평가자: {RATERS[rater_id]}  ({rater_id})", 12, True); r += 2

    line(r, "1. 과제 개요", 13, True, NAVY); r += 1
    line(r, "호텔 온라인 리뷰를 자동 군집화한 결과의 품질을 평가합니다. 3개 도시(NYC·Chicago·LA) × "
            "10개 클러스터 = 총 30개 클러스터이며, 각 클러스터는 상위 키워드 15개와 대표 리뷰 8건"
            "(클러스터 중심에 가장 가까운 리뷰)으로 제시됩니다. 리뷰 원문은 영어이며 오탈자·구어체가 "
            "있을 수 있습니다.", height=45); r += 2

    line(r, "2. 독립 평정 원칙 (중요)", 13, True, NAVY); r += 1
    line(r, "다른 평가자와 상의하지 말고 독립적으로 평정해 주세요. 평가자 간 일치도(Fleiss κ, ICC)를 "
            "산출하므로 상의 시 통계가 무효화됩니다.", height=30); r += 2

    line(r, "3. 평가 절차", 13, True, NAVY); r += 1
    for step in (
        "①  [평가표] 시트에서 각 행(클러스터)의 키워드를 확인합니다.",
        "②  '보기 →' 링크를 클릭해 카드 시트에서 대표 리뷰 8건을 읽습니다.",
        "③  Theme Label: 클러스터의 주제를 나타내는 짧은 영어 라벨을 부여합니다. "
        "드롭다운의 후보 목록에서 고르는 것을 우선하고(평가자 간 비교에 유리), 적절한 후보가 없을 때만 직접 입력하세요(2–4단어 영어 명사구).",
        "④  세 가지 척도를 각각 1–5로 평정합니다 (아래 4번 정의 참조).",
        "⑤  필요하면 '메모' 칸에 자유롭게 기록합니다 (선택 사항).",
        "⑥  노란 입력 칸 120개(30행 × 4칸)가 모두 채워지면(빨간 칸이 남아 있지 않으면) 저장 후 회신합니다.",
    ):
        line(r, step, height=28); r += 1
    r += 1

    line(r, "4. 척도 정의 (각 1–5점)", 13, True, NAVY); r += 1
    scale_rows = [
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

    line(r, "5. 입력 예시 (참고용 — 실제 평정은 [평가표] 시트에)", 13, True, NAVY); r += 1
    ex_head = ["City", "Cluster", "Theme Label", "Coherence", "Actionability", "Distinctiveness"]
    ex_val = ["NYC", 5, "View / Rooftop / Bar", 5, 3, 5]
    for j, (h, v) in enumerate(zip(ex_head, ex_val)):
        hc = ws.cell(row=r, column=2 + j, value=h)
        hc.font = Font(name=KOR, size=10, bold=True, color="FFFFFF")
        hc.fill = PatternFill("solid", fgColor=NAVY)
        hc.border = BORDER
        vc = ws.cell(row=r + 1, column=2 + j, value=v)
        vc.font = Font(name=KOR, size=10)
        vc.fill = PatternFill("solid", fgColor=GOLD_IN)
        vc.border = BORDER
    r += 2
    line(r, "(예시 해석: 키워드 rooftop/view/bar → 루프탑 바 클러스터. 주제가 명확(5), 운영 조치는 "
            "제한적(3), 다른 클러스터와 뚜렷이 구별(5).)", 10, color="555555", height=28); r += 2

    line(r, "6. 색 안내", 13, True, NAVY); r += 1
    line(r, "노란 칸 = 입력할 칸  ·  빨간 칸 = 아직 미입력  ·  흰 칸 = 수정 불필요(보호됨)", height=24)

    ws.protection.sheet = True
    return ws


def build_rating_sheet(wb, cards, rater_id, anchors):
    ws = wb.create_sheet("평가표")
    ws.sheet_properties.tabColor = "FFC000"

    widths = {"A": 5, "B": 10, "C": 9, "D": 12, "E": 56, "F": 9,
              "G": 32, "H": 13, "I": 14, "J": 15, "K": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    ws.column_dimensions["M"].hidden = True

    ws.merge_cells("A1:K1")
    t = ws["A1"]
    t.value = f"E8 클러스터 품질 평가표 — {RATERS[rater_id]} ({rater_id})"
    t.font = Font(name=KOR, size=14, bold=True, color="FFFFFF")
    t.fill = PatternFill("solid", fgColor=NAVY)
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 26

    ws.merge_cells("A2:K2")
    lg = ws["A2"]
    lg.value = ("노란 칸이 입력 칸입니다 (행당 4칸: Theme Label + 세 척도). 빨간 칸 = 미입력. "
                "'보기 →'를 누르면 대표 리뷰 8건 카드로 이동합니다. 척도: 1(매우 낮음) – 5(매우 높음).")
    lg.font = Font(name=KOR, size=9.5, color="404040")
    lg.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 28

    headers = ["No", "City", "Cluster", "Polarity", "Top-15 Keywords", "카드",
               "Theme Label", "Coherence\n(1-5)", "Actionability\n(1-5)",
               "Distinctiveness\n(1-5)", "메모 (선택)"]
    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=j, value=h)
        c.font = Font(name=KOR, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2E5597")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
    ws.row_dimensions[3].height = 34

    ws["M1"] = rater_id   # machine-readable rater id for the collector (col M hidden)

    for i, (_, row) in enumerate(cards.iterrows()):
        r = DATA_ROW0 + i
        city, cl, pol = row["city"], int(row["cluster"]), row["polarity"]
        band = PatternFill("solid", fgColor=BAND) if CITIES.index(city) % 2 == 0 else None
        vals = [i + 1, CITY_DISPLAY[city], cl, pol.upper(), row["top15_keywords"]]
        for j, v in enumerate(vals, start=1):
            c = set_text(ws, r, j, v)
            c.font = Font(name=KOR, size=10,
                          color=(POS_TXT if pol == "positive" else NEG_TXT) if j == 4 else "000000",
                          bold=(j == 4))
            c.alignment = Alignment(vertical="top", wrap_text=(j == 5),
                                    horizontal="center" if j != 5 else "left")
            c.border = BORDER
            if band:
                c.fill = band
        # hyperlink to the card block
        link = ws.cell(row=r, column=6, value="보기 →")
        link.hyperlink = Hyperlink(ref=f"F{r}", location=f"'카드_{CITY_DISPLAY[city]}'!A{anchors[(city, cl)]}")
        link.font = Font(name=KOR, size=10, color="0563C1", underline="single")
        link.alignment = Alignment(horizontal="center", vertical="top")
        link.border = BORDER
        # input cells G..K (unlocked; G..J required -> gold fill, K optional)
        for j in range(7, 12):
            c = ws.cell(row=r, column=j)
            c.protection = Protection(locked=False)
            c.border = BORDER
            c.font = Font(name=KOR, size=10)
            c.alignment = Alignment(vertical="top", wrap_text=True,
                                    horizontal="center" if 8 <= j <= 10 else "left")
            if j <= 10:
                c.fill = PatternFill("solid", fgColor=GOLD_IN)
        ws.row_dimensions[r].height = 58

    last = DATA_ROW0 + N_ROWS - 1

    dv_scale = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True,
                              showErrorMessage=True, errorStyle="stop",
                              errorTitle="1–5만 입력", error="1~5의 정수만 입력할 수 있습니다.")
    dv_scale.add(f"H{DATA_ROW0}:J{last}")
    ws.add_data_validation(dv_scale)

    dv_theme = DataValidation(type="list", formula1="theme_labels", allow_blank=True,
                              showErrorMessage=True, errorStyle="warning",
                              errorTitle="후보 목록 외 라벨",
                              error="후보 목록에 없는 라벨입니다. 직접 입력하려면 '예'를 누르세요.")
    dv_theme.add(f"G{DATA_ROW0}:G{last}")
    ws.add_data_validation(dv_theme)

    red = PatternFill("solid", start_color=RED_BLANK, end_color=RED_BLANK)
    ws.conditional_formatting.add(
        f"G{DATA_ROW0}:J{last}",
        FormulaRule(formula=[f'LEN(TRIM(G{DATA_ROW0}))=0'], fill=red, stopIfTrue=False))

    ws.freeze_panes = f"A{DATA_ROW0}"
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    return ws


def build_card_sheets(wb, cards):
    """Returns anchors dict: (city, cluster) -> header row on that city's card sheet."""
    anchors = {}
    for city in CITIES:
        ws = wb.create_sheet(f"카드_{CITY_DISPLAY[city]}")
        ws.sheet_properties.tabColor = "4472C4"
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 110
        r = 1
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
        c = ws.cell(row=r, column=1, value=f"{CITY_DISPLAY[city]} 클러스터 카드 — 클러스터별 대표 리뷰 8건 (중심 최근접)")
        c.font = Font(name=KOR, size=13, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=NAVY)
        ws.row_dimensions[r].height = 24
        r += 2
        sub = cards[cards["city"] == city]
        for _, row in sub.iterrows():
            cl, pol = int(row["cluster"]), row["polarity"]
            anchors[(city, cl)] = r
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            h = ws.cell(row=r, column=1,
                        value=f"■ {CITY_DISPLAY[city]} · Cluster {cl} · {pol.upper()} · 리뷰 {int(row['size']):,}건")
            h.font = Font(name=KOR, size=11, bold=True,
                          color=POS_TXT if pol == "positive" else NEG_TXT)
            h.fill = PatternFill("solid", fgColor=POS_FILL if pol == "positive" else NEG_FILL)
            ws.row_dimensions[r].height = 20
            r += 1
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            kw = set_text(ws, r, 1, f"키워드: {row['top15_keywords']}")
            kw.font = Font(name=KOR, size=9.5, italic=True, color="404040")
            kw.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 28
            r += 1
            for j in range(1, 9):
                txt = row.get(f"review_{j}", "")
                if pd.isna(txt) or str(txt).strip() == "":
                    continue
                lab = ws.cell(row=r, column=1, value=f"R{j}")
                lab.font = Font(name=KOR, size=9, bold=True, color="808080")
                lab.alignment = Alignment(horizontal="center", vertical="top")
                body = set_text(ws, r, 2, str(txt))
                body.font = Font(name="Calibri", size=10)
                body.alignment = Alignment(wrap_text=True, vertical="top")
                n_lines = max(1, len(str(txt)) // 105 + 1)
                ws.row_dimensions[r].height = 14 * n_lines + 4
                r += 1
            back_row = DATA_ROW0 + (CITIES.index(city) * 10) + (cl - 1)
            b = ws.cell(row=r, column=2, value="▲ 평가표로 돌아가기")
            b.hyperlink = Hyperlink(ref=f"B{r}", location=f"'평가표'!G{back_row}")
            b.font = Font(name=KOR, size=9, color="0563C1", underline="single")
            r += 2
        ws.protection.sheet = True
    return anchors


def build_workbook(cards, rater_id, out_path):
    wb = Workbook()
    wb.remove(wb.active)
    build_labels_sheet(wb)
    anchors = build_card_sheets(wb, cards)
    build_rating_sheet(wb, cards, rater_id, anchors)
    build_instructions(wb, rater_id)
    # sheet order: 안내, 평가표, 카드x3, _labels(hidden)
    order = ["안내", "평가표", f"카드_NYC", f"카드_Chicago", f"카드_LA", "_labels"]
    wb._sheets = [wb[s] for s in order]
    wb.active = 0
    # lock workbook structure: no sheet rename/reorder/delete/unhide by raters
    wb.security = WorkbookProtection(lockStructure=True)
    wb.properties.creator = "SBERT-DASOM KNOSYS revision (E8)"
    wb.properties.title = f"E8 cluster quality rating — {rater_id}"
    wb.save(out_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cards = pd.read_csv(CARDS_CSV, encoding="utf-8")
    cards["__ord"] = cards["city"].map({c: i for i, c in enumerate(CITIES)})
    cards = cards.sort_values(["__ord", "cluster"]).reset_index(drop=True)
    assert len(cards) == N_ROWS, f"expected {N_ROWS} cluster cards, got {len(cards)}"
    for rater_id in RATERS:
        out = os.path.join(OUT_DIR, f"E8_rating_workbook_{rater_id}.xlsx")
        build_workbook(cards, rater_id, out)
        print(f"[E8 excel] wrote {out}")
    print(f"[E8 excel] done — {len(RATERS)} workbooks in {OUT_DIR}")


if __name__ == "__main__":
    main()
