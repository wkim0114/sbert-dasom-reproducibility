"""
59_e12_7_build_workbooks.py  —  E12-7: rater workbooks for the boundary panel (round 3), 72 items, blind partition code P/Q
=========================================================================================================================
Same generator family, colours, theme-label dropdown, scale texts and protection as round 2 (scripts/51, helpers imported),
with the round-3 presentation rules of the E12-7 instruction §3:
  * 평가표: No · Item ID · Model (blind code P/Q; production build, decision D1) · City · Top-15 Keywords · 카드 link · Theme Label ·
    Coherence · Actionability · Distinctiveness · 메모.
    NO model name, NO set type, NO cluster number, NO polarity, no blocks. Row order = E12_7_rater_order_r{k}.csv.
    (City is shown because the unchanged Distinctiveness definition refers to "the same city"; --no_city builds without it.)
  * card sheets per city: one card per item — item id, keywords, the 8 PII-masked reviews, back-link.
  * 안내: round-2 text with the item count, a break after item 36, and the round-3 notes; scale definitions verbatim.
  * hidden column L: L1 rater id, L2 marker, L3 number of items.
This script reads E12_7_panel_items.csv and the rater orders only; it never reads E12_7_key.csv and never writes the
set_type column of the item file into a workbook; model_code is written only in the optional variant below.
Variants (the choice is the corresponding author's; recorded in E12_7_workbook_build.json, which 60 / 14 read for the layout):
  default            no partition information at all (instruction §3.4). Distinctiveness then cannot use the round-2 scope
                     ("same City, same Model code"); note 5-⑤ tells the rater not to count near-identical topics of the
                     same City as other clusters. The scale is NOT on the round-2 scope in this variant.
  --partition_code   shows the blind code P/Q in a "Model" column and in the card headers, as round 2 showed A/B; note 5-⑤ is
                     the round-2 text (same City, same Model code). Model identity stays blind; the code is not.
v2 (2026-11-14), after the independent review: note 5-⑤ rewritten (v1 said "other items of the same City", which counts the
other model's near-duplicate clusters), break wording, rule for blank cells, example cells, text format on label / memo
cells, red flag for out-of-range scores, README moved out of the folder that is sent to raters.
v5 (2026-11-15): the PRODUCTION set is built with --partition_code — decision D1 of the corresponding author (approved
2026-11-14 23:15 KST; verbatim in E12_run_log.md): blind code P/Q shown as round 2 showed A/B (Model column in bold, code in the
card headers), Distinctiveness note = the round-2 note verbatim (incl. "(1차와 같은 비교 범위)"), note 5-⑥ kept — and with the
rater orders of decision D3 (anchors 6 + 6, same-keyword pairs >= 12 rows apart). Known differences from the round-2 sheet:
no Polarity column and no polarity colours (instruction §3.4), note ① carries one added sentence (P/Q are new codes,
unrelated to earlier codes), notes ③/④/⑥ and the break position as listed in the stage-1 report. v1-v4 were never
distributed (v4 of 2026-11-14 lacked the parenthesis and the bold code). A production build is refused once a design freeze
exists (--rebuild_after_freeze "<reason>" + 62 --write --reason, only before the first registration).
Outputs: outputs/E12/panel3_workbooks/E12_7_panel_workbook_r{1..4}.xlsx, outputs/E12/E12_7_workbook_build.json,
outputs/E12/E12_7_README_배포안내.md (NOT for raters); self-test (--test). --out_dir D builds a trial set elsewhere.
"""
import os, sys, re, json, stat, hashlib, argparse, importlib.util
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule
from openpyxl.workbook.protection import WorkbookProtection
from openpyxl.worksheet.hyperlink import Hyperlink

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
_spec = importlib.util.spec_from_file_location("m51", os.path.join(BASE, "scripts", "51_e12_5_build_workbooks.py"))
m51 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(m51)       # clean, set_text, build_labels_sheet, load_labels, styles
OUT = os.path.join(BASE, "outputs", "E12")
WB_DIR = os.path.join(OUT, "panel3_workbooks")
ITEMS_CSV = os.path.join(OUT, "E12_7_panel_items.csv")
CITIES, CITY_DISPLAY, KOR = m51.CITIES, m51.CITY_DISPLAY, m51.KOR
RATERS = ["r1", "r2", "r3", "r4"]
N_ROWS, DATA_ROW0, BREAK_AFTER = 72, 4, 36
HIDDEN_COL = "L"
MARKER = "E12-7 panel workbook v5 (2026-11-15)"


def _parser():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--no_city", action="store_true", help="trial builds only")
    ap.add_argument("--partition_code", action="store_true", help="show the blind code P/Q (round-2 Distinctiveness scope); author decision D1")
    ap.add_argument("--out_dir", default=WB_DIR, help="trial builds only; the production set lives in outputs/E12/panel3_workbooks")
    ap.add_argument("--readme_only", action="store_true", help="rewrite the supervisor README for the set that is already built; workbooks untouched")
    ap.add_argument("--rebuild_after_freeze", default="", metavar="REASON",
                    help="production build although a design freeze exists (needs 62 --write --reason afterwards); the reason is logged")
    return ap


ARGS = _parser().parse_args() if __name__ == "__main__" else None      # ONE parse decides directory and layout
OUT_DIR = ARGS.out_dir if ARGS else WB_DIR
_rp = lambda p: os.path.normcase(os.path.realpath(p))
PRODUCTION = _rp(OUT_DIR) == _rp(WB_DIR)
if ARGS and not PRODUCTION and os.path.splitdrive(_rp(OUT_DIR))[0] == os.path.splitdrive(_rp(OUT))[0] and os.path.commonpath([_rp(OUT_DIR), _rp(OUT)]) == _rp(OUT):
    raise SystemExit("[59] REFUSED: --out_dir of a trial build must lie OUTSIDE outputs/E12 (inside it a trial would overwrite the pinned build "
                     "record E12_7_workbook_build.json or registered workbooks). The production set is built without --out_dir.")
BUILD_JSON = os.path.join(OUT, "E12_7_workbook_build.json") if PRODUCTION else os.path.join(OUT_DIR, "E12_7_workbook_build.json")
if ARGS and not ARGS.test and not ARGS.readme_only:              # building: the layout comes from the command line
    SHOW_CITY, SHOW_CODE = not ARGS.no_city, ARGS.partition_code
elif os.path.exists(BUILD_JSON):                                 # imported (60, 14) or --test: the layout of the built set
    _cfg = json.load(open(BUILD_JSON, encoding="utf-8"))
    SHOW_CITY, SHOW_CODE = bool(_cfg["show_city"]), bool(_cfg["partition_code"])
else:
    SHOW_CITY, SHOW_CODE = True, False
HEADERS = (["No", "Item ID"] + (["Model"] if SHOW_CODE else []) + (["City"] if SHOW_CITY else []) +
           ["Top-15 Keywords", "카드", "Theme Label", "Coherence\n(1-5)", "Actionability\n(1-5)", "Distinctiveness\n(1-5)", "메모 (선택)"])
_k = ["no", "item_id"] + (["code"] if SHOW_CODE else []) + (["city"] if SHOW_CITY else []) + ["kw", "card", "theme", "coh", "act", "dis", "memo"]
COL = {h: i + 1 for i, h in enumerate(_k)}
L = lambda name: chr(64 + COL[name])                       # column letter
NAVY, GOLD_IN, RED_BLANK, BAND, BREAK_FILL, BORDER = m51.NAVY, m51.GOLD_IN, m51.RED_BLANK, m51.BAND, m51.BREAK_FILL, m51.BORDER
CARD_FILL = "E8EEF7"
import ast
_m = re.search(r"scale_rows = (\[.*?\n    \])", open(os.path.join(BASE, "scripts", "51_e12_5_build_workbooks.py"), encoding="utf-8").read(), re.S)
M51_SCALES = ast.literal_eval(_m.group(1))                 # [(name, definition, anchors)] x 3 — scale texts of rounds 1 and 2, verbatim
assert [s[0].split()[0] for s in M51_SCALES] == ["Coherence", "Actionability", "Distinctiveness"]
_m5 = re.search(r'("⑥  Distinctiveness의.*?평정하세요\.")\s*,', open(os.path.join(BASE, "scripts", "51_e12_5_build_workbooks.py"), encoding="utf-8").read(), re.S)
R2_DIST_NOTE = ast.literal_eval("(" + _m5.group(1) + ")")  # the round-2 Distinctiveness note as scripts/51 wrote it (verify_workbook compares with it)
assert R2_DIST_NOTE.startswith("⑥  ") and "(1차와 같은 비교 범위)" in R2_DIST_NOTE


def build_instructions(wb, rater):
    ws = wb.create_sheet("안내", 0)
    ws.sheet_properties.tabColor = "808080"
    ws.column_dimensions["A"].width = 4
    ex_head = ["Item ID"] + (["Model"] if SHOW_CODE else []) + (["City"] if SHOW_CITY else []) + ["Theme Label", "Coherence", "Actionability", "Distinctiveness"]
    ex_val = ["(예시)"] + (["–"] if SHOW_CODE else []) + (["NYC"] if SHOW_CITY else []) + ["View / Rooftop / Bar", 5, 3, 5]
    for j, col in enumerate("BCDEFGH"):                    # the example's Theme Label column must be wide enough for the label
        ws.column_dimensions[col].width = 26 if (j < len(ex_head) and ex_head[j] == "Theme Label") else (20 if j == 0 else 14)

    def line(r, text, size=11, bold=False, color="000000", height=None):
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        c = ws.cell(row=r, column=2, value=text)
        c.font = Font(name=KOR, size=size, bold=bold, color=color)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if height is None:                                  # merged cells are not auto-fitted by Excel: headings need an explicit height
            height = 26 if size >= 16 else 21 if size >= 13 else 18 if size >= 12 else 17
        ws.row_dimensions[r].height = height
        return c

    r = 2
    line(r, "호텔 리뷰 클러스터 품질 평가 안내 (추가 패널)", 16, True, NAVY); r += 1
    line(r, f"평가자 ID: {rater}", 12, True); r += 2
    line(r, "1. 과제 개요", 13, True, NAVY); r += 1
    line(r, "호텔 온라인 리뷰를 자동 군집화한 결과의 품질을 평가합니다. 이번 평가는 3개 도시(NYC·Chicago·LA)의 "
            "클러스터를 총 72개 항목으로 제시하며, 각 항목은 상위 키워드 15개와 대표 리뷰 8건으로 구성됩니다. "
            "리뷰 원문은 영어이며 오탈자·구어체가 있을 수 있고, 개인정보는 [NAME]·[ROOM] 등으로 가려져 있습니다.", height=60); r += 2
    line(r, "2. 독립 평정 원칙 (중요)", 13, True, NAVY); r += 1
    line(r, "다른 평가자와 상의하지 말고 독립적으로 평정해 주세요. 평가자 간 일치도(Fleiss κ, ICC)를 "
            "산출하므로 상의 시 통계가 무효화됩니다.", height=30); r += 2
    line(r, "3. 평가 절차", 13, True, NAVY); r += 1
    for step in (
        "①  [평가표] 시트에서 각 행(항목)의 키워드를 확인합니다.",
        "②  '보기 →' 링크를 클릭해 카드 시트에서 대표 리뷰 8건을 읽습니다.",
        "③  Theme Label: 항목의 주제를 나타내는 짧은 영어 라벨을 부여합니다. "
        "드롭다운의 후보 목록에서 고르는 것을 우선하고(평가자 간 비교에 유리), 적절한 후보가 없을 때만 직접 입력하세요(2–4단어 영어 명사구). "
        "라벨 칸은 비워 두지 말고 'N/A'·'-'·'?' 같은 표시도 쓰지 마세요(미입력으로 처리됩니다).",
        "④  세 가지 척도를 각각 1–5로 평정합니다 (아래 4번 정의 참조).",
        "⑤  필요하면 '메모' 칸에 자유롭게 기록합니다 (선택 사항).",
        f"⑥  노란 입력 칸 {N_ROWS * 4}개({N_ROWS}행 × 4칸)가 모두 채워지면(빨간 칸이 남아 있지 않으면) 저장합니다.",
    ):
        line(r, step, height=max(28, 17 * -(-len(step) // 50))); r += 1      # ~50 characters per line in the merged B:H cell
    r += 1
    line(r, "4. 척도 정의 (각 1–5점)", 13, True, NAVY); r += 1
    for name, desc, anchor in M51_SCALES:                  # the round-2 texts themselves, read from scripts/51 (not retyped)
        line(r, f"■ {name}", 11, True); r += 1
        line(r, desc, height=26); r += 1
        line(r, anchor, 10, color="555555"); r += 2
    line(r, "5. 이번 평가에서 유의할 점", 13, True, NAVY); r += 1
    if SHOW_CODE:      # round-2 wording: blind code shown, Distinctiveness within the same City and the same Model code
        n1 = (f"①  항목 수는 {N_ROWS}개입니다. 3개 도시 × 두 모델(P·Q)의 클러스터가 섞여 있으며, 어느 쪽이 어떤 모델인지는 "
              "공개되지 않습니다(블라인드). P·Q는 이번 평가에서 새로 붙인 코드이며 이전 평가의 코드와 무관합니다. 각 항목을 그 자체로 평정해 주세요.")
        n5 = ("⑤  Distinctiveness의 '다른 클러스터'는 같은 City·같은 Model 코드의 다른 항목들을 뜻합니다(1차와 같은 비교 범위). "
              "키워드 목록이 앞서 본 항목과 완전히 같은 항목은 같은 클러스터의 다른 리뷰 표본이므로 '다른 클러스터'로 간주하지 말고, "
              "그 클러스터가 같은 City·Model의 나머지 클러스터들과 구별되는 정도로 평정하세요.")
    else:              # no partition information: the other partition's counterpart clusters are excluded by an operational rule.
        # In this item set every same-City pair sharing >= 10 of 15 keywords is a cross-partition counterpart or the same cluster
        # shown twice (within one partition the maximum is 9), so "10 or more" removes exactly those; neutral wording, no direction.
        n1 = (f"①  항목 수는 {N_ROWS}개입니다. 3개 도시의 클러스터가 두 가지 모델에서 나왔으며, 어느 항목이 어느 모델의 것인지는 "
              "표시되지 않습니다(블라인드). 각 항목을 그 자체로 평정해 주세요.")
        n5 = ("⑤  두 모델이 같은 리뷰를 각각 따로 묶었기 때문에, 같은 City 안에 키워드 목록이 같거나 대부분 같은 항목(15개 중 10개 이상이 "
              "같은 항목)이 다시 나올 수 있습니다. 그런 항목은 같은 클러스터의 다른 리뷰 표본이거나 다른 모델의 대응 클러스터이므로 "
              "Distinctiveness의 비교 대상에서 제외합니다. 그 밖의 같은 City 항목들과는 4번의 척도 기준(1·3·5)대로 비교해 평정합니다"
              "(이번 세션에서 앞서 본 항목을 기억나는 범위에서 떠올리면 되고, 앞 항목의 카드나 점수를 다시 보지는 않습니다).")
    for chg in (
        n1,
        "②  각 항목의 대표 리뷰 8건은 클러스터 중심에 가까운 리뷰가 아니라, 클러스터에서 무작위로 뽑았거나 "
        "경계에 가까운 리뷰입니다. 리뷰들이 덜 일관되게 보이면 보이는 그대로 평정해 주세요.",
        f"③  1번부터 {N_ROWS}번까지 순서대로 진행하고, 이미 평정한 항목으로 되돌아가 보거나 수정하지 마세요. "
        "실수로 비워 둔 칸을 나중에 채우는 것은 괜찮지만, 이미 입력한 점수·라벨은 바꾸지 마세요"
        "(다음 항목으로 넘어가기 전에 알아챈 오입력, 빨간 칸, 세션을 마칠 때 파일 점검에서 표시된 칸은 고칠 수 있습니다).",
        "④  일부 항목은 앞서 나온 항목과 키워드 목록이 같지만 리뷰 표본이 다른(일부 리뷰는 겹칠 수 있는) 별개의 항목입니다(오류가 아닙니다). "
        "각 항목은 그 항목에 제시된 키워드와 리뷰 8건만으로 평정하고, 앞 항목의 점수를 찾아보거나 복사하지 마세요.",
        n5,
        "⑥  세션 중에는 이 워크북만 열어 주세요. 이전 평가의 워크북·점수·결과는 열거나 참고하지 않습니다. "
        "값은 직접 입력하거나 드롭다운으로 고르고, 다른 칸에서 복사해 붙여넣지 마세요.",
        f"☕  No. {BREAK_AFTER} 항목을 마친 뒤 10분간 휴식해 주세요([평가표]에서 No. {BREAK_AFTER} 칸이 연두색으로 표시되어 있습니다).",
    ):
        line(r, chg, height=max(34, 17 * -(-len(chg) // 50))); r += 1
    r += 1
    line(r, "6. 입력 예시 (참고용 — 실제 평정은 [평가표] 시트에)", 13, True, NAVY); r += 1
    for j, (h, v) in enumerate(zip(ex_head, ex_val)):
        hc = ws.cell(row=r, column=2 + j, value=h)
        hc.font = Font(name=KOR, size=10, bold=True, color="FFFFFF"); hc.fill = PatternFill("solid", fgColor=NAVY); hc.border = BORDER
        vc = ws.cell(row=r + 1, column=2 + j, value=v)
        vc.font = Font(name=KOR, size=10); vc.border = BORDER
        if h in ("Theme Label", "Coherence", "Actionability", "Distinctiveness"):      # only the four input cells are yellow
            vc.fill = PatternFill("solid", fgColor=GOLD_IN)
    r += 2
    line(r, "(예시 해석: 키워드 rooftop/view/bar → 루프탑 바 클러스터. 주제가 명확(5), 운영 조치는 "
            "제한적(3), 다른 클러스터와 뚜렷이 구별(5).)", 10, color="555555", height=28); r += 2
    line(r, "7. 색 안내", 13, True, NAVY); r += 1
    line(r, "노란 칸 = 입력할 칸(비어 있는 동안은 빨간색으로 보이고, 값을 넣으면 노란색이 됩니다)  ·  빨간 칸 = 아직 미입력이거나 1–5가 아닌 값·라벨이 아닌 값  ·  메모 칸(흰색) = 선택 입력  ·  "
            "그 밖의 칸 = 수정 불필요(보호됨)  ·  연두색 번호 = 휴식 지점", height=51)
    ws.protection.sheet = True
    return ws


def build_card_sheets(wb, rows):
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
            anchors[int(row["item_id"])] = r
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            h = ws.cell(row=r, column=1, value=f"■ No. {no} · Item {int(row['item_id'])}" + (f" · Model {row['model_code']}" if SHOW_CODE else "")
                        + (f" · {CITY_DISPLAY[city]}" if SHOW_CITY else ""))
            h.font = Font(name=KOR, size=11, bold=True, color=NAVY); h.fill = PatternFill("solid", fgColor=CARD_FILL)
            ws.row_dimensions[r].height = 20
            r += 1
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            kw = m51.set_text(ws, r, 1, f"키워드: {row['top15_keywords']}")
            kw.font = Font(name=KOR, size=9.5, italic=True, color="404040"); kw.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 28
            r += 1
            for j in range(1, 9):
                txt = str(row[f"review_{j}"])
                lab = ws.cell(row=r, column=1, value=f"R{j}")
                lab.font = Font(name=KOR, size=9, bold=True, color="808080"); lab.alignment = Alignment(horizontal="center", vertical="top")
                body = m51.set_text(ws, r, 2, txt)
                body.font = Font(name="Calibri", size=10); body.alignment = Alignment(wrap_text=True, vertical="top")
                ws.row_dimensions[r].height = min(409, 14 * max(1, len(txt) // 105 + 1) + 4)
                r += 1
            b = ws.cell(row=r, column=2, value="▲ 평가표로 돌아가기")
            b.hyperlink = Hyperlink(ref=f"B{r}", location=f"'평가표'!{L('theme')}{DATA_ROW0 + no - 1}")
            b.font = Font(name=KOR, size=9, color="0563C1", underline="single")
            r += 2
        ws.protection.sheet = True
    return anchors


def build_rating_sheet(wb, rows, rater, anchors):
    ws = wb.create_sheet("평가표")
    ws.sheet_properties.tabColor = "FFC000"
    widths = {"no": 5, "item_id": 11, "code": 8, "city": 9, "kw": 60, "card": 8, "theme": 32, "coh": 13, "act": 14, "dis": 15, "memo": 30}
    for name in COL:
        ws.column_dimensions[L(name)].width = widths[name]
    ws.column_dimensions[HIDDEN_COL].hidden = True
    last_col = L("memo")
    ws.merge_cells(f"A1:{last_col}1")
    t = ws["A1"]; t.value = f"클러스터 품질 평가표 (추가 패널) — 평가자 {rater}"
    t.font = Font(name=KOR, size=14, bold=True, color="FFFFFF"); t.fill = PatternFill("solid", fgColor=NAVY)
    t.alignment = Alignment(horizontal="center", vertical="center"); ws.row_dimensions[1].height = 26
    ws.merge_cells(f"A2:{last_col}2")
    lg = ws["A2"]
    lg.value = ("노란 칸이 입력 칸입니다 (행당 4칸: Theme Label + 세 척도). 빨간 칸 = 미입력 또는 1–5가 아닌 값. '보기 →'를 누르면 대표 리뷰 8건 "
                f"카드로 이동합니다. 척도: 1(매우 낮음) – 5(매우 높음). 1번부터 순서대로 진행하고 No. {BREAK_AFTER}(연두색 번호) 뒤 10분 휴식. "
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
        band = PatternFill("solid", fgColor=BAND) if no % 2 == 0 else None
        vals = {"no": no, "item_id": int(row["item_id"]), "kw": row["top15_keywords"]}
        if SHOW_CITY:
            vals["city"] = CITY_DISPLAY[row["city"]]
        if SHOW_CODE:
            vals["code"] = row["model_code"]
        for name, v in vals.items():
            c = m51.set_text(ws, r, COL[name], v)
            c.font = Font(name=KOR, size=10, bold=(name == "code"))      # round 2 (scripts/51) showed the Model code in bold
            c.alignment = Alignment(vertical="top", wrap_text=(name == "kw"), horizontal="left" if name == "kw" else "center")
            c.border = BORDER
            if band:
                c.fill = band
        if no == BREAK_AFTER:
            ws.cell(row=r, column=COL["no"]).fill = PatternFill("solid", fgColor=BREAK_FILL)
        link = ws.cell(row=r, column=COL["card"], value="보기 →")
        link.hyperlink = Hyperlink(ref=f"{L('card')}{r}", location=f"'카드_{CITY_DISPLAY[row['city']]}'!A{anchors[int(row['item_id'])]}")
        link.font = Font(name=KOR, size=10, color="0563C1", underline="single")
        link.alignment = Alignment(horizontal="center", vertical="top"); link.border = BORDER
        for j in range(COL["theme"], COL["memo"] + 1):
            c = ws.cell(row=r, column=j)
            c.protection = Protection(locked=False); c.border = BORDER; c.font = Font(name=KOR, size=10)
            c.alignment = Alignment(vertical="top", wrap_text=True, horizontal="center" if COL["coh"] <= j <= COL["dis"] else "left")
            if j <= COL["dis"]:
                c.fill = PatternFill("solid", fgColor=GOLD_IN)
            if j in (COL["theme"], COL["memo"]):
                c.number_format = "@"                      # text: a label or memo starting with = + - is not parsed as a formula
        ws.row_dimensions[r].height = 58
    last = DATA_ROW0 + N_ROWS - 1
    dv_scale = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, showErrorMessage=True, errorStyle="stop",
                              errorTitle="1–5만 입력", error="1~5의 정수만 입력할 수 있습니다.")
    dv_scale.add(f"{L('coh')}{DATA_ROW0}:{L('dis')}{last}"); ws.add_data_validation(dv_scale)
    dv_theme = DataValidation(type="list", formula1="theme_labels", allow_blank=True, showErrorMessage=True, errorStyle="warning",
                              errorTitle="후보 목록 외 라벨", error="후보 목록에 없는 라벨입니다. 직접 입력하려면 '예'를 누르세요.")
    dv_theme.add(f"{L('theme')}{DATA_ROW0}:{L('theme')}{last}"); ws.add_data_validation(dv_theme)
    red = PatternFill("solid", start_color=RED_BLANK, end_color=RED_BLANK)
    ws.conditional_formatting.add(f"{L('theme')}{DATA_ROW0}:{L('dis')}{last}",
                                  FormulaRule(formula=[f"LEN(TRIM({L('theme')}{DATA_ROW0}))=0"], fill=red, stopIfTrue=False))
    c0 = f"{L('coh')}{DATA_ROW0}"                              # a pasted value that is not an integer 1-5 turns red as well
    ws.conditional_formatting.add(f"{L('coh')}{DATA_ROW0}:{L('dis')}{last}", FormulaRule(   # IF: OR() would return #VALUE! for text
        formula=[f"IF(ISNUMBER({c0}),OR({c0}<1,{c0}>5,{c0}<>INT({c0})),NOT(ISBLANK({c0})))"], fill=red, stopIfTrue=False))
    t0 = f"{L('theme')}{DATA_ROW0}"                            # a label cell holding N/A, -, ?, a number ... is treated as empty by 60 -> red
    core = f'UPPER(SUBSTITUTE(SUBSTITUTE(SUBSTITUTE(SUBSTITUTE(SUBSTITUTE(TRIM({t0}),"/",""),".",""),"-",""),"#","")," ",""))'
    ws.conditional_formatting.add(f"{L('theme')}{DATA_ROW0}:{L('theme')}{last}", FormulaRule(
        formula=[f'AND(LEN(TRIM({t0}))>0,OR({core}="",{core}="NA",{core}="NONE",{core}="NULL",{core}="NAN",{core}="?",NOT(ISERROR(VALUE({t0})))))'],
        fill=red, stopIfTrue=False))
    ws.freeze_panes = f"A{DATA_ROW0}"
    ws.protection.sheet = True; ws.protection.formatColumns = False; ws.protection.formatRows = False
    return ws


def build_workbook(items, order, rater, labels, out_path):
    info = items.set_index("item_id", drop=False)
    rows = [(int(o.order_index), info.loc[int(o.item_id)]) for o in order.itertuples()]
    assert [n for n, _ in rows] == list(range(1, N_ROWS + 1))
    wb = Workbook(); wb.remove(wb.active)
    m51.build_labels_sheet(wb, labels)
    anchors = build_card_sheets(wb, rows)
    build_rating_sheet(wb, rows, rater, anchors)
    build_instructions(wb, rater)
    wb._sheets = [wb[s] for s in ["안내", "평가표", "카드_NYC", "카드_Chicago", "카드_LA", "_labels"]]
    wb.active = 0
    wb.security = WorkbookProtection(lockStructure=True)
    wb.properties.creator = "hotel review clustering evaluation (additional panel)"
    wb.properties.title = f"panel rating — {rater}"
    if os.path.exists(out_path):
        os.chmod(out_path, stat.S_IWRITE | stat.S_IREAD)
    wb.save(out_path)
    os.chmod(out_path, stat.S_IREAD)                       # masters are read-only: sessions are run on COPIES, never on these files


def verify_workbook(path, rater, items, order, labels):
    fails = []
    chk = lambda cond, msg: None if cond else fails.append(msg)
    wb = load_workbook(path)
    chk(wb.sheetnames == ["안내", "평가표", "카드_NYC", "카드_Chicago", "카드_LA", "_labels"], f"sheet order {wb.sheetnames}")
    chk(wb.security is not None and wb.security.lockStructure, "workbook structure not locked")
    ws = wb["평가표"]
    chk(ws[f"{HIDDEN_COL}1"].value == rater and ws[f"{HIDDEN_COL}2"].value == MARKER and ws[f"{HIDDEN_COL}3"].value == N_ROWS, "hidden marker cells")
    chk(ws.column_dimensions[HIDDEN_COL].hidden, "hidden column visible")
    nxt = len(HEADERS) + 1                                   # first column after the headers (the hidden marker column in the code variant)
    chk([ws.cell(row=3, column=j).value for j in range(1, len(HEADERS) + 1)] == HEADERS
        and (chr(64 + nxt) == HIDDEN_COL or ws.cell(row=3, column=nxt).value is None) and len(HEADERS) < ord(HIDDEN_COL) - 64, "rating headers differ")
    info = items.set_index("item_id")
    expect = order.sort_values("order_index").item_id.astype(int).tolist()
    got = [ws.cell(row=DATA_ROW0 + i, column=COL["item_id"]).value for i in range(N_ROWS)]
    chk(got == expect, "item order differs from the rater order CSV")
    chk(ws.cell(row=DATA_ROW0 + N_ROWS, column=COL["item_id"]).value is None, f"more than {N_ROWS} data rows")
    for i, iid in enumerate(expect):
        r = DATA_ROW0 + i; row = info.loc[iid]
        chk(ws.cell(row=r, column=COL["no"]).value == i + 1, f"row {r}: No")
        if SHOW_CITY:
            chk(ws.cell(row=r, column=COL["city"]).value == CITY_DISPLAY[row["city"]], f"row {r}: city")
        if SHOW_CODE:
            chk(ws.cell(row=r, column=COL["code"]).value == row["model_code"], f"row {r}: code")
            chk(ws.cell(row=r, column=COL["code"]).font.b is True, f"row {r}: code not bold (round 2 showed it in bold)")
        chk(ws.cell(row=r, column=COL["theme"]).number_format == "@" and ws.cell(row=r, column=COL["memo"]).number_format == "@", f"row {r}: label/memo not text-formatted")
        chk(ws.cell(row=r, column=COL["kw"]).value == row["top15_keywords"] and len(str(row["top15_keywords"]).split(", ")) == 15, f"row {r}: keywords")
        link = ws.cell(row=r, column=COL["card"]).hyperlink
        chk(link is not None and link.location.startswith(f"'카드_{CITY_DISPLAY[row['city']]}'!A"), f"row {r}: card link")
        if link is not None:
            cs, arow = link.location.split("!A")
            want_h = (f"■ No. {i + 1} · Item {iid}" + (f" · Model {row['model_code']}" if SHOW_CODE else "")
                      + (f" · {CITY_DISPLAY[row['city']]}" if SHOW_CITY else ""))
            chk(wb[cs.strip("'")].cell(row=int(arow), column=1).value == want_h, f"row {r}: card header mismatch (number, item, code, city)")
        for j in range(COL["theme"], COL["memo"] + 1):
            chk(ws.cell(row=r, column=j).protection.locked is False and ws.cell(row=r, column=j).value is None, f"row {r}: input cell {j}")
        for j in range(1, COL["theme"]):
            chk(ws.cell(row=r, column=j).protection.locked is not False, f"row {r}: fixed cell {j} unlocked")
    chk(ws.protection.sheet, "rating sheet unprotected")
    rngs = {str(dv.sqref): dv.formula1 for dv in ws.data_validations.dataValidation}
    chk(rngs.get(f"{L('coh')}{DATA_ROW0}:{L('dis')}{DATA_ROW0 + N_ROWS - 1}") == '"1,2,3,4,5"', f"scale validation {rngs}")
    chk(rngs.get(f"{L('theme')}{DATA_ROW0}:{L('theme')}{DATA_ROW0 + N_ROWS - 1}") == "theme_labels", "theme validation")
    chk(sum(len(cf.rules) for cf in ws.conditional_formatting) >= 3, "conditional formatting (blank + out-of-range + non-label) missing")
    chk(ws.cell(row=DATA_ROW0 + BREAK_AFTER - 1, column=COL["no"]).value == BREAK_AFTER
        and ws.cell(row=DATA_ROW0 + BREAK_AFTER - 1, column=COL["no"]).fill.fgColor.rgb.endswith(BREAK_FILL), "break cell (No. 36) not marked")
    lab = wb["_labels"]
    chk(lab.sheet_state == "hidden" and lab.protection.sheet, "_labels visible or unprotected")
    chk([lab.cell(row=i, column=1).value for i in range(2, 22)] == labels and lab.cell(row=22, column=1).value is None, "label list differs")
    n_reviews = 0
    for city in CITIES:
        cs = wb[f"카드_{CITY_DISPLAY[city]}"]
        chk(cs.protection.sheet, f"card sheet {city} unprotected")
        joined = "\n".join(str(c.value) for rr in cs.iter_rows(max_col=2) for c in rr if isinstance(c.value, str))
        chk(m51.RX_EMAIL.search(joined) is None and m51.RX_PHONE.search(joined) is None, f"e-mail / phone pattern on card sheet {city}")
        bodies = [str(c.value) for rr in cs.iter_rows(min_col=2, max_col=2) for c in rr if isinstance(c.value, str) and not c.value.startswith("▲")]
        n_reviews += len(bodies)
        wanted = [m51.clean(str(info.loc[iid][f"review_{j}"])) for iid in expect if info.loc[iid]["city"] == city for j in range(1, 9)]
        chk(bodies == wanted, f"card review texts differ from the item file ({city}: {len(bodies)} vs {len(wanted)})")
    chk(n_reviews == 8 * N_ROWS, f"{n_reviews} review cells (expected {8 * N_ROWS})")
    # nothing outside the review bodies may reveal model, code, set type, cluster or polarity
    ident = re.compile(r"M6PM|uniAlpha|DASOM|SBERT|KNOSYS|Arm ?A\b|set_type|cluster_id|model_code|\bboundary\b|\banchor\b|" +
                       ("" if SHOW_CODE else r"\bModel\b|") + r"POSITIVE|NEGATIVE|\bCluster \d|E12|앵커|세트 유형|attention|uniform", re.I)
    meta = []
    for s in wb.worksheets:
        for rr in s.iter_rows():
            for c in rr:
                if isinstance(c.value, str) and not (s.title.startswith("카드_") and c.column == 2) and s.title != "_labels" \
                        and not (s.title == "평가표" and c.column == COL["kw"] and c.row >= DATA_ROW0):     # keyword lists are content, not metadata
                    meta.append(c.value)
    meta.append(str(wb.properties.creator) + " " + str(wb.properties.title))
    hit = ident.search("\n".join(x for x in meta if x != MARKER and not x.startswith("키워드:")))
    chk(hit is None, f"identifier in sheet metadata or properties: {hit.group(0) if hit else ''}")
    codes = [c.value for rr in wb["평가표"].iter_rows(min_row=DATA_ROW0) for c in rr if c.value in ("P", "Q")]
    heads = [str(c.value) for city in CITIES for rr in wb[f"카드_{CITY_DISPLAY[city]}"].iter_rows(max_col=1) for c in rr
             if isinstance(c.value, str) and c.value.startswith("■")]
    if SHOW_CODE:
        chk(len(codes) == N_ROWS and all(" · Model " in h for h in heads) and len(heads) == N_ROWS, "partition-code variant: code column / card headers incomplete")
    else:
        chk(not codes and not any("Model" in h for h in heads), "a model code (P/Q) is present although the build has no partition code")
    ins = "\n".join(str(c.value) for rr in wb["안내"].iter_rows() for c in rr if isinstance(c.value, str))
    chk(rater in ins and "10분" in ins and "순서대로" in ins and "블라인드" in ins and "별개의 항목" in ins and f"{N_ROWS}개" in ins
        and f"No. {BREAK_AFTER} 항목" in ins and "이 워크북만" in ins, "instruction text incomplete")
    chk(("같은 City·같은 Model 코드" in ins and "이전 평가의 코드와 무관" in ins) if SHOW_CODE
        else ("다른 모델의 대응 클러스터" in ins and "15개 중 10개 이상" in ins and "비교 대상에서 제외" in ins and "같은 City·같은 Model" not in ins
              and "낮추지" not in ins), "Distinctiveness note does not match the build variant")
    cells = [c.value for rr in wb["안내"].iter_rows() for c in rr if isinstance(c.value, str)]
    if SHOW_CODE:
        chk("⑤" + R2_DIST_NOTE[1:] in cells, "note ⑤ is not the round-2 Distinctiveness note verbatim")
        chk(any(v.startswith("①  ") and "P·Q는 이번 평가에서 새로 붙인 코드이며 이전 평가의 코드와 무관합니다." in v for v in cells), "note ① lacks the sentence on the new codes")
    chk(any(v.startswith("⑥  세션 중에는 이 워크북만 열어 주세요.") and v.endswith("다른 칸에서 복사해 붙여넣지 마세요.") for v in cells), "note ⑥ incomplete")
    if not SHOW_CODE:      # the '10 of 15' rule must describe THIS item set: >= 10 shared keywords <=> same cluster twice or the other partition
        kws = {int(r.item_id): (r.city, r.model_code, int(r.cluster_id), set(str(r.top15_keywords).split(", "))) for r in items.itertuples()}
        ids = sorted(kws); bad = 0
        for a_ in range(len(ids)):
            for b_ in range(a_ + 1, len(ids)):
                ca, pa, ka, sa = kws[ids[a_]]; cb, pb, kb, sb = kws[ids[b_]]
                if ca == cb and len(sa & sb) >= 10 and pa == pb and ka != kb:
                    bad += 1                                   # two different clusters of ONE partition would be excluded by the rule
        chk(bad == 0, f"note ⑤: {bad} same-partition cluster pairs share 10+ keywords — the '10 of 15' rule would exclude real other clusters")
    scale_txt = [t for _, d, a in M51_SCALES for t in (d, a)]
    chk(all(t in ins for t in scale_txt), "scale definitions / anchors differ from round 2 (scripts/51)")
    chk(wb["안내"].protection.sheet, "instruction sheet unprotected")
    return fails


PYEXE = "python"
_D1_BOX = ("""> **교신저자 결정 (2026-11-14 승인, 실행 로그에 원문 기록).** D1: 블라인드 코드 P/Q를 2차의 A/B와 같은 방식으로 보이고, Distinctiveness 안내는
> 2차 문구(같은 City·같은 코드의 다른 항목과 비교)를 쓴다. 안내 ⑥은 유지한다. D3: 평가자별 순서는 anchor를 1–36번에 6개·37–72번에 6개 두고,
> 키워드 목록이 같은 항목 쌍 12개를 서로 12행 이상 떨어뜨린다. D2: 경계 근접도에 대한 민감도 분석 세 가지를 집계 계획에 넣는다(61).
> 이 구성은 `scripts\\59_e12_7_build_workbooks.py --partition_code`로 만든 것이다. 옵션 없이는 59가 배포용 빌드를 거부한다.
""" if SHOW_CODE else f"""> **이 구성은 교신저자 결정 D1(2026-11-14: 블라인드 코드 P/Q 표시)과 다르다. 배포하지 않는다.** 결정된 구성은 아래 명령으로 만든다.
> `"{PYEXE}" scripts\\59_e12_7_build_workbooks.py --partition_code`
""")
README = f"""# E12-7 추가 패널(3차) 평가 워크북 — 배포·회수 안내 (교신저자·감독자용, **평가자에게 보내지 않는다**)

**생성:** `scripts/59_e12_7_build_workbooks.py` (자료: `outputs/E12/E12_7_panel_items.csv`, 순서 `E12_7_rater_order_r1..r4.csv`), 표식 `{MARKER}`
**현재 워크북 구성:** {"구획 코드(P/Q) 표시 — Distinctiveness 비교 범위가 2차와 같다(같은 City·같은 코드)" if SHOW_CODE else "구획 코드 없음(지시서 §3.4 그대로) — Distinctiveness 비교 범위가 2차와 다르다"}

{_D1_BOX}
**명령은 모두 아래 폴더에서, 아래 파이썬으로 실행한다**(그냥 `python`이라고 치면 다른 설치본이 잡혀 실패한다).
명령 프롬프트(cmd.exe) 기준으로 적었다: `cd /d {BASE}`  그리고  `"{PYEXE}" scripts\\<스크립트 이름> ...`
PowerShell에서는 `Set-Location {BASE}`  그리고  `& "{PYEXE}" scripts\\<스크립트 이름> ...` 처럼 맨 앞에 `&`를 붙인다.

| 파일 (`outputs/E12/panel3_workbooks/`, 읽기 전용 원본) | 평가자 |
|---|---|
| `E12_7_panel_workbook_r1.xlsx` … `_r4.xlsx` | 평가자 r1 … r4 (2차와 같은 사람이 같은 코드를 쓴다. 실명은 어디에도 적지 않는다) |

각 워크북: **[안내]** → **[평가표]**({N_ROWS}행 × 입력 4칸) → **[카드_NYC/Chicago/LA]**(항목별 대표 리뷰 8건). 세트 유형과 모형 이름은 워크북에 없다.
평가자별 제시 순서가 다르다. No. {BREAK_AFTER} 항목 뒤 10분 휴식(번호 칸 연두색).
평가자에게는 **자기 워크북의 사본 하나만** 준다. 이 폴더의 원본 파일에서 직접 세션을 진행하거나 저장하지 않는다(원본이 바뀌면 회수 파일과 대조할 기준이 없어진다).
원본은 읽기 전용이라 사본도 읽기 전용으로 복사된다. 사본을 건네기 전에 파일 속성에서 '읽기 전용'을 해제해, 평가자가 같은 파일에 그대로 저장할 수 있게 한다(다른 이름으로 저장하면 파일이 둘이 된다).
설계 동결(아래 0단계) 뒤에는 59를 다시 실행하지 않는다(`--test`와 `--readme_only`만 예외). 다시 만들면 내용이 같아도 파일 해시가 달라져 등록이 거부된다.
이 안내문과 다른 평가자의 파일은 보내지 않는다.

## 세션과 입력 파일 규칙 (E12-7 지시서 §4 + 독립 검토 반영)

0. **설계 동결(배포 전, 한 번)**: 워크북 구성이 확정되면 `"{PYEXE}" scripts\\62_e12_7_design_freeze.py --write`.
   항목표·제시 순서·배포 워크북·2차 기준 자료·스크립트의 해시가 `E12_7_design_freeze.csv`와 실행 로그에 남는다.
   동결이 없거나 동결 뒤 파일이 바뀌면 60은 등록을, 61은 집계를 거부한다. 첫 워크북을 등록한 뒤에는 항목표·순서·배포 워크북·2차 기준 자료가 바뀐 동결을 만들 수 없다(스크립트만 바뀐 경우에는 `--reason`과 함께 다시 동결할 수 있다).
   단, 집계 스크립트 50·61은 첫 동결 뒤에 바꾸지 않는다(바꾸면 14의 "첫 동결과 동일" 점검이 계속 실패로 남는다). 확인: `... 62_e12_7_design_freeze.py --check`
1. **세션 기록**: 세션마다 `outputs/E12/E12_7_session_log.csv`에 교신저자가 한 줄을 적는다(엑셀로 열어 적고 CSV로 저장해도 된다). 실명은 적지 않는다.
   `rater`(r1–r4) · `date`(YYYY-MM-DD) · `start_time`·`end_time`(HH:MM, 24시간) · `mode`(대면/화상) · `supervisor`(코드) ·
   `same_person_as_round2`(yes/no: 2차에서 같은 코드를 쓴 사람인가) · `round2_materials_closed`(yes/no: 세션 중 2차 워크북·점수를 열지 않았는가) ·
   `round2_results_known_to_rater`(yes/no: 평가자가 2차의 코드 해제 결과나 집계 결과를 이미 알고 있는가) · `notes`.
2. **입력 파일**: 세션이 끝날 때 평가자가 저장한 워크북이 유일한 입력이다. **평가자가 자리를 뜨기 전에** 등록한다. 평가자가 워크북을 저장하고 엑셀을 닫은 뒤에 등록하며, 수령 기록 CSV는 닫아 둔다.
   `"{PYEXE}" scripts\\60_e12_7_register_extract.py --register r1 "<받은 파일 경로>"`
   SHA-256이 수령 기록과 실행 로그에 남고, 읽기 전용 사본이 보관되며, 곧바로 엄격 검증 결과(빈칸, 범위 밖 값, 행 순서, 수식, 배포본과 다른 칸)가 출력된다.
   검증을 통과하면 출력된 SHA-256을 그 자리에서 평가자와 공저자에게 보내 둔다(수령 기록의 외부 증빙).
3. **수정 금지**: 워크북의 점수·라벨은 누구도 고치지 않는다. 검증에서 문제가 나오면 손으로 복원하지 말고, **평가자가 직접** 채우거나 다시 저장한 파일을
   `... --register r1 "<경로>" --supersede "사유"`로 새로 등록한다(앞 파일의 기록은 남는다).
   다른 평가자의 파일을 잘못 등록했거나 엉뚱한 파일을 등록한 경우에도 같은 방법으로 바로잡는다: `--supersede "운영자 실수: 다른 파일을 등록함"`.
   세션 기록(CSV)의 형식 문제는 평가자 파일과 무관하다. 교신저자가 세션 기록을 고친 뒤 `--extract`를 다시 실행하면 된다.
4. **AI 참고본 금지**: 평정이 끝나고 집계가 저장될 때까지 AI가 평정한 워크북·응답 파일(참고본)을 만들지 않는다.
   (코드 시험은 난수로 만든 가상 자료를 임시 폴더에서만 쓰고 지운다. 채운 워크북 파일은 만들지 않는다.)
5. **다른 자료 금지**: 세션 중에는 배포한 3차 워크북만 연다. 2차 워크북(`E12_panel_workbook_rK.xlsx`)과 그 사본·출력물, 2차 점수는 열거나 참고하지 않는다
   (72개 항목의 City·키워드 목록이 2차 워크북의 행과 같아서, 2차 파일을 보면 A/B 코드와 자신의 이전 점수를 찾을 수 있다).
   2차의 코드 해제 결과와 집계 결과는 3차 세션이 모두 끝날 때까지 평가자에게 알리지 않는다.
6. **집계**: 네 파일이 모두 등록·검증되면
   `"{PYEXE}" scripts\\60_e12_7_register_extract.py --extract`  → `panel3_responses_r1..r4.csv` (해시·세션 기록·완전성·배포본 대조)
   `"{PYEXE}" scripts\\61_e12_7_panel_aggregate.py`             → 집계 저장·해시 기록(동결) → 키 열람 → 모형별 행 추가
   `"{PYEXE}" scripts\\14_collect_and_verify.py --strict`
   응답 CSV는 손대지 않는다(61이 등록된 워크북에서 다시 읽어 대조한다). 61은 동결 뒤 입력이 바뀌면 멈춘다. 옵션 없이 실행한다(실제 자료에서는 다른 설정을 거부한다).
"""


def design_frozen():
    """A design freeze exists (table on disk or a DESIGN FREEZE line in the run log): the masters are pinned."""
    lp = os.path.join(OUT, "E12_run_log.md")
    return os.path.exists(os.path.join(OUT, "E12_7_design_freeze.csv")) or bool(
        os.path.exists(lp) and re.search(r"^- \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[E12-7\] " + "DESIGN (RE-)?FREEZE: ", open(lp, encoding="utf-8").read(), re.M))


def main():
    args = ARGS if ARGS is not None else _parser().parse_args()
    readme = os.path.join(OUT, "E12_7_README_배포안내.md") if PRODUCTION else os.path.join(OUT_DIR, "README_NOT_FOR_RATERS.md")
    if args.readme_only:
        with open(readme, "w", encoding="utf-8") as f:
            f.write(README)
        print("[59] README rewritten:", readme); return
    if PRODUCTION and not args.test and (os.path.exists(os.path.join(OUT, "E12_7_workbook_receipts.csv")) or os.path.isdir(os.path.join(OUT, "panel3_returned"))):
        raise SystemExit("[59] ABORT: round-3 workbooks have been registered — the distributed set is frozen")
    if PRODUCTION and not args.test and not (SHOW_CODE and SHOW_CITY):
        raise SystemExit("[59] REFUSED: the production set is built with --partition_code and with the City column (author decision D1, 2026-11-14: "
                         "blind code P/Q shown, round-2 Distinctiveness wording). Any other layout can only be a trial build (--out_dir <other folder>).")
    if PRODUCTION and not args.test and design_frozen():
        if not args.rebuild_after_freeze.strip():
            raise SystemExit("[59] REFUSED: a design freeze exists — the four master workbooks are pinned and a rebuild never gives the same bytes. "
                             "Use --test (read-only check) or --readme_only. A rebuild needs --rebuild_after_freeze \"<reason>\" and then "
                             "62_e12_7_design_freeze.py --write --reason \"<reason>\" (possible only before the first workbook is registered).")
        import datetime
        _glue, _lp = "", os.path.join(OUT, "E12_run_log.md")              # a marker must start a line
        if os.path.exists(_lp) and os.path.getsize(_lp) > 0:
            with open(_lp, "rb") as f:
                f.seek(-1, 2); _glue = "" if f.read(1) == b"\n" else "\n"
        with open(os.path.join(OUT, "E12_run_log.md"), "a", encoding="utf-8") as f:
            f.write(_glue + f"- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [E12-7] 59: master workbooks REBUILT AFTER THE DESIGN FREEZE; reason: "
                    f"{' '.join(args.rebuild_after_freeze.split())} (the freeze must be renewed with 62 --write --reason before any registration)\n")
    os.makedirs(OUT_DIR, exist_ok=True)
    labels = m51.load_labels()
    items = pd.read_csv(ITEMS_CSV, encoding="utf-8-sig")
    assert len(items) == N_ROWS and items.item_id.nunique() == N_ROWS
    ok = True; shas = {}
    for rater in RATERS:
        order = pd.read_csv(os.path.join(OUT, f"E12_7_rater_order_{rater}.csv"))
        assert len(order) == N_ROWS and set(order.item_id.astype(int)) == set(items.item_id.astype(int))
        path = os.path.join(OUT_DIR, f"E12_7_panel_workbook_{rater}.xlsx")
        if not args.test:
            build_workbook(items, order, rater, labels, path)
            print(f"[59] wrote {path}")
        fails = verify_workbook(path, rater, items, order, labels)
        print(f"[59] verify {rater}: {'PASS' if not fails else 'FAIL'} ({len(fails)} issues)")
        for f in fails[:20]:
            print("     -", f)
        ok &= not fails
        shas[rater] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if not args.test and not ok:
        print("[59] verification failed — E12_7_workbook_build.json and the README were NOT written")
    if not args.test and ok:
        import datetime
        cfg = {"marker": MARKER, "show_city": SHOW_CITY, "partition_code": SHOW_CODE,
               "variant": "partition_code" if SHOW_CODE else "no_partition_information",
               "distinctiveness_scope": ("same City and same blind code (as round 2)" if SHOW_CODE
                                         else "same City, no partition information (differs from round 2)"),
               "items_sha256": hashlib.sha256(open(ITEMS_CSV, "rb").read()).hexdigest(),
               "workbook_sha256": shas, "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        with open(BUILD_JSON, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
        with open(readme, "w", encoding="utf-8") as f:
            f.write(README)
        old = os.path.join(WB_DIR, "README_배포안내.md")           # v1 put the supervisor README inside the folder that is sent out
        if PRODUCTION and os.path.exists(old):
            os.remove(old)
    print("[DONE] 59 workbooks", "ALL PASS" if ok else "FAILURES", "| city column:", "shown" if SHOW_CITY else "hidden",
          "| partition code:", "shown (P/Q)" if SHOW_CODE else "not shown", "| dir:", OUT_DIR)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
