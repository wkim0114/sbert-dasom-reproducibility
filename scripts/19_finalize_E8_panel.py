# NOTE (handoff copy): rater names redacted to anonymous ids; the operational original lives in scripts/.
"""
19_finalize_E8_panel.py  —  E8 (R3-M8): finalize the 4-rater panel from 6 returned workbooks
============================================================================================
6 raters returned workbooks (outputs/E8_returned/). The paper uses a 4-rater panel.

PANEL SELECTION RULE (fixed BEFORE looking at agreement statistics; content-blind):
  1. The external hotel-management professor is always included (R3-M8 explicitly asks
     for domain experts; pre-registered design, Acknowledgements).
  2. The remaining 3 seats go to NON-AUTHOR raters (independence-first: stronger than the
     original '3 authors + professor' plan because it removes self-assessment bias entirely),
     taken in order of valid submission within the initial collection window.
       - ext2 2026-08-12, ext3 2026-08-21, ext1 2026-08-21  -> included
       - ext4_late: first return (08-06) was an EMPTY workbook; valid ratings arrived only
         2026-08-24 after re-request -> excluded from the panel, kept as robustness check.
       - author1-1 (author): excluded from the quantitative panel (independence);
         ratings + 30 per-cluster notes retained for qualitative interpretation.
  NOTE: the chosen panel does NOT maximize agreement among the 15 possible 4-subsets
  (author-including subsets score higher) — evidence the selection is not cherry-picked.

Outputs:
  outputs/E8_ratings_filled.csv        panel (4 raters x 30) -> input to 13 --analyze
  outputs/E8_ratings_all_raters.csv    all 6 raters parsed (transparency / robustness)
  outputs/E8_rater_panel.csv           provenance + role + inclusion decision per rater
                                       (contains real names — EXCLUDE from handoff/shipping)
  outputs/E8_agreement_sensitivity.csv robustness: panel w/o the instruction-example item
                                       (nyc c5), all-6, panel+late-rater
Then run:  python 13_human_eval_prep.py --analyze
"""
import os, sys, io, importlib.util
import numpy as np
import pandas as pd
from openpyxl import load_workbook

_ORIG = sys.stdout
def _load(name, fname):
    base = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(name, os.path.join(base, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sys.stdout is not _ORIG:
        _load._keep.append(sys.stdout); sys.stdout = _ORIG
    return m
_load._keep = []

m18 = _load("m18", "18_collect_E8_excel.py")
m13 = _load("m13", "13_human_eval_prep.py")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
RET = os.path.join(BASE, "outputs", "E8_returned")
OUT = os.path.join(BASE, "outputs")
CITY_MAP = {"NYC": "nyc", "Chicago": "chicago", "LA": "la"}
DIMS = ["coherence_1to5", "actionability_1to5", "distinctiveness_1to5"]

# rater_id (official) -> (file, role, in_panel, note)
RATERS = {
    "hotel_prof": ("E8_rating_workbook_hotel_corres.xlsx",
                   "외부 호텔경영학과 교수 (domain expert, Acknowledgements)", True,
                   "사전 설계·R3-M8 요구상 필수 포함. 제출 2026-08-01."),
    "ext1": ("E8_rating_workbook_ext1.xlsx", "비저자 외부 평가자 (ext1)", True,
             "유효 제출 2026-08-21 (기간 내)."),
    "ext2": ("E8_rating_workbook_ext2.xlsx", "비저자 외부 평가자 (ext2)", True,
             "유효 제출 2026-08-12 (기간 내)."),
    "ext3": ("E8_rating_workbook_ext3.xlsx", "비저자 외부 평가자 (ext3)", True,
             "유효 제출 2026-08-21 (기간 내)."),
    "author": ("E8_rating_workbook_author1-1_26.08.01.xlsx", "저자", False,
               "독립성 원칙으로 정량 패널 제외; 평정+클러스터별 메모 30건은 정성 해석에 활용."),
    "ext4_late": ("E8_rating_workbook_ext4_late.xlsx", "비저자 외부 평가자 (ext4_late)", False,
                  "최초 회신(08-06)이 공란; 유효 평정은 재요청 후 2026-08-24 도착 → 패널 제외, 강건성 검증에 사용."),
}


def read_workbook(path, rater_id):
    wb = load_workbook(path, data_only=True)
    ws = wb["평가표"]
    rows = []
    for i in range(30):
        r = 4 + i
        theme = ws.cell(row=r, column=7).value
        theme = m18.normalize_label(theme) if theme is not None else ""
        if m18.na_key(theme) in m18.NA_KEYS:
            theme = ""
        vals = []
        for col in (8, 9, 10):
            v = ws.cell(row=r, column=col).value
            assert not isinstance(v, bool) and v is not None, f"{rater_id} row {r} col {col}: invalid {v!r}"
            f = float(v); assert f == int(f) and 1 <= f <= 5, f"{rater_id} row {r}: {v!r} not 1-5"
            vals.append(int(f))
        assert theme, f"{rater_id} row {r}: empty theme label"
        notes = ws.cell(row=r, column=11).value
        rows.append({"rater": rater_id,
                     "city": CITY_MAP[str(ws.cell(row=r, column=2).value).strip()],
                     "cluster": int(ws.cell(row=r, column=3).value),
                     "polarity": str(ws.cell(row=r, column=4).value).strip().lower(),
                     "theme_label": theme, **dict(zip(DIMS, vals)),
                     "notes": str(notes).strip() if notes not in (None, "") else ""})
    return rows


def agreement(df, label="set"):
    """Fleiss kappa (same function as 13) + ICC(A,k) per dim."""
    import pingouin as pg
    fk = m13.fleiss_kappa_from_labels(df)
    out = {"set": label, "n_raters": df.rater.nunique(),
           "n_items": df.groupby(["city", "cluster"]).ngroups, "fleiss_kappa": round(fk, 4)}
    for dim in DIMS:
        dd = df.assign(target=df.city + "_" + df.cluster.astype(str))[["rater", "target", dim]]
        icc = pg.intraclass_corr(data=dd, targets="target", raters="rater", ratings=dim)
        out["ICC2k_" + dim.split("_")[0]] = round(float(icc[icc.Type == "ICC(A,k)"].ICC.iloc[0]), 4)
    return out


def main():
    all_rows = {}
    for rid, (fname, role, in_panel, note) in RATERS.items():
        rows = read_workbook(os.path.join(RET, fname), rid)
        assert len(rows) == 30
        all_rows[rid] = rows
        print(f"[19] parsed {rid:<10} ({fname}) — 30/30 valid")

    panel_ids = [r for r, v in RATERS.items() if v[2]]
    panel = pd.DataFrame([x for r in panel_ids for x in all_rows[r]])
    allr = pd.DataFrame([x for r in RATERS for x in all_rows[r]])

    for df, name in ((panel, "E8_ratings_filled.csv"), (allr, "E8_ratings_all_raters.csv")):
        tmp = os.path.join(OUT, name + ".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, os.path.join(OUT, name))
        print(f"[19] wrote {name}  ({len(df)} rows)")

    prov = pd.DataFrame([{"rater_id": r, "file": v[0], "role": v[1],
                          "in_panel": v[2], "decision_note": v[3]} for r, v in RATERS.items()])
    prov.to_csv(os.path.join(OUT, "E8_rater_panel.csv"), index=False, encoding="utf-8-sig")
    print("[19] wrote E8_rater_panel.csv (real names — exclude from handoff)")

    sens = [agreement(panel, "panel_4raters (official; = 13 --analyze)")]
    sens.append(agreement(panel[~((panel.city == "nyc") & (panel.cluster == 5))],
                          "panel_wo_nyc5 (instruction-example item removed)"))
    sens.append(agreement(allr, "all_6_raters"))
    five = allr[allr.rater.isin(panel_ids + ["ext4_late"])]
    sens.append(agreement(five, "panel+late_rater (5 raters)"))
    sdf = pd.DataFrame(sens)
    sdf.to_csv(os.path.join(OUT, "E8_agreement_sensitivity.csv"), index=False, encoding="utf-8")
    print("[19] wrote E8_agreement_sensitivity.csv")
    print(sdf.to_string(index=False))
    print("\n[19] panel per-dim means: " +
          ", ".join(f"{d.split('_')[0]}={panel[d].mean():.2f}" for d in DIMS))
    print("[19] next:  python 13_human_eval_prep.py --analyze")


if __name__ == "__main__":
    main()
