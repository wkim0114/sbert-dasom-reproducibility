"""
60_e12_7_register_extract.py  —  E12-7 §4: receipt registry for the round-3 workbooks + strict extraction
==========================================================================================================
The workbook a rater saves at the end of the supervised session is the ONLY input. This script enforces the file rules:

  --init                         create the empty session log (E12_7_session_log.csv, header only) if it does not exist
  --register rK "<path>"         on receipt (while the rater is still present): SHA-256 + size + timestamp ->
                                 E12_7_workbook_receipts.csv AND one line in the run log; a byte-identical copy is stored
                                 READ-ONLY as panel3_returned/E12_7_panel_workbook_rK.xlsx. The original file name is not
                                 recorded (it may carry a name). The file is registered whatever its state (the receipt is the
                                 record of what was received) and is then validated at once; issues are printed and the exit
                                 code is 2. A second file for the same rater is refused unless --supersede "<reason>" is given
                                 (the RATER completed / re-saved the workbook — files are never repaired by hand); the earlier
                                 receipt stays in the registry, marked superseded, and its copy is kept read-only.
  --extract                      for every rater r1..r4: an active receipt exists; the stored copy still has the registered hash;
                                 the session log has one complete, well-formed row; the workbook passes the strict validation:
                                 marker, rater id, 72 rows in the rater's order, labels present, scales integer 1..5, no formula
                                 in an input cell, and every cell that is not an input cell equals the distributed workbook
                                 (what the rater read is what was sent). Only then panel3_responses_rK.csv and a row in
                                 E12_7_extraction_manifest.csv (workbook hash, response-file hash) are written. Any issue ->
                                 nothing is written for that rater and an older response file of that rater is moved to _stale/.
Response files are never edited: 61 re-reads the registered workbooks and compares.
This script never opens E12_7_key.csv and never writes into a workbook.
Usage: python 60_e12_7_register_extract.py --init | --register r1 "<file>" [--supersede "<reason>"] | --extract [--data_dir D] [--log F]
"""
import os, re, sys, io, stat, shutil, hashlib, zipfile, argparse, datetime, importlib.util
import pandas as pd
from openpyxl import load_workbook

if hasattr(sys.stdout, "buffer") and (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
_spec = importlib.util.spec_from_file_location("m59", os.path.join(BASE, "scripts", "59_e12_7_build_workbooks.py"))
m59 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(m59)        # layout constants of the distributed workbooks
COL, DATA_ROW0, N_ROWS, HIDDEN_COL, MARKER, CITY_DISPLAY = m59.COL, m59.DATA_ROW0, m59.N_ROWS, m59.HIDDEN_COL, m59.MARKER, m59.CITY_DISPLAY
RATERS = ["r1", "r2", "r3", "r4"]
DIMS = [("coherence", "coh"), ("actionability", "act"), ("distinctiveness", "dis")]
NA_KEYS = {"na", "none", "null", "nan", ""}
YESNO = ["same_person_as_round2", "round2_materials_closed", "round2_results_known_to_rater"]
SESSION_COLS = ["rater", "date", "start_time", "end_time", "mode", "supervisor"] + YESNO + ["notes"]
RECEIPT_COLS = ["rater", "sha256", "bytes", "registered_at", "status", "reason", "wb_modified_utc"]
MANIFEST_COLS = ["rater", "workbook_sha256", "responses_sha256", "rows", "extracted_at", "session_log_sha256"]
RESPONSE_COLS = ["item_id", "rater", "theme_label", "coherence", "actionability", "distinctiveness", "order_index", "notes"]
REAL_LOG = os.path.join(OUT, "E12_run_log.md")
_n = lambda q: os.path.normcase(os.path.realpath(q))


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def paths(data_dir, log=None):
    real = _n(data_dir) == _n(OUT)
    if log is None:
        log = REAL_LOG if real else os.path.join(data_dir, "E12_run_log.md")     # a test directory never writes the real run log
    if real != (_n(log) == _n(REAL_LOG)):                 # both directions: no foreign log (or NUL) for the real data, no real log for tests
        raise SystemExit("[60] REFUSED: --data_dir = outputs/E12 is logged only in outputs/E12/E12_run_log.md, and that log is written only for outputs/E12")
    return {"receipts": os.path.join(data_dir, "E12_7_workbook_receipts.csv"), "session": os.path.join(data_dir, "E12_7_session_log.csv"),
            "manifest": os.path.join(data_dir, "E12_7_extraction_manifest.csv"), "returned": os.path.join(data_dir, "panel3_returned"),
            "blind": os.path.join(data_dir, "E12_7_panel_stats_blind.csv"), "log": log, "data_dir": data_dir, "real": real}


def freeze_problems(p):
    """Real data only: the design freeze (62) must exist, be clean and precede the first registration. Tests are exempt."""
    if not p["real"]:
        return []
    spec = importlib.util.spec_from_file_location("m62", os.path.join(BASE, "scripts", "62_e12_7_design_freeze.py"))
    m62 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m62)
    return m62.status(p["log"])


def registry_order_problems(p, rec, rater):
    """Receipt rows are appended in registration order: per rater they must equal the registration lines of the run log,
    all but the last superseded and the last one active."""
    logt = open(p["log"], encoding="utf-8").read() if os.path.exists(p["log"]) else ""
    reg = [h for q, h in re.findall(r"^- \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[E12-7\] " + r"workbook registered: (r\d) sha256=([0-9a-f]{64})", logt, re.M) if q == rater]   # whole log lines only
    rr = rec[rec.rater == rater]
    if reg != rr.sha256.tolist() or rr.status.tolist() != ["superseded"] * (len(rr) - 1) + ["active"] * min(1, len(rr)):
        return [f"[{rater}] receipt rows / status do not follow the registration lines of the run log (the active receipt must be the last registered workbook)"]
    return []


def log_line(p, text):
    glue = ""                                             # a marker must start a line: give an unterminated last entry its line end first
    if os.path.exists(p["log"]) and os.path.getsize(p["log"]) > 0:
        with open(p["log"], "rb") as f:
            f.seek(-1, 2); glue = "" if f.read(1) == b"\n" else "\n"
    with open(p["log"], "a", encoding="utf-8") as f:
        f.write(glue + f"- {now()} [E12-7] {' '.join(str(text).split())}\n")


def normalize_label(theme):
    s = " ".join(str(theme).split())
    return re.sub(r"\s*/\s*", " / ", s)


def load_receipts(p):
    if not os.path.exists(p["receipts"]):
        return pd.DataFrame(columns=RECEIPT_COLS)
    rec = pd.read_csv(p["receipts"], dtype=str, keep_default_na=False)
    for c in RECEIPT_COLS:
        if c not in rec.columns:
            rec[c] = ""
    return rec[RECEIPT_COLS]


def wb_modified_utc(path):
    """Last-saved time stored inside the workbook (docProps/core.xml, UTC). Only the timestamp is read — never the creator
    or lastModifiedBy fields, which may hold an account name."""
    try:
        with zipfile.ZipFile(path) as z:
            m = re.search(r"<dcterms:modified[^>]*>([^<]+)</dcterms:modified>", z.read("docProps/core.xml").decode("utf-8", "replace"))
        return m.group(1).strip() if m else ""
    except Exception:
        return ""


def do_init(p):
    fp = freeze_problems(p)
    if fp:
        print("[60] NOTE: the design freeze is not clean yet — registration and extraction will be refused until it is:")
        for x in fp[:6]:
            print("     -", x)
    if os.path.exists(p["session"]):
        try:
            cur = pd.read_csv(p["session"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except Exception:
            cur = None
        if cur is not None and len(cur) == 0 and list(cur.columns) != SESSION_COLS:
            pd.DataFrame(columns=SESSION_COLS).to_csv(p["session"], index=False, encoding="utf-8-sig")
            print(f"[60] session log had no rows; header replaced by the current columns: {p['session']}")
        else:
            print(f"[60] session log already exists: {p['session']}")
        return
    pd.DataFrame(columns=SESSION_COLS).to_csv(p["session"], index=False, encoding="utf-8-sig")
    print(f"[60] created {p['session']} (header only; one row per rater, filled in by the corresponding author; no real names)")


# ───────────────────────────────────────────── validation ─────────────────────────────────────────────
def validate_sheet(ws, rater, items, order):
    """Strict checks on one rating sheet (a worksheet object read with data_only=True). Returns (rows, issues)."""
    issues, rows, seen = [], [], set()
    if str(ws[f"{HIDDEN_COL}1"].value or "").strip() != rater:
        issues.append(f"[{rater}] embedded rater id '{ws[f'{HIDDEN_COL}1'].value}' != '{rater}' (wrong or swapped file)")
    if ws[f"{HIDDEN_COL}2"].value != MARKER:
        issues.append(f"[{rater}] workbook marker missing or altered — not a distributed round-3 workbook ({MARKER})")
    if str(ws[f"{HIDDEN_COL}3"].value).strip() not in (str(N_ROWS), f"{N_ROWS}.0"):
        issues.append(f"[{rater}] row-count marker = {ws[f'{HIDDEN_COL}3'].value!r}, expected {N_ROWS}")
    if ws.cell(row=DATA_ROW0 + N_ROWS, column=COL["item_id"]).value is not None:
        issues.append(f"[{rater}] more than {N_ROWS} data rows")
    info = items.set_index("item_id")
    expect = order.sort_values("order_index").item_id.astype(int).tolist()
    for i in range(N_ROWS):
        r = DATA_ROW0 + i
        try:
            iid = int(ws.cell(row=r, column=COL["item_id"]).value)
        except (TypeError, ValueError):
            issues.append(f"[{rater}] row {r}: item id cell damaged"); continue
        if iid != expect[i]:
            issues.append(f"[{rater}] row {r}: item {iid} out of order (expected {expect[i]})")
        if iid not in info.index:
            issues.append(f"[{rater}] row {r}: unknown item {iid}"); continue
        if iid in seen:
            issues.append(f"[{rater}] row {r}: duplicate item {iid}"); continue
        seen.add(iid)
        it = info.loc[iid]
        if "city" in COL and CITY_DISPLAY.get(it["city"]) != str(ws.cell(row=r, column=COL["city"]).value).strip():
            issues.append(f"[{rater}] row {r} (item {iid}): City cell altered")
        if "code" in COL and str(it["model_code"]) != str(ws.cell(row=r, column=COL["code"]).value).strip():
            issues.append(f"[{rater}] row {r} (item {iid}): code cell altered")
        if " ".join(str(ws.cell(row=r, column=COL["kw"]).value).split()) != " ".join(str(it["top15_keywords"]).split()):
            issues.append(f"[{rater}] row {r} (item {iid}): keyword cell altered")
        theme = ws.cell(row=r, column=COL["theme"]).value
        theme = normalize_label(theme) if theme is not None else ""
        if re.sub(r"[\s/\\#.\-<>]+", "", theme).lower() in NA_KEYS or not re.search(r"[A-Za-z가-힣]", theme):
            issues.append(f"[{rater}] row {r} (item {iid}): theme_label " + (f"'{theme}' is not a label" if theme else "missing"))
            theme = ""
        sc = {}
        for dim, key in DIMS:
            v = ws.cell(row=r, column=COL[key]).value
            try:
                if v is None or isinstance(v, bool) or str(v).strip() == "":
                    raise ValueError
                f = float(v)
                if f != f or f in (float("inf"), float("-inf")) or f != int(f) or not 1 <= int(f) <= 5:
                    raise ValueError
                sc[dim] = int(f)
            except (ValueError, TypeError, OverflowError):
                issues.append(f"[{rater}] row {r} (item {iid}): {dim} " + ("missing" if v is None or str(v).strip() == "" else f"= '{v}' (not an integer 1-5)"))
                sc[dim] = None
        notes = ws.cell(row=r, column=COL["memo"]).value
        rows.append({"item_id": iid, "rater": rater, "theme_label": theme, **sc, "order_index": i + 1,
                     "notes": " ".join(str(notes).split()) if notes is not None else ""})
    return rows, issues


def _norm(v):
    """Cell value for the comparison with the distributed workbook: None == '', whitespace collapsed, 72 == 72.0."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return repr(float(v))
    s = " ".join(str(v).split())
    if re.fullmatch(r"-?\d{1,15}(\.0+)?", s):               # a number stored as text (some programs do this on save) == the number
        return repr(float(s))
    return s


def compare_with_distributed(wbf, rater):
    """Every cell that is not an input cell must equal the workbook that was sent out (wbf = returned workbook, formulas kept)."""
    ref_path = os.path.join(m59.WB_DIR, f"E12_7_panel_workbook_{rater}.xlsx")
    if not os.path.exists(ref_path):
        return [f"[{rater}] distributed workbook not found for the comparison: {ref_path}"]
    ref = load_workbook(ref_path)
    issues = []
    if wbf.sheetnames != ref.sheetnames:
        issues.append(f"[{rater}] sheets {wbf.sheetnames} differ from the distributed workbook {ref.sheetnames}")
    in_lo, in_hi = COL["theme"], COL["memo"]
    for name in ref.sheetnames:
        if name not in wbf.sheetnames:
            continue
        a, b = ref[name], wbf[name]
        n_diff = 0; where = []
        for r in range(1, min(max(a.max_row, b.max_row), a.max_row + 200) + 1):
            for c in range(1, min(max(a.max_column, b.max_column), a.max_column + 20) + 1):
                if name == "평가표" and DATA_ROW0 <= r < DATA_ROW0 + N_ROWS and in_lo <= c <= in_hi:
                    continue                                                 # the rater's input cells
                if _norm(a.cell(row=r, column=c).value) != _norm(b.cell(row=r, column=c).value):
                    n_diff += 1
                    if len(where) < 5:
                        where.append(b.cell(row=r, column=c).coordinate)
        if n_diff:
            issues.append(f"[{rater}] sheet '{name}': {n_diff} cell(s) outside the input area differ from the distributed workbook (first: {', '.join(where)})")
    return issues


def check_workbook(path, rater, items, raw=None):
    """Read-only strict validation of one returned workbook. Returns (rows, issues). raw = the file's bytes when the caller
    has already read (and hashed) them, so that the bytes validated are the bytes hashed."""
    try:
        raw = open(path, "rb").read() if raw is None else raw
        wbv = load_workbook(io.BytesIO(raw), data_only=True)                 # values
        wbf = load_workbook(io.BytesIO(raw), data_only=False)                # formulas as typed
        order = pd.read_csv(os.path.join(OUT, f"E12_7_rater_order_{rater}.csv"), encoding="utf-8-sig")
        rows, issues = validate_sheet(wbv["평가표"], rater, items, order)
        wsf = wbf["평가표"]
        for i in range(N_ROWS):
            for j in range(COL["theme"], COL["memo"] + 1):
                c = wsf.cell(row=DATA_ROW0 + i, column=j)
                if c.data_type == "f":
                    issues.append(f"[{rater}] row {DATA_ROW0 + i}: formula in input cell {c.coordinate} (values must be typed or chosen)")
        issues += compare_with_distributed(wbf, rater)
        return rows, issues
    except zipfile.BadZipFile:
        return [], [f"[{rater}] workbook cannot be read: not a normal .xlsx file (an .xls, a password- or DRM-protected file, or Excel's '~$' lock file). "
                    "Ask the rater to use Save As -> 'Excel 통합 문서 (*.xlsx)' without a password"]
    except KeyError as e:
        return [], [f"[{rater}] workbook cannot be read: the sheet '평가표' was not found ({e}) — a renamed sheet or a 'Strict Open XML' save. "
                    "Ask the rater to use Save As -> 'Excel 통합 문서 (*.xlsx)' and not to rename sheets"]
    except Exception as e:
        return [], [f"[{rater}] workbook cannot be read: {type(e).__name__}: {e}"]


def read_session_log(p):
    if not os.path.exists(p["session"]):
        return None, f"session log {os.path.basename(p['session'])} does not exist (run --init; the corresponding author fills it in)"
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(p["session"], dtype=str, keep_default_na=False, encoding=enc), ""
        except UnicodeDecodeError:
            continue
        except Exception as e:
            return None, f"session log cannot be read: {type(e).__name__}: {e}"
    return None, "session log is neither UTF-8 nor CP949 text — save it as 'CSV UTF-8'"


def _hm(t):
    """Minutes since midnight for H:MM or H:MM:SS (24 h); None otherwise."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::\d{2})?", t.strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m and int(m.group(1)) < 24 and int(m.group(2)) < 60 else None


def _ymd(t):
    """YYYY-MM-DD from 2026-11-20, 2026/11/20, 2026.11.20 or '2026. 11. 20.' (what Excel may write); None otherwise."""
    m = re.fullmatch(r"(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*\.?", t.strip())
    if not m:
        return None
    try:
        return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
    except ValueError:
        return None


YES, NO = {"yes", "y", "예", "네", "true"}, {"no", "n", "아니오", "아니요", "false"}


def session_issues(p, rater):
    """Returns (issues, row or None). The log is entered by the corresponding author, so every issue here is fixable
    without touching rater data. The returned row is normalised (date YYYY-MM-DD, times HH:MM, yes / no)."""
    s, err = read_session_log(p)
    if s is None:
        return [f"[{rater}] {err}"], None
    miss = [c for c in SESSION_COLS if c not in s.columns]
    if miss:
        return [f"[{rater}] session log lacks column(s) {miss} (run --init on an empty log, or add the columns)"], None
    row = s[s.rater.str.strip().str.lower() == rater]
    if len(row) != 1:
        return [f"[{rater}] session log has {len(row)} row(s) for rater code '{rater}' (exactly one expected; codes are r1..r4)"], None
    row = row.iloc[0].copy()
    iss = []
    empty = [c for c in ("date", "start_time", "end_time", "mode", "supervisor") + tuple(YESNO) if not row[c].strip()]
    if empty:
        iss.append(f"[{rater}] session log row incomplete: {empty}")
    if row["date"].strip():
        d = _ymd(row["date"])
        if d is None:
            iss.append(f"[{rater}] session log date '{row['date']}' is not a date like 2026-11-20")
        else:
            row["date"] = d
    a, b = _hm(row["start_time"]), _hm(row["end_time"])
    if row["start_time"].strip() and row["end_time"].strip():
        if a is None or b is None:
            iss.append(f"[{rater}] session log times '{row['start_time']}' / '{row['end_time']}' must be 24-hour HH:MM (e.g. 14:05)")
        elif b <= a:
            iss.append(f"[{rater}] session log end_time is not later than start_time")
        else:
            row["start_time"], row["end_time"] = f"{a // 60:02d}:{a % 60:02d}", f"{b // 60:02d}:{b % 60:02d}"
    bad = []
    for c in YESNO:
        v = row[c].strip().lower()
        if v in YES:
            row[c] = "yes"
        elif v in NO:
            row[c] = "no"
        elif v:
            bad.append(c)
    if bad:
        iss.append(f"[{rater}] session log column(s) {bad} must be yes or no")
    return iss, row


def modified_warning(rater, modified_utc, row):
    """Non-blocking plausibility note: workbook saved long after the logged end of the session."""
    try:
        mod = datetime.datetime.strptime(modified_utc[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.timezone.utc).astimezone().replace(tzinfo=None)
        end = datetime.datetime.strptime(row["date"].strip() + " " + row["end_time"].strip(), "%Y-%m-%d %H:%M")
        if mod > end + datetime.timedelta(minutes=30):
            return (f"WARNING [{rater}]: the workbook's internal last-saved time ({mod:%Y-%m-%d %H:%M} local) is more than 30 min after the logged "
                    f"session end ({end:%Y-%m-%d %H:%M}). Clocks differ between machines; report it, do not act on it alone.")
    except Exception:
        pass
    return ""


# ───────────────────────────────────────────── register / extract ─────────────────────────────────────────────
def do_register(p, rater, src, reason):
    if rater not in RATERS:
        raise SystemExit(f"[60] unknown rater code {rater!r} (r1..r4)")
    if not os.path.isfile(src):
        raise SystemExit(f"[60] not a file: {src}")
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(src)), "~$" + os.path.basename(src))):
        print("[60] WARNING: the workbook seems to be OPEN in Excel (a '~$' lock file sits next to it). What is registered is the last SAVED state. "
              "Have the rater save and close Excel, then register again (use --supersede if the file changed).")
    fp = freeze_problems(p)
    if fp:
        raise SystemExit("[60] REFUSED: the design freeze is missing or not clean — nothing was registered. Run 62_e12_7_design_freeze.py "
                         "(--check shows the problems): " + "; ".join(fp[:4]))
    os.makedirs(p["returned"], exist_ok=True)
    rec = load_receipts(p)
    try:                                                   # the registry must be writable BEFORE anything is moved (e.g. not open in Excel)
        with open(p["receipts"], "a", encoding="utf-8"):
            pass
        if os.path.getsize(p["receipts"]) == 0:
            os.remove(p["receipts"])
    except PermissionError:
        raise SystemExit(f"[60] STOP: {os.path.basename(p['receipts'])} is not writable (open in another program?). Close it and repeat; nothing was changed.")
    h, size = sha256(src), os.path.getsize(src)
    active = rec[(rec.rater == rater) & (rec.status == "active")]
    dst = os.path.join(p["returned"], f"E12_7_panel_workbook_{rater}.xlsx")
    old_hash = active.sha256.iloc[0] if len(active) else ""
    stored = sha256(dst) if os.path.exists(dst) else ""    # what is actually stored decides the steps, so a repeated call converges
    if old_hash and old_hash != h and not reason:
        raise SystemExit(f"[60] REFUSED: {rater} already has a registered workbook (sha256 {old_hash[:16]}…). A different file is "
                         f"accepted only when the rater completed / re-saved the workbook: repeat with --supersede \"<reason>\".")
    if old_hash == h and stored == h:
        print(f"[60] {rater}: this file is already registered (sha256 {h[:16]}…) — receipt unchanged; validating again")
    else:
        if old_hash and old_hash != h and os.path.exists(p["blind"]):
            print("[60] WARNING: a frozen aggregation (E12_7_panel_stats_blind.csv) already exists. Superseding a workbook now means the "
                  "aggregation must be re-frozen with a logged reason (61 --refreeze), which is refused once the key has been read.")
        if stored and stored != h:                         # archive what is stored under ITS OWN hash
            old = os.path.join(p["returned"], "_superseded"); os.makedirs(old, exist_ok=True)
            tgt = os.path.join(old, f"E12_7_panel_workbook_{rater}__{stored[:8]}.xlsx")
            if os.path.exists(tgt) and sha256(tgt) != stored:
                raise SystemExit(f"[60] STOP: an archived copy named {os.path.basename(tgt)} exists with different content; nothing was changed")
            os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
            if os.path.exists(tgt):
                os.remove(dst)                             # an identical copy is already archived (supersede chain A, B, A, ...)
            else:
                os.rename(dst, tgt); os.chmod(tgt, stat.S_IREAD)
        if stored != h:
            if os.path.exists(dst):
                os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
            shutil.copyfile(src, dst)
            if sha256(dst) != h:
                raise SystemExit(f"[60] STOP: the stored copy of {rater} does not have the hash of the received file")
        os.chmod(dst, stat.S_IREAD)
        if old_hash != h:
            rec.loc[active.index, "status"] = "superseded"
            row = {"rater": rater, "sha256": h, "bytes": str(size), "registered_at": now(), "status": "active", "reason": reason or "",
                   "wb_modified_utc": wb_modified_utc(dst)}
            rec = pd.concat([rec, pd.DataFrame([row])], ignore_index=True)[RECEIPT_COLS]
            tmp = p["receipts"] + ".tmp"; rec.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, p["receipts"])
            log_line(p, f"workbook registered: {rater} sha256={h} bytes={size}" + (f"; supersedes sha256={old_hash}; reason: {reason}" if old_hash else ""))
            print(f"[60] registered {rater}: sha256 {h}  ({size} bytes); read-only copy -> {dst}" + (f"  [supersedes an earlier file: {reason}]" if old_hash else ""))
        else:
            print(f"[60] {rater}: stored copy restored to the registered file (sha256 {h[:16]}…); receipt unchanged")
    items = pd.read_csv(os.path.join(OUT, "E12_7_panel_items.csv"), encoding="utf-8-sig")
    rows, issues = check_workbook(dst, rater, items)
    if issues:
        print(f"[60] {rater}: REGISTERED BUT NOT VALID — {len(issues)} issue(s):")
        for m in issues[:40]:
            print("     -", m)
        if any(("embedded rater id" in m) or ("marker missing" in m) or ("cannot be read" in m) for m in issues):
            print(f"     This does not look like {rater}'s round-3 workbook (another rater's file, an old version, or not a workbook). The receipt records "
                  f'what was registered; now register the CORRECT file with --supersede "operator error: wrong file registered".')
        else:
            print('     Do not repair the file by hand. While the rater is still present, have the RATER complete / re-save the workbook and register it '
                  'with --supersede "<reason>". (The SHA-256 to send out is the one of the file that finally passes.)')
        return 2
    print(f"[60] {rater}: strict validation passed ({len(rows)}/{N_ROWS} rows complete)")
    print(f"     Send this SHA-256 to the rater and the co-authors now (an independent record of what was received): {h}")
    return 0


def do_extract(p):
    fp = freeze_problems(p)
    if fp:
        raise SystemExit("[60] REFUSED: the design freeze is missing or not clean — nothing was extracted: " + "; ".join(fp[:4]))
    items = pd.read_csv(os.path.join(OUT, "E12_7_panel_items.csv"), encoding="utf-8-sig")
    rec = load_receipts(p)
    man = pd.read_csv(p["manifest"], dtype=str, keep_default_na=False) if os.path.exists(p["manifest"]) else pd.DataFrame(columns=MANIFEST_COLS)
    for c in MANIFEST_COLS:
        if c not in man.columns:
            man[c] = ""
    n_ok = 0
    for rater in RATERS:
        out = os.path.join(p["data_dir"], f"panel3_responses_{rater}.csv")
        issues, rows, h, srow = [], [], "", None
        act = rec[(rec.rater == rater) & (rec.status == "active")]
        path = os.path.join(p["returned"], f"E12_7_panel_workbook_{rater}.xlsx")
        if len(act) != 1:
            issues.append(f"[{rater}] no active receipt — register the workbook first")
        elif not os.path.exists(path):
            issues.append(f"[{rater}] stored copy missing ({path})")
        else:
            h = sha256(path)
            if h != act.sha256.iloc[0]:
                issues.append(f"[{rater}] HASH MISMATCH — stored copy {h[:16]}… != receipt {act.sha256.iloc[0][:16]}…")
            else:
                issues += registry_order_problems(p, rec, rater)
                si, srow = session_issues(p, rater); issues += si
                rows, wi = check_workbook(path, rater, items); issues += wi
        complete = sum(1 for x in rows if x["theme_label"] and all(x[d] is not None for d, _ in DIMS))
        print(f"  {rater}: rows={len(rows)}  complete={complete}/{N_ROWS}  issues={len(issues)}" + (f"  sha256={h[:16]}…" if h else ""))
        for m in issues[:40]:
            print("     -", m)
        if issues:
            if os.path.exists(out):                               # an older response file must not survive a refused extraction
                stale = os.path.join(p["data_dir"], "_stale"); os.makedirs(stale, exist_ok=True)
                shutil.move(out, os.path.join(stale, f"panel3_responses_{rater}__{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"))
                print(f"  {rater}: the previous response file was moved to _stale/")
            man = man[man.rater != rater]
            sess_i = [m for m in issues if "session log" in m]
            wb_i = [m for m in issues if "session log" not in m]
            if not len(act):
                print(f"  {rater}: NOT extracted — no workbook is registered for this rater yet (60 --register {rater} \"<file>\").")
            elif sess_i and not wb_i:
                print(f"  {rater}: NOT extracted — the WORKBOOK IS FINE; only the session log needs attention. Edit E12_7_session_log.csv "
                      "(corresponding author) and run --extract again. Do not ask the rater for anything.")
            else:
                print(f"  {rater}: NOT extracted. Workbook issues are never repaired by hand — the rater re-saves and the file is registered with --supersede."
                      + (" The session log also needs attention (see above)." if sess_i else ""))
            continue
        w = modified_warning(rater, act.wb_modified_utc.iloc[0], srow)
        if w:
            print("  " + w); log_line(p, "extraction " + w)
        if srow is not None and srow["same_person_as_round2"].strip().lower() == "no":
            msg = f"NOTE [{rater}]: session log says this is NOT the person who used this code in round 2 — the same-rater anchor comparison does not hold for {rater}."
            print("  " + msg); log_line(p, "extraction " + msg)
        # the blind code P/Q is shown in the workbook (decision D1): these two answers are the only record of whether a rater could link it to round 2
        if srow is not None and srow["round2_materials_closed"].strip().lower() == "no":
            msg = (f"NOTE [{rater}]: session log says round-2 material was NOT kept closed during the session — the rater may have linked the codes P/Q "
                   f"to the round-2 codes; report with the results (no rater is excluded).")
            print("  " + msg); log_line(p, "extraction " + msg)
        if srow is not None and srow["round2_results_known_to_rater"].strip().lower() == "yes":
            msg = (f"NOTE [{rater}]: session log says the rater already KNEW the round-2 results / unblinding — report with the results (no rater is excluded).")
            print("  " + msg); log_line(p, "extraction " + msg)
        df = pd.DataFrame(rows, columns=RESPONSE_COLS)
        for d, _ in DIMS:
            df[d] = df[d].astype("Int64")
        tmp = out + ".tmp"; df.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, out)
        man = man[man.rater != rater]
        man = pd.concat([man, pd.DataFrame([{"rater": rater, "workbook_sha256": h, "responses_sha256": sha256(out), "rows": str(len(df)),
                                             "extracted_at": now(), "session_log_sha256": sha256(p["session"])}])], ignore_index=True)
        n_ok += 1
        print(f"  {rater}: wrote {out}")
    tmp = p["manifest"] + ".tmp"; man.sort_values("rater")[MANIFEST_COLS].to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, p["manifest"])
    print(f"[60] {n_ok}/{len(RATERS)} response files written" + ("; next: python 61_e12_7_panel_aggregate.py" if n_ok == len(RATERS) else ""))
    return 0 if n_ok == len(RATERS) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=OUT)
    ap.add_argument("--log", default=None, help="run log (default: outputs/E12/E12_run_log.md for the real data dir, <data_dir>/E12_run_log.md otherwise)")
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--register", nargs=2, metavar=("RATER", "PATH"))
    ap.add_argument("--supersede", default="")
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    p = paths(args.data_dir, args.log)
    rc = 0
    if args.init:
        do_init(p)
    if args.register:
        rc = max(rc, do_register(p, args.register[0], args.register[1], args.supersede))
    if args.extract:
        rc = max(rc, do_extract(p))
    if not (args.init or args.register or args.extract):
        ap.print_help()
    sys.exit(rc)


if __name__ == "__main__":
    main()
