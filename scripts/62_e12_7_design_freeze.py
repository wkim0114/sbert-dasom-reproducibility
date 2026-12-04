"""
62_e12_7_design_freeze.py  —  E12-7: pin the design files of the boundary panel (round 3) BEFORE the first session
==============================================================================================================
The hash gate of the instruction (§4) covers the four returned workbooks. Everything else that decides the result — the item
table (code, set type, link to the round-2 item), the rater orders, the workbooks that are sent out, the round-2 responses
used as the baseline, and the scripts — is pinned here: one SHA-256 per file in E12_7_design_freeze.csv, and one line in the
run log carrying the SHA-256 of that table. 60 refuses to register or extract, and 61 refuses to aggregate, unless
status() is clean. E12_7_key.csv is deliberately NOT in the list and is never opened here.
  --write [--reason "<text>"]   write the freeze.
                                * first freeze: only while no workbook has been registered (a late freeze is refused);
                                * a freeze that exists is replaced only with --reason (logged as RE-FREEZE). Once a workbook
                                  has been registered, the item table, the rater orders, the distributed workbooks and the
                                  round-2 baseline may no longer change; scripts may, with a reason;
                                * if the table file is missing although the log records a freeze, it is re-created only when
                                  the files still give the logged hash.
  --check                       print status(); exit 1 unless clean
status() = the table exists; its SHA-256 equals the last logged (RE-)FREEZE hash; exactly one first DESIGN FREEZE line, and it
precedes the first 'workbook registered' line; no pinned file changed; once a workbook is registered, the design / round-2
baseline rows equal those of the freeze in force at the first registration.
Run-log lines are recognised only as WHOLE lines written by scripts 58-62 ("- <timestamp> [E12-7] <marker> ..."); the same
words quoted inside a narrative entry of the log are not markers.
Usage: python 62_e12_7_design_freeze.py --write | --check
"""
import os, re, sys, io, hashlib, argparse, datetime
import pandas as pd
if hasattr(sys.stdout, "buffer") and (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.environ.get("SBERTDASOM_ROOT", ".")
OUT = os.path.join(BASE, "outputs", "E12")
FREEZE = os.path.join(OUT, "E12_7_design_freeze.csv")
LOG = os.path.join(OUT, "E12_run_log.md")
R = ["r1", "r2", "r3", "r4"]
# (role, path relative to BASE); roles 'design' and 'round2_baseline' may not change after the first registration
FILES = ([("design", "outputs/E12/E12_7_panel_items.csv"), ("design", "outputs/E12/E12_7_workbook_build.json"),
          ("design", "outputs/E12/E12_7_mask_review_overrides.csv"), ("design", "outputs/E12/E12_5_label_candidates.csv"),
          ("design", "outputs/E12/E12_7_exemplar_indices.csv"), ("design", "outputs/E12/E12_7_selection_checks.csv"),
          ("design", "outputs/E12/E12_7_margin_audit.csv")]
         + [("design", f"outputs/E12/E12_7_rater_order_{r}.csv") for r in R] + [("design", "outputs/E12/E12_7_rater_order_draws.csv")]
         + [("design", f"outputs/E12/panel3_workbooks/E12_7_panel_workbook_{r}.xlsx") for r in R]
         + [("round2_baseline", "outputs/E12/E12_5_panel_items.csv"), ("round2_baseline", "outputs/E12/E12_5_key.csv")]   # round-2 key: public since 2026-11-13
         + [("round2_baseline", f"outputs/E12/panel_responses_{r}.csv") for r in R]
         + [("script", f"scripts/{s}") for s in ("36_e12_5_exemplars.py", "50_panel_aggregate.py", "51_e12_5_build_workbooks.py",
                                                 "58_e12_7_boundary_items.py", "59_e12_7_build_workbooks.py", "60_e12_7_register_extract.py",
                                                 "61_e12_7_panel_aggregate.py", "62_e12_7_design_freeze.py")])
LOCKED = ["design", "round2_baseline"]
HEAD = r"^- \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[E12-7\] "      # start of a log line: a marker quoted INSIDE a narrative entry never matches
# (a narrative entry must not BEGIN, right after the tag, with the words of a state line: DESIGN FREEZE / workbook registered / ... )
RX_FREEZE = re.compile(HEAD + r"DESIGN (RE-)?FREEZE: E12_7_design_freeze\.csv sha256=([0-9a-f]{64})", re.M)
RX_REG = re.compile(HEAD + r"workbook registered: r[1-4] sha256=[0-9a-f]{64}", re.M)
RX_CHAIN = re.compile(HEAD + r"DESIGN (RE-)?FREEZE: E12_7_design_freeze\.csv sha256=([0-9a-f]{64})(?: \(replaces sha256=([0-9a-f]{64})\))?", re.M)

def append_log(path, text):
    """Append to the run log. A state marker counts only as a whole line, so a log whose last entry lacks its line end gets one first."""
    glue = ""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, 2); glue = "" if f.read(1) == b"\n" else "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(glue + text)


def superseded_path(sha, freeze_path=None):
    """Where the table of an earlier freeze is kept once a RE-FREEZE has replaced it (named by its own SHA-256; next to the table)."""
    return os.path.join(os.path.dirname(freeze_path or FREEZE), f"E12_7_design_freeze__superseded_{sha[:8]}.csv")


def first_freeze_table(log_path=None, freeze_path=None):
    """The table of the FIRST freeze: the current table if there was no re-freeze, otherwise the kept superseded copy
    (None if it cannot be found or does not have the logged hash)."""
    log_path, freeze_path = log_path or LOG, freeze_path or FREEZE
    hs = [m.group(2) for m in RX_FREEZE.finditer(read_log(log_path))]
    if not hs:
        return None
    for cand in (freeze_path, superseded_path(hs[0], freeze_path)):
        if os.path.exists(cand) and sha256(cand) == hs[0]:
            return pd.read_csv(cand, dtype=str)
    return None


def table_at_first_registration(log_path=None, freeze_path=None):
    """The freeze table in force when the first workbook was registered: the table of the last (RE-)FREEZE line that precedes the
    first registration line (the current table or a kept superseded copy). None if no registration line exists or it cannot be found."""
    log_path, freeze_path = log_path or LOG, freeze_path or FREEZE
    log_txt = read_log(log_path)
    reg = RX_REG.search(log_txt)
    if not reg:
        return None
    hs = [m.group(2) for m in RX_FREEZE.finditer(log_txt) if m.start() < reg.start()]
    if not hs:
        return None
    for cand in (freeze_path, superseded_path(hs[-1], freeze_path)):
        if os.path.exists(cand) and sha256(cand) == hs[-1]:
            return pd.read_csv(cand, dtype=str)
    return None


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def current():
    miss = [rel for _, rel in FILES if not os.path.exists(os.path.join(BASE, rel))]
    if miss:
        raise SystemExit("[62] REFUSED: pinned file(s) missing: " + ", ".join(miss))
    return pd.DataFrame([{"role": role, "file": rel, "sha256": sha256(os.path.join(BASE, rel))} for role, rel in FILES])


def read_log(log_path=None):
    log_path = log_path or LOG                            # resolved at call time (tests redirect LOG / FREEZE)
    return open(log_path, encoding="utf-8").read() if os.path.exists(log_path) else ""


def registered(log_txt=None):
    """A workbook has been received: receipts file, stored-copy folder, or a registration line in the run log."""
    log_txt = read_log() if log_txt is None else log_txt
    return bool(os.path.exists(os.path.join(OUT, "E12_7_workbook_receipts.csv")) or os.path.isdir(os.path.join(OUT, "panel3_returned"))
                or RX_REG.search(log_txt))


def check(freeze_path=None, roles=None):
    """Differences between the freeze table and the files on disk (empty list = unchanged)."""
    freeze_path = freeze_path or FREEZE
    if not os.path.exists(freeze_path):
        return [f"no design freeze ({os.path.basename(freeze_path)}) — run 62_e12_7_design_freeze.py --write before the workbooks are sent"]
    fz = pd.read_csv(freeze_path, dtype=str)
    out = []
    listed = set(fz.file)
    for role, rel in FILES:
        if roles and role not in roles:
            continue
        if rel not in listed:
            out.append(f"{rel}: not in the freeze"); continue
        p = os.path.join(BASE, rel)
        if not os.path.exists(p):
            out.append(f"{rel}: file missing"); continue
        if sha256(p) != fz.loc[fz.file == rel, "sha256"].iloc[0]:
            out.append(f"{rel}: changed since the freeze")
    return out


def status(log_path=None, freeze_path=None):
    """Everything that must hold for the pin to mean 'fixed before the first session' (empty list = clean)."""
    log_path, freeze_path = log_path or LOG, freeze_path or FREEZE
    out = check(freeze_path)
    if not os.path.exists(freeze_path):
        return out
    log_txt = read_log(log_path)
    lines = [(m.start(), bool(m.group(1)), m.group(2)) for m in RX_FREEZE.finditer(log_txt)]
    first = [x for x in lines if not x[1]]
    if not lines:
        out.append("the run log has no DESIGN FREEZE line for the freeze table")
    else:
        if lines[-1][2] != sha256(freeze_path):
            out.append("the freeze table does not have the SHA-256 of the last logged (RE-)FREEZE line")
        if len(first) != 1:
            out.append(f"{len(first)} first-freeze lines in the run log (exactly one expected)")
        reg = RX_REG.search(log_txt)
        if reg and (not first or first[0][0] > reg.start()):
            out.append("the design freeze was logged after the first workbook registration")
        chain = [(bool(m.group(1)), m.group(2), m.group(3)) for m in RX_CHAIN.finditer(log_txt)]
        for (_, prev_sha, _), (is_re, _, repl) in zip(chain, chain[1:]):
            if is_re and repl != prev_sha:
                out.append("a DESIGN RE-FREEZE line does not replace the hash of the preceding freeze line (broken chain)")
        if reg and first and first[0][0] < reg.start():       # design / baseline rows are those of the freeze in force at the 1st registration
            t0 = table_at_first_registration(log_path, freeze_path)
            lock = lambda t: sorted(map(tuple, t[t.role.isin(LOCKED)][["role", "file", "sha256"]].values.tolist()))
            if t0 is None:
                out.append("the freeze table in force at the first registration cannot be found (current table or kept superseded copy)")
            elif lock(t0) != lock(pd.read_csv(freeze_path, dtype=str)):
                out.append("design / round-2 baseline rows differ from the freeze in force at the first registration")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--reason", default="")
    args = ap.parse_args()
    if args.check:
        d = status()
        print("[62] design freeze:", "clean" if not d else f"{len(d)} problem(s)")
        for x in d:
            print("     -", x)
        sys.exit(1 if d else 0)
    if not args.write:
        ap.print_help(); return
    cur = current()
    args.reason = " ".join(args.reason.split())           # one line: a reason can never start a log line of its own
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_txt = read_log()
    logged = [m.group(2) for m in RX_FREEZE.finditer(log_txt)]
    is_reg = registered(log_txt)
    tmp = FREEZE + ".tmp"
    if os.path.exists(FREEZE):
        old = pd.read_csv(FREEZE, dtype=str)
        ch = cur.merge(old, on="file", how="outer", suffixes=("", "_old"))
        ch = ch[(ch.sha256 != ch.sha256_old) | (ch.role.fillna("") != ch.role_old.fillna(""))]      # content OR role (a locked file may not change its role)
        if ch.empty:
            if not logged or sha256(FREEZE) != logged[-1]:
                raise SystemExit("[62] PROBLEM: no pinned file differs from the freeze table, but the table on disk "
                                 + ("has no (RE-)FREEZE line in the run log" if not logged else "does not have the SHA-256 of the last logged (RE-)FREEZE line")
                                 + " (re-saved by another program, or a run ended between writing the table and its log line). Nothing was written. "
                                 "If the table was only re-saved: delete it and run --write (it is re-created only when the files give the logged "
                                 "hash). After an interrupted re-freeze: put the kept copy E12_7_design_freeze__superseded_<sha8>.csv of the logged "
                                 "hash back under the table's name and repeat --write --reason. A table without any log line: delete it and run "
                                 "--write (first freeze; only while nothing is registered).")
            print("[62] nothing changed since the existing freeze — not rewritten"); return
        if not args.reason:
            raise SystemExit(f"[62] REFUSED: a freeze exists and {len(ch)} file(s) changed ({', '.join(ch.file.astype(str))}). Repeat with --reason \"<why>\".")
        locked = ch[ch.role.isin(LOCKED) | ch.role_old.isin(LOCKED)]       # also a locked file that was dropped from the list or changed its role
        if is_reg and len(locked):
            raise SystemExit("[62] REFUSED: a workbook has already been registered; these files may no longer change: " + ", ".join(locked.file.astype(str)))
        old_sha = sha256(FREEZE)
        if not logged or old_sha != logged[-1]:
            raise SystemExit("[62] REFUSED: the freeze table on disk does not have the SHA-256 of the last logged (RE-)FREEZE line — it was edited or "
                             "replaced outside this script. Restore it; a re-freeze starts from the logged table only.")
        keep = superseded_path(old_sha)                   # the replaced table is kept (read-only), named by its own hash
        if not os.path.exists(keep):
            import shutil, stat
            shutil.copyfile(FREEZE, keep); os.chmod(keep, stat.S_IREAD)
        cur.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, FREEZE)
        line = (f"- {ts} [E12-7] DESIGN RE-FREEZE: {os.path.basename(FREEZE)} sha256={sha256(FREEZE)} (replaces sha256={old_sha}); "
                f"changed: {', '.join(ch.file.astype(str))}; reason: {args.reason}\n")
    elif logged:                                          # the table file is gone although a freeze was logged
        cur.to_csv(tmp, index=False, encoding="utf-8")
        if sha256(tmp) != logged[-1]:
            os.remove(tmp)
            raise SystemExit("[62] REFUSED: the freeze table is missing and the files no longer give the logged freeze hash. Restore "
                             f"{os.path.basename(FREEZE)}; a changed file needs the table plus --reason.")
        os.replace(tmp, FREEZE)
        print(f"[62] freeze table re-created; identical to the logged freeze sha256={logged[-1]} (no new log line)"); return
    else:
        if is_reg:
            raise SystemExit("[62] REFUSED: no design freeze exists but a workbook has already been registered. The first freeze must precede "
                             "the first session; report this instead of freezing late.")
        cur.to_csv(tmp, index=False, encoding="utf-8"); os.replace(tmp, FREEZE)
        line = (f"- {ts} [E12-7] DESIGN FREEZE: {os.path.basename(FREEZE)} sha256={sha256(FREEZE)} ({len(cur)} files: item table, rater orders "
                f"and their draw counts, distributed workbooks, mask review overrides, margin tables, round-2 baseline incl. the public round-2 key, "
                f"scripts 36/50/51/58-62; "
                f"the key file is not listed and was not opened)"
                + (f"; note: {args.reason}" if args.reason else "") + "\n")
    append_log(LOG, line)
    print(line.strip())


if __name__ == "__main__":
    main()
