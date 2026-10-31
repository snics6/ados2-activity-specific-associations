"""Participant labels from the ADOS-2 score workbook: item codes, totals, classification, age, sex and examiner notes.

Input:   the score workbook (--scores, read only) and its sheet (--sheet), which must hold every ID of
         manifest/participants.tsv. IDs are matched after lower-casing and replacing '-' with '_'. The column headers
         that are read are those of the original (Japanese) workbook; see README.md, "Inputs", for the list.
Release note (2026-10-30): the default workbook path and sheet name of the research copy are now required arguments.
Outputs: gen3/manifest/ados_labels_v1.tsv   one row per ID of manifest/participants.tsv
  participant_id
  site                 属性 (site) column of the sheet: a site code
  sex                  M / F / NA
  age_months           age at the assessment in whole months: from the birth and assessment dates, else from
                       生活年齢 (days) as floor(days / (365.25 / 12)); NA if neither is given
  age_source           dates / days / NA
  exam_year
  examiner             E1, E2, ... in order of the number of assessments (the names are not stored anywhere)
  A-1 ... E-3          raw codes of the 29 items (0-3, 7, 8, 9; NA if empty)
  sa_sheet, rrb_sheet, total_sheet   the sheet's totals (its formulas add the raw codes)
  sa, rrb, total       the same item sets recoded as the ADOS-2 algorithm does (3 -> 2; 7, 8, 9 -> 0); NA if an item is empty
  css                  Comparative Score as entered in the sheet
  classification       Autism / Autism-spectrum / Non-ASD
         gen3/manifest/ados_memos_v1.jsonl  one record per non-empty note cell:
  {"participant_id", "kind": "activity" | "item" | "remarks", "key": e.g. "05 会話" or "A-1", "text"}
         gen3/manifest/ados_labels_v1.json  column names, the item sets read from the sheet's formulas, counts, provenance
Birth dates, exact assessment dates and examiner names are not written. The notes may contain names: never print them
and process them only locally. This script prints counts only. The notes are not used by any analysis of the manuscript.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import openpyxl
from openpyxl.utils import column_index_from_string

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import provenance, write_json, write_text  # noqa: E402
from gen3_paths import MANIFEST_DIR, participant_ids  # noqa: E402

VERSION = "v1"
DEFAULT_SCORES = None              # release: --scores is required (the research copy pointed at a local file)
SHEET = None                       # release: --sheet is required (the name of the sheet in the original workbook)
ITEM = re.compile(r"^([A-E]-\d+[ab]?)_")            # item code column, e.g. "A-1_エコラリアではない…"
ITEM_MEMO = re.compile(r"^([A-E]-\d+[ab]?)[.\s]")   # note on an item, e.g. "A-1 メモ", "B-2. メモ", "D-3. 自傷"
ACTIVITY_MEMO = re.compile(r"^(\d+)\.\s*(.+)$")     # note on an activity, e.g. "5.会話"
TOTALS = {"sa": "SA(対人的感情)", "rrb": "RRB(限定的・反復的行動)", "total": "SUM"}
SEX = {"男": "M", "女": "F"}
DAYS_PER_MONTH = 365.25 / 12


def norm_id(v) -> str:
    return str(v).strip().lower().replace("-", "_")


def clean(h) -> str:
    return re.sub(r"\s+", " ", str(h).replace("\xa0", " ")).strip()


def as_date(v) -> datetime | None:
    """Excel cells hold dates as datetime, or occasionally as the day serial number (day 0 = 1899-12-30)."""
    if isinstance(v, datetime):
        return v
    if isinstance(v, (int, float)) and 20000 < v < 80000:
        return datetime(1899, 12, 30) + timedelta(days=int(v))
    return None


def as_code(v) -> int | None:
    if isinstance(v, (int, float)) and float(v).is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def recode(c: int) -> int:
    return 2 if c == 3 else 0 if c in (7, 8, 9) else c


def formula_items(ws_f, row: int, col: int, header: list[str]) -> list[str]:
    """Item names added by the sheet's total formula, e.g. =SUM(M2,N2,...)."""
    f = str(ws_f.cell(row, col).value)
    letters = re.findall(r"\b([A-Z]{1,3})\d+\b", f)
    return [ITEM.match(header[column_index_from_string(x) - 1]).group(1) for x in letters]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, required=True, help="the ADOS-2 score workbook (.xlsx)")
    ap.add_argument("--sheet", required=True, help="name of the sheet with one row per child")
    args = ap.parse_args()

    wv = openpyxl.load_workbook(args.scores, data_only=True)[args.sheet]   # cached values
    wf = openpyxl.load_workbook(args.scores)[args.sheet]                   # formulas
    header = [clean(c.value) if c.value is not None else "" for c in wv[1]]
    col = {h: i + 1 for i, h in enumerate(header) if h}
    items = [(ITEM.match(h).group(1), i + 1) for i, h in enumerate(header) if ITEM.match(h)]
    memo_cols = []
    for i, h in enumerate(header):
        if ITEM.match(h):
            continue
        if m := ACTIVITY_MEMO.match(h):
            memo_cols.append(("activity", f"{int(m.group(1)):02d} {m.group(2).strip()}", i + 1))
        elif m := ITEM_MEMO.match(h):
            memo_cols.append(("item", m.group(1), i + 1))
        elif h == "備考":
            memo_cols.append(("remarks", "備考", i + 1))

    wanted = participant_ids()
    rows = {}
    for r in range(2, wv.max_row + 1):
        v = wv.cell(r, col["ID"]).value
        if v not in (None, ""):
            pid = norm_id(v)
            if pid in rows:
                raise ValueError(f"ID appears twice in the sheet (row {r})")
            rows[pid] = r
    missing = [p for p in wanted if p not in rows]
    if missing:
        raise ValueError(f"{len(missing)} IDs of participants.tsv are not in the sheet")
    first = rows[wanted[0]]
    item_sets = {k: formula_items(wf, first, col[h], header) for k, h in TOTALS.items() if k != "total"}
    for k, h in TOTALS.items():
        if k == "total":
            continue
        forms = {re.sub(r"(?<=[A-Z])\d+", "#", str(wf.cell(rows[p], col[h]).value)) for p in wanted}
        if len(forms) != 1:
            raise ValueError(f"{h}: the formula differs between rows")

    names = Counter(wv.cell(rows[p], col["検査者"]).value for p in wanted)
    examiner = {n: f"E{i + 1}" for i, (n, _) in enumerate(names.most_common()) if n not in (None, "")}

    cols = (["participant_id", "site", "sex", "age_months", "age_source", "exam_year", "examiner"]
            + [k for k, _ in items] + ["sa_sheet", "rrb_sheet", "total_sheet", "sa", "rrb", "total", "css",
                                       "classification"])
    out, memos = [], []
    age_check = Counter()
    for p in wanted:
        r = rows[p]
        get = lambda name: wv.cell(r, col[name]).value  # noqa: E731
        dob, exam, days = as_date(get("生年月日")), as_date(get("検査日")), get("生活年齢")
        if dob and exam:
            age = (exam.year - dob.year) * 12 + (exam.month - dob.month) - (exam.day < dob.day)
            source = "dates"
            if isinstance(days, int):
                age_check[int(days // DAYS_PER_MONTH) - age] += 1
        elif isinstance(days, int):
            age, source = int(days // DAYS_PER_MONTH), "days"
        else:
            age, source = None, "NA"
        codes = {k: as_code(wv.cell(r, c).value) for k, c in items}
        rec = {}
        for k, members in item_sets.items():
            vals = [codes[m] for m in members]
            rec[k] = None if any(v is None for v in vals) else sum(recode(v) for v in vals)
        rec["total"] = None if rec["sa"] is None or rec["rrb"] is None else rec["sa"] + rec["rrb"]
        site = get("属性")
        row = {"participant_id": p, "site": "0204" if site in (0, "0") else site, "sex": SEX.get(get("性別"), "NA"),
               "age_months": age, "age_source": source, "exam_year": exam.year if exam else None,
               "examiner": examiner.get(get("検査者")), **codes,
               **{f"{k}_sheet": as_code(get(h)) for k, h in TOTALS.items()}, **rec,
               "css": as_code(get("Comparative Score")), "classification": get("Diagnosis")}
        out.append(row)
        for kind, key, c in memo_cols:
            v = wv.cell(r, c).value
            if v not in (None, "") and str(v).strip():
                memos.append({"participant_id": p, "kind": kind, "key": key, "text": str(v).strip()})

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, delimiter="\t", lineterminator="\n")
    w.writeheader()
    for row in out:
        w.writerow({k: "NA" if row[k] is None else row[k] for k in cols})
    tsv = write_text(MANIFEST_DIR / f"ados_labels_{VERSION}.tsv", buf.getvalue())
    write_text(MANIFEST_DIR / f"ados_memos_{VERSION}.jsonl",
               "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in memos))

    def summary(key):
        v = [row[key] for row in out if row[key] is not None]
        return {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)} if v else {"n": 0}

    memo_counts = Counter((m["kind"], m["key"]) for m in memos)
    memo_chars = Counter()
    for m in memos:
        memo_chars[(m["kind"], m["key"])] += len(m["text"])
    counts = {
        "n_participants": len(out),
        "n_sheet_rows_not_in_manifest": len(set(rows) - set(wanted)),
        "site": Counter(row["site"] for row in out), "sex": Counter(row["sex"] for row in out),
        "classification": Counter(row["classification"] for row in out),
        "classification_by_css": Counter(f"{row['classification']} / {row['css']}" for row in out),
        "examiner_assessments": Counter(row["examiner"] for row in out),
        "age_source": Counter(row["age_source"] for row in out),
        "age_months": summary("age_months"),
        "age_check_days_minus_dates_months": {str(k): v for k, v in sorted(age_check.items())},
        **{k: summary(k) for k in ("sa", "rrb", "total", "css")},
        "n_recoded_differs_from_sheet": {k: sum(row[k] != row[f"{k}_sheet"] for row in out) for k in TOTALS},
        "item_codes": {k: Counter("NA" if row[k] is None else str(row[k]) for row in out) for k, _ in items},
        "memos": {"cells": len(memos), "characters": sum(memo_chars.values()),
                  "by_column": {f"{k} {key}": [n, round(memo_chars[(k, key)] / n)] for (k, key), n in
                                sorted(memo_counts.items())}},
    }
    write_json(MANIFEST_DIR / f"ados_labels_{VERSION}.json", {
        "version": VERSION, "sheet": args.sheet, "columns": cols,
        "fields": __doc__.split("Outputs:")[1].split("Birth dates")[0].strip().splitlines(),
        "item_sets_from_sheet_formulas": item_sets,
        "algorithm_note": ("ADOS-2 Module 2 has two algorithms by age (younger than 5 years; 5 years or older). "
                           f"{sum(row['age_months'] is not None and row['age_months'] < 60 for row in out)} of the "
                           f"{counts['age_months']['n']} children with a known age are under 60 months by this table "
                           "(age from days is floored, so it can be a month low). The item sets above are read from "
                           "the sheet's formulas, which add the raw codes; which algorithm they follow has not been "
                           "checked against the protocol booklet."),
        "privacy": ("No names, birth dates, exact assessment dates or examiner names are written. The notes may "
                    "contain names: do not print them; process them with local models only."),
        "counts": counts,
        "outputs": [tsv.name, f"ados_memos_{VERSION}.jsonl"],
        "provenance": provenance([args.scores, MANIFEST_DIR / "participants.tsv"],
                                 params={"sheet": args.sheet, "id_match": "lower-case, '-' -> '_'",
                                         "days_per_month": DAYS_PER_MONTH}, packages=("openpyxl",)),
    })
    print(f"{len(out)} participants; {counts['n_sheet_rows_not_in_manifest']} sheet rows without videos; "
          f"{len(memos)} note cells; classification {dict(counts['classification'])}; "
          f"recoded differs from sheet {counts['n_recoded_differs_from_sheet']}", flush=True)


if __name__ == "__main__":
    main()
