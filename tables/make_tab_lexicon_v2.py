#!/usr/bin/env python3
"""Supplementary Table S24 (label stab:lexicon) of the v2 manuscript, recomputed from the v2 measurements (2026-10-29).

The table lists the expressions counted by the attention-bid rate and how often each one occurs in the four analysed
activities (response to joint attention = task 3, demonstration = 4, book story = 6, free play = 7). The old table in
paper/latex/supplementary_v1_2026-10-22.tex (copied verbatim into supplementary.tex by make_supplement_v3.py) held the
counts of the 10-22 measurement; this script recounts them from the session files the v2 features were computed from.

How the v2 attention-bid rate is computed (and therefore what is counted here):
  * gen3/scripts/frontiers_session_from_gen3.py writes, into speech_segments of each session file, one short unit
    (speaker "other", source "asr_bid") per match of BID_RE in each segment of the fine-tuned Whisper's output (the
    text of the segment's tokens, searched left to right with re.finditer, i.e. non-overlapping occurrences), placed
    at the time of the matched tokens (start of the first token to the end of the last, at least 0.1 s). The unit's
    text is the matched string only; the WavLM speech segments carry empty text. If a segment has no token times, the
    match is placed on the whole segment (source "asr_bid_segment"; none falls in the four activities). These ASR
    segments are the decoder's windows (within the four activities 22 to 28 s long, median 26 s; checked 2026-10-29
    from their start and end times only), not utterances, so the old table's count of "utterances containing at least
    one expression" has no counterpart in v2.
  * code/2_analysis/src/ados_extract/windows.py (extract_one) clips every unit to the activity's spans
    (_clip_any_speech: overlap > 0.05 s), keeps those whose text matches BID_RE, merges a unit that begins within
    BID_MERGE_SEC = 3.0 s of the end of the previous bid into it (_bid_bursts), and divides the number of merged bids by
    the activity's total duration in minutes. An activity with no spans or with less than 20 s has no value.
  So in v2 the bids before merging are the expression occurrences themselves (one unit per occurrence), not the
  utterances that contain them, and the first bid (the head-turn anchor) begins with a single occurrence (checked:
  no two units begin a first bid together).

What the script does:
  1. For each of the 59 children and each of the four activities, recomputes the merged bids with the analysis code
     itself (imported read-only from code/2_analysis/src; nothing there is written, bytecode caching is off) and stops
     unless the count equals txt_attention_bid_n and count / minutes equals txt_attention_bid_per_min of
     <out_dir>/features/windows/features_task.csv and the x of outputs2/exp2_control_speakerfree/points.csv
     (to 1e-9), and unless the children with a value are 54, 52, 59 and 58.
  2. Upper block: the occurrences of each expression within the activity's spans (the clipped units, before merging),
     their total, the bids before merging (one per occurrence, so equal to the total; the row replaces the old
     table's utterance row) and the bids after merging.
  3. Lower block: per expression, the children whose first bid begins with it; last row the children with a first bid.
     The caption's numbers of children with a head-turn value are the non-missing ges_child_head_turn_z of the same
     features table.
  Only counts are printed and written; no transcript text is read (the session files carry the matched strings only).

The expression list (EXPR) is copied from gen3/frontiers/code/3_supplement_extra/scripts/round4_calcs.py (EXPR,
2026-10-16 version of the list) on 2026-10-29; the glosses and the descriptions of the written forms are those of the
old table (supplementary_v1_2026-10-22.tex, stab:lexicon).

Inputs:  gen3/frontiers/config/gen3_v1.yaml (data_root = work/gen3_v1/sessions/<ID>/<ID>_multimodal_session_v1.json,
         task_segments = data/task_segments.json, cohort = config/cohort_59.yaml, out_dir = work/gen3_v1),
         <out_dir>/features/windows/features_task.csv, <out_dir>/outputs2/exp2_control_speakerfree/points.csv,
         gen3/frontiers/code/2_analysis/src/ados_extract/{windows.py,task_segments.py} (imported, read-only)
Output:  gen3/frontiers/paper/latex/v2/tables/tab_s_lexicon.tex
Usage (repo root):
  ADOS_CONFIG=gen3/frontiers/config/gen3_v1.yaml gen3/venv/bin/python gen3/scripts/make_tab_lexicon_v2.py [--out PATH]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True          # code/2_analysis is read-only: no __pycache__ written there

GEN3 = Path(__file__).resolve().parents[1]        # release layout: the repository root
sys.path.insert(0, str(GEN3 / "pipeline"))
from gen3_paths import ANALYSIS_CONFIG, PAIRS_DIR, TABLES_OUT  # noqa: E402
ANALYSIS = PAIRS_DIR                                # the manuscript's analysis code (was code/2_analysis)
DEFAULT_CONFIG = ANALYSIS_CONFIG                    # $ADOS_ROOT/inputs/analysis.yaml
DEFAULT_OUT = TABLES_OUT / "tab_s_lexicon.tex"
os.environ.setdefault("ADOS_CONFIG", str(DEFAULT_CONFIG))
sys.path.insert(0, str(ANALYSIS / "src"))

import yaml  # noqa: E402

import ados_config as C  # noqa: E402
import ados_extract.windows as W  # noqa: E402
from ados_extract.task_segments import load_task_segments_map  # noqa: E402

TASKS = (3, 4, 6, 7)
N_WITH_RATE = {3: 54, 4: 52, 6: 59, 7: 58}        # children with an attention-bid rate (Supplementary Table stab:missreasons)
MIN_TASK_SEC = 20.0                                # windows.extract_one: no value below this total duration
HEAD = {3: r"\begin{tabular}[b]{@{}r@{}}Joint\\attention\end{tabular}",
        4: r"\begin{tabular}[b]{@{}r@{}}Demon-\\stration\end{tabular}",
        6: r"\begin{tabular}[b]{@{}r@{}}Book\\story\end{tabular}",
        7: r"\begin{tabular}[b]{@{}r@{}}Free\\play\end{tabular}"}

# Copied from gen3/frontiers/code/3_supplement_extra/scripts/round4_calcs.py (EXPR) on 2026-10-29; gloss, written forms
# and their number added from the old table (supplementary_v1_2026-10-22.tex, stab:lexicon).
EXPR = [
    ("mite", "look", "kanji, hiragana", 2, r"(?<![てで])見て|(?<![てで])みて"),
    ("hora", "there", "hiragana, katakana", 2, r"ほら|ホラ"),
    ("kotchi", "over here", "hiragana", 1, r"こっち"),
    ("koko mi", "look here", r"\emph{mi} in kanji or hiragana", 2, r"ここ[見み]"),
    ("are mi", "look at that", "kanji", 1, r"あれ見"),
    ("sotchi", "over there", "hiragana", 1, r"そっち"),
    ("nanda", "what is it", "hiragana, kanji", 2, r"なんだ|何だ"),
    ("nani?", "what?", "hiragana, kanji, with a question mark", 2, r"なに[?？]|何[?？]"),
    ("kore?", "this?", "hiragana, with a question mark", 1, r"これ[?？]"),
    ("nanikana", "what could it be", "hiragana, kanji", 2, r"なにかな|何かな"),
    ("usagi", "rabbit (toy name)", "hiragana, katakana", 2, r"うさぎ|ウサギ"),
]
NAMES = [e[0] for e in EXPR]


def expression_of(match: str) -> str:
    """The expression a matched string (one BID_RE match) belongs to; exactly one must fit."""
    hits = [name for name, _, _, _, pat in EXPR if re.fullmatch(pat, match)]
    if len(hits) != 1:
        raise SystemExit(f"a matched string fits {len(hits)} expressions (expected 1)")
    return hits[0]


def check_lexicon() -> None:
    """The union of the EXPR patterns is BID_RE, alternative by alternative (18 written forms)."""
    alts = W.BID_RE.pattern.split("|")
    mine = [a for *_, pat in EXPR for a in pat.split("|")]
    if sorted(alts) != sorted(mine):
        raise SystemExit("EXPR does not cover BID_RE alternative by alternative")
    n_forms = sum(e[3] for e in EXPR)
    if n_forms != 18 or len(EXPR) != 11:
        raise SystemExit(f"{len(EXPR)} expressions, {n_forms} forms (expected 11, 18)")


def spans(seg_rows: list[dict], tid: int) -> list[tuple[float, float]]:
    """As windows.extract_one: the union of the activity's hand-marked spans."""
    return W._merge_intervals([(float(t["session_start_sec"]), float(t["session_end_sec"])) for t in seg_rows
                               if int(t.get("task_id", -1)) == tid and t.get("session_start_sec") is not None
                               and t.get("session_end_sec") is not None])


def isnan(x: str) -> bool:
    return x in ("", "nan", "NaN") or math.isnan(float(x))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def rel(p: Path) -> str:
    """A path relative to the repository root (gen3/..), for the provenance line of the table."""
    try:
        return str(Path(p).resolve().relative_to(GEN3.parent))
    except ValueError:
        return str(p)


def count() -> dict:
    ids = [str(x) for x in yaml.safe_load(C.COHORT.read_text(encoding="utf-8"))["participant_ids"]]
    seg = load_task_segments_map(ids)
    feat = {(r["participant_id"], int(r["task_id"])): r for r in csv.DictReader(open(C.WINDOWS_CSV, encoding="utf-8"))}
    pts = {(r["participant_id"], int(r["task"])): r["x"]
           for r in csv.DictReader(open(C.OUTPUTS2 / "exp2_control_speakerfree" / "points.csv", encoding="utf-8"))
           if r["feature"] == "txt_attention_bid_per_min"}
    occ = {t: Counter() for t in TASKS}
    first = {t: Counter() for t in TASKS}
    tot = {t: Counter() for t in TASKS}           # children, units, bids, first bids, fallback units, head-turn values
    for pid in ids:
        sess = json.loads(W.session_path(C.DATA_ROOT, pid).read_text(encoding="utf-8"))
        raw = sess.get("speech_segments") or []
        for tid in TASKS:
            ivs = spans(seg.get(pid) or [], tid)
            dur = sum(b - a for a, b in ivs)
            if not ivs or dur < MIN_TASK_SEC:
                if (pid, tid) in feat and not isnan(feat[(pid, tid)]["txt_attention_bid_per_min"]):
                    raise SystemExit(f"{pid} task {tid}: a stored rate where the activity has no value")
                continue
            utts = W._clip_any_speech(raw, ivs)
            units = [u for u in utts if W.BID_RE.search(str(u.get("text") or ""))]
            if any(u.get("speaker") != "other" or u.get("source") not in ("asr_bid", "asr_bid_segment") for u in units):
                raise SystemExit(f"{pid} task {tid}: a matching unit that is not an ASR bid unit")
            # one occurrence must stay one unit: no unit split across two spans, no unit written twice
            keys = Counter((u["text"], u["asr_segment_start"], u["start"]) for u in units)
            if max(keys.values(), default=1) > 1:
                raise SystemExit(f"{pid} task {tid}: duplicated bid units within the spans")
            bids = W._bid_bursts(utts)
            n, rate = len(bids), len(bids) / (dur / 60.0)
            f = feat[(pid, tid)]
            if float(f["txt_attention_bid_n"]) != n or abs(float(f["txt_attention_bid_per_min"]) - rate) > 1e-9:
                raise SystemExit(f"{pid} task {tid}: bid count not reproduced")
            if abs(float(pts[(pid, tid)]) - rate) > 1e-9:
                raise SystemExit(f"{pid} task {tid}: rate differs from outputs2 points.csv")
            for u in units:
                occ[tid][expression_of(u["text"])] += 1
            tot[tid]["children"] += 1
            tot[tid]["units"] += len(units)
            tot[tid]["bids"] += n
            tot[tid]["fallback"] += sum(u["source"] == "asr_bid_segment" for u in units)
            if bids:
                starters = [u for u in units if float(u["start"]) == bids[0][0]]
                if len(starters) != 1:
                    raise SystemExit(f"{pid} task {tid}: {len(starters)} units begin the first bid")
                first[tid][expression_of(starters[0]["text"])] += 1
                tot[tid]["first"] += 1
            if not isnan(f["ges_child_head_turn_z"]):
                if not bids:
                    raise SystemExit(f"{pid} task {tid}: a head-turn value without a bid")
                tot[tid]["head_turn"] += 1
    stored = Counter(t for (p, t), r in feat.items() if t in TASKS and not isnan(r["txt_attention_bid_per_min"]))
    for tid in TASKS:
        if tot[tid]["children"] != N_WITH_RATE[tid] or stored[tid] != N_WITH_RATE[tid]:
            raise SystemExit(f"task {tid}: {tot[tid]['children']} children counted, {stored[tid]} stored "
                             f"(expected {N_WITH_RATE[tid]})")
        if sum(occ[tid].values()) != tot[tid]["units"] or sum(first[tid].values()) != tot[tid]["first"]:
            raise SystemExit(f"task {tid}: expression counts do not add up")
    return {"occ": occ, "first": first, "tot": tot, "n_sessions": len(ids)}


def caption(tot: dict) -> str:
    """The old caption, changed only where v2 differs: the measure counts occurrences placed at their own token times
    (the old one counted utterances containing an expression), so the bids before merging are the occurrences and a
    first bid begins with one expression."""
    ht = ", ".join(str(tot[t]["head_turn"]) for t in TASKS[:-1]) + " and " + str(tot[TASKS[-1]]["head_turn"])
    nr = ", ".join(str(N_WITH_RATE[t]) for t in TASKS[:-1]) + " and " + str(N_WITH_RATE[TASKS[-1]])
    n_fb = sum(tot[t]["fallback"] for t in TASKS)
    fallback = ("" if n_fb == 0 else
                f" ({n_fb} occurrences without token times are placed on the whole transcribed segment)")
    return (
        "The expressions counted by the attention-bid rate: eleven expressions in eighteen written forms, searched as "
        "substrings of the transcript. Each occurrence counts as a bid, placed at the time of its own transcribed "
        "tokens" + fallback + " and assigned to an activity when that time falls within the activity's spans; an "
        "occurrence of \\emph{mite} immediately preceded by \\emph{te} or \\emph{de} (a verb complement, as in "
        "\\emph{oshite-mite}, ``try pressing'') is not counted; a bid that begins within 3.0~s of the end of the "
        "previous bid is merged with it; bids are counted whoever spoke them. The same list is used in every activity. "
        "\\emph{Usagi} (rabbit) is the name of the toy used in response to joint attention. In the upper block, the "
        "four columns on the right count the occurrences of each expression in the four analysed activities before "
        "bids are merged: within the activity's spans, over the children with an attention-bid rate in that activity "
        f"({nr}; Supplementary Table~\\ref{{stab:missreasons}}), with the transcript searched from left to right for "
        "non-overlapping occurrences. The last three rows of the upper block give, for each activity, all "
        "occurrences, the bids before merging, which are the occurrences themselves (the measure counts occurrences, "
        "not the utterances that contain them), and the bids after merging within 3.0~s, which enter the "
        "attention-bid rate. The lower block counts the children whose first bid in the activity, from which the "
        "head turn is measured, begins with each expression; a bid begins with a single occurrence, so each column "
        "sums to its last row. Its last row gives the number of children with a first bid in the activity, of whom "
        f"{ht} have a head-turn value (Supplementary Table~\\ref{{stab:missreasons}})."
    )


def render(res: dict) -> str:
    occ, first, tot = res["occ"], res["first"], res["tot"]
    cols = " & ".join(HEAD[t] for t in TASKS)
    L = ["\\begin{table}[htbp]", "\\centering", "\\caption{%s}" % caption(tot), "\\label{stab:lexicon}",
         "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lllrrrrr}", "\\toprule",
         " & & & & \\multicolumn{4}{c}{Occurrences before merging} \\\\", "\\cmidrule(lr){5-8}",
         "Expression & Gloss & Written forms & Number & %s \\\\" % cols, "\\midrule"]
    for name, gloss, forms, nf, _ in EXPR:
        L.append("\\emph{%s} & %s & %s & %d & %s \\\\" % (name, gloss, forms, nf,
                                                           " & ".join(str(occ[t][name]) for t in TASKS)))
    L += ["\\midrule",
          "Total & & & %d & %s \\\\" % (sum(e[3] for e in EXPR), " & ".join(str(tot[t]["units"]) for t in TASKS)),
          "\\addlinespace",
          "\\multicolumn{4}{l}{Bids before merging (one per occurrence)} & %s \\\\"
          % " & ".join(str(tot[t]["units"]) for t in TASKS),
          "\\multicolumn{4}{l}{Bids after merging within 3.0~s} & %s \\\\" % " & ".join(str(tot[t]["bids"]) for t in TASKS),
          "\\bottomrule", "\\end{tabular}", "", "\\vspace{1em}", "\\begin{tabular}{lrrrr}", "\\toprule",
          " & \\multicolumn{4}{c}{Expression that begins the first bid} \\\\", "\\cmidrule(lr){2-5}",
          "Expression & %s \\\\" % cols, "\\midrule"]
    for name in NAMES:
        L.append("\\emph{%s} & %s \\\\" % (name, " & ".join(str(first[t][name]) for t in TASKS)))
    L += ["\\midrule", "Children with a first bid & %s \\\\" % " & ".join(str(tot[t]["first"]) for t in TASKS),
          "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    check_lexicon()
    res = count()
    head = ("% Generated by gen3/scripts/make_tab_lexicon_v2.py on {now} (sha256 {me}); config {cfg}; sessions {data} "
            "({n} IDs); spans {seg} (sha256 {segh}); analysis code windows.py sha256 {wh}; check against {feat} "
            "(sha256 {fh}): all bid counts and rates reproduced.\n").format(
        now=datetime.now().astimezone().isoformat(timespec="seconds"), me=sha(Path(__file__)), cfg=rel(C.CONFIG_PATH),
        data=rel(C.DATA_ROOT), n=res["n_sessions"], seg=rel(C.TASK_SEGMENTS), segh=sha(C.TASK_SEGMENTS),
        wh=sha(Path(W.__file__)), feat=rel(C.WINDOWS_CSV), fh=sha(C.WINDOWS_CSV))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(head + render(res), encoding="utf-8")
    tot = res["tot"]
    for k in ("children", "units", "bids", "first", "head_turn", "fallback"):
        print(f"{k:11s}", " ".join(f"{tot[t][k]:4d}" for t in TASKS))
    for name in NAMES:
        print(f"{name:11s}", " ".join(f"{res['occ'][t][name]:4d}" for t in TASKS), " | first",
              " ".join(f"{res['first'][t][name]:3d}" for t in TASKS))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
