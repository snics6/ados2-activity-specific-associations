"""How much does the head turn after the first bid change when the bid is taken from the hand transcript? (2026-10-30)

The head turn after a bid (ges_child_head_turn_z) is anchored on the first attention bid that the fine-tuned Whisper
transcript yields in the activity. For the children of the paper's cohort with a hand transcript (20 after the
2026-10-30 delivery), the same feature is recomputed with the anchor moved to the first bid of the hand transcript
(the paper's bid expressions applied to the hand-labelled utterances, as in frontiers_validate_speech_v1.py), and the
two values are compared, in response to joint attention (task 3, designated pair) and in the book story (task 6, where
the sign reversed). Only the anchor changes; the yaw track, the spans and the reference windows are the paper's.
No ADOS score is read.

Feature code: gen3/frontiers/code/2_analysis/src/ados_extract/windows.py (extract_one, _child_yaw_track,
_head_swing_z), imported unchanged.
Inputs:  gen3/frontiers/work/gen3_v1/sessions/<ID>/<ID>_multimodal_session_v1.json,
         gen3/frontiers/work/gen3_v1/validation/speech_20.json (first_bid_manual, first_bid_auto per child x activity)
Outputs: gen3/frontiers/work/validation_transcripts_2026-10-30/headturn_anchor_check.{tsv,md}
Usage:   gen3/venv/bin/python gen3/scripts/frontiers_headturn_anchor_check_v1.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import ANALYSIS_DIR, GEN3_ROOT, PAIRS_SRC, VALIDATION_TRANSCRIPTS_DIR  # noqa: E402

sys.path.insert(0, str(PAIRS_SRC))
from ados_extract import windows as W  # noqa: E402

WORK = ANALYSIS_DIR
SPEECH = WORK / "validation" / "speech_20.json"     # speech_<n>.json of frontiers_validate_speech_v1.py (n = 20 in the manuscript)
OUT = VALIDATION_TRANSCRIPTS_DIR
TASKS = {3: "response to joint attention", 6: "book story"}


def main() -> None:
    rows_in = json.load(open(SPEECH, encoding="utf-8"))["rows"]
    out = []
    for r in rows_in:
        task = int(r["task_id"])
        if task not in TASKS:
            continue
        pid = r["participant_id"]
        ses = json.load(open(WORK / "sessions" / pid / f"{pid}_multimodal_session_v1.json", encoding="utf-8"))
        feat = W.extract_one(ses, task)
        segs = [t for t in ses["task_segments"] if int(t["task_id"]) == task]
        ivs = W._merge_intervals([(float(t["session_start_sec"]), float(t["session_end_sec"])) for t in segs])
        yt, yv = W._child_yaw_track(ses)
        m = r["first_bid_manual"]
        z_auto = feat["ges_child_head_turn_z"] if feat else np.nan
        z_man = W._head_swing_z(yt, yv, float(m), ivs) if m is not None else np.nan
        a = r["first_bid_auto"]
        out.append({"participant_id": pid, "task_id": task, "first_bid_auto": a, "first_bid_manual": m,
                    "anchor_diff_s": (a - m) if (a is not None and m is not None) else np.nan,
                    "z_auto": z_auto, "z_manual": z_man})
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(out[0].keys())
    with open(OUT / "headturn_anchor_check.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for o in out:
            f.write("\t".join(f"{o[c]:.4f}" if isinstance(o[c], float) else str(o[c]) for c in cols) + "\n")
    L = ["# 頭の向きの特徴：起点を人手の書き起こしの最初の呼びかけに替えたときの変化", "",
         f"- スクリプト `gen3/scripts/frontiers_headturn_anchor_check_v1.py`。入力 `{SPEECH.relative_to(GEN3_ROOT)}`。SA は読んでいない。",
         "- z_auto は論文の値（自動の書き起こしの最初の呼びかけが起点）、z_manual は起点だけを人手の書き起こしの最初の呼びかけに替えた値。", ""]
    for task, name in TASKS.items():
        sub = [o for o in out if o["task_id"] == task]
        both = [o for o in sub if np.isfinite(o["z_auto"]) and np.isfinite(o["z_manual"])]
        za = np.array([o["z_auto"] for o in both])
        zm = np.array([o["z_manual"] for o in both])
        within2 = [o for o in sub if np.isfinite(o["anchor_diff_s"]) and abs(o["anchor_diff_s"]) <= 2.0]
        only_auto = sum(np.isfinite(o["z_auto"]) and not np.isfinite(o["z_manual"]) for o in sub)
        only_man = sum(np.isfinite(o["z_manual"]) and not np.isfinite(o["z_auto"]) for o in sub)
        rho = spearmanr(za, zm).correlation if len(both) >= 3 else np.nan
        L += [f"## {name}（活動 {task}）", "",
              f"- 行 {len(sub)}。最初の呼びかけが 2 s 以内で一致 {len(within2)}。",
              f"- 両方の値がある {len(both)} 名：順位相関 {rho:.2f}、|z_auto − z_manual| の中央値 {np.median(np.abs(za - zm)):.2f}、"
              f"符号の一致 {np.mean(np.sign(za) == np.sign(zm)):.2f}。自動だけに値 {only_auto}、人手だけに値 {only_man}。", "",
              "| ID | 起点の差 (s) | z_auto | z_manual |", "|---|---|---|---|"]
        for o in sub:
            L.append(f"| {o['participant_id']} | {o['anchor_diff_s']:+.1f} | {o['z_auto']:+.2f} | {o['z_manual']:+.2f} |")
        L.append("")
    (OUT / "headturn_anchor_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
