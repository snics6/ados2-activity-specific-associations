#!/usr/bin/env python
"""Build the three small tables the statistics and the paper scripts read.

    labels_min.csv      participant_id, age, sex, the three ADOS-2 scores, the
                        total and the classification, one row per child
    task_durations.csv  one row per (participant, activity, stretch) of the
                        hand-marked activity spans
    quality_task.csv    availability columns of the windows table

Taken from scripts2/export_to_paper.py of the original analysis repository,
which built these tables and then copied results into the manuscript folder.
Only the three builders are kept; everything is written to <out_dir>/outputs2/.

    python scripts2/build_tables.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ados_config  # noqa: E402
from ados_extract.task_segments import (  # noqa: E402
    TASK_JA,
    load_task_segments_map,
)
from ados_ffm.data import (  # noqa: E402
    DEFAULT_WINDOWS,
    TARGETS,
    load_overrides,
    load_cohort,
    load_labels,
)

OUT = ados_config.OUTPUTS2

# Availability columns: what the paper quotes to say a measure could be taken at
# all, which is a different question from whether it is accurate.
QUALITY_COLS = (
    "ges_child_pose_frame_frac",
    "ges_child_leaning_away_per_min",
    "txt_child_n_utt",
    "txt_attention_bid_n",
    "ges_child_head_turn_z",
)


def build_labels_min(path: Path) -> None:
    """participant_id, age, sex, the three scores and the diagnosis.

    The label workbook keeps Japanese column names; the paper reads short
    English ones, so the mapping lives here rather than in a hand-made copy.
    """
    lab = load_labels()
    cohort = [str(x) for x in load_cohort()]
    d = lab.reindex(cohort)
    out = pd.DataFrame({"participant_id": cohort})
    out["age_days"] = pd.to_numeric(d["生活年齢"], errors="coerce").to_numpy()
    sex = d["性別"].copy()
    for pid, fix in (load_overrides().get("sex") or {}).items():
        if pid in sex.index:
            sex.loc[pid] = fix["value"] if isinstance(fix, dict) else fix
    # The paper counts sex.count("M") / ("F"), so map rather than pass through.
    out["sex"] = sex.map({"男": "M", "女": "F"}).fillna("").to_numpy()
    for t in TARGETS:
        out[t["name"]] = pd.to_numeric(d[t["column"]], errors="coerce").to_numpy()
    out["SUM"] = pd.to_numeric(d["SUM"], errors="coerce").to_numpy()
    out["dx"] = d["Diagnosis"].to_numpy()
    out.to_csv(path, index=False)


def build_task_durations(path: Path) -> None:
    """One row per (participant, task, stretch); the paper sums them itself."""
    cohort = [str(x) for x in load_cohort()]
    by_pid = load_task_segments_map(cohort)
    rows = []
    for pid, segs in sorted(by_pid.items()):
        for s in segs:
            a, b = s.get("session_start_sec"), s.get("session_end_sec")
            if a is None or b is None:
                continue
            tid = int(s["task_id"])
            rows.append(
                {
                    "participant_id": str(pid),
                    "task_id": tid,
                    "task_ja": TASK_JA.get(tid, ""),
                    "stretch_index": s.get("stretch_index", 0),
                    "duration_sec": float(b) - float(a),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def build_quality_task(path: Path) -> None:
    win = pd.read_csv(DEFAULT_WINDOWS)
    win["participant_id"] = win["participant_id"].astype(str)
    cohort = {str(x) for x in load_cohort()}
    keep = ["participant_id", "task_id"] + [c for c in QUALITY_COLS if c in win.columns]
    missing = [c for c in QUALITY_COLS if c not in win.columns]
    if missing:
        print(f"  note: not in the windows table yet: {', '.join(missing)}")
    win[win.participant_id.isin(cohort)][keep].to_csv(path, index=False)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    build_labels_min(OUT / "labels_min.csv")
    build_task_durations(OUT / "task_durations.csv")
    build_quality_task(OUT / "quality_task.csv")
    lab = pd.read_csv(OUT / "labels_min.csv")
    ados_config.check_n(len(lab), "labels_min.csv")
    print(f"wrote {OUT / 'labels_min.csv'} ({len(lab)} children), "
          f"task_durations.csv, quality_task.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
