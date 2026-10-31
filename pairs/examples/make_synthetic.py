#!/usr/bin/env python
"""Write a small made-up data set with the same layout as the real inputs.

Nothing here comes from a real recording or a real child.  Every value is drawn
from a seeded random generator, the identifiers are S01 to S08, and the
utterances are a handful of invented phrases, some of which contain the
attention-bid expressions the extractor looks for.  The point is only to let
run_all.sh go from the session files to the figures without error; the
statistics it produces mean nothing.

Writes, under examples/synthetic/:

    data/<ID>/<ID>_multimodal_session_v1.json   session file (timeline + speech)
    task_segments.json                          hand-marked activity spans
    cohort.yaml                                 participant_ids
    scores.csv                                  score table (the columns read)
    score_overrides.yaml                        one example correction
    config.yaml                                 configuration for run_all.sh

    python examples/make_synthetic.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "synthetic"
SEED = 20261016
N = 8
IDS = [f"S{i:02d}" for i in range(1, N + 1)]
STEP = 0.5  # seconds between timeline frames (the real files use 0.25)
TASKS = (
    (1, "A_construction", "構成課題"),
    (2, "B_pretend", "ごっこあそび"),
    (3, "C_joint", "共同注意"),
    (4, "D_demo", "実演"),
    (5, "E_picture", "絵の説明"),
    (6, "F_book", "本のストーリーの説明"),
    (7, "G_free", "自由遊び"),
    (8, "H_birthday", "誕生日"),
    (9, "I_snack", "おやつ"),
    (10, "J_routine", "ルーティン"),
)
# Invented phrases.  The first group contains attention-bid expressions.
BID_PHRASES = ("ほら見て", "あれ見て", "こっちだよ", "なにかな", "これ?", "そっち見て")
ADULT_PHRASES = ("じゃあやってみよう", "いいね", "つぎはこれ", "どうぞ", "そうだね", "上手だね")
CHILD_PHRASES = ("うん", "できた", "もっと", "これやる", "はい", "くるま")


def r(x: float, k: int = 2) -> float:
    return float(round(float(x), k))


def mmss(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d}"


def plan_tasks(rng: np.random.Generator, pid: str) -> list[dict]:
    """Consecutive activities of 24-34 s with short gaps; a few irregular rows."""
    t = 3.0
    rows = []
    for tid, stage, ja in TASKS:
        dur = float(rng.integers(24, 35))
        if pid == "S02" and tid == 7:
            # an activity interrupted and resumed: two stretches, a gap in between
            rows.append({"task_id": tid, "stage": stage, "stage_ja": ja,
                         "t0": mmss(t), "t1": mmss(t + 14), "dur": mmss(14)})
            rows.append({"task_id": tid, "stage": stage, "stage_ja": ja,
                         "t0": mmss(t + 20), "t1": mmss(t + 20 + dur), "dur": mmss(dur)})
            t += 20 + dur + 3
            continue
        row = {"task_id": tid, "stage": stage, "stage_ja": ja,
               "t0": mmss(t), "t1": mmss(t + dur), "dur": mmss(dur)}
        if pid == "S08" and tid == 4:
            row.update(t0="", t1="", dur="")  # a row with no times: the activity is missing
        if pid == "S03" and tid == 5:
            m0, s0 = divmod(int(round(t)), 60)
            m1, s1 = divmod(int(round(t + dur)), 60)
            row.update(t0=f"{m0}分{s0}秒", t1=f"{m1}分{s1}秒")  # the other time format
        rows.append(row)
        t += dur + 3.0
    return rows


def spans(rows: list[dict]) -> dict[int, list[tuple[float, float]]]:
    out: dict[int, list[tuple[float, float]]] = {}
    for row in rows:
        if not row["t0"]:
            continue
        def sec(s: str) -> float:
            if "分" in s:
                m, rest = s.split("分")
                return int(m) * 60 + int(rest.rstrip("秒"))
            m, s2 = s.split(":")
            return int(m) * 60 + int(s2)
        out.setdefault(row["task_id"], []).append((sec(row["t0"]), sec(row["t1"])))
    return out


def speech(rng: np.random.Generator, pid: str, task_spans: dict) -> list[dict]:
    segs = []
    for tid, sp in task_spans.items():
        for a, b in sp:
            t = a + float(rng.uniform(0.5, 2.0))
            first = True
            while t < b - 2.0:
                who = rng.choice(["examiner", "child", "other"], p=[0.55, 0.35, 0.10])
                bid_ok = not (pid == "S08" and tid == 3) and not (pid == "S05" and tid == 9)
                if who == "examiner" and bid_ok and (first or rng.random() < 0.3):
                    text = str(rng.choice(BID_PHRASES))
                elif who == "child":
                    text = str(rng.choice(CHILD_PHRASES))
                else:
                    text = str(rng.choice(ADULT_PHRASES))
                first = first and who != "examiner"
                dur = float(rng.uniform(0.6, 2.2))
                end = min(t + dur, b - 0.2)
                n_w = max(1, len(text) // 2)
                edges = np.linspace(t, end, n_w + 1)
                words = [{"word": text[i * 2:(i + 1) * 2] or text, "start": r(edges[i]),
                          "end": r(edges[i + 1]), "probability": r(rng.uniform(0.5, 1.0))}
                         for i in range(n_w)]
                segs.append({"start": r(t), "end": r(end), "text": text, "speaker": str(who),
                             "speaker_method": "synthetic", "speaker_confidence": r(rng.uniform(0.4, 1.0)),
                             "words": words, "tasks": [tid]})
                t = end + float(rng.uniform(0.3, 4.0))
    return sorted(segs, key=lambda s: s["start"])


def timeline(rng: np.random.Generator, pid: str, end: float, task_spans: dict, segs: list[dict]) -> list[dict]:
    times = np.arange(0.0, end + STEP / 2, STEP)
    n = len(times)
    # child's head yaw: a slow random walk plus noise, with a turn after the
    # first bid of each activity for most children
    yaw = np.cumsum(rng.normal(0, 1.2, n)) * 0.4 + rng.normal(0, 2.0, n)
    for tid, sp in task_spans.items():
        a, b = sp[0]
        bid = next((s for s in segs if a <= s["start"] < b and s["speaker"] == "examiner"
                    and any(p in s["text"] for p in ("見て", "こっち", "なにかな", "これ?", "そっち"))), None)
        if bid is not None and rng.random() < 0.7:
            k = (times >= bid["start"]) & (times <= bid["start"] + 2.5)
            yaw[k] += float(rng.uniform(10, 35)) * np.sin(np.linspace(0, np.pi, k.sum()))
    # trunk tilt: small, except for long leans by some children in some activities
    lean = rng.normal(0, 5.0, n)
    for tid, sp in task_spans.items():
        if rng.random() < 0.5:
            for a, b in sp:
                k = np.flatnonzero((times >= a) & (times < b))
                if k.size:
                    s = int(rng.integers(0, max(1, k.size - 10)))
                    lean[k[s:s + int(rng.integers(3, 10))]] = rng.uniform(22, 40)
    frames = []
    for i, t in enumerate(times):
        if rng.random() < 0.04:
            continue  # a dropped frame, as in the real files
        cx, ex = 420 + rng.normal(0, 4), 860 + rng.normal(0, 4)
        face = [
            {"role": "child", "det_score": r(rng.uniform(0.6, 0.99)), "role_confidence": r(rng.uniform(0.6, 1.0)),
             "head_pose": {"yaw": r(yaw[i], 1), "pitch": r(rng.normal(0, 5), 1), "roll": r(rng.normal(0, 3), 1)},
             "mar": r(rng.uniform(0, 0.4)), "bbox": [int(cx - 40), 180, int(cx + 40), 270]},
            {"role": "examiner", "det_score": r(rng.uniform(0.6, 0.99)), "role_confidence": r(rng.uniform(0.6, 1.0)),
             "head_pose": {"yaw": r(rng.normal(-20, 6), 1), "pitch": r(rng.normal(0, 5), 1), "roll": r(rng.normal(0, 3), 1)},
             "mar": r(rng.uniform(0, 0.4)), "bbox": [int(ex - 50), 120, int(ex + 50), 230]},
        ]
        pose = []
        for role, x0, y0, w, tilt in (("child", cx, 330, 70, lean[i]), ("examiner", ex, 300, 110, rng.normal(0, 4))):
            if rng.random() < 0.08:
                continue  # pose not found in this frame
            events = []
            if rng.random() < 0.03:
                events.append({"type": str(rng.choice(["fidgeting", "hand_near_face", "pointing_candidate"])),
                               "start": r(t), "end": r(t + STEP), "confidence": r(rng.uniform(0.3, 1.0))})
            pose.append({
                "role": role, "pose_quality": r(rng.uniform(0.3, 1.0)),
                "keypoints_px": {
                    "nose": {"x": int(x0), "y": int(y0 - 90), "visibility": r(rng.uniform(0.5, 1))},
                    "left_shoulder": {"x": int(x0 + w / 2), "y": int(y0), "visibility": r(rng.uniform(0.5, 1))},
                    "right_shoulder": {"x": int(x0 - w / 2), "y": int(y0), "visibility": r(rng.uniform(0.5, 1))},
                },
                "features": {"torso_lean_deg": r(tilt, 1)},
                "events": events,
            })
        frames.append({"time_sec": r(t), "face": face, "pose": pose})
    return frames


def main() -> None:
    rng = np.random.default_rng(SEED)
    (HERE / "data").mkdir(parents=True, exist_ok=True)
    all_rows = {}
    for pid in IDS:
        rows = plan_tasks(rng, pid)
        all_rows[pid] = rows
        sp = spans(rows)
        segs = speech(rng, pid, sp)
        end = max(b for v in sp.values() for _a, b in v) + 3.0
        doc = {
            "participant_id": pid,
            "video_id": f"{pid}_synthetic",
            "video_stem": f"{pid}_synthetic",
            "pipeline_version": "synthetic",
            "description": "made-up example; no real recording",
            "duration_sec": r(end),
            "sample_interval_sec": STEP,
            # Activity spans as the upstream pipeline guessed them.  Never read:
            # the analysis takes the hand-marked task_segments.json instead.
            "task_segments": [{"task_id": tid, "session_start_sec": a, "session_end_sec": b}
                              for tid, v in sp.items() for a, b in v],
            "speech_segments": segs,
            "timeline": timeline(rng, pid, end, sp, segs),
        }
        d = HERE / "data" / pid
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pid}_multimodal_session_v1.json").write_text(
            json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (HERE / "task_segments.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "cohort.yaml").write_text("name: synthetic\nparticipant_ids:\n" + "".join(f"  - {p}\n" for p in IDS),
                                      encoding="utf-8")

    sa = rng.integers(0, 16, N)
    rrb = rng.integers(0, 7, N)
    age = rng.integers(1830, 2590, N).astype(float)
    age[5] = np.nan  # age not recorded for one child
    scores = pd.DataFrame({
        "ID": IDS,
        "SA(対人的感情)": sa,
        "RRB(限定的・反復的行動)": rrb,
        "Comparative Score": rng.integers(1, 11, N),
        "SUM": sa + rrb,
        "生活年齢": age,
        "性別": rng.choice(["男", "女"], N),
        "Diagnosis": ["Autism", "Autism-spectrum", "Non-ASD"] * 2 + ["Autism", "Non-ASD"],
        "検査者": ["Examiner P", "Examiner Q", "Examiner R"] * 2 + ["Examiner P", "Examiner P"],
        "A-1_エコラリアではない全体的な言語水準": rng.integers(0, 3, N),
        "A-7_叙述的・慣習的・道具的・情報提供的な身振り": [0, 1, 2, 3, 1, 0, 2, 1],
        "E-1_多動": rng.integers(0, 3, N),
    })
    # The example correction below expects S03's SA and SUM as written here.
    scores.loc[scores.ID == "S03", ["SA(対人的感情)", "SUM"]] = [7, 7 + int(rrb[2])]
    scores.to_csv(HERE / "scores.csv", index=False)
    (HERE / "score_overrides.yaml").write_text(
        "# Example of the corrections file (made up).  'was' must match the table,\n"
        "# or the run stops instead of applying a correction twice.\n"
        "scores:\n"
        "  S03:\n"
        "    SA(対人的感情): {value: 6, was: 7, source: example correction}\n"
        f"    SUM: {{value: {6 + int(rrb[2])}, was: {7 + int(rrb[2])}, source: example correction}}\n"
        "sex:\n"
        "  S04: {value: 男, source: example correction}\n",
        encoding="utf-8")
    (HERE / "config.yaml").write_text(
        "# Configuration for the made-up example.  Paths are relative to this file.\n"
        "data_root: data\n"
        "task_segments: task_segments.json\n"
        "cohort: cohort.yaml\n"
        "scores: scores.csv\n"
        "score_overrides: score_overrides.yaml\n"
        "out_dir: ../../work/synthetic\n"
        f"expected_n: {N}\n"
        "sample:\n"
        "  recording_length_min: \"made-up\"\n"
        "  first_language: Japanese\n",
        encoding="utf-8")
    print(f"wrote {N} made-up sessions and the tables to {HERE}")


if __name__ == "__main__":
    main()
