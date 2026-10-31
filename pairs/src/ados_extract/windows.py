"""Time windows, replies, gestures, and ASR text (one row per person × task).

Speech uses diarized speaker labels. Pose/face uses vision role labels.
The two are never combined in one formula (ce_swap IDs disagree).

A task interval is a **set of disjoint spans**: an activity that was
interrupted and resumed is annotated as several stretches, and the time in
between belongs to whatever ran instead. So every "per minute" here divides
by the union of the spans, "first half" and "second half" split that union at
its midpoint, and no pair of turns straddles a span boundary -- a silence that
contains another activity is not a response latency.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROLES = ("child", "examiner")
TURN_MERGE_SEC = 1.0
REPLY_SEC = 2.0
LONG_SILENCE_SEC = 2.0
BACKCHANNEL_SEC = 1.0
BACKCHANNEL_TEXTS = {"うん", "はい", "ええ", "あー", "ん", "あ", "えっ", "ふん"}
# leaning_away is counted from the tilt itself, not from the upstream pose
# events: those were marked with role-specific rules before the child/examiner
# swap of the ce_swap IDs and stayed with the original role, so for those 14
# children the "child" marks came from the examiner rule (2026-10-15).
LEAN_DEG = 20.0
EVENT_TYPES = (
    "pointing_candidate",
    "arm_extended",
    "fidgeting",
    "hand_near_face",
    "leaning_away",
)
# Keyed by the current task_id (1-10, ados_ffm.data.TASKS), not the ADOS-2
# protocol's 14-activity numbering (see references/ados2_module2_item_task_map.md).
# The old j=4 entry (joint interactive play) had no keyword mapping here since
# that activity has no independent segment among the current 10 tasks.
TASK_KEYWORDS: dict[int, tuple[str, ...]] = {
    9: (
        "食べ",
        "おいしい",
        "ください",
        "おやつ",
        "ジュース",
        "パン",
        "クッキー",
    ),  # おやつ
    2: ("なって", "ごっこ", "だよ", "わん", "ぶー", "先生"),  # ごっこあそび
}

ASR_RISKY_PREFIXES = ("txt_", "kw_")

# Attention bids (joint attention, activity 3).  The wording is frozen in
# src2/ados_pre/design_speakerfree.py; keep the two in step.
#
# The speaker label is deliberately not consulted.  "見て" and "ほら" are almost
# always the examiner's words, and filtering on a label whose measured accuracy
# is 53.6% loses a third of the bids for no gain (rank correlation with the
# hand-labelled count is 0.945 without the filter, 0.680 with it).
BID_RE = re.compile(
    r"(?<![てで])見て|(?<![てで])みて|ほら|ホラ|こっち|ここ[見み]|あれ見|そっち"
    r"|なんだ|何だ|なに[?？]|何[?？]|これ[?？]|なにかな|何かな"
    r"|うさぎ|ウサギ"
)
# "ねずみ"/"ネズミ" were removed on 2026-10-16 (author's decision): the word never
# occurred in response to joint attention and is not one of its objects.
# Bids this close together are one bid, called more than once.
BID_MERGE_SEC = 3.0
# How long after a bid the child has to turn, and how much of the run-up sets
# where the head was pointing beforehand.
GAZE_RESPONSE_SEC = 3.0
GAZE_BASELINE_SEC = 2.0
# Offsets tried when measuring the same swing elsewhere in the activity, which
# is what the response is scored against.
GAZE_REFERENCE_STEP_SEC = 1.0


def session_path(data_root: Path, pid: str) -> Path:
    return data_root / pid / f"{pid}_multimodal_session_v1.json"


def _role_inst(items: Any, role: str) -> dict | None:
    if not items:
        return None
    for it in items:
        if isinstance(it, dict) and it.get("role") == role:
            return it
    return None


def _merge_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    xs = sorted((float(a), float(b)) for a, b in ivs if b > a)
    out = [xs[0]]
    for a, b in xs[1:]:
        if a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _covered(t: float, ivs: list[tuple[float, float]]) -> bool:
    return any(a <= t < b for a, b in ivs)


def _progress(t: float, ivs: list[tuple[float, float]]) -> float | None:
    done = 0.0
    total = sum(b - a for a, b in ivs)
    if total <= 0:
        return None
    for a, b in ivs:
        if t < a:
            return done / total
        if t < b:
            return (done + (t - a)) / total
        done += b - a
    return 1.0


def _clip_speech(segs: Iterable[dict], ivs: list[tuple[float, float]]) -> list[dict]:
    out = []
    for s in segs:
        if s.get("speaker") not in ROLES:
            continue
        a0, b0 = float(s["start"]), float(s["end"])
        for t0, t1 in ivs:
            a, b = max(a0, t0), min(b0, t1)
            if b - a <= 0.05:
                continue
            d = dict(s)
            d["start"], d["end"] = a, b
            out.append(d)
    return sorted(out, key=lambda x: x["start"])


def _turns(utts: list[dict]) -> list[dict]:
    turns: list[dict] = []
    for u in utts:
        if (
            turns
            and turns[-1]["speaker"] == u["speaker"]
            and u["start"] - turns[-1]["end"] <= TURN_MERGE_SEC
        ):
            t = turns[-1]
            t["end"] = u["end"]
            t["texts"].append(str(u.get("text") or ""))
            t["n_utt"] += 1
            continue
        turns.append(
            {
                "speaker": u["speaker"],
                "start": u["start"],
                "end": u["end"],
                "texts": [str(u.get("text") or "")],
                "n_utt": 1,
            }
        )
    return turns


def _union_speech(utts: list[dict], role: str) -> float:
    iv = [(u["start"], u["end"]) for u in utts if u["speaker"] == role]
    return float(sum(b - a for a, b in _merge_intervals(iv)))


def _speech_window(
    utts_by_iv: list[list[dict]], ivs: list[tuple[float, float]], half: str
) -> dict[str, float]:
    """One half of the activity. The split is the midpoint of the union of the
    spans, so a task made of two stretches is halved by elapsed activity time
    rather than per stretch."""
    if half == "first":

        def _sel(u: dict) -> bool:
            return (_progress(0.5 * (u["start"] + u["end"]), ivs) or 1) < 0.5
    else:

        def _sel(u: dict) -> bool:
            return (_progress(0.5 * (u["start"] + u["end"]), ivs) or 0) >= 0.5

    kept_by_iv = [[u for u in grp if _sel(u)] for grp in utts_by_iv]
    keep = [u for grp in kept_by_iv for u in grp]
    span = 0.5 * sum(b - a for a, b in ivs)
    out: dict[str, float] = {}
    if span <= 1.0:
        return out
    turns = [t for grp in kept_by_iv for t in _turns(grp)]
    for r in ROLES:
        out[f"{r}_speech_frac"] = _union_speech(keep, r) / span
        out[f"{r}_turn_rate"] = len([t for t in turns if t["speaker"] == r]) / (
            span / 60.0
        )
    return out


def _median_abs_angvel(times: list[float], angs: list[float]) -> float:
    if len(times) < 4:
        return float("nan")
    vel = []
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        if 0.1 <= dt <= 0.6 and np.isfinite(angs[i]) and np.isfinite(angs[i - 1]):
            vel.append(abs(angs[i] - angs[i - 1]) / dt)
    return float(np.median(vel)) if vel else float("nan")


def _is_question(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(("？", "?", "か", "の", "かな")):
        return True
    return "？" in t or "?" in t


def _is_backchannel(text: str, dur: float) -> bool:
    t = (text or "").strip()
    if dur < BACKCHANNEL_SEC and len(t) <= 4:
        return True
    return t in BACKCHANNEL_TEXTS


def _clip_any_speech(
    segs: Iterable[dict], ivs: list[tuple[float, float]]
) -> list[dict]:
    """Every utterance inside the spans, whoever the diariser thought said it."""
    out = []
    for s in segs:
        a0, b0 = float(s["start"]), float(s["end"])
        for t0, t1 in ivs:
            a, b = max(a0, t0), min(b0, t1)
            if b - a <= 0.05:
                continue
            d = dict(s)
            d["start"], d["end"] = a, b
            out.append(d)
    return sorted(out, key=lambda x: x["start"])


def _bid_bursts(utts: list[dict]) -> list[tuple[float, float]]:
    """Start and end of each attention bid, repeats inside one bid merged."""
    out: list[list[float]] = []
    for u in utts:
        if not BID_RE.search(str(u.get("text") or "")):
            continue
        a, b = float(u["start"]), float(u["end"])
        if out and a - out[-1][1] <= BID_MERGE_SEC:
            out[-1][1] = b
            continue
        out.append([a, b])
    return [(a, b) for a, b in out]


def _child_yaw_track(session: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The child's head yaw over the whole session, one value per timeline frame.

    Not clipped to the activity: the run-up that says where the head was
    pointing sits *before* the bid, and the examiner often bids in the first
    second of the activity, which would leave that window empty.

    A frame occasionally carries two faces tracked as the child (95 of 8171 frames
    in one session); the more confident detection wins, so the series does not jump by
    the difference between two tracks.
    """
    t, y = [], []
    for fr in session.get("timeline") or []:
        ts = float(fr.get("time_sec", np.nan))
        if not np.isfinite(ts):
            continue
        best, best_score = None, -np.inf
        for it in fr.get("face") or []:
            if not isinstance(it, dict) or it.get("role") != "child":
                continue
            yaw = (it.get("head_pose") or {}).get("yaw")
            if yaw is None or not np.isfinite(float(yaw)):
                continue
            score = float(it.get("det_score") or 0.0)
            if score > best_score:
                best, best_score = float(yaw), score
        if best is not None:
            t.append(ts)
            y.append(best)
    order = np.argsort(t)
    return np.asarray(t)[order], np.asarray(y)[order]


def _head_swing(t: np.ndarray, y: np.ndarray, anchor: float) -> float:
    """Degrees between where the head was pointing and the furthest it reaches."""
    base = y[(t >= anchor - GAZE_BASELINE_SEC) & (t < anchor)]
    after = y[(t >= anchor) & (t <= anchor + GAZE_RESPONSE_SEC)]
    if base.size == 0 or after.size == 0:
        return np.nan
    return float(np.max(np.abs(after - np.median(base))))


def _head_swing_z(
    t: np.ndarray, y: np.ndarray, anchor: float, ivs: list[tuple[float, float]]
) -> float:
    """The swing after the bid against the same child's swings elsewhere.

    Without this a child who keeps turning anyway would score a response for
    free, and the measure would read restlessness rather than orienting.
    """
    swing = _head_swing(t, y, anchor)
    if not np.isfinite(swing):
        return np.nan
    ref = []
    for a, b in ivs:
        x = a + GAZE_BASELINE_SEC
        while x + GAZE_RESPONSE_SEC <= b:
            v = _head_swing(t, y, x)
            if np.isfinite(v):
                ref.append(v)
            x += GAZE_REFERENCE_STEP_SEC
    if len(ref) < 3:
        return np.nan
    sd = float(np.std(ref))
    if sd <= 0:
        return np.nan
    return float((swing - float(np.median(ref))) / sd)


def extract_one(
    session: dict[str, Any],
    task_id: int,
    *,
    task_segments: list[dict[str, Any]] | None = None,
) -> dict[str, float] | None:
    segs = [
        t
        for t in (
            task_segments
            if task_segments is not None
            else session.get("task_segments") or []
        )
        if int(t.get("task_id", -1)) == int(task_id)
    ]
    ivs = _merge_intervals(
        [
            (float(t["session_start_sec"]), float(t["session_end_sec"]))
            for t in segs
            if t.get("session_start_sec") is not None
            and t.get("session_end_sec") is not None
        ]
    )
    if not ivs:
        return None
    dur = sum(b - a for a, b in ivs)
    if dur < 20.0:
        return None
    minutes = dur / 60.0
    raw_speech = session.get("speech_segments") or []
    # Clip into each span separately so that turns, and the pairs of turns the
    # response features are built from, never cross a stretch boundary.
    speech_by_iv = [_clip_speech(raw_speech, [iv]) for iv in ivs]
    speech = [u for grp in speech_by_iv for u in grp]
    turn_groups = [_turns(grp) for grp in speech_by_iv]
    row: dict[str, float] = {
        "new_duration_sec": float(dur),
        "new_n_task_spans": float(len(ivs)),
    }

    # --- time windows (first vs second half of covered time) ---
    first = _speech_window(speech_by_iv, ivs, "first")
    second = _speech_window(speech_by_iv, ivs, "second")
    for r in ROLES:
        a = first.get(f"{r}_speech_frac", np.nan)
        b = second.get(f"{r}_speech_frac", np.nan)
        row[f"win_{r}_speech_frac_delta"] = (
            float(b - a) if np.isfinite(a) and np.isfinite(b) else np.nan
        )
        a = first.get(f"{r}_turn_rate", np.nan)
        b = second.get(f"{r}_turn_rate", np.nan)
        row[f"win_{r}_turn_rate_delta"] = (
            float(b - a) if np.isfinite(a) and np.isfinite(b) else np.nan
        )

    yaw_t = {r: {h: [] for h in ("first", "second")} for r in ROLES}
    yaw_v = {r: {h: [] for h in ("first", "second")} for r in ROLES}
    ev_counts = {r: {e: 0 for e in EVENT_TYPES} for r in ROLES}
    pose_frames = {r: 0 for r in ROLES}

    for fr in session.get("timeline") or []:
        t = float(fr.get("time_sec", np.nan))
        if not np.isfinite(t) or not _covered(t, ivs):
            continue
        prog = _progress(t, ivs)
        half = "first" if (prog or 1) < 0.5 else "second"
        for r in ROLES:
            face = _role_inst(fr.get("face"), r)
            hp = (face or {}).get("head_pose") or {}
            yaw = hp.get("yaw")
            if yaw is not None and np.isfinite(float(yaw)):
                yaw_t[r][half].append(t)
                yaw_v[r][half].append(float(yaw))
            pose = _role_inst(fr.get("pose"), r)
            if pose is None:
                continue
            pose_frames[r] += 1
            types = {
                ev.get("type")
                for ev in (pose.get("events") or [])
                if isinstance(ev, dict)
            }
            types.discard("leaning_away")
            lean = (pose.get("features") or {}).get("torso_lean_deg")
            if lean is not None and np.isfinite(float(lean)) and abs(float(lean)) > LEAN_DEG:
                types.add("leaning_away")
            for e in EVENT_TYPES:
                if e in types:
                    ev_counts[r][e] += 1

    for r in ROLES:
        v1 = _median_abs_angvel(yaw_t[r]["first"], yaw_v[r]["first"])
        v2 = _median_abs_angvel(yaw_t[r]["second"], yaw_v[r]["second"])
        row[f"win_{r}_yawvel_delta"] = (
            float(v2 - v1) if np.isfinite(v1) and np.isfinite(v2) else np.nan
        )
        for e in EVENT_TYPES:
            row[f"ges_{r}_{e}_per_min"] = float(ev_counts[r][e] / minutes)
        row[f"ges_{r}_pose_frame_frac"] = float(pose_frames[r] / max(dur / 0.25, 1.0))

    # --- response structure (speech only) ---
    child_replies = 0
    exam_turns = 0
    gaps: list[float] = []
    pairs = [(a, b) for g in turn_groups for a, b in zip(g, g[1:])]
    for prev, cur in pairs:
        if prev["speaker"] != "examiner":
            continue
        exam_turns += 1
        if cur["speaker"] != "child":
            continue
        gap = cur["start"] - prev["end"]
        gaps.append(gap)
        if 0.0 <= gap <= REPLY_SEC:
            child_replies += 1
    row["rsp_child_reply_frac"] = (
        float(child_replies / exam_turns) if exam_turns else np.nan
    )
    if gaps:
        ga = np.asarray(gaps, dtype=float)
        row["rsp_after_exam_gap_med"] = float(np.median(ga))
        row["rsp_after_exam_gap_p90"] = float(np.percentile(ga, 90))
        row["rsp_long_silence_frac"] = float(np.mean(ga > LONG_SILENCE_SEC))
    else:
        row["rsp_after_exam_gap_med"] = np.nan
        row["rsp_after_exam_gap_p90"] = np.nan
        row["rsp_long_silence_frac"] = np.nan
    row["rsp_n_exam_turns"] = float(exam_turns)

    # --- exploratory text (ASR-risky where noted) ---
    for r in ROLES:
        utt = [u for u in speech if u["speaker"] == r]
        texts = [str(u.get("text") or "") for u in utt]
        durs = [float(u["end"] - u["start"]) for u in utt]
        n = len(texts)
        chars = np.array([len(t) for t in texts], dtype=float) if n else np.array([])
        row[f"txt_{r}_n_utt"] = float(n)
        row[f"txt_{r}_question_frac"] = (
            float(np.mean([_is_question(t) for t in texts])) if n else np.nan
        )
        row[f"txt_{r}_backchannel_frac"] = (
            float(np.mean([_is_backchannel(t, d) for t, d in zip(texts, durs)]))
            if n
            else np.nan
        )
        if n >= 3 and float(np.mean(chars)) > 0:
            row[f"txt_{r}_utt_char_cv"] = float(np.std(chars) / np.mean(chars))
        else:
            row[f"txt_{r}_utt_char_cv"] = np.nan
        row[f"txt_{r}_chars_per_min"] = float(chars.sum() / minutes) if n else np.nan

    # --- attention bids and the child's answer to the first one ---
    # Neither reads the speaker label. The bid count reads the transcript; the
    # head turn reads only the face track and the hand-marked spans.
    bids = _bid_bursts(_clip_any_speech(raw_speech, ivs))
    row["txt_attention_bid_n"] = float(len(bids))
    row["txt_attention_bid_per_min"] = float(len(bids) / minutes)
    if bids:
        # Anchored on where the bid begins, not where it ends: a child who is
        # going to turn often does so while the examiner is still saying the
        # name, and the run-up that sets the baseline has to sit before the bid.
        yt, yv = _child_yaw_track(session)
        row["ges_child_head_turn_deg"] = _head_swing(yt, yv, bids[0][0])
        row["ges_child_head_turn_z"] = _head_swing_z(yt, yv, bids[0][0], ivs)
    else:
        row["ges_child_head_turn_deg"] = np.nan
        row["ges_child_head_turn_z"] = np.nan

    # --- task-specific keywords (ASR-risky) ---
    kws = TASK_KEYWORDS.get(int(task_id), ())
    blob_c = "".join(
        str(u.get("text") or "") for u in speech if u["speaker"] == "child"
    )
    blob_e = "".join(
        str(u.get("text") or "") for u in speech if u["speaker"] == "examiner"
    )
    for kw in kws:
        row[f"kw_child_{kw}_per_min"] = float(blob_c.count(kw) / minutes)
        row[f"kw_exam_{kw}_per_min"] = float(blob_e.count(kw) / minutes)
    return row


def extract_windows(
    data_root: Path,
    pids: list[str],
    task_ids: tuple[int, ...],
    *,
    task_segments_by_pid: dict[str, list[dict[str, Any]]] | None = None,
) -> pd.DataFrame:
    rows = []
    for pid in pids:
        path = session_path(data_root, pid)
        if not path.exists():
            continue
        session = json.loads(path.read_text(encoding="utf-8"))
        override = None
        if task_segments_by_pid is not None:
            override = task_segments_by_pid.get(str(pid))
        for tid in task_ids:
            feat = extract_one(session, tid, task_segments=override)
            if feat is None:
                continue
            feat["participant_id"] = str(pid)
            feat["task_id"] = int(tid)
            rows.append(feat)
    if not rows:
        return pd.DataFrame(columns=["participant_id", "task_id"])
    return pd.DataFrame(rows)


def feature_family(name: str) -> str:
    if name.startswith("win_"):
        return "new_window"
    if name.startswith("rsp_"):
        return "new_response"
    if name.startswith("ges_"):
        return "new_gesture"
    if name.startswith("txt_"):
        return "new_text"
    if name.startswith("kw_"):
        return "new_keyword"
    return "new_other"


def is_asr_risky(name: str) -> bool:
    return name.startswith(ASR_RISKY_PREFIXES)
