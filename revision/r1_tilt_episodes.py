"""First review round (December 2026): cut the trunk-tilt episodes of the demonstration task for the event-level
annotation by a rater who does not know the SA scores. The SA score is not read here.

Tilt points are exactly those the paper's feature counts (pairs/src/ados_extract/windows.py):
  the child's pose on the 0.25-s session timeline, inside the hand-marked spans of task 4 (an activity shorter than
  20 s gives no value), |torso_lean_deg| > 20.
An episode is a run of tilt points; runs separated by at most 1 s are joined.
Check: the number of tilt points per minute must equal the paper's ges_child_leaning_away_per_min for every child.

Per child at most 8 episodes are drawn at random (seed 20261216). Each clip runs from 2 s before the episode to 2 s
after it, at most 12 s (then it ends 10 s after the episode start), and is clipped to its recording part. Audio is kept.
Item ids are random-looking codes from (seed, child, episode start), so the rater sees children mixed.

Inputs (read only): $ADOS_ROOT/analysis/sessions/<ID>/<ID>_multimodal_session_v1.json,
  $ADOS_ROOT/analysis/features/windows/features_task.csv, $ADOS_ROOT/inputs/recordings/<ID>/<video>.mp4
Outputs, under $ADOS_ROOT/tilt_annotation/: media/clips_v1/e_<code>.mp4 and items.json (what the rating tool needs: no
  ID, no score), manifest/episodes_v1.tsv (every episode), manifest/items_v1.tsv (the drawn ones, with the child's ID;
  not to be opened by the rater), manifest/episodes_v1.json (summary and provenance).
Usage: .venv-pipeline/bin/python revision/r1_tilt_episodes.py   (needs ffmpeg)
Then the rater uses revision/tilt_annotation/ (serve_tilt.py), and revision/r1_tilt_analyze.py summarizes the ratings.

Adapted on 2026-12-15 from the study's copy (sha256 fbed671d01e0e201...): the paths now come from $ADOS_ROOT
(pipeline/gen3_paths.py); the computation is unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from gen3_paths import ADOS_ROOT, ANALYSIS_DIR, PROCESSED_MEDIA_DIR  # noqa: E402

SESS = ANALYSIS_DIR / "sessions"
FEAT = ANALYSIS_DIR / "features" / "windows" / "features_task.csv"
REC = PROCESSED_MEDIA_DIR                               # $ADOS_ROOT/inputs/recordings
OUT = ADOS_ROOT / "tilt_annotation"
MEDIA = OUT / "media" / "clips_v1"
MAN = OUT / "manifest"

TASK = 4
LEAN_DEG = 20.0          # windows.py LEAN_DEG
MIN_TASK_SEC = 20.0      # windows.py: an activity shorter than 20 s gives no value
JOIN_GAP = 1.0           # runs separated by <= 1 s are one episode
N_MAX = 8
SEED = 20261216
PRE, POST, CLIP_MAX = 2.0, 2.0, 12.0
VF = "yadif=mode=send_frame:parity=auto:deint=all,scale=1280:720,setsar=1"   # as make_validity_items.py


def spans(sess: dict) -> list[tuple[float, float]]:
    xs = sorted((float(t["session_start_sec"]), float(t["session_end_sec"])) for t in sess.get("task_segments") or []
                if int(t.get("task_id", -1)) == TASK and t.get("session_start_sec") is not None
                and t.get("session_end_sec") is not None and float(t["session_end_sec"]) > float(t["session_start_sec"]))
    out: list[list[float]] = []
    for a, b in xs:                                     # windows.py _merge_intervals
        if out and a <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def child_lean(fr: dict) -> float | None:
    for it in fr.get("pose") or []:
        if isinstance(it, dict) and it.get("role") == "child":
            v = (it.get("features") or {}).get("torso_lean_deg")
            return float(v) if v is not None and np.isfinite(float(v)) else None
    return None


def episodes(times: list[float]) -> list[tuple[float, float, int]]:
    """(start, end, n points) of runs of tilt points; a point covers [t, t + 0.25)."""
    out: list[list[float]] = []
    for t in times:
        if out and t - out[-1][1] <= JOIN_GAP + 1e-6:
            out[-1][1] = t + 0.25
            out[-1][2] += 1
        else:
            out.append([t, t + 0.25, 1])
    return [(round(a, 3), round(b, 3), int(n)) for a, b, n in out]


def locate(sess: dict, t: float) -> tuple[str, float, float]:
    for p in sess["source_parts"]:
        if p["resolution"] == "1440x1080" and p["offset_sec"] <= t < p["offset_sec"] + p["duration_sec"]:
            return p["video_stem"], float(p["offset_sec"]), float(p["duration_sec"])
    raise ValueError(f"time {t} outside the parts")


def code(pid: str, t: float) -> str:
    return hashlib.sha1(f"{SEED}|{pid}|tilt|{t:.3f}".encode()).hexdigest()[:6]


def main() -> None:
    paper = {}
    with open(FEAT, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["task_id"]) == TASK and r.get("ges_child_leaning_away_per_min", "") not in ("", "nan"):
                paper[r["participant_id"]] = float(r["ges_child_leaning_away_per_min"])
    rng = np.random.default_rng(SEED)
    MEDIA.mkdir(parents=True, exist_ok=True)
    MAN.mkdir(parents=True, exist_ok=True)
    all_eps, items, mismatch, no_task = [], [], [], []
    pids = sorted(p.name for p in SESS.iterdir() if p.is_dir())
    for pid in pids:
        sess = json.loads((SESS / pid / f"{pid}_multimodal_session_v1.json").read_text(encoding="utf-8"))
        ivs = spans(sess)
        dur = sum(b - a for a, b in ivs)
        if not ivs or dur < MIN_TASK_SEC:
            no_task.append(pid)
            continue
        tilt = []
        for fr in sess.get("timeline") or []:
            t = float(fr.get("time_sec", np.nan))
            if not np.isfinite(t) or not any(a <= t < b for a, b in ivs):
                continue
            v = child_lean(fr)
            if v is not None and abs(v) > LEAN_DEG:
                tilt.append(t)
        rate = len(tilt) / (dur / 60.0)
        if pid not in paper or abs(rate - paper[pid]) > 1e-9:
            mismatch.append((pid, rate, paper.get(pid)))
        eps = episodes(sorted(tilt))
        for k, (a, b, n) in enumerate(eps):
            all_eps.append({"participant_id": pid, "episode": k, "start": a, "end": b, "length": round(b - a, 3), "n_points": n})
        pick = sorted(rng.choice(len(eps), size=min(N_MAX, len(eps)), replace=False)) if eps else []
        for k in pick:
            a, b, n = eps[k]
            video, p0, pdur = locate(sess, a)
            c0 = max(a - PRE, p0)
            c1 = min(b + POST, a + CLIP_MAX - PRE, p0 + pdur)
            c = code(pid, a)
            out = MEDIA / f"e_{c}.mp4"
            if not out.exists():
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{c0 - p0:.3f}", "-i", str(REC / pid / f"{video}.mp4"),
                                "-t", f"{c1 - c0:.3f}", "-vf", VF, "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                                "-c:a", "aac", "-b:a", "96k", str(out)], check=True)
            items.append({"item_id": f"e_{c}", "participant_id": pid, "episode": int(k), "ep_start": a, "ep_end": b,
                          "ep_length": round(b - a, 3), "n_points": n, "video": video, "clip_start": round(c0, 3),
                          "clip_end": round(c1, 3), "ep_on_in_clip": round(a - c0, 3), "ep_off_in_clip": round(min(b, c1) - c0, 3)})
        print(pid, f"tilt points {len(tilt)}", f"episodes {len(eps)}", f"drawn {len(pick)}", flush=True)
    items.sort(key=lambda r: r["item_id"])
    for name, rows in (("episodes_v1.tsv", all_eps), ("items_v1.tsv", items)):
        with open(MAN / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
    (MEDIA / "items.json").write_text(json.dumps(
        [{"id": r["item_id"], "on": r["ep_on_in_clip"], "off": r["ep_off_in_clip"], "len": round(r["clip_end"] - r["clip_start"], 3)}
         for r in items], ensure_ascii=False, indent=0), encoding="utf-8")
    kids = sorted({r["participant_id"] for r in all_eps})
    summary = {"children_with_task": len(pids) - len(no_task), "children_with_episode": len(kids), "episodes": len(all_eps),
               "items": len(items), "episode_length_s": {q: float(np.percentile([r["length"] for r in all_eps], p))
                                                       for q, p in (("q25", 25), ("median", 50), ("q75", 75), ("max", 100))},
               "check_rate_equals_paper": not mismatch, "mismatch": mismatch, "no_task4": no_task}
    me = Path(__file__).resolve()
    summary["provenance"] = {"created_at": datetime.now().astimezone().isoformat(), "script": str(me),
                             "script_sha256": hashlib.sha256(me.read_bytes()).hexdigest(),
                             "params": {"task": TASK, "lean_deg": LEAN_DEG, "join_gap_s": JOIN_GAP, "n_max": N_MAX, "seed": SEED,
                                        "pre_s": PRE, "post_s": POST, "clip_max_s": CLIP_MAX, "video_filter": VF},
                             "python": sys.version.split()[0]}
    (MAN / "episodes_v1.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
