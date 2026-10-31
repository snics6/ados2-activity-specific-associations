"""Cut the items for the hand check of two automatic measures of the Frontiers paper (validity, PLAN_v1 section 9).

Two kinds of items, both judged without seeing the machine's value:
  head turn   one 10-s clip per child around the FIRST attention bid in response to joint attention (task 3):
              session time [bid - 5, bid + 5] s, with audio, so the rater hears the bid at clip time 5.0 s and
              judges whether the child's head turned within the next 3 s (none / small / large / cannot tell).
  trunk tilt  up to N_TILT_FLAG frames the machine calls "large trunk tilt" (|angle| > LEAN_DEG after the 4/3
              pixel-aspect correction) and N_TILT_NOFLAG frames it does not, per child, sampled at random from
              the demonstration task (task 4) on the paper's 0.25-s grid; the rater says tilted / not / cannot tell.

The bid is the one the paper's feature uses (2026-10-25): the word-timed bid utterances that
frontiers_session_from_gen3.speech_segments() builds from the ASR (one per BID_RE match of windows.py, at the matched
tokens' times), clipped to the task spans and merged into bursts within BID_MERGE_SEC as windows.py does; the anchor is
the start of the first burst. (Until 2026-10-25 whole ASR segments overlapping the spans were matched and the anchor
was clamped to the span start, which put 15 clips at the wrong time; see first_bid.) The ASR is gen3's fine-tuned Whisper
(asr/<ID>_large-v3-lora-v1_detector30.json), whose time axis is the gen3 session axis (1440x1080 parts concatenated
by video duration), the same axis as the hand-marked spans.

Item ids are random-looking codes derived from (child, kind, time) with a fixed seed, so adding children later does
not renumber earlier items; the rater sees items in id order, i.e. mixed across children and conditions.

Inputs:  inputs/recordings/<ID>/video*.mp4 (read-only), outputs/<ID>/roles/<ID>_roles_v2.npz,
         outputs/<ID>/asr/<ID>_large-v3-lora-v1_detector30.json, manifest/participants.tsv,
         inputs/task_segments.json, inputs/cohort.yaml (all under $ADOS_ROOT)
Outputs: gen3/media/validity_v1/h_<code>.mp4, t_<code>.jpg; gen3/manifest/validity_items_v1.tsv (+ .json provenance).
         The TSV holds the machine's values and is NOT to be opened by the rater.
Usage:   gen3/venv/bin/python gen3/scripts/make_validity_items.py [--participant-id ID ...] [--cohort FILE]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

import mm_features as MF  # noqa: E402
from frontiers_session_from_gen3 import speech_segments as session_speech  # noqa: E402
from gen3_common import provenance, write_json  # noqa: E402
from gen3_paths import COHORT_YAML, MANIFEST_DIR, MEDIA_DIR, PROCESSED_MEDIA_DIR, check_writable, participant_output_dir  # noqa: E402

VERSION = "v1"
SEED = 20261024
OUT_DIR = MEDIA_DIR / f"validity_{VERSION}"
MANIFEST = MANIFEST_DIR / f"validity_items_{VERSION}.tsv"
COHORT_59 = COHORT_YAML        # release: the cohort YAML (participant_ids: [...]); a plain list of IDs, one per line, also works
ASR_NAME = "large-v3-lora-v1_detector30"

TASK_JA, TASK_DEMO = 3, 4
MIN_TASK_SEC = 20.0              # windows.py gives no value for a shorter activity
CLIP_BEFORE, CLIP_AFTER = 5.0, 5.0
N_TILT_FLAG, N_TILT_NOFLAG = 5, 5
GRID_S = 0.25                    # the paper's time grid for the trunk tilt count
LEAN_DEG = 20.0                  # the paper's threshold, now in true geometry
X_SCALE = 4.0 / 3.0              # 1440x1080 storage grid -> 16:9 display
KPT_CONF = 0.3                   # shoulders and hips must all reach this score
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12   # COCO-17 indices
VF = "yadif=mode=send_frame:parity=auto:deint=all,scale=1280:720,setsar=1"

# Copied from pairs/src/ados_extract/windows.py on 2026-10-24 (unchanged).
BID_RE = re.compile(
    r"(?<![てで])見て|(?<![てで])みて|ほら|ホラ|こっち|ここ[見み]|あれ見|そっち"
    r"|なんだ|何だ|なに[?？]|何[?？]|これ[?？]|なにかな|何かな"
    r"|うさぎ|ウサギ"
)
BID_MERGE_SEC = 3.0


def part_starts(pid: str) -> list[tuple[str, float, float]]:
    """(video file, session start, duration) of the 1440x1080 parts, as in gen3 (video durations)."""
    rows = {r["participant_id"]: r for r in csv.DictReader(open(MANIFEST_DIR / "participants.tsv"), delimiter="\t")}
    out, t = [], 0.0
    for item in rows[pid]["videos"].split("|"):
        name, res, dur = item.split(":")
        if res != "1440x1080":
            continue
        d = float(re.search(r"v([\d.]+)s", dur).group(1))
        out.append((name, t, d))
        t += d
    return out


def locate(pid: str, t_session: float) -> tuple[str, float, float, float]:
    """(video file, local time, part duration, part start) of a session time."""
    for name, p0, d in part_starts(pid):
        if p0 <= t_session < p0 + d:
            return name, t_session - p0, d, p0
    raise ValueError(f"{pid}: session time {t_session:.1f} s is outside the 1440x1080 parts")


def item_code(pid: str, kind: str, t: float) -> str:
    h = hashlib.sha1(f"{SEED}|{pid}|{kind}|{t:.3f}".encode()).hexdigest()
    return h[:6]


def first_bid(pid: str, spans: list[tuple[float, float]]) -> dict | None:
    """Session time of the first attention bid that the paper's feature uses.

    2026-10-25: the bids are the word-timed bid utterances that frontiers_session_from_gen3.speech_segments() writes
    into the session file (one per BID_RE match, at the matched tokens' times), clipped to the spans and merged into
    bursts exactly as windows.py does (_clip_any_speech, _bid_bursts), and a span union shorter than 20 s gives no
    value (windows.py skips such activities). The earlier version matched whole ASR segments (up to 28 s) that
    merely overlapped the spans and clamped the anchor to the span start, so for 15 children the clip did not show
    the bid the feature is computed from.
    """
    if sum(b - a for a, b in spans) < MIN_TASK_SEC:
        return None
    segs, _ = session_speech(pid)
    utts: list[tuple[float, float, str]] = []
    for s in segs:
        if not s.get("text"):
            continue
        for a, b in spans:
            x, y = max(float(s["start"]), a), min(float(s["end"]), b)
            if y - x > 0.05:
                utts.append((x, y, str(s["text"])))
    utts.sort()
    bursts: list[list[float]] = []
    for x, y, text in utts:
        if not BID_RE.search(text):
            continue
        if bursts and x - bursts[-1][1] <= BID_MERGE_SEC:
            bursts[-1][1] = y
            continue
        bursts.append([x, y])
    if not bursts:
        return None
    return {"bid_session_time": round(bursts[0][0], 3), "segment_start": round(bursts[0][0], 3),
            "segment_end": round(bursts[0][1], 3), "n_bursts": len(bursts)}


def trunk_angles(pid: str, spans: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(session time, |angle from vertical| in degrees) of the child's trunk on the 0.25-s grid inside the spans."""
    z = np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
    t, kp = z["t"], z["child_body_kpts"]
    ok = (kp[:, [L_SHO, R_SHO, L_HIP, R_HIP], 2] >= KPT_CONF).all(axis=1)
    sho = (kp[:, L_SHO, :2] + kp[:, R_SHO, :2]) / 2
    hip = (kp[:, L_HIP, :2] + kp[:, R_HIP, :2]) / 2
    dx = (sho[:, 0] - hip[:, 0]) * X_SCALE
    dy = hip[:, 1] - sho[:, 1]                     # image y grows downwards: positive = shoulders above hips
    ang = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))
    ang[~ok] = np.nan
    grid, vals = [], []
    for a, b in spans:
        for g in np.arange(np.ceil(a / GRID_S) * GRID_S, b, GRID_S):
            i = int(np.argmin(np.abs(t - g)))
            if abs(t[i] - g) <= 1.0 / 29.97 and np.isfinite(ang[i]):
                grid.append(float(g))
                vals.append(float(ang[i]))
    return np.asarray(grid), np.asarray(vals)


def cut_clip(pid: str, t_session: float, out: Path) -> dict | None:
    """10-s clip with the bid at clip time 5.0 s; None when a part boundary falls inside the clip."""
    name, local, dur, p0 = locate(pid, t_session)
    length = CLIP_BEFORE + CLIP_AFTER
    local -= CLIP_BEFORE
    if local < 0 or local + length > dur:
        return None
    src = PROCESSED_MEDIA_DIR / pid / name
    if not out.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{local:.3f}", "-i", str(src),
                        "-t", f"{length:.3f}", "-vf", VF, "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                        "-c:a", "aac", "-b:a", "96k", str(out)], check=True)
    return {"video": name, "local_start": round(local, 3), "clip_bid_time": round(t_session - (p0 + local), 3)}


def cut_frame(pid: str, t_session: float, out: Path) -> dict:
    name, local, _, _ = locate(pid, t_session)
    src = PROCESSED_MEDIA_DIR / pid / name
    if not out.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{local:.3f}", "-i", str(src),
                        "-frames:v", "1", "-vf", VF, "-q:v", "3", str(out)], check=True)
    return {"video": name, "local_start": round(local, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant-id", nargs="*", default=None)
    ap.add_argument("--cohort", default=str(COHORT_59))
    args = ap.parse_args()
    if args.participant_id:
        ids = args.participant_id
    elif str(args.cohort).endswith((".yaml", ".yml")):     # release: read the same cohort file as the other scripts
        import yaml
        ids = [str(x) for x in yaml.safe_load(Path(args.cohort).read_text(encoding="utf-8"))["participant_ids"]]
    else:
        ids = [l.strip() for l in Path(args.cohort).read_text().splitlines() if l.strip()]
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if MANIFEST.exists():      # keep earlier items (ids are stable), replace rows of the ids processed now
        rows = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8"), delimiter="\t") if r["participant_id"] not in ids]
    inputs: set[Path] = set()
    summary = {"head_turn": 0, "no_bid": [], "tilt_flag": 0, "tilt_noflag": 0, "no_demo": []}
    for pid in ids:
        spans = MF.task_spans(pid) or {}
        inputs.add(participant_output_dir(pid) / "asr" / f"{pid}_{ASR_NAME}.json")
        inputs.add(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
        ja = spans.get(TASK_JA, [])
        bid = first_bid(pid, ja) if ja else None
        if bid is None:
            summary["no_bid"].append(pid)
        else:
            code = item_code(pid, "h", bid["bid_session_time"])
            info = cut_clip(pid, bid["bid_session_time"], check_writable(OUT_DIR / f"h_{code}.mp4"))
            if info is None:
                summary.setdefault("bid_at_part_boundary", []).append(pid)
            else:
                rows.append({"item_id": f"h_{code}", "kind": "head_turn", "participant_id": pid, "task_id": TASK_JA,
                             "session_time": bid["bid_session_time"], **info, "machine_flag": "", "machine_value": "",
                             "note": f"segment {bid['segment_start']}-{bid['segment_end']}; bursts {bid['n_bursts']}"})
                summary["head_turn"] += 1
        demo = spans.get(TASK_DEMO, [])
        if not demo:
            summary["no_demo"].append(pid)
            continue
        grid, ang = trunk_angles(pid, demo)
        flag = ang > LEAN_DEG
        for label, mask, n in (("1", flag, N_TILT_FLAG), ("0", ~flag, N_TILT_NOFLAG)):
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
            for i in sorted(pick):
                code = item_code(pid, "t", grid[i])
                info = cut_frame(pid, grid[i], check_writable(OUT_DIR / f"t_{code}.jpg"))
                rows.append({"item_id": f"t_{code}", "kind": "trunk_tilt", "participant_id": pid, "task_id": TASK_DEMO,
                             "session_time": round(grid[i], 3), **info, "clip_bid_time": "", "machine_flag": label,
                             "machine_value": round(float(ang[i]), 2), "note": f"n_grid {len(grid)}; n_flag {int(flag.sum())}"})
                summary["tilt_flag" if label == "1" else "tilt_noflag"] += 1
        print(pid, "bid" if bid else "no bid", f"tilt grid {len(grid)} flag {int(flag.sum())}", flush=True)
    fields = ["item_id", "kind", "participant_id", "task_id", "session_time", "video", "local_start", "clip_bid_time",
              "machine_flag", "machine_value", "note"]
    if not args.participant_id:    # full run: drop media of items that no longer exist (the rater's folder must match the manifest)
        keep = {r["item_id"] for r in rows}
        stale = sorted(f.name for f in OUT_DIR.iterdir() if f.suffix in (".mp4", ".jpg") and f.stem not in keep)
        for name in stale:
            (OUT_DIR / name).unlink()
        summary["removed_stale_files"] = stale
    with open(check_writable(MANIFEST), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["item_id"]))
    write_json(MANIFEST.with_suffix(".json"), {
        "n_items": len(rows), "summary": summary,
        "provenance": provenance(sorted(inputs) + [MF.TASK_SEGMENTS, MANIFEST_DIR / "participants.tsv"], params={
            "seed": SEED, "clip_before_s": CLIP_BEFORE, "clip_after_s": CLIP_AFTER, "n_tilt_flag": N_TILT_FLAG,
            "n_tilt_noflag": N_TILT_NOFLAG, "grid_s": GRID_S, "lean_deg": LEAN_DEG, "x_scale": X_SCALE,
            "kpt_conf": KPT_CONF, "asr": ASR_NAME, "bid_re": BID_RE.pattern, "bid_merge_sec": BID_MERGE_SEC,
            "video_filter": VF})})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
