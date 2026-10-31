"""Build the Frontiers paper's session files from the gen3 signals (PLAN_v1 section 3, 2026-10-24).

Writes <out_root>/<ID>/<ID>_multimodal_session_v1.json in the layout that gen3/frontiers/code/2_analysis reads
(its README, "Session files"), so that the paper's feature code (windows.py, dynamics/) runs unchanged on the
gen3 measurements. Only what the four paper features and the row metadata read is filled in.

  timeline        one frame per 0.25 s of the session axis (the gen3 frame nearest to the grid time, within
                  MATCH_TOL_S). Per role: face {det_score, role_confidence 1, head_pose (pitch, yaw, roll, degrees,
                  from roles_v2), mar, bbox} and pose {pose_quality, keypoints_px, bbox, features.torso_lean_deg,
                  events []}. Pixel coordinates are display geometry (stored x times 4/3; the 1440x1080 recordings have
                  a 4:3 pixel aspect). torso_lean_deg = atan2(dx, dy) of the vector from the shoulder midpoint to the
                  hip midpoint, as in the old pipeline, but in display geometry; it needs both shoulders and both hips
                  at keypoint confidence >= KPT_CONF (the old pipeline's visibility threshold was also 0.3).
  speech_segments (a) the speech segments of the WavLM role model after post-processing (the file mm_features uses),
                  speaker child/examiner, empty text: the silent fraction is 1 - their union / activity length;
                  (b) one short "other" utterance per attention-bid expression (BID_RE, copied from windows.py) found
                  in the fine-tuned Whisper output, placed at the times of the matched tokens (word_times), so that the
                  bid count and the head-turn anchor come out exactly as the paper defines them, anchored at the word.
                  Nothing else of the ASR text is written. If a segment has no token times, the match is placed on the
                  whole ASR segment (counted in the provenance as a fallback).
  task_segments   the hand-marked spans (not read by the analysis, which takes them from the configuration).

Time axis: the gen3 session axis (the 1440x1080 recordings concatenated by video duration), which is also the axis
of roles_v2 (t), of the ASR and diarization files, and of the hand-marked spans (manual_label_alignment.tsv: within
0.03 s of the old label axis).

Inputs:  gen3/outputs/<ID>/roles/<ID>_roles_v2.npz, gen3/outputs/<ID>/diarization/<ID>_wavlm_role_v1[_ens15]_pp1.json,
         gen3/outputs/<ID>/asr/<ID>_large-v3-lora-v1_detector30.json, gen3/manifest/participants.tsv,
         gen3/frontiers/data/task_segments.json
Usage:   gen3/venv/bin/python gen3/scripts/frontiers_session_from_gen3.py [--participant-id ID ...] [--cohort FILE]
                                                                          [--out-root DIR] [--skip-done]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

import mm_features as MF  # noqa: E402
from gen3_common import provenance  # noqa: E402
from gen3_paths import ANALYSIS_DIR, COHORT_YAML, GEN3_ROOT, MANIFEST_DIR, participant_output_dir  # noqa: E402

VERSION = "gen3_session_v1"
GRID_S = 0.25                      # the paper's timeline step
MATCH_TOL_S = 0.04                 # a gen3 frame (30 Hz) must lie this close to the grid time
X_SCALE = 4.0 / 3.0                # stored x -> display x
KPT_CONF = 0.3                     # shoulders and hips must all reach this score for the trunk angle
FPS = 29.97
ASR_NAME = "large-v3-lora-v1_detector30"
DEFAULT_COHORT = COHORT_YAML                   # $ADOS_ROOT/inputs/cohort.yaml
DEFAULT_OUT = ANALYSIS_DIR / "sessions"
COCO = {"nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
        "left_wrist": 9, "right_wrist": 10}
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12

# Copied from pairs/src/ados_extract/windows.py on 2026-10-24 (unchanged).
BID_RE = re.compile(
    r"(?<![てで])見て|(?<![てで])みて|ほら|ホラ|こっち|ここ[見み]|あれ見|そっち"
    r"|なんだ|何だ|なに[?？]|何[?？]|これ[?？]|なにかな|何かな"
    r"|うさぎ|ウサギ"
)


def part_list(pid: str) -> list[dict]:
    rows = {r["participant_id"]: r for r in csv.DictReader(open(MANIFEST_DIR / "participants.tsv"), delimiter="\t")}
    out, t = [], 0.0
    for item in rows[pid]["videos"].split("|"):
        name, res, dur = item.split(":")
        if res != "1440x1080":
            continue
        d = float(re.search(r"v([\d.]+)s", dur).group(1))
        out.append({"video_stem": name.replace(".mp4", ""), "resolution": res, "offset_sec": round(t, 3), "duration_sec": d})
        t += d
    return out


def _box(b) -> list[float] | None:
    b = np.asarray(b, float)
    if b.shape != (4,) or not np.all(np.isfinite(b)):
        return None
    return [round(float(b[0]) * X_SCALE, 1), round(float(b[1]), 1), round(float(b[2]) * X_SCALE, 1), round(float(b[3]), 1)]


def timeline(z) -> tuple[list[dict], dict]:
    t = z["t"].astype(float)
    n_grid = int(np.floor(t[-1] / GRID_S)) + 1
    grid = GRID_S * np.arange(n_grid)
    j = np.searchsorted(t, grid)
    j0 = np.clip(j - 1, 0, len(t) - 1)
    j1 = np.clip(j, 0, len(t) - 1)
    near = np.where(np.abs(t[j0] - grid) <= np.abs(t[j1] - grid), j0, j1)
    ok = np.abs(t[near] - grid) <= MATCH_TOL_S
    sig = {}
    for role in ("child", "examiner"):
        sig[role] = {k: z[f"{role}_{k}"] for k in ("face_score", "head_pose", "face_box", "mouth_open",
                                                   "body_score", "body_kpts", "body_box")}
    frames, stats = [], {"grid_frames": int(n_grid), "matched": int(ok.sum()),
                         "child_face": 0, "child_pose": 0, "child_lean_defined": 0,
                         "examiner_face": 0, "examiner_pose": 0}
    for g, i, good in zip(grid, near, ok):
        if not good:
            continue
        fr: dict = {"time_sec": round(float(g), 3), "face": [], "pose": []}
        for role in ("child", "examiner"):
            s = sig[role]
            fs, hp = float(s["face_score"][i]), s["head_pose"][i].astype(float)
            if np.isfinite(fs) and np.all(np.isfinite(hp)):
                mo = float(s["mouth_open"][i])
                fr["face"].append({
                    "role": role, "det_score": round(fs, 4), "role_confidence": 1.0,
                    "head_pose": {"pitch": round(float(hp[0]), 2), "yaw": round(float(hp[1]), 2), "roll": round(float(hp[2]), 2)},
                    "mar": round(mo, 4) if np.isfinite(mo) else None,
                    "bbox": _box(s["face_box"][i]),
                })
                stats[f"{role}_face"] += 1
            bs = float(s["body_score"][i])
            if np.isfinite(bs):
                kp = s["body_kpts"][i].astype(float)
                kpx = {}
                for name, k in COCO.items():
                    if np.all(np.isfinite(kp[k, :2])):
                        kpx[name] = {"x": round(kp[k, 0] * X_SCALE, 2), "y": round(kp[k, 1], 2),
                                     "visibility": round(float(kp[k, 2]), 4)}
                lean = None
                four = kp[[L_SHO, R_SHO, L_HIP, R_HIP]]
                if np.all(np.isfinite(four[:, :2])) and np.all(four[:, 2] >= KPT_CONF):
                    sho = (kp[L_SHO, :2] + kp[R_SHO, :2]) / 2
                    hip = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
                    dx = (hip[0] - sho[0]) * X_SCALE
                    dy = hip[1] - sho[1]
                    lean = round(float(np.degrees(np.arctan2(dx, dy + 1e-6))), 2)
                    if role == "child":
                        stats["child_lean_defined"] += 1
                fr["pose"].append({
                    "role": role, "pose_quality": round(bs, 4), "keypoints_px": kpx, "bbox": _box(s["body_box"][i]),
                    "features": {"torso_lean_deg": lean}, "events": [],
                })
                stats[f"{role}_pose"] += 1
        frames.append(fr)
    return frames, stats


def speech_segments(pid: str) -> tuple[list[dict], dict]:
    dia_path = MF.diarization_path(pid)
    doc = json.loads(dia_path.read_text())
    segs = [{"start": round(float(u["start"]), 3), "end": round(float(u["end"]), 3), "text": "",
             "speaker": "child" if u["speaker"] == "child" else "examiner", "source": "wavlm"}
            for u in doc["speaker_diarization"]]
    n_wavlm = len(segs)
    asr_path = participant_output_dir(pid) / "asr" / f"{pid}_{ASR_NAME}.json"
    asr = json.load(open(asr_path))
    words = sorted(asr.get("words") or [], key=lambda w: float(w["start"]))
    n_bid, n_fallback = 0, 0
    for s in sorted(asr.get("segments") or [], key=lambda s: float(s["start"])):
        a0, b0 = float(s["start"]), float(s["end"])
        toks = [w for w in words if a0 - 0.05 <= float(w["start"]) <= b0 + 0.05]
        if toks:
            text = "".join(str(w.get("word") or "") for w in toks)
            ends = np.cumsum([len(str(w.get("word") or "")) for w in toks])   # char offset after each token
            for m in BID_RE.finditer(text):
                i0 = int(np.searchsorted(ends, m.start(), side="right"))
                i1 = int(np.searchsorted(ends, m.end() - 1, side="right"))
                i0, i1 = min(i0, len(toks) - 1), min(i1, len(toks) - 1)
                st = float(toks[i0]["start"])
                en = max(float(toks[i1]["end"]), st + 0.1)
                segs.append({"start": round(st, 3), "end": round(en, 3), "text": m.group(0), "speaker": "other",
                             "source": "asr_bid", "asr_segment_start": round(a0, 3)})
                n_bid += 1
        else:
            for m in BID_RE.finditer(str(s.get("text") or "")):
                segs.append({"start": round(a0, 3), "end": round(b0, 3), "text": m.group(0), "speaker": "other",
                             "source": "asr_bid_segment", "asr_segment_start": round(a0, 3)})
                n_bid += 1
                n_fallback += 1
    segs.sort(key=lambda u: (u["start"], u["end"]))
    return segs, {"n_wavlm_segments": n_wavlm, "n_bid_utterances": n_bid, "n_bid_fallback_segment": n_fallback,
                  "diarization_file": str(dia_path), "asr_file": str(asr_path)}


def build(pid: str, out_root: Path) -> dict:
    t0 = time.time()
    roles_path = participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz"
    z = np.load(roles_path)
    frames, tstats = timeline(z)
    speech, sstats = speech_segments(pid)
    spans = MF.task_spans(pid) or {}
    task_rows = [{"task_id": tid, "session_start_sec": round(a, 3), "session_end_sec": round(b, 3)}
                 for tid, ss in sorted(spans.items()) for a, b in ss]
    duration = float(z["t"][-1]) + 1.0 / FPS
    doc = {
        "participant_id": pid,
        "video_id": pid,
        "pipeline_version": VERSION,
        "description": "Session file built from the gen3 signals for the Frontiers paper's feature code (see the "
                       "docstring of gen3/scripts/frontiers_session_from_gen3.py).",
        "duration_sec": round(duration, 3),
        "sample_interval_sec": GRID_S,
        "time_axis": {"origin": "gen3 session axis: the 1440x1080 recordings concatenated by video duration",
                      "t0": 0.0, "unit": "s"},
        "coordinates": "display geometry (stored x * 4/3); angles computed in display geometry",
        "source_parts": part_list(pid),
        "task_segments": task_rows,
        "speech_segments": speech,
        "timeline": frames,
        "quality_summary": {**tstats, **{k: v for k, v in sstats.items() if k.startswith("n_")}},
        "provenance": provenance(
            [roles_path, Path(sstats["diarization_file"]), Path(sstats["asr_file"]), MF.TASK_SEGMENTS,
             MANIFEST_DIR / "participants.tsv"],
            params={"version": VERSION, "grid_s": GRID_S, "match_tol_s": MATCH_TOL_S, "x_scale": X_SCALE,
                    "kpt_conf": KPT_CONF, "asr": ASR_NAME, "bid_re": BID_RE.pattern,
                    "head_pose_source": "roles_v2 child/examiner_head_pose (pitch, yaw, roll)",
                    "trunk_angle": "atan2((hip_x - shoulder_x) * 4/3, hip_y - shoulder_y), degrees; midpoints of COCO 5/6 and 11/12"},
        ),
    }
    out = out_root / pid / f"{pid}_multimodal_session_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False))
    tmp.replace(out)
    return {"participant_id": pid, "out": str(out), "elapsed_s": round(time.time() - t0, 1), **doc["quality_summary"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant-id", nargs="*")
    ap.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    ids = a.participant_id or [str(x) for x in yaml.safe_load(a.cohort.read_text())["participant_ids"]]
    for pid in ids:
        out = a.out_root / pid / f"{pid}_multimodal_session_v1.json"
        if a.skip_done and out.exists():
            print(f"{pid}: done", flush=True)
            continue
        try:
            print(json.dumps(build(pid, a.out_root), ensure_ascii=False), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{pid}: FAILED {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
