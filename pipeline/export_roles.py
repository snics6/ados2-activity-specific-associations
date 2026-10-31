"""Per-frame child / examiner series: the interface for later feature extraction.

Joins the per-frame detections (extract_visual.py), the identities and roles
(identify_persons.py) and the speech-role probabilities into one array per role on
the video frame grid of the session (1440x1080 camera, 29.97 fps, no resampling).
For each role and frame the person detection and the face of that identity with the
highest score are kept; frames where the person is not seen are NaN.

Roles: child = child_identity, examiner = examiner_identity (the adult main identity
with the most face frames) of <ID>_identities_<VERSION>.json. The output carries the
same version as the identities it is built from (identify_persons.VERSION).

Coordinates stay on the stored 1440x1080 pixel grid. The pixels are not square
(sample aspect ratio 4:3, displayed as 1920x1080), so multiply x by 4/3 before any
angle or distance. Head pose needs no correction: its rotation is fitted with each
row normalised, which cancels a scaling of x. The video is interlaced (top field first).

Inputs:  gen3/work/<ID>/visual/<ID>_part<i>_visual.npz, <ID>_identity_<VERSION>.npz,
         gen3/outputs/<ID>/visual/<ID>_identities_<VERSION>.json,
         gen3/outputs/<ID>/diarization/<ID>_<audio_system>_prob.npz,
         gen3/outputs/<ID>/reference/<ID>_manual_labels_v1.json (if present)
Output:  gen3/outputs/<ID>/roles/<ID>_roles_<VERSION>.npz  (N = frames of the session)
  t, part, frame                       (N,)  session time [s], part number, frame in the part
  n_persons                            (N,)  person detections with score >= 0.5
  <role>_body_box / _body_score        (N, 4) / (N,)   x1, y1, x2, y2 in pixels
  <role>_body_kpts                     (N, 17, 3)      COCO keypoints x, y, confidence
  <role>_face_box / _face_score        (N, 4) / (N,)
  <role>_face_kps5                     (N, 5, 2)       eyes, nose, mouth corners
  <role>_face_lmk68                    (N, 68, 3)      iBUG 68 points (x, y, depth)
  <role>_head_pose                     (N, 3)          pitch, yaw, roll [deg]
  <role>_mouth_open                    (N,)            inner-lip gap / face height (NaN if |yaw| > 75)
  speech_child_prob, speech_adult_prob (N,)  audio role detector at the frame times
  ref_child_speaking, ref_adult_speaking (N,) manual labels (labelled IDs only)
plus <ID>_roles_<VERSION>.json (roles, coverage, provenance).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import provenance, session_parts, write_json  # noqa: E402
from gen3_paths import (  # noqa: E402
    check_writable, input_videos, participant_output_dir, participant_work_dir, reference_dir, select_ids,
)
from identify_persons import PERSON_MIN_SCORE, VERSION  # noqa: E402

ROLES = ("child", "examiner")
SAMPLE_ASPECT = 4 / 3   # pixel width / height of all 1440x1080 videos (ffprobe sample_aspect_ratio)
BODY = {"body_box": ("person_box", (4,)), "body_score": ("person_score", ()), "body_kpts": ("person_kpts", (17, 3))}
FACE = {"face_box": ("face_box", (4,)), "face_score": ("face_score", ()), "face_kps5": ("face_kps5", (5, 2)),
        "face_lmk68": ("face_lmk68", (68, 3)), "head_pose": ("face_pose", (3,))}


def best_per_frame(frame: np.ndarray, score: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Indices (subset of sel) of the highest-score detection in each frame."""
    order = sel[np.argsort(-score[sel], kind="stable")]
    _, first = np.unique(frame[order], return_index=True)
    return order[first]


def export(pid: str, camera: str) -> dict:
    parts = session_parts(input_videos(pid), camera)
    vdir = participant_work_dir(pid) / "visual"
    data = [dict(np.load(vdir / f"{pid}_part{p['part']}_visual.npz")) for p in parts]
    idn = np.load(vdir / f"{pid}_identity_{VERSION}.npz")
    info_path = participant_output_dir(pid) / "visual" / f"{pid}_identities_{VERSION}.json"
    info = json.loads(info_path.read_text())
    role_ident = {"child": info["child_identity"], "examiner": info["examiner_identity"]}

    n_frames = [int(d["n_frames"]) for d in data]
    offsets = np.concatenate([[0], np.cumsum(n_frames)])
    N = int(offsets[-1])
    out = {
        "t": np.concatenate([float(d["session_start"]) + np.arange(n) / float(d["fps"])
                             for d, n in zip(data, n_frames)]),
        "part": np.concatenate([np.full(n, p["part"], np.int8) for p, n in zip(parts, n_frames)]),
        "frame": np.concatenate([np.arange(n, dtype=np.int32) for n in n_frames]),
        "n_persons": np.zeros(N, np.int8),
    }
    for r in ROLES:
        for k, (_, shape) in {**BODY, **FACE}.items():
            out[f"{r}_{k}"] = np.full((N, *shape), np.nan, np.float32)
        out[f"{r}_mouth_open"] = np.full(N, np.nan, np.float32)

    for pi, (p, d) in enumerate(zip(parts, data)):
        o = offsets[pi]
        ok = d["person_score"] >= PERSON_MIN_SCORE
        np.add.at(out["n_persons"], o + d["person_frame"][ok], 1)
        pident = idn[f"part{p['part']}_person_identity"]
        fident = idn[f"part{p['part']}_face_identity"]
        mouth = idn[f"part{p['part']}_face_mouth_open"]
        for r, ident in role_ident.items():
            if ident is None:
                continue
            b = best_per_frame(d["person_frame"], d["person_score"], np.flatnonzero(pident == ident))
            for k, (src, _) in BODY.items():
                out[f"{r}_{k}"][o + d["person_frame"][b]] = d[src][b]
            f = best_per_frame(d["face_frame"], d["face_score"], np.flatnonzero(fident == ident))
            for k, (src, _) in FACE.items():
                out[f"{r}_{k}"][o + d["face_frame"][f]] = d[src][f]
            out[f"{r}_mouth_open"][o + d["face_frame"][f]] = mouth[f]

    prob_path = participant_output_dir(pid) / "diarization" / f"{pid}_{info['audio_system']}_prob.npz"
    pr = np.load(prob_path)["prob"].astype(np.float32)
    tk = 0.02 * np.arange(len(pr)) + 0.0125
    out["speech_child_prob"] = np.interp(out["t"], tk, pr[:, 0]).astype(np.float32)
    out["speech_adult_prob"] = np.interp(out["t"], tk, pr[:, 1]).astype(np.float32)
    inputs = [vdir / f"{pid}_part{p['part']}_visual.npz" for p in parts] + [
        vdir / f"{pid}_identity_{VERSION}.npz", info_path, prob_path]
    ref_path = reference_dir(pid) / f"{pid}_manual_labels_v1.json"
    if ref_path.exists():
        rc, ra = np.zeros(N, bool), np.zeros(N, bool)
        for u in json.loads(ref_path.read_text())["utterances"]:
            m = (out["t"] >= u["start"]) & (out["t"] < u["end"])
            (rc if u["speaker"] == "child" else ra)[m] = True
        out["ref_child_speaking"], out["ref_adult_speaking"] = rc, ra
        inputs.append(ref_path)

    out_dir = participant_output_dir(pid) / "roles"
    npz = check_writable(out_dir / f"{pid}_roles_{VERSION}.npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **out)
    coverage = {r: {"body": float(np.mean(~np.isnan(out[f"{r}_body_score"]))),
                    "face": float(np.mean(~np.isnan(out[f"{r}_face_score"]))),
                    "mouth": float(np.mean(~np.isnan(out[f"{r}_mouth_open"])))} for r in ROLES}
    by_id = {i["identity"]: i for i in info["identities"]}
    write_json(out_dir / f"{pid}_roles_{VERSION}.json", {
        "participant_id": pid, "version": VERSION, "camera": camera, "n_frames": N, "fps": info["fps"],
        "roles": {r: {"identity": i, **({k: by_id[i][k] for k in ("share", "d_audio", "d_ref") if k in by_id[i]}
                                         if i is not None else {})} for r, i in role_ident.items()},
        "audio_system": info["audio_system"], "coverage": coverage,
        "pixel_geometry": {"sample_aspect_ratio": "4:3", "x_scale_to_square_pixels": SAMPLE_ASPECT,
                           "note": "multiply x by 4/3 before angles or distances; head_pose needs no correction",
                           "interlaced": "top field first"},
        "fields": __doc__.split("Output:")[1].split("plus ")[0].strip().splitlines()[1:],
        "provenance": provenance(inputs, params={"person_min_score": PERSON_MIN_SCORE, "selection": "max score"}),
    })
    print(f"{pid}: {N} frames; " + "; ".join(
        f"{r} body {c['body']:.0%} face {c['face']:.0%} mouth {c['mouth']:.0%}" for r, c in coverage.items()),
        flush=True)
    return coverage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--camera", default="1440x1080")
    ap.add_argument("--skip-done", action="store_true", help="skip IDs whose roles json exists")
    args = ap.parse_args()
    for pid in select_ids(args.participant_id, args.all):
        if args.skip_done and (participant_output_dir(pid) / "roles" / f"{pid}_roles_{VERSION}.json").exists():
            continue
        try:
            export(pid, args.camera)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
