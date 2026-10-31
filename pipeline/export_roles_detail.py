"""Per-frame child / examiner series of the second visual pass (whole-body keypoints, face behaviour).

Companion of export_roles.py: the same frame grid and, for each role and frame, the same detection
(the person detection and the face of that identity with the highest score, export_roles.best_per_frame),
so row n of this file and row n of <ID>_roles_<VERSION>.npz describe the same person and face. The script
checks this by comparing the selected boxes with the roles file. Frames where the role is not seen are NaN.

Coordinates stay on the stored 1440x1080 grid (sample aspect ratio 4:3): multiply x by 4/3 before any
angle or distance. The second pass itself deinterlaced and un-squeezed each crop before the networks.

Inputs:  gen3/work/<ID>/visual/<ID>_part<i>_visual.npz, <ID>_identity_<VERSION>.npz,
         gen3/outputs/<ID>/visual/<ID>_identities_<VERSION>.json, gen3/outputs/<ID>/roles/<ID>_roles_<VERSION>.npz,
         gen3/work/<ID>/wholebody/<ID>_part<i>_wholebody.npz, gen3/work/<ID>/face_behavior/<ID>_part<i>_face_behavior.npz
Output:  gen3/outputs/<ID>/roles_detail/<ID>_roles_detail_<VERSION>.npz  (N = frames of the session)
  t                         (N,)             session time [s], identical to the roles file
  <role>_wb_kpts            (N, 133, 2)      RTMW COCO-WholeBody x, y: 0-16 body, 17-22 feet, 23-90 face,
                                             91-111 left hand, 112-132 right hand (the person's own left / right)
  <role>_wb_score           (N, 133)         keypoint score (min of the SimCC x / y maxima)
  <role>_au                 (N, 20)          py-feat AU probabilities (names in the json)
  <role>_emotion            (N, 7)           py-feat expression probabilities (names in the json)
  <role>_valence, _arousal  (N,)             py-feat, in [-1, 1]
  <role>_blendshapes        (N, 52)          ARKit blendshape coefficients in [0, 1] (names in the json)
  <role>_pf_gaze            (N, 2)           py-feat gaze yaw, pitch [rad]
  <role>_pf_pose            (N, 6)           py-feat head pose yaw, pitch, roll, tx, ty, tz
  <role>_gat_gaze           (N, 3)           GaT unit gaze vector, Gaze360 camera coordinates
                                             (+x image left, +y up, +z away; into the camera = (0, 0, -1))
plus <ID>_roles_detail_<VERSION>.json (names, coverage, provenance).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_roles import ROLES, best_per_frame  # noqa: E402
from gen3_common import provenance, session_parts, write_json  # noqa: E402
from gen3_paths import check_writable, input_videos, participant_output_dir, participant_work_dir, select_ids  # noqa: E402
from identify_persons import VERSION  # noqa: E402

WHOLEBODY = {"wb_kpts": ("kpts", (133, 2), np.float32), "wb_score": ("score", (133,), np.float16)}
FACE = {"au": (20,), "emotion": (7,), "valence": (), "arousal": (), "blendshapes": (52,),
        "pf_gaze": (2,), "pf_pose": (6,), "gat_gaze": (3,)}


def blendshape_names() -> list[str]:
    """MediaPipe blendshape order of the py-feat network (vendor/pyfeat_mt/_consts.py, loaded without torch)."""
    import importlib.util
    path = Path(__file__).resolve().parent / "vendor" / "pyfeat_mt" / "_consts.py"
    spec = importlib.util.spec_from_file_location("pyfeat_mt_consts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.MP_BLENDSHAPE_NAMES)


def export(pid: str, camera: str) -> dict:
    parts = session_parts(input_videos(pid), camera)
    wdir = participant_work_dir(pid)
    vdir = wdir / "visual"
    idn = np.load(vdir / f"{pid}_identity_{VERSION}.npz")
    info_path = participant_output_dir(pid) / "visual" / f"{pid}_identities_{VERSION}.json"
    info = json.loads(info_path.read_text())
    role_ident = {"child": info["child_identity"], "examiner": info["examiner_identity"]}
    roles_path = participant_output_dir(pid) / "roles" / f"{pid}_roles_{VERSION}.npz"
    roles = np.load(roles_path)
    wb_meta = json.loads((wdir / "wholebody" / f"{pid}_wholebody.json").read_text())
    fb_meta = json.loads((wdir / "face_behavior" / f"{pid}_face_behavior.json").read_text())

    N = len(roles["t"])
    out = {"t": roles["t"]}
    for r in ROLES:
        for k, (_, shape, dtype) in WHOLEBODY.items():
            out[f"{r}_{k}"] = np.full((N, *shape), np.nan, dtype)
        for k, shape in FACE.items():
            out[f"{r}_{k}"] = np.full((N, *shape), np.nan, np.float16)
    check = {r: {"body_box": np.full((N, 4), np.nan, np.float32), "face_box": np.full((N, 4), np.nan, np.float32)}
             for r in ROLES}

    inputs = [vdir / f"{pid}_identity_{VERSION}.npz", info_path, roles_path]
    o = 0
    for p in parts:
        i = p["part"]
        vis_path = vdir / f"{pid}_part{i}_visual.npz"
        wb_path = wdir / "wholebody" / f"{pid}_part{i}_wholebody.npz"
        fb_path = wdir / "face_behavior" / f"{pid}_part{i}_face_behavior.npz"
        d, wb, fb = np.load(vis_path), np.load(wb_path), np.load(fb_path)
        if len(wb["computed"]) != len(d["person_frame"]) or len(fb["computed"]) != len(d["face_frame"]):
            raise ValueError(f"part {i}: second-pass rows do not match the visual npz")
        pident = idn[f"part{i}_person_identity"]
        fident = idn[f"part{i}_face_identity"]
        for r, ident in role_ident.items():
            if ident is None:
                continue
            b = best_per_frame(d["person_frame"], d["person_score"], np.flatnonzero(pident == ident))
            rows = o + d["person_frame"][b]
            for k, (src, _, _) in WHOLEBODY.items():
                out[f"{r}_{k}"][rows] = wb[src][b]
            check[r]["body_box"][rows] = d["person_box"][b]
            f = best_per_frame(d["face_frame"], d["face_score"], np.flatnonzero(fident == ident))
            rows = o + d["face_frame"][f]
            for k in FACE:
                out[f"{r}_{k}"][rows] = fb[k][f]
            check[r]["face_box"][rows] = d["face_box"][f]
        o += int(d["n_frames"])
        inputs += [vis_path, wb_path, fb_path]
    if o != N:
        raise ValueError(f"{o} frames in the parts, {N} in the roles file")
    for r in ROLES:
        for k in ("body_box", "face_box"):
            if not np.array_equal(check[r][k], roles[f"{r}_{k}"], equal_nan=True):
                raise ValueError(f"{r} {k}: selected detections differ from {roles_path.name}")

    out_dir = participant_output_dir(pid) / "roles_detail"
    npz = check_writable(out_dir / f"{pid}_roles_detail_{VERSION}.npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **out)
    coverage = {r: {"wholebody": float(np.mean(~np.isnan(out[f"{r}_wb_score"][:, 0]))),
                    "face": float(np.mean(~np.isnan(out[f"{r}_au"][:, 0])))} for r in ROLES}
    pf = fb_meta["provenance"]["params"]["pyfeat"]
    write_json(out_dir / f"{pid}_roles_detail_{VERSION}.json", {
        "participant_id": pid, "version": VERSION, "camera": camera, "n_frames": N,
        "roles": role_ident, "coverage": coverage, "same_detections_as": roles_path.name,
        "names": {"au": pf["au_names"], "emotion": pf["emotion_names"],
                  "blendshapes": blendshape_names()},
        "pixel_geometry": {"sample_aspect_ratio": "4:3", "x_scale_to_square_pixels": 4 / 3,
                           "note": "multiply x by 4/3 before angles or distances"},
        "second_pass_params": {"wholebody": wb_meta["provenance"]["params"],
                               "face_behavior": fb_meta["provenance"]["params"]},
        "fields": __doc__.split("Output:")[1].split("plus ")[0].strip().splitlines()[1:],
        "provenance": provenance(inputs, params={"selection": "max score, as export_roles.py"}),
    })
    print(f"{pid}: {N} frames; " + "; ".join(
        f"{r} wholebody {c['wholebody']:.0%} face {c['face']:.0%}" for r, c in coverage.items()), flush=True)
    return coverage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--camera", default="1440x1080")
    ap.add_argument("--skip-done", action="store_true", help="skip IDs whose roles_detail json exists")
    args = ap.parse_args()
    for pid in select_ids(args.participant_id, args.all):
        if args.skip_done and (participant_output_dir(pid) / "roles_detail"
                               / f"{pid}_roles_detail_{VERSION}.json").exists():
            continue
        try:
            export(pid, args.camera)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
