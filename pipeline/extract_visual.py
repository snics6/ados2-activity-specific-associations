"""Per-frame person pose and face analysis of the session camera (every frame, 29.97 fps).

For each part (1440x1080 camera, gen3 session timeline):
  persons: YOLO11x-pose boxes + 17 COCO keypoints (x, y, confidence)
  faces:   InsightFace buffalo_l (see gen3_visual.FaceModels)
YOLO runs in a worker thread while the face models process the same batch.
No tracking or identities here; those come from a later step.

Output: gen3/work/<ID>/visual/<ID>_part<i>_visual.npz
  frames: n_frames, fps, session_start (frame f is at session_start + f / fps)
  person_*: frame, box (x1,y1,x2,y2), score, kpts (17, 3)
  face_*:   frame, box, score, kps5 (5, 2), lmk68 (68, 3),
            pose (pitch, yaw, roll), gender (0 female / 1 male), age, embedding (512)
plus <ID>_visual.json (parts, timing, provenance).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import check_writable, input_videos, participant_work_dir, select_ids, setup_runtime_env

setup_runtime_env()

from ultralytics import YOLO  # noqa: E402

from gen3_common import provenance, session_parts, write_json  # noqa: E402
from gen3_visual import YOLO_POSE_WEIGHTS, FaceModels, FrameReader, setup_ultralytics  # noqa: E402

BATCH = 16
YOLO_IMGSZ, YOLO_CONF = 640, 0.25  # 640 = training size; 2.3x faster than 960, same detections
FACE_DET_SIZE, FACE_DET_THRESH = 640, 0.5


def visual_dir(pid: str) -> Path:
    return participant_work_dir(pid) / "visual"


def process_part(pid: str, part: dict, yolo, faces: FaceModels, max_frames: int | None) -> dict:
    v = part["video"]
    reader = FrameReader(part["path"], v["width"], v["height"], max_frames)
    P = {k: [] for k in ("frame", "box", "score", "kpts")}
    Fc = {k: [] for k in ("frame", "box", "score", "kps5")}
    Fa = {k: [] for k in ("lmk68", "pose", "gender", "age", "embedding")}
    n, t0 = 0, time.time()

    pool = ThreadPoolExecutor(max_workers=1)

    def flush(batch: list[np.ndarray], first: int) -> None:
        job = pool.submit(yolo.predict, batch, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, quantize=16, verbose=False)
        items = []
        for i, img in enumerate(batch):
            f = first + i
            bboxes, kpss = faces.detect(img)
            if len(bboxes):
                Fc["frame"].append(np.full(len(bboxes), f, np.int32))
                Fc["box"].append(bboxes[:, :4].astype(np.float32))
                Fc["score"].append(bboxes[:, 4].astype(np.float32))
                Fc["kps5"].append(kpss.astype(np.float32))
                items += [(img, b, k) for b, k in zip(bboxes, kpss)]
        for k, val in faces.analyze(items).items():
            Fa[k].append(val)
        for i, r in enumerate(job.result()):
            if len(r.boxes):
                P["frame"].append(np.full(len(r.boxes), first + i, np.int32))
                P["box"].append(r.boxes.xyxy.cpu().numpy().astype(np.float32))
                P["score"].append(r.boxes.conf.cpu().numpy().astype(np.float32))
                P["kpts"].append(r.keypoints.data.cpu().numpy().astype(np.float32))

    batch: list[np.ndarray] = []
    for frame in reader:
        batch.append(frame)
        if len(batch) == BATCH:
            flush(batch, n)
            n += len(batch)
            batch = []
            if n % (BATCH * 200) == 0:
                print(f"  {pid} part{part['part']}: {n} frames, {n / (time.time() - t0):.1f} fps", flush=True)
    if batch:
        flush(batch, n)
        n += len(batch)

    def cat(d: dict, k: str, shape: tuple) -> np.ndarray:
        return np.concatenate(d[k]) if d[k] else np.zeros((0, *shape), np.float32)

    out = {
        "n_frames": np.int64(n), "fps": np.float64(v["fps"]), "session_start": np.float64(part["session_start"]),
        "person_frame": cat(P, "frame", ()).astype(np.int32), "person_box": cat(P, "box", (4,)),
        "person_score": cat(P, "score", ()), "person_kpts": cat(P, "kpts", (17, 3)),
        "face_frame": cat(Fc, "frame", ()).astype(np.int32), "face_box": cat(Fc, "box", (4,)),
        "face_score": cat(Fc, "score", ()), "face_kps5": cat(Fc, "kps5", (5, 2)),
        "face_lmk68": cat(Fa, "lmk68", (68, 3)),
        "face_pose": cat(Fa, "pose", (3,)), "face_gender": cat(Fa, "gender", ()).astype(np.int8),
        "face_age": cat(Fa, "age", ()), "face_embedding": cat(Fa, "embedding", (512,)).astype(np.float16),
    }
    path = check_writable(visual_dir(pid) / f"{pid}_part{part['part']}_visual.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    elapsed = time.time() - t0
    print(f"{pid} part{part['part']}: {n} frames (expected {v['n_frames']}), "
          f"{len(out['person_frame'])} persons, {len(out['face_frame'])} faces, {n / elapsed:.1f} fps", flush=True)
    return {"part": part["part"], "file": part["file"], "session_start": part["session_start"],
            "fps": v["fps"], "n_frames_decoded": n, "n_frames_expected": v["n_frames"],
            "n_persons": len(out["person_frame"]), "n_faces": len(out["face_frame"]),
            "elapsed_s": round(elapsed, 1), "npz": str(path)}


def claim(pid: str) -> Path | None:
    """Lock file so that several worker processes split the IDs between them.

    Returns the lock path, or None if a live process already holds the ID. A lock
    left by a dead process is taken over.
    """
    lock = check_writable(visual_dir(pid) / ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                os.kill(int(lock.read_text() or 0), 0)
                return None
            except (ProcessLookupError, ValueError):
                lock.unlink(missing_ok=True)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--camera", default="1440x1080")
    ap.add_argument("--max-frames", type=int, help="pilot: only the first N frames of each part")
    ap.add_argument("--skip-done", action="store_true", help="skip IDs whose <ID>_visual.json exists")
    args = ap.parse_args()

    setup_ultralytics()
    yolo = YOLO(str(YOLO_POSE_WEIGHTS))
    faces = FaceModels(FACE_DET_SIZE, FACE_DET_THRESH)
    for pid in select_ids(args.participant_id, args.all):
        if args.skip_done and (visual_dir(pid) / f"{pid}_visual.json").exists():
            continue
        lock = claim(pid)
        if lock is None:
            continue
        try:
            run_id(pid, args, yolo, faces)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()
        finally:
            lock.unlink(missing_ok=True)


def run_id(pid: str, args, yolo, faces: FaceModels) -> None:
    parts = session_parts(input_videos(pid), args.camera)
    done = [process_part(pid, p, yolo, faces, args.max_frames) for p in parts]
    write_json(visual_dir(pid) / f"{pid}_visual.json", {
        "participant_id": pid, "camera": args.camera, "parts": done,
        "models": {"pose": YOLO_POSE_WEIGHTS.name, "face": "insightface buffalo_l"},
        "provenance": provenance([p["path"] for p in parts], packages=(
            "torch", "ultralytics", "insightface", "onnxruntime-gpu", "opencv-python"), params={
            "batch": BATCH, "yolo_imgsz": YOLO_IMGSZ, "yolo_conf": YOLO_CONF,
            "face_det_size": FACE_DET_SIZE, "face_det_thresh": FACE_DET_THRESH,
            "max_frames": args.max_frames}),
    })


if __name__ == "__main__":
    main()
