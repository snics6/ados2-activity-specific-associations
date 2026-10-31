"""Run the pipeline's two detectors on one image (a synthetic frame for a figure): YOLO11x-pose (persons, 17 body
keypoints) and InsightFace buffalo_l (faces, 68 3-D landmarks, head pose, 512-d embedding), with the settings of
extract_visual.py (input 640, confidence 0.25 for persons; det_size 640, threshold 0.5 for faces). Used to draw the
stages of the separation figure on a synthetic image instead of a real frame (2026-10-26).

Usage (repo root, GPU):
  gen3/venv/bin/python gen3/scripts/detect_on_image.py --image <png> [--out <json>]
Output: JSON next to the image (<stem>_detections.json) with persons[] (box, score, kpts 17x3) and faces[] (box, score,
kps5, lmk68 68x3, pose [pitch, yaw, roll], embedding 512), coordinates in the image's own pixels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import setup_runtime_env  # noqa: E402

setup_runtime_env()
from gen3_visual import YOLO_POSE_WEIGHTS, FaceModels, setup_ultralytics  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--person-conf", type=float, default=0.25)
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO

    img = cv2.imread(str(a.image))
    H, W = img.shape[:2]
    setup_ultralytics()
    yolo = YOLO(str(YOLO_POSE_WEIGHTS))
    r = yolo.predict(img, imgsz=640, conf=a.person_conf, verbose=False)[0]
    persons = []
    if r.boxes is not None and len(r.boxes):
        xyxy = r.boxes.xyxy.cpu().numpy(); conf = r.boxes.conf.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((len(conf), 17, 3))
        for b, c, k in zip(xyxy, conf, kp):
            persons.append(dict(box=[float(v) for v in b], score=float(c), kpts=np.asarray(k, float).round(2).tolist()))
    faces = FaceModels(640, 0.5)
    bboxes, kpss = faces.detect(img)
    out_faces = []
    if len(bboxes):
        res = faces.analyze([(img, b, k) for b, k in zip(bboxes, kpss)])
        for i, (b, k) in enumerate(zip(bboxes, kpss)):
            out_faces.append(dict(box=[float(v) for v in b[:4]], score=float(b[4]), kps5=np.asarray(k, float).round(2).tolist(),
                                  lmk68=res["lmk68"][i].astype(float).round(2).tolist(), pose=res["pose"][i].astype(float).round(2).tolist(),
                                  embedding=res["embedding"][i].astype(float).round(5).tolist()))
    out = a.out or a.image.with_name(a.image.stem + "_detections.json")
    out.write_text(json.dumps(dict(image=str(a.image), width=W, height=H, persons=persons, faces=out_faces,
                                   models=dict(pose=YOLO_POSE_WEIGHTS.name, face="insightface buffalo_l"), person_conf=a.person_conf), indent=1))
    print("persons", len(persons), "faces", len(out_faces), "->", out)
    for p in persons:
        print("  person score %.2f box %s" % (p["score"], [round(v) for v in p["box"]]))
    for f in out_faces:
        print("  face score %.2f box %s pose %s" % (f["score"], [round(v) for v in f["box"]], f["pose"]))


if __name__ == "__main__":
    main()
