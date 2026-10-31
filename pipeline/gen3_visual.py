"""Shared helpers for gen3 visual processing: frame reading, Ultralytics setup, batched face models.

Call gen3_paths.setup_runtime_env() before importing this module.
"""

from __future__ import annotations

import queue
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from gen3_paths import MODELS_DIR

ort.preload_dlls()  # CUDA / cuDNN from the pip nvidia-*-cu12 packages

from insightface.app import FaceAnalysis  # noqa: E402
from insightface.utils import face_align, transform  # noqa: E402

YOLO_POSE_WEIGHTS = MODELS_DIR / "ultralytics" / "yolo11x-pose.pt"
INSIGHTFACE_ROOT = MODELS_DIR / "insightface"
INSIGHTFACE_PACK = "buffalo_l"
REC_CHUNK = 64  # ArcFace batch (larger batches run out of GPU memory next to YOLO)


def setup_ultralytics() -> None:
    """Turn off Ultralytics analytics and keep its folders under gen3/models/ultralytics."""
    from ultralytics.utils import SETTINGS
    base = MODELS_DIR / "ultralytics"
    SETTINGS.update({"sync": False, "weights_dir": str(base / "weights"),
                     "runs_dir": str(base / "runs"), "datasets_dir": str(base / "datasets")})


class FrameReader:
    """Decode a video to BGR frames with ffmpeg in a background thread."""

    def __init__(self, path: Path, width: int, height: int, max_frames: int | None = None, threads: int = 8):
        self.size = width * height * 3
        self.shape = (height, width, 3)
        cmd = ["ffmpeg", "-v", "error", "-threads", str(threads), "-i", str(path)]
        if max_frames:
            cmd += ["-frames:v", str(max_frames)]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=self.size * 4)
        self.q: queue.Queue = queue.Queue(maxsize=96)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            buf = self.proc.stdout.read(self.size)
            if len(buf) < self.size:
                self.q.put(None)
                return
            self.q.put(np.frombuffer(buf, np.uint8).reshape(self.shape))

    def __iter__(self):
        while (frame := self.q.get()) is not None:
            yield frame
        self.proc.wait()


class FaceModels:
    """InsightFace buffalo_l: per-frame SCRFD detection, then batched per-face models.

    Per face: 5-point keypoints, 68-point 3D landmarks (iBUG order: mouth 48-67,
    inner lips 60-67), head pose (pitch, yaw, roll in degrees, from the 68 points),
    gender and age, and the 512-d ArcFace embedding (L2-normalised). The 106-point
    model is not used (its index layout caused the gen1/gen2 mouth-opening bug). Preprocessing copies the insightface
    model classes (landmark.py, attribute.py, arcface_onnx.py), batched over faces.
    """

    def __init__(self, det_size: int = 640, det_thresh: float = 0.5):
        self.app = FaceAnalysis(name=INSIGHTFACE_PACK, root=str(INSIGHTFACE_ROOT),
                                allowed_modules=["detection", "landmark_3d_68", "genderage", "recognition"],
                                providers=["CUDAExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(det_size, det_size), det_thresh=det_thresh)
        m = self.app.models
        self.det, self.rec = m["detection"], m["recognition"]
        self.lmk68, self.ga = m["landmark_3d_68"], m["genderage"]

    def detect(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bboxes, kpss = self.det.detect(img, max_num=0, metric="default")
        return bboxes, kpss

    @staticmethod
    def _crops(model, items: list[tuple[np.ndarray, np.ndarray]]):
        """Centre/scale crops (model input size) of each (img, bbox); returns blob and inverse transforms."""
        size = model.input_size[0]
        crops, inv = [], []
        for img, bbox in items:
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            center = ((bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2)
            aimg, M = face_align.transform(img, center, size, size / (max(w, h) * 1.5), 0)
            crops.append(aimg)
            inv.append(cv2.invertAffineTransform(M))
        blob = cv2.dnn.blobFromImages(crops, 1.0 / model.input_std, (size, size),
                                      (model.input_mean,) * 3, swapRB=True)
        return blob, inv

    def _landmarks(self, model, items) -> list[np.ndarray]:
        blob, inv = self._crops(model, items)
        pred = model.session.run(model.output_names, {model.input_name: blob})[0]
        half = model.input_size[0] // 2
        out = []
        for p, IM in zip(pred, inv):
            p = p.reshape((-1, 3)) if p.shape[0] >= 3000 else p.reshape((-1, 2))
            if model.lmk_num < p.shape[0]:
                p = p[-model.lmk_num:, :]
            p = p.copy()
            p[:, 0:2] = (p[:, 0:2] + 1) * half
            if p.shape[1] == 3:
                p[:, 2] *= half
            out.append(face_align.trans_points(p, IM))
        return out

    def analyze(self, items: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
        """items: (img, bbox[5], kps[5,2]) for every face of a batch of frames."""
        if not items:
            return {}
        boxes = [(img, b[:4]) for img, b, _ in items]
        l68 = self._landmarks(self.lmk68, boxes)
        pose = []
        for p in l68:
            P = transform.estimate_affine_matrix_3d23d(self.lmk68.mean_lmk, p)
            _, R, _ = transform.P2sRt(P)
            pose.append(transform.matrix2angle(R))
        blob, _ = self._crops(self.ga, boxes)
        ga = self.ga.session.run(self.ga.output_names, {self.ga.input_name: blob})[0]
        aligned = [face_align.norm_crop(img, landmark=k, image_size=self.rec.input_size[0]) for img, _, k in items]
        emb = np.concatenate([self.rec.get_feat(aligned[i: i + REC_CHUNK])
                              for i in range(0, len(aligned), REC_CHUNK)])
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        return {
            "lmk68": np.stack(l68).astype(np.float32),
            "pose": np.asarray(pose, np.float32),
            "gender": np.argmax(ga[:, :2], axis=1).astype(np.int8),
            "age": (ga[:, 2] * 100).astype(np.float32),
            "embedding": emb.astype(np.float16),
        }
