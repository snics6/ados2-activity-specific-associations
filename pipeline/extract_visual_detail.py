"""Second visual pass: whole-body keypoints with hands, and face behaviour, for every detection of extract_visual.py.

Reads the person / face detections of gen3/work/<ID>/visual/<ID>_part<i>_visual.npz (only for IDs
whose <ID>_visual.json exists) and decodes the same video again, with two corrections that the
first pass does not make:
  - deinterlacing: the camera is interlaced (top field first); moving hands show combing.
    ffmpeg yadif=mode=send_frame keeps one frame per input frame (29.97 fps, same frame indices).
  - pixel aspect: the video has sample aspect ratio 4:3 (stored 1440x1080, shown as 1920x1080).
    Each crop is warped from the stored frame with the horizontal stretch x_d = (4/3) x folded into
    the affine transform, so the models see undistorted people. Coordinates are stored on the
    stored 1440x1080 grid (same as the visual npz); multiply x by 4/3 before computing angles or distances.

Tasks (--tasks; each writes its own files, rows aligned with the visual npz rows):
  wholebody  RTMW-l distilled from RTMW-x (mmpose rtmw-dw-x-l, cocktail14, 384x288 input), 133 COCO-WholeBody
             keypoints: 0-16 body, 17-22 feet, 23-90 face, 91-111 left hand, 112-132 right hand.
             Top-down on the person boxes of the first pass:
               box (display coords) -> centre c, size (w, h) x 1.25 -> widen or heighten to the input
               aspect 288 / 384 -> affine crop -> RGB, (pixel - mean) / std -> network -> SimCC vectors
               (2 bins per input pixel): x_in = argmax(simcc_x) / 2, y_in = argmax(simcc_y) / 2,
               score = min(max simcc_x, max simcc_y) -> inverse crop transform -> stored grid.
             gen3/work/<ID>/wholebody/<ID>_part<i>_wholebody.npz   kpts (n, 133, 2) float32, score (n, 133) float16
  face       py-feat multitask (AU, expression, blendshapes) + GaT gaze on the face rows (see FaceBehaviour)
             gen3/work/<ID>/face_behavior/<ID>_part<i>_face_behavior.npz
Each task also writes <ID>_<task>.json (parts, timing, provenance).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MODELS_DIR, check_writable, input_videos, participant_work_dir, select_ids, setup_runtime_env

setup_runtime_env()

import cv2  # noqa: E402
import onnxruntime as ort  # noqa: E402

ort.preload_dlls()  # CUDA / cuDNN from the pip nvidia-*-cu12 packages

from gen3_common import provenance, sha256_file, write_json  # noqa: E402
from gen3_features import FrameReader, claim, visual_parts, visual_ready  # noqa: E402
from gen3_onnx import fuse_simcc_model  # noqa: E402

SAR = 4.0 / 3.0                                   # sample aspect ratio of the 1440x1080 camera
WIDTH, HEIGHT = 1440, 1080
DEINTERLACE = "yadif=mode=send_frame:parity=auto:deint=all"
TASK_DIRS = {"wholebody": "wholebody", "face": "face_behavior"}


def task_dir(pid: str, task: str) -> Path:
    return participant_work_dir(pid) / TASK_DIRS[task]


def task_done(pid: str, task: str) -> bool:
    return (task_dir(pid, task) / f"{pid}_{TASK_DIRS[task]}.json").exists()


def pending_ids(tasks: list[str], all_ids: bool) -> list[str]:
    """IDs whose visual analysis is finished, with a task output missing and no live worker on them."""
    out = []
    for pid in select_ids(None, all_ids):
        if not visual_ready(pid) or all(task_done(pid, t) for t in tasks):
            continue
        lock = participant_work_dir(pid) / ".lock_visual_detail"
        if lock.exists():
            try:
                os.kill(int(lock.read_text() or 0), 0)
                continue
            except (ProcessLookupError, ValueError):
                pass
        out.append(pid)
    return out


def ort_session(path: Path, mem_limit_gb: float) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    cuda = {"device_id": 0, "gpu_mem_limit": int(mem_limit_gb * 1e9), "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC"}
    return ort.InferenceSession(str(path), so, providers=[("CUDAExecutionProvider", cuda)])


def box_transform(box: np.ndarray, out_w: int, out_h: int, pad: float) -> np.ndarray:
    """Affine map stored-frame pixels -> crop pixels for one box (x1, y1, x2, y2 on the stored grid).

    In display coordinates (x_d = SAR x) the box is padded by `pad` and widened or heightened to the
    crop aspect out_w / out_h; that region is mapped onto [0, out_w) x [0, out_h):
      u = (x_d - cx) out_w / w + out_w / 2 = (out_w / w) SAR x + out_w / 2 - (out_w / w) cx
      v = (y   - cy) out_h / h + out_h / 2
    """
    x1, y1, x2, y2 = box[:4].astype(np.float64)
    cx, cy = SAR * (x1 + x2) / 2, (y1 + y2) / 2
    w, h = SAR * (x2 - x1) * pad, (y2 - y1) * pad
    aspect = out_w / out_h
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    sx, sy = out_w / w, out_h / h
    return np.array([[sx * SAR, 0.0, out_w / 2 - sx * cx],
                     [0.0, sy, out_h / 2 - sy * cy]], np.float32)


class WholeBody:
    """RTMW top-down whole-body keypoints on the person rows of the visual npz."""
    name, rows_key = "wholebody", "person"
    DIR = MODELS_DIR / "rtmw" / "x384"
    URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
           "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip")
    W, H, PAD, SPLIT = 288, 384, 1.25, 2.0
    MEAN = np.array([123.675, 116.28, 103.53], np.float32)   # RGB
    STD = np.array([58.395, 57.12, 57.375], np.float32)
    N_KPT = 133
    BATCH = 64

    def __init__(self, fp16: bool, mem_limit_gb: float):
        onnx32 = self.DIR / "end2end.onnx"
        if not onnx32.exists():
            sys.exit(f"missing {onnx32}: download and unzip {self.URL} into {self.DIR}")
        # uint8 BGR crops in; BGR -> RGB, normalisation, argmax / max over the SimCC bins run on the GPU
        self.path = self.DIR / f"end2end_{'fp16' if fp16 else 'fp32'}_fused.onnx"
        if not self.path.exists():
            fuse_simcc_model(onnx32, check_writable(self.path), self.MEAN, self.STD, fp16=fp16)
        self.session = ort_session(self.path, mem_limit_gb)
        self.params = {"model": self.URL, "onnx": self.path.name, "onnx_sha256": sha256_file(self.path),
                       "source_onnx_sha256": sha256_file(onnx32), "fp16": fp16, "batch": self.BATCH,
                       "input_wh": [self.W, self.H], "box_padding": self.PAD, "simcc_split": self.SPLIT}

    def rows_input(self, d: dict) -> tuple[np.ndarray, np.ndarray]:
        return d["person_frame"], d["person_box"]

    def alloc(self, n: int) -> dict:
        return {"kpts": np.full((n, self.N_KPT, 2), np.nan, np.float32),
                "score": np.zeros((n, self.N_KPT), np.float16)}

    def crop(self, frame: np.ndarray, box: np.ndarray, extra) -> tuple[np.ndarray, np.ndarray]:
        M = box_transform(box, self.W, self.H, self.PAD)
        return cv2.warpAffine(frame, M, (self.W, self.H), flags=cv2.INTER_LINEAR), M

    def run(self, crops: list[np.ndarray], Ms: list[np.ndarray]) -> dict:
        """crops: n <= BATCH crops (H, W, 3) uint8 BGR. The network always gets exactly BATCH crops
        (zero-padded): onnxruntime re-plans for every new input shape, which made varying
        batch sizes about 60x slower."""
        crops = np.stack(crops)
        n = len(crops)
        if n < self.BATCH:
            crops = np.concatenate([crops, np.zeros((self.BATCH - n, *crops.shape[1:]), np.uint8)])
        ax, mx, ay, my = self.session.run(None, {"image": crops})
        u, v = ax[:n] / self.SPLIT, ay[:n] / self.SPLIT
        kpts = np.empty((n, self.N_KPT, 2), np.float32)
        for i, M in enumerate(Ms):
            IM = cv2.invertAffineTransform(M)          # crop -> stored grid (the SAR is inside M)
            kpts[i, :, 0] = IM[0, 0] * u[i] + IM[0, 1] * v[i] + IM[0, 2]
            kpts[i, :, 1] = IM[1, 0] * u[i] + IM[1, 1] * v[i] + IM[1, 2]
        return {"kpts": kpts, "score": np.minimum(mx[:n], my[:n]).astype(np.float16)}


class FaceBehaviour:
    """Facial action units / expression (py-feat multitask) and 3D gaze direction (GaT) on the face rows.

    py-feat 2.1.5 multitask network (ConvNeXt-V2-T, weights py-feat/face_multitask_v2
    face_multitask_v28.safetensors; code vendored in gen3/scripts/vendor/pyfeat_mt):
      chip = square of side 1.2 max(w_d, h) around the face box centre (display coords),
      256x256, reflected at the frame border -> network (resize to 224, ImageNet normalisation, bf16 autocast)
      -> au (20 AU probabilities), emotion (7 softmax), valence / arousal ([-1, 1]),
         blendshapes (52 ARKit coefficients in [0, 1], e.g. mouthSmileLeft/Right ~ AU12 intensity),
         gaze (yaw, pitch rad) and pose of the network's own heads.
    GaT (Vuillecard & Odobez, CVPR 2025; checkpoint gat_stwsge_gaze360_gf, Omnivore Swin3D-T trunk),
    image mode (one frame), on a head crop: head box = square of side 1.5 max(w_d, h) around the face
    box centre moved up by 0.15 h (heuristic: we have no head detector); GaT's own reshaping then keeps
    a square of 0.9 x that side whose top is 0.1 side below the head box top -> 224x224 -> unit vector g
    in Gaze360 camera coordinates (+x image left, +y up, +z away from the camera; looking into the camera
    = (0, 0, -1)):  yaw = atan2(g_x, -g_z) (+ = towards image left), pitch = asin(g_y) (+ = up).
    """
    name = "face"
    BATCH = 64
    CHIP, CHIP_EXPAND = 256, 1.2
    HEAD_K, HEAD_UP, GAT_SIZE = 1.5, 0.15, 224
    PYFEAT_REPO, PYFEAT_REV = "py-feat/face_multitask_v2", "d710b6f48edfed379ba422953ee2f123e250e698"
    PYFEAT_FILE = "face_multitask_v28.safetensors"
    GAT_CKPT = MODELS_DIR / "gaze" / "gat_stwsge_gaze360_gf.ckpt"
    GAT_SHA256 = "a3712eadc4fe2ee87e4d6f34e10e9c917492ae575be3ce7503dd26ff40af107a"
    OMNIVORE = MODELS_DIR / "gaze" / "src" / "omnivore"     # facebookresearch/omnivore @ 1d55abdc
    OMNIVORE_COMMIT = "1d55abdc8dfc7bd5cbf69316841ab804d0acf1ca"

    def __init__(self, device: str = "cuda:0"):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from huggingface_hub import hf_hub_download
        sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
        from pyfeat_mt.inference import MultitaskModel
        self.torch, self.F, self.device = torch, F, torch.device(device)
        wpath = hf_hub_download(self.PYFEAT_REPO, self.PYFEAT_FILE, revision=self.PYFEAT_REV)
        self.mt = MultitaskModel(device=device, weights_path=wpath, amp=True, compile=False)

        class GaT(nn.Module):   # CC BY-NC 4.0, not MIT: re-implemented from idiap/gaze3d src/models/gat_model.py @ f2c13de
            def __init__(self, trunk):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.encoder = trunk
                self.decoder = nn.ModuleDict({"gaze": nn.Module()})
                self.decoder["gaze"].layers = nn.ModuleList([nn.Linear(trunk.num_features, 3)])

            def forward(self, x):                        # x: B,1,3,224,224 (image mode)
                x = x.permute(0, 2, 1, 3, 4).repeat(1, 1, 2, 1, 1)     # B,3,2,H,W as in the original
                x = self.encoder.encoder(x, ["stage3"])[0]
                x = x.mean([-2, -1]).transpose(1, 2)    # B,T,768
                return F.normalize(self.decoder["gaze"].layers[0](x), dim=-1)

        assert sha256_file(self.GAT_CKPT) == self.GAT_SHA256, f"unexpected {self.GAT_CKPT}"
        trunk = torch.hub.load(str(self.OMNIVORE), "omnivore_swinT", source="local", pretrained=False).trunk
        self.gat = GaT(trunk).eval().to(self.device)
        self.gat.load_state_dict(torch.load(self.GAT_CKPT, map_location="cpu", weights_only=True)["state_dict"],
                                 strict=True)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.params = {"pyfeat": {"repo": self.PYFEAT_REPO, "revision": self.PYFEAT_REV, "file": self.PYFEAT_FILE,
                                  "sha256": sha256_file(Path(wpath)), "chip": self.CHIP, "expand": self.CHIP_EXPAND,
                                  "amp": "bf16", "au_names": list(self.mt.au_names),
                                  "emotion_names": list(self.mt.emotion_names)},
                       "gat": {"checkpoint": self.GAT_CKPT.name, "sha256": self.GAT_SHA256,
                               "omnivore_commit": self.OMNIVORE_COMMIT, "head_k": self.HEAD_K,
                               "head_up": self.HEAD_UP, "input": self.GAT_SIZE, "mode": "image (T=1)"}}

    def rows_input(self, d: dict) -> tuple[np.ndarray, np.ndarray]:
        return d["face_frame"], d["face_box"]

    def alloc(self, n: int) -> dict:
        f16 = lambda *shape: np.full((n, *shape), np.nan, np.float16)   # noqa: E731
        return {"au": f16(20), "emotion": f16(7), "valence": f16(), "arousal": f16(), "blendshapes": f16(52),
                "pf_gaze": f16(2), "pf_pose": f16(6), "gat_gaze": f16(3)}

    def crop(self, frame: np.ndarray, box: np.ndarray, extra) -> tuple[tuple, None]:
        x1, y1, x2, y2 = box[:4].astype(np.float64)
        w_d, h = SAR * (x2 - x1), y2 - y1
        cx, cy = SAR * (x1 + x2) / 2, (y1 + y2) / 2
        # py-feat chip: square side 1.2 max(w, h) centred on the box (display coords)
        side = max(w_d, h) * self.CHIP_EXPAND
        sc = self.CHIP / side
        M = np.array([[sc * SAR, 0, -sc * (cx - side / 2)], [0, sc, -sc * (cy - side / 2)]], np.float32)
        chip = cv2.warpAffine(frame, M, (self.CHIP, self.CHIP), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT101)
        # GaT head crop: head box (side k max(w, h), centre moved up) -> GaT's square reshaping
        hs = self.HEAD_K * max(w_d, h)
        hcy = cy - self.HEAD_UP * h
        s = 0.9 * hs
        xmin, ymin = cx - s / 2, (hcy - hs / 2) + 0.1 * s
        g = self.GAT_SIZE / s
        Mh = np.array([[g * SAR, 0, -g * xmin], [0, g, -g * ymin]], np.float32)
        head = cv2.warpAffine(frame, Mh, (self.GAT_SIZE, self.GAT_SIZE), borderValue=0,
                              flags=cv2.INTER_AREA if g < 1 else cv2.INTER_LINEAR)
        return (chip, head), None

    def run(self, crops: list[tuple], Ms: list) -> dict:
        torch = self.torch
        with torch.inference_mode():
            chips = torch.from_numpy(np.stack([c[0] for c in crops])).to(self.device)
            chips = chips[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255)        # BGR -> RGB, [0, 1]
            o = self.mt(chips)
            heads = torch.from_numpy(np.stack([c[1] for c in crops])).to(self.device)
            heads = heads[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255)
            g = self.gat(((heads - self.mean) / self.std)[:, None])[:, 0].float().cpu().numpy()
        h = lambda a: np.asarray(a, np.float32).astype(np.float16)   # noqa: E731
        return {"au": h(o.au), "emotion": h(o.emotion), "valence": h(o.valence), "arousal": h(o.arousal),
                "blendshapes": h(o.blendshapes), "pf_gaze": h(o.gaze), "pf_pose": h(o.pose), "gat_gaze": h(g)}


def process_part(pid: str, part: dict, video: Path, tasks: list, args) -> dict:
    d = dict(np.load(part["npz"]))
    n_frames = int(d["n_frames"])
    state = {}
    for t in tasks:
        frames, boxes = t.rows_input(d)
        state[t.name] = {"starts": np.searchsorted(frames, np.arange(n_frames + 1)), "boxes": boxes,
                         "out": t.alloc(len(frames)), "crops": [], "Ms": [], "rows": []}
    reader = FrameReader(video, WIDTH, HEIGHT, args.max_frames, vf=None if args.no_deinterlace else DEINTERLACE)
    t0, n = time.time(), 0

    def flush(t, final: bool = False) -> None:
        """Run full batches of t.BATCH crops (and, at the end, the zero-padded remainder)."""
        s = state[t.name]
        while len(s["rows"]) >= t.BATCH or (final and s["rows"]):
            k = min(t.BATCH, len(s["rows"]))
            res = t.run(s["crops"][:k], s["Ms"][:k])
            rows = np.asarray(s["rows"][:k])
            for key, val in res.items():
                s["out"][key][rows] = val
            del s["crops"][:k], s["Ms"][:k], s["rows"][:k]

    for f, frame in enumerate(reader):
        if f >= n_frames:
            break
        for t in tasks:
            s = state[t.name]
            for r in range(s["starts"][f], s["starts"][f + 1]):
                c, M = t.crop(frame, s["boxes"][r], (d, r))
                s["crops"].append(c), s["Ms"].append(M), s["rows"].append(r)
            flush(t)
        n = f + 1
        if n % 3000 == 0:
            print(f"  {pid} part{part['part']}: {n} frames, {n / (time.time() - t0):.1f} fps", flush=True)
    for t in tasks:
        flush(t, final=True)
    elapsed = time.time() - t0
    info = {}
    for t in tasks:
        out = state[t.name]["out"]
        sfx = "_pilot" if args.max_frames else ""
        path = check_writable(task_dir(pid, t.name) / f"{pid}_part{part['part']}_{TASK_DIRS[t.name]}{sfx}.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        first = next(iter(out.values()))
        computed = ~np.isnan(first.reshape(len(first), -1)[:, 0]) if len(first) else np.zeros(0, bool)
        np.savez(path, computed=computed, **out)
        info[t.name] = {"part": part["part"], "file": part["file"], "session_start": part["session_start"],
                        "fps": part["fps"], "n_frames_decoded": n, "n_frames_visual": n_frames,
                        "n_rows": len(computed), "n_rows_computed": int(computed.sum()),
                        "elapsed_s": round(elapsed, 1), "npz": str(path),
                        "visual_npz": part["npz"], "visual_npz_sha256": sha256_file(Path(part["npz"]))}
    print(f"{pid} part{part['part']}: {n} frames (visual {n_frames}), "
          + ", ".join(f"{k} {v['n_rows_computed']}/{v['n_rows']}" for k, v in info.items())
          + f", {n / elapsed:.1f} fps", flush=True)
    return info


def run_id(pid: str, tasks: list, args) -> None:
    videos = {p.name: p for p in input_videos(pid)}
    parts = visual_parts(pid)
    infos = [process_part(pid, p, videos[p["file"]], tasks, args) for p in parts]
    for t in tasks:
        sfx = "_pilot" if args.max_frames else ""   # pilots never count as done
        write_json(task_dir(pid, t.name) / f"{pid}_{TASK_DIRS[t.name]}{sfx}.json", {
            "participant_id": pid, "task": t.name, "parts": [i[t.name] for i in infos],
            "coordinates": "stored 1440x1080 pixel grid of the visual npz; display x = (4/3) x (sample aspect 4:3)",
            "provenance": provenance([videos[p["file"]] for p in parts] + [Path(p["npz"]) for p in parts],
                                     packages=("onnxruntime-gpu", "opencv-python", "torch", "timm", "safetensors"),
                                     params={**t.params, "deinterlace": None if args.no_deinterlace else DEINTERLACE,
                                             "sample_aspect_ratio": "4:3", "max_frames": args.max_frames}),
        })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs (those whose visual analysis is finished)")
    ap.add_argument("--tasks", nargs="*", default=["wholebody"], choices=list(TASK_DIRS))
    ap.add_argument("--skip-done", action="store_true", help="skip tasks whose <ID>_<task>.json exists")
    ap.add_argument("--max-frames", type=int, help="pilot: only the first N frames of each part (files get _pilot)")
    ap.add_argument("--no-deinterlace", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="use FP32 networks (default: FP16 copies)")
    ap.add_argument("--gpu-mem-gb", type=float, default=2.5, help="onnxruntime arena limit per network")
    ap.add_argument("--count-pending", action="store_true", help="print the number of IDs a worker could take, exit")
    args = ap.parse_args()
    if args.count_pending:
        print(len(pending_ids(args.tasks, args.all)))
        return

    makers = {"wholebody": lambda: WholeBody(not args.fp32, args.gpu_mem_gb), "face": FaceBehaviour}
    models = {}
    for pid in select_ids(args.participant_id, args.all):
        if not visual_ready(pid):
            continue
        todo = [t for t in args.tasks if not (args.skip_done and task_done(pid, t))]
        if not todo:
            continue
        lock = participant_work_dir(pid) / ".lock_visual_detail"
        if not claim(lock):
            continue
        try:
            tasks = [models.setdefault(t, makers[t]()) for t in todo]
            run_id(pid, tasks, args)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()
        finally:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
