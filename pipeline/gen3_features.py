"""Shared helpers for the gen3 second-pass feature scripts (face behaviour, whole-body, audio primitives).

These scripts read the outputs of earlier steps and never modify them:
  gen3/work/<ID>/visual/<ID>_part<i>_visual.npz   per-frame person / face detections (extract_visual.py)
  gen3/media/<ID>/<ID>_session_16k.wav            session audio (build_session_audio.py)
An ID's visual npz files are complete only once <ID>_visual.json exists (it is written
after all parts); while extract_visual.py works on an ID, its .lock exists.

Call gen3_paths.setup_runtime_env() before importing model libraries.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

from gen3_paths import check_writable, participant_work_dir


def visual_dir(pid: str) -> Path:
    return participant_work_dir(pid) / "visual"


def visual_ready(pid: str) -> bool:
    """True once extract_visual.py has finished the ID (all part npz files written)."""
    return (visual_dir(pid) / f"{pid}_visual.json").exists()


def visual_parts(pid: str) -> list[dict]:
    """Parts of the ID as recorded by extract_visual.py (part, file, session_start, fps, npz, ...)."""
    meta = json.loads((visual_dir(pid) / f"{pid}_visual.json").read_text())
    return meta["parts"]


def claim(lock: Path) -> bool:
    """Lock file so that several worker processes split the IDs between them.

    Returns False if a live process already holds the lock. A lock left by a dead
    process is taken over (same scheme as extract_visual.claim).
    """
    lock = check_writable(lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                os.kill(int(lock.read_text() or 0), 0)
                return False
            except (ProcessLookupError, ValueError):
                lock.unlink(missing_ok=True)
    return False


class FrameReader:
    """Decode a video to BGR frames with ffmpeg in a background thread.

    Same as gen3_visual.FrameReader, plus an optional ffmpeg video filter (vf), e.g.
    "yadif=mode=send_frame:parity=auto:deint=all" to deinterlace without changing the
    frame count or timing (one output frame per input frame).
    """

    def __init__(self, path: Path, width: int, height: int, max_frames: int | None = None,
                 vf: str | None = None, threads: int = 8):
        self.size = width * height * 3
        self.shape = (height, width, 3)
        cmd = ["ffmpeg", "-v", "error", "-threads", str(threads), "-i", str(path)]
        if max_frames:
            cmd += ["-frames:v", str(max_frames)]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=self.size * 4)
        self.q: queue.Queue = queue.Queue(maxsize=64)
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


def rows_by_frame(frames: np.ndarray, n_frames: int) -> list[np.ndarray]:
    """For detections sorted by frame: row indices of each frame 0 .. n_frames - 1."""
    starts = np.searchsorted(frames, np.arange(n_frames + 1))
    return [np.arange(starts[f], starts[f + 1]) for f in range(n_frames)]


def gpu_memory_mb() -> tuple[int, int]:
    """(used, total) MiB of GPU 0 from nvidia-smi."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                          "-i", "0"], capture_output=True, text=True).stdout
    used, total = (int(x) for x in out.strip().split(","))
    return used, total
