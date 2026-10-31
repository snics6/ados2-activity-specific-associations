"""Shared helpers for gen3: provenance records, guarded JSON writes, media probing."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from gen3_paths import SCRIPTS_DIR, check_writable

HASH_LIMIT_BYTES = 64 * 1024 * 1024  # hash small inputs fully; record size/mtime for videos


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: str | Path) -> dict:
    p = Path(path)
    st = p.stat()
    rec = {
        "path": str(p),
        "size": st.st_size,
        "mtime": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(),
    }
    if st.st_size <= HASH_LIMIT_BYTES:
        rec["sha256"] = sha256_file(p)
    return rec


def ffmpeg_version() -> str:
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else ""


def provenance(inputs: list[str | Path], params: dict, packages: tuple[str, ...] = ()) -> dict:
    """Code, environment, input and parameter record stored in every gen3 output."""
    pkgs = {}
    for name in ("numpy", "scipy", *packages):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    return {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": sys.argv,
        "code_sha256": {p.name: sha256_file(p) for p in sorted(SCRIPTS_DIR.glob("*.py"))},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": pkgs,
        "ffmpeg": ffmpeg_version(),
        "inputs": [file_record(p) for p in inputs],
        "params": params,
    }


def write_json(path: str | Path, obj: dict) -> Path:
    p = check_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(p)
    return p


def write_text(path: str | Path, text: str) -> Path:
    p = check_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def probe_media(path: Path) -> dict:
    """Stream-level facts of one mp4 (video frames/fps/size, audio rate/duration)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,r_frame_rate,nb_frames,duration,start_time,sample_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info: dict = {"file": path.name}
    for s in json.loads(out)["streams"]:
        if s["codec_type"] == "video" and "video" not in info:
            num, den = (int(x) for x in s["r_frame_rate"].split("/"))
            n_frames = int(s["nb_frames"])
            info["video"] = {
                "width": s["width"], "height": s["height"],
                "fps": num / den, "fps_fraction": s["r_frame_rate"],
                "n_frames": n_frames, "duration": n_frames * den / num,
                "start_time": float(s.get("start_time", 0.0)),
            }
        elif s["codec_type"] == "audio" and "audio" not in info:
            info["audio"] = {
                "sample_rate": int(s["sample_rate"]),
                "duration": float(s["duration"]),
                "start_time": float(s.get("start_time", 0.0)),
            }
    return info


def session_parts(videos: list[Path], camera: str = "1440x1080") -> list[dict]:
    """Parts of one camera on the gen3 session timeline.

    t = 0 at the first frame of the camera's first video; each part starts at the
    sum of the video-stream durations (n_frames / fps) of the earlier parts.
    """
    parts, t = [], 0.0
    for v in videos:
        info = probe_media(v)
        if f"{info['video']['width']}x{info['video']['height']}" != camera:
            continue
        parts.append({"part": len(parts) + 1, "path": v, "file": v.name, "session_start": t,
                      "video": info["video"], "audio": info["audio"]})
        t += info["video"]["duration"]
    return parts


def load_audio_mono(path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode the audio stream of a media file to mono float32 in [-1, 1]."""
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(sample_rate), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
