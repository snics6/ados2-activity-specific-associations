"""Build one 16 kHz mono session audio per ID on the gen3 session timeline.

Part i's mp4 audio is placed at sample round(T_i * 16000), where T_i is the part's
session start (sum of earlier video durations). Audio running past the part's
video end is cut; the gap left by a short audio track (about 0.75 s at the end of
each 30-min part) stays silent (zeros).

Outputs (gen3/media/<ID>/):
  <ID>_session_16k.wav          16-bit PCM
  <ID>_session_16k.json         placement of each part + provenance
"""

from __future__ import annotations

import argparse
import sys
import traceback
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import load_audio_mono, provenance, session_parts, write_json
from gen3_paths import check_writable, input_videos, participant_media_dir, select_ids

SR = 16000


def session_audio_path(pid: str) -> Path:
    return participant_media_dir(pid) / f"{pid}_session_16k.wav"


def build(pid: str, camera: str) -> None:
    parts = session_parts(input_videos(pid), camera)
    total = parts[-1]["session_start"] + parts[-1]["video"]["duration"]
    out = np.zeros(int(round(total * SR)), np.float32)
    placement = []
    for p in parts:
        x = load_audio_mono(p["path"], SR)
        a = int(round(p["session_start"] * SR))
        b = int(round((p["session_start"] + p["video"]["duration"]) * SR))
        n = min(len(x), b - a)
        out[a: a + n] = x[:n]
        placement.append({
            "part": p["part"], "file": p["file"], "session_start": p["session_start"],
            "video_duration": p["video"]["duration"], "audio_samples": len(x),
            "cut_samples": max(len(x) - (b - a), 0), "silent_pad_samples": max((b - a) - len(x), 0),
        })

    wav = check_writable(session_audio_path(pid))
    wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(out * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    write_json(wav.with_suffix(".json"), {
        "participant_id": pid, "camera": camera, "sample_rate": SR,
        "duration": len(out) / SR, "parts": placement,
        "provenance": provenance([p["path"] for p in parts], params={"camera": camera, "sr": SR}),
    })
    print(f"{pid}: {len(out) / SR:.1f} s, " +
          ", ".join(f"part{q['part']} pad={q['silent_pad_samples'] / SR:.3f}s cut={q['cut_samples'] / SR:.3f}s"
                    for q in placement), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--camera", default="1440x1080")
    ap.add_argument("--skip-done", action="store_true", help="skip IDs whose session audio exists")
    args = ap.parse_args()
    for pid in select_ids(args.participant_id, args.all):
        if args.skip_done and session_audio_path(pid).with_suffix(".json").exists():
            continue
        try:
            build(pid, args.camera)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
