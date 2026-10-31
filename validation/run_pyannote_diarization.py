"""Off-the-shelf speaker diarization (pyannote community-1) of the session audio.

Input:  gen3/media/<ID>/<ID>_session_16k.wav (build_session_audio.py)
Output: gen3/outputs/<ID>/diarization/<ID>_pyannote_community1.json
  speaker_diarization            turns with overlapping speech (speaker = SPEAKER_xx)
  exclusive_speaker_diarization  one speaker at a time
  speaker_embeddings             one vector per speaker, in speaker label order
Times are seconds on the gen3 session timeline.
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

from gen3_paths import MANUAL_TRANSCRIPT_DIR, MODELS_DIR, participant_output_dir, setup_runtime_env

setup_runtime_env()

import torch  # noqa: E402
from pyannote.audio import Pipeline  # noqa: E402

from build_session_audio import session_audio_path  # noqa: E402
from gen3_common import provenance, write_json  # noqa: E402

MODEL_ID = "pyannote/speaker-diarization-community-1"


def model_revision() -> str | None:
    ref = MODELS_DIR / "huggingface" / f"models--{MODEL_ID.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def run_tag(params: dict) -> str:
    """'' for the default run; e.g. '_min2' or '_n3' when speaker counts are constrained."""
    short = {"num_speakers": "n", "min_speakers": "min", "max_speakers": "max"}
    return "".join(f"_{short[k]}{v}" for k, v in params.items() if v is not None)


def output_path(pid: str, tag: str = "") -> Path:
    return participant_output_dir(pid) / "diarization" / f"{pid}_pyannote_community1{tag}.json"


def read_wav(path: Path) -> tuple[torch.Tensor, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return torch.from_numpy(x)[None, :], sr


def turns(annotation) -> list[dict]:
    return [{"start": round(seg.start, 3), "end": round(seg.end, 3), "speaker": spk}
            for seg, _, spk in annotation.itertracks(yield_label=True)]


def run(pipe, pid: str, params: dict) -> None:
    wav_path = session_audio_path(pid)
    waveform, sr = read_wav(wav_path)
    t0 = time.time()
    out = pipe({"waveform": waveform, "sample_rate": sr, "uri": pid},
               **{k: v for k, v in params.items() if v is not None})
    elapsed = time.time() - t0
    labels = out.speaker_diarization.labels()
    emb = out.speaker_embeddings
    result = {
        "participant_id": pid,
        "model": MODEL_ID, "model_revision": model_revision(),
        "speakers": labels,
        "speaker_seconds": {s: round(out.speaker_diarization.label_duration(s), 3) for s in labels},
        "speaker_diarization": turns(out.speaker_diarization),
        "exclusive_speaker_diarization": turns(out.exclusive_speaker_diarization),
        "speaker_embeddings": None if emb is None else {s: emb[i].tolist() for i, s in enumerate(labels)},
        "elapsed_s": round(elapsed, 1),
        "provenance": provenance([wav_path], params={"model": MODEL_ID, **params},
                                 packages=("torch", "pyannote.audio", "huggingface_hub")),
    }
    write_json(output_path(pid, run_tag(params)), result)
    print(f"{pid}: {len(labels)} speakers {result['speaker_seconds']} ({elapsed:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: all IDs with a manual transcript")
    ap.add_argument("--num-speakers", type=int)
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    pipe = Pipeline.from_pretrained(MODEL_ID)
    pipe.to(torch.device(args.device))
    params = {"num_speakers": args.num_speakers, "min_speakers": args.min_speakers,
              "max_speakers": args.max_speakers}
    for pid in args.participant_id or sorted(p.stem for p in MANUAL_TRANSCRIPT_DIR.glob("*.csv")):
        run(pipe, pid, params)


if __name__ == "__main__":
    main()
