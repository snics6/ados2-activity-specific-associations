"""Low-level audio signals of the session audio, kept at fine time resolution for later feature design.

Streams (one npz per stream in gen3/work/<ID>/audio_primitives/):
  loudness   RMS level in dBFS of a centred 25 ms window, every 10 ms
               level_k = 20 log10( √( (1/L) Σ_n x[n]² ) + 1e-10 ),  n over the L = 400 samples around t_k
  spkemb     speaker embeddings (WeSpeaker ResNet34 of pyannote community-1, 256-d) of
             1.5 s windows every 0.25 s (window i spans [0.25 i, 0.25 i + 1.5) s)
  f0         fundamental frequency (voice pitch, F0) and voicing every 10 ms, two estimators:
               SwiftF0 0.3.0 (small CNN, noise-robust; native 16 ms frames, interpolated to 10 ms:
               confidence linearly, pitch linearly in log2 Hz); voiced if confidence >= 0.5
               Praat autocorrelation (parselmouth to_pitch_ac, floor 75 Hz, ceiling 800 Hz, 10 ms steps;
               the usual tool of the autism prosody literature); 0 = unvoiced
  sed        sound-event probabilities for the 447 AudioSet-Strong classes every 40 ms (PretrainedSED
             BEATs_strong_1, trained on frame-level labels): 10 s windows every 4 s, keeping the
             central 4 s of each; frame j covers [0.04 j, 0.04 j + 0.04) s
10 ms frames: frame k is centred at t_k = 0.01 k s on the session timeline (t = 0 at the
first frame of the 1440x1080 camera's video1). Every npz has `valid`, False where the session
audio is the silent padding of a short part audio (build_session_audio.py) rather than sound.
The signals are computed on the mixed audio (child + adults + room); who is speaking comes
from the role detector and is combined later.

Input:  gen3/media/<ID>/<ID>_session_16k.wav (+ .json placement)
Output: gen3/work/<ID>/audio_primitives/<ID>_<stream>.npz and <ID>_audio_primitives.json (provenance per stream)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MODELS_DIR, check_writable, participant_work_dir, select_ids, setup_runtime_env

setup_runtime_env()

import torch  # noqa: E402

from build_session_audio import session_audio_path  # noqa: E402
from gen3_common import provenance, sha256_file, write_json  # noqa: E402
from gen3_features import claim  # noqa: E402

SR = 16000
HOP_S, WIN_S = 0.01, 0.025              # 10 ms frames, 25 ms analysis window
SPK_WIN_S, SPK_HOP_S = 1.5, 0.25
SPK_PIPELINE = "pyannote/speaker-diarization-community-1"   # its embedding/ subfolder
SWIFT_FMIN, SWIFT_FMAX, SWIFT_VOICED = 60.0, 1200.0, 0.5
PRAAT_FLOOR, PRAAT_CEILING = 75.0, 800.0
SED_DIR = MODELS_DIR / "pretrained_sed"
SED_CHECKPOINT = "BEATs_strong_1"
SED_WIN, SED_HOP, SED_PRE = 160000, 64000, 48000   # 10 s windows, 4 s hop, 3 s of padding in front
SED_KEEP = (75, 175)                               # central 4 s = frames 75..174 (40 ms each) of a window
SED_FRAME_S = 0.04
SED_COMMIT = "1aa47e482f7e89904cba2338999345025d8b4e36"   # fschmid56/PretrainedSED, cloned 2026-10-22
STREAMS = ("loudness", "spkemb", "f0", "sed")


def out_dir(pid: str) -> Path:
    return participant_work_dir(pid) / "audio_primitives"


def stream_path(pid: str, stream: str) -> Path:
    return out_dir(pid) / f"{pid}_{stream}.npz"


def load_session(pid: str) -> tuple[np.ndarray, dict]:
    wav = session_audio_path(pid)
    with wave.open(str(wav)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    meta = json.loads(wav.with_suffix(".json").read_text())
    return x, meta


def sound_mask(meta: dict, n: int) -> np.ndarray:
    """Per-sample True where the session audio holds part audio (False in the silent padding)."""
    m = np.zeros(n, bool)
    for p in meta["parts"]:
        a = int(round(p["session_start"] * SR))
        b = a + p["audio_samples"] - p["cut_samples"]
        m[a:min(b, n)] = True
    return m


def frame_valid(mask: np.ndarray, centres_s: np.ndarray, half_s: float) -> np.ndarray:
    """True for frames whose window [t - half, t + half) lies entirely in sound."""
    bad = np.concatenate([[0], np.cumsum(~mask)])
    a = np.clip(np.round((centres_s - half_s) * SR).astype(np.int64), 0, len(mask))
    b = np.clip(np.round((centres_s + half_s) * SR).astype(np.int64), 0, len(mask))
    return (bad[b] - bad[a]) == 0


def n_frames_10ms(n_samples: int) -> int:
    return int(np.floor(n_samples / SR / HOP_S)) + 1


def stream_loudness(x: np.ndarray, mask: np.ndarray) -> tuple[dict, dict]:
    hop, half = int(HOP_S * SR), int(WIN_S * SR) // 2
    n = n_frames_10ms(len(x))
    xp = np.pad(x.astype(np.float64), (half, half))
    c = np.concatenate([[0.0], np.cumsum(xp * xp)])
    k = np.arange(n) * hop                       # centre sample of frame k in x; window [k - half, k + half) in x
    energy = (c[k + 2 * half] - c[k]) / (2 * half)
    level = 20 * np.log10(np.sqrt(energy) + 1e-10)
    centres = np.arange(n) * HOP_S
    arrays = {"level_dbfs": level.astype(np.float16), "valid": frame_valid(mask, centres, WIN_S / 2),
              "frame_center_s": np.array("0.01 * k")}
    return arrays, {"window_s": WIN_S, "hop_s": HOP_S}


class SpeakerEmbedder:
    def __init__(self, device: str):
        from pyannote.audio import Inference, Model
        snaps = MODELS_DIR / "huggingface" / f"models--{SPK_PIPELINE.replace('/', '--')}" / "snapshots"
        self.snapshot = next(snaps.iterdir())
        self.model = Model.from_pretrained(self.snapshot / "embedding")
        self.inference = Inference(self.model, window="sliding", duration=SPK_WIN_S, step=SPK_HOP_S,
                                   device=torch.device(device))

    def __call__(self, x: np.ndarray, mask: np.ndarray) -> tuple[dict, dict]:
        emb = self.inference({"waveform": torch.from_numpy(x)[None], "sample_rate": SR})
        sw = emb.sliding_window
        starts = sw.start + sw.step * np.arange(len(emb.data))
        centres = starts + SPK_WIN_S / 2
        arrays = {"embedding": emb.data.astype(np.float16), "window_start_s": starts.astype(np.float32),
                  "valid": frame_valid(mask, centres, SPK_WIN_S / 2)}
        return arrays, {"window_s": SPK_WIN_S, "hop_s": SPK_HOP_S, "model": f"{SPK_PIPELINE} (embedding/)",
                        "model_snapshot": self.snapshot.name, "dim": int(emb.data.shape[1])}


def stream_f0(x: np.ndarray, mask: np.ndarray) -> tuple[dict, dict]:
    import parselmouth
    from swift_f0 import SwiftF0
    n = n_frames_10ms(len(x))
    t10 = np.arange(n) * HOP_S
    r = SwiftF0(threads=4, spin=False).detect(x, SR, fmin=SWIFT_FMIN, fmax=SWIFT_FMAX)
    conf = np.interp(t10, r.timestamps, r.confidence)
    f0 = 2.0 ** np.interp(t10, r.timestamps, np.log2(np.maximum(r.pitch_hz, 1.0)))
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR)
    p = snd.to_pitch_ac(time_step=HOP_S, pitch_floor=PRAAT_FLOOR, pitch_ceiling=PRAAT_CEILING)
    pf = p.selected_array["frequency"]
    idx = np.clip(np.rint((t10 - p.xs()[0]) / HOP_S).astype(int), 0, len(pf) - 1)   # nearest Praat frame
    arrays = {"swift_f0_hz": f0.astype(np.float32), "swift_confidence": conf.astype(np.float16),
              "praat_f0_hz": pf[idx].astype(np.float32), "valid": frame_valid(mask, t10, WIN_S / 2),
              "frame_center_s": np.array("0.01 * k")}
    return arrays, {"hop_s": HOP_S, "swift_f0": {"version": "0.3.0", "fmin": SWIFT_FMIN, "fmax": SWIFT_FMAX,
                                                 "native_hop_s": 0.016, "voiced_threshold": SWIFT_VOICED},
                    "praat": {"parselmouth": parselmouth.__version__, "praat": parselmouth.PRAAT_VERSION,
                              "method": "to_pitch_ac", "pitch_floor": PRAAT_FLOOR,
                              "pitch_ceiling": PRAAT_CEILING, "time_step": HOP_S}}


class SoundEvents:
    """PretrainedSED (Schmid et al., ICASSP 2025) BEATs_strong_1; code: gen3/models/pretrained_sed/src."""

    def __init__(self, device: str, batch: int = 8):
        src = str(SED_DIR / "src")
        sys.path.insert(0, src)
        try:
            import models.prediction_wrapper as pw
            from data_util.audioset_classes import as_strong_train_classes
            from models.beats.BEATs_wrapper import BEATsWrapper
        finally:
            sys.path.remove(src)
        pw.RESOURCES_FOLDER = str(SED_DIR)          # checkpoint file SED_DIR/<name>.pt (never downloaded here)
        assert (SED_DIR / f"{SED_CHECKPOINT}.pt").exists(), f"missing {SED_DIR / SED_CHECKPOINT}.pt"
        self.model = pw.PredictionsWrapper(BEATsWrapper(), checkpoint=SED_CHECKPOINT).eval().to(device)
        self.classes = list(as_strong_train_classes)
        self.device, self.batch = device, batch

    @torch.inference_mode()
    def __call__(self, x: np.ndarray, mask: np.ndarray) -> tuple[dict, dict]:
        xt = torch.from_numpy(x)
        n = len(x)
        xp = torch.nn.functional.pad(xt, (SED_PRE, SED_WIN - SED_PRE))
        starts = list(range(0, n, SED_HOP))
        out = []
        for i in range(0, len(starts), self.batch):
            b = torch.stack([xp[s:s + SED_WIN] for s in starts[i:i + self.batch]]).to(self.device)
            strong, _ = self.model(self.model.mel_forward(b))          # (B, 447, 250) logits
            keep = torch.sigmoid(strong)[:, :, SED_KEEP[0]:SED_KEEP[1]]
            out.append(keep.permute(0, 2, 1).reshape(-1, len(self.classes)).half().cpu())
        n_frames = -(-n // int(SED_FRAME_S * SR))
        prob = torch.cat(out)[:n_frames].numpy()
        centres = (np.arange(n_frames) + 0.5) * SED_FRAME_S
        arrays = {"prob": prob, "classes": np.array(self.classes), "valid": frame_valid(mask, centres, SED_FRAME_S / 2),
                  "frame_start_s": np.array("0.04 * j")}
        return arrays, {"model": f"PretrainedSED {SED_CHECKPOINT}", "checkpoint_sha256": sha256_file(
            SED_DIR / f"{SED_CHECKPOINT}.pt"), "code_commit": SED_COMMIT, "frame_s": SED_FRAME_S,
            "window_s": SED_WIN / SR, "hop_s": SED_HOP / SR, "kept_frames": list(SED_KEEP)}


def run_id(pid: str, streams: list[str], extractors: dict, overwrite: bool) -> None:
    x, meta = load_session(pid)
    mask = sound_mask(meta, len(x))
    info_path = out_dir(pid) / f"{pid}_audio_primitives.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {"participant_id": pid, "streams": {}}
    for s in streams:
        path = check_writable(stream_path(pid, s))
        if path.exists() and not overwrite:
            continue
        t0 = time.time()
        arrays, params = extractors[s](x, mask)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        info["streams"][s] = {"file": path.name, "elapsed_s": round(time.time() - t0, 1), **params,
                              "provenance": provenance([session_audio_path(pid)], params=params,
                                                       packages=("torch", "torchaudio", "pyannote.audio",
                                                                 "swift-f0", "praat-parselmouth"))}
        write_json(info_path, info)
        print(f"{pid} {s}: {time.time() - t0:.1f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--streams", nargs="*", default=list(STREAMS), choices=STREAMS)
    ap.add_argument("--skip-done", action="store_true", help="skip streams whose npz exists")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    extractors = {"loudness": stream_loudness, "f0": stream_f0}
    if "spkemb" in args.streams:
        extractors["spkemb"] = SpeakerEmbedder(args.device)
    if "sed" in args.streams:
        extractors["sed"] = SoundEvents(args.device)
    for pid in select_ids(args.participant_id, args.all):
        if not session_audio_path(pid).exists():
            continue
        if args.skip_done and all(stream_path(pid, s).exists() for s in args.streams):
            continue
        lock = out_dir(pid) / ".lock"
        if not claim(lock):
            continue
        try:
            run_id(pid, args.streams, extractors, overwrite=not args.skip_done)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()
        finally:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
