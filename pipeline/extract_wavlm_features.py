"""WavLM Large hidden states of the session audio, for the speech-role detector.

Input:  gen3/media/<ID>/<ID>_session_16k.wav
Output: gen3/work/<ID>/<ID>_wavlm_large.npy   float16, shape (n_frames, n_layers, 1024)
        gen3/work/<ID>/<ID>_wavlm_large.json  frame timing, layers, provenance

Frames: 20 ms hop. Frame k covers samples [320k, 320k + 400) of the session audio,
so its centre is at t_k = 0.02 k + 0.0125 s on the session timeline;
n_frames = floor((N - 400) / 320) + 1 for N samples.
The audio is normalised once over the whole session (zero mean, unit variance) and
fed in 20 s windows with 2 s of context on each side; only the central 20 s of
frames of each window are kept.
"""

from __future__ import annotations

import argparse
import sys
import traceback
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MODELS_DIR, check_writable, participant_work_dir, select_ids, setup_runtime_env

setup_runtime_env()

import torch  # noqa: E402
from transformers import WavLMModel  # noqa: E402

from build_session_audio import session_audio_path  # noqa: E402
from gen3_common import provenance, write_json  # noqa: E402

MODEL_ID = "microsoft/wavlm-large"
LAYERS = (3, 6, 9, 12, 15, 18)       # transformer layers kept (hidden_states index)
HOP, WIN_FRAMES, CTX_FRAMES = 320, 1000, 100   # 20 ms frames, 20 s windows, 2 s context
RF = 400                             # receptive field of one frame in samples


def feature_path(pid: str) -> Path:
    return participant_work_dir(pid) / f"{pid}_wavlm_large.npy"


def model_revision() -> str | None:
    ref = MODELS_DIR / "huggingface" / f"models--{MODEL_ID.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def extract(model, pid: str, device: str) -> None:
    wav_path = session_audio_path(pid)
    with wave.open(str(wav_path), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    x = (x - x.mean()) / (x.std() + 1e-7)
    n = len(x)
    n_frames = (n - RF) // HOP + 1

    out_path = check_writable(feature_path(pid))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                      shape=(n_frames, len(LAYERS), 1024))
    t0 = time.time()
    for k0 in range(0, n_frames, WIN_FRAMES):
        k1 = min(k0 + WIN_FRAMES, n_frames)
        f0 = max(k0 - CTX_FRAMES, 0)                       # first frame computed
        a = f0 * HOP
        b = min((min(k1 + CTX_FRAMES, n_frames) - 1) * HOP + RF, n)
        seg = torch.from_numpy(x[a:b])[None].to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            hs = model(seg, output_hidden_states=True).hidden_states
        h = torch.stack([hs[i][0] for i in LAYERS], dim=1)  # (frames, layers, 1024)
        feats[k0:k1] = h[k0 - f0: k1 - f0].float().cpu().numpy().astype(np.float16)
    feats.flush()
    del feats

    write_json(out_path.with_suffix(".json"), {
        "participant_id": pid, "model": MODEL_ID, "model_revision": model_revision(),
        "layers": list(LAYERS), "n_frames": int(n_frames), "hop_s": HOP / 16000,
        "frame_center_s": "0.02 * k + 0.0125", "dtype": "float16",
        "normalisation": "whole-session zero mean / unit variance",
        "window_s": WIN_FRAMES * HOP / 16000, "context_s": CTX_FRAMES * HOP / 16000,
        "elapsed_s": round(time.time() - t0, 1),
        "provenance": provenance([wav_path], params={"layers": list(LAYERS), "win_frames": WIN_FRAMES,
                                                     "ctx_frames": CTX_FRAMES},
                                 packages=("torch", "transformers")),
    })
    print(f"{pid}: {n_frames} frames ({n / 16000:.0f} s audio) in {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-done", action="store_true", help="skip IDs whose features exist")
    args = ap.parse_args()
    model = WavLMModel.from_pretrained(MODEL_ID).to(args.device).eval()
    for pid in select_ids(args.participant_id, args.all):
        if args.skip_done and feature_path(pid).with_suffix(".json").exists():
            continue
        try:
            extract(model, pid, args.device)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
