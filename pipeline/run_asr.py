"""ASR of the session audio with Hugging Face Whisper models, for comparing models and ways of cutting the audio.

Models (--model):
  large-v3     openai/whisper-large-v3 @ 06f233fe06e710322aca913c1bc4249a0d71fce1
  kotoba-v2.0  kotoba-tech/kotoba-whisper-v2.0 @ 7eb575277d18909a4af8a24e3ae8cce2e99794ae
               (large-v3 distilled to 2 decoder layers on Japanese ReazonSpeech)
  <dir>        a local fine-tuned model directory (with --name for the output name)
Ways of cutting the audio (--segments):
  fixed30   the whole session audio in consecutive windows of MAX_LEN s (no speech detection; silences stay in)
  detector  speech regions of the audio role detector: speech where max(p_child, p_adult) >= 0.5
            (wavlm_role_v1 for the 15 labelled IDs, which never saw the ID; wavlm_role_v1_ens15 otherwise)
  oracle    the manual utterances of all speakers (labelled IDs only): an upper bound for cutting
  detector30 / oracle30  the same regions packed into windows of at most MAX_LEN s (a window takes the next
            region while it still ends within MAX_LEN s of the window start; the audio between the regions
            stays in), so that Whisper hears its usual context of up to 30 s but not the long silences
  For detector and oracle, regions closer than BRIDGE s are joined, each region is widened by PAD s
  (at most half the gap to its neighbour), and regions longer than MAX_LEN s are split at the
  lowest-probability frame (detector) or the widest gap between utterances (oracle). Each region is
  decoded on its own (Whisper input is 30 s, zero-padded).
Decoding (--decode):
  safe   (default) language ja, task transcribe, no prompt, float16, with the usual Whisper safeguards: start
         greedy (temperature 0) and decode again at temperature 0.2, 0.4, ... 1.0 while the output repeats
         itself (compression ratio of the token bytes > 1.35, the transformers equivalent of 2.4 on text) or
         is unlikely (mean log-probability < -1.0); output nothing when the no-speech probability > 0.6 and
         the mean log-probability < -1.0. Region texts that are only a known Whisper hallucination
         (HALLUCINATIONS: YouTube closing phrases, never said in the 15 manual transcripts) are dropped.
  plain  greedy only, nothing dropped (the name gets "_plain").
Word times: detector / oracle regions are short and never span a reference pause of 1 s or more, so the
characters of a region are spread evenly over it. The 28 s windows (detector30, oracle30, fixed30) get token
times from dynamic time warping of the cross-attention of the model's alignment heads (gen3_whisper_timing.py,
after openai-whisper). Tokens are grouped until they decode to whole characters (one Japanese character can
span several byte-level tokens).
(transformers' own long-form decoding with return_token_timestamps is not used: it kept the attention maps of
every 30 s window in memory and one 70-minute session grew to 53 GB of RAM, 2026-10-23.)

Output: gen3/outputs/<ID>/asr/<ID>_<name>.json, name = <model>_<segments> unless --name is given:
  segments [{start, end, text}] and words [{start, end, word}] on the session timeline, the regions
  that were decoded, and provenance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MEDIA_DIR, participant_output_dir, reference_dir, select_ids, setup_runtime_env  # noqa: E402

setup_runtime_env()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from gen3_common import provenance, sha256_file, write_json  # noqa: E402
from gen3_whisper_timing import token_times  # noqa: E402

MODELS = {"large-v3": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
          "kotoba-v2.0": ("kotoba-tech/kotoba-whisper-v2.0", "7eb575277d18909a4af8a24e3ae8cce2e99794ae")}
SR = 16000
BRIDGE, PAD, MAX_LEN = 0.3, 0.2, 28.0   # s
SPEECH_THRESHOLD = 0.5
SAFE = {"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), "compression_ratio_threshold": 1.35,
        "logprob_threshold": -1.0, "no_speech_threshold": 0.6}
HALLUCINATIONS = {"ありがとうございました", "ご視聴ありがとうございました"}


def hallucination(text: str) -> bool:
    return "".join(ch for ch in text if ch.isalnum()) in HALLUCINATIONS


def load_audio(pid: str) -> np.ndarray:
    with wave.open(str(MEDIA_DIR / pid / f"{pid}_session_16k.wav")) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def role_prob_path(pid: str) -> Path:
    d = participant_output_dir(pid) / "diarization"
    p = d / f"{pid}_wavlm_role_v1_prob.npz"
    return p if p.exists() else d / f"{pid}_wavlm_role_v1_ens15_prob.npz"


def finish_regions(regions: list[list[float]], total: float, split) -> list[tuple[float, float]]:
    """Join regions closer than BRIDGE, pad by PAD (at most half the gap), split regions over MAX_LEN."""
    joined = []
    for a, b in sorted(regions):
        if joined and a - joined[-1][1] < BRIDGE:
            joined[-1][1] = max(joined[-1][1], b)
        else:
            joined.append([a, b])
    out = []
    for k, (a, b) in enumerate(joined):
        lo = 0.0 if k == 0 else (joined[k - 1][1] + a) / 2
        hi = total if k == len(joined) - 1 else (b + joined[k + 1][0]) / 2
        out += split(max(a - PAD, lo), min(b + PAD, hi))
    return out


def detector_regions(pid: str, total: float) -> tuple[list[tuple[float, float]], Path]:
    path = role_prob_path(pid)
    p = np.load(path)["prob"].astype(np.float32).max(axis=1)
    tk = 0.02 * np.arange(len(p)) + 0.0125
    on = p >= SPEECH_THRESHOLD
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    regions = [[tk[s] - 0.01, tk[e - 1] + 0.01] for s, e in zip(edges[::2], edges[1::2])]

    def split(a: float, b: float) -> list[tuple[float, float]]:
        if b - a <= MAX_LEN:
            return [(a, b)]
        inner = np.flatnonzero((tk > a + 1.0) & (tk < b - 1.0))
        cut = tk[inner[np.argmin(p[inner])]]
        return split(a, cut) + split(cut, b)
    return finish_regions(regions, total, split), path


def oracle_regions(pid: str, total: float) -> tuple[list[tuple[float, float]], Path]:
    path = reference_dir(pid) / f"{pid}_manual_labels_v1.json"
    utts = sorted((u["start"], u["end"]) for u in json.loads(path.read_text())["utterances"])

    def split(a: float, b: float) -> list[tuple[float, float]]:
        if b - a <= MAX_LEN:
            return [(a, b)]
        inside = [(s, e) for s, e in utts if a < s and e < b]
        best, cut, reach = -1.0, None, a   # widest gap between utterances, away from the ends
        for s, e in inside:
            if s - reach > best and s - a > 1.0 and b - s > 1.0:
                best, cut = s - reach, (reach + s) / 2
            reach = max(reach, e)
        if cut is None:
            cut = (a + b) / 2
        return split(a, cut) + split(cut, b)
    return finish_regions([list(u) for u in utts], total, split), path


def pack(regions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Pack consecutive regions into windows that end within MAX_LEN s of their start."""
    windows = []
    for a, b in regions:
        if windows and b - windows[-1][0] <= MAX_LEN:
            windows[-1][1] = b
        else:
            windows.append([a, b])
    return [tuple(w) for w in windows]


class Recogniser:
    def __init__(self, model: str, device: str, batch: int, decode: str = "safe"):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        repo, rev = MODELS.get(model, (model, None))
        self.proc = WhisperProcessor.from_pretrained(repo, revision=rev)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            repo, revision=rev, dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
        self.device, self.batch = device, batch
        self.gen = {"language": "ja", "task": "transcribe", **(SAFE if decode == "safe" else {})}
        self.drop = decode == "safe"
        tok = self.proc.tokenizer
        self.first_special = tok.eos_token_id   # <|endoftext|>; every id from here on is a special or timestamp token
        weights = (Path(repo) if Path(repo).is_dir() else Path(self._snapshot(repo, rev))) / "model.safetensors"
        self.info = {"model": model, "repo": repo, "revision": rev, "weights_sha256": sha256_file(weights),
                     "decoding": {"mode": decode, **self.gen, "num_beams": 1, "prompt": None, "dtype": "float16",
                                  "dropped_phrases": sorted(HALLUCINATIONS) if self.drop else []}}

    @staticmethod
    def _snapshot(repo: str, rev: str) -> str:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo, revision=rev, allow_patterns=["*.json", "model.safetensors"])

    def words_from_spans(self, tokens: list[int], spans: list[tuple[float, float]], offset: float) -> list[dict]:
        """Group text tokens until they decode to whole characters; time = first token start, last token end."""
        out, acc, t0 = [], [], None
        for t, (x0, x1) in zip(tokens, spans):
            if t >= self.first_special:
                continue
            if not acc:
                t0 = x0
            acc.append(t)
            text = self.proc.tokenizer.decode(acc)
            if "\ufffd" not in text:   # a character split over byte-level tokens decodes to U+FFFD until complete
                out.append({"start": round(offset + t0, 3), "end": round(offset + max(x1, t0), 3), "word": text})
                acc = []
        return out

    def prefix(self) -> list[int]:
        g = self.model.generation_config
        return [g.decoder_start_token_id, g.lang_to_id["<|ja|>"], g.task_to_id["transcribe"], g.no_timestamps_token_id]

    def windows(self, audio: np.ndarray, windows: list[tuple[float, float]]) -> tuple[list[dict], list[dict]]:
        """Decode each window, then time its tokens by DTW of the alignment heads' cross-attention."""
        prefix = self.prefix()
        segs, words = [None] * len(windows), [None] * len(windows)
        for b in range(0, len(windows), self.batch):
            idx = list(range(b, min(b + self.batch, len(windows))))
            clips = [audio[int(windows[k][0] * SR):int(windows[k][1] * SR)] for k in idx]
            feats = self.proc(clips, sampling_rate=SR, return_tensors="pt").input_features.to(self.device, torch.float16)
            with torch.inference_mode():
                out = self.model.generate(feats, **self.gen)
                texts = [[int(t) for t in out[row].tolist() if 0 <= t < self.first_special] for row in range(len(idx))]
                for row, toks in enumerate(texts):
                    if self.drop and hallucination(self.proc.tokenizer.decode(toks)):
                        texts[row] = []
                enc = self.model.model.encoder(feats).last_hidden_state
                self.model.set_attn_implementation("eager")    # the decoder must return its attention maps
                try:
                    spans = token_times(self.model, enc, [prefix + t + [self.first_special] for t in texts],
                                        len(prefix), [len(c) / SR for c in clips])
                finally:
                    self.model.set_attn_implementation("sdpa")
            for row, k in enumerate(idx):
                w = self.words_from_spans(texts[row], spans[row], windows[k][0])
                words[k] = w
                segs[k] = {"start": round(windows[k][0], 3), "end": round(windows[k][1], 3),
                           "text": "".join(x["word"] for x in w)}
        return segs, [x for w in words for x in w]

    def regions(self, audio: np.ndarray, regions: list[tuple[float, float]]) -> tuple[list[dict], list[dict]]:
        order = sorted(range(len(regions)), key=lambda k: regions[k][1] - regions[k][0])
        segs, words = [None] * len(regions), [None] * len(regions)
        for b in range(0, len(order), self.batch):
            idx = order[b:b + self.batch]
            clips = [audio[int(regions[k][0] * SR):int(regions[k][1] * SR)] for k in idx]
            feats = self.proc(clips, sampling_rate=SR, return_tensors="pt").input_features
            with torch.inference_mode():
                out = self.model.generate(feats.to(self.device, torch.float16), **self.gen)
            for row, k in enumerate(idx):
                a, b = regions[k]
                text = self.proc.tokenizer.decode([int(t) for t in out[row].tolist() if 0 <= t < self.first_special])
                if self.drop and hallucination(text):
                    text = ""
                step = (b - a) / max(len(text), 1)
                words[k] = [{"start": round(a + i * step, 3), "end": round(a + (i + 1) * step, 3), "word": ch}
                            for i, ch in enumerate(text)]
                segs[k] = {"start": round(a, 3), "end": round(b, 3), "text": text}
        return segs, [x for w in words for x in w]


def run(pid: str, rec: Recogniser, mode: str, name: str) -> None:
    t0 = time.time()
    audio = load_audio(pid)
    total = len(audio) / SR
    inputs = [MEDIA_DIR / pid / f"{pid}_session_16k.wav"]
    if mode == "fixed30":
        regions = [(a, min(a + MAX_LEN, total)) for a in np.arange(0.0, total, MAX_LEN)]
        segs, words = rec.windows(audio, regions)
    else:
        regions, src = (detector_regions if mode.startswith("detector") else oracle_regions)(pid, total)
        inputs.append(src)
        if mode.endswith("30"):
            regions = pack(regions)
            segs, words = rec.windows(audio, regions)
        else:
            segs, words = rec.regions(audio, regions)
    elapsed = time.time() - t0
    write_json(participant_output_dir(pid) / "asr" / f"{pid}_{name}.json", {
        "participant_id": pid, "system": name, "segmentation": mode, "audio_s": total,
        "regions": [[round(a, 3), round(b, 3)] for a, b in regions], "segments": segs, "words": words,
        "elapsed_s": round(elapsed, 1),
        "word_times": "characters spread evenly over the region" if mode in ("detector", "oracle")
        else "token times by DTW of cross-attention",
        "provenance": provenance(inputs, params={**rec.info, "segments": mode, "bridge_s": BRIDGE, "pad_s": PAD,
                                                 "max_len_s": MAX_LEN, "speech_threshold": SPEECH_THRESHOLD},
                                 packages=("torch", "transformers"))})
    speech = sum(b - a for a, b in regions)
    print(f"{pid} {name}: {len(regions)} regions ({speech / 60:.1f} min), {len(words)} words, "
          f"{elapsed:.0f} s ({total / elapsed:.0f}x real time)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--model", default="large-v3", help="large-v3, kotoba-v2.0 or a model directory")
    ap.add_argument("--name", help="output name (default <model>_<segments>)")
    ap.add_argument("--segments", nargs="+", default=["detector"], choices=["fixed30", "detector", "oracle", "detector30", "oracle30"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--decode", default="safe", choices=["safe", "plain"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    rec = Recogniser(args.model, args.device, args.batch, args.decode)
    for mode in args.segments:
        name = (args.name or f"{Path(args.model).name}_{mode}") + ("_plain" if args.decode == "plain" else "")
        for pid in select_ids(args.participant_id, args.all):
            if args.skip_done and (participant_output_dir(pid) / "asr" / f"{pid}_{name}.json").exists():
                continue
            try:
                run(pid, rec, mode, name)
            except Exception:  # keep going with the other IDs; the traceback is in the log
                print(f"{pid} {name}: FAILED", flush=True)
                traceback.print_exc()


if __name__ == "__main__":
    main()
