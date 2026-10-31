"""Fine-tune Whisper on the 15 labelled IDs with LoRA, by ID-level cross-validation, and transcribe the held-out IDs.

Folds: the 15 labelled IDs in ID order are cut into FOLDS groups of 3. For fold k, its 3 IDs are the test IDs
(never seen in training); the first ID after them (in ID order, wrapping round) is the validation ID, which
only chooses the epoch; the other 11 IDs are the training IDs. Every ID is thus transcribed once, by the
model of the fold where it was held out.

Training examples: the manual utterances (all speakers) of an ID are packed into windows (consecutive
utterances while the window ends within L s of its start; L = 28, 20 and 12 s give three different packings
of the same audio, as augmentation). Audio = the session audio of the window; target = the utterance texts in
order of start time, with the manual tags resolved as in evaluate_asr.normalise but keeping punctuation:
bare (?) (L) (S) (C) (U) removed, (? x) / (L x) / ... -> x. Decoder target: <|startoftranscript|><|ja|>
<|transcribe|><|notimestamps|> text <|endoftext|>; cross-entropy on every target token after the first.

LoRA (low-rank adaptation): every linear layer W (d_out x d_in) of the attention (q, k, v, out) and the
feed-forward block (fc1, fc2) of all encoder and decoder layers keeps its weights frozen and gets a trained
low-rank update:
    y = W x + (alpha / r) B A x        A: r x d_in (random init), B: d_out x r (zeros at the start)
so the model starts exactly as the original. Only A and B are trained (AdamW, linear warm-up then linear
decay, bf16 autocast, gradient checkpointing). After training, B A is merged into W for decoding.

Decoding of the test IDs: run_asr.py (same decoding, packed detector windows "detector30" and, for comparison,
"oracle30"), output name <model>-lora-<tag>_<segments>.
Outputs: gen3/models/trained/asr_lora/<tag>/fold<k>.pt (LoRA weights) + fold<k>.json (IDs, losses per epoch,
chosen epoch, provenance); gen3/outputs/<ID>/asr/<ID>_<model>-lora-<tag>_<segments>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MODELS_DIR, labelled_ids, reference_dir, setup_runtime_env  # noqa: E402

setup_runtime_env()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import run_asr  # noqa: E402
from gen3_common import provenance, sha256_file, write_json  # noqa: E402

FOLDS = 5
PACKINGS = (28.0, 20.0, 12.0)
TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
TAG_BARE = re.compile(r"\((?:\?|L|S|C|U)\)")
TAG_OPEN = re.compile(r"\((?:\?|L|S|C|U)\s+")


def target_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = TAG_OPEN.sub("(", TAG_BARE.sub("", t))
    return t.replace("(", "").replace(")", "").replace(" ", "")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale


def add_lora(model: nn.Module, r: int, alpha: float, dropout: float) -> list[str]:
    names = []
    for name, mod in list(model.named_modules()):
        for child, sub in list(mod.named_children()):
            if child in TARGETS and isinstance(sub, nn.Linear):
                setattr(mod, child, LoRALinear(sub, r, alpha, dropout))
                names.append(f"{name}.{child}")
    return names


def lora_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


@torch.no_grad()
def merge_lora(model: nn.Module, state: dict, alpha_over_r: float) -> int:
    """W <- W + (alpha / r) B A for every adapted layer of a plain (un-wrapped) model."""
    mods = dict(model.named_modules())
    n = 0
    for key in state:
        if not key.endswith(".A"):
            continue
        name = key[:-2]
        W = mods[name].weight
        delta = (state[name + ".B"].float() @ state[key].float()) * alpha_over_r
        W.copy_((W.float() + delta.to(W.device)).to(W.dtype))
        n += 1
    return n


def windows_of(pid: str, max_len: float) -> list[tuple[float, float, str]]:
    utts = sorted(json.loads((reference_dir(pid) / f"{pid}_manual_labels_v1.json").read_text())["utterances"],
                  key=lambda u: u["start"])
    out = []
    for u in utts:
        if out and u["end"] - out[-1][0] <= max_len:
            out[-1][1] = max(out[-1][1], u["end"])
            out[-1][2] += target_text(u["text"])
        else:
            out.append([u["start"], u["end"], target_text(u["text"])])
    return [(a - 0.2, b + 0.2, t) for a, b, t in out if t]


def examples(proc, pids: list[str], packings) -> list[tuple[np.ndarray, list[int]]]:
    prefix = "<|startoftranscript|><|ja|><|transcribe|><|notimestamps|>"
    out = []
    for pid in pids:
        audio = run_asr.load_audio(pid)
        for L in packings:
            for a, b, text in windows_of(pid, L):
                clip = audio[max(0, int(a * run_asr.SR)):int(b * run_asr.SR)]
                feats = proc.feature_extractor(clip, sampling_rate=run_asr.SR, return_tensors="np").input_features[0]
                ids = proc.tokenizer(prefix + text + "<|endoftext|>", add_special_tokens=False).input_ids
                out.append((feats.astype(np.float16), ids[:448]))
    return out


def batches(data, batch: int, shuffle: bool, device: str, pad_id: int):
    order = list(range(len(data)))
    if shuffle:
        random.shuffle(order)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        feats = torch.from_numpy(np.stack([data[k][0] for k in idx])).to(device)
        T = max(len(data[k][1]) for k in idx)
        ids = torch.full((len(idx), T), pad_id, dtype=torch.long)
        for row, k in enumerate(idx):
            ids[row, :len(data[k][1])] = torch.tensor(data[k][1])
        dec_in, labels = ids[:, :-1].clone(), ids[:, 1:].clone()
        for row, k in enumerate(idx):
            labels[row, len(data[k][1]) - 1:] = -100      # no loss on padding
        yield feats, dec_in.to(device), labels.to(device)


def loss_of(model, feats, dec_in, labels) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_features=feats.to(torch.bfloat16), decoder_input_ids=dec_in).logits
    return nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                       ignore_index=-100)


def train_fold(k: int, args, ids: list[str]) -> dict:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    test = ids[3 * k:3 * k + 3]
    val = ids[(3 * k + 3) % len(ids)]
    train = [p for p in ids if p not in test and p != val]
    repo, rev = run_asr.MODELS[args.model]
    proc = WhisperProcessor.from_pretrained(repo, revision=rev)
    model = WhisperForConditionalGeneration.from_pretrained(repo, revision=rev, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to(args.device)
    model.config.apply_spec_augment, model.config.mask_time_prob = True, 0.05
    for p in model.parameters():
        p.requires_grad_(False)
    adapted = add_lora(model, args.rank, args.alpha, args.dropout)
    model.to(args.device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for n, p in model.named_parameters() if n.endswith((".A", ".B"))]
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    t0 = time.time()
    tr = examples(proc, train, PACKINGS)
    va = examples(proc, [val], PACKINGS[:1])
    print(f"fold {k}: test {test}, val {val}, {len(tr)} training windows, {len(va)} validation windows, "
          f"{sum(p.numel() for p in params) / 1e6:.1f} M trained parameters ({time.time() - t0:.0f} s to prepare)",
          flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    warm = min(100, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    pad_id = proc.tokenizer.eos_token_id
    history, best = [], (float("inf"), None, -1)
    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for feats, dec_in, labels in batches(tr, args.batch, True, args.device, pad_id):
            loss = loss_of(model, feats, dec_in, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tl, n = tl + loss.item(), n + 1
        model.eval()
        with torch.no_grad():
            vl = [loss_of(model, *b).item() for b in batches(va, args.batch, False, args.device, pad_id)]
        history.append({"epoch": epoch, "train_loss": tl / n, "val_loss": float(np.mean(vl)),
                        "elapsed_s": round(time.time() - t0)})
        print(f"fold {k} epoch {epoch}: train {tl / n:.3f}, val {np.mean(vl):.3f} ({time.time() - t0:.0f} s)", flush=True)
        if np.mean(vl) < best[0]:
            best = (float(np.mean(vl)), lora_state(model), epoch)
    out_dir = MODELS_DIR / "trained" / "asr_lora" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fold{k}.pt"
    torch.save(best[1], path)
    info = {"fold": k, "test_ids": test, "val_id": val, "train_ids": train, "history": history, "chosen_epoch": best[2],
            "adapted_layers": len(adapted), "weights": str(path), "weights_sha256": sha256_file(path),
            "provenance": provenance([reference_dir(p) / f"{p}_manual_labels_v1.json" for p in ids], params={
                "model": args.model, "repo": repo, "revision": rev, "rank": args.rank, "alpha": args.alpha,
                "dropout": args.dropout, "targets": TARGETS, "lr": args.lr, "batch": args.batch,
                "epochs": args.epochs, "warmup_steps": warm, "packings_s": PACKINGS, "spec_augment_mask_time_prob": 0.05,
                "seed": args.seed}, packages=("torch", "transformers"))}
    write_json(out_dir / f"fold{k}.json", info)
    del model, opt
    torch.cuda.empty_cache()
    return info


def decode_fold(info: dict, args) -> None:
    rec = run_asr.Recogniser(args.model, args.device, 8)
    state = torch.load(info["weights"])
    n = merge_lora(rec.model, state, args.alpha / args.rank)
    rec.info["lora"] = {"weights": info["weights"], "sha256": info["weights_sha256"], "merged_layers": n,
                        "fold": info["fold"], "train_ids": info["train_ids"], "val_id": info["val_id"]}
    for mode in args.segments:
        for pid in info["test_ids"]:
            run_asr.run(pid, rec, mode, f"{args.model}-lora-{args.tag}_{mode}")
    del rec
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="large-v3", choices=list(run_asr.MODELS))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--folds", type=int, nargs="*", help="default: all")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--segments", nargs="+", default=["detector30", "oracle30"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    ids = sorted(labelled_ids())
    assert len(ids) == 3 * FOLDS
    for k in (args.folds if args.folds else range(FOLDS)):
        random.seed(args.seed + k)
        torch.manual_seed(args.seed + k)
        info = train_fold(k, args, ids)
        if not args.train_only:
            decode_fold(info, args)


if __name__ == "__main__":
    main()
