"""Final ASR model: LoRA on Whisper with all 15 labelled IDs, then transcription of the IDs without manual transcripts.

The cross-validation (train_asr_lora.py) gives each labelled ID a transcript from a model that never saw it, and
chooses the epoch of each fold with a validation ID. This script trains one more model the same way on all 15 IDs
(same windows, LoRA settings, optimiser, and learning-rate schedule over --epochs epochs) with no validation ID,
and stops after --stop-epoch epochs. With --stop-epoch auto, that is the epoch the cross-validation chose most often
(ties: the earlier one). The model then transcribes the IDs that are not labelled (59 of the 74) the same way as
the cross-validation did (run_asr.py, "detector30"), under the same output name <model>-lora-<tag>_detector30, so
that all 74 IDs have one transcript of that name. The json's info.lora says which model made it.
Outputs: gen3/models/trained/asr_lora/<tag>/final.pt + final.json; gen3/outputs/<ID>/asr/<ID>_<name>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MODELS_DIR, labelled_ids, participant_ids, participant_output_dir, reference_dir, setup_runtime_env  # noqa: E402

setup_runtime_env()

import torch  # noqa: E402

import run_asr  # noqa: E402
import train_asr_lora as cv  # noqa: E402
from gen3_common import provenance, sha256_file, write_json  # noqa: E402


def chosen_epoch(tag: str) -> int:
    folds = sorted((MODELS_DIR / "trained" / "asr_lora" / tag).glob("fold*.json"))
    if len(folds) != cv.FOLDS:
        raise ValueError(f"{len(folds)} of {cv.FOLDS} folds are done")
    c = Counter(json.loads(f.read_text())["chosen_epoch"] for f in folds)
    top = max(c.values())
    return min(e for e, n in c.items() if n == top)


def train_final(args, ids: list[str], stop: int) -> dict:
    """Same set-up and training loop as train_asr_lora.train_fold, on all IDs, stopping after `stop` epochs."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    repo, rev = run_asr.MODELS[args.model]
    proc = WhisperProcessor.from_pretrained(repo, revision=rev)
    model = WhisperForConditionalGeneration.from_pretrained(repo, revision=rev, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to(args.device)
    model.config.apply_spec_augment, model.config.mask_time_prob = True, 0.05
    for p in model.parameters():
        p.requires_grad_(False)
    adapted = cv.add_lora(model, args.rank, args.alpha, args.dropout)
    model.to(args.device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for n, p in model.named_parameters() if n.endswith((".A", ".B"))]
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    t0 = time.time()
    tr = cv.examples(proc, ids, cv.PACKINGS)
    print(f"final: {len(ids)} IDs, {len(tr)} training windows, schedule over {args.epochs} epochs, stop after {stop}",
          flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    warm = min(100, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    pad_id = proc.tokenizer.eos_token_id
    history = []
    for epoch in range(1, stop + 1):
        model.train()
        tl, n = 0.0, 0
        for feats, dec_in, labels in cv.batches(tr, args.batch, True, args.device, pad_id):
            loss = cv.loss_of(model, feats, dec_in, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tl, n = tl + loss.item(), n + 1
        history.append({"epoch": epoch, "train_loss": tl / n, "elapsed_s": round(time.time() - t0)})
        print(f"final epoch {epoch}: train {tl / n:.3f} ({time.time() - t0:.0f} s)", flush=True)
    out_dir = MODELS_DIR / "trained" / "asr_lora" / args.tag
    path = out_dir / "final.pt"
    torch.save(cv.lora_state(model), path)
    info = {"fold": "final", "train_ids": ids, "history": history, "stopped_after_epoch": stop,
            "adapted_layers": len(adapted), "weights": str(path), "weights_sha256": sha256_file(path),
            "provenance": provenance([reference_dir(p) / f"{p}_manual_labels_v1.json" for p in ids], params={
                "model": args.model, "repo": repo, "revision": rev, "rank": args.rank, "alpha": args.alpha,
                "dropout": args.dropout, "targets": cv.TARGETS, "lr": args.lr, "batch": args.batch,
                "schedule_epochs": args.epochs, "stop_epoch": stop, "stop_epoch_arg": args.stop_epoch,
                "warmup_steps": warm, "packings_s": cv.PACKINGS, "spec_augment_mask_time_prob": 0.05,
                "seed": args.seed}, packages=("torch", "transformers"))}
    write_json(out_dir / "final.json", info)
    del model, opt
    torch.cuda.empty_cache()
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="large-v3", choices=list(run_asr.MODELS))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--epochs", type=int, default=3, help="length of the learning-rate schedule (as in the CV)")
    ap.add_argument("--stop-epoch", default="auto", help="epochs to train, or auto (the CV's most chosen epoch)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--participant-id", nargs="*", help="IDs to transcribe; default: all IDs that are not labelled")
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    ids = sorted(labelled_ids())
    stop = chosen_epoch(args.tag) if args.stop_epoch == "auto" else int(args.stop_epoch)
    out_json = MODELS_DIR / "trained" / "asr_lora" / args.tag / "final.json"
    if args.skip_done and out_json.exists():
        info = json.loads(out_json.read_text())
    else:
        random.seed(args.seed + 100)
        torch.manual_seed(args.seed + 100)
        info = train_final(args, ids, stop)

    name = f"{args.model}-lora-{args.tag}_detector30"
    targets = args.participant_id or [p for p in participant_ids() if p not in set(ids)]
    if set(targets) & set(ids):  # their transcripts come from the cross-validation model that never saw them
        raise ValueError("labelled IDs must not be transcribed by the final model")
    rec = run_asr.Recogniser(args.model, args.device, 8)
    n = cv.merge_lora(rec.model, torch.load(info["weights"]), args.alpha / args.rank)
    rec.info["lora"] = {"weights": info["weights"], "sha256": info["weights_sha256"], "merged_layers": n,
                        "fold": "final", "train_ids": info["train_ids"],
                        "stopped_after_epoch": info["stopped_after_epoch"]}
    for pid in targets:
        if args.skip_done and (participant_output_dir(pid) / "asr" / f"{pid}_{name}.json").exists():
            continue
        try:
            run_asr.run(pid, rec, "detector30", name)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
