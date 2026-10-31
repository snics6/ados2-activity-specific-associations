"""Child / adult speech detector on WavLM features, leave-one-ID-out over the 15 labelled IDs.

Every 20 ms frame gets two independent probabilities: "the child is speaking" and
"an adult (examiner or parent) is speaking"; both can be 1 (overlapping speech).

Model (RoleDetector):
  6 WavLM layers -> per-layer LayerNorm -> softmax-weighted sum (weights learned)
  -> Linear 1024->256 -> 5 residual dilated Conv1d blocks (kernel 3, dilation
  1,2,4,8,16; receptive field 63 frames = 1.26 s) -> Linear 256->2 (logits).
Training: random 8 s crops, BCE loss, AdamW, fixed number of steps. For each test
ID, one of the 14 training IDs (the next one in sorted order) is held out for
validation: it picks the checkpoint (mean of child F1 and adult F1 at 0.5) and the
per-output thresholds. The test ID is never used for any choice.

Inputs:  gen3/work/<ID>/<ID>_wavlm_large.npy, gen3/outputs/<ID>/reference/<ID>_manual_labels_v1.json
Outputs (per test ID, gen3/outputs/<ID>/diarization/):
  <ID>_wavlm_role_v1.json      turns with speaker child / adult (validation-tuned thresholds)
  <ID>_wavlm_role_v1_t05.json  same with threshold 0.5
  <ID>_wavlm_role_v1_prob.npz  per-frame probabilities (float16)
Checkpoints: gen3/models/trained/wavlm_role_v1/fold_<ID>.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import MANUAL_TRANSCRIPT_DIR, MODELS_DIR, check_writable, participant_output_dir, reference_dir

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from extract_wavlm_features import feature_path  # noqa: E402
from gen3_common import provenance, write_json  # noqa: E402

SYSTEM = "wavlm_role_v1"
ROLES = ("child", "adult")
HOP_S, CENTER_S = 0.02, 0.0125        # frame k centre = 0.02 k + 0.0125 s
CROP, BATCH, STEPS, EVAL_EVERY = 400, 32, 3000, 250
LR, WD, SEED = 1e-3, 1e-2, 0
CKPT_DIR = MODELS_DIR / "trained" / SYSTEM


class Block(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.GroupNorm(1, ch)
        self.conv = nn.Conv1d(ch, ch, 3, dilation=dilation, padding=dilation)
        self.mix = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.drop(self.mix(F.gelu(self.conv(self.norm(h)))))


class RoleDetector(nn.Module):
    def __init__(self, n_layers: int = 6, dim: int = 1024, hidden: int = 256,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16), dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.proj = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList(Block(hidden, d, dropout) for d in dilations)
        self.head = nn.Linear(hidden, len(ROLES))
        self.halo = sum(dilations) + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, L, D) -> logits (B, T, 2)
        w = torch.softmax(self.layer_logits, 0)
        x = (self.layer_norm(x) * w[None, None, :, None]).sum(2)
        h = self.proj(x).transpose(1, 2)
        for b in self.blocks:
            h = b(h)
        return self.head(h.transpose(1, 2))


def frame_labels(pid: str, n_frames: int) -> np.ndarray:
    """(n_frames, 2) bool: is the frame centre inside a child / adult utterance."""
    doc = json.loads((reference_dir(pid) / f"{pid}_manual_labels_v1.json").read_text())
    y = np.zeros((n_frames, 2), bool)
    for u in doc["utterances"]:
        j = 0 if u["speaker"] == "child" else 1
        a = int(np.ceil((u["start"] - CENTER_S) / HOP_S))
        b = int(np.ceil((u["end"] - CENTER_S) / HOP_S))
        y[max(a, 0): max(min(b, n_frames), 0), j] = True
    return y


def load_id(pid: str) -> dict:
    x = np.load(feature_path(pid), mmap_mode="r")
    return {"pid": pid, "x": x, "y": frame_labels(pid, len(x))}


def sample_batch(data: list[dict], rng: np.random.Generator, device: str):
    lens = np.array([len(d["x"]) - CROP for d in data], float)
    ids = rng.choice(len(data), BATCH, p=lens / lens.sum())
    xs, ys = [], []
    for i in ids:
        s = int(rng.integers(0, len(data[i]["x"]) - CROP))
        xs.append(np.asarray(data[i]["x"][s: s + CROP]))
        ys.append(data[i]["y"][s: s + CROP])
    x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True).float()
    y = torch.from_numpy(np.stack(ys)).to(device).float()
    return x, y


@torch.no_grad()
def predict(model: RoleDetector, x: np.ndarray, device: str, chunk: int = 20000) -> np.ndarray:
    """Probabilities (n_frames, 2) for a whole session, in chunks with a receptive-field halo."""
    model.eval()
    n, halo, out = len(x), model.halo, np.zeros((len(x), 2), np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        a0, b0 = max(a - halo, 0), min(b + halo, n)
        xt = torch.from_numpy(np.asarray(x[a0:b0])).to(device).float()[None]
        p = torch.sigmoid(model(xt))[0].cpu().numpy()
        out[a:b] = p[a - a0: b - a0]
    return out


def f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = float((y & p).sum())
    return 2 * tp / (y.sum() + p.sum()) if y.sum() + p.sum() else 0.0


def best_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return float(grid[int(np.argmax([f1(y, prob >= t) for t in grid]))])


def to_turns(prob: np.ndarray, thresholds: tuple[float, float]) -> list[dict]:
    """Runs of frames above threshold -> turns; frame k spans [0.02k + 0.0025, 0.02k + 0.0225)."""
    turns = []
    for j, role in enumerate(ROLES):
        m = np.concatenate([[False], prob[:, j] >= thresholds[j], [False]])
        edges = np.flatnonzero(np.diff(m.astype(np.int8)))
        for a, b in zip(edges[::2], edges[1::2]):
            turns.append({"start": round(a * HOP_S + CENTER_S - HOP_S / 2, 3),
                          "end": round(b * HOP_S + CENTER_S - HOP_S / 2, 3), "speaker": role})
    return sorted(turns, key=lambda t: t["start"])


def run_fold(test_pid: str, pids: list[str], cache: dict, device: str, steps: int) -> None:
    order = sorted(pids)
    val_pid = order[(order.index(test_pid) + 1) % len(order)]  # next ID, never the test ID
    fit_pids = [p for p in order if p not in (test_pid, val_pid)]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    model = RoleDetector().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    fit = [cache[p] for p in fit_pids]
    val = cache[val_pid]
    best = {"score": -1.0}
    history = []
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        x, y = sample_batch(fit, rng, device)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % EVAL_EVERY == 0 or step == steps:
            pv = predict(model, val["x"], device)
            f = [f1(val["y"][:, j], pv[:, j] >= 0.5) for j in range(2)]
            history.append({"step": step, "loss": loss.item(), "val_f1_child": f[0], "val_f1_adult": f[1]})
            if np.mean(f) > best["score"]:
                best = {"score": float(np.mean(f)), "step": step,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            print(f"  [{test_pid}] step {step} loss {loss.item():.4f} val({val_pid}) "
                  f"F1 child {f[0]:.3f} adult {f[1]:.3f} ({time.time() - t0:.0f} s)", flush=True)

    model.load_state_dict(best["state"])
    pv = predict(model, val["x"], device)
    thresholds = tuple(best_threshold(val["y"][:, j], pv[:, j]) for j in range(2))
    pt = predict(model, cache[test_pid]["x"], device)

    ckpt = check_writable(CKPT_DIR / f"fold_{test_pid}.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "best_step": best["step"], "thresholds": thresholds}, ckpt)

    out_dir = participant_output_dir(test_pid) / "diarization"
    prob_path = check_writable(out_dir / f"{test_pid}_{SYSTEM}_prob.npz")
    prob_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prob_path, prob=pt.astype(np.float16), roles=np.array(ROLES),
                        frame_center_s=np.array("0.02 * k + 0.0125"))
    fold = {
        "test_id": test_pid, "val_id": val_pid, "fit_ids": fit_pids,
        "best_step": best["step"], "val_score": best["score"], "thresholds": dict(zip(ROLES, thresholds)),
        "layer_weights": torch.softmax(model.layer_logits.detach(), 0).cpu().tolist(),
        "history": history, "checkpoint": str(ckpt),
    }
    inputs = [feature_path(p) for p in pids] + [reference_dir(p) / f"{p}_manual_labels_v1.json" for p in pids]
    prov = provenance(inputs, packages=("torch",), params={
        "crop": CROP, "batch": BATCH, "steps": steps, "eval_every": EVAL_EVERY, "lr": LR, "wd": WD,
        "seed": SEED, "model": "RoleDetector(6 layers, hidden 256, dilations 1-16)"})
    for suffix, th in (("", thresholds), ("_t05", (0.5, 0.5))):
        write_json(out_dir / f"{test_pid}_{SYSTEM}{suffix}.json", {
            "participant_id": test_pid, "system": SYSTEM + suffix, "speakers": list(ROLES),
            "thresholds": dict(zip(ROLES, th)), "fold": fold,
            "speaker_diarization": to_turns(pt, th), "provenance": prov,
        })
    print(f"{test_pid}: best step {best['step']} val {best['score']:.3f} thresholds {thresholds} "
          f"layer weights {np.round(fold['layer_weights'], 3).tolist()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-id", nargs="*", help="default: every labelled ID in turn")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    pids = sorted(p.stem for p in MANUAL_TRANSCRIPT_DIR.glob("*.csv"))
    cache = {p: load_id(p) for p in pids}
    for test_pid in args.test_id or pids:
        run_fold(test_pid, pids, cache, args.device, args.steps)


if __name__ == "__main__":
    main()
