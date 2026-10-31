"""Child / adult speech probabilities for IDs without manual labels: ensemble of the 15 fold models.

The 15 leave-one-ID-out models of train_role_detector.py (each fit on 13 labelled IDs)
are all applied to the session and their probabilities averaged:
  p(t) = (1 / 15) Σ_m p_m(t)
Turns use threshold 0.5 on p (the setting adopted in step 3). Labelled IDs are
refused: every fold model except their own was trained on them, so the ensemble
would have seen the answer; their honest output stays wavlm_role_v1 (leave-one-out).

Inputs:  gen3/work/<ID>/<ID>_wavlm_large.npy, gen3/models/trained/wavlm_role_v1/fold_*.pt
Outputs (gen3/outputs/<ID>/diarization/):
  <ID>_wavlm_role_v1_ens15.json      turns with speaker child / adult
  <ID>_wavlm_role_v1_ens15_prob.npz  per-frame probabilities (float16), same layout as wavlm_role_v1
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_paths import check_writable, labelled_ids, participant_ids, participant_output_dir

import torch  # noqa: E402

from extract_wavlm_features import feature_path  # noqa: E402
from gen3_common import provenance, sha256_file, write_json  # noqa: E402
from train_role_detector import CKPT_DIR, ROLES, SYSTEM, RoleDetector, to_turns  # noqa: E402

ENS_SYSTEM = SYSTEM + "_ens15"
THRESHOLD = 0.5


def load_models(device: str) -> tuple[list[RoleDetector], list[Path]]:
    paths = sorted(CKPT_DIR.glob("fold_*.pt"))
    models = []
    for p in paths:
        m = RoleDetector().to(device)
        m.load_state_dict(torch.load(p, map_location=device)["state_dict"])
        models.append(m.eval())
    return models, paths


@torch.no_grad()
def predict_ensemble(models: list[RoleDetector], x: np.ndarray, device: str, chunk: int = 20000) -> np.ndarray:
    """Mean probability (n_frames, 2) over the models; chunks with a receptive-field halo as in predict()."""
    n, halo = len(x), models[0].halo
    out = np.zeros((n, 2), np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        a0, b0 = max(a - halo, 0), min(b + halo, n)
        xt = torch.from_numpy(np.asarray(x[a0:b0])).to(device).float()[None]
        p = torch.stack([torch.sigmoid(m(xt))[0] for m in models]).mean(0).cpu().numpy()
        out[a:b] = p[a - a0: b - a0]
    return out


def run_id(pid: str, models: list[RoleDetector], ckpt_info: list[dict], device: str) -> None:
    out_dir = participant_output_dir(pid) / "diarization"
    x = np.load(feature_path(pid), mmap_mode="r")
    prob = predict_ensemble(models, x, device)
    prob_path = check_writable(out_dir / f"{pid}_{ENS_SYSTEM}_prob.npz")
    prob_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prob_path, prob=prob.astype(np.float16), roles=np.array(ROLES),
                        frame_center_s=np.array("0.02 * k + 0.0125"))
    write_json(out_dir / f"{pid}_{ENS_SYSTEM}.json", {
        "participant_id": pid, "system": ENS_SYSTEM, "speakers": list(ROLES),
        "thresholds": dict(zip(ROLES, (THRESHOLD, THRESHOLD))), "ensemble": ckpt_info,
        "speaker_diarization": to_turns(prob, (THRESHOLD, THRESHOLD)),
        "provenance": provenance([feature_path(pid)], packages=("torch",),
                                 params={"threshold": THRESHOLD, "n_models": len(models)}),
    })
    print(f"{pid}: {len(x)} frames, child {np.mean(prob[:, 0] >= THRESHOLD):.1%} "
          f"adult {np.mean(prob[:, 1] >= THRESHOLD):.1%} of frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: all 74 IDs except the 15 labelled ones")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    labelled = set(labelled_ids())
    pids = args.participant_id or [p for p in participant_ids() if p not in labelled]
    bad = sorted(set(pids) & labelled)
    if bad:
        sys.exit(f"labelled IDs {bad}: use their leave-one-out output {SYSTEM} instead")

    models, ckpts = load_models(args.device)
    assert len(models) == len(labelled), f"expected {len(labelled)} fold models, found {len(models)}"
    ckpt_info = [{"path": str(p), "sha256": sha256_file(p)} for p in ckpts]
    for pid in pids:
        out_dir = participant_output_dir(pid) / "diarization"
        if args.skip_done and (out_dir / f"{pid}_{ENS_SYSTEM}.json").exists():
            continue
        try:
            run_id(pid, models, ckpt_info, args.device)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
