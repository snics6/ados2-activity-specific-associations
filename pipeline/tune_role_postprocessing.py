"""Post-processing of the child / adult speech detector, tuned for feature agreement (case 4).

Plan: docs/preregistration/case4_detector_postprocessing_v1.md. Per role (adult first, then child), on the 20 ms frame
probabilities of wavlm_role_v1 (frame k spans [0.02k + 0.0025, 0.02k + 0.0225) s):
  1. hysteresis: runs of frames with p >= theta_on - delta that contain at least one frame with p >= theta_on
  2. (child only) overlap suppression: in frames marked adult, child only where p_child >= theta_ov (0 = off)
  3. gaps shorter than g between runs are filled
  4. runs shorter than m are dropped
Tuning: minimise the mean over IDs and features F1-F7 (feature_agreement.features) of ((auto - manual) / sd)^2, sd = the
standard deviation of the manual values over the tuning IDs, by coordinate search over the grids (adult parameters,
child parameters, theta_ov; two rounds; ties go to the earlier grid point). Leave one ID out: each labelled ID gets
parameters tuned on the other 14, applied to its own probabilities (from the detector that never saw it).
Outputs: gen3/outputs/<ID>/diarization/<ID>_wavlm_role_v1_pp1.json (turns, as wavlm_role_v1, plus parameters and
tuning IDs); gen3/outputs/evaluation/role_postprocessing_pp1.json (parameters and losses per held-out ID, and the
parameters tuned on all 15). With --apply-unlabelled, the all-15 parameters are applied to the ensemble probabilities
of the other IDs: <ID>_wavlm_role_v1_ens15_pp1.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import feature_agreement as fa  # noqa: E402
from gen3_common import provenance, write_json  # noqa: E402
from gen3_paths import OUTPUTS_DIR, labelled_ids, participant_ids, participant_output_dir, reference_dir  # noqa: E402

SYSTEM = "wavlm_role_v1_pp1"
HOP_S, CENTER_S = 0.02, 0.0125   # as train_role_detector.py: frame k starts at k * HOP_S + CENTER_S - HOP_S / 2
ON = (0.3, 0.4, 0.5, 0.6, 0.7)
DELTA = (0.0, 0.1, 0.2)
GAP_S = (0.0, 0.5, 0.8, 1.2)
MIN_S = (0.0, 0.1, 0.2, 0.3)
OV = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)
ROLE_GRID = list(itertools.product(ON, DELTA, GAP_S, MIN_S))
START = {"adult": (0.5, 0.0, 0.0, 0.0), "child": (0.5, 0.0, 0.0, 0.0), "ov": 0.0}
ROUNDS = 2


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return edges[::2], edges[1::2]


def role_mask(p: np.ndarray, on: float, delta: float, gap_s: float, min_s: float,
              allowed: np.ndarray | None = None) -> np.ndarray:
    s, e = runs(p >= on - delta)
    # reduceat takes the max over [s_i, s_i+1); the frames after run i are below on - delta <= on, so this is the
    # max over run i as far as the test against on is concerned
    keep = np.maximum.reduceat(p, s) >= on if len(s) else np.zeros(0, bool)
    m = np.zeros(len(p), bool)
    for a, b in zip(s[keep], e[keep]):
        m[a:b] = True
    if allowed is not None:
        m &= allowed
    g = int(round(gap_s / HOP_S))
    if g:
        s, e = runs(~m)
        for a, b in zip(s, e):
            if a > 0 and b < len(m) and b - a < g:
                m[a:b] = True
    k = int(round(min_s / HOP_S))
    if k:
        s, e = runs(m)
        for a, b in zip(s, e):
            if b - a < k:
                m[a:b] = False
    return m


def masks(prob: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    pc, pa = prob[:, 0].astype(np.float32), prob[:, 1].astype(np.float32)
    adult = role_mask(pa, *params["adult"])
    allowed = None if params["ov"] == 0 else (~adult | (pc >= params["ov"]))
    return role_mask(pc, *params["child"], allowed=allowed), adult


def regions(m: np.ndarray) -> list[tuple[float, float]]:
    s, e = runs(m)
    return [(float(a * HOP_S + CENTER_S - HOP_S / 2), float(b * HOP_S + CENTER_S - HOP_S / 2)) for a, b in zip(s, e)]


def auto_features(d: dict, params: dict) -> dict:
    child, adult = masks(d["prob"], params)
    return fa.features(fa.utterances(regions(child), d["T"]), fa.utterances(regions(adult), d["T"]), d["T"])


def load(pid: str) -> dict:
    ref = json.loads((reference_dir(pid) / f"{pid}_manual_labels_v1.json").read_text())
    T = sum(p["video"]["n_frames"] / p["video"]["fps"] for p in ref["timeline"]["parts"])
    man = {r: fa.utterances([(u["start"], u["end"]) for u in ref["utterances"]
                             if (u["speaker"] == "child") == (r == "child")], T) for r in ("child", "adult")}
    z = np.load(participant_output_dir(pid) / "diarization" / f"{pid}_wavlm_role_v1_prob.npz")
    assert list(z["roles"]) == ["child", "adult"]
    return {"pid": pid, "T": T, "prob": z["prob"], "manual": fa.features(man["child"], man["adult"], T)}


def loss(data: list[dict], params: dict, sd: dict) -> float:
    z = []
    for d in data:
        a = auto_features(d, params)
        z += [((a[f] - d["manual"][f]) / sd[f]) ** 2 for f in fa.FEATURES]
    return float(np.nanmean(z))


def scale(data: list[dict]) -> dict:
    return {f: float(np.nanstd([d["manual"][f] for d in data], ddof=1)) for f in fa.FEATURES}


def tune(data: list[dict]) -> tuple[dict, float]:
    sd = scale(data)
    params = dict(START)
    for _ in range(ROUNDS):
        for key, grid in (("adult", ROLE_GRID), ("child", ROLE_GRID), ("ov", OV)):
            params[key] = min(grid, key=lambda v: loss(data, {**params, key: v}, sd))
    return params, loss(data, params, sd)


def fold(args: tuple[str | None, list[dict]]) -> dict:
    test, data = args
    tuning = [d for d in data if d["pid"] != test]
    params, tl = tune(tuning)
    out = {"test_id": test, "tuning_ids": [d["pid"] for d in tuning], "params": params, "tuning_loss": tl}
    if test is not None:
        d = next(d for d in data if d["pid"] == test)
        out["test_loss"] = loss([d], params, scale(tuning))
    return out


def turns(prob: np.ndarray, params: dict) -> list[dict]:
    child, adult = masks(prob, params)
    t = [{"start": round(a, 3), "end": round(b, 3), "speaker": r}
         for r, m in (("child", child), ("adult", adult)) for a, b in regions(m)]
    return sorted(t, key=lambda x: x["start"])


def write_turns(pid: str, system: str, prob_path: Path, params: dict, tuning_ids: list[str]) -> None:
    z = np.load(prob_path)
    write_json(participant_output_dir(pid) / "diarization" / f"{pid}_{system}.json", {
        "participant_id": pid, "system": system, "speakers": ["child", "adult"], "params": params,
        "tuning_ids": tuning_ids, "speaker_diarization": turns(z["prob"], params),
        "provenance": provenance([prob_path], params={"plan": "docs/preregistration/case4_detector_postprocessing_v1.md",
                                                      **params})})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--apply-unlabelled", action="store_true")
    args = ap.parse_args()
    ids = sorted(labelled_ids())
    data = [load(p) for p in ids]
    with Pool(args.workers) as pool:
        folds = pool.map(fold, [(p, data) for p in ids] + [(None, data)])
    for f in folds[:-1]:
        pid = f["test_id"]
        write_turns(pid, SYSTEM, participant_output_dir(pid) / "diarization" / f"{pid}_wavlm_role_v1_prob.npz",
                    f["params"], f["tuning_ids"])
        print(f"{pid}: {f['params']} tuning loss {f['tuning_loss']:.3f} test loss {f['test_loss']:.3f}", flush=True)
    final = folds[-1]
    print(f"all 15: {final['params']} loss {final['tuning_loss']:.3f}", flush=True)
    start_loss = [loss([d], START, scale([e for e in data if e["pid"] != d["pid"]])) for d in data]
    write_json(OUTPUTS_DIR / "evaluation" / "role_postprocessing_pp1.json", {
        "system": SYSTEM, "plan": "docs/preregistration/case4_detector_postprocessing_v1.md",
        "grids": {"on": ON, "delta": DELTA, "gap_s": GAP_S, "min_s": MIN_S, "ov": OV}, "start": START,
        "folds": folds[:-1], "all_labelled": final,
        "test_loss_mean": float(np.mean([f["test_loss"] for f in folds[:-1]])),
        "test_loss_mean_start_params": float(np.mean(start_loss)),
        "provenance": provenance([reference_dir(p) / f"{p}_manual_labels_v1.json" for p in ids], params={})})
    if args.apply_unlabelled:
        for pid in participant_ids():
            if pid in ids:
                continue
            write_turns(pid, "wavlm_role_v1_ens15_pp1",
                        participant_output_dir(pid) / "diarization" / f"{pid}_wavlm_role_v1_ens15_prob.npz",
                        final["params"], final["tuning_ids"])
        print("applied to the unlabelled IDs", flush=True)


if __name__ == "__main__":
    main()
