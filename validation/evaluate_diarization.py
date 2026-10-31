"""Evaluate a diarization output against the manual-label reference (15 IDs).

Reference: gen3/outputs/<ID>/reference/<ID>_manual_labels_v1.json
  child = 子供, adult = 検査者 + 保護者 (overlap allowed).
Hypothesis: gen3/outputs/<ID>/diarization/<ID>_<system>.json (key speaker_diarization).

Metrics, on 10 ms frames over the whole session, no collar:
  - role mapping: if the hypothesis speakers are named child / adult (a role
    detector), they are used as named ("fixed"). Otherwise ("oracle") each
    hypothesis speaker is given the role it overlaps most in the reference; this
    uses the reference, so the child/adult scores are an upper bound for any
    role-assignment rule on top of that clustering.
  - precision / recall / F1 for child speech, adult speech and any speech.
  - DER (pyannote.metrics, optimal one-to-one speaker mapping) with collar 0 and 0.25 s.

Outputs: gen3/outputs/<ID>/diarization/<ID>_<system>_eval.json and
gen3/outputs/evaluation/diarization_<system>.tsv (per ID + pooled).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

from gen3_common import provenance, write_json, write_text
from gen3_paths import MANUAL_TRANSCRIPT_DIR, OUTPUTS_DIR, participant_output_dir, reference_dir, setup_runtime_env

setup_runtime_env()

HZ = 100
ADULT = ("examiner", "parent")


def mask(turns: list[dict], n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for t in turns:
        m[int(round(t["start"] * HZ)): int(round(t["end"] * HZ))] = True
    return m


def prf(ref: np.ndarray, hyp: np.ndarray) -> dict:
    tp, nh, nr = int((ref & hyp).sum()), int(hyp.sum()), int(ref.sum())
    p = tp / nh if nh else 0.0
    r = tp / nr if nr else 0.0
    return {"tp": tp, "hyp": nh, "ref": nr, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


def der(ref_utts: list[dict], hyp_turns: list[dict], duration: float) -> dict:
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    ref, hyp = Annotation(), Annotation()
    for i, u in enumerate(ref_utts):
        ref[Segment(u["start"], u["end"]), i] = u["speaker"]
    for i, t in enumerate(hyp_turns):
        hyp[Segment(t["start"], t["end"]), i] = t["speaker"]
    uem = Timeline([Segment(0, duration)])
    out = {}
    for collar in (0.0, 0.25):
        d = DiarizationErrorRate(collar=collar, skip_overlap=False)(ref, hyp, uem=uem, detailed=True)
        out[f"collar_{collar}"] = {k: float(v) for k, v in d.items()}
    return out


def evaluate(pid: str, system: str) -> dict:
    ref_doc = json.loads((reference_dir(pid) / f"{pid}_manual_labels_v1.json").read_text())
    hyp_path = participant_output_dir(pid) / "diarization" / f"{pid}_{system}.json"
    hyp_doc = json.loads(hyp_path.read_text())
    last = ref_doc["timeline"]["parts"][-1]
    duration = last["session_start"] + last["video"]["duration"]
    n = int(np.ceil(duration * HZ))

    utts = ref_doc["utterances"]
    ref_child = mask([u for u in utts if u["speaker"] == "child"], n)
    ref_adult = mask([u for u in utts if u["speaker"] in ADULT], n)

    turns = hyp_doc["speaker_diarization"]
    speakers = sorted({t["speaker"] for t in turns})
    mode = "fixed" if set(speakers) <= {"child", "adult"} else "oracle"
    mapping, hyp_child, hyp_adult = {}, np.zeros(n, bool), np.zeros(n, bool)
    for s in speakers:
        m = mask([t for t in turns if t["speaker"] == s], n)
        dur = int(m.sum())
        ov_c, ov_a = int((m & ref_child).sum()), int((m & ref_adult).sum())
        role = s if mode == "fixed" else ("child" if ov_c > ov_a else "adult")
        mapping[s] = {"role": role, "seconds": dur / HZ,
                      "share_child": ov_c / dur if dur else 0.0, "share_adult": ov_a / dur if dur else 0.0,
                      "share_no_ref_speech": int((m & ~ref_child & ~ref_adult).sum()) / dur if dur else 0.0}
        (hyp_child if role == "child" else hyp_adult)[:] |= m

    res = {
        "participant_id": pid, "system": system, "duration": duration,
        "n_hyp_speakers": len(speakers), "mapping_mode": mode, "role_mapping": mapping,
        "child": prf(ref_child, hyp_child), "adult": prf(ref_adult, hyp_adult),
        "speech": prf(ref_child | ref_adult, hyp_child | hyp_adult),
        "der": der(utts, turns, duration),
    }
    res["provenance"] = provenance([reference_dir(pid) / f"{pid}_manual_labels_v1.json", hyp_path],
                                   params={"hz": HZ, "adult": ADULT}, packages=("pyannote.metrics",))
    write_json(hyp_path.with_name(f"{pid}_{system}_eval.json"), res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", default="pyannote_community1", help="file suffix of the hypothesis JSON")
    ap.add_argument("--participant-id", nargs="*")
    args = ap.parse_args()
    pids = args.participant_id or sorted(p.stem for p in MANUAL_TRANSCRIPT_DIR.glob("*.csv"))

    rows = [evaluate(pid, args.system) for pid in pids]
    pooled = {}
    for k in ("child", "adult", "speech"):
        tp, nh, nr = (sum(r[k][x] for r in rows) for x in ("tp", "hyp", "ref"))
        p, r = tp / nh, tp / nr
        pooled[k] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r)}
    for c in ("collar_0.0", "collar_0.25"):
        tot = {x: sum(r["der"][c][x] for r in rows) for x in ("missed detection", "false alarm", "confusion", "total")}
        pooled[c] = {x: tot[x] / tot["total"] for x in ("missed detection", "false alarm", "confusion")}
        pooled[c]["der"] = sum(pooled[c].values())

    head = ["pid", "n_spk", "child_P", "child_R", "child_F1", "adult_P", "adult_R", "adult_F1",
            "speech_P", "speech_R", "speech_F1", "DER", "miss", "FA", "conf", "DER_c0.25"]
    lines = ["\t".join(head)]
    for r in rows:
        d0, d25 = r["der"]["collar_0.0"], r["der"]["collar_0.25"]
        vals = [r["participant_id"], str(r["n_hyp_speakers"])]
        vals += [f"{r[k][m]:.3f}" for k in ("child", "adult", "speech") for m in ("precision", "recall", "f1")]
        vals += [f"{d0['diarization error rate']:.3f}", f"{d0['missed detection'] / d0['total']:.3f}",
                 f"{d0['false alarm'] / d0['total']:.3f}", f"{d0['confusion'] / d0['total']:.3f}",
                 f"{d25['diarization error rate']:.3f}"]
        lines.append("\t".join(vals))
    p0, p25 = pooled["collar_0.0"], pooled["collar_0.25"]
    vals = ["pooled", ""] + [f"{pooled[k][m]:.3f}" for k in ("child", "adult", "speech") for m in ("precision", "recall", "f1")]
    vals += [f"{p0['der']:.3f}", f"{p0['missed detection']:.3f}", f"{p0['false alarm']:.3f}",
             f"{p0['confusion']:.3f}", f"{p25['der']:.3f}"]
    lines.append("\t".join(vals))
    table = "\n".join(lines) + "\n"
    if not args.participant_id:
        write_text(OUTPUTS_DIR / "evaluation" / f"diarization_{args.system}.tsv", table)
    print(table)


if __name__ == "__main__":
    main()
