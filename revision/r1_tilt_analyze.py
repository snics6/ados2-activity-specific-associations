"""First review round (December 2026): summary of the trunk-tilt episode annotation, by the reading fixed BEFORE the
rating (Supplementary Material). Written before any rating existed; run once after.

Inputs, under $ADOS_ROOT: tilt_annotation/ratings/tilt_annotation_<rater>_pass1.tsv (and _pass2.tsv for the
  intra-rater agreement), tilt_annotation/manifest/items_v1.tsv (item -> child), analysis/map/predictions.csv (column
  y = the SA score used in the paper, 59 children).
Output: $ADOS_ROOT/analysis/r1/r1_tilt_annotation.json
Usage:  .venv-pipeline/bin/python revision/r1_tilt_analyze.py --rater A1

Adapted on 2026-12-15 from the study's copy (sha256 5d6bff09aafe6cbf...): the paths now come from $ADOS_ROOT
(pipeline/gen3_paths.py); the computation is unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from gen3_paths import ADOS_ROOT, ANALYSIS_DIR  # noqa: E402

TA = ADOS_ROOT / "tilt_annotation"
OUT = ANALYSIS_DIR / "r1" / "r1_tilt_annotation.json"
CATS = ["refuse", "distract", "restless", "enact", "task_other", "no_tilt", "unclear"]
VALID = ["refuse", "distract", "restless", "enact", "task_other"]
NON, ENG = {"refuse", "distract"}, {"enact", "task_other"}
NBOOT, SEED = 10000, 20261216


def read_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(spearmanr(a, b)[0]) if len(a) >= 5 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def boot(a, b) -> list[float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(NBOOT):
        ix = rng.integers(0, len(a), len(a))
        vals.append(rho(a[ix], b[ix]))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def kappa(x: list[str], y: list[str]) -> float:
    labs = sorted(set(x) | set(y))
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[l] * cy[l] for l in labs) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def summarise(rat: list[dict], child: dict, sa: dict) -> dict:
    cats = Counter(r["category"] for r in rat)
    per: dict[str, Counter] = {}
    for r in rat:
        if r["category"] in VALID:
            per.setdefault(child[r["item_id"]], Counter())[r["category"]] += 1
    kids = sorted(per)
    y = [sa[k] for k in kids]
    p_non = [sum(per[k][c] for c in NON) / sum(per[k].values()) for k in kids]
    p_eng = [sum(per[k][c] for c in ENG) / sum(per[k].values()) for k in kids]
    med = float(np.median(y))
    by = {}
    for name, sel in (("sa_above_median", lambda k: sa[k] > med), ("sa_at_or_below_median", lambda k: sa[k] <= med)):
        c = Counter()
        for k in kids:
            if sel(k):
                c.update(per[k])
        tot = sum(c.values())
        by[name] = {"children": sum(1 for k in kids if sel(k)), "episodes": tot,
                    "share": {cat: (c[cat] / tot if tot else float("nan")) for cat in VALID},
                    "share_non": (sum(c[x] for x in NON) / tot if tot else float("nan")),
                    "share_eng": (sum(c[x] for x in ENG) / tot if tot else float("nan"))}
    r_non, r_eng = rho(y, p_non), rho(y, p_eng)
    ci_non, ci_eng = boot(y, p_non), boot(y, p_eng)
    nvalid = sum(cats[c] for c in VALID)
    share_eng_high = by["sa_above_median"]["share_eng"]
    eng_high_majority = bool(np.isfinite(share_eng_high) and share_eng_high >= 0.5)
    if r_eng >= 0 or eng_high_majority:
        reading = "weakens"
    elif r_non > 0 and (ci_non[0] > 0 or ci_eng[1] < 0):
        reading = "supports"
    else:
        reading = "undecided"
    return {"items_rated": len(rat), "category_counts": {c: cats[c] for c in CATS}, "valid_episodes": nvalid,
            "share_of_valid": {c: (cats[c] / nvalid if nvalid else float("nan")) for c in VALID},
            "detection_error_share_of_all": cats["no_tilt"] / len(rat) if rat else float("nan"),
            "children_with_valid": len(kids), "sa_median_of_these_children": med,
            "rho_sa_p_non": r_non, "ci_p_non": ci_non, "rho_sa_p_eng": r_eng, "ci_p_eng": ci_eng,
            "by_sa_half": by, "reading": reading}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater", required=True)
    a = ap.parse_args()
    items = read_tsv(TA / "manifest" / "items_v1.tsv")
    child = {r["item_id"]: r["participant_id"] for r in items}
    with open(ANALYSIS_DIR / "map" / "predictions.csv", encoding="utf-8") as fh:
        sa = {r["participant_id"]: float(r["y"]) for r in csv.DictReader(fh)}
    p1 = [r for r in read_tsv(TA / "ratings" / f"tilt_annotation_{a.rater}_pass1.tsv") if r["category"]]
    assert {r["item_id"] for r in p1} <= set(child), "unknown item ids"
    res = {"rater": a.rater, "items_total": len(items), "main": summarise(p1, child, sa),
           "without_recognized": summarise([r for r in p1 if r["recognized"] != "1"], child, sa),
           "recognized_items": sum(r["recognized"] == "1" for r in p1)}
    p2f = TA / "ratings" / f"tilt_annotation_{a.rater}_pass2.tsv"
    if p2f.exists():
        first = {r["item_id"]: r["category"] for r in p1}
        p2 = [r for r in read_tsv(p2f) if r["category"] and r["item_id"] in first]
        x, y = [first[r["item_id"]] for r in p2], [r["category"] for r in p2]
        grp = lambda c: "non" if c in NON else ("eng" if c in ENG else "other")
        res["intra_rater"] = {"n": len(p2), "kappa_7": kappa(x, y), "kappa_3": kappa([grp(c) for c in x], [grp(c) for c in y]),
                              "agreement_7": float(np.mean([u == v for u, v in zip(x, y)])) if p2 else float("nan")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
