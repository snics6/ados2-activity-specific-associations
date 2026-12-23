"""First review round (December 2026): the broad set without the four manuscript features, step 3 of 3.

Compares the broad-set prediction with the frozen 55 features (the paper: $ADOS_ROOT/analysis/map/) and with the 51
features left after removing the four manuscript features ($ADOS_ROOT/analysis/r1_minus4/run51/, revision/r1_map_minus4.py).
Both runs use the same children, folds and seeds, so the comparison is paired by child.

  rho_cv          Spearman(out-of-fold prediction minus the training fold's mean SA, SA), as in frontiers_map_v2.py
  55 minus 51     rho_cv(55) - rho_cv(51); 95% interval from 10,000 bootstrap resamples of children (seed 20261215)
  check           the tasks_union prediction has no manuscript feature in either run, so it must be identical

Writes $ADOS_ROOT/analysis/r1/r1_minus4_compare.json only.
Usage: .venv-pipeline/bin/python revision/r1_minus4_compare.py

Adapted on 2026-12-15 from the study's copy (sha256 30f30014ae4189f6...): the paths now come from $ADOS_ROOT
(pipeline/gen3_paths.py); the computation is unchanged.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from gen3_paths import ANALYSIS_DIR  # noqa: E402

P55 = ANALYSIS_DIR / "map"
P51 = ANALYSIS_DIR / "r1_minus4" / "run51"
OUT = ANALYSIS_DIR / "r1" / "r1_minus4_compare.json"
NBOOT = 10000
SEED = 20261215


def rho(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    return float(spearmanr(a[ok], b[ok])[0])


def read(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cols = {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0] if k != "participant_id"}
    return [r["participant_id"] for r in rows], cols


def main() -> None:
    pid55, c55 = read(P55 / "predictions.csv")
    pid51, c51 = read(P51 / "predictions.csv")
    assert pid55 == pid51 and np.array_equal(c55["y"], c51["y"])
    y, n = c55["y"], len(pid55)
    union_identical = bool(np.array_equal(c55["yhat_union_all"], c51["yhat_union_all"], equal_nan=True))
    a, b = c55["yhat_pooled_all"], c51["yhat_pooled_all"]
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(NBOOT):
        ix = rng.integers(0, n, n)
        boots.append(rho(a[ix], y[ix]) - rho(b[ix], y[ix]))
    boots = np.array(boots, float)
    boots = boots[np.isfinite(boots)]
    o55 = json.loads((P55 / "observed.json").read_text(encoding="utf-8"))
    o51 = json.loads((P51 / "observed.json").read_text(encoding="utf-8"))
    h55 = json.loads((P55 / "h1.json").read_text(encoding="utf-8"))
    h51p = P51 / "h1.json"
    h51 = json.loads(h51p.read_text(encoding="utf-8")) if h51p.exists() else None
    acts = [k[5:] for k in c55 if k.startswith("yhat_task")]
    res = {
        "n": n,
        "check_union_prediction_identical": union_identical,
        "rho_cv_pooled_all": {"55": rho(a, y), "51": rho(b, y)},
        "ci_pooled_all": {"55": o55["ci"]["pooled_all"], "51": o51["ci"]["pooled_all"]},
        "h1": {"55": {"p": h55["p_one_sided"], "n_perm": h55["n_perm"]},
               "51": ({"p": h51["p_one_sided"], "n_perm": h51["n_perm"], "reject": h51["reject"], "alpha": h51["alpha"],
                       "frozen_sha256": h51["frozen_sha256"]} if h51 else None)},
        "difference_55_minus_51": {"value": rho(a, y) - rho(b, y),
                                   "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                   "nboot": int(len(boots)), "seed": SEED},
        "S1_activity_wise_minus_union": {"55_vs_51 (paper)": o55["difference"]["S1_minus_union"],
                                         "51_vs_51": o51["difference"]["S1_minus_union"]},
        "rho_cv_union_all": {"55": o55["rho_cv"]["union_all"], "51": o51["rho_cv"]["union_all"]},
        "per_activity_rho_cv": {act: {"55": rho(c55[f"yhat_{act}"], y), "51": rho(c51[f"yhat_{act}"], y),
                                      "n": int(np.isfinite(c51[f"yhat_{act}"]).sum())} for act in acts},
        "frozen_sha256": {"55": o55["frozen_sha256"], "51": o51["frozen_sha256"]},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
