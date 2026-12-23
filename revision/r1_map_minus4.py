# First review round (December 2026): the broad set without the four manuscript features, step 2 of 3.
# Copied on 2026-12-15 from analysis/frontiers_map_v2.py of version 1 (b682743). One change only: --feature-set gives
# the feature list (default: the frozen config/feature_set_v2.json); the study ran it with
# $ADOS_ROOT/inputs/feature_set_v2_minus4.json (revision/r1_minus4_featureset.py). In the study's copy (sha256
# 8349fd95fe093e8b...) the line that puts the code folders on sys.path named them by an absolute path.
"""Map of where the SA information lives (PLAN_v2 sections 4 and 5): nested cross-validated ridge regression over the
frozen feature set, per activity and per block, with the three structural tests H1-H3. Together with the manuscript's
own code this is the only script of the map that reads the SA score.

Design (PLAN_v2):
  rows      child x span. Spans: tasks_union (the union of the hand-marked activities) and task01..task10 (>= 20 s).
  features  the frozen list config/feature_set_v2.json (55 = 51 mm_features v2 + the 4 paper features from
            work/gen3_v1/features/). The script refuses to run if a frozen feature is missing from the inputs. Columns that
            are missing for every child of a span are dropped for that span (the paper features have no tasks_union row).
  covariates age (months), sex, examiner (2 indicators), span length, recording conditions (noise, both shoulder widths
            in pixels); appended to every model; a covariates-only model is the baseline.
  model     ridge regression; standardisation and median imputation from the training part; the penalty is chosen on the
            training part by an inner 5-fold cross-validation over 25 candidates (one SVD per inner training set gives
            all candidates). rho_cv correlates SA with the out-of-fold prediction MINUS the training fold's mean SA
            (see cv_predict); MAE uses the raw prediction. Both were corrected on 2026-10-25 01:10 after the first
            observed stage (closed-form LOO penalty; raw predictions) interpolated when p >= n and put null cells near
            rho -0.8; that run is kept as work/gen3_v1/map_invalid_run1/ and was not interpreted.
            Outer: child-level 10-fold, 20 repeats with different fold assignments; the out-of-fold predictions are
            averaged over repeats. The same fold seeds are used for every model and permutation, so comparisons are paired.
  per activity    one model per activity -> yhat_a(i); the activity-pooled prediction is the plain mean over the
                  activities the child has. rho_cv = Spearman(yhat - training-fold mean, SA).
  cells     (span x block) models with that block's features only -> the heat map (no test per cell).
  H1  S1 = rho_cv(activity-pooled, all blocks); null: permute SA across children (10,000) and redo the whole CV.
  H2  S2 = rho_cv(all blocks) - rho_cv(child blocks only); null: within each activity permute the rows of the examiner
      and I blocks across children (1,000), redo the all-block CV (the child-only model is unchanged).
  H3  S3 = SD over activities of rho_cv,a (all blocks); null: within each child permute its activity labels (1,000).
  Bonferroni 0.05 / 3.  Bootstrap: 10,000 resamples of children, predictions fixed.

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/frontiers_map_v2.py --smoke                 # dummy target, few repeats, map_smoke/
  gen3/venv/bin/python gen3/scripts/frontiers_map_v2.py --stage observed         # SA: metrics, intervals, heat map
  gen3/venv/bin/python gen3/scripts/frontiers_map_v2.py --stage h1 [--n-perm 10000] / h2 / h3 [--n-perm 1000] / all
Outputs: gen3/frontiers/work/gen3_v1/map/{observed.json, cells.tsv, per_activity.tsv, predictions.csv, heatmap.png,
         h1.json, h2.json, h3.json}; every file carries the frozen set's sha256 and provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# one BLAS thread per process: the permutation workers run in parallel and the matrices are tiny (about 60 x 60)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import yaml
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_common import provenance  # noqa: E402
from gen3_paths import (ANALYSIS_DIR, COHORT_YAML, FEATURE_SET_JSON, GEN3_ROOT, MANIFEST_DIR,  # noqa: E402
                        SCORE_OVERRIDES_YAML, participant_output_dir)

VERSION = "map_v2"
FROZEN = FEATURE_SET_JSON                      # config/feature_set_v2.json (frozen)
COHORT = COHORT_YAML                           # $ADOS_ROOT/inputs/cohort.yaml
OVERRIDES = SCORE_OVERRIDES_YAML               # $ADOS_ROOT/inputs/score_overrides.yaml
LABELS = MANIFEST_DIR / "ados_labels_v1.tsv"
RECORDING = MANIFEST_DIR / "recording_conditions_v1.tsv"
PAPER_FEATURES = ANALYSIS_DIR / "features"
OUT = ANALYSIS_DIR / "map"
MM_VERSION = "v2"
ACTIVITIES = [f"task{k:02d}" for k in range(1, 11)]
ALL_SPANS = ["tasks_union", *ACTIVITIES]
TASK_JA = {1: "構成", 2: "ごっこ", 3: "共同注意", 4: "実演", 5: "絵", 6: "本", 7: "自由遊び", 8: "誕生日", 9: "おやつ", 10: "日課"}
BLOCKS = ["child_M", "child_F", "child_V", "examiner_M", "examiner_F", "examiner_V", "I"]
CHILD_BLOCKS = ["child_M", "child_F", "child_V"]
ALPHAS = np.logspace(-2, 4, 25)
OUTER_FOLDS = 10
INNER_FOLDS = 5
REPEATS = 20
FOLD_SEED = 20261025
BOOT = 10000
ALPHA_LEVEL = 0.05 / 3
PAPER_COLS = {"dyad_silence_frac_all": "dynamics", "txt_attention_bid_per_min": "windows",
              "ges_child_head_turn_z": "windows", "ges_child_leaning_away_per_min": "windows"}


# ------------------------------------------------------------------ data
def _num(v) -> float:
    """A JSON value as float; None, '' and 'nan' become NaN."""
    if v is None or v == "":
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def frozen_set() -> dict:
    d = json.loads(FROZEN.read_text(encoding="utf-8"))
    d["_sha256"] = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    for f in d["features"]:
        f["block"] = "I" if f["person"] == "dyad" else f"{f['person']}_{f['family']}"
    return d


def load_table(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {r["participant_id"]: r for r in csv.DictReader(fh, delimiter="\t")}


def paper_values(pids: list[str]) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    for table in ("dynamics", "windows"):
        with open(PAPER_FEATURES / table / "features_task.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                key = (r["participant_id"], int(r["task_id"]))
                d = out.setdefault(key, {})
                for col, tab in PAPER_COLS.items():
                    if tab == table:
                        v = r.get(col, "")
                        d[col] = float(v) if v not in ("", "nan") else np.nan
    return out


def build(pids: list[str], frozen: dict, target: str) -> dict:
    """Return {'y': (n,), 'pids': [...], 'spans': {span: {'idx': child indices, 'X': (m,p), 'names': [...], 'cov': (m,c)}}}."""
    labels = load_table(LABELS)
    rec = load_table(RECORDING)
    sex_fix = {pid: v["value"] for pid, v in ((yaml.safe_load(OVERRIDES.read_text(encoding="utf-8")) or {}).get("sex") or {}).items()}
    names = [f["name"] for f in frozen["features"]]
    source = {f["name"]: f["source"] for f in frozen["features"]}
    paper = paper_values(pids)
    mm = {pid: json.loads((participant_output_dir(pid) / "mm" / f"{pid}_mm_features_{MM_VERSION}.json").read_text())["features"]
          for pid in pids}
    # frozen check: every mm feature must exist somewhere in the inputs
    seen = set()
    for pid in pids:
        for span, feats in mm[pid].items():
            seen.update(k for k in feats if not k.startswith("q_"))
    missing = [n for n in names if source[n] == "mm" and n not in seen]
    if missing:
        raise SystemExit(f"frozen features missing from mm_features {MM_VERSION}: {missing}")
    # child covariates
    def child_cov(pid: str) -> list[float]:
        lab, rc = labels[pid], rec[pid]
        sex = lab["sex"] if lab["sex"] in ("F", "M") else sex_fix.get(pid, "")
        sex = {"F": 1.0, "M": 0.0, "女": 1.0, "男": 0.0}.get(sex, np.nan)
        ex = lab["examiner"]
        return [_num(lab["age_months"]), sex, float(ex == "E2"), float(ex == "E3"),
                _num(rc["noise_db"]), _num(rc["child_shoulder_px"]), _num(rc["examiner_shoulder_px"])]
    y = np.array([float(labels[p][target]) for p in pids]) if target != "dummy" else \
        np.random.default_rng(7).normal(size=len(pids))
    spans: dict[str, dict] = {}
    for span in ALL_SPANS:
        idx, rows, covs = [], [], []
        for i, pid in enumerate(pids):
            key = next((k for k in mm[pid] if k == span or (k.startswith(span + "_") and "__" not in k)), None)
            if key is None:
                continue
            feats = mm[pid][key]
            tid = int(span[4:]) if span in ACTIVITIES else None
            pv = paper.get((pid, tid), {}) if tid else {}
            row = [_num(feats.get(n)) if source[n] == "mm" else _num(pv.get(n)) for n in names]
            # when the paper code gave this activity no row (span < 20 s or missing), the paper features stay NaN
            idx.append(i)
            rows.append(row)
            covs.append(child_cov(pid) + [_num(feats.get("span_duration_s"))])
        X = np.array(rows, float)
        keep = ~np.all(np.isnan(X), axis=0)
        spans[span] = {"idx": np.array(idx, int), "X": X[:, keep], "names": [n for n, k in zip(names, keep) if k],
                       "dropped": [n for n, k in zip(names, keep) if not k], "cov": np.array(covs, float)}
    return {"y": y, "pids": pids, "spans": spans, "blocks": {f["name"]: f["block"] for f in frozen["features"]}}


# ------------------------------------------------------------------ model
def _prep(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float]:
    """Ridge with the penalty chosen by an inner 5-fold cross-validation on the training part.

    Returns (predictions for Xte, mean of ytr). The closed-form leave-one-out criterion used until 2026-10-25 01:10
    is numerically unusable when p >= n (the hat-matrix diagonal tends to 1 and 0/0 residuals pick the smallest
    penalty, i.e. interpolation); the explicit inner split is what PLAN_v2 section 4.1 originally specified.
    With X = U diag(s) V', the ridge weights for penalty a are V diag(s/(s^2+a)) U' y, so one SVD of each inner
    training set gives the predictions for all candidate penalties.
    """
    Xtr, Xte = _prep(Xtr, Xte)
    yb = float(ytr.mean())
    yc = ytr - yb
    n = len(ytr)
    perm = np.random.default_rng(seed).permutation(n)
    sse = np.zeros(len(ALPHAS))
    for te in np.array_split(perm, INNER_FOLDS):
        tr = np.setdiff1d(perm, te)
        ym = yc[tr].mean()
        U, s, Vt = np.linalg.svd(Xtr[tr], full_matrices=False)
        Uy = U.T @ (yc[tr] - ym)
        W = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + ALPHAS[None, :])) * Uy[:, None])   # (p, A)
        pred = Xtr[te] @ W + ym
        sse += ((yc[te][:, None] - pred) ** 2).sum(0)
    a = int(np.argmin(sse))
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    w = Vt.T @ ((s / (s ** 2 + ALPHAS[a])) * (U.T @ yc))
    return Xte @ w + yb, yb


def cv_predict(X: np.ndarray, y: np.ndarray, repeats: int) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions averaged over repeats: (raw prediction, prediction minus the training fold's mean).

    The raw out-of-fold prediction of a child carries the term -y_i/(n - n_fold) through the training mean, so under
    the null hypothesis its correlation with y is negative and, averaged over repeats, tends to -1. The second array
    removes the training mean and is the quantity rho_cv correlates with SA; MAE uses the raw prediction.
    """
    n = len(y)
    yhat, yex = np.zeros(n), np.zeros(n)
    for r in range(repeats):
        perm = np.random.default_rng(FOLD_SEED + r).permutation(n)
        for te in np.array_split(perm, OUTER_FOLDS):
            tr = np.setdiff1d(perm, te)
            p, m = ridge_predict(X[tr], y[tr], X[te], seed=FOLD_SEED + r)
            yhat[te] += p
            yex[te] += p - m
    return yhat / repeats, yex / repeats


def rho(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    return float(spearmanr(a[ok], b[ok])[0])


def design(D: dict, span: str, blocks: list[str] | None) -> np.ndarray:
    """Feature matrix of a span: the chosen blocks (None = covariates only) plus the covariates."""
    sp = D["spans"][span]
    cols = [j for j, n in enumerate(sp["names"]) if blocks is not None and D["blocks"][n] in blocks]
    return np.hstack([sp["X"][:, cols], sp["cov"]]) if cols else sp["cov"].copy()


def pooled(D: dict, y: np.ndarray, blocks: list[str] | None, repeats: int, X_override: dict | None = None,
           raw: dict | None = None) -> tuple[np.ndarray, dict]:
    """Activity-wise models and their plain mean per child.

    Returns (pooled excess prediction (n,), {act: excess prediction (n,) with NaN}); if `raw` is a dict, the pooled
    raw prediction (for MAE) is stored in raw['pooled'].
    """
    n = len(y)
    acc, acc_raw, cnt, per = np.zeros(n), np.zeros(n), np.zeros(n), {}
    for act in ACTIVITIES:
        sp = D["spans"][act]
        if len(sp["idx"]) < OUTER_FOLDS + 5:
            continue
        X = X_override[act] if X_override and act in X_override else design(D, act, blocks)
        yh_raw, yh = cv_predict(X, y[sp["idx"]], repeats)
        full = np.full(n, np.nan)
        full[sp["idx"]] = yh
        per[act] = full
        acc[sp["idx"]] += yh
        acc_raw[sp["idx"]] += yh_raw
        cnt[sp["idx"]] += 1
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    if raw is not None:
        raw["pooled"] = np.where(cnt > 0, acc_raw / np.maximum(cnt, 1), np.nan)
    return out, per


def boot_ci(stat, n: int, nboot: int, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(nboot)], float)
    vals = vals[np.isfinite(vals)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


# ------------------------------------------------------------------ stages
def stage_observed(D: dict, frozen: dict, out: Path, repeats: int, nboot: int) -> dict:
    y, pids, n = D["y"], D["pids"], len(D["y"])
    t0 = time.time()
    raw_full, raw_child, raw_cov = {}, {}, {}
    yh_full, per_full = pooled(D, y, BLOCKS, repeats, raw=raw_full)
    yh_child, _ = pooled(D, y, CHILD_BLOCKS, repeats, raw=raw_child)
    yh_cov, _ = pooled(D, y, None, repeats, raw=raw_cov)
    sp_u = D["spans"]["tasks_union"]
    yh_union, raw_union = np.full(n, np.nan), np.full(n, np.nan)
    raw_union[sp_u["idx"]], yh_union[sp_u["idx"]] = cv_predict(design(D, "tasks_union", BLOCKS), y[sp_u["idx"]], repeats)
    yh_union_cov, raw_union_cov = np.full(n, np.nan), np.full(n, np.nan)
    raw_union_cov[sp_u["idx"]], yh_union_cov[sp_u["idx"]] = cv_predict(design(D, "tasks_union", None), y[sp_u["idx"]], repeats)
    loo_mean = (y.sum() - y) / (n - 1)

    def ci_rho(a):
        return boot_ci(lambda ix: rho(a[ix], y[ix]), n, nboot)

    res = {"n": n, "repeats": repeats, "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS, "alphas": [float(a) for a in ALPHAS],
           "statistic": "rho_cv = Spearman(out-of-fold prediction minus the training fold's mean SA, SA); MAE on the raw prediction",
           "rho_cv": {}, "mae": {}, "ci": {}, "per_activity": {}, "cells": [], "difference": {}}
    for name, yh, yr in (("pooled_all", yh_full, raw_full["pooled"]), ("pooled_child_only", yh_child, raw_child["pooled"]),
                         ("pooled_covariates_only", yh_cov, raw_cov["pooled"]), ("union_all", yh_union, raw_union),
                         ("union_covariates_only", yh_union_cov, raw_union_cov)):
        res["rho_cv"][name] = rho(yh, y)
        ok = np.isfinite(yr)
        res["mae"][name] = {"model": float(np.mean(np.abs(yr[ok] - y[ok]))), "mean_baseline": float(np.mean(np.abs(loo_mean[ok] - y[ok])))}
        res["ci"][name] = ci_rho(yh)
    for key, a, b in (("S1_minus_union", yh_full, yh_union), ("S2_all_minus_child", yh_full, yh_child),
                      ("all_minus_covariates", yh_full, yh_cov)):
        res["difference"][key] = {"value": rho(a, y) - rho(b, y),
                                  "ci": boot_ci(lambda ix: rho(a[ix], y[ix]) - rho(b[ix], y[ix]), n, nboot)}
    # per activity (all blocks) and cells (span x block)
    for act in ACTIVITIES:
        if act not in per_full:
            continue
        yh = per_full[act]
        res["per_activity"][act] = {"task_ja": TASK_JA[int(act[4:])], "n": int(np.isfinite(yh).sum()), "rho_cv": rho(yh, y),
                                    "ci": ci_rho(yh), "n_features": len(D["spans"][act]["names"]),
                                    "dropped": D["spans"][act]["dropped"]}
    res["S3_sd_over_activities"] = float(np.nanstd([v["rho_cv"] for v in res["per_activity"].values()]))
    for span in ALL_SPANS:
        sp = D["spans"][span]
        if len(sp["idx"]) < OUTER_FOLDS + 5:
            continue
        for block in [*BLOCKS, "covariates_only"]:
            X = design(D, span, [block] if block != "covariates_only" else None)
            yh = np.full(n, np.nan)
            yh[sp["idx"]] = cv_predict(X, y[sp["idx"]], repeats)[1]
            res["cells"].append({"span": span, "block": block, "n": int(len(sp["idx"])),
                                 "n_features": int(X.shape[1] - sp["cov"].shape[1]), "rho_cv": rho(yh, y), "ci": ci_rho(yh)})
    # examiner-out
    labels = load_table(LABELS)
    ex = np.array([labels[p]["examiner"] for p in pids])
    res["examiner"] = {}
    for e in sorted(set(ex)):
        train, test = np.flatnonzero(ex != e), np.flatnonzero(ex == e)
        acc, cnt = np.zeros(n), np.zeros(n)
        for act in ACTIVITIES:
            sp = D["spans"][act]
            if len(sp["idx"]) < OUTER_FOLDS + 5:
                continue
            X = design(D, act, BLOCKS)
            pos = {i: k for k, i in enumerate(sp["idx"])}
            tr = [pos[i] for i in train if i in pos]
            te = [pos[i] for i in test if i in pos]
            if len(tr) < 10 or len(te) < 3:
                continue
            pred, m = ridge_predict(X[tr], y[sp["idx"][tr]], X[te])
            acc[sp["idx"][te]] += pred - m
            cnt[sp["idx"][te]] += 1
        yh = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        res["examiner"][e] = {"n_test": int(len(test)), "rho_held_out_examiner": rho(yh[test], y[test]),
                              "rho_within_examiner_cv_predictions": rho(yh_full[test], y[test])}
    res["elapsed_s"] = round(time.time() - t0, 1)
    # files
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["participant_id", "y", "yhat_pooled_all", "yhat_pooled_child_only", "yhat_pooled_covariates_only", "yhat_union_all",
                    *[f"yhat_{a}" for a in ACTIVITIES if a in per_full]])
        for i, p in enumerate(pids):
            w.writerow([p, y[i], yh_full[i], yh_child[i], yh_cov[i], yh_union[i], *[per_full[a][i] for a in ACTIVITIES if a in per_full]])
    with open(out / "cells.tsv", "w", encoding="utf-8") as fh:
        fh.write("span\tblock\tn\tn_features\trho_cv\tci_lo\tci_hi\n")
        for c in res["cells"]:
            fh.write(f"{c['span']}\t{c['block']}\t{c['n']}\t{c['n_features']}\t{c['rho_cv']:.3f}\t{c['ci'][0]:.3f}\t{c['ci'][1]:.3f}\n")
    with open(out / "per_activity.tsv", "w", encoding="utf-8") as fh:
        fh.write("activity\ttask_ja\tn\tn_features\trho_cv\tci_lo\tci_hi\n")
        for a, v in res["per_activity"].items():
            fh.write(f"{a}\t{v['task_ja']}\t{v['n']}\t{v['n_features']}\t{v['rho_cv']:.3f}\t{v['ci'][0]:.3f}\t{v['ci'][1]:.3f}\n")
    heatmap(res, out / "heatmap.png")
    res["frozen_sha256"] = frozen["_sha256"]
    res["provenance"] = provenance([FROZEN, LABELS, RECORDING, COHORT], params={"version": VERSION, "repeats": repeats, "boot": nboot,
                                                                                "fold_seed": FOLD_SEED, "mm_version": MM_VERSION})
    (out / "observed.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return res


def heatmap(res: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
            if Path(fp).exists():
                font_manager.fontManager.addfont(fp)
                plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
                break
    except Exception as exc:  # noqa: BLE001
        print(f"heat map skipped: {exc}")
        return
    spans = [s for s in ALL_SPANS if any(c["span"] == s for c in res["cells"])]
    cols = [*BLOCKS, "covariates_only"]
    M = np.full((len(spans), len(cols)), np.nan)
    for c in res["cells"]:
        M[spans.index(c["span"]), cols.index(c["block"])] = c["rho_cv"]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(spans)))
    ax.set_yticklabels([("union" if s == "tasks_union" else f"{s[4:]} {TASK_JA[int(s[4:])]}") for s in spans])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="out-of-sample Spearman rho (nested CV)")
    ax.set_title("Where the SA information lives: span x block")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _h1_worker(seed: int) -> float:
    y = G["y"][np.random.default_rng(seed).permutation(len(G["y"]))]
    return rho(pooled(G, y, BLOCKS, G["repeats"])[0], y)


def _h2_worker(seed: int) -> float:
    rng = np.random.default_rng(seed)
    y = G["y"]
    Xo = {}
    for act in ACTIVITIES:
        sp = G["spans"][act]
        if len(sp["idx"]) < OUTER_FOLDS + 5:
            continue
        X = design(G, act, BLOCKS)
        other = np.array([G["blocks"][n] not in CHILD_BLOCKS for n in sp["names"]] + [False] * sp["cov"].shape[1])
        X = X.copy()
        X[:, other] = X[rng.permutation(X.shape[0])][:, other]
        Xo[act] = X
    return rho(pooled(G, y, BLOCKS, G["repeats"], X_override=Xo)[0], y) - G["rho_child"]


def _h3_worker(seed: int) -> float:
    rng = np.random.default_rng(seed)
    y = G["y"]
    # per child, shuffle which activity each feature row (features + span length) belongs to
    rows = {act: {int(i): k for k, i in enumerate(G["spans"][act]["idx"])} for act in ACTIVITIES}
    Xo = {act: design(G, act, BLOCKS).copy() for act in ACTIVITIES if len(G["spans"][act]["idx"]) >= OUTER_FOLDS + 5}
    ncov_child = 7                                     # the first 7 covariates stay with the child; span length moves with the row
    for i in range(len(y)):
        acts = [a for a in Xo if i in rows[a]]
        src = [Xo[a][rows[a][i]].copy() for a in acts]
        for a, s in zip(acts, rng.permutation(len(acts))):
            k = rows[a][i]
            Xo[a][k, :-ncov_child - 1] = src[s][:-ncov_child - 1]      # features
            Xo[a][k, -1] = src[s][-1]                                   # span length
    _, per = pooled(G, y, BLOCKS, G["repeats"], X_override=Xo)
    return float(np.nanstd([rho(per[a], y) for a in per]))


G: dict = {}


def stage_h(D: dict, frozen: dict, out: Path, which: str, n_perm: int, repeats: int, workers: int) -> dict:
    global G
    G = {**D, "repeats": repeats}
    y = D["y"]
    t0 = time.time()
    if which == "h1":
        obs = rho(pooled(D, y, BLOCKS, repeats)[0], y)
        worker = _h1_worker
    elif which == "h2":
        G["rho_child"] = rho(pooled(D, y, CHILD_BLOCKS, repeats)[0], y)
        obs = rho(pooled(D, y, BLOCKS, repeats)[0], y) - G["rho_child"]
        worker = _h2_worker
    else:
        _, per = pooled(D, y, BLOCKS, repeats)
        obs = float(np.nanstd([rho(per[a], y) for a in per]))
        worker = _h3_worker
    seeds = list(range(1_000_000 + {"h1": 0, "h2": 1, "h3": 2}[which] * n_perm, 1_000_000 + ({"h1": 0, "h2": 1, "h3": 2}[which] + 1) * n_perm))
    with Pool(workers) as pool:
        null = np.array(pool.map(worker, seeds, chunksize=max(1, n_perm // (workers * 8))), float)
    null = null[np.isfinite(null)]
    p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    res = {"test": which, "statistic": obs, "n_perm": int(len(null)), "p_one_sided": p, "alpha": ALPHA_LEVEL, "reject": bool(p < ALPHA_LEVEL),
           "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_q95": float(np.percentile(null, 95)),
           "null_q99": float(np.percentile(null, 99)), "repeats": repeats, "elapsed_s": round(time.time() - t0, 1),
           "frozen_sha256": frozen["_sha256"],
           "provenance": provenance([FROZEN, LABELS, RECORDING, COHORT], params={"version": VERSION, "test": which, "n_perm": n_perm,
                                                                                 "repeats": repeats, "fold_seed": FOLD_SEED})}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{which}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    np.save(out / f"{which}_null.npy", null)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["observed", "h1", "h2", "h3", "all"], default="observed")
    ap.add_argument("--smoke", action="store_true", help="dummy target, 3 repeats, 20 permutations, output to map_smoke/")
    ap.add_argument("--cohort", type=Path, default=COHORT)
    ap.add_argument("--target", default="sa")
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing real run (the plan says: compute once)")
    ap.add_argument("--feature-set", type=Path, default=None, help="r1 copy: feature list to use instead of config/feature_set_v2.json")
    a = ap.parse_args()
    global FROZEN
    if a.feature_set is not None:
        FROZEN = a.feature_set
    frozen = frozen_set()
    if not a.smoke and (a.out or OUT).exists() and any((a.out or OUT).glob("*.json")) and not a.force:
        raise SystemExit(f"{a.out or OUT} already holds a real run; the planned analysis is computed once (use --out or --force)")
    pids = [str(x) for x in yaml.safe_load(a.cohort.read_text(encoding="utf-8"))["participant_ids"]]
    target = "dummy" if a.smoke else a.target
    out = a.out or (ANALYSIS_DIR / "map_smoke" if a.smoke else OUT)
    repeats = 3 if a.smoke else a.repeats
    nboot = 200 if a.smoke else a.boot
    D = build(pids, frozen, target)
    for span in ALL_SPANS:
        sp = D["spans"][span]
        print(f"{span}: rows {len(sp['idx'])}, features {len(sp['names'])}, dropped {sp['dropped']}", flush=True)
    stages = ["observed", "h1", "h2", "h3"] if a.stage == "all" else [a.stage]
    for st in stages:
        if st == "observed":
            r = stage_observed(D, frozen, out, repeats, nboot)
            print(json.dumps({k: r[k] for k in ("rho_cv", "difference", "S3_sd_over_activities", "elapsed_s")}, ensure_ascii=False, default=float), flush=True)
        else:
            n_perm = a.n_perm or (20 if a.smoke else (10000 if st == "h1" else 1000))
            r = stage_h(D, frozen, out, st, n_perm, repeats, a.workers)
            print(json.dumps({k: r[k] for k in ("test", "statistic", "n_perm", "p_one_sided", "reject", "null_q95", "elapsed_s")}, ensure_ascii=False, default=float), flush=True)
    if not a.smoke and target != "sa":
        print("NOTE: target is not sa; this is not the planned analysis")


if __name__ == "__main__":
    main()
