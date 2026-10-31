"""Feature level of the map (PLAN_v2 section 5.1): which features carry the SA information, in which activity, with
error control and robustness checks, so that the layer is not a bare exploration. Reads the SA score (final run once).

Inputs are exactly those of frontiers_map_v2.py (frozen 55 features, 8 covariates, same fold seeds). The analyses,
their thresholds and the reading rules were written in PLAN_v2 section 5.1 before this script was run on SA:
  (a) univariate map     partial Spearman rho (ranks residualised on the 8 covariates) of every feature in every activity;
                         raw rho too; bootstrap intervals; a family-wise line from the max |rho| over the 550 cells under
                         10,000 permutations of SA (the same permutation for every cell); per-cell FWER-adjusted p.
  (b) ridge weights      the activity-wise ridge of H1 refitted with the same seeds (checked against map/predictions.csv):
                         mean standardised weight, SD, sign consistency over the 200 outer fits.
  (c) ablation           per activity, nested-CV rho_cv without each block / without each person / each person alone, and
                         the drop from the full model with a paired bootstrap interval. Descriptive.
  (d) stability selection complementary-pairs subsampling (50 pairs = 100 half-samples), covariates partialled out, lasso
                         path, the selected set at the last path point with <= q = 5 features; selection probability pi_j;
                         stable if pi_j >= 0.75; Meinshausen-Buehlmann bound q^2 / ((2 pi - 1) p); empirical null of
                         max_j pi_j from 500 SA permutations.
  (e) sparse model       nested CV with, inside each training fold, OLS on the covariates and a lasso (lambda by inner 5-fold)
                         on the residualised features; rho_cv per activity and activity-wise; a <= 5-feature version;
                         paired bootstrap of the difference from ridge; 1,000-permutation reference for the pooled sparse
                         model (secondary; not one of H1-H3).
  (f) split half         mm_features v2 halves (__half1/__half2) and the first 60 s (__first60): between-half ICC(A,1) and
                         Spearman of every feature, partial rho with SA in each half and in the first 60 s; the activity-wise
                         ridge on the first-60-s features.
  (g) examiner           named features: partial rho without each examiner's children and within each examiner.
  (h) discriminant       named features: partial rho with the RRB score; Spearman with the SA items A-1..B-12.
  (i) across activities  number of activities in which a feature is stable; sign consistency where |rho| >= 0.2.
  (j) validation tier    which of the three kinds of validation evidence exists for each named feature.
"Named" = above the 550-cell line in (a) or stable in (d). Named cells get 10,000-resample intervals.

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/frontiers_map_features_v1.py --smoke            # dummy target, small, map_features_smoke/
  gen3/venv/bin/python gen3/scripts/frontiers_map_features_v1.py --final [--workers 20]
Outputs: gen3/frontiers/work/gen3_v1/map_features/{summary.md, summary.json, univariate.tsv, ridge_weights.tsv, ablation.tsv,
         stability.tsv, sparse_cv.tsv, split_half.tsv, named_features.tsv, examiner.tsv, discriminant.tsv, items.tsv,
         heatmap_features.png, heatmap_items.png, *_null.npy}; every file carries the frozen set's sha256 and provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
import frontiers_map_v2 as M  # noqa: E402
from gen3_common import provenance  # noqa: E402
from gen3_paths import participant_output_dir  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="All-NaN slice")
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:  # noqa: BLE001
    pass

VERSION = "map_features_v1"
OUT = M.ANALYSIS_DIR / "map_features"
OUT_SMOKE = M.ANALYSIS_DIR / "map_features_smoke"
ACTIVITIES = M.ACTIVITIES
SPANS_A = [*ACTIVITIES, "tasks_union"]
TASK_EN = {1: "construction", 2: "make-believe", 3: "joint attention", 4: "demonstration", 5: "picture", 6: "book",
           7: "free play", 8: "birthday", 9: "snack", 10: "routine"}
NCOV = 8                     # 7 child covariates + span length (frontiers_map_v2.build)
Q_SEL = 5                    # stability selection: at most q features on the path
PI_STABLE = 0.75
N_PAIRS = 50                 # complementary pairs -> 100 half-samples
N_PERM_UNI = 10000
N_PERM_STAB = 500
N_PERM_SPARSE = 1000
BOOT_CELLS = 2000
BOOT_NAMED = 10000
MIN_N_CELL = 30              # a partial correlation on 9 regressors needs room: cells with fewer children are shown as n only
ITEMS = ["A-1", "A-2", "A-3", "A-4", "A-5", "A-6", "A-7", "B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8", "B-9a",
         "B-9b", "B-10", "B-11", "B-12"]
GAZE_FEATURES = {"child_F_look_partner_frac", "examiner_F_look_partner_frac", "I_mutual_gaze_excess",
                 "I_child_look_after_examiner_speech_dP", "I_examiner_look_after_child_speech_dP"}
PERM_SEED = 20261025

# (j) validation evidence available per feature (PLAN_v1 section 9 tiers: a published accuracy, b second estimator,
# c human agreement). Text only; the numbers live in work/gen3_v1/validation/ and gen3/README.md.
VALIDATION = {
    "M_upper_speed": "a: YOLO11x-pose COCO AP 69.5; no b/c for speeds",
    "M_wrist_speed": "a: YOLO11x-pose COCO AP 69.5; no b/c for speeds",
    "M_wrist_osc": "a: YOLO11x-pose COCO AP 69.5; no b/c",
    "M_trunk_tilt_med": "a: YOLO11x-pose; b: 17- vs 133-point trunk angle ICC 0.97 (child x activity)",
    "F_face_visible_frac": "a: SCRFD WIDER FACE AP 83-95; no b/c",
    "F_smile": "a: py-feat blendshape, no published accuracy (AU12 F1 0.53 as proxy); no b/c",
    "F_au_variability": "a: py-feat AU macro-F1 0.68 (DISFA+); no b/c",
    "F_valence_med": "a: py-feat valence CCC 0.38-0.77; no b/c",
    "F_arousal_med": "a: py-feat arousal CCC 0.48-0.65; no b/c",
    "F_head_yaw_speed_med": "a: none published; b: InsightFace vs py-feat yaw speed ICC 0.67",
    "F_look_partner_frac": "a: GaT Gaze360 11-13 deg; c: hand annotation in progress (child ICC 0.90 on 18 scenes, examiner 0.45)",
    "V_talk_frac": "c: WavLM role detector vs hand labels (15 sessions; silence ICC 0.95, speech F1 0.92)",
    "V_utt_per_min": "c: role detector vs hand labels (utterance frequency F1 0.75)",
    "V_utt_len_med": "c: role detector vs hand labels",
    "V_f0_med_st": "a: SwiftF0 RPA 90%; no b/c",
    "V_f0_range_st": "a: SwiftF0 RPA 90%; no b/c",
    "V_loud_diff_db": "none (RMS, relative between the two speakers)",
    "V_loud_sd_ratio": "none (RMS, relative between the two speakers)",
    "V_laugh_mean": "a: BEATs AudioSet-Strong PSDS1 46; laughter class not published",
    "I_child_reply_dP": "c: speech side vs hand transcript ICC 0.91 (session)",
    "I_examiner_reply_dP": "c: speech side vs hand transcript ICC 0.91 (session)",
    "I_child_reply_gap_med": "c: speech side vs hand transcript",
    "I_child_look_after_examiner_speech_dP": "c: speech side ICC 0.91; gaze side annotation in progress (child ICC 0.90)",
    "I_examiner_look_after_child_speech_dP": "c: speech side ICC 0.91; examiner gaze over-detected (ICC 0.45)",
    "I_child_smile_after_examiner_smile_dP": "a: blendshape smile, no published accuracy",
    "I_examiner_smile_after_child_smile_dP": "a: blendshape smile, no published accuracy",
    "I_motion_sync_excess": "a: YOLO11x-pose; no b/c",
    "I_mutual_gaze_excess": "a: GaT; c: gaze annotation in progress (examiner side over-detected)",
    "I_distance_med": "a: YOLO11x-pose; adjusted for recording conditions; no b/c",
    "dyad_silence_frac_all": "c: hand transcript ICC 0.95 (12 sessions)",
    "txt_attention_bid_per_min": "c: hand transcript ICC 0.88 (count), 0.81 (per minute); event recall 0.66",
    "ges_child_head_turn_z": "b: two head-pose estimators ICC 0.60; c: rating pending",
    "ges_child_leaning_away_per_min": "b: 17- vs 133-point ICC 0.95; c: rating pending",
}


def seed_of(*parts) -> int:
    """Deterministic seed from strings/ints (Python's hash() is salted per process)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def validation_text(name: str) -> str:
    for key, txt in VALIDATION.items():
        if name == key or name.endswith("_" + key) or key in name:
            return txt
    return "none"


# ------------------------------------------------------------------ helpers
def impute_median(A: np.ndarray) -> np.ndarray:
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isnan(A), med, A)


def residualise(R: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Residual of each column of R (n x k) after least squares on Z (n x c)."""
    beta, *_ = np.linalg.lstsq(Z, R, rcond=None)
    return R - Z @ beta


def partial_rho(x: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> tuple[float, float, int]:
    """(partial Spearman rho given C, raw Spearman rho, n) over the finite x."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < MIN_N_CELL:
        return np.nan, np.nan, n
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    raw = float(np.corrcoef(rx, ry)[0, 1])
    if C is None:
        return raw, raw, n
    Z = np.column_stack([np.ones(n), impute_median(C[ok])])
    ex, ey = residualise(rx[:, None], Z)[:, 0], residualise(ry[:, None], Z)[:, 0]
    if ex.std() == 0 or ey.std() == 0:
        return np.nan, raw, n
    return float(np.corrcoef(ex, ey)[0, 1]), raw, n


def icc_a1(a: np.ndarray, b: np.ndarray) -> float:
    """ICC(A,1): two-way random effects, absolute agreement, single measure (as in speech_12)."""
    X = np.column_stack([a, b])
    n, k = X.shape
    if n < 5:
        return np.nan
    gm = X.mean()
    rm, cm = X.mean(1), X.mean(0)
    ms_r = k * ((rm - gm) ** 2).sum() / (n - 1)
    ms_c = n * ((cm - gm) ** 2).sum() / (k - 1)
    ms_e = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    den = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / den) if den > 0 else np.nan


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0]) if ok.sum() >= 5 else np.nan


def boot_ci(stat, n: int, nboot: int, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(nboot)], float)
    vals = vals[np.isfinite(vals)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


def cell_boot_ci(x: np.ndarray, y: np.ndarray, C: np.ndarray, nboot: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap of the partial Spearman rho of one cell, vectorised over resamples."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < MIN_N_CELL:
        return np.nan, np.nan
    x, y, C = x[ok], y[ok], impute_median(C[ok])
    rng = np.random.default_rng(seed)
    out = np.full(nboot, np.nan)
    chunk = 500
    for s in range(0, nboot, chunk):
        B = min(chunk, nboot - s)
        ix = rng.integers(0, n, (B, n))
        RX, RY = rankdata(x[ix], axis=1), rankdata(y[ix], axis=1)
        Zb = np.concatenate([np.ones((B, n, 1)), C[ix]], axis=2)                 # (B, n, c+1)
        ZtZ = np.einsum("bni,bnj->bij", Zb, Zb)
        pinv = np.linalg.pinv(ZtZ)
        def resid(R):
            beta = np.einsum("bij,bj->bi", pinv, np.einsum("bni,bn->bi", Zb, R))
            return R - np.einsum("bni,bi->bn", Zb, beta)
        EX, EY = resid(RX), resid(RY)
        num = (EX * EY).sum(1)
        den = np.sqrt((EX ** 2).sum(1) * (EY ** 2).sum(1))
        out[s:s + B] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    v = out[np.isfinite(out)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


# ------------------------------------------------------------------ data
def build_suffix(pids: list[str], frozen: dict, suffix: str) -> dict:
    """Spans of the mm_features halves / first 60 s, in the structure of frontiers_map_v2.build (mm features only)."""
    labels, rec = M.load_table(M.LABELS), M.load_table(M.RECORDING)
    sex_fix = {pid: v["value"] for pid, v in ((yaml.safe_load(M.OVERRIDES.read_text(encoding="utf-8")) or {}).get("sex") or {}).items()}
    names = [f["name"] for f in frozen["features"]]
    source = {f["name"]: f["source"] for f in frozen["features"]}
    mm = {pid: json.loads((participant_output_dir(pid) / "mm" / f"{pid}_mm_features_{M.MM_VERSION}.json").read_text())["features"]
          for pid in pids}

    def child_cov(pid: str) -> list[float]:
        lab, rc = labels[pid], rec[pid]
        sex = lab["sex"] if lab["sex"] in ("F", "M") else sex_fix.get(pid, "")
        sex = {"F": 1.0, "M": 0.0, "女": 1.0, "男": 0.0}.get(sex, np.nan)
        ex = lab["examiner"]
        return [M._num(lab["age_months"]), sex, float(ex == "E2"), float(ex == "E3"),
                M._num(rc["noise_db"]), M._num(rc["child_shoulder_px"]), M._num(rc["examiner_shoulder_px"])]

    spans = {}
    for span in ACTIVITIES:
        idx, rows, covs = [], [], []
        for i, pid in enumerate(pids):
            key = next((k for k in mm[pid] if k.startswith(span + "_") and k.endswith("__" + suffix)), None)
            if key is None:
                continue
            feats = mm[pid][key]
            rows.append([M._num(feats.get(n)) if source[n] == "mm" else np.nan for n in names])
            covs.append(child_cov(pid) + [M._num(feats.get("span_duration_s"))])
            idx.append(i)
        X = np.array(rows, float) if rows else np.zeros((0, len(names)))
        keep = ~np.all(np.isnan(X), axis=0) if len(rows) else np.zeros(len(names), bool)
        spans[span] = {"idx": np.array(idx, int), "X": X[:, keep], "names": [n for n, k in zip(names, keep) if k],
                       "dropped": [n for n, k in zip(names, keep) if not k], "cov": np.array(covs, float)}
    return {"spans": spans, "blocks": {f["name"]: f["block"] for f in frozen["features"]}}


def labels_extra(pids: list[str], target_ok: bool) -> dict:
    lab = M.load_table(M.LABELS)
    out = {"examiner": np.array([lab[p]["examiner"] for p in pids])}
    if target_ok:
        out["rrb"] = np.array([M._num(lab[p]["rrb"]) for p in pids])
        out["items"] = {it: np.array([M._num(lab[p].get(it)) for p in pids]) for it in ITEMS if it in lab[pids[0]]}
    else:
        rng = np.random.default_rng(11)
        out["rrb"] = rng.normal(size=len(pids))
        out["items"] = {it: rng.integers(0, 3, len(pids)).astype(float) for it in ITEMS}
    return out


# ------------------------------------------------------------------ (a) univariate map with the family-wise line
def stage_univariate(D: dict, y: np.ndarray, perms: np.ndarray, nboot: int) -> dict:
    """perms: (B, n) permutation indices shared by all cells."""
    t0 = time.time()
    cells = []
    absmat = {}                                   # span -> (B, n_cells) |rho| under permutation
    for span in SPANS_A:
        sp = D["spans"][span]
        if len(sp["idx"]) < M.OUTER_FOLDS + 5:
            continue
        ya = y[sp["idx"]]
        C = impute_median(sp["cov"])
        amat = []
        for j, name in enumerate(sp["names"]):
            x = sp["X"][:, j]
            ok = np.isfinite(x)
            n = int(ok.sum())
            pr, raw, _ = partial_rho(x, ya, C)
            cell = {"span": span, "feature": name, "block": D["blocks"][name], "n": n, "rho_partial": pr, "rho_raw": raw}
            if n >= MIN_N_CELL and np.isfinite(pr):
                Z = np.column_stack([np.ones(n), C[ok]])
                P = np.eye(n) - Z @ np.linalg.pinv(Z)                 # residual-maker, symmetric
                ex = P @ rankdata(x[ok])
                exn = ex / np.sqrt((ex ** 2).sum())
                Yp = y[perms[:, sp["idx"][ok]]]                          # (B, n) permuted SA over this cell's children
                RY = rankdata(Yp, axis=1) @ P                            # residualised ranks (P symmetric)
                num = RY @ exn
                den = np.sqrt((RY ** 2).sum(1))
                r = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
                amat.append(np.abs(r))
                cell["ci_lo"], cell["ci_hi"] = cell_boot_ci(x, ya, C, nboot, seed=seed_of("cell", span, name))
            else:
                amat.append(np.zeros(perms.shape[0]))
                cell["ci_lo"], cell["ci_hi"] = np.nan, np.nan
            cells.append(cell)
        absmat[span] = np.array(amat).T if amat else np.zeros((perms.shape[0], 0))
    # family-wise lines
    act_spans = [s for s in ACTIVITIES if s in absmat]
    max_all = np.max(np.concatenate([absmat[s] for s in act_spans], axis=1), axis=1)        # (B,)
    line_all = float(np.percentile(max_all, 95))
    lines_span = {s: float(np.percentile(absmat[s].max(1), 95)) for s in absmat if absmat[s].shape[1]}
    for c in cells:
        a = abs(c["rho_partial"]) if np.isfinite(c["rho_partial"]) else np.nan
        if c["span"] in act_spans:
            c["p_fwer_550"] = float((np.sum(max_all >= a) + 1) / (len(max_all) + 1)) if np.isfinite(a) else np.nan
        else:
            c["p_fwer_550"] = np.nan
        mx = absmat[c["span"]].max(1)
        c["p_fwer_span"] = float((np.sum(mx >= a) + 1) / (len(mx) + 1)) if np.isfinite(a) else np.nan
        c["above_line_550"] = bool(np.isfinite(a) and a > line_all and c["span"] in act_spans)
    return {"cells": cells, "line_550": line_all, "line_550_q99": float(np.percentile(max_all, 99)),
            "lines_span": lines_span, "n_perm": int(perms.shape[0]), "max_null": max_all, "absmat": absmat,
            "elapsed_s": round(time.time() - t0, 1)}


def lines_by_subset(uni: dict) -> dict:
    """Post-hoc, descriptive (added 2026-10-25 after the first run showed the 550-cell line at 0.55): the same family-wise
    line computed over sub-families of cells, by the number of children a cell rests on and by block, to show how much of
    the line is set by the small-n cells. The naming rule (PLAN_v2 section 5.1) still uses the 550-cell line."""
    out = {}
    act = [s for s in ACTIVITIES if s in uni["absmat"]]
    cells = [c for c in uni["cells"] if c["span"] in act]
    cols = {s: [c for c in uni["cells"] if c["span"] == s] for s in act}
    def line(pred) -> dict:
        mats = []
        k = 0
        for s in act:
            keep = [j for j, c in enumerate(cols[s]) if pred(c)]
            if keep:
                mats.append(uni["absmat"][s][:, keep])
                k += len(keep)
        if not mats:
            return {"n_cells": 0}
        mx = np.max(np.concatenate(mats, axis=1), axis=1)
        return {"n_cells": k, "q95": float(np.percentile(mx, 95)), "q99": float(np.percentile(mx, 99))}
    for nmin in (30, 40, 50, 55):
        out[f"n_ge_{nmin}"] = line(lambda c, nmin=nmin: c["n"] >= nmin and np.isfinite(c["rho_partial"]))
    for b in M.BLOCKS:
        out[f"block_{b}"] = line(lambda c, b=b: c["block"] == b and np.isfinite(c["rho_partial"]))
    out["cells_by_n"] = {f"n_ge_{nmin}": int(sum(1 for c in cells if c["n"] >= nmin and np.isfinite(c["rho_partial"]))) for nmin in (30, 40, 50, 55)}
    return out


# ------------------------------------------------------------------ (b) ridge weights (refit with the same seeds)
def ridge_predict_w(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int) -> tuple[np.ndarray, float, np.ndarray, float]:
    """frontiers_map_v2.ridge_predict, returning also the standardised weights and the chosen penalty."""
    Xtr, Xte = M._prep(Xtr, Xte)
    yb = float(ytr.mean())
    yc = ytr - yb
    n = len(ytr)
    perm = np.random.default_rng(seed).permutation(n)
    sse = np.zeros(len(M.ALPHAS))
    for te in np.array_split(perm, M.INNER_FOLDS):
        tr = np.setdiff1d(perm, te)
        ym = yc[tr].mean()
        U, s, Vt = np.linalg.svd(Xtr[tr], full_matrices=False)
        Uy = U.T @ (yc[tr] - ym)
        W = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + M.ALPHAS[None, :])) * Uy[:, None])
        pred = Xtr[te] @ W + ym
        sse += ((yc[te][:, None] - pred) ** 2).sum(0)
    a = int(np.argmin(sse))
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    w = Vt.T @ ((s / (s ** 2 + M.ALPHAS[a])) * (U.T @ yc))
    return Xte @ w + yb, yb, w, float(M.ALPHAS[a])


def cv_weights(X: np.ndarray, y: np.ndarray, repeats: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    n = len(y)
    yex = np.zeros(n)
    W, alphas = [], []
    for r in range(repeats):
        perm = np.random.default_rng(M.FOLD_SEED + r).permutation(n)
        for te in np.array_split(perm, M.OUTER_FOLDS):
            tr = np.setdiff1d(perm, te)
            p, m, w, a = ridge_predict_w(X[tr], y[tr], X[te], seed=M.FOLD_SEED + r)
            yex[te] += p - m
            W.append(w)
            alphas.append(a)
    return yex / repeats, np.array(W), alphas


def stage_weights(D: dict, y: np.ndarray, repeats: int, saved_pred: Path | None) -> dict:
    t0 = time.time()
    saved = {}
    if saved_pred and saved_pred.exists():
        with open(saved_pred, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for act in ACTIVITIES:
            col = f"yhat_{act}"
            if rows and col in rows[0]:
                saved[act] = np.array([M._num(r[col]) for r in rows])
    out, check = [], {}
    for act in ACTIVITIES:
        sp = D["spans"][act]
        if len(sp["idx"]) < M.OUTER_FOLDS + 5:
            continue
        X = M.design(D, act, M.BLOCKS)
        yex, W, alphas = cv_weights(X, y[sp["idx"]], repeats)
        if act in saved:
            s = saved[act][sp["idx"]]
            ok = np.isfinite(s)
            check[act] = float(np.max(np.abs(s[ok] - yex[ok]))) if ok.any() else np.nan
        names = [*sp["names"], *[f"cov_{k}" for k in ("age", "sex", "E2", "E3", "noise", "child_shoulder", "examiner_shoulder", "span_len")]]
        for j, name in enumerate(names):
            w = W[:, j]
            out.append({"span": act, "feature": name, "block": D["blocks"].get(name, "covariate"), "w_mean": float(w.mean()),
                        "w_sd": float(w.std()), "sign_consistency": float(max((w > 0).mean(), (w < 0).mean())),
                        "abs_rank_mean": float(np.mean([rankdata(-np.abs(Wr))[j] for Wr in W])),
                        "alpha_median": float(np.median(alphas))})
    return {"rows": out, "reproduction_max_abs_diff": check, "elapsed_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ (c) ablation (parallel over models)
G: dict = {}


def _pooled_rho(blocks: list[str], y: np.ndarray, D: dict, repeats: int) -> tuple[float, dict, np.ndarray]:
    yh, per = M.pooled(D, y, blocks, repeats)
    return M.rho(yh, y), per, yh


def _ablation_worker(task: tuple[str, list[str] | None]) -> tuple[str, np.ndarray, dict]:
    label, blocks = task
    yh, per = M.pooled(G["D"], G["y"], blocks, G["repeats"])
    return label, yh, {a: per[a] for a in per}


def stage_ablation(D: dict, y: np.ndarray, repeats: int, workers: int, nboot: int) -> dict:
    global G
    G = {"D": D, "y": y, "repeats": repeats}
    t0 = time.time()
    tasks = [("all", M.BLOCKS), ("child_only", M.CHILD_BLOCKS),
             ("examiner_only", ["examiner_M", "examiner_F", "examiner_V"]), ("I_only", ["I"]),
             ("without_child", [b for b in M.BLOCKS if b not in M.CHILD_BLOCKS]),
             ("without_examiner", [b for b in M.BLOCKS if not b.startswith("examiner")]),
             ("without_I", [b for b in M.BLOCKS if b != "I"]), ("covariates_only", None)]
    tasks += [(f"without_{b}", [bb for bb in M.BLOCKS if bb != b]) for b in M.BLOCKS]
    with Pool(min(workers, len(tasks))) as pool:
        res = pool.map(_ablation_worker, tasks)
    preds = {label: (yh, per) for label, yh, per in res}
    n = len(y)
    rows = []
    yh_all, per_all = preds["all"]
    for label, (yh, per) in preds.items():
        r_pool = M.rho(yh, y)
        drop = M.rho(yh_all, y) - r_pool
        ci = boot_ci(lambda ix: M.rho(yh_all[ix], y[ix]) - M.rho(yh[ix], y[ix]), n, nboot)
        rows.append({"span": "activity_wise", "model": label, "rho_cv": r_pool, "ci": boot_ci(lambda ix: M.rho(yh[ix], y[ix]), n, nboot),
                     "drop_from_all": drop, "drop_ci": ci})
        for act in ACTIVITIES:
            if act not in per:
                continue
            ra = M.rho(per[act], y)
            rows.append({"span": act, "model": label, "rho_cv": ra, "ci": boot_ci(lambda ix: M.rho(per[act][ix], y[ix]), n, nboot),
                         "drop_from_all": M.rho(per_all[act], y) - ra,
                         "drop_ci": boot_ci(lambda ix: M.rho(per_all[act][ix], y[ix]) - M.rho(per[act][ix], y[ix]), n, nboot)})
    return {"rows": rows, "elapsed_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ (d) stability selection
def _lasso_path(X: np.ndarray, y: np.ndarray, alphas=None, n_alphas: int = 100, eps: float = 1e-3):
    from sklearn.linear_model import lasso_path
    if alphas is None:
        a, coefs, _ = lasso_path(X, y, n_alphas=n_alphas, eps=eps, max_iter=5000, tol=1e-4)
    else:
        a, coefs, _ = lasso_path(X, y, alphas=alphas, max_iter=5000, tol=1e-4)
    return a, coefs


def _prep_resid(X: np.ndarray, y: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute, partial out [1, C] from X and y, standardise X. Returns (Xs, yr, keep mask of non-constant columns)."""
    Xi, Ci = impute_median(X), impute_median(C)
    Z = np.column_stack([np.ones(len(y)), Ci])
    Xr, yr = residualise(Xi, Z), residualise(y[:, None], Z)[:, 0]
    sd = Xr.std(0)
    keep = sd > 1e-12
    Xs = np.zeros_like(Xr)
    Xs[:, keep] = Xr[:, keep] / sd[keep]
    return Xs, yr, keep


def selected_set(X: np.ndarray, y: np.ndarray, C: np.ndarray, q: int) -> np.ndarray:
    """Boolean vector: features in the lasso path's last point with <= q non-zero coefficients (covariates partialled out)."""
    Xs, yr, keep = _prep_resid(X, y, C)
    if keep.sum() == 0 or yr.std() == 0:
        return np.zeros(X.shape[1], bool)
    _, coefs = _lasso_path(Xs[:, keep], yr)
    nnz = (coefs != 0).sum(0)
    ok = np.flatnonzero(nnz <= q)
    k = ok[-1] if len(ok) else 0
    sel = np.zeros(X.shape[1], bool)
    sel[np.flatnonzero(keep)[coefs[:, k] != 0]] = True
    return sel


def stability_pi(X: np.ndarray, y: np.ndarray, C: np.ndarray, n_pairs: int, q: int, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    m = len(y)
    half = m // 2
    cnt = np.zeros(X.shape[1])
    sizes = []
    for _ in range(n_pairs):
        perm = rng.permutation(m)
        for part in (perm[:half], perm[half:2 * half]):
            s = selected_set(X[part], y[part], C[part], q)
            cnt += s
            sizes.append(int(s.sum()))
    return cnt / (2 * n_pairs), float(np.mean(sizes))


def _stab_null_worker(task: tuple[str, int]) -> tuple[str, int, float]:
    span, b = task
    sp = G["D"]["spans"][span]
    yp = G["y"][G["perms"][b]][sp["idx"]]
    pi, _ = stability_pi(sp["X"], yp, sp["cov"], G["n_pairs"], Q_SEL, seed=seed_of("stab_null", span, b))
    return span, b, float(pi.max()) if len(pi) else np.nan


def stage_stability(D: dict, y: np.ndarray, perms: np.ndarray, n_pairs: int, n_null: int, workers: int) -> dict:
    global G
    t0 = time.time()
    rows, per_span = [], {}
    for span in SPANS_A:
        sp = D["spans"][span]
        if len(sp["idx"]) < M.OUTER_FOLDS + 5:
            continue
        pi, qbar = stability_pi(sp["X"], y[sp["idx"]], sp["cov"], n_pairs, Q_SEL, seed=seed_of("stab", span))
        p = len(sp["names"])
        bound = (qbar ** 2) / ((2 * PI_STABLE - 1) * p) if p else np.nan
        bound_nominal = (Q_SEL ** 2) / ((2 * PI_STABLE - 1) * p) if p else np.nan
        per_span[span] = {"q_mean_selected": qbar, "p": p, "bound_expected_false_at_pi": bound, "bound_nominal_q5": bound_nominal,
                          "n_stable": int((pi >= PI_STABLE).sum()), "max_pi": float(pi.max()) if len(pi) else np.nan}
        for j, name in enumerate(sp["names"]):
            rows.append({"span": span, "feature": name, "block": D["blocks"][name], "pi": float(pi[j]), "stable": bool(pi[j] >= PI_STABLE)})
    # empirical null of max pi
    G = {"D": D, "y": y, "perms": perms, "n_pairs": n_pairs}
    tasks = [(s, b) for s in per_span for b in range(min(n_null, perms.shape[0]))]
    null = {s: [] for s in per_span}
    if tasks:
        with Pool(workers) as pool:
            for s, b, v in pool.imap_unordered(_stab_null_worker, tasks, chunksize=4):
                null[s].append(v)
    for s in per_span:
        v = np.array(null[s], float)
        v = v[np.isfinite(v)]
        per_span[s]["null_max_pi_q95"] = float(np.percentile(v, 95)) if len(v) else np.nan
        per_span[s]["null_max_pi_mean"] = float(v.mean()) if len(v) else np.nan
        per_span[s]["null_frac_any_stable"] = float((v >= PI_STABLE).mean()) if len(v) else np.nan
        per_span[s]["n_null"] = int(len(v))
    return {"rows": rows, "per_span": per_span, "q": Q_SEL, "pi_threshold": PI_STABLE, "n_pairs": n_pairs,
            "null_max_pi": {s: null[s] for s in null}, "elapsed_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ (e) sparse nested CV
def sparse_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int, max_nnz: int | None, ncov: int = NCOV):
    """OLS on the covariates + lasso on the covariate-residualised features; lambda by inner 5-fold CV on the training part.

    Returns (test prediction, training mean, number of non-zero coefficients).
    """
    Ftr, Ctr = Xtr[:, :-ncov], Xtr[:, -ncov:]
    Fte, Cte = Xte[:, :-ncov], Xte[:, -ncov:]
    yb = float(ytr.mean())
    medF, medC = np.nanmedian(Ftr, 0), np.nanmedian(Ctr, 0)
    medF, medC = np.where(np.isfinite(medF), medF, 0.0), np.where(np.isfinite(medC), medC, 0.0)
    Ftr, Fte = np.where(np.isnan(Ftr), medF, Ftr), np.where(np.isnan(Fte), medF, Fte)
    Ctr, Cte = np.where(np.isnan(Ctr), medC, Ctr), np.where(np.isnan(Cte), medC, Cte)
    Ztr, Zte = np.column_stack([np.ones(len(ytr)), Ctr]), np.column_stack([np.ones(len(Xte)), Cte])
    beta, *_ = np.linalg.lstsq(Ztr, ytr, rcond=None)
    rtr = ytr - Ztr @ beta
    Bf, *_ = np.linalg.lstsq(Ztr, Ftr, rcond=None)
    Rtr, Rte = Ftr - Ztr @ Bf, Fte - Zte @ Bf
    mu, sd = Rtr.mean(0), Rtr.std(0)
    keep = sd > 1e-12
    Rtr, Rte = (Rtr[:, keep] - mu[keep]) / sd[keep], (Rte[:, keep] - mu[keep]) / sd[keep]
    if keep.sum() == 0 or rtr.std() == 0:
        return Zte @ beta, yb, 0
    n = len(rtr)
    rc = rtr - rtr.mean()
    amax = np.max(np.abs(Rtr.T @ rc)) / n
    alphas = amax * np.logspace(0, -2, 30)        # lambda_max .. lambda_max/100: below that the p > n fits are dense and slow
    perm = np.random.default_rng(seed).permutation(n)
    sse = np.zeros(len(alphas))
    for te in np.array_split(perm, M.INNER_FOLDS):
        tr = np.setdiff1d(perm, te)
        ym = rc[tr].mean()
        _, coefs = _lasso_path(Rtr[tr], rc[tr] - ym, alphas=alphas)
        pred = Rtr[te] @ coefs + ym
        sse += ((rc[te][:, None] - pred) ** 2).sum(0)
    _, coefs_full = _lasso_path(Rtr, rc, alphas=alphas)
    nnz = (coefs_full != 0).sum(0)
    cand = np.arange(len(alphas)) if max_nnz is None else np.flatnonzero(nnz <= max_nnz)
    if len(cand) == 0:
        cand = np.array([0])
    k = cand[np.argmin(sse[cand])]
    w = coefs_full[:, k]
    return Zte @ beta + rtr.mean() + Rte @ w, yb, int((w != 0).sum())


def cv_sparse(X: np.ndarray, y: np.ndarray, repeats: int, max_nnz: int | None) -> tuple[np.ndarray, np.ndarray, float]:
    n = len(y)
    yhat, yex, nnzs = np.zeros(n), np.zeros(n), []
    for r in range(repeats):
        perm = np.random.default_rng(M.FOLD_SEED + r).permutation(n)
        for te in np.array_split(perm, M.OUTER_FOLDS):
            tr = np.setdiff1d(perm, te)
            p, m, k = sparse_predict(X[tr], y[tr], X[te], seed=M.FOLD_SEED + r, max_nnz=max_nnz)
            yhat[te] += p
            yex[te] += p - m
            nnzs.append(k)
    return yhat / repeats, yex / repeats, float(np.median(nnzs))


def pooled_sparse(D: dict, y: np.ndarray, repeats: int, max_nnz: int | None) -> tuple[np.ndarray, dict, dict]:
    n = len(y)
    acc, cnt, per, nnz = np.zeros(n), np.zeros(n), {}, {}
    for act in ACTIVITIES:
        sp = D["spans"][act]
        if len(sp["idx"]) < M.OUTER_FOLDS + 5:
            continue
        X = M.design(D, act, M.BLOCKS)
        _, yex, k = cv_sparse(X, y[sp["idx"]], repeats, max_nnz)
        full = np.full(n, np.nan)
        full[sp["idx"]] = yex
        per[act], nnz[act] = full, k
        acc[sp["idx"]] += yex
        cnt[sp["idx"]] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan), per, nnz


def _sparse_null_worker(b: int) -> float:
    yp = G["y"][G["perms"][b]]
    yh, _, _ = pooled_sparse(G["D"], yp, G["repeats"], None)
    return M.rho(yh, yp)


def stage_sparse(D: dict, y: np.ndarray, perms: np.ndarray, repeats: int, n_null: int, workers: int, nboot: int,
                 ridge_pooled: np.ndarray, ridge_per: dict) -> dict:
    global G
    t0 = time.time()
    n = len(y)
    res = {"models": {}}
    for label, mx in (("lasso_cv", None), ("lasso_max5", Q_SEL)):
        yh, per, nnz = pooled_sparse(D, y, repeats, mx)
        r = M.rho(yh, y)
        res["models"][label] = {"rho_cv": r, "ci": boot_ci(lambda ix: M.rho(yh[ix], y[ix]), n, nboot),
                                "diff_from_ridge": r - M.rho(ridge_pooled, y),
                                "diff_ci": boot_ci(lambda ix: M.rho(yh[ix], y[ix]) - M.rho(ridge_pooled[ix], y[ix]), n, nboot),
                                "per_activity": {}}
        for act in per:
            ra = M.rho(per[act], y)
            res["models"][label]["per_activity"][act] = {
                "rho_cv": ra, "ci": boot_ci(lambda ix: M.rho(per[act][ix], y[ix]), n, nboot), "median_nnz": nnz[act],
                "diff_from_ridge": ra - M.rho(ridge_per[act], y) if act in ridge_per else np.nan,
                "diff_ci": boot_ci(lambda ix: M.rho(per[act][ix], y[ix]) - M.rho(ridge_per[act][ix], y[ix]), n, nboot) if act in ridge_per else (np.nan, np.nan)}
        res["models"][label]["pred"] = yh
    G = {"D": D, "y": y, "perms": perms, "repeats": repeats}
    nb = min(n_null, perms.shape[0])
    null = []
    if nb:
        with Pool(workers) as pool:
            null = pool.map(_sparse_null_worker, list(range(nb)), chunksize=max(1, nb // (workers * 4)))
    null = np.array([v for v in null if np.isfinite(v)], float)
    obs = res["models"]["lasso_cv"]["rho_cv"]
    res["null_lasso_cv"] = {"n": int(len(null)), "mean": float(null.mean()) if len(null) else np.nan,
                            "q95": float(np.percentile(null, 95)) if len(null) else np.nan,
                            "p_one_sided": float((np.sum(null >= obs) + 1) / (len(null) + 1)) if len(null) else np.nan}
    res["null_values"] = null
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ (f) split half and first 60 s
def stage_splithalf(D: dict, D1: dict, D2: dict, D60: dict, y: np.ndarray, repeats: int, nboot: int) -> dict:
    t0 = time.time()
    rows = []
    for act in ACTIVITIES:
        s1, s2, s60 = D1["spans"][act], D2["spans"][act], D60["spans"][act]
        common = np.intersect1d(s1["idx"], s2["idx"])
        p1 = {i: k for k, i in enumerate(s1["idx"])}
        p2 = {i: k for k, i in enumerate(s2["idx"])}
        p60 = {i: k for k, i in enumerate(s60["idx"])}
        names = sorted(set(s1["names"]) & set(s2["names"]))
        for name in names:
            j1, j2 = s1["names"].index(name), s2["names"].index(name)
            a = np.array([s1["X"][p1[i], j1] for i in common])
            b = np.array([s2["X"][p2[i], j2] for i in common])
            ok = np.isfinite(a) & np.isfinite(b)
            C1 = np.array([s1["cov"][p1[i]] for i in common])
            C2 = np.array([s2["cov"][p2[i]] for i in common])
            r1 = partial_rho(a, y[common], C1)[0]
            r2 = partial_rho(b, y[common], C2)[0]
            row = {"span": act, "feature": name, "block": D["blocks"][name], "n_both": int(ok.sum()),
                   "icc_halves": icc_a1(a[ok], b[ok]) if ok.sum() >= 5 else np.nan,
                   "spearman_halves": spearman(a, b), "rho_partial_half1": r1, "rho_partial_half2": r2}
            if name in s60["names"] and len(s60["idx"]):
                j60 = s60["names"].index(name)
                x60 = s60["X"][:, j60]
                row["n_first60"] = int(np.isfinite(x60).sum())
                row["rho_partial_first60"] = partial_rho(x60, y[s60["idx"]], s60["cov"])[0]
            else:
                row["n_first60"], row["rho_partial_first60"] = 0, np.nan
            rows.append(row)
    # ridge on the first 60 s
    yh60, per60 = M.pooled(D60, y, M.BLOCKS, repeats)
    n = len(y)
    ridge60 = {"activity_wise": {"rho_cv": M.rho(yh60, y), "ci": boot_ci(lambda ix: M.rho(yh60[ix], y[ix]), n, nboot),
                                 "n": int(np.isfinite(yh60).sum())}}
    for act in per60:
        ridge60[act] = {"rho_cv": M.rho(per60[act], y), "ci": boot_ci(lambda ix: M.rho(per60[act][ix], y[ix]), n, nboot),
                        "n": int(np.isfinite(per60[act]).sum()), "n_features": len(D60["spans"][act]["names"])}
    return {"rows": rows, "ridge_first60": ridge60, "elapsed_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ (g)-(j) checks on the named features
def named_checks(D: dict, y: np.ndarray, named: list[dict], extra: dict, nboot: int) -> dict:
    ex = extra["examiner"]
    rows_ex, rows_disc, rows_items = [], [], []
    for c in named:
        sp = D["spans"][c["span"]]
        j = sp["names"].index(c["feature"])
        x, ya, C = sp["X"][:, j], y[sp["idx"]], sp["cov"]
        exa = ex[sp["idx"]]
        row = {"span": c["span"], "feature": c["feature"], "rho_partial": c["rho_partial"]}
        # raw Spearman for these checks: the 8-covariate partial correlation is undefined on the small subsets
        # (within one examiner 10-28 children); the question here is whether the sign survives, not its adjusted size
        for e in sorted(set(ex)):
            keep = exa != e
            row[f"without_{e}_raw"] = spearman(x[keep], ya[keep]) if keep.sum() >= 10 else np.nan
            row[f"without_{e}_partial"] = partial_rho(x[keep], ya[keep], C[keep])[0] if keep.sum() >= MIN_N_CELL else np.nan
            within = exa == e
            row[f"within_{e}_n"] = int(within.sum())
            row[f"within_{e}_raw"] = spearman(x[within], ya[within]) if within.sum() >= 8 else np.nan
        vals = [row[f"without_{e}_raw"] for e in sorted(set(ex))]
        row["sign_stable_without_any_examiner"] = bool(np.all(np.sign([v for v in vals if np.isfinite(v)]) == np.sign(c["rho_raw"])))
        rows_ex.append(row)
        rrb = extra["rrb"][sp["idx"]]
        pr_rrb, raw_rrb, n_rrb = partial_rho(x, rrb, C)
        rows_disc.append({"span": c["span"], "feature": c["feature"], "rho_partial_SA": c["rho_partial"], "rho_partial_RRB": pr_rrb,
                          "rho_raw_RRB": raw_rrb, "n_RRB": n_rrb,
                          "ci_RRB": cell_boot_ci(x, rrb, C, nboot, seed=5), "specific_to_SA": bool(abs(pr_rrb) < abs(c["rho_partial"]))})
        it_row = {"span": c["span"], "feature": c["feature"]}
        for it, v in extra["items"].items():
            it_row[it] = spearman(x, v[sp["idx"]])
        rows_items.append(it_row)
    return {"examiner": rows_ex, "discriminant": rows_disc, "items": rows_items}


# ------------------------------------------------------------------ figures
def _font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    return plt


def heatmap_features(uni: dict, stab: dict, order: list[tuple[str, str]], path: Path) -> None:
    try:
        plt = _font()
    except Exception as exc:  # noqa: BLE001
        print(f"heat map skipped: {exc}")
        return
    spans = [s for s in SPANS_A if any(c["span"] == s for c in uni["cells"])]
    feats = [f for f, _ in order]
    Mx = np.full((len(feats), len(spans)), np.nan)
    above = np.zeros_like(Mx, bool)
    stable = np.zeros_like(Mx, bool)
    look = {(c["span"], c["feature"]): c for c in uni["cells"]}
    pis = {(r["span"], r["feature"]): r for r in stab["rows"]}
    for i, f in enumerate(feats):
        for k, s in enumerate(spans):
            c = look.get((s, f))
            if c:
                Mx[i, k] = c["rho_partial"]
                above[i, k] = c["above_line_550"]
            r = pis.get((s, f))
            if r:
                stable[i, k] = r["stable"]
    fig, ax = plt.subplots(figsize=(10, 15))
    im = ax.imshow(Mx, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(spans)))
    ax.set_xticklabels([("union" if s == "tasks_union" else f"{s[4:]} {TASK_EN[int(s[4:])]}") for s in spans], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f"{f}  [{b}]" for f, b in order], fontsize=6.5)
    for i in range(Mx.shape[0]):
        for k in range(Mx.shape[1]):
            if np.isfinite(Mx[i, k]):
                txt = f"{Mx[i, k]:+.2f}"
                if stable[i, k]:
                    txt += "*"
                ax.text(k, i, txt, ha="center", va="center", fontsize=5.5, fontweight="bold" if above[i, k] else "normal")
            if above[i, k]:
                ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, fill=False, lw=1.5, edgecolor="black"))
    fig.colorbar(im, ax=ax, label="partial Spearman rho with SA (8 covariates removed)", shrink=0.5)
    ax.set_title(f"Feature x activity. Boxed: |rho| above the 550-cell permutation line ({uni['line_550']:.2f}); *: stable in stability selection (pi >= {PI_STABLE})",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def heatmap_items(items_rows: list[dict], path: Path) -> None:
    if not items_rows:
        return
    try:
        plt = _font()
    except Exception as exc:  # noqa: BLE001
        print(f"items heat map skipped: {exc}")
        return
    its = [k for k in items_rows[0] if k not in ("span", "feature")]
    Mx = np.array([[r[it] for it in its] for r in items_rows], float)
    fig, ax = plt.subplots(figsize=(10, max(3, 0.35 * len(items_rows) + 1.5)))
    im = ax.imshow(Mx, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(its)))
    ax.set_xticklabels(its, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(items_rows)))
    ax.set_yticklabels([f"{r['feature']} @ {TASK_EN[int(r['span'][4:])] if r['span'] in ACTIVITIES else r['span']}" for r in items_rows], fontsize=7)
    for i in range(Mx.shape[0]):
        for k in range(Mx.shape[1]):
            if np.isfinite(Mx[i, k]):
                ax.text(k, i, f"{Mx[i, k]:+.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="Spearman rho with the item code", shrink=0.6)
    ax.set_title("Named features against the ADOS-2 items (descriptive)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ output
def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(keys)
        for r in rows:
            w.writerow([_fmt(r.get(k)) for k in keys])


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if np.isfinite(v) else "nan"
    if isinstance(v, (tuple, list)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return v


def fmt_ci(ci) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci and np.isfinite(ci[0]) else "[nan]"


def span_label(s: str) -> str:
    return "union" if s == "tasks_union" else TASK_EN[int(s[4:])]


def summary_md(R: dict, named: list[dict], frozen: dict, target: str) -> str:
    uni, stab, abl, spc, sph, wts = R["univariate"], R["stability"], R["ablation"], R["sparse"], R["splithalf"], R["weights"]
    L = [f"# 地図の特徴の水準（PLAN_v2 §5.1）— {'本計算（SA）' if target == 'sa' else '煙テスト（ダミーの目的変数）'}", "",
         f"- 作成 {time.strftime('%Y-%m-%dT%H:%M:%S%z')}。スクリプト `gen3/scripts/frontiers_map_features_v1.py`。固定した一覧 sha256 `{frozen['_sha256'][:16]}…`。"
         f"規則と閾値は PLAN_v2 §5.1 に先に書いたもの（q = {Q_SEL}、π ≥ {PI_STABLE}、550 セルの最大統計量の 95 百分位）。", ""]
    L += ["## (a) 単変量の地図と偶然の線", "",
          f"- 550 セル（55 特徴 × 10 活動）の |偏順位相関| の最大値の帰無分布（SA の入れ替え {uni['n_perm']} 回）：95 百分位 **{uni['line_550']:.3f}**、99 百分位 {uni['line_550_q99']:.3f}。",
          "- 活動の中だけの線（55 セル）：" + "、".join(f"{span_label(s)} {v:.2f}" for s, v in uni["lines_span"].items()), ""]
    above = [c for c in uni["cells"] if c["above_line_550"]]
    L += [f"- 線を超えたセル：{len(above)} 個", ""]
    if above:
        L += ["| 活動 | 特徴 | 塊 | n | 偏 ρ [95% 区間] | 生 ρ | 族全体の p |", "|---|---|---|---|---|---|---|"]
        for c in sorted(above, key=lambda c: -abs(c["rho_partial"])):
            L.append(f"| {span_label(c['span'])} | `{c['feature']}` | {c['block']} | {c['n']} | {c['rho_partial']:+.3f} {fmt_ci((c['ci_lo'], c['ci_hi']))} | {c['rho_raw']:+.3f} | {c['p_fwer_550']:.4f} |")
        L.append("")
    L += ["## (d) 安定選択", "",
          "| 活動 | p | 選ばれた数の平均 | 安定な特徴数 | max π | 帰無の max π の 95 百分位 | 帰無で安定が出た割合 | 誤選択数の上界 (q=5) |", "|---|---|---|---|---|---|---|---|"]
    for s, v in stab["per_span"].items():
        L.append(f"| {span_label(s)} | {v['p']} | {v['q_mean_selected']:.2f} | {v['n_stable']} | {v['max_pi']:.2f} | {v['null_max_pi_q95']:.2f} | {v['null_frac_any_stable']:.3f} | {v['bound_nominal_q5']:.2f} |")
    L.append("")
    stable = [r for r in stab["rows"] if r["stable"]]
    if stable:
        L += ["安定な特徴（π ≥ 0.75）：", ""]
        for r in sorted(stable, key=lambda r: (r["span"], -r["pi"])):
            L.append(f"- {span_label(r['span'])}: `{r['feature']}` ({r['block']}) π = {r['pi']:.2f}")
        L.append("")
    L += ["## 名指しできる特徴（線を超えた、または安定）とその検査", ""]
    if named:
        L += ["| 活動 | 特徴 | 塊 | 偏 ρ [区間] | 生 ρ | π | 前半/後半 ICC | 前半 ρ / 後半 ρ / 最初の 60 s ρ | 検査者抜き 生 ρ（E1/E2/E3） | 検査者の中 生 ρ（E1/E2/E3） | RRB との偏 ρ | 重みの符号一致 | 検証の段 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in named:
            L.append(f"| {span_label(c['span'])} | `{c['feature']}` | {c['block']} | {c['rho_partial']:+.2f} {fmt_ci((c['ci_lo'], c['ci_hi']))} | {c['rho_raw']:+.2f} | {c['pi']:.2f} | "
                     f"{c.get('icc_halves', np.nan):.2f} | {c.get('rho_half1', np.nan):+.2f} / {c.get('rho_half2', np.nan):+.2f} / {c.get('rho_first60', np.nan):+.2f} | "
                     f"{c.get('without_E1_raw', np.nan):+.2f} / {c.get('without_E2_raw', np.nan):+.2f} / {c.get('without_E3_raw', np.nan):+.2f} | "
                     f"{c.get('within_E1_raw', np.nan):+.2f} / {c.get('within_E2_raw', np.nan):+.2f} / {c.get('within_E3_raw', np.nan):+.2f} | {c.get('rho_partial_RRB', np.nan):+.2f} | "
                     f"{c.get('sign_consistency', np.nan):.2f} | {c['validation']} |")
        L.append("")
        gen = [c for c in named if c.get("activities_stable", 0) >= 2]
        L += [f"- 2 活動以上で安定な特徴（活動に一般）：{len({c['feature'] for c in gen})} 個 — " + "、".join(sorted({c['feature'] for c in gen})), ""]
        gz = [c for c in named if c["feature"] in GAZE_FEATURES]
        L += [f"- 視線の族に属する名指し：{len(gz)} 個 → " + ("視線の人手の注釈を必須にする（§5.1 の約束）" if gz else "視線の注釈は必須にならない"), ""]
    else:
        L += ["- 名指しできる特徴なし → 「特徴の水準は n = 59 では決められない」（§5.1 の約束）", ""]
    L += ["## (e) 疎なモデル対リッジ（活動ごとの平均）", "",
          "| モデル | ρ_cv [区間] | リッジとの差 [区間] |", "|---|---|---|"]
    for k, v in spc["models"].items():
        L.append(f"| {k} | {v['rho_cv']:+.3f} {fmt_ci(v['ci'])} | {v['diff_from_ridge']:+.3f} {fmt_ci(v['diff_ci'])} |")
    nl = spc["null_lasso_cv"]
    L += ["", f"- lasso_cv の帰無分布（SA の入れ替え {nl['n']} 回）：平均 {nl['mean']:.3f}、95 百分位 {nl['q95']:.3f}、片側 p = {nl['p_one_sided']:.4f}（副。H1 の判定には使わない）", "",
          "活動ごと（lasso_cv）：", "", "| 活動 | ρ_cv [区間] | 非零の中央値 | リッジとの差 [区間] |", "|---|---|---|---|"]
    for a, v in spc["models"]["lasso_cv"]["per_activity"].items():
        L.append(f"| {span_label(a)} | {v['rho_cv']:+.3f} {fmt_ci(v['ci'])} | {v['median_nnz']:.0f} | {v['diff_from_ridge']:+.3f} {fmt_ci(v['diff_ci'])} |")
    L.append("")
    L += ["## (c) 族と人を抜く（活動ごとの平均）", "", "| モデル | ρ_cv [区間] | 全族からの低下 [区間] |", "|---|---|---|"]
    for r in abl["rows"]:
        if r["span"] == "activity_wise":
            L.append(f"| {r['model']} | {r['rho_cv']:+.3f} {fmt_ci(r['ci'])} | {r['drop_from_all']:+.3f} {fmt_ci(r['drop_ci'])} |")
    L.append("")
    L += ["## (f) 最初の 60 秒だけのリッジ", "", f"- 活動ごとの平均：ρ_cv {sph['ridge_first60']['activity_wise']['rho_cv']:+.3f} {fmt_ci(sph['ridge_first60']['activity_wise']['ci'])}（n {sph['ridge_first60']['activity_wise']['n']}）", ""]
    for a, v in sph["ridge_first60"].items():
        if a != "activity_wise":
            L.append(f"- {span_label(a)}: {v['rho_cv']:+.3f} {fmt_ci(v['ci'])}（n {v['n']}）")
    L.append("")
    L += ["## (b) リッジの再現", "", "- 活動ごとの標本外予測と `map/predictions.csv` の最大の差：" + "、".join(f"{span_label(a)} {v:.2e}" for a, v in wts["reproduction_max_abs_diff"].items()), ""]
    L += ["## 計算時間（秒）", "", "、".join(f"{k} {R[k]['elapsed_s']}" for k in ("univariate", "weights", "ablation", "stability", "sparse", "splithalf")), ""]
    return "\n".join(L)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cohort", type=Path, default=M.COHORT)
    ap.add_argument("--lines-only", action="store_true",
                    help="post-hoc: recompute stage (a) and write lines_by_n.json (family-wise lines over sub-families of cells); nothing else")
    a = ap.parse_args()
    if a.smoke == a.final:
        raise SystemExit("give exactly one of --smoke / --final")
    out = a.out or (OUT_SMOKE if a.smoke else OUT)
    if a.lines_only:
        frozen = M.frozen_set()
        pids = [str(x) for x in yaml.safe_load(a.cohort.read_text(encoding="utf-8"))["participant_ids"]]
        D = M.build(pids, frozen, "dummy" if a.smoke else "sa")
        rng = np.random.default_rng(PERM_SEED)
        n_perm = 300 if a.smoke else N_PERM_UNI
        perms = np.array([rng.permutation(len(D["y"])) for _ in range(n_perm)])
        uni = stage_univariate(D, D["y"], perms, 10)
        res = {"line_550": uni["line_550"], "subsets": lines_by_subset(uni), "n_perm": n_perm,
               "note": "post-hoc descriptive lines over sub-families of cells; the naming rule uses line_550",
               "provenance": provenance([M.FROZEN, M.LABELS, M.RECORDING, a.cohort], params={"version": VERSION, "mode": "lines_only"})}
        out.mkdir(parents=True, exist_ok=True)
        (out / "lines_by_n.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, ensure_ascii=False, default=float))
        return
    if a.final and out.exists() and any(out.glob("summary.json")) and not a.force:
        raise SystemExit(f"{out} already holds the real run; PLAN_v2 says: compute once (use --force to overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    frozen = M.frozen_set()
    pids = [str(x) for x in yaml.safe_load(a.cohort.read_text(encoding="utf-8"))["participant_ids"]]
    target = "dummy" if a.smoke else "sa"
    repeats = 3 if a.smoke else M.REPEATS
    n_perm_uni = 300 if a.smoke else N_PERM_UNI
    n_pairs = 5 if a.smoke else N_PAIRS
    n_null_stab = 8 if a.smoke else N_PERM_STAB
    n_null_sparse = 6 if a.smoke else N_PERM_SPARSE
    boot_cells = 100 if a.smoke else BOOT_CELLS
    boot_named = 300 if a.smoke else BOOT_NAMED
    boot_models = 300 if a.smoke else 10000
    T0 = time.time()
    D = M.build(pids, frozen, target)
    if a.smoke:
        # a dummy target that depends on one feature, so that the "named feature" code path is exercised
        spu = D["spans"]["tasks_union"]
        j = spu["names"].index("child_V_talk_frac")
        x = impute_median(spu["X"][:, [j]])[:, 0]
        ysm = np.full(len(D["y"]), np.nan)
        ysm[spu["idx"]] = 2.0 * (x - x.mean()) / x.std() + np.random.default_rng(3).normal(size=len(x))
        D["y"] = np.where(np.isfinite(ysm), ysm, 0.0)
    y = D["y"]
    D1, D2, D60 = build_suffix(pids, frozen, "half1"), build_suffix(pids, frozen, "half2"), build_suffix(pids, frozen, "first60")
    extra = labels_extra(pids, target_ok=(target == "sa"))
    rng = np.random.default_rng(PERM_SEED)
    perms = np.array([rng.permutation(len(y)) for _ in range(n_perm_uni)])
    print(f"data: n {len(y)}, spans {[(s, len(D['spans'][s]['idx']), len(D['spans'][s]['names'])) for s in SPANS_A]}", flush=True)

    R = {}
    R["univariate"] = stage_univariate(D, y, perms, boot_cells)
    print(f"(a) done {R['univariate']['elapsed_s']} s; line_550 {R['univariate']['line_550']:.3f}", flush=True)
    R["weights"] = stage_weights(D, y, repeats, M.OUT / "predictions.csv" if target == "sa" else None)
    print(f"(b) done {R['weights']['elapsed_s']} s; reproduction {R['weights']['reproduction_max_abs_diff']}", flush=True)
    R["ablation"] = stage_ablation(D, y, repeats, a.workers, boot_models)
    print(f"(c) done {R['ablation']['elapsed_s']} s", flush=True)
    R["stability"] = stage_stability(D, y, perms, n_pairs, n_null_stab, a.workers)
    print(f"(d) done {R['stability']['elapsed_s']} s; stable per span {[(s, v['n_stable']) for s, v in R['stability']['per_span'].items()]}", flush=True)
    ridge_pooled, ridge_per = M.pooled(D, y, M.BLOCKS, repeats)
    R["sparse"] = stage_sparse(D, y, perms, repeats, n_null_sparse, a.workers, boot_models, ridge_pooled, ridge_per)
    print(f"(e) done {R['sparse']['elapsed_s']} s; lasso_cv {R['sparse']['models']['lasso_cv']['rho_cv']:.3f}", flush=True)
    R["splithalf"] = stage_splithalf(D, D1, D2, D60, y, repeats, boot_models)
    print(f"(f) done {R['splithalf']['elapsed_s']} s", flush=True)

    # named features: above the 550 line or stable
    pis = {(r["span"], r["feature"]): r["pi"] for r in R["stability"]["rows"]}
    stable_count = {}
    for r in R["stability"]["rows"]:
        if r["stable"] and r["span"] in ACTIVITIES:
            stable_count[r["feature"]] = stable_count.get(r["feature"], 0) + 1
    sh = {(r["span"], r["feature"]): r for r in R["splithalf"]["rows"]}
    wt = {(r["span"], r["feature"]): r for r in R["weights"]["rows"]}
    cells_by = {(c["span"], c["feature"]): c for c in R["univariate"]["cells"]}
    named = []
    for c in R["univariate"]["cells"]:
        key = (c["span"], c["feature"])
        pi = pis.get(key, np.nan)
        if c["above_line_550"] or (np.isfinite(pi) and pi >= PI_STABLE):
            d = dict(c)
            d["pi"] = pi
            d["named_by"] = ("line" if c["above_line_550"] else "") + ("+" if c["above_line_550"] and pi >= PI_STABLE else "") + ("stable" if pi >= PI_STABLE else "")
            d["activities_stable"] = stable_count.get(c["feature"], 0)
            s = sh.get(key, {})
            d["icc_halves"], d["spearman_halves"] = s.get("icc_halves", np.nan), s.get("spearman_halves", np.nan)
            d["rho_half1"], d["rho_half2"], d["rho_first60"] = s.get("rho_partial_half1", np.nan), s.get("rho_partial_half2", np.nan), s.get("rho_partial_first60", np.nan)
            w = wt.get(key, {})
            d["w_mean"], d["sign_consistency"] = w.get("w_mean", np.nan), w.get("sign_consistency", np.nan)
            d["validation"] = validation_text(c["feature"])
            # sign consistency across activities where |rho| >= 0.2
            others = [cells_by[(s2, c["feature"])]["rho_partial"] for s2 in ACTIVITIES if (s2, c["feature"]) in cells_by
                      and np.isfinite(cells_by[(s2, c["feature"])]["rho_partial"]) and abs(cells_by[(s2, c["feature"])]["rho_partial"]) >= 0.2]
            d["n_activities_abs_rho_ge_0.2"] = len(others)
            d["same_sign_across_activities"] = bool(len(others) and all(np.sign(o) == np.sign(c["rho_partial"]) for o in others))
            d["activity_specific"] = bool(d["activities_stable"] <= 1 and len(others) <= 1)
            named.append(d)
    # 10,000-resample intervals for named cells
    for d in named:
        sp = D["spans"][d["span"]]
        j = sp["names"].index(d["feature"])
        d["ci_lo"], d["ci_hi"] = cell_boot_ci(sp["X"][:, j], y[sp["idx"]], sp["cov"], boot_named, seed=seed_of("named", d["span"], d["feature"]))
    chk = named_checks(D, y, named, extra, boot_named) if named else {"examiner": [], "discriminant": [], "items": []}
    exm = {(r["span"], r["feature"]): r for r in chk["examiner"]}
    dsc = {(r["span"], r["feature"]): r for r in chk["discriminant"]}
    for d in named:
        key = (d["span"], d["feature"])
        for k, v in exm.get(key, {}).items():
            if k not in ("span", "feature", "rho_partial"):
                d[k] = v
        d["rho_partial_RRB"] = dsc.get(key, {}).get("rho_partial_RRB", np.nan)
        d["specific_to_SA"] = dsc.get(key, {}).get("specific_to_SA", None)
    named.sort(key=lambda d: (-abs(d["rho_partial"]) if np.isfinite(d["rho_partial"]) else 0))

    # files
    write_tsv(out / "univariate.tsv", R["univariate"]["cells"])
    write_tsv(out / "ridge_weights.tsv", R["weights"]["rows"])
    write_tsv(out / "ablation.tsv", R["ablation"]["rows"])
    write_tsv(out / "stability.tsv", R["stability"]["rows"])
    write_tsv(out / "split_half.tsv", R["splithalf"]["rows"])
    write_tsv(out / "named_features.tsv", named)
    write_tsv(out / "examiner.tsv", chk["examiner"])
    write_tsv(out / "discriminant.tsv", chk["discriminant"])
    write_tsv(out / "items.tsv", chk["items"])
    sparse_rows = []
    for k, v in R["sparse"]["models"].items():
        sparse_rows.append({"span": "activity_wise", "model": k, "rho_cv": v["rho_cv"], "ci": v["ci"], "diff_from_ridge": v["diff_from_ridge"], "diff_ci": v["diff_ci"]})
        for act, w in v["per_activity"].items():
            sparse_rows.append({"span": act, "model": k, "rho_cv": w["rho_cv"], "ci": w["ci"], "diff_from_ridge": w["diff_from_ridge"], "diff_ci": w["diff_ci"], "median_nnz": w["median_nnz"]})
    write_tsv(out / "sparse_cv.tsv", sparse_rows)
    np.save(out / "univariate_max_null.npy", R["univariate"]["max_null"])
    np.save(out / "sparse_null.npy", R["sparse"]["null_values"])
    order = [(f["name"], f["block"]) for f in frozen["features"]]
    heatmap_features(R["univariate"], R["stability"], order, out / "heatmap_features.png")
    heatmap_items(chk["items"], out / "heatmap_items.png")
    (out / "summary.md").write_text(summary_md(R, named, frozen, target), encoding="utf-8")

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k not in ("max_null", "null_values", "pred", "null_max_pi")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return o
    summary = {"version": VERSION, "target": target, "n": int(len(y)), "repeats": repeats, "rules": {"q": Q_SEL, "pi_stable": PI_STABLE, "n_pairs": n_pairs,
               "n_perm_univariate": n_perm_uni, "n_null_stability": n_null_stab, "n_null_sparse": n_null_sparse, "boot_cells": boot_cells, "boot_named": boot_named},
               "line_550": R["univariate"]["line_550"], "lines_span": R["univariate"]["lines_span"], "named": clean(named),
               "stability_per_span": clean(R["stability"]["per_span"]), "sparse": clean(R["sparse"]), "ridge_first60": clean(R["splithalf"]["ridge_first60"]),
               "ablation_activity_wise": clean([r for r in R["ablation"]["rows"] if r["span"] == "activity_wise"]),
               "reproduction_max_abs_diff": R["weights"]["reproduction_max_abs_diff"],
               "elapsed_s": {k: R[k]["elapsed_s"] for k in R}, "total_elapsed_s": round(time.time() - T0, 1),
               "frozen_sha256": frozen["_sha256"],
               "provenance": provenance([M.FROZEN, M.LABELS, M.RECORDING, a.cohort], params={"version": VERSION, "target": target, "repeats": repeats,
                                                                                            "fold_seed": M.FOLD_SEED, "perm_seed": PERM_SEED}, packages=("scikit-learn",))}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"wrote {out} in {summary['total_elapsed_s']} s; named {len(named)}", flush=True)


if __name__ == "__main__":
    main()
