"""Pre-specified additional analyses of the Frontiers manuscript's five pairs (PLAN_v1 sections 4.3, 4.4, 4.6, 9; PLAN_v2
section 3), run once after the cohort and the frozen feature set are fixed. Reads the SA score only with --final.

Analyses (every estimate with a 10,000-resample child bootstrap interval unless stated):
  rq3        pooled specificity statistic Delta-bar of the five pairs and its within-child activity-label permutation
             test (10,000; one-sided). Sensitivity: |z| version; all ten activities as non-designated.
  adjust     rank partial correlations of the five pairs: none / recording conditions / recording + length + age + sex +
             examiner + A-1 + E-1; and the alternative target SA minus A-7.
  old_vs_new rho of the five pairs and of the 4 x 4 grid with the old (gen1) and the gen3 values of the same 59 children.
  predict    leave-one-child-out ridge on the five pairs against three baselines (training mean; age and sex only; ridge
             on all 40 feature x activity cells), rho and MAE with intervals, label-permutation p (1,000) for the
             five-pair model, and leave-one-pair-out contributions.
  examiner   rho of the five pairs after removing each examiner's children, and within each examiner.
  pseudo     head-turn pseudo-response baseline (no SA): the swing after the first bid against the same child's swings at
             bid-unrelated anchors; sign test, mean percentile, and a cohort null from random pseudo-bids (1,000).
  boundary   rho of the five pairs with the activity boundaries shifted by -10 s and +10 s (features recomputed by the
             paper's code from work/gen3_v1/sensitivity/shift_{m10,p10}/).
  power      the detectable-effect paragraph (no data).

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/frontiers_extra_v1.py --smoke          # random target, few permutations, extra_smoke/
  gen3/venv/bin/python gen3/scripts/frontiers_extra_v1.py --final          # the one real run (refuses to overwrite)
Outputs: gen3/frontiers/work/gen3_v1/extra/extra_v1.{json,md}, rq3_null.npy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import binomtest, norm, rankdata, spearmanr  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
import mm_features as MF  # noqa: E402
from frontiers_map_v2 import ALPHAS, _num, load_table, rho, ridge_predict  # noqa: E402
from gen3_common import provenance  # noqa: E402
from gen3_paths import (ANALYSIS_CONFIG, ANALYSIS_DIR, COHORT_YAML, GEN3_ROOT, MANIFEST_DIR, PAIRS_SRC,  # noqa: E402
                        SCORE_OVERRIDES_YAML)

os.environ.setdefault("ADOS_CONFIG", str(ANALYSIS_CONFIG))   # $ADOS_ROOT/inputs/analysis.yaml (config/analysis.example.yaml)
sys.path.insert(0, str(PAIRS_SRC))
from ados_extract.windows import (  # noqa: E402  (imports only numpy/pandas; the manuscript's own definitions)
    GAZE_BASELINE_SEC, GAZE_REFERENCE_STEP_SEC, GAZE_RESPONSE_SEC, _bid_bursts, _child_yaw_track, _clip_any_speech, _head_swing)

VERSION = "extra_v1"
COHORT = COHORT_YAML
OVERRIDES = SCORE_OVERRIDES_YAML
LABELS = MANIFEST_DIR / "ados_labels_v1.tsv"
RECORDING = MANIFEST_DIR / "recording_conditions_v1.tsv"
NEW = ANALYSIS_DIR / "features"
# OLD: feature tables of the earlier (first-generation) measurement of the same children, used only by the
# old_vs_new section, which the manuscript does not report; it is not reproduced by this repository (absent -> NaN).
OLD = ANALYSIS_DIR / "gen1_check" / "features"
SHIFT = {"m10": ANALYSIS_DIR / "sensitivity" / "shift_m10" / "features", "p10": ANALYSIS_DIR / "sensitivity" / "shift_p10" / "features"}
SESSIONS = ANALYSIS_DIR / "sessions"
OUT = ANALYSIS_DIR / "extra"
FEATURES = ["dyad_silence_frac_all", "txt_attention_bid_per_min", "ges_child_head_turn_z", "ges_child_leaning_away_per_min"]
FEATURE_JA = {"dyad_silence_frac_all": "沈黙の割合", "txt_attention_bid_per_min": "呼びかけ/分",
              "ges_child_head_turn_z": "頭の振れ z", "ges_child_leaning_away_per_min": "上体の傾き/分"}
TASK_JA = {1: "構成", 2: "ごっこ", 3: "共同注意", 4: "実演", 5: "絵", 6: "本", 7: "自由遊び", 8: "誕生日", 9: "おやつ", 10: "日課"}
# The five pre-specified pairs of the manuscript (paper/main.pdf 2026-10-22; config/feature_set_v2.json pre_specified_cells).
PAIRS = [("txt_attention_bid_per_min", 3, +1), ("ges_child_head_turn_z", 3, -1), ("dyad_silence_frac_all", 6, +1),
         ("dyad_silence_frac_all", 7, +1), ("ges_child_leaning_away_per_min", 4, +1)]
ACTS4 = [3, 4, 6, 7]
ALL10 = list(range(1, 11))
BOOT = 10000


# ------------------------------------------------------------------ data
def load_features(root: Path) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    for table in ("dynamics", "windows"):
        p = root / table / "features_task.csv"
        if not p.exists():
            return {}
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                d = out.setdefault((r["participant_id"], int(r["task_id"])), {})
                for col in [*FEATURES, "duration_sec", "ges_child_head_turn_deg"]:
                    if col in r:
                        d[col] = _num(r[col])
    return out


def matrix(feat: dict, pids: list[str], col: str, acts: list[int]) -> np.ndarray:
    """(n children, len(acts)) values, NaN where missing."""
    return np.array([[feat.get((p, a), {}).get(col, np.nan) for a in acts] for p in pids], float)


def covariates(pids: list[str]) -> dict[str, np.ndarray]:
    lab, rec = load_table(LABELS), load_table(RECORDING)
    sex_fix = {pid: v["value"] for pid, v in ((yaml.safe_load(OVERRIDES.read_text(encoding="utf-8")) or {}).get("sex") or {}).items()}

    def sex(p):
        s = lab[p]["sex"] if lab[p]["sex"] in ("F", "M") else sex_fix.get(p, "")
        return {"F": 1.0, "M": 0.0, "女": 1.0, "男": 0.0}.get(s, np.nan)
    ex = np.array([lab[p]["examiner"] for p in pids])
    return {"age": np.array([_num(lab[p]["age_months"]) for p in pids]), "sex": np.array([sex(p) for p in pids]),
            "examiner": ex, "E2": (ex == "E2").astype(float), "E3": (ex == "E3").astype(float),
            "A1": np.array([_num(lab[p]["A-1"]) for p in pids]), "E1": np.array([_num(lab[p]["E-1"]) for p in pids]),
            "A7": np.array([_num(lab[p]["A-7"]) for p in pids]),
            "noise": np.array([_num(rec[p]["noise_db"]) for p in pids]),
            "sh_c": np.array([_num(rec[p]["child_shoulder_px"]) for p in pids]),
            "sh_e": np.array([_num(rec[p]["examiner_shoulder_px"]) for p in pids])}


# ------------------------------------------------------------------ statistics
def boot(stat, n: int, nboot: int, seed: int = 1) -> list[float]:
    rng = np.random.default_rng(seed)
    v = np.array([stat(rng.integers(0, n, n)) for _ in range(nboot)], float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def zf(r: float) -> float:
    return float(np.arctanh(np.clip(r, -0.999, 0.999))) if np.isfinite(r) else np.nan


def partial_spearman(x: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> tuple[float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    if C is not None:
        ok &= np.all(np.isfinite(C), axis=1)
    if ok.sum() < 8:
        return np.nan, int(ok.sum())
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if C is None:
        return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())
    Z = np.column_stack([np.ones(ok.sum()), C[ok]])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1]), int(ok.sum())


def within_activity_ranks(V: np.ndarray) -> np.ndarray:
    """Rank children within each activity column (NaN stays NaN), as a fraction of the valid count."""
    R = np.full_like(V, np.nan)
    for j in range(V.shape[1]):
        ok = np.isfinite(V[:, j])
        if ok.sum() >= 2:
            R[ok, j] = rankdata(V[ok, j]) / ok.sum()
    return R


def delta_bar(R: dict[str, np.ndarray], y: np.ndarray, acts: list[int], variant: str) -> tuple[float, list[float]]:
    """R[feature] is (n, len(acts)) within-activity ranks. variant: 'signed' | 'abs'."""
    deltas = []
    for f, a, s in PAIRS:
        zs = {act: zf(rho(R[f][:, k], y)) for k, act in enumerate(acts)}
        others = [act for act in acts if act != a and np.isfinite(zs[act])]
        if variant == "abs":
            d = abs(zs[a]) - np.mean([abs(zs[o]) for o in others])
        else:
            d = s * zs[a] - np.mean([s * zs[o] for o in others])
        deltas.append(float(d))
    return float(np.mean(deltas)), deltas


def permute_rows(R: dict[str, np.ndarray], avail: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Within each child, shuffle which activity each (whole-row) record belongs to, among the activities the child has."""
    out = {f: R[f].copy() for f in R}
    for i in range(avail.shape[0]):
        cols = np.flatnonzero(avail[i])
        if len(cols) < 2:
            continue
        perm = rng.permutation(cols)
        for f in R:
            out[f][i, cols] = R[f][i, perm]
    return out


# ------------------------------------------------------------------ analyses
def analysis_rq3(new: dict, pids: list[str], y: np.ndarray, n_perm: int, out: Path) -> dict:
    res = {}
    for name, acts in (("4_activities", ACTS4), ("all_10_activities", ALL10)):
        V = {f: matrix(new, pids, f, acts) for f in FEATURES}
        dur = matrix(new, pids, "duration_sec", acts)
        avail = np.isfinite(dur)                                 # the child has a record for the activity
        R = {f: within_activity_ranks(V[f]) for f in FEATURES}
        for variant in ("signed", "abs"):
            obs, deltas = delta_bar(R, y, acts, variant)
            rng = np.random.default_rng(20261025)
            null = np.array([delta_bar(permute_rows(R, avail, rng), y, acts, variant)[0] for _ in range(n_perm)])
            null_k = None
            p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
            key = f"{name}__{variant}"
            res[key] = {"delta_bar": obs, "delta_k": deltas, "p_one_sided": p, "n_perm": int(len(null)),
                        "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_q95": float(np.percentile(null, 95))}
            if name == "4_activities" and variant == "signed":
                np.save(out / "rq3_null.npy", null)
                # per-pair null intervals from the same permutations
                rng = np.random.default_rng(20261025)
                per = np.array([delta_bar(permute_rows(R, avail, rng), y, acts, variant)[1] for _ in range(min(n_perm, 2000))])
                res[key]["delta_k_null_q025_q975"] = [[float(np.percentile(per[:, k], 2.5)), float(np.percentile(per[:, k], 97.5))] for k in range(len(PAIRS))]
                res[key]["rho_grid"] = {f: {TASK_JA[a]: rho(V[f][:, k], y) for k, a in enumerate(acts)} for f in FEATURES}
    return res


def analysis_adjust(new: dict, pids: list[str], y: np.ndarray, cov: dict, nboot: int) -> dict:
    res = {}
    for f, a, s in PAIRS:
        x = matrix(new, pids, f, [a])[:, 0]
        dur = matrix(new, pids, "duration_sec", [a])[:, 0]
        sets = {"none": None, "recording": np.column_stack([cov["noise"], cov["sh_c"], cov["sh_e"]]),
                "recording_length_age_sex_examiner_A1_E1": np.column_stack([cov["noise"], cov["sh_c"], cov["sh_e"], dur, cov["age"], cov["sex"],
                                                                            cov["E2"], cov["E3"], cov["A1"], cov["E1"]])}
        entry = {"direction": s}
        for name, C in sets.items():
            r, n = partial_spearman(x, y, C)
            ci = boot(lambda ix, C=C: partial_spearman(x[ix], y[ix], None if C is None else C[ix])[0], len(y), nboot)
            entry[name] = {"rho": r, "n": n, "ci": ci}
        y_alt = y - cov["A7"]
        r, n = partial_spearman(x, y_alt, None)
        entry["target_SA_minus_A7"] = {"rho": r, "n": n, "ci": boot(lambda ix: partial_spearman(x[ix], y_alt[ix], None)[0], len(y), nboot)}
        res[f"{f}@{TASK_JA[a]}"] = entry
    return res


def analysis_old_vs_new(new: dict, old: dict, pids: list[str], y: np.ndarray, nboot: int) -> dict:
    res = {"pairs": {}, "grid_4x4": {}, "grid_gen3_4x10": {}}
    for f, a, s in PAIRS:
        xn, xo = matrix(new, pids, f, [a])[:, 0], matrix(old, pids, f, [a])[:, 0]
        res["pairs"][f"{f}@{TASK_JA[a]}"] = {
            "direction": s,
            "gen3": {"rho": rho(xn, y), "n": int(np.isfinite(xn).sum()), "ci": boot(lambda ix: rho(xn[ix], y[ix]), len(y), nboot)},
            "old": {"rho": rho(xo, y), "n": int(np.isfinite(xo).sum()), "ci": boot(lambda ix: rho(xo[ix], y[ix]), len(y), nboot)},
            "rho_old_new_values": rho(xn, xo)}
    for f in FEATURES:
        res["grid_4x4"][f] = {TASK_JA[a]: {"gen3": rho(matrix(new, pids, f, [a])[:, 0], y), "old": rho(matrix(old, pids, f, [a])[:, 0], y)} for a in ACTS4}
        res["grid_gen3_4x10"][f] = {TASK_JA[a]: {"rho": rho(matrix(new, pids, f, [a])[:, 0], y), "n": int(np.isfinite(matrix(new, pids, f, [a])[:, 0]).sum())} for a in ALL10}
    return res


def loo_predict(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = len(y)
    yhat = np.zeros(n)
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        yhat[i] = ridge_predict(X[tr], y[tr], X[[i]])[0]
    return yhat


def analysis_predict(new: dict, pids: list[str], y: np.ndarray, cov: dict, nboot: int, n_perm: int) -> dict:
    n = len(y)
    X5 = np.column_stack([matrix(new, pids, f, [a])[:, 0] for f, a, _ in PAIRS])
    X40 = np.column_stack([matrix(new, pids, f, [a])[:, 0] for f in FEATURES for a in ALL10])
    Xdemo = np.column_stack([cov["age"], cov["sex"]])
    loo_mean = (y.sum() - y) / (n - 1)
    models = {"five_pairs": loo_predict(X5, y), "mean_baseline": loo_mean, "age_sex_baseline": loo_predict(Xdemo, y),
              "all_40_cells_ridge": loo_predict(X40, y)}
    res = {"n": n, "models": {}}
    for name, yh in models.items():
        res["models"][name] = {"rho": rho(yh, y), "mae": float(np.mean(np.abs(yh - y))),
                               "rho_ci": boot(lambda ix: rho(yh[ix], y[ix]), n, nboot),
                               "mae_ci": boot(lambda ix: float(np.mean(np.abs(yh[ix] - y[ix]))), n, nboot),
                               "mae_minus_mean_baseline_ci": boot(lambda ix: float(np.mean(np.abs(yh[ix] - y[ix])) - np.mean(np.abs(loo_mean[ix] - y[ix]))), n, nboot)}
    rng = np.random.default_rng(7)
    null = np.array([rho(loo_predict(X5, yp := y[rng.permutation(n)]), yp) for _ in range(n_perm)])
    res["five_pairs_label_permutation"] = {"n_perm": int(n_perm), "p_one_sided": float((np.sum(null >= res["models"]["five_pairs"]["rho"]) + 1) / (n_perm + 1)),
                                           "null_q95": float(np.percentile(null, 95))}
    res["leave_one_pair_out"] = {}
    for k, (f, a, _) in enumerate(PAIRS):
        yh = loo_predict(np.delete(X5, k, axis=1), y)
        res["leave_one_pair_out"][f"{f}@{TASK_JA[a]}"] = {"rho": rho(yh, y), "mae": float(np.mean(np.abs(yh - y))),
                                                           "rho_drop": res["models"]["five_pairs"]["rho"] - rho(yh, y)}
    return res


def analysis_examiner(new: dict, pids: list[str], y: np.ndarray, cov: dict) -> dict:
    res = {}
    for f, a, s in PAIRS:
        x = matrix(new, pids, f, [a])[:, 0]
        entry = {"direction": s, "all": rho(x, y)}
        for e in sorted(set(cov["examiner"])):
            keep = cov["examiner"] != e
            entry[f"without_{e}"] = {"rho": rho(x[keep], y[keep]), "n": int((keep & np.isfinite(x)).sum())}
            entry[f"within_{e}"] = {"rho": rho(x[~keep], y[~keep]), "n": int((~keep & np.isfinite(x)).sum())}
        res[f"{f}@{TASK_JA[a]}"] = entry
    return res


def analysis_pseudo(pids: list[str], n_perm: int) -> dict:
    """Head-turn response against the same child's bid-unrelated swings. No SA."""
    rows = []
    for pid in pids:
        ivs = (MF.task_spans(pid) or {}).get(3, [])
        if not ivs or sum(b - a for a, b in ivs) < 20.0:
            continue
        doc = json.loads((SESSIONS / pid / f"{pid}_multimodal_session_v1.json").read_text())
        bids = _bid_bursts(_clip_any_speech(doc.get("speech_segments") or [], ivs))
        if not bids:
            continue
        t, yaw = _child_yaw_track(doc)
        swing = _head_swing(t, yaw, bids[0][0])
        ref = []
        for a, b in ivs:
            x = a + GAZE_BASELINE_SEC
            while x + GAZE_RESPONSE_SEC <= b:
                v = _head_swing(t, yaw, x)
                if np.isfinite(v):
                    ref.append(v)
                x += GAZE_REFERENCE_STEP_SEC
        if not np.isfinite(swing) or len(ref) < 3:
            continue
        ref = np.array(ref)
        rows.append({"pid": pid, "swing": float(swing), "ref": ref, "z": float((swing - np.median(ref)) / ref.std()) if ref.std() > 0 else np.nan,
                     "pct": float(np.mean(ref < swing))})
    z = np.array([r["z"] for r in rows]); pct = np.array([r["pct"] for r in rows])
    ok = np.isfinite(z)
    n_pos = int((z[ok] > 0).sum())
    rng = np.random.default_rng(11)
    null_med, null_pct = [], []
    for _ in range(n_perm):
        zs, ps = [], []
        for r in rows:
            ref = r["ref"]
            j = rng.integers(0, len(ref))
            rest = np.delete(ref, j)
            if rest.std() > 0:
                zs.append((ref[j] - np.median(rest)) / rest.std())
            ps.append(np.mean(rest < ref[j]))
        null_med.append(np.median(zs)); null_pct.append(np.mean(ps))
    null_med, null_pct = np.array(null_med), np.array(null_pct)
    return {"n": int(ok.sum()), "n_z_positive": n_pos, "sign_test_p_two_sided": float(binomtest(n_pos, int(ok.sum()), 0.5).pvalue),
            "median_z": float(np.median(z[ok])), "median_z_ci": boot(lambda ix: float(np.median(z[ok][ix])), int(ok.sum()), 2000),
            "mean_percentile": float(pct.mean()), "mean_percentile_ci": boot(lambda ix: float(pct[ix].mean()), len(pct), 2000),
            "pseudo_bid_null": {"n_perm": int(n_perm), "p_median_z": float((np.sum(null_med >= np.median(z[ok])) + 1) / (n_perm + 1)),
                                "p_mean_percentile": float((np.sum(null_pct >= pct.mean()) + 1) / (n_perm + 1)),
                                "null_median_z_q95": float(np.percentile(null_med, 95)), "null_mean_percentile_q95": float(np.percentile(null_pct, 95))},
            "children": [r["pid"] for r in rows]}


def analysis_boundary(pids: list[str], y: np.ndarray, new: dict, nboot: int) -> dict:
    res = {}
    for name, root in (("shift_0", None), ("shift_m10", SHIFT["m10"]), ("shift_p10", SHIFT["p10"])):
        feat = new if root is None else load_features(root)
        if not feat:
            res[name] = "features not found"
            continue
        res[name] = {}
        for f, a, s in PAIRS:
            x = matrix(feat, pids, f, [a])[:, 0]
            res[name][f"{f}@{TASK_JA[a]}"] = {"rho": rho(x, y), "n": int(np.isfinite(x).sum()), "ci": boot(lambda ix: rho(x[ix], y[ix]), len(y), nboot)}
    return res


def analysis_tilt_threshold(pids: list[str], y: np.ndarray, nboot: int) -> dict:
    """Sensitivity of the demonstration-task tilt pair to the threshold (PLAN_v1 section 3.4): the rate of 0.25-s
    grid points with |trunk angle| above 15, 20, 25.9 and 30 degrees, and the binary 'any tilt', each correlated with
    SA. Angles are read from the session files (display geometry), the grid and spans as in windows.py."""
    thresholds = [15.0, 20.0, 25.9, 30.0]
    rates = {t: np.full(len(pids), np.nan) for t in thresholds}
    for i, pid in enumerate(pids):
        spans = (MF.task_spans(pid) or {}).get(4, [])
        dur = sum(b - a for a, b in spans)
        if not spans or dur < 20.0:
            continue
        doc = json.loads((SESSIONS / pid / f"{pid}_multimodal_session_v1.json").read_text())
        angles = []
        for fr in doc["timeline"]:
            t = float(fr["time_sec"])
            if not any(a <= t < b for a, b in spans):
                continue
            for p in fr.get("pose") or []:
                if p.get("role") == "child":
                    v = (p.get("features") or {}).get("torso_lean_deg")
                    if v is not None:
                        angles.append(abs(float(v)))
        angles = np.array(angles)
        for t in thresholds:
            rates[t][i] = float((angles > t).sum() / (dur / 60.0))
    res = {}
    for t in thresholds:
        x = rates[t]
        res[f"rate_gt_{t}"] = {"rho": rho(x, y), "n": int(np.isfinite(x).sum()), "ci": boot(lambda ix, x=x: rho(x[ix], y[ix]), len(y), nboot),
                               "zero_frac": float(np.mean(x[np.isfinite(x)] == 0))}
    any20 = np.where(np.isfinite(rates[20.0]), (rates[20.0] > 0).astype(float), np.nan)
    res["any_tilt_gt_20_binary"] = {"rho": rho(any20, y), "n": int(np.isfinite(any20).sum()), "ci": boot(lambda ix: rho(any20[ix], y[ix]), len(y), nboot)}
    return res


def power_numbers() -> dict:
    out = {}
    for n in (37, 59, 68, 71):
        se = 1 / np.sqrt(n - 3)
        out[str(n)] = {"se_z": float(se), "power_rho_0.28": float(norm.cdf(np.arctanh(0.28) / se - 1.96)),
                       "min_detectable_rho_80pct": float(np.tanh((1.96 + 0.8416) * se))}
    return out


# ------------------------------------------------------------------ report
def fmt_ci(d: dict, key: str = "ci") -> str:
    return f"{d['rho']:.2f} [{d[key][0]:.2f}, {d[key][1]:.2f}]"


def write_md(res: dict, path: Path, smoke: bool) -> None:
    L = [f"# 事前に決めた追加解析（{'試運転：乱数の目的変数' if smoke else 'SA'}、59 名）", "",
         f"- 作成 {res['provenance']['created_at']}。スクリプト `gen3/scripts/frontiers_extra_v1.py`。{'**乱数の目的変数による処理の確認であり、数値に意味はない**' if smoke else '計算は一度だけ（PLAN_v2 §10）'}", ""]
    r = res["rq3"]["4_activities__signed"]
    L += ["## RQ3 特異性：Δ̄ の並べ替え検定（4 活動、符号つき）", "",
          f"- Δ̄ = {r['delta_bar']:.3f}、片側 p = {r['p_one_sided']:.4f}（{r['n_perm']} 回。帰無分布の平均 {r['null_mean']:.3f}、SD {r['null_sd']:.3f}、95 百分位 {r['null_q95']:.3f}）",
          "- 組ごとの Δ_k（帰無の 2.5〜97.5 百分位）：" + "、".join(f"{FEATURE_JA[f]}@{TASK_JA[a]} {d:.2f} [{q[0]:.2f}, {q[1]:.2f}]" for (f, a, _), d, q in zip(PAIRS, r["delta_k"], r["delta_k_null_q025_q975"])),
          f"- 感度：|z| 版 Δ̄ = {res['rq3']['4_activities__abs']['delta_bar']:.3f}（p = {res['rq3']['4_activities__abs']['p_one_sided']:.4f}）、10 活動を指定外に含める版 Δ̄ = {res['rq3']['all_10_activities__signed']['delta_bar']:.3f}（p = {res['rq3']['all_10_activities__signed']['p_one_sided']:.4f}）", "",
          "| 特徴 | " + " | ".join(TASK_JA[a] for a in ACTS4) + " |", "|---|" + "---|" * len(ACTS4)]
    for f in FEATURES:
        L.append(f"| {FEATURE_JA[f]} | " + " | ".join(f"{r['rho_grid'][f][TASK_JA[a]]:.2f}" for a in ACTS4) + " |")
    L += ["", "## 調整（偏順位相関）", "", "| 組 | 向き | 調整なし | 録音条件 | 録音条件＋長さ・月齢・性別・検査者・A-1・E-1 | 目的変数 SA − A-7 |", "|---|---|---|---|---|---|"]
    for k, e in res["adjust"].items():
        L.append(f"| {k} | {'+' if e['direction'] > 0 else '−'} | {fmt_ci(e['none'])} (n {e['none']['n']}) | {fmt_ci(e['recording'])} | {fmt_ci(e['recording_length_age_sex_examiner_A1_E1'])} (n {e['recording_length_age_sex_examiner_A1_E1']['n']}) | {fmt_ci(e['target_SA_minus_A7'])} |")
    L += ["", "## 旧（gen1）と gen3 の値での 5 組", "", "| 組 | 向き | gen3 ρ [区間] (n) | 旧 ρ [区間] (n) | 値どうしの ρ |", "|---|---|---|---|---|"]
    for k, e in res["old_vs_new"]["pairs"].items():
        L.append(f"| {k} | {'+' if e['direction'] > 0 else '−'} | {fmt_ci(e['gen3'])} ({e['gen3']['n']}) | {fmt_ci(e['old'])} ({e['old']['n']}) | {e['rho_old_new_values']:.2f} |")
    L += ["", "gen3 の 4 特徴 × 10 活動の ρ（n）：", "", "| 特徴 | " + " | ".join(TASK_JA[a] for a in ALL10) + " |", "|---|" + "---|" * 10]
    for f in FEATURES:
        L.append(f"| {FEATURE_JA[f]} | " + " | ".join(f"{res['old_vs_new']['grid_gen3_4x10'][f][TASK_JA[a]]['rho']:.2f} ({res['old_vs_new']['grid_gen3_4x10'][f][TASK_JA[a]]['n']})" for a in ALL10) + " |")
    p = res["predict"]
    L += ["", "## 1 人抜きの予測と基準", "", "| モデル | ρ [区間] | MAE [区間] | MAE − 平均の基準 [区間] |", "|---|---|---|---|"]
    for name, m in p["models"].items():
        L.append(f"| {name} | {m['rho']:.2f} [{m['rho_ci'][0]:.2f}, {m['rho_ci'][1]:.2f}] | {m['mae']:.2f} [{m['mae_ci'][0]:.2f}, {m['mae_ci'][1]:.2f}] | {m['mae'] - p['models']['mean_baseline']['mae']:+.2f} [{m['mae_minus_mean_baseline_ci'][0]:+.2f}, {m['mae_minus_mean_baseline_ci'][1]:+.2f}] |")
    L += [f"", f"- 5 組のモデルのラベル並べ替え p = {p['five_pairs_label_permutation']['p_one_sided']:.4f}（{p['five_pairs_label_permutation']['n_perm']} 回、帰無の 95 百分位 {p['five_pairs_label_permutation']['null_q95']:.2f}）",
          "- 1 組ずつ抜いたときの ρ の低下：" + "、".join(f"{k} {v['rho_drop']:+.2f}" for k, v in p["leave_one_pair_out"].items()), "",
          "## 検査者を 1 人ずつ抜く", "", "| 組 | 全員 | " + " | ".join(f"{e} 抜き (n) / {e} 内 (n)" for e in ("E1", "E2", "E3")) + " |", "|---|---|---|---|---|"]
    for k, e in res["examiner"].items():
        cells = []
        for ex in ("E1", "E2", "E3"):
            w, i = e.get(f"without_{ex}", {}), e.get(f"within_{ex}", {})
            cells.append(f"{w.get('rho', np.nan):.2f} ({w.get('n', 0)}) / {i.get('rho', np.nan):.2f} ({i.get('n', 0)})")
        L.append(f"| {k} | {e['all']:.2f} | " + " | ".join(cells) + " |")
    q = res["pseudo"]
    L += ["", "## 頭の振れの擬似応答の基準（SA は使わない）", "",
          f"- 共同注意に呼びかけがある {q['n']} 名のうち、呼びかけ後の振れが同じ子どもの参照分布の中央値を超えた（z > 0）のは {q['n_z_positive']} 名（符号検定 p = {q['sign_test_p_two_sided']:.4f}）",
          f"- z の中央値 {q['median_z']:.2f} [{q['median_z_ci'][0]:.2f}, {q['median_z_ci'][1]:.2f}]。参照分布の中での百分位の平均 {q['mean_percentile']:.2f} [{q['mean_percentile_ci'][0]:.2f}, {q['mean_percentile_ci'][1]:.2f}]（偶然なら 0.5）",
          f"- 擬似呼びかけ（参照の時点を 1 つ無作為に呼びかけとみなす）の帰無分布：z の中央値の p = {q['pseudo_bid_null']['p_median_z']:.4f}、百分位の平均の p = {q['pseudo_bid_null']['p_mean_percentile']:.4f}（{q['pseudo_bid_null']['n_perm']} 回）", "",
          "## 活動の境界を ±10 s ずらす", "", "| 組 | 0 s | −10 s | +10 s |", "|---|---|---|---|"]
    b = res["boundary"]
    for k in b.get("shift_0", {}):
        row = [fmt_ci(b[s][k]) if isinstance(b.get(s), dict) and k in b[s] else "—" for s in ("shift_0", "shift_m10", "shift_p10")]
        L.append(f"| {k} | " + " | ".join(row) + " |")
    L += ["", "## 検出力（データ不要）", "", "| n | SE(z) | ρ = 0.28 の検出力 | 80% で検出できる最小の |ρ| |", "|---|---|---|---|"]
    for n, v in res["power"].items():
        L.append(f"| {n} | {v['se_z']:.3f} | {v['power_rho_0.28']:.2f} | {v['min_detectable_rho_80pct']:.2f} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--final", action="store_true", help="the one real run on SA")
    ap.add_argument("--cohort", type=Path, default=COHORT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only-tilt", action="store_true",
                    help="only the tilt-threshold sensitivity (PLAN_v1 3.4), written to <out>/tilt_threshold_v1.json; does not touch extra_v1.json")
    a = ap.parse_args()
    if not (a.smoke or a.final):
        raise SystemExit("choose --smoke (random target) or --final (SA, once)")
    out = a.out or (ANALYSIS_DIR / ("extra_smoke" if a.smoke else "extra"))
    if a.final and not a.only_tilt and (out / "extra_v1.json").exists():
        raise SystemExit(f"{out / 'extra_v1.json'} exists: the pre-specified run is done once; use --out for anything else")
    out.mkdir(parents=True, exist_ok=True)
    pids = [str(x) for x in yaml.safe_load(a.cohort.read_text(encoding="utf-8"))["participant_ids"]]
    new, old = load_features(NEW), load_features(OLD)
    cov = covariates(pids)
    if a.smoke:
        y = np.random.default_rng(3).normal(size=len(pids))
        n_perm_rq3, n_perm_pred, n_perm_pseudo, nboot = 200, 50, 100, 300
    else:
        lab = load_table(LABELS)
        y = np.array([_num(lab[p]["sa"]) for p in pids])
        n_perm_rq3, n_perm_pred, n_perm_pseudo, nboot = 10000, 1000, 1000, BOOT
    if a.only_tilt:
        if a.final and (out / "tilt_threshold_v1.json").exists():
            raise SystemExit(f"{out / 'tilt_threshold_v1.json'} exists (computed once)")
        r = {"version": VERSION, "tilt_threshold": analysis_tilt_threshold(pids, y, nboot), "smoke": a.smoke,
             "provenance": provenance([NEW / "windows" / "features_task.csv", LABELS, COHORT], params={"thresholds": [15, 20, 25.9, 30], "boot": nboot})}
        (out / "tilt_threshold_v1.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(json.dumps(r["tilt_threshold"], ensure_ascii=False, default=float))
        return
    t0 = time.time()
    res = {"version": VERSION, "n": len(pids), "smoke": a.smoke}
    res["rq3"] = analysis_rq3(new, pids, y, n_perm_rq3, out); print("rq3 done", round(time.time() - t0), flush=True)
    res["adjust"] = analysis_adjust(new, pids, y, cov, nboot); print("adjust done", round(time.time() - t0), flush=True)
    res["old_vs_new"] = analysis_old_vs_new(new, old, pids, y, nboot); print("old_vs_new done", round(time.time() - t0), flush=True)
    res["predict"] = analysis_predict(new, pids, y, cov, nboot, n_perm_pred); print("predict done", round(time.time() - t0), flush=True)
    res["examiner"] = analysis_examiner(new, pids, y, cov)
    res["pseudo"] = analysis_pseudo(pids, n_perm_pseudo); print("pseudo done", round(time.time() - t0), flush=True)
    res["boundary"] = analysis_boundary(pids, y, new, nboot)
    res["power"] = power_numbers()
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["provenance"] = provenance([NEW / "dynamics" / "features_task.csv", NEW / "windows" / "features_task.csv", LABELS, RECORDING, COHORT],
                                   params={"version": VERSION, "pairs": [f"{f}@{a}{'+' if s > 0 else '-'}" for f, a, s in PAIRS], "boot": nboot,
                                           "n_perm_rq3": n_perm_rq3, "n_perm_pred": n_perm_pred, "n_perm_pseudo": n_perm_pseudo,
                                           "alphas": [float(x) for x in ALPHAS], "smoke": a.smoke})
    (out / "extra_v1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    write_md(res, out / "extra_v1.md", a.smoke)
    print(f"written {out} in {res['elapsed_s']} s")


if __name__ == "__main__":
    main()
