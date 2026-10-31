"""Reliability of two independent estimators for the child's head yaw and trunk angle (PLAN_v1 section 9, tier (b)).

For the 59 children of gen3/frontiers/config/cohort_59.yaml, compares, on the same frames (roles_v2 and
roles_detail_v2 share the frame grid, 29.97 fps, session time t):

  head yaw     InsightFace buffalo_l (roles_v2 child_head_pose[:, 1], degrees; 3D 68-point fit, matrix2angle:
               yaw = atan2(-R[2,0], sqrt(R[0,0]^2 + R[1,0]^2)); positive = the nose displaced towards image RIGHT)
               against py-feat 2.1.5 multitask pose (roles_detail_v2 child_pf_pose[:, :3]). The py-feat pose head is an
               img2pose head and emits a Rodrigues rotation vector in OpenCV camera coordinates (x right, y down,
               z forward; vendor/pyfeat_mt/heads_v26.py, "img2pose ... emits a Rodrigues vector"), not Euler angles,
               although the roles_detail docstring labels the six values yaw, pitch, roll, tx, ty, tz. The vector is
               turned into a rotation matrix and decomposed as intrinsic Y-X-Z (yaw about the vertical axis first).
               With the y axis pointing down, a positive rotation about it turns the looking direction towards image
               LEFT, i.e. the opposite sign of the InsightFace convention, so the py-feat yaw is negated here. The sign
               of each convention was also checked on one session against the nose landmark's horizontal offset from the
               face-box centre (InsightFace yaw r = +0.91, py-feat yaw before negation r = -0.87); this check is only
               a confirmation, the alignment itself follows the documented coordinate systems.
  trunk angle  signed angle from vertical of the shoulder-midpoint -> hip-midpoint line, atan2((hip_x - sho_x) * 4/3,
               hip_y - sho_y) in degrees, from the 17-point YOLO11x-pose keypoints (roles_v2 child_body_kpts, COCO 5, 6,
               11, 12, all four confidences >= KPT_CONF) and from the first 17 of the RTMW 133 COCO-WholeBody keypoints
               (roles_detail_v2 child_wb_kpts; same COCO order, checked: median distance to the YOLO joints 3-13 px for
               shoulders / elbows / wrists). The whole-body score is the raw SimCC maximum (RTMPose trains with a
               softmax loss, so the raw maxima are logits on a 0-11 scale, unimodal, no documented threshold); points
               with score < WB_SCORE_MIN are treated as missing (1st percentile of the shoulder / hip scores).

Statistics. Frame level (all frames where both estimators have a value): Pearson r, ICC(A,1) and the median absolute
difference, pooled over children; per-child Pearson r (median and IQR). Feature level (one row per child x activity,
activities of the hand-marked spans with >= 20 s): child_F_head_yaw_speed_med (median over frames in the activity of
|yaw(i) - yaw(i - lag)| / (lag / fps), lag = round(0.2 s * fps), as mm_features.py), the paper's head-turn z for joint
attention (windows.py _head_swing_z on the 0.25-s grid track of each source, anchored on the first attention bid of
the gen3 session file), ges_child_leaning_away_per_min (grid points with |angle| > 20 deg per minute of activity) and
the median |angle|; ICC(A,1) with a 95% percentile bootstrap over children (1,000 draws), plus Cohen's kappa of the
per-grid-point flag |angle| > 20 deg.

ICC(A,1) (McGraw & Wong 1996; two-way random effects, absolute agreement, single measures), n rows x k = 2 raters:
    MSR = k * sum_i (m_i - m)^2 / (n - 1)          between-row mean square
    MSC = n * sum_j (m_j - m)^2 / (k - 1)          between-rater mean square
    MSE = (SST - SSR - SSC) / ((n - 1) * (k - 1))  residual mean square
    ICC(A,1) = (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)
A constant offset or scale difference between the two estimators lowers ICC(A,1) but not Pearson r.

Inputs:  gen3/outputs/<ID>/roles/<ID>_roles_v2.npz, gen3/outputs/<ID>/roles_detail/<ID>_roles_detail_v2.npz,
         gen3/frontiers/work/gen3_v1/sessions/<ID>/<ID>_multimodal_session_v1.json (bid anchors),
         gen3/frontiers/data/task_segments.json (via mm_features.task_spans)
Outputs: gen3/frontiers/work/gen3_v1/validation/reliability_59.{md,tsv,json}
Usage:   gen3/venv/bin/python gen3/scripts/frontiers_reliability_v1.py [--participant-id ID ...] [--boot 1000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
import mm_features as MF  # noqa: E402
from gen3_common import provenance  # noqa: E402
from gen3_paths import ANALYSIS_DIR, COHORT_YAML, GEN3_ROOT, PAIRS_SRC, participant_output_dir  # noqa: E402

sys.path.insert(0, str(PAIRS_SRC))
from ados_extract.windows import (  # noqa: E402  (the paper's code, unchanged)
    BID_MERGE_SEC,
    BID_RE,
    LEAN_DEG,
    _head_swing_z,
)

VERSION = "v1"
COHORT = COHORT_YAML                           # $ADOS_ROOT/inputs/cohort.yaml
SESSIONS = ANALYSIS_DIR / "sessions"
OUT_DIR = ANALYSIS_DIR / "validation"
X_SCALE = 4.0 / 3.0            # stored 1440x1080 grid -> display geometry (gen3 convention)
KPT_CONF = 0.3                 # YOLO keypoint confidence, as frontiers_session_from_gen3.py (2026-10-25)
WB_SCORE_MIN = 1.0             # raw SimCC maximum of the whole-body model (see docstring)
GRID_S = 0.25                  # the paper's time grid (windows.py / series.py)
MATCH_TOL_S = 0.04             # a frame must lie this close to a grid time (frontiers_session_from_gen3.py)
LAG_S = 0.2                    # mm_features.LAG_S (2026-10-23)
MIN_TASK_SEC = 20.0            # windows.py: an activity shorter than this gives no value
TASK_JA = 3
TASK_DEMO = 4
FRAME_THIN = 15                # every 15th frame (2 Hz) for the child-level bootstrap of the frame-level ICC
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12


# ---------------------------------------------------------------- statistics

def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): two-way random effects, absolute agreement, single measures, for two raters."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, k = len(x), 2
    if n < 3:
        return np.nan
    data = np.stack([x, y], axis=1)
    m = data.mean()
    mi, mj = data.mean(axis=1), data.mean(axis=0)
    sst = ((data - m) ** 2).sum()
    ssr = k * ((mi - m) ** 2).sum()
    ssc = n * ((mj - m) ** 2).sum()
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den > 0 else np.nan


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return np.nan
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def boot_stat(groups: list[tuple[np.ndarray, np.ndarray]], fn, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    """fn on the pooled rows, and its percentile interval from resampling the groups (children) with replacement."""
    if not groups:
        return np.nan, np.nan, np.nan
    xs = np.concatenate([g[0] for g in groups])
    ys = np.concatenate([g[1] for g in groups])
    est = fn(xs, ys)
    vals = []
    g = len(groups)
    for _ in range(n_boot):
        idx = rng.integers(0, g, g)
        vals.append(fn(np.concatenate([groups[i][0] for i in idx]), np.concatenate([groups[i][1] for i in idx])))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return est, np.nan, np.nan
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------- signals

def pf_yaw_deg(pf_pose: np.ndarray) -> np.ndarray:
    """py-feat (img2pose) Rodrigues vector -> yaw in degrees, sign aligned to InsightFace (see docstring)."""
    rv = pf_pose[:, :3].astype(float)
    out = np.full(len(rv), np.nan)
    ok = np.all(np.isfinite(rv), axis=1)
    if ok.any():
        e = Rotation.from_rotvec(rv[ok]).as_euler("YXZ", degrees=True)   # intrinsic: yaw (about y), pitch, roll
        out[ok] = -e[:, 0]
    return out


def trunk_angle(xy: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Signed angle from vertical (deg) of shoulder-midpoint -> hip-midpoint; xy (N, 17, 2) on the stored grid."""
    sho = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    ang = np.degrees(np.arctan2((hip[:, 0] - sho[:, 0]) * X_SCALE, hip[:, 1] - sho[:, 1] + 1e-6))
    ang[~ok] = np.nan
    return ang


def grid_track(t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Value of the frame nearest to each grid time (NaN when none within MATCH_TOL_S or the value is missing)."""
    j = np.searchsorted(t, grid)
    j0, j1 = np.clip(j - 1, 0, len(t) - 1), np.clip(j, 0, len(t) - 1)
    near = np.where(np.abs(t[j0] - grid) <= np.abs(t[j1] - grid), j0, j1)
    out = v[near].astype(float)
    out[np.abs(t[near] - grid) > MATCH_TOL_S] = np.nan
    return out


def first_bid(pid: str, spans: list[tuple[float, float]]) -> float | None:
    """First attention bid the paper's feature uses (gen3 session file, clipped to the spans, bursts within 3 s)."""
    doc = json.load(open(SESSIONS / pid / f"{pid}_multimodal_session_v1.json"))
    utts = []
    for s in doc["speech_segments"]:
        if not s.get("text"):
            continue
        for a, b in spans:
            x, y = max(float(s["start"]), a), min(float(s["end"]), b)
            if y - x > 0.05:
                utts.append((x, y, str(s["text"])))
    utts.sort()
    bursts: list[list[float]] = []
    for x, y, text in utts:
        if not BID_RE.search(text):
            continue
        if bursts and x - bursts[-1][1] <= BID_MERGE_SEC:
            bursts[-1][1] = y
            continue
        bursts.append([x, y])
    return bursts[0][0] if bursts else None


def lag_speed(v: np.ndarray, lag: int, fps: float) -> np.ndarray:
    out = np.full(len(v), np.nan)
    out[lag:] = np.abs(v[lag:] - v[:-lag]) / (lag / fps)
    return out


# ---------------------------------------------------------------- per child

def analyse(pid: str) -> dict:
    R = np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
    D = np.load(participant_output_dir(pid) / "roles_detail" / f"{pid}_roles_detail_v2.npz")
    t = R["t"].astype(float)
    assert np.allclose(t, D["t"].astype(float))
    fps = 1.0 / float(np.median(np.diff(t)))
    lag = max(1, int(round(LAG_S * fps)))
    spans = MF.task_spans(pid) or {}
    spans = {k: v for k, v in spans.items() if sum(b - a for a, b in v) >= MIN_TASK_SEC}

    # --- head yaw
    yaw_if = R["child_head_pose"][:, 1].astype(float)
    yaw_pf = pf_yaw_deg(D["child_pf_pose"])
    both = np.isfinite(yaw_if) & np.isfinite(yaw_pf)
    out = {"pid": pid, "n_frames": int(len(t)),
           "yaw_if_frac": float(np.isfinite(yaw_if).mean()), "yaw_pf_frac": float(np.isfinite(yaw_pf).mean()),
           "yaw_both_frac": float(both.mean()),
           "yaw_frames": (yaw_if[both], yaw_pf[both]),
           "yaw_r_child": float(pearsonr(yaw_if[both], yaw_pf[both])[0]) if both.sum() > 30 else np.nan,
           "yaw_slope_child": float(np.polyfit(yaw_pf[both], yaw_if[both], 1)[0]) if both.sum() > 30 else np.nan}
    sp_if, sp_pf = lag_speed(yaw_if, lag, fps), lag_speed(yaw_pf, lag, fps)
    rows_speed = []
    for a, ss in spans.items():
        fm = MF.in_spans(t, ss)
        if np.isfinite(sp_if[fm]).sum() < 30 or np.isfinite(sp_pf[fm]).sum() < 30:
            continue
        rows_speed.append((a, float(np.nanmedian(sp_if[fm])), float(np.nanmedian(sp_pf[fm]))))
    out["speed_rows"] = rows_speed

    # --- head-turn z (joint attention)
    out["z"] = None
    ja = spans.get(TASK_JA)
    if ja:
        anchor = first_bid(pid, ja)
        if anchor is not None:
            grid = GRID_S * np.arange(int(np.floor(t[-1] / GRID_S)) + 1)
            zs = []
            for src in (yaw_if, yaw_pf):
                tr = grid_track(t, src, grid)
                ok = np.isfinite(tr)
                zs.append(_head_swing_z(grid[ok], tr[ok], anchor, ja))
            out["z"] = (float(zs[0]), float(zs[1]), float(anchor))

    # --- trunk angle
    kp = R["child_body_kpts"].astype(float)
    ok17 = np.all(np.isfinite(kp[:, [L_SHO, R_SHO, L_HIP, R_HIP], :2]), axis=(1, 2)) & \
        np.all(kp[:, [L_SHO, R_SHO, L_HIP, R_HIP], 2] >= KPT_CONF, axis=1)
    ang17 = trunk_angle(kp[:, :, :2], ok17)
    wb, ws = D["child_wb_kpts"].astype(float), D["child_wb_score"].astype(float)
    ok133 = np.all(np.isfinite(wb[:, [L_SHO, R_SHO, L_HIP, R_HIP]]), axis=(1, 2)) & \
        np.all(ws[:, [L_SHO, R_SHO, L_HIP, R_HIP]] >= WB_SCORE_MIN, axis=1)
    ang133 = trunk_angle(wb[:, :17], ok133)
    b2 = np.isfinite(ang17) & np.isfinite(ang133)
    out.update({"ang17_frac": float(ok17.mean()), "ang133_frac": float(ok133.mean()), "ang_both_frac": float(b2.mean()),
                "ang_frames": (ang17[b2], ang133[b2]),
                "ang_r_child": float(pearsonr(ang17[b2], ang133[b2])[0]) if b2.sum() > 30 else np.nan})
    rows_trunk, flags = [], []
    for a, ss in spans.items():
        dur = sum(b - a_ for a_, b in ss)
        g = np.concatenate([np.arange(np.ceil(a_ / GRID_S) * GRID_S, b, GRID_S) for a_, b in ss])
        v17, v133 = grid_track(t, ang17, g), grid_track(t, ang133, g)
        if np.isfinite(v17).sum() < 20 or np.isfinite(v133).sum() < 20:
            continue
        minutes = dur / 60.0
        rows_trunk.append((a, float(np.nansum(np.abs(v17) > LEAN_DEG) / minutes), float(np.nansum(np.abs(v133) > LEAN_DEG) / minutes),
                           float(np.nanmedian(np.abs(v17))), float(np.nanmedian(np.abs(v133)))))
        bb = np.isfinite(v17) & np.isfinite(v133)
        flags.append((np.abs(v17[bb]) > LEAN_DEG, np.abs(v133[bb]) > LEAN_DEG))
    out["trunk_rows"] = rows_trunk
    out["flags"] = flags
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant-id", nargs="*")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261025)
    args = ap.parse_args()
    ids = args.participant_id or [str(x) for x in yaml.safe_load(COHORT.read_text())["participant_ids"]]
    rng = np.random.default_rng(args.seed)
    res = []
    for pid in ids:
        r = analyse(pid)
        res.append(r)
        print(f"{pid}: yaw both {r['yaw_both_frac']:.2f} r {r['yaw_r_child']:.2f} slope {r['yaw_slope_child']:.2f} | "
              f"trunk both {r['ang_both_frac']:.2f} r {r['ang_r_child']:.2f} | z {r['z']}", flush=True)

    rows: list[dict] = []

    def add(metric, level, n_children, n_rows, value, lo=np.nan, hi=np.nan, note=""):
        rows.append({"metric": metric, "level": level, "n_children": n_children, "n_rows": n_rows,
                     "value": value, "ci_lo": lo, "ci_hi": hi, "note": note})

    # frame level: pooled r, ICC(A,1), median |diff| (all frames); bootstrap over children on thinned frames
    for key, name in (("yaw_frames", "head_yaw_frame"), ("ang_frames", "trunk_angle_frame")):
        groups_all = [r[key] for r in res if len(r[key][0]) > 30]
        xs = np.concatenate([g[0] for g in groups_all]); ys = np.concatenate([g[1] for g in groups_all])
        groups_thin = [(g[0][::FRAME_THIN], g[1][::FRAME_THIN]) for g in groups_all]
        r_est, r_lo, r_hi = boot_stat(groups_thin, lambda a, b: float(pearsonr(a, b)[0]), rng, args.boot)
        add(f"{name}_pearson_r", "frame", len(groups_all), len(xs), float(pearsonr(xs, ys)[0]), r_lo, r_hi,
            f"CI from children-bootstrap on every {FRAME_THIN}th frame")
        i_est, i_lo, i_hi = boot_stat(groups_thin, icc_a1, rng, args.boot)
        add(f"{name}_icc_a1", "frame", len(groups_all), len(xs), icc_a1(xs, ys), i_lo, i_hi,
            f"CI from children-bootstrap on every {FRAME_THIN}th frame")
        add(f"{name}_median_abs_diff_deg", "frame", len(groups_all), len(xs), float(np.median(np.abs(xs - ys))))
        add(f"{name}_mean_diff_deg", "frame", len(groups_all), len(xs), float(np.mean(xs - ys)), note="estimator 1 minus estimator 2")
        rc = np.array([r[key.replace("_frames", "_r_child")] for r in res], float)
        add(f"{name}_pearson_r_per_child_median", "frame", int(np.isfinite(rc).sum()), 0, float(np.nanmedian(rc)),
            float(np.nanpercentile(rc, 25)), float(np.nanpercentile(rc, 75)), "interval = IQR across children")
    slopes = np.array([r["yaw_slope_child"] for r in res], float)
    add("head_yaw_slope_insightface_on_pyfeat_median", "frame", int(np.isfinite(slopes).sum()), 0, float(np.nanmedian(slopes)),
        float(np.nanpercentile(slopes, 25)), float(np.nanpercentile(slopes, 75)), "least-squares slope per child; interval = IQR")
    for key, name in (("yaw_both_frac", "head_yaw"), ("ang_both_frac", "trunk_angle")):
        add(f"{name}_frac_frames_both_defined_median", "frame", len(res), 0, float(np.median([r[key] for r in res])))
    add("head_yaw_frac_frames_insightface_median", "frame", len(res), 0, float(np.median([r["yaw_if_frac"] for r in res])))
    add("head_yaw_frac_frames_pyfeat_median", "frame", len(res), 0, float(np.median([r["yaw_pf_frac"] for r in res])))
    add("trunk_frac_frames_17pt_median", "frame", len(res), 0, float(np.median([r["ang17_frac"] for r in res])))
    add("trunk_frac_frames_133pt_median", "frame", len(res), 0, float(np.median([r["ang133_frac"] for r in res])))

    # feature level
    g_speed = [(np.array([x[1] for x in r["speed_rows"]]), np.array([x[2] for x in r["speed_rows"]])) for r in res if r["speed_rows"]]
    est, lo, hi = boot_stat(g_speed, icc_a1, rng, args.boot)
    add("head_yaw_speed_med_icc_a1", "child x activity", len(g_speed), int(sum(len(g[0]) for g in g_speed)), est, lo, hi)
    est, lo, hi = boot_stat(g_speed, lambda a, b: float(spearmanr(a, b)[0]), rng, args.boot)
    add("head_yaw_speed_med_spearman", "child x activity", len(g_speed), int(sum(len(g[0]) for g in g_speed)), est, lo, hi)

    zz = [r["z"] for r in res if r["z"] is not None and np.isfinite(r["z"][0]) and np.isfinite(r["z"][1])]
    if len(zz) >= 5:
        zi, zp = np.array([z[0] for z in zz]), np.array([z[1] for z in zz])
        gz = [(np.array([a]), np.array([b])) for a, b in zip(zi, zp)]
        est, lo, hi = boot_stat(gz, icc_a1, rng, args.boot)
        add("head_turn_z_ja_icc_a1", "child", len(zz), len(zz), est, lo, hi, "paper's ges_child_head_turn_z, joint attention")
        est, lo, hi = boot_stat(gz, lambda a, b: float(spearmanr(a, b)[0]), rng, args.boot)
        add("head_turn_z_ja_spearman", "child", len(zz), len(zz), est, lo, hi)
        add("head_turn_z_ja_sign_agreement", "child", len(zz), len(zz), float(np.mean(np.sign(zi) == np.sign(zp))))

    for col, name in ((1, "leaning_away_per_min"), (3, "trunk_abs_angle_med")):
        for sel, lab in ((None, "all activities"), (TASK_DEMO, "demonstration")):
            g = []
            for r in res:
                rr = [x for x in r["trunk_rows"] if sel is None or x[0] == sel]
                if rr:
                    g.append((np.array([x[col] for x in rr]), np.array([x[col + 1] for x in rr])))
            if not g:
                continue
            est, lo, hi = boot_stat(g, icc_a1, rng, args.boot)
            add(f"{name}_icc_a1[{lab}]", "child x activity" if sel is None else "child", len(g), int(sum(len(x[0]) for x in g)), est, lo, hi)
            est, lo, hi = boot_stat(g, lambda a, b: float(spearmanr(a, b)[0]), rng, args.boot)
            add(f"{name}_spearman[{lab}]", "child x activity" if sel is None else "child", len(g), int(sum(len(x[0]) for x in g)), est, lo, hi)
    gf = [(np.concatenate([f[0] for f in r["flags"]]).astype(float), np.concatenate([f[1] for f in r["flags"]]).astype(float))
          for r in res if r["flags"]]
    est, lo, hi = boot_stat(gf, lambda a, b: kappa(a > 0.5, b > 0.5), rng, args.boot)
    fa = np.concatenate([g[0] for g in gf]) > 0.5; fb = np.concatenate([g[1] for g in gf]) > 0.5
    add("trunk_flag_gt20_kappa", "grid point", len(gf), int(len(fa)), est, lo, hi,
        f"flag rate 17pt {fa.mean():.3f}, 133pt {fb.mean():.3f}, both {(fa & fb).mean():.3f}, only17 {(fa & ~fb).mean():.3f}, only133 {(~fa & fb).mean():.3f}")

    # --- write
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"reliability_59.tsv", "w", encoding="utf-8") as f:
        f.write("metric\tlevel\tn_children\tn_rows\tvalue\tci_lo\tci_hi\tnote\n")
        for r in rows:
            f.write("\t".join(str(r[k]) if not isinstance(r[k], float) else f"{r[k]:.4f}" for k in
                              ("metric", "level", "n_children", "n_rows", "value", "ci_lo", "ci_hi", "note")) + "\n")
    per_child = [{k: v for k, v in r.items() if k not in ("yaw_frames", "ang_frames", "flags", "speed_rows", "trunk_rows")} for r in res]
    prov = provenance([COHORT, MF.TASK_SEGMENTS], params={"version": VERSION, "x_scale": X_SCALE, "kpt_conf": KPT_CONF,
                                                        "wb_score_min": WB_SCORE_MIN, "grid_s": GRID_S, "match_tol_s": MATCH_TOL_S,
                                                        "lag_s": LAG_S, "min_task_sec": MIN_TASK_SEC, "lean_deg": LEAN_DEG,
                                                        "frame_thin": FRAME_THIN, "boot": args.boot, "seed": args.seed,
                                                        "pyfeat_yaw": "Rodrigues -> R -> intrinsic YXZ, yaw negated (OpenCV y-down -> InsightFace image-right convention)"},
                      packages=("scipy", "pyyaml"))
    json.dump({"rows": rows, "per_child": per_child, "provenance": prov}, open(OUT_DIR / "reliability_59.json", "w"),
              ensure_ascii=False, indent=1, default=float)

    def fmt(r):
        ci = f" [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if np.isfinite(r["ci_lo"]) else ""
        return f"| {r['metric']} | {r['level']} | {r['n_children']} | {r['n_rows']} | {r['value']:.3f}{ci} | {r['note']} |"
    md = ["# 2 つの推定器の一致（頭の yaw: InsightFace 対 py-feat、上体の角度: 17 点対 133 点）", "",
          f"- 作成 {prov['created_at']}。スクリプト `gen3/scripts/frontiers_reliability_v1.py`（定義と座標系の説明は docstring）。"
          f"対象 {len(res)} 名、区間 {args.boot} 回の子どものブートストラップ（フレーム単位は {FRAME_THIN} フレームおき）",
          "- 信頼性（同じものを 2 つの独立した推定器で測ったときの一致）であって妥当性ではない。2 つは同じ失敗（横顔・遮蔽）を共有しうる",
          "- py-feat の頭の向きは Rodrigues の回転ベクトルなので回転行列に直して yaw を取り、OpenCV の y 下向きの座標系に合わせて符号を反転した"
          "（InsightFace の正 = 鼻が画面右へ）。符号の整合は文書上の座標系の定義によるもので、データへの当てはめではない",
          "", "| 指標 | 単位 | 子ども | 行 | 値 [95% 区間] | 備考 |", "|---|---|---|---|---|---|"]
    md += [fmt(r) for r in rows]
    (OUT_DIR / "reliability_59.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
