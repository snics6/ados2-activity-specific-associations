"""Child / examiner multimodal features per span (session, task union, each activity).

Design: the broad set of the manuscript (Supplementary Data Sheet 2, F1). No ADOS labels are read here.

Families, for role p in (child, examiner):
  M  motion   upper-body speed, wrist speed, 2-6 Hz wrist oscillation, trunk tilt
  F  face     face visible fraction, smile, AU variability, valence / arousal,
              head-yaw speed, looking towards the partner (GaT gaze)
  V  voice    talk fraction, utterance rate and length (speech-role detector, post-processed),
              F0 while only p speaks; loudness of the child relative to the examiner (difference of
              the medians, ratio of the spreads; v2); child laughter (sound-event detector)
and I, interaction across persons and modalities (contingencies with the chance
level subtracted, motion synchrony against a shifted surrogate, mutual gaze, distance).

Geometry: x is multiplied by 4/3 (non-square pixels) before any angle or distance;
lengths are divided by the person's median torso length (shoulder midpoint to hip midpoint; v1 used the
shoulder width), the distance between the two by the mean of both torso lengths (v2). The distance still
followed the camera set-up across sessions (v2: Spearman -0.38 with the room noise, +0.35 with the examiner's
shoulder width in pixels), so v3 keeps only the distance in an activity divided by the same session's
distance (I_distance_rel; not defined for the session span). Speeds use frames
LAG_S apart so that interlace jitter between neighbouring frames does not count as motion.

Contingency (W s window, responses r = onset times of the response signal):
  P_resp = share of triggers followed by a response within [x, x + W]
  P_base = share of time points g in the span with a response within [g, g + W]
  dP     = P_resp - P_base
Only triggers / time points whose window lies inside one stretch of the span and
whose response signal is observed for at least half of the window are used.

Inputs:  outputs/<ID>/roles/<ID>_roles_v2.npz, roles_detail/<ID>_roles_detail_v2.npz,
         diarization/<ID>_wavlm_role_v1_pp1.json (labelled IDs, leave-one-out) or
         <ID>_wavlm_role_v1_ens15_pp1.json, work/<ID>/audio_primitives/<ID>_{f0,loudness,sed}.npz,
         inputs/task_segments.json (hand-marked activity spans)          (all under $ADOS_ROOT, see gen3_paths.py)
Output:  outputs/<ID>/mm/<ID>_mm_features_v2.json

parse_time_text and the span handling follow
pairs/src/ados_extract/task_segments.py (copied 2026-10-23).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

from gen3_common import provenance, write_json  # noqa: E402
from gen3_paths import GEN3_ROOT, TASK_SEGMENTS_JSON, participant_output_dir, participant_work_dir, reference_dir, select_ids  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slices are expected (person out of view)

# Release (2026-10-30): set to "v2", the version of the frozen broad set (config/feature_set_v2.json), which the
# manuscript analyses read as outputs/<ID>/mm/<ID>_mm_features_v2.json. In the research copy the constant had moved on
# to "v3"; v3 differs from v2 only in replacing I_distance_med by I_distance_rel (the block guarded by VERSION == "v3"
# in process()). The v2 and v3 outputs of the 74 recordings were compared value by value: all 134,349 other values are
# identical.
VERSION = "v2"   # v1 (2026-10-23 evening): absolute loudness and distance / examiner shoulder width;
                 # v2 (2026-10-23 night): relative loudness, torso-length scale, absolute distance / torso lengths;
                 # v3 (2026-10-24): distance relative to the session (I_distance_rel), absolute distance dropped
TASK_SEGMENTS = TASK_SEGMENTS_JSON          # hand-marked activity spans (inputs/task_segments.json)
TASK_NAMES = {1: "construction", 2: "make_believe", 3: "joint_attention", 4: "demonstration",
              5: "picture", 6: "book", 7: "free_play", 8: "birthday", 9: "snack", 10: "routine"}
ROLES = ("child", "examiner")
X_SCALE = 4 / 3            # stored 1440 px grid -> square pixels
KP_MIN = 0.3               # keypoint confidence
LAG_S = 0.2                # frame distance for speeds
UPPER = (0, 5, 6, 7, 8, 9, 10)   # nose, shoulders, elbows, wrists (COCO)
OSC_WIN_S, OSC_STEP_S, OSC_BAND, OSC_TOTAL = 4.0, 2.0, (2.0, 6.0), (0.3, 6.0)
SMILE_ON = 0.5             # mean of blendshapes 44, 45 (mouthSmileLeft/Right)
AU_SKIP = ("AU20",)        # does not work in the model (author's evaluation)
LOOK_DEG, LOOK_INPLANE = 30.0, 0.3
ONSET_QUIET_S = 0.5        # a state onset needs this much "off" before it
F0_CONF = 0.5
LAUGH_CLASSES = ("Laughter", "Giggle", "Belly laugh", "Baby laughter")
REPLY_W, ORIENT_W, SMILE_W = 2.0, 3.0, 3.0
GAP_MAX = 5.0
SYNC_BIN_S, SYNC_WIN_S, SYNC_STEP_S, SYNC_MAXLAG_S, SYNC_SHIFT_S = 0.1, 10.0, 5.0, 3.0, 60.0
MIN_SPAN_S = 20.0
FIRST_S = 60.0             # equal-length windows: the first FIRST_S s of every activity (v2)
MANUAL_BRIDGE_S = 0.3      # manual utterances of one role closer than this are one turn


# ---------------------------------------------------------------- spans

def parse_time_text(text: str) -> float:
    """Manual time labels: 1分40秒, 3分, 15秒, 10:30, 1:03:50 (and 44;00)."""
    s = re.sub(r"[:;]+", ":", str(text).strip())
    if not s:
        raise ValueError("empty time string")
    parts = s.split(":")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        return float(int(parts[0]) * 60 + int(parts[1]))
    m = re.match(r"^\s*(\d+)分(?:(\d+)(?:秒)?)?\s*$", s)
    if m:
        return float(int(m.group(1)) * 60 + int(m.group(2) or 0))
    m = re.match(r"^\s*(\d+)秒\s*$", s)
    if m:
        return float(int(m.group(1)))
    raise ValueError(f"unrecognized time format: {text!r}")


def merge_spans(spans):
    xs = sorted((float(a), float(b)) for a, b in spans if b > a)
    out = []
    for a, b in xs:
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def task_spans(pid: str) -> dict[int, list[tuple[float, float]]] | None:
    doc = json.loads(TASK_SEGMENTS.read_text(encoding="utf-8"))
    if pid not in doc:
        return None
    by_task: dict[int, list] = {}
    for row in doc[pid]:
        t0, t1 = str(row.get("t0", "")).strip(), str(row.get("t1", "")).strip()
        if not t0 or not t1:
            continue
        a, b = parse_time_text(t0), parse_time_text(t1)
        if b > a:
            by_task.setdefault(int(row["task_id"]), []).append((a, b))
    return {k: merge_spans(v) for k, v in by_task.items()}


def in_spans(x: np.ndarray, spans) -> np.ndarray:
    m = np.zeros(len(x), bool)
    for a, b in spans:
        m |= (x >= a) & (x < b)
    return m


# ---------------------------------------------------------------- per-frame signals

def _nanmedian(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def _nanpct(x, q) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else float("nan")


def _lag_diff(a: np.ndarray, lag: int) -> np.ndarray:
    """a[i] - a[i - lag] (NaN for the first lag rows)."""
    out = np.full_like(a, np.nan, dtype=float)
    out[lag:] = a[lag:] - a[:-lag]
    return out


def body_signals(kp: np.ndarray, fps: float) -> dict:
    """kp (N, 17, 3) stored-grid x, y, confidence."""
    x = kp[..., 0].astype(float) * X_SCALE
    y = kp[..., 1].astype(float)
    ok = (kp[..., 2] >= KP_MIN) & np.isfinite(x) & np.isfinite(y)
    x[~ok], y[~ok] = np.nan, np.nan
    shx, shy = (x[:, 5] + x[:, 6]) / 2, (y[:, 5] + y[:, 6]) / 2
    hx, hy = (x[:, 11] + x[:, 12]) / 2, (y[:, 11] + y[:, 12]) / 2
    # scale = median torso length (shoulder midpoint to hip midpoint). The shoulder width (v1) shrinks when
    # the body turns away from the camera, and speeds divided by it followed the camera set-up (mm_quality_check.py)
    scale = _nanmedian(np.hypot(hx - shx, hy - shy))
    if not np.isfinite(scale):
        scale = _nanmedian(np.hypot(x[:, 5] - x[:, 6], y[:, 5] - y[:, 6]))
    lag = max(1, int(round(LAG_S * fps)))
    sp = np.hypot(_lag_diff(x, lag), _lag_diff(y, lag)) / (lag / fps) / scale   # (N, 17) torso lengths / s
    up = sp[:, list(UPPER)]
    n_ok = np.isfinite(up).sum(1)
    with np.errstate(all="ignore"):
        upper = np.where(n_ok >= 3, np.nanmedian(np.where(np.isfinite(up), up, np.nan), axis=1), np.nan)
        wrist = np.nanmean(sp[:, [9, 10]], axis=1)
    tilt = np.abs(np.degrees(np.arctan2(hx - shx, hy - shy)))
    # wrists relative to the shoulder midpoint, in torso lengths (for the oscillation index)
    rel = np.stack([(x[:, [9, 10]] - shx[:, None]) / scale, (y[:, [9, 10]] - shy[:, None]) / scale], -1)
    return {"upper": upper, "wrist": wrist, "tilt": tilt, "wrist_rel": rel, "scale": scale,
            "shoulder_mid": np.stack([shx, shy], 1), "nose": np.stack([x[:, 0], y[:, 0]], 1),
            "body_ok": np.isfinite(shx)}


def oscillation_windows(rel: np.ndarray, t: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Share of wrist-position power in 2-6 Hz over 0.3-6 Hz, per 4 s window (max of the two wrists)."""
    n = int(round(OSC_WIN_S * fps))
    step = int(round(OSC_STEP_S * fps))
    freqs = np.fft.rfftfreq(n, 1 / fps)
    band = (freqs >= OSC_BAND[0]) & (freqs <= OSC_BAND[1])
    total = (freqs >= OSC_TOTAL[0]) & (freqs <= OSC_TOTAL[1])
    win = np.hanning(n)
    centres, vals = [], []
    for i0 in range(0, len(t) - n, step):
        best = np.nan
        for w in (0, 1):
            seg = rel[i0:i0 + n, w, :]
            good = np.isfinite(seg).all(1)
            if good.mean() < 0.9:
                continue
            idx = np.arange(n)
            p = 0.0
            pb = 0.0
            for d in (0, 1):
                s = np.interp(idx, idx[good], seg[good, d])
                s = s - np.polyval(np.polyfit(idx, s, 1), idx)
                spec = np.abs(np.fft.rfft(s * win)) ** 2
                p += spec[total].sum()
                pb += spec[band].sum()
            if p > 0:
                r = pb / p
                best = r if not np.isfinite(best) else max(best, r)
        centres.append(t[i0 + n // 2])
        vals.append(best)
    return np.asarray(centres), np.asarray(vals, float)


def look_towards(gaze: np.ndarray, own_head: np.ndarray, other_head: np.ndarray) -> np.ndarray:
    """1.0 / 0.0 / NaN: is the 2-D projection of the GaT gaze within LOOK_DEG of the partner's head.

    GaT camera axes: +x image left, +y up, +z away. In image coordinates (x right, y down)
    the in-plane gaze is (-g_x, -g_y). Heads are in square-pixel coordinates.
    """
    g2 = np.stack([-gaze[:, 0], -gaze[:, 1]], 1).astype(float)
    d = (other_head - own_head).astype(float)
    ng, nd = np.linalg.norm(g2, axis=1), np.linalg.norm(d, axis=1)
    with np.errstate(all="ignore"):
        cos = (g2 * d).sum(1) / (ng * nd)
    out = (cos >= np.cos(np.radians(LOOK_DEG))) & (ng >= LOOK_INPLANE)
    res = out.astype(float)
    res[~(np.isfinite(cos) & np.isfinite(ng))] = np.nan
    return res


def state_onsets(state: np.ndarray, t: np.ndarray, fps: float) -> np.ndarray:
    """Times where a 0/1/NaN state turns on after at least ONSET_QUIET_S of observed 'off'."""
    q = max(1, int(round(ONSET_QUIET_S * fps)))
    s = state
    on = (s[1:] == 1) & (s[:-1] == 0)
    idx = np.flatnonzero(on) + 1
    keep = [i for i in idx if i >= q and np.all(s[i - q:i] == 0)]
    return t[keep]


# ---------------------------------------------------------------- contingency

def contingency(triggers: np.ndarray, responses: np.ndarray, spans, w: float,
                observed: tuple[np.ndarray, np.ndarray] | None = None, grid_s: float = 0.1) -> dict:
    """dP = P(response within w after a trigger) - P(response within w after a random time).

    observed = (t, bool mask): the response signal must be observed in at least half
    of the window for a trigger / time point to count.
    """
    responses = np.sort(np.asarray(responses, float))

    def usable(x: float) -> bool:
        if not any(a <= x and x + w <= b for a, b in spans):
            return False
        if observed is None:
            return True
        tt, ok = observed
        i0, i1 = np.searchsorted(tt, [x, x + w])
        return i1 > i0 and ok[i0:i1].mean() >= 0.5

    def hit(x: float) -> bool:
        j = np.searchsorted(responses, x)
        return j < len(responses) and responses[j] <= x + w

    trig = [x for x in np.asarray(triggers, float) if usable(x)]
    grid = [g for a, b in spans for g in np.arange(a, b - w, grid_s) if usable(g)]
    if len(trig) < 5 or len(grid) < 20:
        return {"dP": np.nan, "P_resp": np.nan, "P_base": np.nan, "n": len(trig)}
    pr = float(np.mean([hit(x) for x in trig]))
    pb = float(np.mean([hit(g) for g in grid]))
    return {"dP": pr - pb, "P_resp": pr, "P_base": pb, "n": len(trig)}


# ---------------------------------------------------------------- motion synchrony

def bin_series(x: np.ndarray, fps: float, bin_s: float) -> np.ndarray:
    k = max(1, int(round(bin_s * fps)))
    n = len(x) // k
    with np.errstate(all="ignore"):
        return np.nanmean(x[: n * k].reshape(n, k), axis=1)


def sync_windows(a: np.ndarray, b: np.ndarray, bin_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Per window: max over lags of |Pearson r| between a and lagged b, as Fisher z."""
    win, step, ml = (int(round(v / bin_s)) for v in (SYNC_WIN_S, SYNC_STEP_S, SYNC_MAXLAG_S))
    centres, z = [], []
    for i0 in range(ml, len(a) - win - ml, step):
        x = a[i0:i0 + win]
        best = np.nan
        for lag in range(-ml, ml + 1):
            y = b[i0 + lag:i0 + lag + win]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.mean() < 0.8:
                continue
            xs, ys = x[ok], y[ok]
            if xs.std() == 0 or ys.std() == 0:
                continue
            r = abs(float(np.corrcoef(xs, ys)[0, 1]))
            best = r if not np.isfinite(best) else max(best, r)
        centres.append((i0 + win / 2) * bin_s)
        z.append(np.arctanh(min(best, 0.999)) if np.isfinite(best) else np.nan)
    return np.asarray(centres), np.asarray(z, float)


# ---------------------------------------------------------------- loading

def diarization_path(pid: str) -> Path:
    d = participant_output_dir(pid) / "diarization"
    loo = d / f"{pid}_wavlm_role_v1_pp1.json"
    return loo if loo.exists() else d / f"{pid}_wavlm_role_v1_ens15_pp1.json"


def manual_labels_path(pid: str) -> Path:
    return reference_dir(pid) / f"{pid}_manual_labels_v1.json"


def turns(pid: str, source: str = "auto") -> dict[str, np.ndarray]:
    """Child / adult speech turns. auto: the speech-role detector (post-processed);
    manual: the hand-labelled utterances (examiner and parent = adult), joined across
    gaps shorter than MANUAL_BRIDGE_S (only for the 15 labelled IDs; for checking the features)."""
    out = {"child": [], "examiner": []}
    if source == "manual":
        for u in json.loads(manual_labels_path(pid).read_text())["utterances"]:
            out["child" if u["speaker"] == "child" else "examiner"].append((u["start"], u["end"]))
        joined = {}
        for k, v in out.items():
            acc = []
            for a, b in sorted(v):
                if acc and a - acc[-1][1] < MANUAL_BRIDGE_S:
                    acc[-1][1] = max(acc[-1][1], b)
                else:
                    acc.append([a, b])
            joined[k] = acc
        out = joined
    else:
        doc = json.loads(diarization_path(pid).read_text())
        for u in doc["speaker_diarization"]:
            out["child" if u["speaker"] == "child" else "examiner"].append((u["start"], u["end"]))
    return {k: np.asarray(sorted(v), float).reshape(-1, 2) for k, v in out.items()}


def turn_mask(tt: np.ndarray, tr: np.ndarray) -> np.ndarray:
    m = np.zeros(len(tt), bool)
    for a, b in tr:
        i0, i1 = np.searchsorted(tt, [a, b])
        m[i0:i1] = True
    return m


# ---------------------------------------------------------------- features of one span

def span_features(S, sig: dict) -> dict:
    t, fps = sig["t"], sig["fps"]
    fm = in_spans(t, S)
    dur = float(sum(b - a for a, b in S))
    out: dict[str, float] = {"span_duration_s": dur}
    loud_by_role: dict[str, np.ndarray] = {}
    for p in ROLES:
        b, f = sig[p]["body"], sig[p]
        # quality
        out[f"q_{p}_body_frac"] = float(b["body_ok"][fm].mean())
        out[f"q_{p}_face_frac"] = float(f["face_ok"][fm].mean())
        out[f"q_{p}_gaze_frac"] = float(np.isfinite(f["look"][fm]).mean())
        # motion
        out[f"{p}_M_upper_speed_med"] = _nanmedian(b["upper"][fm])
        out[f"{p}_M_upper_speed_p90"] = _nanpct(b["upper"][fm], 90)
        out[f"{p}_M_wrist_speed_med"] = _nanmedian(b["wrist"][fm])
        out[f"{p}_M_wrist_speed_p90"] = _nanpct(b["wrist"][fm], 90)
        oc, ov = f["osc"]
        out[f"{p}_M_wrist_osc_p90"] = _nanpct(ov[in_spans(oc, S)], 90)
        out[f"{p}_M_trunk_tilt_med"] = _nanmedian(b["tilt"][fm])
        # face, head, gaze
        bf = b["body_ok"][fm]
        out[f"{p}_F_face_visible_frac"] = float(f["face_ok"][fm][bf].mean()) if bf.any() else np.nan
        sm = f["smile"][fm]
        out[f"{p}_F_smile_med"] = _nanmedian(sm)
        out[f"{p}_F_smile_frac"] = float(np.nanmean(sm >= SMILE_ON)) if np.isfinite(sm).any() else np.nan
        au = f["au"][fm]
        okau = np.isfinite(au).all(1)
        out[f"{p}_F_au_variability"] = float(np.mean(np.std(au[okau], axis=0))) if okau.sum() > 30 else np.nan
        out[f"{p}_F_valence_med"] = _nanmedian(f["valence"][fm])
        out[f"{p}_F_arousal_med"] = _nanmedian(f["arousal"][fm])
        out[f"{p}_F_head_yaw_speed_med"] = _nanmedian(f["yaw_speed"][fm])
        lk = f["look"][fm]
        out[f"{p}_F_look_partner_frac"] = float(np.nanmean(lk)) if np.isfinite(lk).any() else np.nan
        # voice
        tr = sig["turns"][p]
        tr_in = [(max(a, s0), min(c, s1)) for a, c in tr for s0, s1 in S if min(c, s1) > max(a, s0)]
        talk = sum(c - a for a, c in tr_in)
        onsets = [a for a, c in tr if any(s0 <= a < s1 for s0, s1 in S)]
        out[f"{p}_V_talk_frac"] = talk / dur
        out[f"{p}_V_utt_per_min"] = len(onsets) / (dur / 60)
        lens = [c - a for a, c in tr if any(s0 <= a < s1 for s0, s1 in S)]
        out[f"{p}_V_utt_len_med"] = _nanmedian(lens)
        am = in_spans(sig["at"], S) & sig["only"][p]
        f0 = sig["f0"][am]
        f0 = f0[np.isfinite(f0)]
        st = 12 * np.log2(f0 / 100.0) if f0.size else f0
        out[f"{p}_V_f0_med_st"] = _nanmedian(st)
        out[f"{p}_V_f0_range_st"] = (_nanpct(st, 90) - _nanpct(st, 10)) if st.size >= 50 else np.nan
        ld = sig["loud"][am]
        loud_by_role[p] = ld[np.isfinite(ld)]
    # loudness only relative to the other person in the same recording: the absolute level and its spread
    # follow the recording (room noise, camera distance; mm_quality_check.py), which cancels in the difference
    lc_, le_ = loud_by_role["child"], loud_by_role["examiner"]
    ok_ = lc_.size >= 50 and le_.size >= 50
    out["child_V_loud_diff_db"] = float(np.median(lc_) - np.median(le_)) if ok_ else np.nan
    out["child_V_loud_sd_ratio"] = float(np.std(lc_) / np.std(le_)) if ok_ and np.std(le_) > 0 else np.nan
    sm_ = in_spans(sig["st"], S) & sig["sed_only_child"]
    out["child_V_laugh_mean"] = float(np.mean(sig["laugh"][sm_])) if sm_.sum() >= 25 else np.nan

    # interaction
    c_tr, e_tr = sig["turns"]["child"], sig["turns"]["examiner"]
    r = contingency(e_tr[:, 1], c_tr[:, 0], S, REPLY_W)
    out["I_child_reply_dP"] = r["dP"]
    r = contingency(c_tr[:, 1], e_tr[:, 0], S, REPLY_W)
    out["I_examiner_reply_dP"] = r["dP"]
    gaps = []
    for e_end in e_tr[:, 1]:
        if not any(s0 <= e_end < s1 for s0, s1 in S):
            continue
        j = np.searchsorted(c_tr[:, 0], e_end)
        if j < len(c_tr) and c_tr[j, 0] - e_end <= GAP_MAX:
            gaps.append(c_tr[j, 0] - e_end)
    out["I_child_reply_gap_med"] = _nanmedian(gaps)
    ch, ex = sig["child"], sig["examiner"]
    r = contingency(e_tr[:, 0], ch["look_on"], S, ORIENT_W, (t, np.isfinite(ch["look"])))
    out["I_child_look_after_examiner_speech_dP"] = r["dP"]
    r = contingency(c_tr[:, 0], ex["look_on"], S, ORIENT_W, (t, np.isfinite(ex["look"])))
    out["I_examiner_look_after_child_speech_dP"] = r["dP"]
    r = contingency(ex["smile_on"], ch["smile_on"], S, SMILE_W, (t, np.isfinite(ch["smile"])))
    out["I_child_smile_after_examiner_smile_dP"] = r["dP"]
    r = contingency(ch["smile_on"], ex["smile_on"], S, SMILE_W, (t, np.isfinite(ex["smile"])))
    out["I_examiner_smile_after_child_smile_dP"] = r["dP"]
    zc, zr = sig["sync_real"]
    zc2, zs = sig["sync_surr"]
    real = zr[in_spans(zc, S)]
    surr = zs[in_spans(zc2, S)]
    if np.isfinite(real).sum() >= 3 and np.isfinite(surr).sum() >= 3:
        out["I_motion_sync_excess"] = float(np.nanmean(real) - np.nanmean(surr))
    else:
        out["I_motion_sync_excess"] = np.nan
    lc, le = ch["look"][fm], ex["look"][fm]
    both = np.isfinite(lc) & np.isfinite(le)
    if both.sum() >= 100:
        out["I_mutual_gaze_excess"] = float(np.mean((lc[both] == 1) & (le[both] == 1))
                                            - np.mean(lc[both]) * np.mean(le[both]))
    else:
        out["I_mutual_gaze_excess"] = np.nan
    dd = np.linalg.norm(ch["body"]["shoulder_mid"][fm] - ex["body"]["shoulder_mid"][fm], axis=1)
    out["I_distance_med"] = _nanmedian(dd / ((ch["body"]["scale"] + ex["body"]["scale"]) / 2))
    return {k: (None if (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 6))
            for k, v in out.items()}


# ---------------------------------------------------------------- one participant

def head_centre(face_box: np.ndarray, nose: np.ndarray) -> np.ndarray:
    fx = (face_box[:, 0] + face_box[:, 2]) / 2 * X_SCALE
    fy = (face_box[:, 1] + face_box[:, 3]) / 2
    h = np.stack([fx, fy], 1).astype(float)
    miss = ~np.isfinite(h).all(1)
    h[miss] = nose[miss]
    return h


def build_signals(pid: str, turn_source: str = "auto") -> tuple[dict, list[Path]]:
    out_dir = participant_output_dir(pid)
    roles_p = out_dir / "roles" / f"{pid}_roles_v2.npz"
    det_p = out_dir / "roles_detail" / f"{pid}_roles_detail_v2.npz"
    det_json = json.loads((out_dir / "roles_detail" / f"{pid}_roles_detail_v2.json").read_text())
    names = det_json["names"]
    names = json.loads(names.replace("'", '"')) if isinstance(names, str) else names
    au_keep = [i for i, n in enumerate(names["au"]) if n not in AU_SKIP]
    ap = participant_work_dir(pid) / "audio_primitives"
    f0_p, ld_p, sed_p = (ap / f"{pid}_{n}.npz" for n in ("f0", "loudness", "sed"))
    R = np.load(roles_p)
    D = np.load(det_p)
    t = R["t"]
    fps = 1.0 / float(np.median(np.diff(t)))
    sig: dict = {"t": t, "fps": fps}
    for p in ROLES:
        body = body_signals(R[f"{p}_body_kpts"], fps)
        face_ok = np.isfinite(R[f"{p}_face_score"])
        bs = D[f"{p}_blendshapes"].astype(float)
        smile = (bs[:, 44] + bs[:, 45]) / 2
        yaw = R[f"{p}_head_pose"][:, 1].astype(float)
        lag = max(1, int(round(LAG_S * fps)))
        sig[p] = {"body": body, "face_ok": face_ok, "smile": smile,
                  "au": D[f"{p}_au"].astype(float)[:, au_keep],
                  "valence": D[f"{p}_valence"].astype(float), "arousal": D[f"{p}_arousal"].astype(float),
                  "yaw_speed": np.abs(_lag_diff(yaw, lag)) / (lag / fps),
                  "gaze": D[f"{p}_gat_gaze"].astype(float),
                  "head": head_centre(R[f"{p}_face_box"].astype(float), body["nose"])}
        sig[p]["osc"] = oscillation_windows(body["wrist_rel"], t, fps)
    for p, q in (("child", "examiner"), ("examiner", "child")):
        lk = look_towards(sig[p]["gaze"], sig[p]["head"], sig[q]["head"])
        sig[p]["look"] = lk
        sig[p]["look_on"] = state_onsets(lk, t, fps)
        sm = np.where(np.isfinite(sig[p]["smile"]), (sig[p]["smile"] >= SMILE_ON).astype(float), np.nan)
        sig[p]["smile_on"] = state_onsets(sm, t, fps)
    # audio
    sig["turns"] = turns(pid, turn_source)
    F0 = np.load(f0_p)
    at = 0.01 * np.arange(len(F0["swift_f0_hz"]))
    f0 = F0["swift_f0_hz"].astype(float)
    f0[(F0["swift_confidence"].astype(float) < F0_CONF) | ~F0["valid"] | (f0 <= 0)] = np.nan
    L = np.load(ld_p)
    loud = L["level_dbfs"].astype(float)
    loud[~L["valid"]] = np.nan
    cm, em = turn_mask(at, sig["turns"]["child"]), turn_mask(at, sig["turns"]["examiner"])
    sig.update({"at": at, "f0": f0, "loud": loud[: len(at)],
                "only": {"child": cm & ~em, "examiner": em & ~cm}})
    S_ = np.load(sed_p)
    classes = list(S_["classes"])
    st = 0.04 * np.arange(len(S_["prob"])) + 0.02
    laugh = S_["prob"][:, [classes.index(c) for c in LAUGH_CLASSES]].astype(float).max(1)
    sc, se = turn_mask(st, sig["turns"]["child"]), turn_mask(st, sig["turns"]["examiner"])
    sig.update({"st": st, "laugh": laugh, "sed_only_child": sc & ~se & S_["valid"]})
    # motion synchrony on 0.1 s bins, real and with the examiner shifted by SYNC_SHIFT_S
    a = bin_series(sig["child"]["body"]["upper"], fps, SYNC_BIN_S)
    b = bin_series(sig["examiner"]["body"]["upper"], fps, SYNC_BIN_S)
    sig["sync_real"] = sync_windows(a, b, SYNC_BIN_S)
    k = int(round(SYNC_SHIFT_S / SYNC_BIN_S))
    c1, z1 = sync_windows(a, np.roll(b, k), SYNC_BIN_S)
    _, z2 = sync_windows(a, np.roll(b, -k), SYNC_BIN_S)
    sig["sync_surr"] = (c1, np.nanmean(np.stack([z1, z2]), axis=0))
    inputs = [roles_p, det_p, manual_labels_path(pid) if turn_source == "manual" else diarization_path(pid),
              f0_p, ld_p, sed_p]
    return sig, inputs


def out_path(pid: str, turn_source: str = "auto") -> Path:
    suffix = "" if turn_source == "auto" else "_manualturns"
    return participant_output_dir(pid) / "mm" / f"{pid}_mm_features_{VERSION}{suffix}.json"


def cut_spans(sp, start: float, length: float):
    """The part of a span set from `start` to `start + length` seconds of accumulated span time."""
    out, acc = [], 0.0
    for a, b in sp:
        lo, hi = max(a, a + (start - acc)), min(b, a + (start + length - acc))
        if hi > lo:
            out.append((lo, hi))
        acc += b - a
    return out


def run(pid: str, turn_source: str = "auto") -> str:
    sig, inputs = build_signals(pid, turn_source)
    t = sig["t"]
    spans: dict[str, list] = {"session": [(float(t[0]), float(t[-1]) + 1 / sig["fps"])]}
    ts = task_spans(pid)
    if ts:
        inputs.append(TASK_SEGMENTS)
        spans["tasks_union"] = merge_spans([s for v in ts.values() for s in v])
        for tid, sp in ts.items():
            total = sum(b - a for a, b in sp)
            name = f"task{tid:02d}_{TASK_NAMES[tid]}"
            if total >= MIN_SPAN_S:
                spans[name] = sp
            # v2: halves (split-half reliability) and the first FIRST_S s (equal length across activities)
            if total >= 2 * MIN_SPAN_S:
                spans[f"{name}__half1"] = cut_spans(sp, 0.0, total / 2)
                spans[f"{name}__half2"] = cut_spans(sp, total / 2, total / 2)
            if total >= FIRST_S:
                spans[f"{name}__first{int(FIRST_S)}"] = cut_spans(sp, 0.0, FIRST_S)
    feats = {name: span_features(sp, sig) for name, sp in spans.items()}
    # v3: distance relative to the whole session (the camera set-up is fixed within a session); not in v2
    if VERSION == "v3":
        d0 = feats["session"]["I_distance_med"]
        for name, f in feats.items():
            d = f.pop("I_distance_med")
            if name != "session":
                f["I_distance_rel"] = None if d is None or not d0 else round(d / d0, 6)
    out = out_path(pid, turn_source)
    write_json(out, {
        "participant_id": pid, "version": VERSION, "design": "gen3/frontiers/DESIGN_multimodal_v1.md",
        "spans": {k: [[round(a, 3), round(b, 3)] for a, b in v] for k, v in spans.items()},
        "features": feats,
        "provenance": provenance(inputs, params={
            "x_scale": X_SCALE, "kp_min": KP_MIN, "lag_s": LAG_S, "upper": UPPER,
            "osc": [OSC_WIN_S, OSC_STEP_S, OSC_BAND, OSC_TOTAL], "smile_on": SMILE_ON, "au_skip": AU_SKIP,
            "look": [LOOK_DEG, LOOK_INPLANE], "onset_quiet_s": ONSET_QUIET_S, "f0_conf": F0_CONF,
            "laugh_classes": LAUGH_CLASSES, "windows": {"reply": REPLY_W, "orient": ORIENT_W, "smile": SMILE_W},
            "gap_max": GAP_MAX, "sync": [SYNC_BIN_S, SYNC_WIN_S, SYNC_STEP_S, SYNC_MAXLAG_S, SYNC_SHIFT_S],
            "min_span_s": MIN_SPAN_S, "first_s": FIRST_S, "turn_source": turn_source, "manual_bridge_s": MANUAL_BRIDGE_S,
            "diarization": manual_labels_path(pid).name if turn_source == "manual" else diarization_path(pid).name}),
    })
    return f"{pid}: {len(spans)} spans"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--turns", choices=("auto", "manual"), default="auto",
                    help="manual: speech turns from the hand labels (labelled IDs only), written as *_manualturns.json")
    args = ap.parse_args()
    pids = select_ids(args.participant_id, args.all)
    if args.skip_done:
        pids = [p for p in pids
                if not out_path(p, args.turns).exists()]
    if args.turns == "manual":
        pids = [p for p in pids if manual_labels_path(p).exists()]

    if args.workers <= 1:
        for pid in pids:
            try:
                print(run(pid, args.turns), flush=True)
            except Exception:
                print(f"{pid}: FAILED", flush=True)
                traceback.print_exc()
        return
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {pid: ex.submit(run, pid, args.turns) for pid in pids}
        for pid, fu in futs.items():
            try:
                print(fu.result(), flush=True)
            except Exception:
                print(f"{pid}: FAILED", flush=True)
                traceback.print_exc()


if __name__ == "__main__":
    main()
