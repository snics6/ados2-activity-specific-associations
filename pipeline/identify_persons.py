"""Session identities and child / adult roles from the per-frame visual analysis.

Steps (per ID, 1440x1080 camera, gen3 session timeline):
 1. Track persons within each part: frame-to-frame Hungarian matching on box IoU
    (IoU = intersection area / union area), IoU >= 0.3, gaps up to 0.5 s.
 2. Attach each face to the person whose head point (mean of nose/eye/ear keypoints)
    is closest to the face centre (Hungarian; within one face width, inside the box).
 3. Cluster tracks over the whole session by their mean ArcFace embedding
    (average-linkage on cosine distance) into identities.
 3b. (v2) Split tracks where the faces switch person: an IoU track can jump to the
    other person when two people overlap. Each good face votes for the nearest
    main-identity mean embedding when it is nearer by >= 0.1 in cosine similarity;
    a majority filter over 31 consecutive votes (about 1 s) removes short flips,
    and the track is cut halfway between the last and first face of two runs.
    The mean embeddings are recomputed from the result and the votes repeated once.
 4. Mouth activity per face: inner-lip gap (68-point iBUG 61-67, 62-66, 63-65)
    divided by face height (27 nose bridge - 8 chin); activity = standard
    deviation over a centred 0.5 s window of the identity's own series.
 5. Role score per identity:
      d = (mean activity when only the child speaks - mean activity when only an adult speaks) / std
    with "who speaks" from the audio role detector (p >= 0.5; wavlm_role_v1 leave-one-out
    for labelled IDs, wavlm_role_v1_ens15 fold ensemble for the others), and,
    for labelled IDs, also from the manual labels (d_ref, for checking only).
    Child = the identity with the largest d among the main identities.
 6. Audio/video offset per part: lag (video frames) maximising the correlation of
    the child's mouth activity with the child-speech probability (and the same for
    the examiner); positive lag = the mouth moves after the audio.
 7. A contact sheet of face crops per identity for visual checking.

Inputs:  gen3/work/<ID>/visual/<ID>_part<i>_visual.npz,
         gen3/outputs/<ID>/diarization/<ID>_wavlm_role_v1{,_ens15}_prob.npz,
         gen3/outputs/<ID>/reference/<ID>_manual_labels_v1.json (if present)
Outputs (VERSION v2; v1 = without step 3b):
         gen3/work/<ID>/visual/<ID>_identity_v2.npz   per-detection track / identity / mouth
         gen3/outputs/<ID>/visual/<ID>_identities_v2.json
         gen3/outputs/<ID>/visual/<ID>_identities_v2.jpg
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import provenance, session_parts, write_json  # noqa: E402
from gen3_paths import (  # noqa: E402
    check_writable, input_videos, participant_output_dir, participant_work_dir, reference_dir, select_ids,
)

VERSION = "v2"
PERSON_MIN_SCORE, IOU_MIN, MAX_GAP_S = 0.5, 0.3, 0.5
FACE_MIN_SCORE, FACE_MIN_WIDTH, TRACK_MIN_FACES = 0.6, 40, 5
CLUSTER_COS_DIST = 0.6          # average-linkage cut (cosine similarity 0.4)
MAIN_MIN_SHARE = 0.05           # identities with >= 5% of the face frames are "main"
RELABEL_MARGIN, RELABEL_WIN, RELABEL_ROUNDS = 0.1, 31, 2  # step 3b
ACT_WIN_S, MAX_ABS_YAW = 0.5, 75.0
AUDIO_SYSTEMS = ("wavlm_role_v1", "wavlm_role_v1_ens15")  # first one present: leave-one-out, else ensemble
LAG_S = 1.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def track_persons(frame: np.ndarray, box: np.ndarray, score: np.ndarray, max_gap: int) -> np.ndarray:
    """Track id per person detection (-1 for low-score detections)."""
    tid = np.full(len(frame), -1, np.int32)
    active: dict[int, tuple[int, np.ndarray]] = {}  # track -> (last frame, last box)
    next_id = 0
    order = np.argsort(frame, kind="stable")
    bounds = np.flatnonzero(np.diff(frame[order])) + 1
    for idx in np.split(order, bounds):
        idx = idx[score[idx] >= PERSON_MIN_SCORE]
        if not len(idx):
            continue
        f = int(frame[idx[0]])
        live = [t for t, (lf, _) in active.items() if f - lf <= max_gap]
        matched = set()
        if live:
            iou = iou_matrix(np.stack([active[t][1] for t in live]), box[idx])
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= IOU_MIN:
                    tid[idx[c]] = live[r]
                    active[live[r]] = (f, box[idx[c]])
                    matched.add(c)
        for c in range(len(idx)):
            if c not in matched:
                tid[idx[c]] = next_id
                active[next_id] = (f, box[idx[c]])
                next_id += 1
    return tid


def segment_track(frames: np.ndarray, votes: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut one track where the identity voted by its faces changes (step 3b).

    frames: sorted frame numbers of the track's voting faces; votes: identity per face.
    Returns the segment start frames (the first is -inf) and each segment's identity.
    """
    labs = np.unique(votes)
    if len(labs) == 1:
        return np.array([-np.inf]), labs
    # centred moving sum of the same length as votes ("same" mode returns win values when votes is shorter)
    h = (win - 1) // 2
    counts = np.stack([np.convolve((votes == lab).astype(float), np.ones(win))[h: h + len(votes)] for lab in labs])
    smooth = labs[counts.argmax(0)]
    change = np.flatnonzero(smooth[1:] != smooth[:-1]) + 1
    starts = np.concatenate([[-np.inf], (frames[change - 1] + frames[change]) / 2])
    return starts, smooth[np.concatenate([[0], change])]


def head_point(kpts: np.ndarray, box: np.ndarray) -> np.ndarray:
    k = kpts[:5]
    v = k[:, 2] >= 0.3
    if v.any():
        return k[v, :2].mean(0)
    return np.array([(box[0] + box[2]) / 2, box[1] + 0.12 * (box[3] - box[1])])


def attach_faces(d: dict, ptrack: np.ndarray) -> np.ndarray:
    """Index of the person detection each face belongs to (-1 if none)."""
    owner = np.full(len(d["face_frame"]), -1, np.int64)
    pf = d["person_frame"]
    for f in np.unique(d["face_frame"]):
        fi = np.flatnonzero(d["face_frame"] == f)
        pi = np.flatnonzero((pf == f) & (ptrack >= 0))
        if not len(pi):
            continue
        fb = d["face_box"][fi]
        fc = np.stack([(fb[:, 0] + fb[:, 2]) / 2, (fb[:, 1] + fb[:, 3]) / 2], 1)
        fw = fb[:, 2] - fb[:, 0]
        hp = np.stack([head_point(d["person_kpts"][j], d["person_box"][j]) for j in pi])
        cost = np.linalg.norm(fc[:, None] - hp[None], axis=2) / fw[:, None]
        pb = d["person_box"][pi]
        inside = ((fc[:, None, 0] >= pb[None, :, 0]) & (fc[:, None, 0] <= pb[None, :, 2]) &
                  (fc[:, None, 1] >= pb[None, :, 1]) & (fc[:, None, 1] <= pb[None, :, 3]))
        cost = np.where(inside, cost, 1e6)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] <= 1.0:
                owner[fi[r]] = pi[c]
    return owner


def mouth_open(lmk68: np.ndarray) -> np.ndarray:
    xy = lmk68[:, :, :2]
    gap = (np.linalg.norm(xy[:, 61] - xy[:, 67], axis=1) + np.linalg.norm(xy[:, 62] - xy[:, 66], axis=1)
           + np.linalg.norm(xy[:, 63] - xy[:, 65], axis=1)) / 3
    return gap / (np.linalg.norm(xy[:, 27] - xy[:, 8], axis=1) + 1e-6)


def rolling_std(x: np.ndarray, win: int, min_valid: int) -> np.ndarray:
    """Centred rolling standard deviation ignoring NaN; NaN where fewer than min_valid values."""
    v = ~np.isnan(x)
    z = np.where(v, x, 0.0)
    k = np.ones(win)
    n = np.convolve(v.astype(float), k, "same")
    s1 = np.convolve(z, k, "same")
    s2 = np.convolve(z * z, k, "same")
    var = np.where(n > 0, s2 / np.maximum(n, 1) - (s1 / np.maximum(n, 1)) ** 2, np.nan)
    return np.where(n >= min_valid, np.sqrt(np.clip(var, 0, None)), np.nan)


def effect_size(a: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> tuple[float, int, int]:
    v = ~np.isnan(a)
    x, y = a[v & pos], a[v & neg]
    if len(x) < 30 or len(y) < 30:
        return float("nan"), len(x), len(y)
    sd = np.sqrt((x.var() + y.var()) / 2) + 1e-9
    return float((x.mean() - y.mean()) / sd), len(x), len(y)


def best_lag(a: np.ndarray, p: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag L maximising corr(a(t), p(t - L)) over frames where a is valid."""
    best = (0, -np.inf)
    for L in range(-max_lag, max_lag + 1):
        if L >= 0:
            x, y = a[L:], p[: len(p) - L]
        else:
            x, y = a[:L], p[-L:]
        v = ~np.isnan(x) & ~np.isnan(y)
        if v.sum() < 300:
            continue
        c = np.corrcoef(x[v], y[v])[0, 1]
        if c > best[1]:
            best = (L, float(c))
    return best


def contact_sheet(pid: str, parts: list[dict], picks: dict, info: dict, path: Path) -> None:
    rows = []
    for ident, items in picks.items():
        crops = []
        for part_i, f, box in items:
            vid = parts[part_i]["path"]
            t = f / parts[part_i]["video"]["fps"]
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(vid), "-frames:v", "1",
                                  "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
            if len(raw) != 1080 * 1440 * 3:  # the seek finds no frame near the end of some videos
                crops.append(np.full((160, 160, 3), 128, np.uint8))
                continue
            img = np.frombuffer(raw, np.uint8).reshape(1080, 1440, 3)
            x1, y1, x2, y2 = box.astype(int)
            w, h = x2 - x1, y2 - y1
            crop = img[max(y1 - h // 2, 0): y2 + h // 2, max(x1 - w // 2, 0): x2 + w // 2]
            crops.append(cv2.resize(crop, (160, 160)))
        while len(crops) < 6:
            crops.append(np.zeros((160, 160, 3), np.uint8))
        label = np.full((40, 160 * 6, 3), 255, np.uint8)
        i = info[ident]
        cv2.putText(label, f"id {ident}  role {i['role']}  d={i['d_audio']:.2f}  frames {i['share']:.0%}",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        rows.append(np.vstack([label, np.hstack(crops)]))
    if rows:
        path = check_writable(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.vstack(rows))


def process(pid: str, camera: str) -> dict:
    parts = session_parts(input_videos(pid), camera)
    vdir = participant_work_dir(pid) / "visual"
    data = [dict(np.load(vdir / f"{pid}_part{p['part']}_visual.npz")) for p in parts]

    # 1-2. tracks and face owners per part; global track key = part * 100000 + track
    gtrack_p, owner_f = [], []
    for d in data:
        max_gap = int(round(MAX_GAP_S * float(d["fps"])))
        tr = track_persons(d["person_frame"], d["person_box"], d["person_score"], max_gap)
        gtrack_p.append(tr)
        owner_f.append(attach_faces(d, tr))

    # 3. cluster tracks by mean face embedding
    track_emb: dict[int, list[np.ndarray]] = {}
    for pi, (d, tr, ow) in enumerate(zip(data, gtrack_p, owner_f)):
        w = d["face_box"][:, 2] - d["face_box"][:, 0]
        good = (ow >= 0) & (d["face_score"] >= FACE_MIN_SCORE) & (w >= FACE_MIN_WIDTH)
        for fi in np.flatnonzero(good):
            track_emb.setdefault(pi * 100000 + int(tr[ow[fi]]), []).append(d["face_embedding"][fi].astype(np.float32))
    keys = [k for k, v in track_emb.items() if len(v) >= TRACK_MIN_FACES]
    means = np.stack([np.mean(track_emb[k], 0) for k in keys])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    weights = np.array([len(track_emb[k]) for k in keys])
    if len(keys) > 1:
        labels = fcluster(linkage(means, "average", metric="cosine"), CLUSTER_COS_DIST, "distance")
    else:
        labels = np.ones(len(keys), int)
    # renumber identities by number of face frames (0 = most frequent)
    sizes = {c: weights[labels == c].sum() for c in np.unique(labels)}
    rank = {c: i for i, c in enumerate(sorted(sizes, key=lambda c: -sizes[c]))}
    track_ident = {k: rank[c] for k, c in zip(keys, labels)}
    total_face = sum(sizes.values())
    idents = sorted(set(track_ident.values()))
    main = [i for i in idents if sum(weights[np.array([track_ident[k] == i for k in keys])]) / total_face
            >= MAIN_MIN_SHARE]

    # 3b. per-detection identities, tracks of main identities cut where the faces switch person
    cluster_pident = [np.array([track_ident.get(pi * 100000 + int(t), -1) if t >= 0 else -1 for t in tr], np.int32)
                      for pi, tr in enumerate(gtrack_p)]
    goodf = [(ow >= 0) & (d["face_score"] >= FACE_MIN_SCORE)
             & (d["face_box"][:, 2] - d["face_box"][:, 0] >= FACE_MIN_WIDTH) for d, ow in zip(data, owner_f)]
    embs = [d["face_embedding"].astype(np.float32) for d in data]
    face_of = lambda pa, ow: np.where(ow >= 0, pa[np.maximum(ow, 0)], -1).astype(np.int32)  # noqa: E731
    pident, n_split = cluster_pident, 0
    for _ in range(RELABEL_ROUNDS if len(main) > 1 else 0):
        fid = [face_of(pa, ow) for pa, ow in zip(pident, owner_f)]
        proto = np.stack([np.concatenate([e[g & (f == m)] for e, g, f in zip(embs, goodf, fid)]).mean(0)
                          for m in main])
        proto /= np.linalg.norm(proto, axis=1, keepdims=True)
        new, n_split = [], 0
        for pi, (d, tr, ow) in enumerate(zip(data, gtrack_p, owner_f)):
            out = cluster_pident[pi].copy()
            sim = embs[pi] @ proto.T
            top2 = np.sort(sim, 1)[:, -2:]
            vote = np.where(top2[:, 1] - top2[:, 0] >= RELABEL_MARGIN, np.array(main)[sim.argmax(1)], -1)
            ftrack = np.where(ow >= 0, tr[np.maximum(ow, 0)], -1)
            for t in np.unique(tr[np.isin(cluster_pident[pi], main)]):
                v = np.flatnonzero(goodf[pi] & (ftrack == t) & (vote >= 0))
                if not len(v):
                    continue
                v = v[np.argsort(d["face_frame"][v], kind="stable")]
                starts, labs = segment_track(d["face_frame"][v], vote[v], RELABEL_WIN)
                n_split += len(labs) - 1
                det = np.flatnonzero(tr == t)
                out[det] = labs[np.searchsorted(starts, d["person_frame"][det], "right") - 1]
            new.append(out)
        pident = new

    fident, fmouth = [], []
    for pi, (d, ow) in enumerate(zip(data, owner_f)):
        fident.append(face_of(pident[pi], ow))
        mo = mouth_open(d["face_lmk68"]).astype(np.float32)
        mo[np.abs(d["face_pose"][:, 1]) > MAX_ABS_YAW] = np.nan
        fmouth.append(mo)

    # session frame grid
    n_frames = [int(d["n_frames"]) for d in data]
    offsets = np.concatenate([[0], np.cumsum(n_frames)])
    N = int(offsets[-1])
    fps = float(data[0]["fps"])
    t_frame = np.concatenate([float(d["session_start"]) + np.arange(int(d["n_frames"])) / float(d["fps"])
                              for d in data])

    # mouth series and activity per main identity
    win = int(round(ACT_WIN_S * fps))
    act = {}
    for i in main:
        series = np.full(N, np.nan, np.float32)
        best_score = np.full(N, -1.0, np.float32)
        for pi, d in enumerate(data):
            sel = np.flatnonzero(fident[pi] == i)
            g = offsets[pi] + d["face_frame"][sel]
            for j, gf in zip(sel, g):  # keep the highest-score face if an identity has two in a frame
                if d["face_score"][j] > best_score[gf]:
                    best_score[gf] = d["face_score"][j]
                    series[gf] = fmouth[pi][j]
        act[i] = rolling_std(series.astype(np.float64), win, int(0.7 * win))

    # audio probabilities on the video frame grid
    ddir = participant_output_dir(pid) / "diarization"
    audio_system = next(s for s in AUDIO_SYSTEMS if (ddir / f"{pid}_{s}_prob.npz").exists())
    prob_path = ddir / f"{pid}_{audio_system}_prob.npz"
    pr = np.load(prob_path)["prob"].astype(np.float32)
    tk = 0.02 * np.arange(len(pr)) + 0.0125
    pc = np.interp(t_frame, tk, pr[:, 0])
    pa = np.interp(t_frame, tk, pr[:, 1])
    child_only, adult_only = (pc >= 0.5) & (pa < 0.5), (pa >= 0.5) & (pc < 0.5)

    ref_path = reference_dir(pid) / f"{pid}_manual_labels_v1.json"
    ref = None
    if ref_path.exists():
        utts = json.loads(ref_path.read_text())["utterances"]
        rc, ra = np.zeros(N, bool), np.zeros(N, bool)
        for u in utts:
            m = (t_frame >= u["start"]) & (t_frame < u["end"])
            (rc if u["speaker"] == "child" else ra)[m] = True
        ref = (rc & ~ra, ra & ~rc)

    good_ident = np.concatenate([f[g] for f, g in zip(fident, goodf)])
    good_ident = good_ident[good_ident >= 0]
    changed = float(np.mean(np.concatenate([f[g] for f, g in zip(fident, goodf)])
                            != np.concatenate([face_of(c, ow)[g] for c, ow, g in zip(cluster_pident, owner_f, goodf)])))
    info = {}
    for i in idents:
        share = float(np.mean(good_ident == i))
        rec = {"identity": i, "share": float(share), "n_tracks": int(sum(track_ident[k] == i for k in keys)),
               "main": i in main}
        if i in main:
            rec["d_audio"], rec["n_child_only"], rec["n_adult_only"] = effect_size(act[i], child_only, adult_only)
            rec["visible_share"] = float(np.mean(~np.isnan(act[i])))
            if ref is not None:
                rec["d_ref"] = effect_size(act[i], *ref)[0]
        info[i] = rec
    scored = [i for i in main if not np.isnan(info[i]["d_audio"])]
    child = max(scored, key=lambda i: info[i]["d_audio"]) if scored else None
    for i in idents:
        info[i]["role"] = ("child" if i == child else "adult") if i in scored else "unknown"
    child_ref = None
    if ref is not None:
        sref = [i for i in main if not np.isnan(info[i].get("d_ref", np.nan))]
        child_ref = max(sref, key=lambda i: info[i]["d_ref"]) if sref else None

    # 6. audio / video offset per part
    offsets_av = []
    adult_main = [i for i in scored if i != child]
    examiner = max(adult_main, key=lambda i: info[i]["share"]) if adult_main else None
    for pi, d in enumerate(data):
        sl = slice(offsets[pi], offsets[pi + 1])
        rec = {"part": pi + 1}
        for name, ident, p in (("child", child, pc), ("examiner", examiner, pa)):
            if ident is not None:
                L, c = best_lag(act[ident][sl], p[sl], int(round(LAG_S * fps)))
                rec[name] = {"lag_frames": L, "lag_s": L / fps, "corr": c}
        offsets_av.append(rec)

    # outputs
    npz = check_writable(participant_work_dir(pid) / "visual" / f"{pid}_identity_{VERSION}.npz")
    np.savez(npz, **{f"part{pi + 1}_person_track": gtrack_p[pi] for pi in range(len(data))},
             **{f"part{pi + 1}_person_identity": pident[pi] for pi in range(len(data))},
             **{f"part{pi + 1}_face_person": owner_f[pi] for pi in range(len(data))},
             **{f"part{pi + 1}_face_identity": fident[pi] for pi in range(len(data))},
             **{f"part{pi + 1}_face_mouth_open": fmouth[pi] for pi in range(len(data))})

    picks = {}
    for i in main:
        cand = []
        for pi, d in enumerate(data):
            sel = np.flatnonzero((fident[pi] == i) & (d["face_score"] >= 0.7))
            cand += [(pi, int(d["face_frame"][j]), d["face_box"][j]) for j in sel]
        if cand:
            idx = np.linspace(0, len(cand) - 1, 6).astype(int)
            picks[i] = [cand[j] for j in idx]
    out_dir = participant_output_dir(pid) / "visual"
    contact_sheet(pid, parts, picks, info, out_dir / f"{pid}_identities_{VERSION}.jpg")

    result = {
        "participant_id": pid, "version": VERSION, "camera": camera, "n_frames": N, "fps": fps,
        "audio_system": audio_system, "track_splits": n_split, "good_faces_relabelled": changed,
        "identities": [info[i] for i in idents], "child_identity": child, "examiner_identity": examiner,
        "child_identity_ref": child_ref, "av_offset": offsets_av,
        "coverage": {
            "person_detections_with_identity": float(np.mean(np.concatenate(pident) >= 0)),
            "faces_with_identity": float(np.mean(np.concatenate(fident) >= 0)),
        },
        "provenance": provenance([vdir / f"{pid}_part{p['part']}_visual.npz" for p in parts] + [prob_path],
                                 params={"person_min_score": PERSON_MIN_SCORE, "iou_min": IOU_MIN,
                                         "max_gap_s": MAX_GAP_S, "face_min_score": FACE_MIN_SCORE,
                                         "face_min_width": FACE_MIN_WIDTH, "track_min_faces": TRACK_MIN_FACES,
                                         "cluster_cos_dist": CLUSTER_COS_DIST, "main_min_share": MAIN_MIN_SHARE,
                                         "relabel_margin": RELABEL_MARGIN, "relabel_win": RELABEL_WIN,
                                         "relabel_rounds": RELABEL_ROUNDS,
                                         "act_win_s": ACT_WIN_S, "max_abs_yaw": MAX_ABS_YAW,
                                         "audio_system": audio_system}),
    }
    write_json(out_dir / f"{pid}_identities_{VERSION}.json", result)
    summ = ", ".join(f"id{i}:{info[i]['share']:.0%}/{info[i]['role']}/d={info[i].get('d_audio', float('nan')):.2f}"
                     + (f"/dref={info[i]['d_ref']:.2f}" if "d_ref" in info[i] else "") for i in main)
    print(f"{pid}: {len(idents)} identities ({summ}); child={child} child_ref={child_ref}; "
          f"{n_split} track cuts, {changed:.1%} faces relabelled; "
          f"av lag(s) " + "; ".join(f"p{o['part']} " + " ".join(
              f"{k}={o[k]['lag_s']:+.2f}({o[k]['corr']:.2f})" for k in ("child", "examiner") if k in o)
              for o in offsets_av), flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--all", action="store_true", help="all 74 IDs")
    ap.add_argument("--camera", default="1440x1080")
    ap.add_argument("--skip-done", action="store_true", help="skip IDs whose identities json exists")
    args = ap.parse_args()
    for pid in select_ids(args.participant_id, args.all):
        if args.skip_done and (participant_output_dir(pid) / "visual" / f"{pid}_identities_{VERSION}.json").exists():
            continue
        try:
            process(pid, args.camera)
        except Exception:  # keep going with the other IDs; the traceback is in the log
            print(f"{pid}: FAILED", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
