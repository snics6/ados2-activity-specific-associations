"""Convert the manual speaker-labelled transcripts to the gen3 session timeline.

Session timeline (gen3): t = 0 at the first frame of video1 of the labelled camera
(1440x1080); part i starts at T_i = sum of the video-stream durations
(n_frames / fps) of the earlier parts. Within a part, the mp4 audio is assumed to
start with the video (both stream start_time are 0).

Label timeline: the annotators' clock. For each part i we estimate the label time
d_i at which that part's audio starts, by cross-correlating the speech indicator of
the labels with the log energy of the part's audio (10 ms frames), and map
  t_session = T_i + (s_label - d_i).
Drift inside a part is checked with 300 s windows.

Outputs (gen3/outputs/<ID>/reference/):
  <ID>_manual_labels_v1.json  utterances on the session timeline + alignment + provenance
and gen3/manifest/manual_label_alignment.tsv (one line per part, all IDs).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import load_audio_mono, probe_media, provenance, write_json, write_text
from gen3_paths import (
    MANIFEST_DIR,
    MANUAL_TRANSCRIPT_DIR,
    input_videos,
    manual_transcript_path,
    reference_dir,
)

SR = 16000
HZ = 100                      # envelope / indicator rate (10 ms frames)
SEARCH_S = 30.0               # search +-30 s around the video-concat start
WIN_S, HOP_S, WIN_SEARCH_S = 300.0, 150.0, 5.0
SPEAKERS = {"子供": "child", "検査者": "examiner", "保護者": "parent"}
ATTRIBUTES = {  # annotation type -> (speaker type it describes, field name)
    "発話相手の有無": ("子供", "partner"),
    "子供の発話状態": ("子供", "child_state"),
    "保護者の発話相手": ("保護者", "addressee"),
}


def read_manual_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.reader(f):
            if len(r) < 3 or not r[0]:
                continue
            rows.append({"type": r[0], "start": float(r[1]), "end": float(r[2]),
                         "value": (r[3] if len(r) > 3 else "").strip()})
    return rows


def log_energy_envelope(x: np.ndarray) -> np.ndarray:
    """Log energy of the 200-4000 Hz band in 10 ms frames."""
    sos = butter(4, [200, 4000], btype="bandpass", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    hop = SR // HZ
    n = len(y) // hop
    return np.log(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-10)


def speech_indicator(rows: list[dict], t0: float, n: int) -> np.ndarray:
    """1 where any speaker row covers the frame, on frames starting at label time t0."""
    ind = np.zeros(n)
    for r in rows:
        if r["type"] not in SPEAKERS:
            continue
        a = int(round((r["start"] - t0) * HZ))
        b = int(round((r["end"] - t0) * HZ))
        ind[max(a, 0): max(min(b, n), 0)] = 1.0
    return ind


def zscore(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-12)


def best_lag(env: np.ndarray, rows: list[dict], center: float, search_s: float) -> dict:
    """Label time at which env[0] sits, searched in center +- search_s.

    c(k) = (1/n) sum_m z_env[m] * z_ind[k + m] over the valid lags (Pearson-like).
    """
    n = len(env)
    lo = center - search_s
    ind = speech_indicator(rows, lo, n + int(round(2 * search_s * HZ)))
    c = correlate(zscore(ind), zscore(env), mode="valid") / n
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:  # parabolic peak interpolation
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        frac = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
    far = np.abs(np.arange(len(c)) - k) > HZ  # lags more than 1 s away from the peak
    return {
        "label_start": lo + (k + frac) / HZ,
        "corr": float(c[k]),
        "second_peak_corr": float(c[far].max()) if far.any() else None,
        "corr_at_center": float(c[int(round(search_s * HZ))]),
    }


def align_part(env: np.ndarray, rows: list[dict], expected: float) -> dict:
    res = best_lag(env, rows, expected, SEARCH_S)
    d = res["label_start"]
    windows = []
    w, h = int(WIN_S * HZ), int(HOP_S * HZ)
    for s in range(0, max(len(env) - w, 0) + 1, h):
        seg = env[s: s + w]
        r = best_lag(seg, rows, d + s / HZ, WIN_SEARCH_S)
        windows.append({"center": (s + w / 2) / HZ,
                        "residual": r["label_start"] - (d + s / HZ), "corr": r["corr"]})
    good = [x for x in windows if x["corr"] >= 0.2]
    slope = None
    if len(good) >= 3:
        slope = float(np.polyfit([x["center"] for x in good], [x["residual"] for x in good], 1)[0])
    res.update({"windows": windows, "drift_s_per_hour": None if slope is None else slope * 3600})
    return res


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def attach_attributes(annotations: list[dict], utterances: list[dict]) -> None:
    """Link 発話相手の有無 / 子供の発話状態 / 保護者の発話相手 to the utterance they overlap most.

    These rows are separate intervals (子供の発話状態 often covers only part of an
    utterance, or runs a little past it), so they are matched by overlap, not by
    identical times. Every row is also kept in the annotations list.
    """
    for a in annotations:
        spk_type, field = ATTRIBUTES[a["type"]]
        cands = [(overlap(a["label_start"], a["label_end"], u["label_start"], u["label_end"]), u)
                 for u in utterances if u["label_type"] == spk_type]
        cands = [c for c in cands if c[0] > 0]
        if not cands:
            a["utterance_id"] = None
            continue
        u = max(cands, key=lambda c: c[0])[1]
        a["utterance_id"] = u["id"]
        u.setdefault(field, [])
        u[field].append(a["value"])


def process(pid: str, camera: str) -> list[dict]:
    csv_path = manual_transcript_path(pid)
    rows = read_manual_csv(csv_path)
    vids = [v for v in input_videos(pid)]
    infos = [probe_media(v) for v in vids]
    parts = [(v, i) for v, i in zip(vids, infos)
             if f"{i['video']['width']}x{i['video']['height']}" == camera]

    timeline, alignment, envs = [], [], []
    t_video = t_audio = 0.0
    for idx, (v, info) in enumerate(parts, start=1):
        env = log_energy_envelope(load_audio_mono(v, SR))
        al = align_part(env, rows, expected=t_video)
        al.update({
            "part": idx, "file": v.name,
            "expected_video_concat": t_video, "expected_audio_concat": t_audio,
            "residual_vs_video_concat": al["label_start"] - t_video,
            "residual_vs_audio_concat": al["label_start"] - t_audio,
        })
        timeline.append({"part": idx, "file": v.name, "session_start": t_video,
                         "video": info["video"], "audio": info["audio"]})
        alignment.append(al)
        t_video += info["video"]["duration"]
        t_audio += info["audio"]["duration"]
        print(f"{pid} part{idx} {v.name}: label_start={al['label_start']:.3f} "
              f"(video-concat {al['residual_vs_video_concat']:+.3f}, audio-concat {al['residual_vs_audio_concat']:+.3f}) "
              f"corr={al['corr']:.3f} 2nd={al['second_peak_corr']:.3f} "
              f"drift={al['drift_s_per_hour'] if al['drift_s_per_hour'] is None else round(al['drift_s_per_hour'], 3)} s/h",
              flush=True)

    def locate(r: dict):
        """Part whose label-time extent (video duration) holds the row midpoint."""
        mid = 0.5 * (r["start"] + r["end"])
        for tl, al in zip(timeline, alignment):
            if al["label_start"] <= mid < al["label_start"] + tl["video"]["duration"]:
                return tl, tl["session_start"] - al["label_start"]
        return None, None

    utterances, annotations, unassigned = [], [], []
    for r in rows:
        if r["type"] not in SPEAKERS and r["type"] not in ATTRIBUTES:
            unassigned.append(r)
            continue
        tl, shift = locate(r)
        if tl is None:
            unassigned.append(r)
            continue
        rec = {"start": round(r["start"] + shift, 3), "end": round(r["end"] + shift, 3),
               "label_start": r["start"], "label_end": r["end"], "part": tl["part"]}
        part_end = tl["session_start"] + tl["video"]["duration"]
        if rec["start"] < tl["session_start"] or rec["end"] > part_end:
            rec["crosses_part_boundary"] = True
        if r["type"] in SPEAKERS:
            utterances.append({"speaker": SPEAKERS[r["type"]], "label_type": r["type"],
                               "text": r["value"], **rec})
        else:
            annotations.append({"type": r["type"], "value": r["value"].split(".", 1)[-1].strip(),
                                "raw_value": r["value"], **rec})
    utterances.sort(key=lambda u: u["start"])
    for i, u in enumerate(utterances):
        u["id"] = i
    annotations.sort(key=lambda a: a["start"])
    attach_attributes(annotations, utterances)

    out = {
        "participant_id": pid,
        "timeline": {
            "definition": "t=0 at the first frame of part 1; part i starts at the sum of the "
                          "video-stream durations (n_frames/fps) of earlier parts; audio of a part "
                          "is assumed to start with its video",
            "camera": camera, "parts": timeline,
        },
        "alignment": {
            "method": "max cross-correlation of label speech indicator vs 200-4000 Hz log energy, 10 ms frames",
            "mapping": "t_session = session_start(part) + (t_label - label_start(part))",
            "parts": alignment,
        },
        "counts": {
            "utterances": len(utterances),
            "by_speaker": {s: sum(u["speaker"] == s for u in utterances) for s in SPEAKERS.values()},
            "annotations": len(annotations),
            "annotations_without_utterance": sum(a["utterance_id"] is None for a in annotations),
            "crossing_part_boundary": sum(u.get("crosses_part_boundary", False) for u in utterances),
            "unassigned_rows": len(unassigned),
        },
        "utterances": utterances,
        "annotations": annotations,
        "unassigned_rows": unassigned,
        "provenance": provenance([csv_path, *[v for v, _ in parts]],
                                 params={"camera": camera, "sr": SR, "hz": HZ, "search_s": SEARCH_S,
                                         "win_s": WIN_S, "hop_s": HOP_S, "win_search_s": WIN_SEARCH_S}),
    }
    write_json(reference_dir(pid) / f"{pid}_manual_labels_v1.json", out)
    print(f"{pid}: {out['counts']}", flush=True)
    return [{"pid": pid, **{k: al[k] for k in ("part", "file", "label_start", "expected_video_concat",
                                                "expected_audio_concat", "residual_vs_video_concat",
                                                "residual_vs_audio_concat", "corr", "second_peak_corr",
                                                "drift_s_per_hour")}} for al in alignment]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: all IDs with a manual transcript")
    ap.add_argument("--camera", default="1440x1080", help="resolution of the labelled camera")
    args = ap.parse_args()
    pids = args.participant_id or sorted(p.stem for p in MANUAL_TRANSCRIPT_DIR.glob("*.csv"))

    summary = []
    for pid in pids:
        summary += process(pid, args.camera)

    cols = list(summary[0].keys())
    lines = ["\t".join(cols)]
    for s in summary:
        lines.append("\t".join(f"{s[c]:.3f}" if isinstance(s[c], float) else str(s[c]) for c in cols))
    if not args.participant_id:
        write_text(MANIFEST_DIR / "manual_label_alignment.tsv", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
