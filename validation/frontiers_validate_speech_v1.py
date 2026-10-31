"""Validate the two speech-based paper features against the hand transcripts (PLAN_v1 sections 3.1 and 3.2).

For the children of the paper's cohort that have a hand transcript (gen3/outputs/<ID>/reference/<ID>_manual_labels_v1.json;
12 of 59), the automatic values that the paper's feature code computes from the gen3 session files are compared with the
same quantities computed from the hand-labelled utterances. No ADOS score is read.

Silent fraction (dyad_silence_frac_all): per child x activity, 1 - |union of speech within the activity spans| / |spans|.
  manual     all hand-labelled utterances, whoever spoke
  auto_all   every entry of speech_segments in the session file (WavLM speech spans + the short attention-bid utterances);
             this is what the paper's code unions, so it is the primary comparison
  auto_wavlm the WavLM speech spans only
  Agreement: ICC(A,1) over all child x activity rows (two-way random effects, absolute agreement, single rater;
  McGraw & Wong 1996), 95% percentile bootstrap over children (1,000 resamples); per-activity ICC, medians, mean difference.
  Frame-level agreement of speech / non-speech on a 20-ms grid inside the spans: precision, recall, F1 of the automatic
  speech against the manual, pooled over children and activities.

Attention bids (txt_attention_bid_per_min and the head-turn anchor): the paper's BID_RE applied to each hand-labelled
  utterance's text; a bid is anchored at the utterance start, clipped to the activity spans as windows.py does (a clipped
  piece shorter than 0.05 s is dropped), and bids whose start follows the previous bid's end by <= 3.0 s are one burst.
  The automatic bids are the asr_bid utterances of the session file (one per BID_RE match at the matched tokens' times),
  clipped and merged the same way. Agreement: ICC(A,1) of the per child x activity burst counts (all rows; task 3 alone),
  event-level precision and recall of the automatic bursts against the manual bursts (+-2.0 s on the burst start, greedy
  one-to-one matching in time order), and the agreement of the first bid of task 3.

Pre-set pass lines (PLAN_v1): silent fraction ICC >= 0.80; bid recall >= 0.70. Nothing is tuned here.

Time axis: the hand labels were aligned to the audio of each 1440x1080 part by cross-correlation and shifted onto the gen3
session axis (manual_labels_v1 'alignment': t_session = session_start(part) + (t_label - label_start(part))); their
start/end are therefore on the same axis as the session files and the hand-marked activity spans.

Inputs:  gen3/outputs/<ID>/reference/<ID>_manual_labels_v1.json, gen3/frontiers/work/gen3_v1/sessions/<ID>/<ID>_multimodal_session_v1.json,
         gen3/frontiers/data/task_segments.json (via mm_features.task_spans), gen3/frontiers/config/cohort_59.yaml
Outputs: gen3/frontiers/work/gen3_v1/validation/speech_<n>.{md,tsv,json}, n = children with a hand transcript (12, then 20)
Usage:   gen3/venv/bin/python gen3/scripts/frontiers_validate_speech_v1.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

import mm_features as MF  # noqa: E402
from gen3_common import provenance  # noqa: E402
from gen3_paths import ANALYSIS_DIR, COHORT_YAML, GEN3_ROOT, participant_output_dir  # noqa: E402

COHORT = COHORT_YAML                          # $ADOS_ROOT/inputs/cohort.yaml
NO_AUTO_BID_JA: tuple[str, ...] = ()          # optional, see main(): IDs without an automatic bid in activity 3
SESSIONS = ANALYSIS_DIR / "sessions"
OUT = ANALYSIS_DIR / "validation"
TASK_JA = {1: "構成", 2: "ごっこ", 3: "共同注意", 4: "実演", 5: "絵", 6: "本", 7: "自由遊び", 8: "誕生日", 9: "おやつ", 10: "日課"}

# Copied from gen3/scripts/frontiers_session_from_gen3.py on 2026-10-25 (itself copied unchanged from
# gen3/frontiers/code/2_analysis/src/ados_extract/windows.py on 2026-10-24).
BID_RE = re.compile(
    r"(?<![てで])見て|(?<![てで])みて|ほら|ホラ|こっち|ここ[見み]|あれ見|そっち"
    r"|なんだ|何だ|なに[?？]|何[?？]|これ[?？]|なにかな|何かな"
    r"|うさぎ|ウサギ"
)
BID_MERGE_SEC = 3.0        # windows.py BID_MERGE_SEC
MIN_CLIP_SEC = 0.05        # windows.py / conversation.py drop a clipped piece this short or shorter
MIN_TASK_SEC = 20.0        # windows.py gives no value for a shorter activity
FRAME_SEC = 0.02           # grid of the frame-level agreement
TOL_SEC = 2.0              # tolerance on the burst start for the event-level matching
N_BOOT = 1000
SEED = 20261025
PASS_ICC_SILENCE = 0.80
PASS_RECALL_BIDS = 0.70


# ----------------------------------------------------------------------------- helpers

def clip_to_spans(segs, spans):
    """windows.py _clip_any_speech / conversation.py _clip: clip every segment into every span, drop short pieces."""
    out = []
    for s in segs:
        a0, b0 = float(s["start"]), float(s["end"])
        for t0, t1 in spans:
            a, b = max(a0, t0), min(b0, t1)
            if b - a <= MIN_CLIP_SEC:
                continue
            d = dict(s)
            d["start"], d["end"] = a, b
            out.append(d)
    return sorted(out, key=lambda x: x["start"])


def union_length(ivs) -> float:
    xs = sorted((float(a), float(b)) for a, b in ivs if b > a)
    tot, cur = 0.0, None
    for a, b in xs:
        if cur is None or a > cur[1] + 1e-9:
            if cur is not None:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        tot += cur[1] - cur[0]
    return tot


def silent_fraction(segs, spans) -> float:
    dur = sum(b - a for a, b in spans)
    clipped = clip_to_spans(segs, spans)
    return 1.0 - union_length([(u["start"], u["end"]) for u in clipped]) / dur


def bursts(segs, spans, use_text: bool):
    """windows.py _bid_bursts on the clipped utterances. use_text: match BID_RE on the text (manual utterances); the
    automatic bid utterances already are matches, but their text is the matched expression, so matching is harmless."""
    out: list[list[float]] = []
    for u in clip_to_spans(segs, spans):
        if use_text and not BID_RE.search(str(u.get("text") or "")):
            continue
        a, b = float(u["start"]), float(u["end"])
        if out and a - out[-1][1] <= BID_MERGE_SEC:
            out[-1][1] = b
            continue
        out.append([a, b])
    return [(a, b) for a, b in out]


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): two-way random effects, absolute agreement, single measurement (McGraw & Wong 1996, Table 4).

    n rows (subjects), k = 2 columns (raters).
      MS_R = k * sum_i (row_mean_i - grand)^2 / (n - 1)
      MS_C = n * sum_j (col_mean_j - grand)^2 / (k - 1)
      MS_E = sum_ij (x_ij - row_mean_i - col_mean_j + grand)^2 / ((n - 1)(k - 1))
      ICC(A,1) = (MS_R - MS_E) / (MS_R + (k - 1) MS_E + k (MS_C - MS_E) / n)
    """
    M = np.column_stack([x, y]).astype(float)
    ok = np.isfinite(M).all(axis=1)
    M = M[ok]
    n, k = M.shape
    if n < 3:
        return float("nan")
    grand = M.mean()
    rm, cm = M.mean(axis=1), M.mean(axis=0)
    ms_r = k * np.sum((rm - grand) ** 2) / (n - 1)
    ms_c = n * np.sum((cm - grand) ** 2) / (k - 1)
    resid = M - rm[:, None] - cm[None, :] + grand
    ms_e = np.sum(resid ** 2) / ((n - 1) * (k - 1))
    den = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / den) if den != 0 else float("nan")


def boot_icc(rows, key_a, key_b, rng) -> tuple[float, float, float]:
    """ICC over all rows and its percentile bootstrap over children."""
    pids = sorted({r["participant_id"] for r in rows})
    by_pid = {p: [r for r in rows if r["participant_id"] == p] for p in pids}
    point = icc_a1(np.array([r[key_a] for r in rows]), np.array([r[key_b] for r in rows]))
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(pids, size=len(pids), replace=True)
        sel = [r for p in pick for r in by_pid[p]]
        vals.append(icc_a1(np.array([r[key_a] for r in sel]), np.array([r[key_b] for r in sel])))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def frame_counts(manual_segs, auto_segs, spans) -> np.ndarray:
    """[tp, fp, fn] of speech frames on a 20-ms grid inside the spans."""
    out = np.zeros(3, int)
    for t0, t1 in spans:
        grid = np.arange(t0 + FRAME_SEC / 2, t1, FRAME_SEC)
        m = np.zeros(len(grid), bool)
        a = np.zeros(len(grid), bool)
        for segs, ind in ((manual_segs, m), (auto_segs, a)):
            for s in segs:
                lo, hi = np.searchsorted(grid, [float(s["start"]), float(s["end"])])
                ind[lo:hi] = True
        out += [int((m & a).sum()), int((~m & a).sum()), int((m & ~a).sum())]
    return out


def match_events(auto, manual) -> tuple[int, int, int]:
    """Greedy one-to-one matching of burst starts within TOL_SEC, in time order. Returns (matched, n_auto, n_manual)."""
    used = [False] * len(manual)
    matched = 0
    for a, _ in auto:
        best, best_d = None, None
        for j, (m, _) in enumerate(manual):
            if used[j]:
                continue
            d = abs(a - m)
            if d <= TOL_SEC and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            used[best] = True
            matched += 1
    return matched, len(auto), len(manual)


# ----------------------------------------------------------------------------- main

def main() -> None:
    cohort = [str(x) for x in yaml.safe_load(COHORT.read_text())["participant_ids"]]
    ids = [p for p in cohort if (participant_output_dir(p) / "reference" / f"{p}_manual_labels_v1.json").exists()]
    stem = f"speech_{len(ids)}"  # 12 children until 2026-10-29 (speech_12.*); 20 after the 2026-10-30 delivery
    rng = np.random.default_rng(SEED)
    rows, inputs = [], []
    frames_all = np.zeros(3, int)
    frames_wavlm = np.zeros(3, int)
    ev_all = np.zeros(3, int)       # matched, n_auto, n_manual pooled over activities
    ev_ja = np.zeros(3, int)
    first_ja = []                   # (pid, manual first start, auto first start)
    only_one_ja = []                # (pid, which source has a bid)
    speakers = set()
    for pid in ids:
        man_path = participant_output_dir(pid) / "reference" / f"{pid}_manual_labels_v1.json"
        ses_path = SESSIONS / pid / f"{pid}_multimodal_session_v1.json"
        inputs += [man_path, ses_path]
        man = json.load(open(man_path))["utterances"]
        speakers |= {u.get("speaker") for u in man}
        ses = json.load(open(ses_path))["speech_segments"]
        auto_wavlm = [s for s in ses if s.get("source") == "wavlm"]
        auto_bids = [s for s in ses if str(s.get("source", "")).startswith("asr_bid")]
        spans_by_task = MF.task_spans(pid) or {}
        for tid in range(1, 11):
            spans = spans_by_task.get(tid, [])
            dur = sum(b - a for a, b in spans)
            if not spans or dur < MIN_TASK_SEC:
                continue
            bm, ba = bursts(man, spans, use_text=True), bursts(auto_bids, spans, use_text=True)
            row = {"participant_id": pid, "task_id": tid, "task_ja": TASK_JA[tid], "duration_sec": round(dur, 1),
                   "silence_manual": silent_fraction(man, spans),
                   "silence_auto_all": silent_fraction(ses, spans),
                   "silence_auto_wavlm": silent_fraction(auto_wavlm, spans),
                   "bids_manual": len(bm), "bids_auto": len(ba),
                   "bids_manual_per_min": len(bm) / (dur / 60.0), "bids_auto_per_min": len(ba) / (dur / 60.0),
                   "first_bid_manual": bm[0][0] if bm else np.nan, "first_bid_auto": ba[0][0] if ba else np.nan}
            rows.append(row)
            frames_all += frame_counts(man, ses, spans)
            frames_wavlm += frame_counts(man, auto_wavlm, spans)
            ev = match_events(ba, bm)
            ev_all += ev
            if tid == 3:
                ev_ja += ev
                if bm and ba:
                    first_ja.append((pid, bm[0][0], ba[0][0]))
                elif bm or ba:
                    only_one_ja.append((pid, "manual" if bm else "auto"))

    def prf(c):
        tp, fp, fn = c
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        f = 2 * p * r / (p + r) if p + r else np.nan
        return {"precision": p, "recall": r, "f1": f, "tp": int(tp), "fp": int(fp), "fn": int(fn)}

    def pr_events(c):
        matched, n_auto, n_man = c
        return {"precision": matched / n_auto if n_auto else np.nan, "recall": matched / n_man if n_man else np.nan,
                "matched": int(matched), "n_auto": int(n_auto), "n_manual": int(n_man)}

    res: dict = {"participants": ids, "n_participants": len(ids), "n_rows": len(rows),
                 "manual_speakers_seen": sorted(s for s in speakers if s)}
    # silent fraction
    for key in ("silence_auto_all", "silence_auto_wavlm"):
        pt, lo, hi = boot_icc(rows, "silence_manual", key, rng)
        res[f"icc_{key}"] = {"icc": pt, "ci95": [lo, hi]}
        res[f"mean_diff_{key}"] = float(np.mean([r[key] - r["silence_manual"] for r in rows]))
    res["frames_auto_all"] = prf(frames_all)
    res["frames_auto_wavlm"] = prf(frames_wavlm)
    per_act = []
    for tid in range(1, 11):
        g = [r for r in rows if r["task_id"] == tid]
        if len(g) < 3:
            continue
        per_act.append({
            "task_id": tid, "task_ja": TASK_JA[tid], "n": len(g),
            "silence_icc_all": icc_a1(np.array([r["silence_manual"] for r in g]), np.array([r["silence_auto_all"] for r in g])),
            "silence_median_manual": float(np.median([r["silence_manual"] for r in g])),
            "silence_median_auto_all": float(np.median([r["silence_auto_all"] for r in g])),
            "silence_mean_diff": float(np.mean([r["silence_auto_all"] - r["silence_manual"] for r in g])),
            "bids_icc": icc_a1(np.array([r["bids_manual"] for r in g], float), np.array([r["bids_auto"] for r in g], float)),
            "bids_sum_manual": int(sum(r["bids_manual"] for r in g)), "bids_sum_auto": int(sum(r["bids_auto"] for r in g)),
        })
    res["per_activity"] = per_act
    # bids
    pt, lo, hi = boot_icc(rows, "bids_manual", "bids_auto", rng)
    res["icc_bids_count_all"] = {"icc": pt, "ci95": [lo, hi]}
    pt, lo, hi = boot_icc(rows, "bids_manual_per_min", "bids_auto_per_min", rng)
    res["icc_bids_per_min_all"] = {"icc": pt, "ci95": [lo, hi]}
    ja_rows = [r for r in rows if r["task_id"] == 3]
    res["icc_bids_count_ja"] = {"icc": icc_a1(np.array([r["bids_manual"] for r in ja_rows], float),
                                              np.array([r["bids_auto"] for r in ja_rows], float)), "n": len(ja_rows)}
    res["events_all"] = pr_events(ev_all)
    res["events_ja"] = pr_events(ev_ja)
    d = np.array([abs(a - m) for _, m, a in first_ja])
    res["first_bid_ja"] = {"n_both": len(first_ja), "abs_diff_median_s": float(np.median(d)) if len(d) else np.nan,
                           "frac_within_2s": float(np.mean(d <= TOL_SEC)) if len(d) else np.nan,
                           "abs_diff_all_s": [round(float(x), 2) for x in d],
                           "only_one_source": only_one_ja,
                           "n_ja_rows": len(ja_rows)}
    # Release: the research copy listed here, by hand, the IDs of the cohort's children with no automatically detected
    # bid in response to joint attention (a note of the report only; no number of the manuscript depends on it).
    # Participant IDs are not distributed; fill in NO_AUTO_BID_JA to reproduce the note.
    no_auto_ja = list(NO_AUTO_BID_JA)
    res["no_auto_bid_children_in_12"] = {p: (p in ids) for p in no_auto_ja}
    res["pass"] = {"silence_icc_ge_0.80": bool(res["icc_silence_auto_all"]["icc"] >= PASS_ICC_SILENCE),
                   "bid_recall_all_ge_0.70": bool(res["events_all"]["recall"] >= PASS_RECALL_BIDS),
                   "bid_recall_ja_ge_0.70": bool(res["events_ja"]["recall"] >= PASS_RECALL_BIDS)}
    res["provenance"] = provenance(sorted(set(inputs)) + [MF.TASK_SEGMENTS, COHORT], params={
        "bid_re": BID_RE.pattern, "bid_merge_sec": BID_MERGE_SEC, "min_clip_sec": MIN_CLIP_SEC, "min_task_sec": MIN_TASK_SEC,
        "frame_sec": FRAME_SEC, "tol_sec": TOL_SEC, "n_boot": N_BOOT, "seed": SEED,
        "pass_lines": {"silence_icc": PASS_ICC_SILENCE, "bid_recall": PASS_RECALL_BIDS}})

    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(OUT / f"{stem}.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")

    def fmt_icc(d):
        return f"{d['icc']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"

    L = [f"# 発話の 2 特徴の人手との一致（書き起こしのある {len(ids)} 名、SA は使っていない）", "",
         f"- 作成 {res['provenance']['created_at']}。スクリプト `gen3/scripts/frontiers_validate_speech_v1.py`。行 = 子ども × 活動（区間 20 s 以上）{len(rows)} 行、{len(ids)} 名",
         "- 人手：`reference/<ID>_manual_labels_v1.json` の全話者の発話（音声との相互相関で gen3 のセッション時間軸に合わせたもの）。"
         "自動：`work/gen3_v1/sessions/` のセッションファイル（WavLM の発話区間と、微調整した Whisper の呼びかけ語の発話）",
         "- ICC(A,1)：2 元配置の変量モデル、絶対一致、単一評定。区間は子どもの復元抽出 1,000 回の百分位", "",
         "## 要約", "",
         f"- 沈黙の割合（主：自動は全区間の和）ICC {fmt_icc(res['icc_silence_auto_all'])}、平均の差（自動 − 人手）{res['mean_diff_silence_auto_all']:+.3f}。"
         f"WavLM の区間だけ：ICC {fmt_icc(res['icc_silence_auto_wavlm'])}、差 {res['mean_diff_silence_auto_wavlm']:+.3f}。"
         f"合格線 0.80：{'合格' if res['pass']['silence_icc_ge_0.80'] else '不合格'}",
         f"- 20 ms 格子の発話の一致（人手を基準）：適合率 {res['frames_auto_all']['precision']:.3f}、再現率 {res['frames_auto_all']['recall']:.3f}、F1 {res['frames_auto_all']['f1']:.3f}"
         f"（WavLM だけ：{res['frames_auto_wavlm']['precision']:.3f} / {res['frames_auto_wavlm']['recall']:.3f} / {res['frames_auto_wavlm']['f1']:.3f}）",
         f"- 呼びかけの回数（子ども × 活動）ICC {fmt_icc(res['icc_bids_count_all'])}、1 分あたり ICC {fmt_icc(res['icc_bids_per_min_all'])}。"
         f"共同注意だけ ICC {res['icc_bids_count_ja']['icc']:.2f}（n = {res['icc_bids_count_ja']['n']}）",
         f"- 呼びかけの出来事ごとの一致（±2 s）：全活動 適合率 {res['events_all']['precision']:.3f}、再現率 {res['events_all']['recall']:.3f}"
         f"（自動 {res['events_all']['n_auto']}、人手 {res['events_all']['n_manual']}、一致 {res['events_all']['matched']}）。"
         f"共同注意 適合率 {res['events_ja']['precision']:.3f}、再現率 {res['events_ja']['recall']:.3f}"
         f"（自動 {res['events_ja']['n_auto']}、人手 {res['events_ja']['n_manual']}）。"
         f"合格線 再現率 0.70：全活動 {'合格' if res['pass']['bid_recall_all_ge_0.70'] else '不合格'}、共同注意 {'合格' if res['pass']['bid_recall_ja_ge_0.70'] else '不合格'}",
         f"- 共同注意の最初の呼びかけ：両方にある {res['first_bid_ja']['n_both']} 名で |差| の中央値 {res['first_bid_ja']['abs_diff_median_s']:.2f} s、"
         f"2 s 以内 {res['first_bid_ja']['frac_within_2s']:.2f}。差の一覧（s）：{res['first_bid_ja']['abs_diff_all_s']}。"
         f"片方だけにある：{res['first_bid_ja']['only_one_source'] or 'なし'}（共同注意の行 {res['first_bid_ja']['n_ja_rows']}）",
         f"- 自動で共同注意に呼びかけが無い {len(no_auto_ja)} 名（{', '.join(no_auto_ja)}）のうち {len(ids)} 名に入るもの：{[p for p, v in res['no_auto_bid_children_in_12'].items() if v] or 'なし'}",
         "", "## 活動ごと", "",
         "| 活動 | n | 沈黙 ICC | 沈黙 中央値 人手 | 沈黙 中央値 自動 | 沈黙 差の平均 | 呼びかけ ICC | 呼びかけ 合計 人手 | 呼びかけ 合計 自動 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a in per_act:
        L.append(f"| {a['task_ja']} | {a['n']} | {a['silence_icc_all']:.2f} | {a['silence_median_manual']:.3f} | {a['silence_median_auto_all']:.3f} | "
                 f"{a['silence_mean_diff']:+.3f} | {a['bids_icc']:.2f} | {a['bids_sum_manual']} | {a['bids_sum_auto']} |")
    L += ["", "ICC(A,1) の式（n 行、k = 2 列）：", "```",
          "MS_R = k · Σ_i (行平均_i − 全平均)² / (n − 1)",
          "MS_C = n · Σ_j (列平均_j − 全平均)² / (k − 1)",
          "MS_E = Σ_ij (x_ij − 行平均_i − 列平均_j + 全平均)² / ((n − 1)(k − 1))",
          "ICC(A,1) = (MS_R − MS_E) / (MS_R + (k − 1)·MS_E + k·(MS_C − MS_E) / n)", "```",
          f"行ごとの値は `{stem}.tsv`、すべての数値と来歴は `{stem}.json`。"]
    (OUT / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    json.dump(clean({"summary": res, "rows": rows}), open(OUT / f"{stem}.json", "w"), ensure_ascii=False, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
