#!/usr/bin/env python3
"""査読ラウンド1：欠測の理由と人数（4特徴×4課題）．

全員（outputs2/labels_min.csv．論文では59名）について，4特徴（沈黙の割合 dyad_silence_frac_all，呼びかけ語の数
txt_attention_bid_per_min，頭の振れ ges_child_head_turn_z，上体 ges_child_leaning_away_per_min）×
4課題（3 共同注意，4 実演，6 本のストーリーの説明，7 自由遊び）の値が無い子どもを，
抽出のコードの分岐ごとに数える．分岐は前から順に当て，最初に当たった理由を1つ数える．

    行動特徴（呼びかけ語の数・頭の振れ・上体）：src/ados_extract/windows.py の extract_one
        1. セッションの JSON が無い（extract_windows が飛ばす）
        2. 課題の区間が無い（task_segments.json にその課題の行が無い，時刻が空欄，または終了が開始より前）
        3. 区間の合計が20秒未満（extract_one が None を返す）
       頭の振れだけ，さらに次の分岐（windows.py 290–323行付近，_head_swing と _head_swing_z）
        4. 呼びかけ語が検出されない（_bid_bursts が空）
        5. 最初の呼びかけの直前2秒・直後3秒のどちらかに子の顔の向き（yaw）が1フレームも無い
        6. 比較用の振れ（同じ課題の中で1秒ずつずらして測る）が3個未満
        7. 比較用の振れの標準偏差が0
    沈黙の割合：src/ados_extract/dynamics/extract.py と conversation.py の conversation_features
        1. セッションの JSON が無い／読めない（extract_cohort が参加者ごと飛ばす）
        2. 課題の区間が無い
        3. 区間に入る 0.25 秒格子の点が20秒分未満（extract_participant の min_task_sec=20，
           scripts/extract_task_features.py の設定）
        4. 区間の合計が1秒以下（conversation_features）
        5. 区間の中の発話のうち，話者ラベルが child か examiner のものが4件未満（conversation_features）

数えた人数が outputs2/exp2_control_speakerfree/points.csv（16組）の n と ID の集合で一致すること，
値そのものも一致することを確かめる．一致しなければ違いを表示して止まる．
書き起こしの文字列は画面にもファイルにも出さない（ID と数値と件数だけ）．

    python paper/round1_missing.py

入力：<data_root>/<ID>/<ID>_multimodal_session_v1.json，task_segments.json（設定ファイルで指定），
      outputs2/labels_min.csv，outputs2/exp2_control_speakerfree/points.csv（照合用）
出力：results/round1/missing.csv（特徴×課題×理由の人数と ID），results/round1/missing.md
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as CFG  # noqa: E402

from ados_extract import windows as W  # noqa: E402
from ados_extract.dynamics import conversation as C  # noqa: E402
from ados_extract.dynamics.extract import _task_spans  # noqa: E402
from ados_extract.dynamics.series import GRID_SEC  # noqa: E402
from ados_extract.task_segments import DEFAULT_TASK_SEGMENTS, load_task_segments_map  # noqa: E402

OUT = CFG.RESULTS / "round1"
TASKS = {3: "共同注意", 4: "実演", 6: "本のストーリーの説明", 7: "自由遊び"}
FEATURES = (
    ("dyad_silence_frac_all", "沈黙の割合"),
    ("txt_attention_bid_per_min", "呼びかけ語の数"),
    ("ges_child_head_turn_z", "頭の振れ"),
    ("ges_child_leaning_away_per_min", "上体の大きな動き"),
)
MIN_TASK_SEC = 20.0  # extract_task_features.py の dynamics と windows.py の extract_one
REASON_JA = {
    "value": "値あり",
    "no_session": "セッションの JSON が無い・読めない",
    "no_interval_row": "課題の区間が無い（その課題の行が無い）",
    "no_interval_blank": "課題の区間が無い（行はあるが開始・終了の時刻が空欄）",
    "no_interval_reversed": "課題の区間が無い（終了が開始より前）",
    "short_interval": "区間の合計が20秒未満",
    "short_grid": "区間に入る0.25秒格子の点が20秒分未満",
    "dur_le1": "区間の合計が1秒以下",
    "utt_lt4": "話者ラベルが child／examiner の発話が4件未満",
    "no_bid": "呼びかけ語が検出されない",
    "no_yaw_before": "最初の呼びかけの直前2秒に子の顔の向きが無い",
    "no_yaw_after": "最初の呼びかけの後3秒に子の顔の向きが無い",
    "no_yaw_both": "直前2秒・後3秒とも子の顔の向きが無い",
    "ref_lt3": "比較用の振れが3個未満",
    "ref_sd0": "比較用の振れの標準偏差が0",
}


def interval_reason(raw_rows: list[dict] | None, task: int) -> str:
    """区間が無いときの細かい理由．task_segments.json の t0／t1／task_id だけを見る．"""
    rows = [r for r in (raw_rows or []) if int(r.get("task_id", -1)) == task]
    if not rows:
        return "no_interval_row"
    if all(not str(r.get("t0", "")).strip() or not str(r.get("t1", "")).strip() for r in rows):
        return "no_interval_blank"
    return "no_interval_reversed"


def head_detail(session: dict, ivs: list[tuple[float, float]], anchor: float) -> dict:
    """頭の振れが値を持たない理由（windows._head_swing と _head_swing_z の分岐をなぞる）．"""
    yt, yv = W._child_yaw_track(session)
    nb = int(((yt >= anchor - W.GAZE_BASELINE_SEC) & (yt < anchor)).sum())
    na = int(((yt >= anchor) & (yt <= anchor + W.GAZE_RESPONSE_SEC)).sum())
    n_try, ref = 0, []
    for a, b in ivs:
        x = a + W.GAZE_BASELINE_SEC
        while x + W.GAZE_RESPONSE_SEC <= b:
            n_try += 1
            v = W._head_swing(yt, yv, x)
            if np.isfinite(v):
                ref.append(v)
            x += W.GAZE_REFERENCE_STEP_SEC
    frame_t = np.array([float(fr.get("time_sec", np.nan)) for fr in session.get("timeline") or []])
    in_iv = np.zeros(frame_t.size, bool)
    yaw_in = np.zeros(yt.size, bool)
    for a, b in ivs:
        in_iv |= (frame_t >= a) & (frame_t < b)
        yaw_in |= (yt >= a) & (yt < b)
    if nb == 0 and na == 0:
        reason = "no_yaw_both"
    elif nb == 0:
        reason = "no_yaw_before"
    elif na == 0:
        reason = "no_yaw_after"
    elif len(ref) < 3:
        reason = "ref_lt3"
    elif float(np.std(ref)) <= 0:
        reason = "ref_sd0"
    else:
        reason = "value"
    return {
        "reason": reason,
        "anchor_from_start_sec": anchor - ivs[0][0],
        "n_yaw_before": nb,
        "n_yaw_after": na,
        "n_ref_tried": n_try,
        "n_ref_finite": len(ref),
        "child_yaw_frame_frac": float(yaw_in.sum() / max(int(in_iv.sum()), 1)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(CFG.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    ids = lab["participant_id"].tolist()
    CFG.check_n(len(ids), "labels_min.csv")
    segs_map = load_task_segments_map(ids)
    raw_segs = json.loads(Path(DEFAULT_TASK_SEGMENTS).read_text(encoding="utf-8"))
    no_map = [p for p in ids if p not in segs_map]
    if no_map:
        print(f"注意：task_segments.json に無い ID（セッション内の区間に戻る）：{no_map}")

    recs, head_rows = [], []
    for i, pid in enumerate(ids, 1):
        path = W.session_path(CFG.DATA_ROOT, pid)
        session = None
        if path.exists():
            try:
                session = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                print(f"  {pid}: 読めない（{type(exc).__name__}）")
        override = segs_map.get(str(pid))
        for task in TASKS:
            out = {f: ("no_session", np.nan) for f, _ in FEATURES}
            if session is not None:
                segs = override if override is not None else (session.get("task_segments") or [])
                # --- 行動特徴（windows.extract_one の経路）---
                ivs = W._merge_intervals([
                    (float(t["session_start_sec"]), float(t["session_end_sec"]))
                    for t in segs
                    if int(t.get("task_id", -1)) == task
                    and t.get("session_start_sec") is not None and t.get("session_end_sec") is not None
                ])
                row = W.extract_one(session, task, task_segments=override)
                if not ivs:
                    r = interval_reason(raw_segs.get(pid), task)
                    for f in FEATURES[1:]:
                        out[f[0]] = (r, np.nan)
                elif sum(b - a for a, b in ivs) < MIN_TASK_SEC:
                    for f in FEATURES[1:]:
                        out[f[0]] = ("short_interval", np.nan)
                else:
                    assert row is not None
                    out["txt_attention_bid_per_min"] = ("value", row["txt_attention_bid_per_min"])
                    out["ges_child_leaning_away_per_min"] = ("value", row["ges_child_leaning_away_per_min"])
                    bids = W._bid_bursts(W._clip_any_speech(session.get("speech_segments") or [], ivs))
                    if not bids:
                        hr = "no_bid"
                    else:
                        d = head_detail(session, ivs, bids[0][0])
                        hr = d["reason"]
                        head_rows.append({"participant_id": pid, "task": task, "n_bids": len(bids),
                                          "interval_sec": sum(b - a for a, b in ivs), **d})
                    out["ges_child_head_turn_z"] = (hr, row["ges_child_head_turn_z"])
                    if (hr == "value") != np.isfinite(row["ges_child_head_turn_z"]):
                        raise SystemExit(f"{pid} 課題{task}: 頭の振れの理由 {hr} と値 {row['ges_child_head_turn_z']} が合わない")
                if row is None and out["txt_attention_bid_per_min"][0] == "value":
                    raise SystemExit(f"{pid} 課題{task}: extract_one が None なのに理由が付かない")
                # --- 沈黙の割合（dynamics の経路）---
                spans = _task_spans(segs, task)
                timeline = session.get("timeline") or []
                if not spans:
                    out["dyad_silence_frac_all"] = (interval_reason(raw_segs.get(pid), task), np.nan)
                elif not timeline:
                    out["dyad_silence_frac_all"] = ("no_session", np.nan)
                else:
                    times = np.array([float(f["time_sec"]) for f in timeline], dtype=float)
                    t0, t1 = float(times[0]), float(times[-1])
                    grid = t0 + GRID_SEC * np.arange(int(round((t1 - t0) / GRID_SEC)) + 1)
                    mask = np.zeros(grid.size, bool)
                    for a, b in spans:
                        mask |= (grid >= a) & (grid < b)
                    speech = session.get("speech_segments") or []
                    if mask.sum() * GRID_SEC < MIN_TASK_SEC:
                        out["dyad_silence_frac_all"] = ("short_grid", np.nan)
                    elif C.span_total(C.normalise_spans(spans)) <= 1.0:
                        out["dyad_silence_frac_all"] = ("dur_le1", np.nan)
                    else:
                        n_role = sum(1 for a, b in C.normalise_spans(spans)
                                     for u in C._clip(speech, a, b) if u.get("speaker") in C.ROLES)
                        val = C.conversation_features(speech, spans).get("dyad_silence_frac_all", np.nan)
                        reason = "utt_lt4" if n_role < 4 else "value"
                        if (reason == "value") != np.isfinite(val):
                            raise SystemExit(f"{pid} 課題{task}: 沈黙の割合の理由 {reason} と値 {val} が合わない")
                        out["dyad_silence_frac_all"] = (reason, val)
            for f, _ in FEATURES:
                recs.append({"participant_id": pid, "task": task, "feature": f,
                             "reason": out[f][0], "x": out[f][1]})
        del session
        print(f"  {i:>2}/{len(ids)} {pid}", flush=True)

    df = pd.DataFrame(recs)

    # --- points.csv との照合（ID の集合と値）---
    pts = pd.read_csv(CFG.OUTPUTS2 / "exp2_control_speakerfree/points.csv", dtype={"participant_id": str})
    checks, problems = [], []
    for f, fja in FEATURES:
        for task in TASKS:
            d = df[(df.feature == f) & (df.task == task) & (df.reason == "value")].set_index("participant_id")
            ref = pts[(pts.feature == f) & (pts.task == task)].set_index("participant_id")
            same_ids = set(d.index) == set(ref.index)
            common = sorted(set(d.index) & set(ref.index))
            maxdiff = float((d.loc[common, "x"] - ref.loc[common, "x"]).abs().max()) if common else 0.0
            checks.append({"feature": f, "task": task, "n": len(d), "n_points": len(ref),
                           "same_ids": same_ids, "max_abs_diff": maxdiff})
            if not same_ids or maxdiff > 1e-9:
                problems.append(f"{fja} 課題{task}: n {len(d)} 対 points.csv {len(ref)}，"
                                f"計算だけ {sorted(set(d.index) - set(ref.index))}，"
                                f"points.csv だけ {sorted(set(ref.index) - set(d.index))}，値の差の最大 {maxdiff:.3g}")
    chk = pd.DataFrame(checks)
    print(chk.to_string(index=False))
    if problems:
        print("\npoints.csv と一致しない．")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)

    # --- 人数の表 ---
    fja = dict(FEATURES)
    long = (df.groupby(["feature", "task", "reason"])["participant_id"]
            .agg(n="size", ids=lambda s: ";".join(sorted(s))).reset_index())
    long["feature_ja"] = long.feature.map(fja)
    long["task_ja"] = long.task.map(TASKS)
    long["reason_ja"] = long.reason.map(REASON_JA)
    order = {f: i for i, (f, _) in enumerate(FEATURES)}
    rorder = {r: i for i, r in enumerate(REASON_JA)}
    long = long.sort_values(["feature", "task", "reason"], key=lambda s: s.map(order) if s.name == "feature"
                            else (s.map(rorder) if s.name == "reason" else s))
    long[["feature", "feature_ja", "task", "task_ja", "reason", "reason_ja", "n", "ids"]].to_csv(
        OUT / "missing.csv", index=False)

    head = pd.DataFrame(head_rows)
    lines = [
        f"# 欠測の理由と人数（4特徴×4課題，{len(ids)}名）",
        "",
        "`paper/round1_missing.py` の出力．抽出のコードの分岐を前から順に当て，最初に当たった理由を1人1つ数えた．"
        "ID ごとの内訳は `missing.csv` の `ids` 列．",
        "",
        "## 照合",
        "",
        "16組すべてで，値のある子どもの ID の集合と値が `outputs2/exp2_control_speakerfree/points.csv` と一致した"
        f"（値の差の最大 {chk.max_abs_diff.max():.1g}）．",
        "",
        "## 表1：特徴×課題ごとの欠測の内訳",
        "",
        "| 特徴 | 課題 | 値あり（n） | 欠測 | 欠測の内訳 |",
        "|---|---|---|---|---|",
    ]
    for f, fj in FEATURES:
        for task, tj in TASKS.items():
            g = long[(long.feature == f) & (long.task == task)]
            nval = int(g.loc[g.reason == "value", "n"].sum())
            miss = g[g.reason != "value"]
            parts = "，".join(f"{r.reason_ja} {r.n}" for r in miss.itertuples()) or "—"
            lines.append(f"| {fj} | {task} {tj} | {nval} | {len(ids) - nval} | {parts} |")
    lines += [
        "",
        "## 表2：呼びかけが検出されたのに頭の振れが値を持たない子ども（課題ごと）",
        "",
        "| 課題 | 呼びかけ検出 | うち頭の振れあり | うち値なし | 値なしの内訳 |",
        "|---|---|---|---|---|",
    ]
    for task, tj in TASKS.items():
        h = head[head.task == task] if len(head) else head
        miss = h[h.reason != "value"]
        parts = "，".join(f"{REASON_JA[r]} {n}" for r, n in miss.reason.value_counts().items()) or "—"
        lines.append(f"| {task} {tj} | {len(h)} | {int((h.reason == 'value').sum())} | {len(miss)} | {parts} |")
    h3 = head[(head.task == 3) & (head.reason != "value")].sort_values("participant_id")
    lines += [
        "",
        "## 表3：課題3で呼びかけが検出され，頭の振れが値を持たない子ども",
        "",
        "「直前／直後」は最初の呼びかけの始まりの直前2秒・後3秒に子の顔の向きがあったフレームの数．"
        "「比較用」は同じ課題の中で1秒ずつずらして振れを測った位置の数と，そのうち値が出た数（3個以上要る）．"
        "「顔の向きの割合」は課題の区間の中のフレームのうち，子の顔の向きがあったものの割合．",
        "",
        "| ID | 理由 | 区間（秒） | 呼びかけ回数 | 最初の呼びかけ（区間の始まりから秒） | 直前 | 直後 | 比較用（試行／値あり） | 顔の向きの割合 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in h3.itertuples():
        lines.append(
            f"| {r.participant_id} | {REASON_JA[r.reason]} | {r.interval_sec:.0f} | {r.n_bids} | "
            f"{r.anchor_from_start_sec:.1f} | {r.n_yaw_before} | {r.n_yaw_after} | {r.n_ref_tried}／{r.n_ref_finite} | "
            f"{r.child_yaw_frame_frac:.2f} |"
        )
    lines += [
        "",
        "## 読むときの注意",
        "",
        "- 呼びかけ語の数は，区間があれば呼びかけが0回でも値（0）を持つ．欠測は区間が無いか短い場合だけである．",
        "- 上体の大きな動きも同じで，欠測は区間が無いか短い場合だけである．",
        "- 頭の振れは，呼びかけが1回も検出されない課題では値を持たない．",
        "- 沈黙の割合は誰が話したかを区別せずに計算するが，計算に入る前の条件（conversation_features）で"
        "話者ラベルが child か examiner の発話を4件以上要求している．",
        "- 行動特徴の「20秒未満」は区間の長さの合計で判定し，沈黙の割合の「20秒分未満」は 0.25 秒格子の点の数で判定する．"
        "このため同じ課題でも行動特徴と沈黙の割合で欠測する子どもが違いうる．",
        "",
    ]
    (OUT / "missing.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[lines.index("## 表1：特徴×課題ごとの欠測の内訳"):]))
    print(f"\n書き出し：{OUT / 'missing.csv'}，{OUT / 'missing.md'}")


if __name__ == "__main__":
    main()
