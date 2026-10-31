#!/usr/bin/env python3
"""査読ラウンド3の確定リスト（reviews/round3/ac.md）の新しい計算．

- R3K2  上体の閾値の感度（補足表 S26 に足す）．上体の大きな動き（ges_child_leaning_away_per_min）の閾値
        windows.LEAN_DEG を 15・20・25 度にして，実演課題（課題4）の値を59名について windows.extract_one で
        計算し直し，SA 得点との順位相関，人数，子どもを復元抽出した 95% 区間（1万回，種 20261014，
        ados_pre.confirm.boot_ci．S26 の既存の行と同じ求め方）を出す．閾値はモジュールの属性を一時的に
        書き換えて動かし，ファイルは書き換えない．20 度の値が outputs2/exp2_control_speakerfree/points.csv と
        一致し，ρ が cells.csv の +0.3887 になること，元の種で cells.csv の区間が再現されることを確かめる．
- R3K7  RQ3 の帰無の基準．無相関のときに期待される |ρ| の平均 √(2/(π(n−1))) を各組の n で計算し，
        指定外11組と指定5組で平均する．指定外のうち「95% 区間が0をまたぎ |ρ| < 0.2」の組について，
        区間の端の 0 から遠い側の |ρ| の範囲と，導いた向き（その特徴を指定した課題の符号）の側の端が
        指定5組の |ρ| の最小以上に届く組の数を数える（cells.csv の n と区間から．乱数は使わない）．
- R3K8  課題間の差16比較を1つの族にした BH（paper/numbers.json の task_diffs の p_two）．
        あわせて，特徴ごとの4比較の BH が numbers.json の q を再現することを確かめる．
- R3K13 予測の1人抜きの区間（表5に足す）．scripts2/run_weights_sa.py の build・prepare・fit を
        import して，5組の重回帰（最小二乗）と Ridge（どちらも中央値補完）の1人抜きの予測値を作り直し，
        outputs2/weights_sa/summary.json の値（ρ と平均絶対誤差）と一致することを確かめる．
        子どもを復元抽出して（1万回，種 20261015．2つの手法で同じ抽出の列），(a) 1人抜きの予測と SA 得点の
        順位相関の 95% 区間，(b) 標本平均を返す予測（1人抜きの平均）の平均絶対誤差 − モデルの平均絶対誤差の
        95% 区間を出す．予測値は固定し，モデルは当てはめ直さない．
- R3K15 呼びかけ語の一覧（windows.BID_RE）の表現ごとの件数（補足表 S24 に足す）．4課題（3・4・6・7）の
        人手の区間（task_segments.json）に入る発話（windows._clip_any_speech．話者を問わない）について，
        3.0 秒のまとめの前の一致を数える．件数は2通り：BID_RE を左から走査したときの一致の数（重ならない．
        表現の和が一致の総数）と，その表現を含む発話の数．課題長が20秒未満で値の無い子どもは数えない
        （extract_one と同じ）．まとめた後の回数が features_task.csv の txt_attention_bid_n と子どもごとに
        一致することを確かめる．書き起こしの文字列は画面にもファイルにも出さない（ID と件数だけ）．
- R3K20 1人抜きでの5組の ρ の最小と最大（補足表 S4 に足す）．outputs2/exp2_speakerfree/points.csv から．
- R3K1a ランダムフォレストの並べ替えの帰無（補足表 S17 に足す）．scripts2/run_ml_sa.py の
        「指定セル4列，中央値補完＋欠損フラグ，rf」のモデルで，SA 得点を子どもの間で並べ替えて1人抜きを
        やり直すことを100回行う．並べ替えは同じスクリプトの帰無と同じ作り方（np.random.default_rng(0) を
        1回作り，その列から100回 permutation を引く．森の種は 0 + 分割の番号）．p = (k+1)/101．
        森の n_jobs=-1 を 1 にして並べ替えを並列に回す（森の種は分割ごとに固定なので結果は変わらない．
        観測の R² が metrics.csv と一致することで確かめる）．並べ替えの作り方が同じであることは，
        同じ仕組みで ridge の4列の帰無を回し，metrics.json の null と一致することで確かめる．
        1回分の時間から見積もり，30分を超えるなら走らせずに見積もりだけを書き出す．

src/・src2/・scripts2/ は読む・import するだけで書き換えない（__pycache__ も書かない）．採点ファイルは開かない．

    python paper/round3_calcs.py              # 全部
    python paper/round3_calcs.py --steps 2,3  # 一部だけ

出力（results/round3/calcs/．値は丸める前のまま）：
    trunk_threshold.csv，trunk_threshold_values.csv（R3K2）
    rq3_null.json，rq3_null_cells.csv（R3K7）
    task_diffs_bh16.csv（R3K8）
    loo_pred_ci.json，loo_preds.csv（R3K13）
    bid_expressions.csv，bid_expressions_check.csv（R3K15）
    loo_rho_range.csv（R3K20）
    rf_null.json，rf_null_values.csv（R3K1a）
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
for p in (ROOT / "src2", ROOT / "scripts2"):
    sys.path.insert(0, str(p))

from ados_extract import windows as W  # noqa: E402
from ados_extract.task_segments import load_task_segments_map  # noqa: E402
from ados_pre.confirm import boot_ci, spearman  # noqa: E402

OUT = C.RESULTS / "round3" / "calcs"
NBOOT = 10000
SEED_SENS = 20261014      # S26 の既存の行（paper/round1_sensitivity.py）と同じ種
SEED_BOOT_ORIG = 20260910  # run_exp2_control.py の SEED_BOOT（cells.csv の区間の照合用）
SEED_LOO = 20261015        # 表5の1人抜きの区間
TRUNK = "ges_child_leaning_away_per_min"
LEAN_GRID = (15.0, 20.0, 25.0)
BID_TASKS = (3, 4, 6, 7)
TASK_EN = {3: "Response to joint attention", 4: "Demonstration task", 6: "Telling a story from a book",
           7: "Free play"}  # paper/numbers.json の task_en と同じ
RF_LIMIT_SEC = 30 * 60

# 呼びかけ語の一覧の表現（BID_RE の最上位の選択肢．前後の規則（直前が「て」「で」でない）を含む）
BID_BRANCHES = W.BID_RE.pattern.split("|")
assert "|".join(BID_BRANCHES) == W.BID_RE.pattern
BID_NAMED = re.compile("|".join(f"(?P<b{i}>{b})" for i, b in enumerate(BID_BRANCHES)))
BID_EACH = [re.compile(b) for b in BID_BRANCHES]


def rnd(x: float, k: int) -> float:
    """四捨五入（0.5 は 0 から遠い側）．"""
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP))


def f(x: float, k: int = 3, sign: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return "nan"
    v = rnd(x, k)
    return f"{v:+.{k}f}" if sign else f"{v:.{k}f}"


def labels() -> pd.DataFrame:
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    C.check_n(len(lab), "labels_min.csv")
    assert not lab["participant_id"].str.contains("-").any()
    return lab


# ---------------------------------------------------------------------------
# R3K2・R3K15：セッションの JSON を1回ずつ読んで，上体の閾値と呼びかけ語の件数を数える
# ---------------------------------------------------------------------------
_SEGS: dict | None = None


def _init_scan(ids: list[str]) -> None:
    global _SEGS
    _SEGS = load_task_segments_map(ids)


def _task_ivs(segs: list[dict], task: int) -> list[tuple[float, float]]:
    """extract_one と同じ課題の区間（同じ課題の行の和集合）．"""
    return W._merge_intervals([
        (float(t["session_start_sec"]), float(t["session_end_sec"]))
        for t in segs
        if int(t.get("task_id", -1)) == int(task)
        and t.get("session_start_sec") is not None and t.get("session_end_sec") is not None
    ])


def _scan_one(pid: str) -> dict:
    """1人分．返すのは ID と数値だけ（書き起こしの文字列は返さない）．"""
    path = W.session_path(C.DATA_ROOT, pid)
    if not path.exists():
        return {"pid": pid, "missing": True}
    sess = json.loads(path.read_text(encoding="utf-8"))
    segs = _SEGS.get(pid)
    if segs is None:  # 人手の区間が無ければ数えない（セッションに埋め込まれた区間は使わない）
        return {"pid": pid, "missing": True}
    out: dict = {"pid": pid, "missing": False, "trunk": {}, "bid": {}}

    old = W.LEAN_DEG
    try:
        for th in LEAN_GRID:
            W.LEAN_DEG = th
            row = W.extract_one(sess, 4, task_segments=segs)
            out["trunk"][th] = None if row is None else float(row[TRUNK])
    finally:
        W.LEAN_DEG = old

    raw = sess.get("speech_segments") or []
    for task in BID_TASKS:
        ivs = _task_ivs(segs, task)
        if not ivs or sum(b - a for a, b in ivs) < 20.0:
            continue
        utts = W._clip_any_speech(raw, ivs)
        n_match = [0] * len(BID_BRANCHES)
        n_utt = [0] * len(BID_BRANCHES)
        n_utt_any, n_span_mismatch = 0, 0
        for u in utts:
            text = str(u.get("text") or "")
            spans_all = [m.span() for m in W.BID_RE.finditer(text)]
            named = list(BID_NAMED.finditer(text))
            if [m.span() for m in named] != spans_all:
                n_span_mismatch += 1
            for m in named:
                n_match[int(m.lastgroup[1:])] += 1
            for i, rx in enumerate(BID_EACH):
                if rx.search(text):
                    n_utt[i] += 1
            if W.BID_RE.search(text):
                n_utt_any += 1
        out["bid"][task] = {"n_utt_clipped": len(utts), "n_utt_any": n_utt_any, "n_match": n_match, "n_utt": n_utt,
                            "n_bids_merged": len(W._bid_bursts(utts)), "n_span_mismatch": n_span_mismatch}
    del sess
    return out


def scan_sessions(ids: list[str], workers: int) -> list[dict]:
    assert W.LEAN_DEG == 20.0 and W.BID_MERGE_SEC == 3.0
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(workers, initializer=_init_scan, initargs=(ids,)) as ex:
        for i, r in enumerate(ex.map(_scan_one, ids), 1):
            res.append(r)
            print(f"  {i:>2}/{len(ids)} {r['pid']}{'（無し）' if r.get('missing') else ''}", flush=True)
    print(f"  セッションの走査 {time.time() - t0:.0f} 秒")
    return res


def step_trunk(scan: list[dict], lab: pd.DataFrame) -> None:
    print("\n=== R3K2 上体の閾値の感度（実演課題） ===")
    sa = lab.set_index("participant_id")["SA"].astype(float)
    vals = pd.DataFrame({th: {r["pid"]: (np.nan if r.get("missing") or r["trunk"][th] is None else r["trunk"][th])
                              for r in scan} for th in LEAN_GRID})
    vals.index.name = "participant_id"
    vals.columns = [f"lean{int(th)}" for th in LEAN_GRID]

    # 照合：20 度の値と points.csv，ρ と cells.csv の区間
    pts = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/points.csv", dtype={"participant_id": str})
    cells = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/cells.csv")
    ref = pts[(pts.task == 4) & (pts.feature == TRUNK)].set_index("participant_id")
    mine = vals["lean20"].dropna()
    if set(mine.index) != set(ref.index):
        raise SystemExit(f"20 度で値のある ID が points.csv と違う（計算だけ {sorted(set(mine.index) - set(ref.index))}，"
                         f"points.csv だけ {sorted(set(ref.index) - set(mine.index))}）")
    dmax = float((mine - ref.loc[mine.index, "x"]).abs().max())
    if dmax > 1e-9:
        raise SystemExit(f"20 度の値が points.csv と違う（差の最大 {dmax:.3g}）")
    if float((sa[mine.index] - ref.loc[mine.index, "y"]).abs().max()) > 0:
        raise SystemExit("labels_min.csv の SA が points.csv の y と違う")
    c = cells[(cells.task == 4) & (cells.feature == TRUNK)].iloc[0]
    x, y = mine.to_numpy(float), sa[mine.index].to_numpy(float)
    key = f"SA_4_{TRUNK}"
    lo0, hi0, _ = boot_ci(x, y, NBOOT, SEED_BOOT_ORIG + sum(ord(ch) for ch in key))
    rho20 = spearman(x, y)
    ok_cells = abs(rho20 - c.rho) < 1e-12 and abs(lo0 - c.ci_lo) < 1e-12 and abs(hi0 - c.ci_hi) < 1e-12
    print(f"照合：20 度の値は points.csv と一致（n={len(mine)}，差の最大 {dmax:.2g}）．ρ {rho20:+.6f}（cells.csv {c.rho:+.6f}），"
          f"元の種の区間 {lo0:+.6f}〜{hi0:+.6f}（cells.csv {c.ci_lo:+.6f}〜{c.ci_hi:+.6f}）→ {'一致' if ok_cells else '不一致'}")
    if not ok_cells:
        raise SystemExit("cells.csv の ρ と区間が再現されない")

    rows = []
    for th in LEAN_GRID:
        s = vals[f"lean{int(th)}"].dropna()
        x, y = s.to_numpy(float), sa[s.index].to_numpy(float)
        lo, hi, n_ok = boot_ci(x, y, NBOOT, SEED_SENS)
        b = vals["lean20"].dropna()
        common = s.index.intersection(b.index)
        rows.append({"threshold_deg": th, "is_used": th == 20.0, "n": len(x), "rho": spearman(x, y),
                     "ci_lo": lo, "ci_hi": hi, "n_boot_finite": n_ok, "seed": SEED_SENS,
                     "n_zero": int((x == 0).sum()), "median_per_min": float(np.median(x)),
                     "n_changed_vs_20": int((~np.isclose(s[common], b[common], rtol=0, atol=1e-12)).sum()),
                     "ids_lost_vs_20": ";".join(sorted(set(b.index) - set(s.index))),
                     "ids_gained_vs_20": ";".join(sorted(set(s.index) - set(b.index)))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "trunk_threshold.csv", index=False)
    vals.join(sa).to_csv(OUT / "trunk_threshold_values.csv")
    for r in res.itertuples():
        print(f"  {r.threshold_deg:.0f} 度：n={r.n}，ρ {f(r.rho)}（{f(r.ci_lo)}〜{f(r.ci_hi)}），"
              f"0 の子ども {r.n_zero}，中央値 {f(r.median_per_min, 2, False)}／分，20 度と値が違う {r.n_changed_vs_20} 名")


def step_bids(scan: list[dict]) -> None:
    print("\n=== R3K15 呼びかけ語の表現ごとの件数（まとめる前） ===")
    feat = pd.read_csv(C.WINDOWS_CSV, dtype={"participant_id": str})
    feat = feat.set_index(["participant_id", "task_id"])["txt_attention_bid_n"]
    rows, check = [], []
    for task in BID_TASKS:
        rs = [r for r in scan if not r.get("missing") and task in r["bid"]]
        n_match = np.sum([r["bid"][task]["n_match"] for r in rs], axis=0)
        n_utt = np.sum([r["bid"][task]["n_utt"] for r in rs], axis=0)
        n_any = sum(r["bid"][task]["n_utt_any"] for r in rs)
        n_clip = sum(r["bid"][task]["n_utt_clipped"] for r in rs)
        n_merged = sum(r["bid"][task]["n_bids_merged"] for r in rs)
        n_mis = sum(r["bid"][task]["n_span_mismatch"] for r in rs)
        if n_mis:
            raise SystemExit(f"課題{task}：表現ごとの走査が BID_RE の一致と {n_mis} 件の発話で食い違う")
        # 子どもごとの照合
        bad = []
        for r in rs:
            ref = feat.get((r["pid"], task))
            if ref is None or int(ref) != r["bid"][task]["n_bids_merged"]:
                bad.append(r["pid"])
        ids_feat = {p for (p, t) in feat.index if t == task}
        lab_ids = {r["pid"] for r in scan}
        missing_in_scan = sorted((ids_feat & lab_ids) - {r["pid"] for r in rs})
        check.append({"task": task, "n_children": len(rs), "n_utt_in_spans": n_clip, "n_utt_with_any_bid": n_any,
                      "n_matches_total": int(n_match.sum()), "n_bids_after_merge": n_merged,
                      "n_children_bid_n_mismatch_vs_features_task": len(bad), "ids_mismatch": ";".join(bad),
                      "ids_in_features_task_not_scanned": ";".join(missing_in_scan)})
        for i, br in enumerate(BID_BRANCHES):
            rows.append({"task": task, "activity": TASK_EN[task], "expression_regex": br,
                         "n_matches": int(n_match[i]), "n_utterances_containing": int(n_utt[i])})
        print(f"  課題{task}：{len(rs)} 名，区間の発話 {n_clip}，一覧に当たる発話 {n_any}，一致 {int(n_match.sum())}，"
              f"まとめた後 {n_merged}．features_task.csv と回数が違う子ども {len(bad)} 名"
              + (f"，features_task.csv にあって数えていない子ども {missing_in_scan}" if missing_in_scan else ""))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "bid_expressions.csv", index=False)
    pd.DataFrame(check).to_csv(OUT / "bid_expressions_check.csv", index=False)
    wide = tab.pivot_table(index="expression_regex", columns="task", values="n_matches", sort=False)
    wide["計"] = wide.sum(axis=1)
    print("一致の数（BID_RE を左から走査．表現 × 課題）：")
    print(wide.to_string())
    if any(c["n_children_bid_n_mismatch_vs_features_task"] for c in check):
        raise SystemExit("まとめた後の回数が features_task.csv と一致しない子どもがいる")


# ---------------------------------------------------------------------------
# R3K7 RQ3 の帰無の基準
# ---------------------------------------------------------------------------
def step_rq3_null() -> None:
    print("\n=== R3K7 RQ3 の帰無の基準 ===")
    cells = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/cells.csv").drop(columns=["feature_ja", "task_ja"])
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    sign = {c["feature"]: int(c["sign"]) for c in num["primary"]}
    cells["expected_abs_rho_null"] = np.sqrt(2.0 / (math.pi * (cells["n"] - 1)))
    mm, mt = cells[~cells.matched], cells[cells.matched]
    assert len(mm) == 11 and len(mt) == 5
    min_matched = float(mt["abs_rho"].min())
    cells["derived_sign"] = cells["feature"].map(sign)
    cells["crosses_zero"] = (cells["ci_lo"] < 0) & (cells["ci_hi"] > 0)
    cells["no_assoc"] = (~cells.matched) & cells["crosses_zero"] & (cells["abs_rho"] < 0.2)
    cells["far_end_abs"] = np.maximum(cells["ci_lo"].abs(), cells["ci_hi"].abs())
    cells["derived_side_end"] = np.where(cells["derived_sign"] > 0, cells["ci_hi"], -cells["ci_lo"])
    cells["derived_side_reaches_min_matched"] = cells["derived_side_end"] >= min_matched
    na = cells[cells.no_assoc]
    if not (cells["no_assoc"] == ((~cells.matched) & cells["null_ok"])).all():
        raise SystemExit("「区間が0をまたぎ |ρ| < 0.2」の組が cells.csv の null_ok と一致しない")
    res = {
        "n_mismatched": int(len(mm)), "n_matched": int(len(mt)),
        "expected_abs_rho_mean_mismatched": float(mm["n"].map(lambda n: math.sqrt(2 / (math.pi * (n - 1)))).mean()),
        "expected_abs_rho_mean_matched": float(mt["n"].map(lambda n: math.sqrt(2 / (math.pi * (n - 1)))).mean()),
        "observed_abs_rho_mean_mismatched": float(mm["abs_rho"].mean()),
        "observed_abs_rho_mean_matched": float(mt["abs_rho"].mean()),
        "min_abs_rho_matched": min_matched,
        "n_no_assoc": int(len(na)),
        "no_assoc_far_end_abs_min": float(na["far_end_abs"].min()),
        "no_assoc_far_end_abs_max": float(na["far_end_abs"].max()),
        "no_assoc_derived_side_end_min": float(na["derived_side_end"].min()),
        "no_assoc_derived_side_end_max": float(na["derived_side_end"].max()),
        "n_no_assoc_derived_side_reaches_min_matched": int(na["derived_side_reaches_min_matched"].sum()),
        "n_no_assoc_derived_side_reaches_0.282": int((na["derived_side_end"] >= 0.282).sum()),
        "formula": "sqrt(2/(pi*(n-1)))",
        "derived_sign": sign,
    }
    (OUT / "rq3_null.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    cells.to_csv(OUT / "rq3_null_cells.csv", index=False)
    print(f"  期待される |ρ| の平均：指定外11組 {f(res['expected_abs_rho_mean_mismatched'], 3, False)}"
          f"（観測 {f(res['observed_abs_rho_mean_mismatched'], 3, False)}），"
          f"指定5組 {f(res['expected_abs_rho_mean_matched'], 3, False)}（観測 {f(res['observed_abs_rho_mean_matched'], 3, False)}）")
    print(f"  関連が検出されない {len(na)} 組：0 から遠い側の端 |ρ| {f(res['no_assoc_far_end_abs_min'], 3, False)}〜"
          f"{f(res['no_assoc_far_end_abs_max'], 3, False)}．導いた向きの側の端 {f(res['no_assoc_derived_side_end_min'])}〜"
          f"{f(res['no_assoc_derived_side_end_max'])}，指定組の最小 |ρ| {f(min_matched, 4, False)} 以上に届く組 "
          f"{res['n_no_assoc_derived_side_reaches_min_matched']}（0.282 で切ると {res['n_no_assoc_derived_side_reaches_0.282']}）")
    print(na[["feature", "task", "n", "rho", "ci_lo", "ci_hi", "far_end_abs", "derived_sign", "derived_side_end",
              "derived_side_reaches_min_matched"]].round(4).to_string(index=False))


# ---------------------------------------------------------------------------
# R3K8 16比較を1つの族にした BH
# ---------------------------------------------------------------------------
def step_bh16() -> None:
    print("\n=== R3K8 課題間の差16比較の BH ===")
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    d = pd.DataFrame(num["task_diffs"])
    assert len(d) == 16
    q4 = d.groupby("feature", sort=False)["p_two"].transform(lambda p: false_discovery_control(p.to_numpy(), method="bh"))
    dmax = float((q4 - d["q"]).abs().max())
    print(f"  照合：特徴ごとの4比較の BH は numbers.json の q を再現（差の最大 {dmax:.2g}）")
    if dmax > 1e-12:
        raise SystemExit("特徴ごとの BH が numbers.json の q と一致しない")
    d["q_bh16"] = false_discovery_control(d["p_two"].to_numpy(), method="bh")
    d["below_005_bh16"] = d["q_bh16"] < 0.05
    d = d.rename(columns={"q": "q_bh4_within_feature"})
    d.to_csv(OUT / "task_diffs_bh16.csv", index=False)
    for r in d.itertuples():
        print(f"  {r.feature_en:24s} {r.task_a}−{r.task_b}：差 {f(r.diff)}，p {f(r.p_two, 4, False)}，"
              f"q(4) {f(r.q_bh4_within_feature, 3, False)}，q(16) {f(r.q_bh16, 3, False)}{'  ← 0.05 未満' if r.below_005_bh16 else ''}")


# ---------------------------------------------------------------------------
# R3K13 予測の1人抜きの区間
# ---------------------------------------------------------------------------
def step_loo_ci() -> None:
    print("\n=== R3K13 予測の1人抜きの区間 ===")
    import run_weights_sa as RW

    x, y = RW.build()
    raw, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    n = len(yv)
    C.check_n(n, "run_weights_sa.build()")
    base = (yv.sum() - yv) / (n - 1)
    summ = json.loads((C.OUTPUTS2 / "weights_sa/summary.json").read_text(encoding="utf-8"))
    ref = {(s["手法"], s["欠損の扱い"]): s for s in summ}
    preds = pd.DataFrame({"participant_id": x.index, "SA": yv, "pred_mean_loo": base})
    out = {"seed": SEED_LOO, "n_boot": NBOOT, "n": n,
           "baseline": "mean of the other 58 children ((sum(y) - y_i) / (n - 1))",
           "mae_baseline": float(np.mean(np.abs(yv - base)))}
    for method, name in (("ols", "重回帰"), ("ridge", "Ridge")):
        pred = np.empty(n)
        for i in range(n):
            m = np.ones(n, dtype=bool)
            m[i] = False
            xtr, xte = RW.prepare(raw[m], raw[i:i + 1], impute=True)
            w, b, _a = RW.fit(xtr, yv[m], method=method)
            pred[i] = float(xte[0] @ w + b)
        rho = float(stats.spearmanr(yv, pred).statistic)
        mae = float(np.mean(np.abs(yv - pred)))
        r = ref[(name, "中央値補完")]["1人抜き"]
        ok = round(rho, 4) == r["ρ"] and round(mae, 3) == r["平均絶対誤差"]
        print(f"  照合 {name}：ρ {rho:.6f}（summary.json {r['ρ']}），平均絶対誤差 {mae:.6f}（{r['平均絶対誤差']}）→ "
              f"{'一致' if ok else '不一致'}")
        if not ok:
            raise SystemExit(f"{name} の1人抜きが summary.json と一致しない")
        preds[f"pred_{method}_loo"] = pred
        e_mod, e_base = np.abs(yv - pred), np.abs(yv - base)
        rng = np.random.default_rng(SEED_LOO)
        rhos = np.full(NBOOT, np.nan)
        dmae = np.empty(NBOOT)
        for k in range(NBOOT):
            idx = rng.integers(0, n, n)
            dmae[k] = e_base[idx].mean() - e_mod[idx].mean()
            if np.unique(yv[idx]).size < 3 or np.unique(pred[idx]).size < 3:
                continue
            rhos[k] = stats.spearmanr(yv[idx], pred[idx]).statistic
        rhos = rhos[np.isfinite(rhos)]
        out[method] = {"rho": rho, "rho_ci_lo": float(np.percentile(rhos, 2.5)), "rho_ci_hi": float(np.percentile(rhos, 97.5)),
                       "n_boot_finite_rho": int(rhos.size), "mae": mae,
                       "mae_gain": float(e_base.mean() - e_mod.mean()),
                       "mae_gain_ci_lo": float(np.percentile(dmae, 2.5)), "mae_gain_ci_hi": float(np.percentile(dmae, 97.5)),
                       "frac_boot_gain_le_0": float(np.mean(dmae <= 0))}
        o = out[method]
        print(f"  {name}：ρ {f(rho)}（95% 区間 {f(o['rho_ci_lo'])}〜{f(o['rho_ci_hi'])}），平均絶対誤差 {f(mae, 3, False)}，"
              f"標本平均の予測 {f(out['mae_baseline'], 3, False)} との差 {f(o['mae_gain'])}（{f(o['mae_gain_ci_lo'])}〜"
              f"{f(o['mae_gain_ci_hi'])}）")
    (OUT / "loo_pred_ci.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    preds.to_csv(OUT / "loo_preds.csv", index=False)


# ---------------------------------------------------------------------------
# R3K20 1人抜きでの5組の ρ の範囲
# ---------------------------------------------------------------------------
def step_loo_rho() -> None:
    print("\n=== R3K20 1人抜きでの5組の ρ ===")
    pts = pd.read_csv(C.OUTPUTS2 / "exp2_speakerfree/points.csv", dtype={"participant_id": str})
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    rows = []
    for c in num["primary"]:
        d = pts[(pts.task == int(c["task"])) & (pts.feature == c["feature"])]
        x, y, ids = d["x"].to_numpy(float), d["y"].to_numpy(float), d["participant_id"].to_numpy()
        rho = spearman(x, y)
        if abs(rho - c["rho"]) > 1e-12 or len(x) != c["n"]:
            raise SystemExit(f"{c['feature']}×{c['task']}：points.csv の ρ が numbers.json と違う")
        loo = np.array([spearman(np.delete(x, i), np.delete(y, i)) for i in range(len(x))])
        rows.append({"task": int(c["task"]), "activity": c["task_en"], "feature": c["feature"], "feature_en": c["feature_en"],
                     "n": len(x), "rho": rho, "loo_rho_min": float(loo.min()), "loo_rho_max": float(loo.max()),
                     "id_dropped_at_min": ids[int(loo.argmin())], "id_dropped_at_max": ids[int(loo.argmax())],
                     "loo_same_sign_all": bool(np.all(np.sign(loo) == np.sign(rho)))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "loo_rho_range.csv", index=False)
    for r in res.itertuples():
        print(f"  {r.feature_en:24s} × {r.activity:36s} n={r.n}：ρ {f(r.rho)}，1人抜き {f(r.loo_rho_min)}〜{f(r.loo_rho_max)}")


# ---------------------------------------------------------------------------
# R3K1a ランダムフォレストの並べ替えの帰無
# ---------------------------------------------------------------------------
_ML_X = None


def _single_thread_rf(**kw):
    from sklearn.ensemble import RandomForestRegressor
    kw["n_jobs"] = 1  # 森の木の種は random_state で決まるので，並列の数は結果を変えない
    return RandomForestRegressor(**kw)


def _ml():
    import run_ml_sa as ML
    ML.RandomForestRegressor = _single_thread_rf  # 読み込んだモジュールの中だけで差し替える（ファイルは変えない）
    return ML


def _init_ml() -> None:
    global _ML_X
    ML = _ml()
    xw, _y = ML.build_matrix(with_duration=False)
    _ML_X = xw[[f"{nm}__task{t:02d}" for nm, t in ML.DESIGNATED]]


def _null_one(args) -> float:
    yp, model = args
    ML = _ml()
    ys = pd.Series(yp, index=_ML_X.index)
    return float(ML.score(yp, ML.loo(_ML_X, ys, model=model, impute=True))["r2"])


def step_rf_null(n_perm: int, workers: int) -> None:
    print("\n=== R3K1a ランダムフォレストの並べ替えの帰無（指定セル4列，中央値補完＋欠損フラグ） ===")
    ML = _ml()
    xw, y_all = ML.build_matrix(with_duration=False)
    xn = xw[[f"{nm}__task{t:02d}" for nm, t in ML.DESIGNATED]]
    lab = labels().set_index("participant_id")
    if not (y_all.to_numpy(float) == lab.loc[y_all.index.astype(str), "SA"].to_numpy(float)).all():
        raise SystemExit("run_ml_sa.py の SA が outputs2/labels_min.csv と違う")
    met = json.loads((C.OUTPUTS2 / "ml_sa/metrics.json").read_text(encoding="utf-8"))
    obs_ref = met["runs"]["指定セル4列|中央値補完＋欠損フラグ|rf"]["r2"]
    t0 = time.time()
    obs = ML.score(y_all.to_numpy(float), ML.loo(xn, y_all, model="rf", impute=True))["r2"]
    t_one = time.time() - t0
    print(f"  観測の R² {obs:.10f}（metrics.json {obs_ref:.10f}，差 {abs(obs - obs_ref):.2g}），1人抜き1回 {t_one:.1f} 秒")
    if abs(obs - obs_ref) > 1e-9:
        raise SystemExit("観測の R² が metrics.json と一致しない")
    est = t_one * n_perm / workers * 1.15
    info = {"model": "指定セル4列|中央値補完＋欠損フラグ|rf", "statistic": "out-of-sample R2 (leave-one-out)",
            "n_perm": n_perm, "perm_seed": int(ML.SEED), "rf_random_state": f"{ML.SEED} + fold index",
            "n_estimators": 500, "observed_r2": obs, "observed_r2_metrics_json": obs_ref,
            "seconds_one_loo_single_thread": t_one, "workers": workers, "estimated_seconds": est}
    print(f"  見積もり：{t_one:.1f} 秒 × {n_perm} 回 ÷ {workers} 並列 ≈ {est / 60:.1f} 分")
    if est > RF_LIMIT_SEC:
        info["status"] = "not run: estimate exceeds 30 min"
        (OUT / "rf_null.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print("  30分を超える見積もりなので走らせない")
        return

    # 並べ替えの列：run_ml_sa.py の帰無と同じ（default_rng(SEED) を1回作り，順に permutation を引く）
    rng = np.random.default_rng(ML.SEED)
    perms = [rng.permutation(y_all.to_numpy()).astype(float) for _ in range(n_perm)]

    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init_ml) as ex:
        ridge_vals = np.array(list(ex.map(_null_one, [(p, "ridge") for p in perms])))
        ref = met["null"]["指定セル4列|中央値補完＋欠損フラグ|ridge"]
        robs = met["runs"]["指定セル4列|中央値補完＋欠損フラグ|ridge"]["r2"]
        rchk = {"null_mean": float(ridge_vals.mean()), "null_sd": float(ridge_vals.std()),
                "null_q95": float(np.quantile(ridge_vals, 0.95)), "null_max": float(ridge_vals.max()),
                "p_one_sided": float((np.sum(ridge_vals >= robs) + 1) / (n_perm + 1))}
        rok = all(abs(rchk[k] - ref[k]) < 1e-9 for k in rchk) and ref["n_perm"] == n_perm
        print(f"  照合（ridge の4列の帰無）：平均 {rchk['null_mean']:+.6f}（{ref['null_mean']:+.6f}），"
              f"p {rchk['p_one_sided']:.4f}（{ref['p_one_sided']:.4f}）→ {'一致' if rok else '不一致'}"
              f"（{time.time() - t0:.0f} 秒）")
        if not rok:
            raise SystemExit("ridge の帰無が metrics.json と一致しない．並べ替えの作り方が違う")
        t0 = time.time()
        vals = np.array(list(ex.map(_null_one, [(p, "rf") for p in perms])))
    k = int(np.sum(vals >= obs))
    info.update({"status": "done", "seconds_null": time.time() - t0, "ridge_null_check": rchk,
                 "null_mean": float(vals.mean()), "null_sd": float(vals.std()), "null_q95": float(np.quantile(vals, 0.95)),
                 "null_max": float(vals.max()), "k_ge_observed": k, "p_one_sided": (k + 1) / (n_perm + 1)})
    (OUT / "rf_null.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame({"perm": np.arange(n_perm), "r2_rf": vals, "r2_ridge": ridge_vals}).to_csv(OUT / "rf_null_values.csv",
                                                                                           index=False)
    print(f"  帰無 {n_perm} 回（{info['seconds_null'] / 60:.1f} 分）：平均 {f(info['null_mean'])}，SD {f(info['null_sd'], 3, False)}，"
          f"95% 点 {f(info['null_q95'])}，最大 {f(info['null_max'])}．観測 {f(obs)} 以上 k = {k}，p = {f(info['p_one_sided'], 4, False)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="1,2,3,4,5,6,7", help="計算の番号（依頼の1〜7）をカンマで")
    ap.add_argument("--workers", type=int, default=6, help="セッションの JSON を読む並列の数（1つ数 GB を使う）")
    ap.add_argument("--rf-workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--rf-perm", type=int, default=100)
    args = ap.parse_args()
    steps = {int(s) for s in args.steps.split(",") if s}
    OUT.mkdir(parents=True, exist_ok=True)
    lab = labels()
    ids = lab["participant_id"].tolist()

    if steps & {1, 5}:
        print("=== セッションの走査（R3K2・R3K15） ===")
        scan = scan_sessions(ids, args.workers)
        if 1 in steps:
            step_trunk(scan, lab)
        if 5 in steps:
            step_bids(scan)
    if 2 in steps:
        step_rq3_null()
    if 3 in steps:
        step_bh16()
    if 4 in steps:
        step_loo_ci()
    if 6 in steps:
        step_loo_rho()
    if 7 in steps:
        step_rf_null(args.rf_perm, args.rf_workers)
    print(f"\n書き出し：{OUT}")


if __name__ == "__main__":
    main()
