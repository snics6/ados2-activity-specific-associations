#!/usr/bin/env python3
"""査読ラウンド1：抽出の定数の感度（課題3の呼びかけ語の数と頭の振れ）．

src/ados_extract/windows.py の3つの定数を1つずつ前後に動かし，
課題3（共同注意への反応）の2特徴を59名について計算し直して，SA 得点との順位相関を比べる．

    BID_MERGE_SEC      近い呼びかけを1回にまとめる間隔     2.0／3.0／4.0 秒（元は 3.0）
    GAZE_RESPONSE_SEC  呼びかけの後に頭の振れを測る窓      2.0／3.0／4.0 秒（元は 3.0）
    GAZE_BASELINE_SEC  振れの基準にする呼びかけ直前の区間  1.0／2.0／3.0 秒（元は 2.0）

動かさない2つは元の値に固定する．定数はモジュールの属性を一時的に書き換えて動かし，
ファイルは書き換えない．値は windows.extract_one（extract_task_features.py が使う経路）で計算し，
課題の区間は data/task_segments.json（load_task_segments_map）から取る．

まず元の値（3.0／3.0／2.0）で計算した値が outputs2/exp2_control_speakerfree/points.csv の
課題3の2特徴の x と一致することを確かめる．一致しなければ違いを表示して止まり，感度の表は作らない．
あわせて，同じ点で ados_pre.confirm.boot_ci を元の種で回すと cells.csv の 95% 区間が再現されることも確かめる．

各設定の区間は，子どもを復元抽出する百分位ブートストラップ（1万回，種 20261014，
ados_pre.confirm.boot_ci）．書き起こしの文字列は画面にもファイルにも出さない（ID と数値だけ）．

    python paper/round1_sensitivity.py

入力：<data_root>/<ID>/<ID>_multimodal_session_v1.json，task_segments.json（設定ファイルで指定），
      outputs2/labels_min.csv（SA 列），outputs2/exp2_control_speakerfree/points.csv・cells.csv（照合用）
出力：results/round1/sensitivity.csv，results/round1/sensitivity.md
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
sys.path.insert(0, str(ROOT / "src2"))

from ados_extract import windows as W  # noqa: E402
from ados_extract.task_segments import load_task_segments_map  # noqa: E402
from ados_pre.confirm import boot_ci, spearman  # noqa: E402

OUT = C.RESULTS / "round1"
SEED, NBOOT = 20261014, 10000
TASK = 3
FEATURES = (
    ("txt_attention_bid_per_min", "呼びかけ語の数"),
    ("ges_child_head_turn_z", "頭の振れ"),
)
BASE = {"BID_MERGE_SEC": 3.0, "GAZE_RESPONSE_SEC": 3.0, "GAZE_BASELINE_SEC": 2.0}
CONST_JA = {
    "BID_MERGE_SEC": "まとめる間隔",
    "GAZE_RESPONSE_SEC": "観察窓",
    "GAZE_BASELINE_SEC": "基準区間",
}
GRID = {
    "BID_MERGE_SEC": (2.0, 3.0, 4.0),
    "GAZE_RESPONSE_SEC": (2.0, 3.0, 4.0),
    "GAZE_BASELINE_SEC": (1.0, 2.0, 3.0),
}
# 照合用：run_exp2_control.py の cell_seed と ados_pre.design.SEED_BOOT
SEED_BOOT_ORIG = 20260910


@contextlib.contextmanager
def constants(**kw: float):
    """windows モジュールの定数を一時的に書き換え，抜けるときに戻す．"""
    old = {k: getattr(W, k) for k in kw}
    try:
        for k, v in kw.items():
            setattr(W, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(W, k, v)


def settings() -> list[tuple[str, dict[str, float]]]:
    """(名前, 定数の組)．元の組は1回だけ計算する．"""
    out = [("base", dict(BASE))]
    for k, vals in GRID.items():
        for v in vals:
            if v == BASE[k]:
                continue
            out.append((f"{k}={v}", {**BASE, k: v}))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in BASE.items():
        if getattr(W, k) != v:
            raise SystemExit(f"windows.{k} が {getattr(W, k)} で，想定の {v} と違う")

    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    ids = lab["participant_id"].tolist()
    sa = lab.set_index("participant_id")["SA"].astype(float)
    C.check_n(len(ids), "labels_min.csv")
    segs_map = load_task_segments_map(ids)

    sets = settings()
    vals = {name: {f: {} for f, _ in FEATURES} for name, _ in sets}
    for i, pid in enumerate(ids, 1):
        path = W.session_path(C.DATA_ROOT, pid)
        if not path.exists():
            print(f"  {pid}: セッションの JSON が無い")
            continue
        session = json.loads(path.read_text(encoding="utf-8"))
        override = segs_map.get(str(pid))
        for name, consts in sets:
            with constants(**consts):
                row = W.extract_one(session, TASK, task_segments=override)
            for f, _ in FEATURES:
                vals[name][f][pid] = np.nan if row is None else float(row[f])
        del session
        print(f"  {i:>2}/{len(ids)} {pid}", flush=True)

    # --- 元の値の照合 ---
    pts = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/points.csv", dtype={"participant_id": str})
    cells = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/cells.csv")
    problems = []
    for f, fja in FEATURES:
        ref = pts[(pts.task == TASK) & (pts.feature == f)].set_index("participant_id")
        mine = pd.Series(vals["base"][f])
        mine = mine[np.isfinite(mine)]
        only_mine = sorted(set(mine.index) - set(ref.index))
        only_ref = sorted(set(ref.index) - set(mine.index))
        common = sorted(set(mine.index) & set(ref.index))
        diff = (mine[common] - ref.loc[common, "x"]).abs()
        ydiff = (sa[common] - ref.loc[common, "y"]).abs().max()
        print(f"照合 {fja}: 計算 n={len(mine)}，points.csv n={len(ref)}，"
              f"差の最大 {diff.max():.3g}，SA の差の最大 {ydiff:.3g}")
        if only_mine or only_ref:
            problems.append(f"{fja}: 値のある ID が違う（計算だけ {only_mine}，points.csv だけ {only_ref}）")
        if len(diff) and diff.max() > 1e-9:
            bad = diff[diff > 1e-9]
            problems.append(f"{fja}: 値が違う ID {len(bad)} 件：" + ", ".join(
                f"{p}（計算 {mine[p]:.6g}，points.csv {ref.at[p, 'x']:.6g}）" for p in bad.index[:10]))
        if ydiff > 0:
            problems.append(f"{fja}: labels_min.csv の SA が points.csv の y と違う")
    if problems:
        print("\n元の値が points.csv と一致しない．感度の表は作らない．")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)

    # cells.csv の ρ と区間が，同じ点・元の種で再現されるか
    orig_ci = {}
    for f, fja in FEATURES:
        s = pd.Series(vals["base"][f]).dropna()
        x, y = s.to_numpy(float), sa[s.index].to_numpy(float)
        key = f"SA_{TASK}_{f}"
        lo, hi, _ = boot_ci(x, y, 10000, SEED_BOOT_ORIG + sum(ord(c) for c in key))
        c = cells[(cells.task == TASK) & (cells.feature == f)].iloc[0]
        ok = abs(spearman(x, y) - c.rho) < 1e-12 and abs(lo - c.ci_lo) < 1e-12 and abs(hi - c.ci_hi) < 1e-12
        orig_ci[f] = ok
        print(f"cells.csv の再現 {fja}: ρ {spearman(x, y):+.4f}（表 {c.rho:+.4f}），"
              f"区間 {lo:+.4f}〜{hi:+.4f}（表 {c.ci_lo:+.4f}〜{c.ci_hi:+.4f}）→ {'一致' if ok else '不一致'}")

    # --- 感度の表 ---
    rows = []
    base_rho = {}
    for k, grid in GRID.items():
        for v in grid:
            name = "base" if v == BASE[k] else f"{k}={v}"
            consts = {**BASE, k: v}
            for f, fja in FEATURES:
                s = pd.Series(vals[name][f])
                b = pd.Series(vals["base"][f])
                both = np.isfinite(s) & np.isfinite(b)
                n_changed = int((~np.isclose(s[both], b[both], rtol=0, atol=1e-12)).sum())
                lost = sorted(s.index[np.isfinite(b) & ~np.isfinite(s)])
                gained = sorted(s.index[np.isfinite(s) & ~np.isfinite(b)])
                s = s.dropna()
                x, y = s.to_numpy(float), sa[s.index].to_numpy(float)
                rho = spearman(x, y)
                lo, hi, n_ok = boot_ci(x, y, NBOOT, SEED)
                if name == "base":
                    base_rho[f] = rho
                rows.append({
                    "varied": k, "varied_ja": CONST_JA[k], "value_sec": v, "is_original": v == BASE[k],
                    "BID_MERGE_SEC": consts["BID_MERGE_SEC"], "GAZE_RESPONSE_SEC": consts["GAZE_RESPONSE_SEC"],
                    "GAZE_BASELINE_SEC": consts["GAZE_BASELINE_SEC"],
                    "feature": f, "feature_ja": fja, "n": len(x), "rho": rho, "ci_lo": lo, "ci_hi": hi,
                    "n_boot_finite": n_ok, "n_changed_vs_original": n_changed,
                    "n_lost": len(lost), "n_gained": len(gained),
                    "ids_lost": ";".join(lost), "ids_gained": ";".join(gained),
                })
    res = pd.DataFrame(rows)
    res["rho_minus_original"] = res.apply(lambda r: r.rho - base_rho[r.feature], axis=1)
    res["sign_flipped"] = np.sign(res["rho"]) != res["feature"].map(lambda f: np.sign(base_rho[f]))
    res.to_csv(OUT / "sensitivity.csv", index=False)

    flips = res[res.sign_flipped]
    lines = [
        "# 抽出の定数の感度（課題3：呼びかけ語の数・頭の振れ）",
        "",
        "`paper/round1_sensitivity.py` の出力．`src/ados_extract/windows.py` の定数を1つずつ動かし，"
        "ほかの2つは元の値に固定して，課題3の2特徴を59名について計算し直した．"
        "区間は子どもを復元抽出する百分位ブートストラップ（1万回，種 20261014）．",
        "",
        "## 照合",
        "",
        "- 元の値（3.0／3.0／2.0 秒）で計算した値は，`outputs2/exp2_control_speakerfree/points.csv` の課題3の2特徴と"
        "ID・値ともに一致した（呼びかけ語の数 n=%d，頭の振れ n=%d）．"
        % tuple(int(res[(res.varied == "BID_MERGE_SEC") & res.is_original & (res.feature == f)].n.iloc[0]) for f, _ in FEATURES),
        "- 同じ点で元の種（cells.csv を作った種）を使うと，cells.csv の ρ と 95%% 区間が%s．"
        % ("2特徴とも再現された" if all(orig_ci.values()) else "再現されなかった特徴がある"),
        "",
        "## 符号の反転",
        "",
        ("- 元の値と符号が逆になる設定は無かった．" if flips.empty else
         "- **符号が元と逆になった設定**：" + "，".join(
             f"{r.varied_ja} {r.value_sec:.1f} 秒の{r.feature_ja}（ρ {r.rho:+.3f}）" for r in flips.itertuples())),
        "",
        "## 表",
        "",
        "「値が変わった」は元の設定でも値のある子どものうち値が変わった人数，"
        "「外れた／入った」は元の設定と比べて値を失った／新たに値を持った子どもの ID．",
        "",
        "| 動かした定数 | 値（秒） | 特徴 | n | ρ | 95% 区間 | 元との差 | 値が変わった | 外れた | 入った |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res.itertuples():
        mark = "（元）" if r.is_original else ""
        lines.append(
            f"| {r.varied_ja} `{r.varied}` | {r.value_sec:.1f}{mark} | {r.feature_ja} | {r.n} | {r.rho:+.3f} | "
            f"{r.ci_lo:+.3f}〜{r.ci_hi:+.3f} | {r.rho_minus_original:+.3f} | {r.n_changed_vs_original} | "
            f"{r.ids_lost.replace(';', '，') or '—'} | {r.ids_gained.replace(';', '，') or '—'} |"
        )
    lines += [
        "",
        "## 読むときの注意",
        "",
        "- まとめる間隔は呼びかけの回数だけを変える．最初の呼びかけの始まりの時刻は変わらないので，頭の振れは変わらない．",
        "- 観察窓と基準区間は頭の振れだけを変える．呼びかけ語の数は変わらない．",
        "- 頭の振れの基準（同じ子の同じ課題の中で測った振れの中央値と標準偏差）も，同じ観察窓・基準区間で測り直している（windows.py の `_head_swing_z`）．",
        "",
    ]
    (OUT / "sensitivity.md").write_text("\n".join(lines), encoding="utf-8")
    print(res[["varied", "value_sec", "feature", "n", "rho", "ci_lo", "ci_hi", "n_changed_vs_original",
               "ids_lost", "ids_gained"]]
          .round(3).to_string(index=False))
    print(f"\n書き出し：{OUT / 'sensitivity.csv'}，{OUT / 'sensitivity.md'}")


if __name__ == "__main__":
    main()
