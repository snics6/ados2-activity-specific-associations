#!/usr/bin/env python3
"""追加解析1：同じ特徴を検査全体でまとめた値と SA 得点の相関．

指定した組（課題の区間で測った値）と，同じ特徴を課題を分けずにまとめた値とで，
SA 得点との順位相関を比べる．まとめ方は次のとおり．

    沈黙の割合・呼びかけ語の数（1分あたり）・上体ごと動く大きな動作（1分あたり）
        課題ごとの値を課題の長さで重みづけて平均する．割合や1分あたりの量では，
        これはまとめた区間全体を1つの区間として測った値と同じになる．
    呼びかけ直後の頭の振れ
        課題ごとに「その課題の最初の呼びかけの後」で測る量なので，値がある課題の平均．

まとめる範囲は2通り：10課題すべて（主）と，分析している4課題だけ（補助）．

    python paper/pooled_vs_activity.py

入力：outputs2/feature_distributions_speakerfree/値_長形式.csv（4特徴×10課題），
      outputs2/task_durations.csv，outputs2/labels_min.csv，paper/numbers.json（指定した組）
出力：results/pooled/cells.csv，results/pooled/summary.json，results/pooled/結果.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
OUT = C.RESULTS / "pooled"
SEED = 20261006
N_PERM = 10000
N_BOOT = 10000

FEATURES = {
    "dyad_silence_frac_all": ("沈黙の割合", "weighted"),
    "txt_attention_bid_per_min": ("呼びかけ語の数", "weighted"),
    "ges_child_leaning_away_per_min": ("上体ごと動く大きな動作", "weighted"),
    "ges_child_head_turn_z": ("呼びかけ直後の頭の振れ", "mean"),
}
TASK_JA = {1: "構成課題", 2: "ごっこあそび", 3: "共同注意", 4: "実演", 5: "絵の説明",
           6: "本のストーリーの説明", 7: "自由遊び", 8: "誕生日", 9: "おやつ", 10: "ルーティン"}
SCOPES = {"10課題": tuple(range(1, 11)), "4課題": (3, 4, 6, 7)}


def load():
    long = pd.read_csv(C.OUTPUTS2 / "feature_distributions_speakerfree/値_長形式.csv",
                       dtype={"participant_id": str})
    dur = (pd.read_csv(C.OUTPUTS2 / "task_durations.csv", dtype={"participant_id": str})
           .groupby(["participant_id", "task_id"])["duration_sec"].sum())
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    sa = lab.set_index("participant_id")["SA"].astype(float)
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    designated = [(c["feature"], int(c["task"])) for c in num["primary"]]
    long = long.join(dur.rename("duration_sec"), on=["participant_id", "task"])
    return long, sa, designated


def pooled_values(long: pd.DataFrame, feature: str, tasks, how: str) -> pd.DataFrame:
    d = long[(long["feature"] == feature) & long["task"].isin(tasks)].dropna(subset=["value"])
    if how == "weighted":
        d = d.dropna(subset=["duration_sec"])
        g = d.assign(w=d["value"] * d["duration_sec"]).groupby("participant_id")
        val = g["w"].sum() / g["duration_sec"].sum()
    else:
        g = d.groupby("participant_id")
        val = g["value"].mean()
    return pd.DataFrame({"value": val, "n_tasks": g.size()})


def activity_values(long: pd.DataFrame, feature: str, task: int) -> pd.Series:
    d = long[(long["feature"] == feature) & (long["task"] == task)].dropna(subset=["value"])
    return d.set_index("participant_id")["value"]


def spearman(x, y):
    return float(stats.spearmanr(x, y).statistic)


def perm_p_two(x, y, rng) -> float:
    """両側の並べ替え検定．順位は固定し，SA の順位だけを入れ替える．"""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    obs = abs(np.corrcoef(rx, ry)[0, 1])
    null = np.array([abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) for _ in range(N_PERM)])
    return float((1 + np.sum(null >= obs - 1e-12)) / (N_PERM + 1))


def boot_ci(x, y, rng):
    n = len(x)
    reps = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 3 or len(np.unique(x[i])) < 3:
            continue
        reps.append(spearman(x[i], y[i]))
    return np.percentile(reps, [2.5, 97.5])


def boot_diff(a, b, y, rng):
    """同じ子どもで |ρ(a,y)| − |ρ(b,y)| をブートストラップする．"""
    n = len(y)
    reps = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if min(len(np.unique(a[i])), len(np.unique(b[i])), len(np.unique(y[i]))) < 3:
            continue
        reps.append(abs(spearman(a[i], y[i])) - abs(spearman(b[i], y[i])))
    return np.percentile(reps, [2.5, 97.5])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    long, sa, designated = load()
    rng = np.random.default_rng(SEED)
    rows, comps = [], []

    for feature, (ja, how) in FEATURES.items():
        for scope, tasks in SCOPES.items():
            pv = pooled_values(long, feature, tasks, how)
            j = pv.join(sa, how="inner").dropna()
            x, y = j["value"].to_numpy(), j["SA"].to_numpy()
            lo, hi = boot_ci(x, y, rng)
            rows.append({
                "feature": feature, "feature_ja": ja, "scope": scope, "aggregation": how,
                "n": len(j), "n_tasks_median": float(j["n_tasks"].median()),
                "n_tasks_min": int(j["n_tasks"].min()),
                "rho": spearman(x, y), "ci_lo": lo, "ci_hi": hi, "p_two": perm_p_two(x, y, rng),
            })
            for f, t in designated:
                if f != feature:
                    continue
                av = activity_values(long, feature, t)
                k = pd.concat([av.rename("act"), pv["value"].rename("pool"), sa], axis=1, join="inner").dropna()
                a, b, yy = k["act"].to_numpy(), k["pool"].to_numpy(), k["SA"].to_numpy()
                dlo, dhi = boot_diff(a, b, yy, rng)
                comps.append({
                    "feature": feature, "feature_ja": ja, "scope": scope,
                    "designated_task": t, "designated_task_ja": TASK_JA[t], "n_both": len(k),
                    "rho_designated": spearman(a, yy), "rho_pooled": spearman(b, yy),
                    "abs_diff": abs(spearman(a, yy)) - abs(spearman(b, yy)), "diff_ci_lo": dlo, "diff_ci_hi": dhi,
                })

    cells = pd.DataFrame(rows)
    comp = pd.DataFrame(comps)
    cells.to_csv(OUT / "cells.csv", index=False)
    comp.to_csv(OUT / "designated_vs_pooled.csv", index=False)
    summary = {
        "seed": SEED, "n_perm": N_PERM, "n_boot": N_BOOT,
        "note_duration": "重みは outputs2/task_durations.csv の課題の長さ．沈黙の割合の分母（特徴の計算に使った長さ）とは "
                         "570組中3組で最大30秒ずれる．呼びかけ語の数と上体の動きの分母とは一致する",
        "cells": cells.round(4).to_dict(orient="records"),
        "designated_vs_pooled": comp.round(4).to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# 追加解析1：検査全体でまとめた特徴と SA 得点の相関", "",
          "`paper/pooled_vs_activity.py` が出力した．数値は `cells.csv` と `designated_vs_pooled.csv` にある．", "",
          "## まとめた値と SA 得点の相関（両側の並べ替え検定，95% 区間はブートストラップ）", "",
          "| 特徴 | 範囲 | n | 課題数の中央値（最小） | ρ | 95% 区間 | p（両側） |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['feature_ja']} | {r['scope']} | {r['n']} | {r['n_tasks_median']:.0f}（{r['n_tasks_min']}） | "
                  f"{r['rho']:+.3f} | {r['ci_lo']:+.3f}〜{r['ci_hi']:+.3f} | {r['p_two']:.4f} |")
    md += ["", "## 指定した組との比較（同じ子どもで |ρ指定| − |ρまとめ|，95% 区間はブートストラップ）", "",
           "| 特徴 | 指定した課題 | 範囲 | n | ρ指定 | ρまとめ | 差 | 差の 95% 区間 |", "|---|---|---|---|---|---|---|---|"]
    for c in comps:
        md.append(f"| {c['feature_ja']} | {c['designated_task_ja']} | {c['scope']} | {c['n_both']} | "
                  f"{c['rho_designated']:+.3f} | {c['rho_pooled']:+.3f} | {c['abs_diff']:+.3f} | "
                  f"{c['diff_ci_lo']:+.3f}〜{c['diff_ci_hi']:+.3f} |")
    md += ["", summary["note_duration"] + "．"]
    (OUT / "結果.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
