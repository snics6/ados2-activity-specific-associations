#!/usr/bin/env python3
"""3特徴×10課題＝30組の SA 得点との相関（本文 4.4 と補足表 S7 の値）．

頭の振れを除く3特徴（沈黙の割合，呼びかけ語の数，上体ごと動く大きな動作）を，モジュール2の10課題すべてで
SA 得点と相関させる．各組は両側の並べ替え検定（SA の順位を1万回入れ替える）で p を求め，30組を1つの族として
Benjamini–Hochberg 法で補正する．相関の絶対値の大きい順に並べ，指定した組かどうかを付ける．

SA 得点は 得点の訂正（score_overrides）を反映した outputs2/labels_min.csv を使う．並べ替えの手順は paper/pooled_vs_activity.py と同じ．

    python paper/cells30_all_activities.py

入力：outputs2/feature_distributions_speakerfree/値_長形式.csv，outputs2/labels_min.csv，paper/numbers.json
出力：results/cells30/cells.csv，results/cells30/summary.json，results/cells30/結果.md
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
OUT = C.RESULTS / "cells30"
SEED = 20261013
N_PERM = 10000

FEATURES = {
    "dyad_silence_frac_all": "沈黙の割合",
    "txt_attention_bid_per_min": "呼びかけ語の数",
    "ges_child_leaning_away_per_min": "上体ごと動く大きな動作",
}
TASK_JA = {1: "構成課題", 2: "ごっこあそび", 3: "共同注意", 4: "実演", 5: "絵の説明",
           6: "本のストーリーの説明", 7: "自由遊び", 8: "誕生日", 9: "おやつ", 10: "ルーティン"}


def load():
    long = pd.read_csv(C.OUTPUTS2 / "feature_distributions_speakerfree/値_長形式.csv",
                       dtype={"participant_id": str})
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    sa = lab.set_index("participant_id")["SA"].astype(float)
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    designated = {(c["feature"], int(c["task"])) for c in num["primary"]}
    return long, sa, designated


def perm_p_two(x, y, rng) -> float:
    """両側の並べ替え検定．順位は固定し，SA の順位だけを入れ替える．"""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    obs = abs(np.corrcoef(rx, ry)[0, 1])
    null = np.array([abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) for _ in range(N_PERM)])
    return float((1 + np.sum(null >= obs - 1e-12)) / (N_PERM + 1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    long, sa, designated = load()
    rng = np.random.default_rng(SEED)
    rows = []
    for feature, ja in FEATURES.items():
        for task in range(1, 11):
            d = long[(long["feature"] == feature) & (long["task"] == task)].dropna(subset=["value"])
            j = d.set_index("participant_id")[["value"]].join(sa, how="inner").dropna()
            x, y = j["value"].to_numpy(), j["SA"].to_numpy()
            rows.append({"feature": feature, "feature_ja": ja, "task": task, "task_ja": TASK_JA[task],
                         "designated": (feature, task) in designated, "n": len(j),
                         "rho": float(stats.spearmanr(x, y).statistic),
                         "p_two": perm_p_two(x, y, rng)})
    cells = pd.DataFrame(rows)
    cells["q_bh30"] = stats.false_discovery_control(cells["p_two"].to_numpy(), method="bh")
    cells["abs_rho"] = cells["rho"].abs()
    cells = cells.sort_values("abs_rho", ascending=False).reset_index(drop=True)
    cells.insert(0, "rank", np.arange(1, len(cells) + 1))
    cells.to_csv(OUT / "cells.csv", index=False)

    top = cells.head(6)
    summary = {
        "n_cells": int(len(cells)),
        "designated_ranks": cells.loc[cells["designated"], "rank"].tolist(),
        "top6": top[["rank", "feature_ja", "task_ja", "designated", "n", "rho"]].round(4).to_dict("records"),
        "min_q_bh30": round(float(cells["q_bh30"].min()), 4),
        "n_q_below_005": int((cells["q_bh30"] < 0.05).sum()),
        "seed": SEED, "n_perm": N_PERM,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# 3特徴×10課題＝30組の SA 得点との相関", "",
             "`paper/cells30_all_activities.py` が出力した．並べ替え1万回（両側），30組で BH 補正．", "",
             "| 順位 | 特徴 | 課題 | 指定した組 | n | ρ | p（両側） | q（30組） |", "|---|---|---|---|---|---|---|---|"]
    for r in cells.itertuples():
        lines.append(f"| {r.rank} | {r.feature_ja} | {r.task_ja} | {'はい' if r.designated else ''} | {r.n} | "
                     f"{r.rho:+.3f} | {r.p_two:.4f} | {r.q_bh30:.3f} |")
    lines += ["", f"指定した組の順位：{summary['designated_ranks']}．q の最小値 {summary['min_q_bh30']}，"
              f"0.05 未満は {summary['n_q_below_005']} 組．"]
    (OUT / "結果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-1:]))
    print(top[["rank", "feature_ja", "task_ja", "designated", "n", "rho", "q_bh30"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
