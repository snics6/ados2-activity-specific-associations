#!/usr/bin/env python3
"""追加解析2：データを見て組を選んだ場合と，手引きから決めた5組との比較．

1人抜き交差検証の各回で，学習用の58名だけを使って 4特徴×10課題＝40組から
SA 得点との |ρ| が大きい5組を選び（相関の正負も学習用データで決める），
評価用の1名の SA 得点を予測する．予測は3通り：

    合成得点  各組の値を学習用データの中での百分位に直し，正負をかけて平均する（重みを推定しない）
    重回帰    学習用データの中央値で欠測を埋め，最小二乗で当てはめる
    Ridge     中央値で埋めたうえで標準化し，罰則の強さを学習用データの中で25通りから選ぶ

比べる相手：
    手引き    手引きから決めた5組を，同じ手順にかける
    外で選択  40組からの選択を全59名で一度だけ行い，その5組を同じ手順にかける
              （選択を交差検証の外で行った場合．上との差が，外で選ぶと成績がどれだけ良く見えるか）

既存の解析（scripts2/ の run_ols_sa.py，run_weights_sa.py，run_composite_sa.py）と同じ欠測の埋め方・
標準化・罰則の候補を使う．手引きの5組の重回帰と Ridge は既存の値（ρ = +0.410，平均絶対誤差 2.76／2.70）を再現する．

    python paper/selection_nested_cv.py

入力：outputs2/feature_distributions_speakerfree/値_長形式.csv，outputs2/labels_min.csv，paper/numbers.json
出力：results/selection/metrics.csv，selection_frequency.csv，summary.json，結果.md
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
OUT = C.RESULTS / "selection"
K = 5
ALPHAS = np.logspace(-2, 4, 25)
FEATURE_JA = {
    "dyad_silence_frac_all": "沈黙の割合",
    "txt_attention_bid_per_min": "呼びかけ語の数",
    "ges_child_leaning_away_per_min": "上体ごと動く大きな動作",
    "ges_child_head_turn_z": "呼びかけ直後の頭の振れ",
}
TASK_JA = {1: "構成課題", 2: "ごっこあそび", 3: "共同注意", 4: "実演", 5: "絵の説明",
           6: "本のストーリーの説明", 7: "自由遊び", 8: "誕生日", 9: "おやつ", 10: "ルーティン"}


def load():
    long = pd.read_csv(C.OUTPUTS2 / "feature_distributions_speakerfree/値_長形式.csv",
                       dtype={"participant_id": str})
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    pids = lab["participant_id"].tolist()
    x = long.pivot_table(index="participant_id", columns=["feature", "task"], values="value", aggfunc="first")
    x = x.reindex(pids)
    cells = [c for c in x.columns]
    y = lab.set_index("participant_id")["SA"].astype(float).reindex(pids).to_numpy()
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    protocol = [((c["feature"], int(c["task"])), int(c["sign"])) for c in num["primary"]]
    return x.to_numpy(dtype=float), y, cells, protocol


def select(x, y, k):
    """|ρ| の大きい k 組と，その相関の正負．値のある子どもだけで相関をとる．"""
    rhos = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        m = ~np.isnan(x[:, j])
        if m.sum() >= 3:
            rhos[j] = stats.spearmanr(x[m, j], y[m]).statistic
    order = np.argsort(-np.nan_to_num(np.abs(rhos), nan=-1.0))[:k]
    return order, np.sign(rhos[order])


def pct_against(train_col, v):
    """評価用の値 v の，学習用の値の中での百分位（同順位は中央に置く）．"""
    t = train_col[~np.isnan(train_col)]
    if np.isnan(v) or len(t) == 0:
        return np.nan
    return (np.sum(t < v) + 0.5 * np.sum(t == v) + 0.5) / (len(t) + 1)


def impute(xtr, xte):
    med = np.nanmedian(xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    return np.where(np.isnan(xtr), med, xtr), np.where(np.isnan(xte), med, xte)


def predict_one(xtr, ytr, xte, signs):
    """評価用の1名に対する3通りの予測．"""
    comp = [s * (pct_against(xtr[:, j], xte[j]) - 0.5) for j, s in enumerate(signs)]
    comp = [c for c in comp if not np.isnan(c)]
    p_comp = float(np.mean(comp)) if comp else np.nan

    a, b = impute(xtr, xte[None, :])
    xd = np.hstack([np.ones((len(ytr), 1)), a])
    beta, *_ = np.linalg.lstsq(xd, ytr, rcond=None)
    p_ols = float(np.r_[1.0, b[0]] @ beta)

    mu, sd = a.mean(axis=0), a.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    est = RidgeCV(alphas=ALPHAS).fit((a - mu) / sd, ytr)
    p_ridge = float(est.predict((b - mu) / sd)[0])
    return p_comp, p_ols, p_ridge


def run(x, y, how, fixed=None):
    """1人抜き交差検証．how は 'nested'（各回で選ぶ）か 'fixed'（与えた組を使う）．"""
    n = len(y)
    preds = np.full((n, 3), np.nan)
    base = np.empty(n)
    chosen = Counter()
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        if how == "nested":
            idx, signs = select(x[m], y[m], K)
            chosen.update(idx.tolist())
        else:
            idx, signs = fixed
        preds[i] = predict_one(x[m][:, idx], y[m], x[i, idx], signs)
        base[i] = y[m].mean()
    return preds, base, chosen


def scores(pred, y, base, *, on_sa_scale: bool):
    """合成得点は百分位の尺度なので，SA 得点との誤差は出さない．"""
    ok = ~np.isnan(pred)
    rho = float(stats.spearmanr(pred[ok], y[ok]).statistic)
    mae = float(np.mean(np.abs(y[ok] - pred[ok]))) if on_sa_scale else np.nan
    return {"n": int(ok.sum()), "rho": rho, "mae": mae,
            "mae_mean_baseline": float(np.mean(np.abs(y[ok] - base[ok])))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, cells, protocol = load()
    col = {c: j for j, c in enumerate(cells)}
    p_idx = np.array([col[c] for c, _s in protocol])
    p_sign = np.array([s for _c, s in protocol], dtype=float)

    runs = {}
    runs["手引きの5組"] = run(x, y, "fixed", (p_idx, p_sign))
    runs["データで選ぶ（交差検証の中で選択）"] = run(x, y, "nested")
    full_idx, full_sign = select(x, y, K)
    runs["データで選ぶ（全59名で選択）"] = run(x, y, "fixed", (full_idx, full_sign))

    rows = []
    for name, (preds, base, _ch) in runs.items():
        for k, model in enumerate(("合成得点", "重回帰", "Ridge")):
            rows.append({"selection": name, "model": model,
                         **scores(preds[:, k], y, base, on_sa_scale=model != "合成得点")})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False)

    def name_of(j):
        f, t = cells[j]
        return f"{FEATURE_JA[f]}×{TASK_JA[t]}"

    protocol_set = set(p_idx.tolist())
    chosen = runs["データで選ぶ（交差検証の中で選択）"][2]
    freq = pd.DataFrame([{"cell": name_of(j), "feature": cells[j][0], "task": cells[j][1],
                          "times_selected": c, "in_protocol": j in protocol_set}
                         for j, c in chosen.most_common()])
    freq.to_csv(OUT / "selection_frequency.csv", index=False)
    full = [{"cell": name_of(j), "sign": int(s), "in_protocol": int(j) in protocol_set}
            for j, s in zip(full_idx, full_sign)]

    summary = {"k": K, "n_candidates": len(cells), "alphas": "logspace(-2, 4, 25)",
               "metrics": metrics.round(4).to_dict(orient="records"),
               "selected_on_all_59": full,
               "selection_frequency_nested": freq.to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# 追加解析2：データを見て組を選んだ場合との比較", "",
          "`paper/selection_nested_cv.py` が出力した．1人抜き交差検証（59回）．候補は4特徴×10課題＝"
          f"{len(cells)}組，選ぶのは{K}組．", "",
          "## 予測の成績", "",
          "| 組の決め方 | 予測 | n | ρ（予測と SA 得点） | 平均絶対誤差 | 標本平均を返すだけ |", "|---|---|---|---|---|---|"]
    for r in rows:
        mae = "—" if np.isnan(r["mae"]) else f"{r['mae']:.2f}"
        md.append(f"| {r['selection']} | {r['model']} | {r['n']} | {r['rho']:+.3f} | {mae} | {r['mae_mean_baseline']:.2f} |")
    md += ["", "## 全59名で選んだ5組", ""]
    md += [f"- {f['cell']}（正負 {f['sign']:+d}）{'：手引きの組' if f['in_protocol'] else ''}" for f in full]
    md += ["", "## 交差検証の中で選ばれた回数（59回中）", "", "| 組 | 回数 | 手引きの組か |", "|---|---|---|"]
    md += [f"| {r['cell']} | {r['times_selected']} | {'はい' if r['in_protocol'] else ''} |" for r in freq.to_dict(orient="records")]
    (OUT / "結果.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
