#!/usr/bin/env python
"""OLS and ridge on the five designated cells, with the weights they end up at.

scripts2/run_ols_sa.py reports the fit; scripts2/run_ml_sa.py reports the
prediction.  Neither shows what the two estimators do to the weights, which is
the whole difference between them: ridge pays a little bias to shrink the
weights, and the question is whether that buys anything at n = 59.

For each estimator, two passes:

  fitted     one model on all 59 children, scored on the same 59
  leave-one-out   59 models, each scored on the child it did not see

and for each pass, the squared error and the weights.  The held-out pass has 59
sets of weights, so those are averaged per variable, with the spread across
folds as the measure of how stable the fit is.

Weights are in standardised units throughout, so the five are comparable with
one another and OLS is comparable with ridge.

    python -u scripts2/run_weights_sa.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ados_config  # noqa: E402

OUT = ados_config.OUTPUTS2 / "weights_sa"

TASK_JA = {3: "共同注意", 4: "実演", 6: "本のストーリーの説明", 7: "自由遊び"}
FEATURE_JA = {
    "txt_attention_bid_per_min": "呼びかけ語の数",
    "ges_child_head_turn_z": "呼びかけ直後の頭の振れ",
    "ges_child_leaning_away_per_min": "子の体を引く",
    "dyad_silence_frac_all": "沈黙の割合",
}
WHERE = {
    "dyad_silence_frac_all": "dynamics",
    "txt_attention_bid_per_min": "windows",
    "ges_child_head_turn_z": "windows",
    "ges_child_leaning_away_per_min": "windows",
}
# The design's five cells, in the order the manuscript lists them.
CELLS = (
    ("txt_attention_bid_per_min", 3),
    ("ges_child_head_turn_z", 3),
    ("ges_child_leaning_away_per_min", 4),
    ("dyad_silence_frac_all", 6),
    ("dyad_silence_frac_all", 7),
)
ALPHAS = np.logspace(-2, 4, 25)


def build() -> tuple[pd.DataFrame, pd.Series]:
    lab = pd.read_csv(ados_config.OUTPUTS2 / "labels_min.csv")
    pids = lab["participant_id"].astype(str)
    src = {
        "windows": pd.read_csv(ados_config.WINDOWS_CSV),
        "dynamics": pd.read_csv(ados_config.DYNAMICS_CSV),
    }
    for d in src.values():
        d["participant_id"] = d["participant_id"].astype(str)
    cols = {}
    for name, task in CELLS:
        d = src[WHERE[name]]
        s = d[d["task_id"] == task].set_index("participant_id")[name]
        cols[f"{FEATURE_JA[name]}×{TASK_JA[task]}"] = s.reindex(pids).to_numpy()
    x = pd.DataFrame(cols, index=pids.to_numpy())
    y = pd.Series(lab["SA"].to_numpy(dtype=float), index=pids.to_numpy(), name="SA")
    return x, y


def prepare(xtr: np.ndarray, xte: np.ndarray, *, impute: bool):
    """Fill and scale using the training rows only; return both, plus the scale."""
    if impute:
        med = np.nanmedian(xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        xtr = np.where(np.isnan(xtr), med, xtr)
        xte = np.where(np.isnan(xte), med, xte)
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (xtr - mu) / sd, (xte - mu) / sd


def fit(xs: np.ndarray, y: np.ndarray, *, method: str):
    """Weights in standardised units, the intercept, and ridge's chosen alpha."""
    if method == "ols":
        xd = np.hstack([np.ones((len(y), 1)), xs])
        beta, *_ = np.linalg.lstsq(xd, y, rcond=None)
        return beta[1:], float(beta[0]), float("nan")
    est = RidgeCV(alphas=ALPHAS)
    est.fit(xs, y)
    return est.coef_.copy(), float(est.intercept_), float(est.alpha_)


def run(x: pd.DataFrame, y: pd.Series, *, method: str, impute: bool):
    if not impute:
        ok = x.notna().all(axis=1)
        x, y = x[ok], y[ok]
    raw = x.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    n = len(yv)

    # --- fitted: one model on everyone, scored on everyone ---
    xs, _ = prepare(raw, raw, impute=impute)
    w_fit, b_fit, a_fit = fit(xs, yv, method=method)
    pred_fit = xs @ w_fit + b_fit

    # --- leave one out: n models, each scored on the child it did not see ---
    pred_loo = np.empty(n)
    w_loo = np.empty((n, raw.shape[1]))
    a_loo = np.empty(n)
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        xtr, xte = prepare(raw[m], raw[i : i + 1], impute=impute)
        w, b, a = fit(xtr, yv[m], method=method)
        w_loo[i] = w
        a_loo[i] = a
        pred_loo[i] = float(xte[0] @ w + b)

    def errs(pred):
        e = yv - pred
        sst = float(((yv - yv.mean()) ** 2).sum())
        return {
            "二乗誤差の合計": round(float(e @ e), 2),
            "平均二乗誤差": round(float(e @ e / n), 3),
            "二乗平均平方根誤差": round(float(np.sqrt(e @ e / n)), 3),
            "平均絶対誤差": round(float(np.mean(np.abs(e))), 3),
            "決定係数": round(1.0 - float(e @ e) / sst, 4),
            "ρ": round(float(stats.spearmanr(yv, pred).statistic), 4),
            "ρのp": round(float(stats.spearmanr(yv, pred).pvalue), 5),
            "r": round(float(stats.pearsonr(yv, pred).statistic), 4),
        }

    base = (yv.sum() - yv) / (n - 1)  # what "return the mean" costs, held out
    summary = {
        "手法": {"ols": "重回帰", "ridge": "Ridge"}[method],
        "欠損の扱い": "中央値補完" if impute else "欠損のない人だけ",
        "n": n,
        "変数の数": raw.shape[1],
        "当てはめ": errs(pred_fit),
        "1人抜き": errs(pred_loo),
        "平均を返すだけ(1人抜き)": errs(base),
        "重みの平均_当てはめ": round(float(w_fit.mean()), 4),
        "重みの絶対値の平均_当てはめ": round(float(np.abs(w_fit).mean()), 4),
        "重みの平均_1人抜き": round(float(w_loo.mean()), 4),
        "重みの絶対値の平均_1人抜き": round(float(np.abs(w_loo).mean()), 4),
        "切片_当てはめ": round(b_fit, 4),
        "alpha_当てはめ": None if np.isnan(a_fit) else round(a_fit, 4),
        "alpha_1人抜きの中央値": None
        if np.isnan(a_loo).all()
        else round(float(np.median(a_loo)), 4),
    }
    weights = pd.DataFrame(
        {
            "変数": list(x.columns),
            "重み_当てはめ": np.round(w_fit, 4),
            "重み_1人抜きの平均": np.round(w_loo.mean(axis=0), 4),
            "重み_1人抜きの標準偏差": np.round(w_loo.std(axis=0, ddof=1), 4),
            "重み_1人抜きの最小": np.round(w_loo.min(axis=0), 4),
            "重み_1人抜きの最大": np.round(w_loo.max(axis=0), 4),
            "符号が59回とも同じ": [
                bool(np.all(np.sign(w_loo[:, j]) == np.sign(w_fit[j])))
                for j in range(raw.shape[1])
            ],
        }
    )
    return summary, weights


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, y = build()
    rows, tables = [], {}
    for method in ("ols", "ridge"):
        for impute in (True, False):
            s, w = run(x, y, method=method, impute=impute)
            key = f"{s['手法']}|{s['欠損の扱い']}"
            rows.append(s)
            tables[key] = w
            w.to_csv(
                OUT / f"weights_{method}_{'impute' if impute else 'complete'}.csv",
                index=False,
            )
            print(
                f"{key:22s} n={s['n']:3d}  "
                f"当てはめ MSE={s['当てはめ']['平均二乗誤差']:7.3f}  "
                f"1人抜き MSE={s['1人抜き']['平均二乗誤差']:8.3f}  "
                f"当てはめρ={s['当てはめ']['ρ']:+.3f} 1人抜きρ={s['1人抜き']['ρ']:+.3f}  "
                f"重みの絶対値の平均 当てはめ={s['重みの絶対値の平均_当てはめ']:.3f} "
                f"1人抜き={s['重みの絶対値の平均_1人抜き']:.3f}"
                + (
                    f"  alpha={s['alpha_当てはめ']}"
                    if s["alpha_当てはめ"] is not None
                    else ""
                )
            )
    flat = pd.json_normalize(rows, sep="_")
    flat.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for k, t in tables.items():
        print(f"\n=== {k} の重み ===")
        print(t.to_string(index=False))
    print("\n書き出し:", OUT)


if __name__ == "__main__":
    main()
