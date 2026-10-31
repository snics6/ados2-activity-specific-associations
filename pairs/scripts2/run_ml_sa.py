#!/usr/bin/env python
"""Can a model predict the SA score from the automatic features at all?

A supplement, not a claim: the manuscript argues from raw associations, and
nothing here is meant to overturn that.  The question is narrow -- pooling every
activity, do the three speaker-free measures carry enough signal that a fitted
model beats predicting the mean?

Three measures (silence fraction, attention-word rate, leaning-away rate) over
all ten activities.  The head turn after a bid is left out on purpose: it exists
for 23 of 59 children in the demonstration activity, so imputing it would be
imputing noise.

Everything is scored by leave-one-participant-out.  The median used for
imputation, the scaling and the ridge penalty are all fitted inside the fold.

    python -u scripts2/run_ml_sa.py
    python -u scripts2/run_ml_sa.py --n-perm 0   # skip the null
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ados_config  # noqa: E402

OUT = ados_config.OUTPUTS2 / "ml_sa"

TASKS = tuple(range(1, 11))
TASK_JA = {
    1: "構成課題",
    2: "ごっこあそび",
    3: "共同注意",
    4: "実演",
    5: "絵の説明",
    6: "本のストーリーの説明",
    7: "自由遊び",
    8: "誕生日パーティー",
    9: "おやつ",
    10: "会話と相互的伝達",
}
FEATURES = (
    ("dyad_silence_frac_all", "沈黙の割合", "dynamics"),
    ("txt_attention_bid_per_min", "呼びかけ語の数（1分あたり）", "windows"),
    ("ges_child_leaning_away_per_min", "子の体を引く", "windows"),
)
DURATION = "new_duration_sec"
# The single measure the baseline uses on its own: the strongest designated cell
# that is present for nearly everyone.
SINGLE = ("dyad_silence_frac_all", 7)
ALPHAS = np.logspace(-2, 4, 25)
SEED = 0


# The cells the manuscript designates, minus the head turn: four columns already
# known to carry signal, as the most favourable case a model could be given.
DESIGNATED = (
    ("txt_attention_bid_per_min", 3),
    ("ges_child_leaning_away_per_min", 4),
    ("dyad_silence_frac_all", 6),
    ("dyad_silence_frac_all", 7),
)


def build_matrix(*, with_duration: bool) -> tuple[pd.DataFrame, pd.Series]:
    lab = pd.read_csv(ados_config.OUTPUTS2 / "labels_min.csv")
    pids = lab["participant_id"].astype(str)
    win = pd.read_csv(ados_config.WINDOWS_CSV)
    dyn = pd.read_csv(ados_config.DYNAMICS_CSV)
    win["participant_id"] = win["participant_id"].astype(str)
    dyn["participant_id"] = dyn["participant_id"].astype(str)
    cols: dict[str, pd.Series] = {}
    for name, _ja, where in FEATURES:
        src = dyn if where == "dynamics" else win
        for t in TASKS:
            s = src[src["task_id"] == t].set_index("participant_id")[name]
            cols[f"{name}__task{t:02d}"] = s.reindex(pids).to_numpy()
    if with_duration:
        for t in TASKS:
            s = win[win["task_id"] == t].set_index("participant_id")[DURATION]
            cols[f"duration_sec__task{t:02d}"] = s.reindex(pids).to_numpy()
    x = pd.DataFrame(cols, index=pids.to_numpy())
    y = pd.Series(lab["SA"].to_numpy(), index=pids.to_numpy(), name="SA")
    return x, y


def fold_fit(xtr, ytr, xte, *, model: str, impute: bool, rng_seed: int):
    """Everything fitted here is fitted on the training rows only."""
    if impute:
        med = np.nanmedian(xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        flag_tr = np.isnan(xtr).astype(float)
        flag_te = np.isnan(xte).astype(float)
        xtr = np.where(np.isnan(xtr), med, xtr)
        xte = np.where(np.isnan(xte), med, xte)
        keep = flag_tr.std(axis=0) > 0
        xtr = np.hstack([xtr, flag_tr[:, keep]])
        xte = np.hstack([xte, flag_te[:, keep]])
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    xtr = (xtr - mu) / sd
    xte = (xte - mu) / sd
    if model == "ridge":
        est = RidgeCV(alphas=ALPHAS)
    elif model == "rf":
        est = RandomForestRegressor(n_estimators=500, random_state=rng_seed, n_jobs=-1)
    elif model == "mean":
        return float(ytr.mean())
    elif model == "single":
        est = LinearRegression()
    else:  # pragma: no cover
        raise ValueError(model)
    est.fit(xtr, ytr)
    return float(est.predict(xte)[0])


def loo(x: pd.DataFrame, y: pd.Series, *, model: str, impute: bool) -> np.ndarray:
    xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    pred = np.empty(len(yv))
    for i in range(len(yv)):
        m = np.ones(len(yv), dtype=bool)
        m[i] = False
        pred[i] = fold_fit(
            xv[m], yv[m], xv[~m], model=model, impute=impute, rng_seed=SEED + i
        )
    return pred


def score(y, pred) -> dict[str, float]:
    """R2 first: it is the one metric a useless model cannot fake.

    Spearman is reported but must not be read on its own.  Under leave-one-out
    the constant model predicts (sum(y) - y_i) / (n - 1), a strictly decreasing
    function of y_i, so a model with no signal is pushed towards a rank
    correlation of -1 rather than 0.
    """
    y = np.asarray(y, dtype=float)
    sse = float(np.sum((y - pred) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": float(1.0 - sse / sst),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(sse / len(y))),
        "spearman": float(stats.spearmanr(y, pred).statistic),
        "pearson": float(stats.pearsonr(y, pred).statistic),
        "n": int(len(y)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=100)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    preds: list[pd.DataFrame] = []
    metrics: dict[str, dict] = {}

    for fset, with_dur, keep in (
        ("3指標×10課題", False, None),
        ("3指標×10課題＋課題長", True, None),
        ("指定セル4列", False, DESIGNATED),
    ):
        x_all, y_all = build_matrix(with_duration=with_dur)
        if keep is not None:
            x_all = x_all[[f"{nm}__task{t:02d}" for nm, t in keep]]
        for imp_name, impute in (
            ("中央値補完＋欠損フラグ", True),
            ("欠損のない人だけ", False),
        ):
            if impute:
                x, y = x_all, y_all
            else:
                ok = x_all.notna().all(axis=1)
                x, y = x_all[ok], y_all[ok]
            for model in ("ridge", "rf", "mean", "single"):
                if model == "single":
                    col = f"{SINGLE[0]}__task{SINGLE[1]:02d}"
                    xm = build_matrix(with_duration=False)[0][[col]].loc[x.index]
                else:
                    xm = x
                pred = loo(xm, y, model=model, impute=impute)
                s = score(y.to_numpy(dtype=float), pred)
                key = f"{fset}|{imp_name}|{model}"
                metrics[key] = s
                rows.append(
                    {"feature_set": fset, "imputation": imp_name, "model": model, **s}
                )
                preds.append(
                    pd.DataFrame(
                        {
                            "participant_id": x.index,
                            "y_true": y.to_numpy(),
                            "y_pred": pred,
                            "model": model,
                            "feature_set": fset,
                            "imputation": imp_name,
                        }
                    )
                )
                print(
                    f"{key:52s} R2={s['r2']:+.3f} MAE={s['mae']:.2f} "
                    f"rho={s['spearman']:+.3f} n={s['n']}"
                )

    # What a model of this shape scores when the scores are attached to the wrong
    # children.  Run for the wide set, for the four designated cells and for the
    # single measure, because those are the three claims worth testing.
    null: dict[str, dict] = {}
    x_wide, y_all = build_matrix(with_duration=False)
    single_col = f"{SINGLE[0]}__task{SINGLE[1]:02d}"
    null_targets = (
        ("3指標×10課題|中央値補完＋欠損フラグ|ridge", x_wide, "ridge"),
        (
            "指定セル4列|中央値補完＋欠損フラグ|ridge",
            x_wide[[f"{nm}__task{t:02d}" for nm, t in DESIGNATED]],
            "ridge",
        ),
        ("3指標×10課題|中央値補完＋欠損フラグ|single", x_wide[[single_col]], "single"),
    )
    if args.n_perm > 0:
        for key, xn, model in null_targets:
            rng = np.random.default_rng(SEED)
            vals = []
            for k in range(args.n_perm):
                yp = pd.Series(rng.permutation(y_all.to_numpy()), index=y_all.index)
                vals.append(
                    score(yp.to_numpy(float), loo(xn, yp, model=model, impute=True))[
                        "r2"
                    ]
                )
            vals = np.array(vals)
            obs = metrics[key]["r2"]
            null[key] = {
                "statistic": "out-of-sample R2",
                "n_perm": int(args.n_perm),
                "observed_r2": obs,
                "null_mean": float(vals.mean()),
                "null_sd": float(vals.std()),
                "null_q95": float(np.quantile(vals, 0.95)),
                "null_max": float(vals.max()),
                "p_one_sided": float((np.sum(vals >= obs) + 1) / (len(vals) + 1)),
            }
            print(f"置換 {key}: {json.dumps(null[key], ensure_ascii=False)}")

    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    pd.concat(preds).to_csv(OUT / "preds.csv", index=False)
    (OUT / "metrics.json").write_text(
        json.dumps({"runs": metrics, "null": null}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (OUT / "design.json").write_text(
        json.dumps(
            {
                "question": "予測できるかどうかだけを見る補足。本文の主張は変えない。",
                "target": "SA (outputs2/labels_min.csv)",
                "cohort_n": 59,
                "features": [
                    {"name": n, "ja": ja, "source": w, "tasks": list(TASKS)}
                    for n, ja, w in FEATURES
                ],
                "excluded_feature": {
                    "name": "ges_child_head_turn_z",
                    "why": "23/59 in the demonstration activity; imputing it imputes noise",
                },
                "shape": "wide, one row per participant (not long)",
                "duration_included": "both, reported separately",
                "cv": "leave-one-participant-out, n=59",
                "inner_selection": "RidgeCV over 25 alphas 1e-2..1e4, efficient LOO inside the training fold",
                "preprocessing": "median imputation and standardisation fitted on the training rows only; a 0/1 flag column is added for each column that is missing somewhere in the training rows",
                "models": ["ridge", "random forest (500 trees)"],
                "baselines": [
                    "training-fold mean",
                    f"{SINGLE[0]} task {SINGLE[1]} alone",
                    "permuted target",
                ],
                "seed": SEED,
                "n_perm": args.n_perm,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print("\n書き出し:", OUT)


if __name__ == "__main__":
    main()
