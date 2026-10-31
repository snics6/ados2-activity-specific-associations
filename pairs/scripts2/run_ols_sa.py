#!/usr/bin/env python
"""Ordinary least squares from the automatic measures onto the SA score.

The companion to scripts2/run_ml_sa.py, which asked whether a fitted model can
predict a held-out child.  This one asks the other question a reader has: fitted
on all 59 children, what do the coefficients look like, and how much variance
does the fit account for?

Both numbers are reported for every model, because they answer different
questions and, at this sample size, they disagree sharply: the in-sample R^2
rises with every column added, while the leave-one-out R^2 falls.

Statistics are computed directly rather than through statsmodels, which is not
a dependency of this project.

    python -u scripts2/run_ols_sa.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ados_config  # noqa: E402

OUT = ados_config.OUTPUTS2 / "ols_sa"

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
    ("txt_attention_bid_per_min", "呼びかけ語の数", "windows"),
    ("ges_child_leaning_away_per_min", "子の体を引く", "windows"),
)
# Built alongside the others so the five-cell model can reach it, but kept out
# of the 30-column set, where it would cost 22 of the 59 children.
EXTRA = (("ges_child_head_turn_z", "呼びかけ直後の頭の振れ", "windows"),)
# What one unit of each measure is, and a step small enough to be readable:
# the silence fraction runs from 0 to 1, so a coefficient "per 1.0" is the
# whole range and says nothing useful.
UNIT_JA = {
    "dyad_silence_frac_all": "割合(0〜1)",
    "txt_attention_bid_per_min": "回/分",
    "ges_child_leaning_away_per_min": "サンプル/分",
    "ges_child_head_turn_z": "z（その子自身の振れ幅で標準化）",
}
UNIT_STEP = {
    "dyad_silence_frac_all": 0.1,
    "txt_attention_bid_per_min": 1.0,
    "ges_child_leaning_away_per_min": 10.0,
    "ges_child_head_turn_z": 1.0,
}

DESIGNATED = (
    ("txt_attention_bid_per_min", 3),
    ("ges_child_leaning_away_per_min", 4),
    ("dyad_silence_frac_all", 6),
    ("dyad_silence_frac_all", 7),
)
# The design's five cells, i.e. all four measures.  The head turn is the one
# that is missing for 22 of 59 children, so it is reported separately rather
# than folded into the main model.
DESIGNATED5 = DESIGNATED[:1] + (("ges_child_head_turn_z", 3),) + DESIGNATED[1:]


def build() -> tuple[pd.DataFrame, pd.Series]:
    lab = pd.read_csv(ados_config.OUTPUTS2 / "labels_min.csv")
    pids = lab["participant_id"].astype(str)
    win = pd.read_csv(ados_config.WINDOWS_CSV)
    dyn = pd.read_csv(ados_config.DYNAMICS_CSV)
    win["participant_id"] = win["participant_id"].astype(str)
    dyn["participant_id"] = dyn["participant_id"].astype(str)
    cols = {}
    for name, _ja, where in FEATURES + EXTRA:
        src = dyn if where == "dynamics" else win
        for t in TASKS:
            s = src[src["task_id"] == t].set_index("participant_id")[name]
            cols[f"{name}__task{t:02d}"] = s.reindex(pids).to_numpy()
    x = pd.DataFrame(cols, index=pids.to_numpy())
    y = pd.Series(lab["SA"].to_numpy(dtype=float), index=pids.to_numpy(), name="SA")
    return x, y


def ols(x: np.ndarray, y: np.ndarray) -> dict:
    """beta, standard errors, t, p, R^2 and the overall F, computed directly."""
    n, k = x.shape
    xd = np.hstack([np.ones((n, 1)), x])
    p = xd.shape[1]
    beta, *_ = np.linalg.lstsq(xd, y, rcond=None)
    fit = xd @ beta
    resid = y - fit
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    dof = n - p
    s2 = rss / dof
    xtx_inv = np.linalg.pinv(xd.T @ xd)
    se = np.sqrt(np.diag(s2 * xtx_inv))
    tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), dof)
    r2 = 1.0 - rss / tss
    adj = 1.0 - (1.0 - r2) * (n - 1) / dof
    fstat = ((tss - rss) / (p - 1)) / (rss / dof)
    return {
        "beta": beta,
        "se": se,
        "t": tval,
        "p": pval,
        "ci_lo": beta - stats.t.ppf(0.975, dof) * se,
        "ci_hi": beta + stats.t.ppf(0.975, dof) * se,
        "r2": r2,
        "adj_r2": adj,
        "f": float(fstat),
        "f_p": float(stats.f.sf(fstat, p - 1, dof)),
        "n": n,
        "k": k,
        "dof": dof,
        "fit": fit,
    }


def vif(x: np.ndarray) -> np.ndarray:
    """How far each column is already explained by the others."""
    out = []
    for j in range(x.shape[1]):
        others = np.delete(x, j, axis=1)
        if others.shape[1] == 0:
            out.append(1.0)
            continue
        m = ols(others, x[:, j])
        out.append(1.0 / max(1e-12, 1.0 - m["r2"]))
    return np.array(out)


def loo_pred(x: np.ndarray, y: np.ndarray, *, impute: bool) -> np.ndarray:
    """The same model's prediction for the child it was not fitted on.

    The median used to fill a gap is taken from the other 58 children only.
    Filling first and then holding a child out would let that child's own value
    into the number that replaces it.  (Standardising is affine, so it does not
    change an OLS prediction and is left out here.)
    """
    pred = np.empty(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), dtype=bool)
        m[i] = False
        xtr, xte = x[m].copy(), x[i].copy()
        if impute:
            med = np.nanmedian(xtr, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            xtr = np.where(np.isnan(xtr), med, xtr)
            xte = np.where(np.isnan(xte), med, xte)
        xd = np.hstack([np.ones((xtr.shape[0], 1)), xtr])
        beta, *_ = np.linalg.lstsq(xd, y[m], rcond=None)
        pred[i] = float(np.r_[1.0, xte] @ beta)
    return pred


def r2_of(y: np.ndarray, pred: np.ndarray) -> float:
    sse = float(((y - pred) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - sse / sst


def label(col: str) -> str:
    name, t = col.split("__task")
    ja = {f[0]: f[1] for f in FEATURES + EXTRA}[name]
    return f"{ja}×{TASK_JA[int(t)]}"


def run(
    name: str, x: pd.DataFrame, y: pd.Series, *, impute: bool
) -> tuple[dict, pd.DataFrame]:
    if not impute:
        ok = x.notna().all(axis=1)
        x, y = x[ok], y[ok]
    raw = x.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    # The fitted model below is descriptive and uses every row; the held-out
    # numbers come from loo_pred, which refits and refills inside each fold.
    xv = np.where(np.isnan(raw), np.nanmedian(raw, axis=0), raw) if impute else raw
    # Standardised so the coefficients can be compared with one another.
    sd = xv.std(axis=0, ddof=1)
    sd = np.where(sd == 0, 1.0, sd)
    xs = (xv - xv.mean(axis=0)) / sd
    m = ols(xs, yv)
    # The same fit in the measures' own units.  t and p are unchanged by
    # rescaling, so only the coefficient and its error need reporting twice.
    mr = ols(xv, yv)
    lp = loo_pred(raw, yv, impute=impute)
    v = vif(xs)
    step = np.array([UNIT_STEP.get(c.split("__task")[0], 1.0) for c in x.columns])
    tab = pd.DataFrame(
        {
            "変数": ["（切片）"] + [label(c) for c in x.columns],
            "単位": ["点"] + [UNIT_JA.get(c.split("__task")[0], "") for c in x.columns],
            "係数(元の単位)": np.round(mr["beta"], 4),
            "標準誤差(元の単位)": np.round(mr["se"], 4),
            "刻み": np.r_[np.nan, step],
            "刻みあたりのSA変化": np.round(np.r_[np.nan, mr["beta"][1:] * step], 3),
            "標準化係数": np.round(m["beta"], 3),
            "標準誤差": np.round(m["se"], 3),
            "1SDの大きさ": np.round(np.r_[np.nan, sd], 4),
            "t": np.round(m["t"], 2),
            "p": np.round(m["p"], 4),
            "95%下限(標準化)": np.round(m["ci_lo"], 3),
            "95%上限(標準化)": np.round(m["ci_hi"], 3),
            "VIF": np.round(np.r_[np.nan, v], 2),
        }
    )
    summary = {
        "model": name,
        "imputation": "中央値補完" if impute else "欠損のない人だけ",
        "n": m["n"],
        "k": m["k"],
        "dof": m["dof"],
        "r2": round(m["r2"], 4),
        "adj_r2": round(m["adj_r2"], 4),
        "f": round(m["f"], 3),
        "f_p": round(m["f_p"], 5),
        "spearman_fit": round(float(stats.spearmanr(yv, m["fit"]).statistic), 4),
        "spearman_fit_p": round(float(stats.spearmanr(yv, m["fit"]).pvalue), 5),
        "pearson_fit": round(float(stats.pearsonr(yv, m["fit"]).statistic), 4),
        "mae_fit": round(float(np.mean(np.abs(yv - m["fit"]))), 3),
        "loo_r2": round(r2_of(yv, lp), 4),
        "spearman_loo": round(float(stats.spearmanr(yv, lp).statistic), 4),
        "mae_loo": round(float(np.mean(np.abs(yv - lp))), 3),
        # What "predict the mean" costs on the same rows, as the reference.
        "mae_mean_baseline": round(
            float(np.mean(np.abs(yv - (yv.sum() - yv) / (len(yv) - 1)))), 3
        ),
        "resid_sd": round(float(np.std(yv - m["fit"], ddof=1)), 3),
    }
    return summary, tab


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x_all, y_all = build()
    des = [f"{n}__task{t:02d}" for n, t in DESIGNATED]
    des5 = [f"{n}__task{t:02d}" for n, t in DESIGNATED5]
    single = ["dyad_silence_frac_all__task07"]
    three = [c for c in x_all.columns if not c.startswith("ges_child_head_turn_z")]
    jobs = (
        ("指定セル4列", x_all[des], False),
        ("指定セル4列", x_all[des], True),
        ("指定セル5列(頭の振れ込み)", x_all[des5], False),
        ("指定セル5列(頭の振れ込み)", x_all[des5], True),
        ("3指標×10課題", x_all[three], False),
        ("3指標×10課題", x_all[three], True),
        ("自由遊びの沈黙の割合だけ", x_all[single], True),
    )
    summaries, tables = [], {}
    for name, x, impute in jobs:
        s, tab = run(name, x, y_all, impute=impute)
        summaries.append(s)
        key = f"{name}|{s['imputation']}"
        tables[key] = tab
        print(
            f"{key:32s} n={s['n']:3d} k={s['k']:2d} "
            f"R2={s['r2']:+.3f} 自由度調整R2={s['adj_r2']:+.3f} "
            f"F({s['k']},{s['dof']})={s['f']:.2f} p={s['f_p']:.4f} "
            f"当てはめ値のρ={s['spearman_fit']:+.3f} "
            f"1人抜きR2={s['loo_r2']:+.3f} 1人抜きρ={s['spearman_loo']:+.3f}"
        )
    uni = []
    for c in three:
        col = x_all[c]
        ok = col.notna() & y_all.notna()
        r = stats.spearmanr(col[ok], y_all[ok])
        pr = stats.pearsonr(col[ok], y_all[ok])
        uni.append(
            {
                "変数": label(c),
                "feature": c,
                "n": int(ok.sum()),
                "rho": round(float(r.statistic), 4),
                "p_two_sided": round(float(r.pvalue), 5),
                "pearson_r": round(float(pr.statistic), 4),
                "pearson_p": round(float(pr.pvalue), 5),
            }
        )
    u = pd.DataFrame(uni).sort_values("rho", key=abs, ascending=False)
    order = np.argsort(u["p_two_sided"].to_numpy())
    ranked = u["p_two_sided"].to_numpy()[order]
    q = ranked * len(ranked) / (np.arange(len(ranked)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    qq = np.empty(len(q))
    qq[order] = np.clip(q, 0, 1)
    u["q_bh_over_30"] = np.round(qq, 4)
    u.to_csv(OUT / "univariate_spearman.csv", index=False)
    print("\n=== 30列それぞれの Spearman（SA との単純な順位相関）===")
    print(u.drop(columns=["feature"]).to_string(index=False))

    # How the four designated measures relate to one another, which is what
    # decides whether their regression coefficients can be read one at a time.
    dx = x_all[des5]
    sp = dx.corr(method="spearman").round(3)
    sp.index = [label(c) for c in sp.index]
    sp.columns = [label(c) for c in sp.columns]
    sp.to_csv(OUT / "designated_correlation_matrix.csv", encoding="utf-8")
    print("\n=== 指定セル5列どうしの Spearman ===")
    print(sp.to_string())
    print("\n（各ペアで値の揃う人数）")
    cnt = pd.DataFrame(
        {
            a: {b: int((dx[a].notna() & dx[b].notna()).sum()) for b in dx.columns}
            for a in dx.columns
        }
    )
    cnt.index = [label(c) for c in cnt.index]
    cnt.columns = [label(c) for c in cnt.columns]
    print(cnt.to_string())

    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    with pd.ExcelWriter(OUT / "coefficients.xlsx") as w:  # one sheet per model
        for k, t in tables.items():
            t.to_excel(w, sheet_name=k[:28].replace("|", "_"), index=False)
    for k, t in tables.items():
        t.to_csv(OUT / f"coef_{k.replace('|', '_').replace('×', 'x')}.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\n=== 指定セル4列（欠損のない50名）の係数 ===")
    print(tables["指定セル4列|欠損のない人だけ"].to_string(index=False))
    print("\n書き出し:", OUT)


if __name__ == "__main__":
    main()
