#!/usr/bin/env python3
"""査読ラウンド2の確定リスト（reviews/round2/ac.md）の新しい計算．

- R2K7  検査者の中だけで SA 得点を並べ替える検定（5組それぞれ．1万回，両側 p = (k+1)/(B+1)，5組を1つの族として BH）と，
        検査者ごとの順位相関と人数．補足表 S4・S27 に足す．
- R2K14 5組それぞれで，特徴の値の有無と SA 得点の順位双列相関（値のある子どもの SA が高いと正）と，子どもを復元抽出した
        95% 区間（1万回）．頭の振れ × 共同注意は，欠測の理由ごとの SA 得点の中央値と人数も出す．補足表 S20 を置き換える．
- R2K19 A-1 と E-1 の度数，年齢（月と十進の年）の範囲．補足表 S2 に足す．
- R2K17 上体の大きな動き × 実演と A-7（手引き p.109 の換算後）の順位相関と 95% 区間（利用者の判断の後に補足に足す）．

採点ファイルは paper/round1_adjustments.py の load_scores() で読む（列の名前を完全一致で指定し，検査者は A/B/C に置き換える）．
得点の表が .xlsx なら openpyxl が要る：

    python paper/round2_calcs.py

出力：results/round2/examiner_perm.csv，examiner_rho.csv，missing_sa.csv，missing_reason_sa.csv，missing_headturn_groups.csv，
      codes_age.json，trunk_A7.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
sys.path.insert(0, str(ROOT / "paper"))
from round1_adjustments import TASK_EN, load_scores, spearman  # noqa: E402

OUT = C.RESULTS / "round2"
SEED, NPERM, NBOOT = 20261015, 10000, 10000


def rank_biserial(has: np.ndarray, y: np.ndarray) -> float:
    """値のある群（has=True）の SA が高いと正．2U/(n1 n0) − 1．"""
    r = rankdata(y)
    n1, n0 = int(has.sum()), int((~has).sum())
    u1 = r[has].sum() - n1 * (n1 + 1) / 2
    return float(2 * u1 / (n1 * n0) - 1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(C.OUTPUTS2 / "exp2_control_speakerfree/points.csv", dtype={"participant_id": str})
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str}).set_index("participant_id")
    num = json.loads(C.NUMBERS.read_text(encoding="utf-8"))
    pairs = [(int(c["task"]), c["feature"], c["feature_en"]) for c in num["primary"]]
    sc = load_scores(set(lab.index))
    if len(sc) != len(lab):
        raise SystemExit(f"採点ファイルで見つかった人数が {len(sc)} 名で，labels の {len(lab)} 名と合わない")
    sc = sc.join(lab[["SA", "age_days"]])
    rng = np.random.default_rng(SEED)

    # R2K7 検査者の中での並べ替えと，検査者ごとの相関
    perm_rows, ex_rows = [], []
    for task, feat, feat_en in pairs:
        d = pts[(pts.task == task) & (pts.feature == feat)].set_index("participant_id")[["x"]].join(sc, how="inner")
        x, y, ex = d["x"].to_numpy(), d["SA"].to_numpy(), d["examiner"].to_numpy()
        obs = spearman(x, y)
        groups = [np.flatnonzero(ex == k) for k in ("A", "B", "C")]
        k_ge = 0
        yp = y.copy()
        for _ in range(NPERM):
            for g in groups:
                yp[g] = y[g][rng.permutation(len(g))]
            if abs(spearman(x, yp)) >= abs(obs) - 1e-12:
                k_ge += 1
        perm_rows.append({"task": task, "activity": TASK_EN[task], "feature": feat, "feature_en": feat_en,
                          "n": len(d), "rho": obs, "p_within_examiner": (k_ge + 1) / (NPERM + 1)})
        for k in ("A", "B", "C"):
            m = ex == k
            ex_rows.append({"task": task, "activity": TASK_EN[task], "feature_en": feat_en, "examiner": k,
                            "n": int(m.sum()), "rho": spearman(x[m], y[m]) if m.sum() >= 3 else np.nan})
    perm = pd.DataFrame(perm_rows)
    perm["q_bh5"] = false_discovery_control(perm["p_within_examiner"].to_numpy(), method="bh")
    perm.to_csv(OUT / "examiner_perm.csv", index=False)
    pd.DataFrame(ex_rows).to_csv(OUT / "examiner_rho.csv", index=False)
    print(perm.round(4).to_string(index=False))
    print(pd.DataFrame(ex_rows).pivot_table(index=["activity", "feature_en"], columns="examiner",
                                            values=["rho", "n"]).round(3).to_string())

    # R2K14 値の有無と SA 得点
    miss = pd.read_csv(C.RESULTS / "round1/missing.csv", dtype=str)
    ms_rows, reason_rows = [], []
    for task, feat, feat_en in pairs:
        have = set(pts[(pts.task == task) & (pts.feature == feat)]["participant_id"])
        has = np.array([p in have for p in lab.index])
        y = lab["SA"].to_numpy(dtype=float)
        n = len(y)
        if has.all():                                  # 全員に値がある組（物語課題の沈黙の割合）は計算しない
            ms_rows.append({"task": task, "activity": TASK_EN[task], "feature_en": feat_en, "n_value": n,
                            "n_missing": 0, "rank_biserial": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                            "sa_median_value": float(np.median(y)), "sa_median_missing": np.nan})
            continue
        r = rank_biserial(has, y)
        bs = []
        for _ in range(NBOOT):
            i = rng.integers(0, n, n)
            if 0 < has[i].sum() < n:
                bs.append(rank_biserial(has[i], y[i]))
        ms_rows.append({"task": task, "activity": TASK_EN[task], "feature_en": feat_en, "n_value": int(has.sum()),
                        "n_missing": int((~has).sum()), "rank_biserial": r,
                        "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
                        "sa_median_value": float(np.median(y[has])), "sa_median_missing": float(np.median(y[~has]))})
        sub = miss[(miss.feature == feat) & (miss.task == str(task))]
        for _, row in sub.iterrows():
            ids = [s for s in str(row["ids"]).split(";") if s]
            vals = lab.loc[[i for i in ids if i in lab.index], "SA"]
            reason_rows.append({"task": task, "feature_en": feat_en, "reason": row["reason"], "n": len(ids),
                                "sa_median": float(vals.median()) if len(vals) else np.nan})
    ms = pd.DataFrame(ms_rows)
    ms.to_csv(OUT / "missing_sa.csv", index=False)
    pd.DataFrame(reason_rows).to_csv(OUT / "missing_reason_sa.csv", index=False)
    # 頭の振れ × 共同注意：理由をまとめた群（区間なし・短い／呼びかけなし／顔の向きなし）ごとの SA 得点の中央値
    sub = miss[(miss.feature == "ges_child_head_turn_z") & (miss.task == "3")]
    groups = {"no_span": ["no_interval_blank", "short_interval"], "no_bid": ["no_bid"],
              "no_face": ["no_yaw_before", "no_yaw_after", "no_yaw_both"]}
    grp_rows = []
    for g, reasons in groups.items():
        ids = [i for r in reasons for i in (sub[sub.reason == r]["ids"].iloc[0].split(";") if (sub.reason == r).any() else [])]
        grp_rows.append({"group": g, "n": len(ids), "sa_median": float(lab.loc[ids, "SA"].median())})
    pd.DataFrame(grp_rows).to_csv(OUT / "missing_headturn_groups.csv", index=False)
    print(pd.DataFrame(grp_rows).to_string(index=False))
    print(ms.round(3).to_string(index=False))
    print(pd.DataFrame(reason_rows).to_string(index=False))

    # R2K19 A-1・E-1 の度数と年齢
    codes = {c: {str(int(k)) if pd.notna(k) else "missing": int(v)
                 for k, v in sc[c].value_counts(dropna=False).sort_index().items()} for c in ("A1", "E1")}
    age = lab["age_days"].dropna()
    months = age / (365.25 / 12)
    info = {"codes": codes, "n_age": int(age.size), "n_age_missing": int(lab["age_days"].isna().sum()),
            "age_months_min": float(months.min()), "age_months_max": float(months.max()),
            "age_years_min": float(age.min() / 365.25), "age_years_max": float(age.max() / 365.25),
            "age_years_mean": float(age.mean() / 365.25), "age_years_sd": float(age.std(ddof=1) / 365.25)}
    (OUT / "codes_age.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))

    # R2K17 上体 × 実演 と A-7
    d = pts[(pts.task == 4) & (pts.feature == "ges_child_leaning_away_per_min")].set_index("participant_id")[["x"]]
    d = d.join(sc, how="inner").dropna(subset=["A7c"])
    x, a = d["x"].to_numpy(), d["A7c"].to_numpy()
    n = len(d)
    bs = [spearman(x[i], a[i]) for i in (rng.integers(0, n, n) for _ in range(NBOOT))]
    bs = np.array([b for b in bs if np.isfinite(b)])
    t7 = {"n": n, "rho": spearman(x, a), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))}
    (OUT / "trunk_A7.json").write_text(json.dumps(t7, indent=1), encoding="utf-8")
    print("trunk x A-7:", t7)


if __name__ == "__main__":
    main()
