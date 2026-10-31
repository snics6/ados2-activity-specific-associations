#!/usr/bin/env python3
"""査読ラウンド1の確定リスト K7・K9・K10・K11・K14 の計算（指定した5組の順位相関を，ほかの変数で調整したもの）．

- K7  検査者（A/B/C の3水準．ダミー変数2つ）で調整した偏順位相関
- K9  A-1（全体的な言語水準の評定．0〜2）で調整した偏順位相関
- K10 E-1（多動の評定．0〜2）と実演×上体の順位相関，E-1 で調整した偏順位相関（5組すべてに付ける）
- K11 SA から A-7（身ぶり）を除いた得点と5組の順位相関．A-7 は手引き p.109 の換算（3→2，7/8/9→0）をしてから引く
- K14 年齢の記録がある子どもに限った，調整しない順位相関
あわせて，検査者ごとの人数・SA 得点・5組の特徴の値・課題の長さの表を作る．

偏順位相関は本文 3.8 節（年齢・課題の長さの統制）と同じく，特徴と SA 得点の順位から共変量を最小二乗で除いた残差の相関である．
検査者は名義尺度なので順位にせずダミー変数で入れ，A-1 と E-1 は順位にして入れる（paper/collect_numbers.py の partial_spearman と同じ扱い）．
区間は子ども単位の百分位ブートストラップ（1万回，種 20261014）．

採点ファイルには子どもの氏名と記録のメモが入っている．**列の名前で数値の列と検査者の列だけを読み，検査者の名前は A/B/C に置き換えてから使う．
名前やメモを画面にもファイルにも出さない．**検査者の記号は担当人数の多い順に A，B，C とする（CLAUDE.md の記録と同じ）．

    python paper/round1_adjustments.py   # openpyxl が要る

入力：outputs2/exp2_control_speakerfree/points.csv，outputs2/labels_min.csv，outputs2/task_durations.csv，paper/numbers.json，
      得点の表（設定ファイルの scores と scores_sheet）
出力：results/round1/adjust.csv，results/round1/examiners.csv，results/round1/結果.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
from ados_ffm.data import read_score_columns  # noqa: E402

OUT = C.RESULTS / "round1"
SEED, NBOOT = 20261014, 10000
# 読む列（名前で選ぶ．これ以外の列は読まない）
COLS = {"ID": "pid", "検査者": "examiner_name", "A-1_エコラリアではない全体的な言語水準": "A1",
        "A-7_叙述的・慣習的・道具的・情報提供的な身振り": "A7", "E-1_多動": "E1"}
TASK_EN = {3: "Joint attention", 4: "Demonstration", 6: "Book story", 7: "Free play"}


def convert(v: float) -> float:
    """手引き p.109 の換算．3→2，7/8/9→0．"""
    if v == 3:
        return 2.0
    if v in (7, 8, 9):
        return 0.0
    return float(v)


def load_scores(pids: set[str]) -> pd.DataFrame:
    # 見出しを確かめ，COLS の列だけを名前の完全一致で読む（ados_ffm.data.read_score_columns）
    df = read_score_columns(list(COLS), dtype={"ID": str}).rename(columns=COLS)
    df["pid"] = df["pid"].astype(str).str.strip().str.replace("-", "_", regex=False)
    df = df[df["pid"].isin(pids)].copy()
    if df["pid"].duplicated().any():
        raise SystemExit("同じ ID が2行ある")
    counts = df["examiner_name"].value_counts()
    code = {name: "ABC"[i] for i, name in enumerate(counts.index)}
    df["examiner"] = df["examiner_name"].map(code)
    df = df.drop(columns=["examiner_name"])          # 名前はここで捨てる
    for c in ("A1", "A7", "E1"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["A7c"] = df["A7"].map(convert)
    return df.set_index("pid")


def resid(a: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]


def design(cov: pd.DataFrame, kind: str) -> np.ndarray:
    n = len(cov)
    if kind == "examiner":
        Z = np.column_stack([(cov["examiner"] == k).astype(float) for k in ("B", "C")] + [np.ones(n)])
    else:
        Z = np.column_stack([rankdata(cov[kind])] + [np.ones(n)])
    return Z


def partial(x, y, cov: pd.DataFrame, kind: str) -> float:
    Z = design(cov, kind)
    return float(np.corrcoef(resid(rankdata(x), Z), resid(rankdata(y), Z))[0, 1])


def spearman(x, y) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def boot(fn, n: int, rng) -> tuple[float, float]:
    vals = []
    for _ in range(NBOOT):
        i = rng.integers(0, n, n)
        v = fn(i)
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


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
    sc["SA_minus_A7"] = sc["SA"] - sc["A7c"]
    rng = np.random.default_rng(SEED)

    rows = []
    for task, feat, feat_en in pairs:
        d = pts[(pts.task == task) & (pts.feature == feat)].set_index("participant_id")[["x"]].join(sc, how="inner")
        x, y = d["x"].to_numpy(), d["SA"].to_numpy()
        n = len(d)
        r = {"task": task, "activity": TASK_EN[task], "feature": feat, "feature_en": feat_en, "n": n,
             "rho": spearman(x, y)}
        r["ci_lo"], r["ci_hi"] = boot(lambda i: spearman(x[i], y[i]), n, rng)
        for kind, key in (("examiner", "examiner"), ("A1", "A1"), ("E1", "E1")):
            r[f"rho_{key}"] = partial(x, y, d, kind)
            r[f"{key}_lo"], r[f"{key}_hi"] = boot(lambda i: partial(x[i], y[i], d.iloc[i], kind), n, rng)
        y2 = d["SA_minus_A7"].to_numpy()
        r["rho_SAminusA7"] = spearman(x, y2)
        r["SAminusA7_lo"], r["SAminusA7_hi"] = boot(lambda i: spearman(x[i], y2[i]), n, rng)
        ok = d["age_days"].notna().to_numpy()
        r["n_age"] = int(ok.sum())
        r["rho_age_available"] = spearman(x[ok], y[ok])
        r["rho_E1_feature"] = spearman(x, d["E1"].to_numpy())
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "adjust.csv", index=False)

    # 検査者ごとの表
    dur = pd.read_csv(C.OUTPUTS2 / "task_durations.csv", dtype={"participant_id": str})
    dur["participant_id"] = dur["participant_id"].str.replace("-", "_", regex=False)
    dur = dur.groupby(["participant_id", "task_id"])["duration_sec"].sum().unstack()
    ex_rows = []
    for k, g in sc.groupby("examiner"):
        e = {"examiner": k, "n": len(g), "SA_mean": g["SA"].mean(), "SA_median": g["SA"].median(),
             "SA_min": g["SA"].min(), "SA_max": g["SA"].max()}
        for task, feat, feat_en in pairs:
            v = pts[(pts.task == task) & (pts.feature == feat) & pts.participant_id.isin(g.index)]["x"]
            e[f"{TASK_EN[task]} / {feat_en} (median)"] = v.median()
            e[f"{TASK_EN[task]} / {feat_en} (n)"] = len(v)
        for t in (3, 4, 6, 7):
            e[f"{TASK_EN[t]} duration min (median)"] = dur.reindex(g.index)[t].median() / 60
        ex_rows.append(e)
    ex = pd.DataFrame(ex_rows)
    ex.to_csv(OUT / "examiners.csv", index=False)

    # 判定：符号が変わったか，|ρ| がどれだけ下がったか
    lines = ["# 査読ラウンド1：指定した5組を調整した順位相関", "",
             "`paper/round1_adjustments.py` が出力した．区間は子ども単位の百分位ブートストラップ（1万回，種 20261014）．", "",
             "| 組 | n | ρ | 検査者で調整 | A-1 で調整 | E-1 で調整 | SA − A-7 | 年齢のある子どもの ρ（n） |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda v, lo, hi: f"{v:+.3f}（{lo:+.3f}〜{hi:+.3f}）"
    for r in res.itertuples():
        lines.append(f"| {r.activity} × {r.feature_en} | {r.n} | {f(r.rho, r.ci_lo, r.ci_hi)} | "
                     f"{f(r.rho_examiner, r.examiner_lo, r.examiner_hi)} | {f(r.rho_A1, r.A1_lo, r.A1_hi)} | "
                     f"{f(r.rho_E1, r.E1_lo, r.E1_hi)} | {f(r.rho_SAminusA7, r.SAminusA7_lo, r.SAminusA7_hi)} | "
                     f"{r.rho_age_available:+.3f}（{r.n_age}） |")
    lines += ["", "特徴と E-1 の順位相関：" + "，".join(f"{r.activity} × {r.feature_en} {r.rho_E1_feature:+.3f}" for r in res.itertuples()),
              "", "符号の変化：" + ("なし" if all(np.sign(res[c]).eq(np.sign(res['rho'])).all()
                                            for c in ("rho_examiner", "rho_A1", "rho_E1", "rho_SAminusA7")) else "あり"),
              "", "## 検査者ごと（A/B/C は担当人数の多い順）", "", md_table(ex.round(3))]
    (OUT / "結果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:4 + 2 + len(res)]))
    print(lines[-5]); print(lines[-3])


if __name__ == "__main__":
    main()
