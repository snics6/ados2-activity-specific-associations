#!/usr/bin/env python3
"""本文の表1「参加者と課題」を LaTeX で書き出す．

- 参加者：outputs2/labels_min.csv（年齢，SA 得点，ADOS-2 の分類）と results/round2/codes_age.json（A-1・E-1 の度数．
  paper/round2_calcs.py が採点ファイルから作る）．検査者ごとの人数は results/round1/examiners.csv
  （paper/round1_adjustments.py）から取る．
- 得点の表に無い事実（性別の人数，録画の長さ，第一言語）は設定ファイルの sample から取る．
  性別は sample.sex_boys／sex_girls があればそれを正とし，無ければ labels_min.csv の性別の列を数える．
- 課題の長さ：outputs2/task_durations.csv．同じ（参加者，課題）に複数の区間があれば合計する．
  人数は課題の区間が付いた子ども（開始と終了の時刻が空欄の行は入らない）．

    python paper/make_table_sample.py

出力：<out_dir>/paper/results/round2/table_sample.tex（main.tex に差し込む）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402

OUT = C.RESULTS / "round2"

# 得点の表に無い事実は設定ファイル（sample）から取る
SEX = ({"boys": int(C.SAMPLE["sex_boys"]), "girls": int(C.SAMPLE["sex_girls"])}
       if "sex_boys" in C.SAMPLE and "sex_girls" in C.SAMPLE else None)
RECORDING = str(C.SAMPLE.get("recording_length_min", "not recorded"))  # 例 "53.6 (47.7--64.0; 33.2--83.5)"
FIRST_LANGUAGE = str(C.SAMPLE.get("first_language", "not recorded"))
ACTIVITIES = [  # (task_id, English name, 解析した課題か)
    (1, "Construction task", False), (2, "Make-believe play", False),
    (3, "Response to joint attention", True), (4, "Demonstration task", True),
    (5, "Description of a picture", False), (6, "Telling a story from a book", True),
    (7, "Free play", True), (8, "Birthday party", False), (9, "Snack", False),
    (10, "Anticipation of a routine with objects", False),
]


def r1(x: float) -> str:
    """小数1桁に四捨五入する（本文・図1の 7.3 分などと同じ丸め．Python の round は偶数への丸めで 7.25 を 7.2 にする）．"""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pct(k: int, n: int) -> str:
    return f"{k} ({100 * k / n:.1f}\\%)"


def main() -> None:
    lab = pd.read_csv(C.OUTPUTS2 / "labels_min.csv", dtype={"participant_id": str})
    n = len(lab)
    C.check_n(n, "labels_min.csv")
    sex = SEX or {"boys": int((lab["sex"] == "M").sum()), "girls": int((lab["sex"] == "F").sum())}
    assert sum(sex.values()) == n
    age = lab["age_days"].dropna() / 365.25
    months = lab["age_days"].dropna() / (365.25 / 12)
    sa = lab["SA"].astype(float)
    dx = lab["dx"].value_counts().to_dict()
    codes = json.loads((OUT / "codes_age.json").read_text(encoding="utf-8"))["codes"]

    dur = pd.read_csv(C.OUTPUTS2 / "task_durations.csv", dtype={"participant_id": str})
    dur["participant_id"] = dur["participant_id"].str.replace("-", "_", regex=False)
    g = dur.groupby(["participant_id", "task_id"])["duration_sec"].sum().reset_index()

    rows = [rf"\multicolumn{{2}}{{@{{}}l}}{{\textit{{Children ($n = {n}$)}}}} \\"]
    rows.append(rf"Sex, boys / girls & {pct(sex['boys'], n)} / {pct(sex['girls'], n)} \\")
    rows.append(rf"Age, years$^{{a}}$ & mean {age.mean():.2f} (SD {age.std(ddof=1):.2f}); range {age.min():.2f}--{age.max():.2f} "
                rf"({months.min():.0f}--{months.max():.0f} months) \\")
    rows.append(rf"First language & {FIRST_LANGUAGE}, {n} (100\%) \\")
    # labels_min.csv の dx の表記（Autism / Autism-spectrum / Non-ASD）を ADOS-2 の分類の名前にする
    order = [("Autism", "autism"), ("Autism-spectrum", "autism spectrum"), ("Non-ASD", "non-spectrum")]
    assert set(dx) == {k for k, _ in order}, dx
    cls = [f"{name} {pct(dx[key], n)}" for key, name in order]
    rows.append(r"ADOS-2 classification & " + "; ".join(cls) + r" \\")
    q1, q3 = sa.quantile(.25), sa.quantile(.75)
    rows.append(rf"SA score & mean {sa.mean():.2f} (SD {sa.std(ddof=1):.2f}); median {sa.median():.0f} "
                rf"(IQR {q1:.1f}--{q3:.1f}); range {sa.min():.0f}--{sa.max():.0f} \\")
    rows.append(r"Overall level of non-echoed language (A-1) & code 0, " + f"{codes['A1'].get('0', 0)}; code 1, {codes['A1'].get('1', 0)}; code 2, {codes['A1'].get('2', 0)}" + r" \\")
    rows.append(r"Overactivity (E-1) & code 0, " + f"{codes['E1'].get('0', 0)}; code 1, {codes['E1'].get('1', 0)}; code 2, {codes['E1'].get('2', 0)}" + r" \\")
    # 検査者ごとの人数（多い順）．paper/round1_adjustments.py の examiners.csv から
    ex_n = pd.read_csv(C.RESULTS / "round1/examiners.csv")["n"].astype(int).tolist()
    ex_txt = (", ".join(map(str, ex_n[:-1])) + f" and {ex_n[-1]}") if len(ex_n) > 1 else str(ex_n[0])
    rows.append(rf"Examiners & {len(ex_n)}, assessing {ex_txt} children \\")
    rows.append(rf"Recording length, min & median {RECORDING} \\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{2}{@{}l}{\textit{Activities: duration in minutes, median (IQR; range), over children with the activity segmented ($n$)}} \\")
    for tid, name, analysed in ACTIVITIES:
        m = g[g.task_id == tid]["duration_sec"] / 60
        lab_name = rf"\textbf{{{name}}}" if analysed else name
        rows.append(rf"{lab_name} & {r1(m.median())} ({r1(m.quantile(.25))}--{r1(m.quantile(.75))}; "
                    rf"{r1(m.min())}--{r1(m.max())}), $n = {len(m)}$ \\")

    # 解析した4課題の合計（4課題すべてに区間がある子ども．序論の「検査の約4分の1」の出どころ）
    wide = g.pivot_table(index="participant_id", columns="task_id", values="duration_sec")
    four = wide[[t for t, _, a in ACTIVITIES if a]].dropna().sum(axis=1) / 60
    rows.append(rf"\textit{{Four analysed activities combined}} & {r1(four.median())} ({r1(four.quantile(.25))}--"
                rf"{r1(four.quantile(.75))}; {r1(four.min())}--{r1(four.max())}), $n = {len(four)}$ with all four segmented \\")

    tex = "\n".join([
        "% Generated by paper/make_table_sample.py. Do not edit by hand.",
        r"\begin{table}[h!]",
        r"\caption{Children and activities. Activities in bold are the four analysed; the other six were segmented but not "
        r"analysed, and four activities of Module 2 (response to name, joint interactive play, conversation and bubble play) "
        r"were not segmented. IQR, interquartile range; SA, Social Affect; A-1 and E-1, ADOS-2 items, coded by the "
        rf"examiner. $^{{a}}$Recorded for {len(age)} of the {n} children.}}\label{{tab:sample}}",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{@{}p{5.2cm}p{9.6cm}@{}}",
        r"\toprule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table_sample.tex").write_text(tex + "\n", encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
