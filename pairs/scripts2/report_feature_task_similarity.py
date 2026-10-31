#!/usr/bin/env python
"""How similar is one feature across the four activities the design uses?

Three readings of "similar", all on the same participants-by-task matrix:

    1. pairwise Spearman between two activities -- does the feature rank the
       same children the same way in activity A and activity B?
    2. ICC(3,1) on within-activity ranks -- the same question as one number
       over all four activities at once (consistency, so an activity being
       systematically higher does not count against it).
    3. the level itself -- median and spread per activity, plus how strongly the
       feature tracks activity length, which is what a raw count mostly does.

Descriptive only: nothing here is a test and no p-value is reported.

    python scripts2/report_feature_task_similarity.py
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src2"))

import ados_config  # noqa: E402
from ados_ffm.data import (  # noqa: E402
    DEFAULT_WINDOWS,
    TASK_JA,
    load_cohort,
    load_features,
)

JP_FONTS = ados_config.JA_FONTS  # fonts with kana, from the config
INK = "#0b0b0b"
PAIR_COLOR = "#2a78d6"
GRID = "#e1e0d9"
MUTED = "#52514e"
TASKS = (3, 4, 6, 7)
# Which family of features to compare across activities.  "chain" is the set the
# first design used; "speakerfree" is the set that survived the speaker audit.
FEATURE_SETS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "chain": (
        ("dyad_chain_mean", "やり取りの平均長", "dynamics", "ターン"),
        (
            "dyad_chain_mean_exam_init",
            "大人が始めたやり取りの平均長",
            "dynamics",
            "ターン",
        ),
        (
            "dyad_chain_mean_child_init",
            "子が始めたやり取りの平均長",
            "dynamics",
            "ターン",
        ),
        ("txt_child_n_utt", "子の発話数", "windows", "回"),
        ("ges_child_leaning_away_per_min", "子の体を引く", "windows", "フレーム／分"),
    ),
    "speakerfree": (
        ("dyad_silence_frac_all", "沈黙の割合", "dynamics", "割合"),
        ("txt_attention_bid_per_min", "呼びかけ語の数", "windows", "回／分"),
        ("ges_child_head_turn_z", "呼びかけ直後の頭の振れ", "windows", "標準化"),
        ("ges_child_leaning_away_per_min", "子の体を引く", "windows", "フレーム／分"),
    ),
}
FEATURES = FEATURE_SETS["chain"]


def use_japanese_font() -> None:
    for p in JP_FONTS:
        if Path(p).exists():
            font_manager.fontManager.addfont(p)
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=p
            ).get_name()
            return
    print("  警告: 日本語フォントが見つからない。図のラベルが豆腐になる")


def wide(feature: str, table: pd.DataFrame, cohort: list[str]) -> pd.DataFrame:
    """participants x tasks matrix of one feature (NaN where the task is missing)."""
    ids = [str(x) for x in cohort]
    d = table[table["participant_id"].astype(str).isin(set(ids))].copy()
    d["participant_id"] = d["participant_id"].astype(str)
    d[feature] = pd.to_numeric(d[feature], errors="coerce")
    m = d.pivot_table(index="participant_id", columns="task_id", values=feature)
    return m.reindex(index=ids, columns=list(TASKS))


def icc31_on_ranks(m: pd.DataFrame) -> tuple[float, int]:
    """ICC(3,1) after ranking within each activity; complete cases only.

    Ranking first puts every activity on the same scale, so what is left is
    whether the same children sit high in all four.
    """
    complete = m.dropna()
    if len(complete) < 3:
        return float("nan"), len(complete)
    a = complete.rank(axis=0).to_numpy(dtype=float)
    n, k = a.shape
    grand = a.mean()
    ms_rows = k * ((a.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((a.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    ss_tot = ((a - grand) ** 2).sum()
    ss_err = ss_tot - ms_rows * (n - 1) - ms_cols * (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    if ms_err <= 0:
        return float("nan"), n
    return float((ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err)), n


def pairwise_rho(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in combinations(TASKS, 2):
        ok = m[a].notna() & m[b].notna()
        if ok.sum() < 5:
            rho = float("nan")
        else:
            rho = float(stats.spearmanr(m.loc[ok, a], m.loc[ok, b]).statistic)
        rows.append({"task_a": a, "task_b": b, "n": int(ok.sum()), "rho": rho})
    return pd.DataFrame(rows)


def rho_matrix(pw: pd.DataFrame) -> np.ndarray:
    mat = np.full((len(TASKS), len(TASKS)), np.nan)  # diagonal stays blank
    idx = {t: i for i, t in enumerate(TASKS)}
    for r in pw.itertuples():
        mat[idx[r.task_a], idx[r.task_b]] = r.rho
        mat[idx[r.task_b], idx[r.task_a]] = r.rho
    return mat


def heatmap(ax, mat: np.ndarray, title: str, show_y: bool = True):
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#f4f3ee")
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap=cmap)
    labels = [f"{t} {TASK_JA[t]}" for t in TASKS]
    ax.set_xticks(range(len(TASKS)), labels, fontsize=8.5, rotation=30, ha="right")
    ax.set_yticks(
        range(len(TASKS)), labels if show_y else [""] * len(TASKS), fontsize=8.5
    )
    for i in range(len(TASKS)):
        for j in range(len(TASKS)):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#111" if abs(v) < 0.6 else "white",
                )
    ax.set_title(title, fontsize=10.5, color=INK, pad=8)
    ax.tick_params(colors=MUTED)
    return im


def pair_scatter(
    m: pd.DataFrame, pw: pd.DataFrame, feature_ja: str, unit: str, out: Path
) -> None:
    """One panel per activity pair: the cloud behind each rank correlation."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4))
    for ax, r in zip(axes.ravel(), pw.itertuples()):
        ok = m[r.task_a].notna() & m[r.task_b].notna()
        x, y = m.loc[ok, r.task_a], m.loc[ok, r.task_b]
        ax.scatter(
            x,
            y,
            s=34,
            color=PAIR_COLOR,
            alpha=0.75,
            linewidths=0.8,
            edgecolors="white",
            zorder=3,
        )
        ax.set_title(
            f"{r.task_a} {TASK_JA[r.task_a]} × {r.task_b} {TASK_JA[r.task_b]}\n"
            f"ρ={r.rho:+.3f}　n={int(r.n)}",
            fontsize=10.5,
            color=INK,
            pad=8,
        )
        ax.set_xlabel(f"{TASK_JA[r.task_a]}での値（{unit}）", fontsize=9.5, color=MUTED)
        ax.set_ylabel(f"{TASK_JA[r.task_b]}での値（{unit}）", fontsize=9.5, color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.suptitle(
        f"{feature_ja}：課題どうしで同じ人の値を比べる", fontsize=13, color=INK, y=0.985
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, dpi=160, facecolor="#fcfcfb")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=sorted(FEATURE_SETS), default="speakerfree")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    global FEATURES
    FEATURES = FEATURE_SETS[args.features]
    if args.out is None:
        suffix = "" if args.features == "chain" else f"_{args.features}"
        args.out = ados_config.OUTPUTS2 / f"feature_similarity{suffix}"
    use_japanese_font()

    dyn = load_features()
    win = pd.read_csv(DEFAULT_WINDOWS)
    win["participant_id"] = win["participant_id"].astype(str)
    cohort = load_cohort()
    tables = {"dynamics": dyn, "windows": win}

    dur = wide("duration_sec", dyn, cohort)
    pw_rows, sum_rows, lvl_rows, mats, wides = [], [], [], {}, {}
    for feature, feature_ja, table, unit in FEATURES:
        m = wide(feature, tables[table], cohort)
        wides[feature] = m
        pw = pairwise_rho(m)
        icc, n_comp = icc31_on_ranks(m)
        mats[feature] = rho_matrix(pw)
        for r in pw.itertuples():
            pw_rows.append(
                {
                    "feature": feature,
                    "feature_ja": feature_ja,
                    "task_a": r.task_a,
                    "task_b": r.task_b,
                    "n": r.n,
                    "rho": r.rho,
                }
            )
        sum_rows.append(
            {
                "feature": feature,
                "feature_ja": feature_ja,
                "mean_pairwise_rho": float(np.nanmean(pw["rho"])),
                "min_pairwise_rho": float(np.nanmin(pw["rho"])),
                "max_pairwise_rho": float(np.nanmax(pw["rho"])),
                "icc31_ranks": icc,
                "n_complete_all_tasks": n_comp,
            }
        )
        for t in TASKS:
            col, dcol = m[t], dur[t]
            ok = col.notna() & dcol.notna()
            lvl_rows.append(
                {
                    "feature": feature,
                    "feature_ja": feature_ja,
                    "task": t,
                    "task_ja": TASK_JA[t],
                    "unit": unit,
                    "n": int(col.notna().sum()),
                    "median": float(col.median()),
                    "q25": float(col.quantile(0.25)),
                    "q75": float(col.quantile(0.75)),
                    "rho_with_duration": float(
                        stats.spearmanr(col[ok], dcol[ok]).statistic
                    )
                    if ok.sum() >= 5
                    else float("nan"),
                }
            )

    pairwise = pd.DataFrame(pw_rows)
    summary = pd.DataFrame(sum_rows)
    levels = pd.DataFrame(lvl_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    pairwise.to_csv(args.out / "pairwise.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    levels.to_csv(args.out / "levels.csv", index=False)

    fig, axes = plt.subplots(1, len(FEATURES), figsize=(3.7 * len(FEATURES), 5.2))
    axes = np.atleast_1d(axes)
    for k, (ax, (feature, feature_ja, _t, _u)) in enumerate(zip(axes, FEATURES)):
        im = heatmap(ax, mats[feature], feature_ja, show_y=(k == 0))
    fig.colorbar(im, ax=list(axes), shrink=0.68, label="順位相関 ρ")
    fig.suptitle(
        "同じ特徴を課題どうしで比べたときの順位相関（人ごとの値の一致度）",
        fontsize=13,
        color=INK,
    )
    fig.savefig(args.out / "図_課題間相関.png", dpi=160, facecolor="#fcfcfb")
    plt.close(fig)

    value_dir = args.out / "値_課題別"
    value_dir.mkdir(parents=True, exist_ok=True)
    scatter_dir = args.out / "図_散布"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    for feature, feature_ja, _t, unit in FEATURES:
        m = wides[feature]
        out_m = m.copy()
        out_m.columns = [f"task{t}_{TASK_JA[t]}" for t in TASKS]
        out_m.to_csv(value_dir / f"{feature}.csv", index_label="participant_id")
        pair_scatter(
            m,
            pairwise[pairwise["feature"] == feature],
            feature_ja,
            unit,
            scatter_dir / f"{feature}.png",
        )

    single_dir = args.out / "図_個別"
    single_dir.mkdir(parents=True, exist_ok=True)
    for feature, feature_ja, _t, _u in FEATURES:
        fig, ax = plt.subplots(figsize=(5.0, 4.6))
        im = heatmap(ax, mats[feature], feature_ja)
        fig.colorbar(im, ax=ax, shrink=0.8, label="順位相関 ρ")
        fig.tight_layout()
        fig.savefig(single_dir / f"{feature}.png", dpi=160, facecolor="#fcfcfb")
        plt.close(fig)

    (args.out / "課題間類似度.md").write_text(
        report_md(pairwise, summary, levels), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


def report_md(
    pairwise: pd.DataFrame, summary: pd.DataFrame, levels: pd.DataFrame
) -> str:
    lines = [
        "# 同じ特徴は課題をまたいでどれくらい似ているか",
        "",
        "設計で使った特徴を、課題 3 共同注意 / 4 実演 / 6 本のストーリーの説明 / 7 自由遊び "
        "の4つで取り出し、**同じ人の値が課題をまたいで揃っているか**を見る。"
        "検定はしていない（すべて記述）。",
        "",
        "## 読み方",
        "",
        "- **順位相関 ρ が高い**（0.6 以上あたり）… その特徴は「その子の性質」に近く、"
        "どの課題で測ってもだいたい同じ順番になる。課題ごとに測り直す意味は薄い。",
        "- **ρ が低い**（0.3 未満あたり）… その特徴は「その場面での振る舞い」であり、"
        "課題が変われば別の量になる。**課題ごとに分けて解析する意味がある。**",
        "- **ICC(3,1)** … 4課題をまとめて 1 つの数字にしたもの。0 に近いほど課題ごとにばらばら、"
        "1 に近いほど 4 課題とも同じ順番。課題ごとの高い低いの差は取り除いてある"
        "（順位に直してから計算しているため、単位や課題の長さの違いも効かない）。",
        "",
        "## まとめ（1特徴＝1行）",
        "",
        "| 特徴 | 課題ペアの ρ の平均 | 最小 | 最大 | ICC(3,1) | 4課題そろう人数 |",
        "|---|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {r.feature_ja}<br>`{r.feature}` | **{r.mean_pairwise_rho:+.3f}** | "
            f"{r.min_pairwise_rho:+.3f} | {r.max_pairwise_rho:+.3f} | "
            f"{r.icc31_ranks:.3f} | {int(r.n_complete_all_tasks)} |"
        )
    lines += [
        "",
        "## 課題ペアごとの順位相関",
        "",
        "| 特徴 | 課題ペア | n | ρ |",
        "|---|---|---|---|",
    ]
    from ados_ffm.data import TASK_JA as TJ

    for r in pairwise.itertuples():
        lines.append(
            f"| {r.feature_ja} | {r.task_a} {TJ[r.task_a]} × {r.task_b} {TJ[r.task_b]} | "
            f"{int(r.n)} | {r.rho:+.3f} |"
        )
    lines += [
        "",
        "## 課題ごとの水準（値そのものの違い）",
        "",
        "順位が揃っていても、値の大きさは課題で違いうる。"
        "右端は、その特徴が**課題の長さ**とどれだけ連動しているか。"
        "生の個数（子の発話数）は長い課題ほど大きくなるので、ここが高く出る。",
        "",
        "| 特徴 | 課題 | n | 中央値 | 四分位範囲 | 課題の長さとの ρ |",
        "|---|---|---|---|---|---|",
    ]
    for r in levels.itertuples():
        lines.append(
            f"| {r.feature_ja} | {r.task} {r.task_ja} | {int(r.n)} | "
            f"{r.median:.2f} {r.unit} | {r.q25:.2f} 〜 {r.q75:.2f} | "
            f"{r.rho_with_duration:+.3f} |"
        )
    lines += [
        "",
        "## 図の元データ",
        "",
        "`値_課題別/特徴名.csv` に、行=参加者・列=課題 の生の値を置いてある。"
        "上の ρ も散布図もこの表だけから再現できる"
        "（空欄はその課題の区間が無い、または値が取れなかった人）。",
        "",
        "## 収録物",
        "",
        "| ファイル | 中身 |",
        "|---|---|",
        "| `summary.csv` | 特徴ごとの平均 ρ と ICC |",
        "| `pairwise.csv` | 課題ペアごとの ρ と n |",
        "| `levels.csv` | 課題ごとの中央値・四分位・課題長との ρ |",
        "| `図_課題間相関.png` | 特徴ごとの 4×4 相関行列（一覧） |",
        "| `図_個別/特徴名.png` | 同じ行列を特徴ごとに1枚ずつ |",
        "| `図_散布/特徴名.png` | 課題ペアごとの散布図（ρ の中身が見える形） |",
        "| `値_課題別/特徴名.csv` | 図の元になる人ごとの値（行=人、列=課題） |",
        "| `課題間類似度.md` | この文書 |",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
