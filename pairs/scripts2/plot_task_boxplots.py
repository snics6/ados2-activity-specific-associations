#!/usr/bin/env python
"""Box plot of every feature this design uses, one box per activity.

All ten activities are drawn, with the four the design tests filled in and the
rest left pale, so it is visible where the tested activities sit in the range
the feature covers at all.  Individual participants are drawn on top of each
box: n is around 50 and one feature is exactly zero for more than half of them,
which a box alone would hide.

Writes the values behind the figure as CSV as well, so the plot can be redrawn
from outputs2 without touching outputs/.

    python scripts2/plot_task_boxplots.py
    python scripts2/plot_task_boxplots.py --no-points
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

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
INK_2 = "#52514e"
MUTED = "#8a8983"
GRID = "#e5e4e0"
SURFACE = "#fcfcfb"
USED_COLOR = "#2a78d6"
REST_COLOR = "#a9a8a2"

ALL_TASKS = tuple(range(1, 11))
DESIGN_TASKS = (3, 4, 6, 7)  # the activities the frozen designs test
# Which family of features to draw.  "chain" is the set the first design used;
# "speakerfree" is the set that survived the speaker audit.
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


def rgba(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return (r, g, b, alpha)


def jitter(x: np.ndarray, seed: int, spread: float = 0.13) -> np.ndarray:
    """Vertical jitter, wider where values collide so ties stay countable."""
    rng = np.random.default_rng(seed)
    if x.size == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    width = (hi - lo) or 1.0
    idx = np.clip(((x - lo) / width * 60).astype(int), 0, 59)
    out = np.zeros(len(x))
    for b in np.unique(idx):
        members = np.flatnonzero(idx == b)
        scale = spread * min(1.0, 0.25 + 0.15 * len(members))
        out[members] = rng.uniform(-scale, scale, len(members))
    return out


def long_values(feature: str, table: pd.DataFrame, cohort: list[str]) -> pd.DataFrame:
    """One row per (participant, activity) with a finite value."""
    ids = {str(x) for x in cohort}
    d = table[table["participant_id"].astype(str).isin(ids)].copy()
    d["participant_id"] = d["participant_id"].astype(str)
    d["value"] = pd.to_numeric(d[feature], errors="coerce")
    d = d[d["value"].notna() & d["task_id"].isin(ALL_TASKS)]
    return pd.DataFrame(
        {
            "participant_id": d["participant_id"].to_numpy(),
            "task": d["task_id"].to_numpy(),
            "task_ja": [TASK_JA[t] for t in d["task_id"]],
            "feature": feature,
            "value": d["value"].to_numpy(),
        }
    )


def draw_panel(ax, sub: pd.DataFrame, feature_ja: str, unit: str, points: bool) -> None:
    """Horizontal boxes, first activity on top."""
    values = [sub.loc[sub["task"] == t, "value"].to_numpy(float) for t in ALL_TASKS]
    pos = list(range(len(ALL_TASKS), 0, -1))
    bp = ax.boxplot(
        [v if v.size else np.array([np.nan]) for v in values],
        positions=pos,
        orientation="horizontal",
        widths=0.5,
        patch_artist=True,
        showfliers=not points,
        medianprops={"color": INK, "linewidth": 2.0},
        whiskerprops={"color": INK_2, "linewidth": 1.1},
        capprops={"color": INK_2, "linewidth": 1.1},
        flierprops={
            "marker": "o",
            "markersize": 4,
            "markerfacecolor": rgba(REST_COLOR, 0.6),
            "markeredgecolor": "none",
        },
    )
    for patch, t in zip(bp["boxes"], ALL_TASKS):
        color = USED_COLOR if t in DESIGN_TASKS else REST_COLOR
        patch.set_facecolor(rgba(color, 0.22 if t in DESIGN_TASKS else 0.12))
        patch.set_edgecolor(color)
        patch.set_linewidth(1.4 if t in DESIGN_TASKS else 1.0)
    if points:
        for v, p, t in zip(values, pos, ALL_TASKS):
            if not v.size:
                continue
            color = USED_COLOR if t in DESIGN_TASKS else REST_COLOR
            ax.scatter(
                v,
                p - 0.29 + jitter(v, seed=t, spread=0.11),
                s=13,
                facecolor=rgba(color, 0.55),
                edgecolors="none",
                zorder=3,
            )
    ax.set_yticks(
        pos,
        [
            f"{t} {TASK_JA[t]}" + ("" if t in DESIGN_TASKS else "（設計外）")
            for t in ALL_TASKS
        ],
        fontsize=9,
    )
    for lbl, t in zip(ax.get_yticklabels(), ALL_TASKS):
        lbl.set_color(INK_2 if t in DESIGN_TASKS else MUTED)
    ax.set_xlabel(f"{feature_ja}（{unit}）", fontsize=9.5, color=INK_2)
    ax.set_title(feature_ja, fontsize=11, color=INK, pad=8)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=INK_2, labelsize=9)


def summary_table(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["feature", "task", "task_ja"])["value"]
    out = g.agg(
        n="size",
        median="median",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
        min="min",
        max="max",
        frac_zero=lambda s: float((s == 0).mean()),
    ).reset_index()
    return out.sort_values(["feature", "task"])


def report_md(summary: pd.DataFrame) -> str:
    lines = [
        "# 今回使った特徴量の課題ごとの分布",
        "",
        "設計で使った5つの特徴を、ADOS-2 Module 2 の**10課題すべて**で取り出し、"
        "箱ひげ図にした。設計が検定に使ったのは 3 共同注意 / 4 実演 / 6 本のストーリーの説明 / "
        "7 自由遊び の4つで、図では濃い色、残りの6課題は薄い灰色で描いてある"
        "（検定していない参考値）。",
        "",
        "箱＝四分位範囲（真ん中50%が入る幅）、太線＝中央値、ひげ＝1.5×四分位範囲、"
        "点＝1人ぶんの値（箱の下に重ねてある）。",
        "",
        "## 課題ごとの数値",
        "",
        "| 特徴 | 課題 | n | 中央値 | 四分位範囲 | 最小〜最大 | 値が0の人の割合 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
        mark = "" if r.task in DESIGN_TASKS else "（設計外）"
        lines.append(
            f"| {r.feature} | {r.task} {r.task_ja}{mark} | {int(r.n)} | "
            f"{r.median:.2f} | {r.q25:.2f} 〜 {r.q75:.2f} | "
            f"{r.min:.2f} 〜 {r.max:.2f} | {r.frac_zero * 100:.0f}% |"
        )
    lines += [
        "",
        "## 収録物",
        "",
        "| ファイル | 中身 |",
        "|---|---|",
        "| `値_長形式.csv` | 図の元データ。1行＝1人×1課題（`participant_id, task, task_ja, feature, value`） |",
        "| `値_特徴別/特徴名.csv` | 同じ値を 行=人・列=課題 に並べ替えたもの |",
        "| `要約.csv` | 下の表と同じ内容（中央値・四分位・0の割合） |",
        "| `図_箱ひげ.png` | 5特徴を並べた箱ひげ図 |",
        "| `図_個別/特徴名.png` | 同じ図を特徴ごとに1枚ずつ |",
        "| `課題別分布.md` | この文書 |",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=sorted(FEATURE_SETS), default="speakerfree")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-points", dest="points", action="store_false")
    args = ap.parse_args()
    global FEATURES
    FEATURES = FEATURE_SETS[args.features]
    if args.out is None:
        suffix = "" if args.features == "chain" else f"_{args.features}"
        args.out = ados_config.OUTPUTS2 / f"feature_distributions{suffix}"
    use_japanese_font()

    dyn = load_features()
    win = pd.read_csv(DEFAULT_WINDOWS)
    win["participant_id"] = win["participant_id"].astype(str)
    cohort = load_cohort()
    tables = {"dynamics": dyn, "windows": win}

    longs = {f: long_values(f, tables[t], cohort) for f, _ja, t, _u in FEATURES}
    long = pd.concat(longs.values(), ignore_index=True)
    summary = summary_table(long)

    args.out.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.out / "値_長形式.csv", index=False)
    summary.to_csv(args.out / "要約.csv", index=False)
    value_dir = args.out / "値_特徴別"
    value_dir.mkdir(parents=True, exist_ok=True)
    for feature, _ja, _t, _u in FEATURES:
        m = longs[feature].pivot_table(
            index="participant_id", columns="task", values="value"
        )
        m = m.reindex(columns=list(ALL_TASKS))
        m.columns = [f"task{t}_{TASK_JA[t]}" for t in ALL_TASKS]
        m.to_csv(value_dir / f"{feature}.csv", index_label="participant_id")

    fig, axes = plt.subplots(1, len(FEATURES), figsize=(4.6 * len(FEATURES), 7.6))
    fig.patch.set_facecolor(SURFACE)
    for k, (ax, (feature, feature_ja, _t, unit)) in enumerate(
        zip(np.atleast_1d(axes), FEATURES)
    ):
        ax.set_facecolor(SURFACE)
        draw_panel(ax, longs[feature], feature_ja, unit, args.points)
        if k:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
    sub = "箱＝四分位範囲、太線＝中央値、ひげ＝1.5×IQR、点＝1人"
    fig.suptitle(
        f"今回使った特徴量の課題ごとの分布（濃い色＝設計が検定した4課題）\n{sub}",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = args.out / "図_箱ひげ.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)

    single_dir = args.out / "図_個別"
    single_dir.mkdir(parents=True, exist_ok=True)
    for feature, feature_ja, _t, unit in FEATURES:
        fig, ax = plt.subplots(figsize=(7.4, 5.6))
        fig.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)
        draw_panel(ax, longs[feature], feature_ja, unit, args.points)
        fig.tight_layout()
        fig.savefig(single_dir / f"{feature}.png", dpi=160, facecolor=SURFACE)
        plt.close(fig)

    (args.out / "課題別分布.md").write_text(report_md(summary), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
