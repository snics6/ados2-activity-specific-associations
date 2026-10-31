#!/usr/bin/env python
"""Negative control: read every feature off every activity, matched or not.

Runs the 12-cell grid in ados_pre.design_control, writes the numbers, the point
data behind the figures, a heat map, a scatter grid and a Markdown report.

Everything is two-sided and uncorrected; see design_control.py for why.

    python -u scripts2/run_exp2_control.py
    python -u scripts2/run_exp2_control.py --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import comb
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
    TARGETS,
    apply_target_y,
    load_cohort,
    load_features,
    load_labels,
)
from ados_pre.confirm import boot_ci, perm_test_one_sided  # noqa: E402
from ados_pre.design import ALPHA, N_BOOT, N_PERM, SEED_BOOT, SEED_PERM  # noqa: E402
from ados_pre import design_control  # noqa: E402
from ados_pre import design_control_speakerfree  # noqa: E402

# Which grid to run. The speaker-free variant is the same argument over the
# features that survived the speaker audit; --design picks one and rebinds the
# names below, which are read inside functions rather than at import time.
DESIGNS = {
    "chain": design_control,
    "speakerfree": design_control_speakerfree,
}
FEATURES = design_control.FEATURES
NULL_MAX_ABS_RHO = design_control.NULL_MAX_ABS_RHO
OUT_DIR = design_control.OUT_DIR
TASKS = design_control.TASKS
cells = design_control.cells
design_hash = design_control.design_hash
design_payload = design_control.design_payload


def use_design(name: str) -> None:
    """Point the module-level names at the chosen design."""
    mod = DESIGNS[name]
    g = globals()
    for attr in (
        "FEATURES",
        "NULL_MAX_ABS_RHO",
        "OUT_DIR",
        "TASKS",
        "cells",
        "design_hash",
        "design_payload",
    ):
        g[attr] = getattr(mod, attr)


JP_FONTS = ados_config.JA_FONTS  # fonts with kana, from the config
MATCH_COLOR = "#2a78d6"
MISS_COLOR = "#898781"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
TARGET_COLUMN = {t["name"]: t["column"] for t in TARGETS}


def use_japanese_font() -> None:
    for p in JP_FONTS:
        if Path(p).exists():
            font_manager.fontManager.addfont(p)
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=p
            ).get_name()
            return
    print("  警告: 日本語フォントが見つからない。図のラベルが豆腐になる")


def cell_seed(base: int, key: str) -> int:
    return base + sum(ord(ch) for ch in key)


def cell_points(c: dict, tables: dict, lab, cohort):
    table = tables[c["table"]]
    ids = {str(x) for x in cohort}
    d = table[
        (table["task_id"] == c["task"]) & table["participant_id"].astype(str).isin(ids)
    ]
    pids = d["participant_id"].astype(str)
    x = pd.to_numeric(d[c["feature"]], errors="coerce").to_numpy(dtype=float)
    y = apply_target_y(lab.reindex(pids)[TARGET_COLUMN[c["target"]]]).to_numpy(
        dtype=float
    )
    ok = np.isfinite(x) & np.isfinite(y)
    return pids.to_numpy()[ok], x[ok], y[ok]


def two_sided_p(x, y, n_perm: int, seed: int) -> tuple[float, float]:
    """Spearman rho and the share of permuted nulls at least as large in size."""
    rho, _p1, null = perm_test_one_sided(x, y, +1, n_perm, seed)
    n_ge = int((np.abs(null) >= abs(rho) - 1e-12).sum())
    return rho, (1.0 + n_ge) / (n_perm + 1.0)


def rank_check(df: pd.DataFrame) -> tuple[int, int, float, list[str]]:
    """Does each feature rank its own activity top on |rho|?

    For a feature matched to k of the 4 activities, the matched ones taking the
    top k places has probability 1 / C(4, k) if the feature said the same thing
    in every activity.  Returns how many features managed it, and what the
    chance of *all* of them managing it would have been.
    """
    p_all, n_hit, notes = 1.0, 0, []
    for feature, feature_ja, _t, _u, matched_tasks in FEATURES:
        sub = df[df["feature"] == feature].sort_values("abs_rho", ascending=False)
        k = len(matched_tasks)
        hit = set(sub.head(k)["task"]) == set(matched_tasks)
        n_hit += int(hit)
        p_all *= 1.0 / comb(len(TASKS), k)
        order = " > ".join(
            f"{r.task_ja}{'★' if r.matched else ''} {r.abs_rho:.3f}"
            for r in sub.itertuples()
        )
        notes.append(
            f"| {feature_ja} | {order} | {'○' if hit else '×'} | "
            f"1/{comb(len(TASKS), k)} |"
        )
    return n_hit, len(FEATURES), p_all, notes


def heat_figure(df: pd.DataFrame, out: Path) -> None:
    feats = [f[0] for f in FEATURES]
    labels_f = [f[1] for f in FEATURES]
    mat = np.full((len(feats), len(TASKS)), np.nan)
    for r in df.itertuples():
        mat[feats.index(r.feature), [t for t, _ in TASKS].index(r.task)] = r.rho
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    im = ax.imshow(mat, vmin=-0.5, vmax=0.5, cmap="RdBu_r")
    ax.set_xticks(range(len(TASKS)), [f"{t} {ja}" for t, ja in TASKS], fontsize=9.5)
    ax.set_yticks(range(len(feats)), labels_f, fontsize=9.5)
    for r in df.itertuples():
        i = feats.index(r.feature)
        j = [t for t, _ in TASKS].index(r.task)
        ax.text(
            j,
            i,
            f"{r.rho:+.3f}" + ("\n★" if r.matched else ""),
            ha="center",
            va="center",
            fontsize=9.5,
            color="#111" if abs(r.rho) < 0.35 else "white",
        )
        if r.matched:
            ax.add_patch(
                plt.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=INK,
                    linewidth=2.2,
                )
            )
    fig.colorbar(im, ax=ax, shrink=0.8, label="順位相関 ρ（SAスコアとの）")
    ax.set_title(
        "★＝プロトコルが指す組み合わせ（枠つき）。ほかは意図的に外した組み合わせ",
        fontsize=10.5,
        color=INK,
        pad=10,
    )
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def draw_scatter(ax, c: dict, r: pd.Series, x, y, rng, title_size=10.0) -> None:
    color = MATCH_COLOR if c["matched"] else MISS_COLOR
    ax.scatter(
        x,
        y + rng.uniform(-0.18, 0.18, size=y.size),
        s=30,
        color=color,
        alpha=0.75,
        linewidths=0.8,
        edgecolors="white",
        zorder=3,
    )
    tag = "★プロトコルの組" if c["matched"] else "外した組"
    ax.set_title(
        f"{c['task_ja']} × {c['feature_ja']}（{tag}）\n"
        f"ρ={r['rho']:+.3f}　p={r['p_two_sided']:.4f}　n={int(r['n'])}",
        fontsize=title_size,
        color=INK,
        pad=8,
    )
    ax.set_xlabel(f"{c['feature_ja']}（{c['unit']}）", fontsize=9, color=MUTED)
    ax.set_ylabel("SA スコア", fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=8.5)


def scatter_figures(grid, df, tables, lab, cohort, out: Path, single_dir: Path) -> None:
    fig, axes = plt.subplots(
        len(FEATURES), len(TASKS), figsize=(4.4 * len(TASKS), 3.9 * len(FEATURES))
    )
    single_dir.mkdir(parents=True, exist_ok=True)
    for ax, c in zip(axes.ravel(), grid):
        r = df[(df["feature"] == c["feature"]) & (df["task"] == c["task"])].iloc[0]
        _pids, x, y = cell_points(c, tables, lab, cohort)
        draw_scatter(ax, c, r, x, y, np.random.default_rng(0))
        f2, a2 = plt.subplots(figsize=(6.0, 4.8))
        draw_scatter(a2, c, r, x, y, np.random.default_rng(0), title_size=11.0)
        f2.tight_layout()
        f2.savefig(
            single_dir / f"課題{c['task']}_{c['feature']}.png",
            dpi=160,
            facecolor=SURFACE,
        )
        plt.close(f2)
    fig.suptitle(
        "行＝特徴、列＝課題。青＝プロトコルが指す組み合わせ、灰＝意図的に外した組み合わせ",
        fontsize=13,
        color=INK,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def interpretation(df: pd.DataFrame) -> list[str]:
    """What the grid settles and what it does not, read off the grid itself.

    Written from the numbers rather than from a fixed list of cells, so the same
    function serves both the chain design and the speaker-free one.
    """
    matched, miss = df[df["matched"]], df[~df["matched"]]
    strong_miss = miss[miss["abs_rho"] >= 0.2].sort_values("abs_rho", ascending=False)
    ratio = matched["abs_rho"].mean() / miss["abs_rho"].mean()

    # Per feature: how far the matched activity stands above the others.
    spec = []
    for feature, g in df.groupby("feature"):
        m, o = g[g["matched"]], g[~g["matched"]]
        if m.empty or o.empty:
            continue
        spec.append(
            {
                "feature_ja": m.iloc[0]["feature_ja"],
                "matched_ja": "・".join(m["task_ja"]),
                "matched_rho": float(m["abs_rho"].max()),
                "other_lo": float(o["abs_rho"].min()),
                "other_hi": float(o["abs_rho"].max()),
                "gap": float(m["abs_rho"].max() - o["abs_rho"].max()),
            }
        )
    spec.sort(key=lambda r: -r["gap"])

    lines = [
        "## この結果をどう読むか",
        "",
        "**1. 全体の開き。**"
        f"設計どおりの組の \\|ρ\\| は平均 {matched['abs_rho'].mean():.3f}、"
        f"外した組は平均 {miss['abs_rho'].mean():.3f} で、およそ {ratio:.1f} 倍の開きがある。"
        + (
            "課題と特徴の組を入れ替えると関係はおおむね消える。"
            if ratio >= 1.5
            else "ただし開きは小さく、入れ替えても関係が残る特徴がある。"
        ),
        "",
    ]
    if len(strong_miss):
        lines += [
            f"**2. 外した組のうち {len(strong_miss)} つは消えなかった。**"
            + "".join(
                f"「{r.task_ja} × {r.feature_ja}」は ρ={r.rho:+.3f}"
                f"（p={r.p_two_sided:.4f}）。"
                for r in strong_miss.itertuples()
            )
            + "**この分だけ「課題ごとに見るべき特徴が違う」は全面的には成り立たない。**",
            "",
        ]
    else:
        lines += [
            "**2. 外した組はすべて \\|ρ\\| < 0.2 に収まった。**"
            "入れ替えた組み合わせで残る関係は見当たらない。",
            "",
        ]
    lines += ["**3. 特徴ごとに見ると、課題固有の度合いは揃っていない。**", ""]
    for r in spec:
        lines.append(
            f"- 「{r['feature_ja']}」は {r['matched_ja']} で \\|ρ\\|={r['matched_rho']:.3f}、"
            f"ほかの課題では {r['other_lo']:.3f} 〜 {r['other_hi']:.3f}"
            + ("（**課題固有**）" if r["gap"] >= 0.1 else "（差ははっきりしない）")
        )
    lines += [
        "",
        "**まとめ**：この対照実験は「課題ごとに見るべき特徴が違う」を"
        + (
            "支持する。"
            if ratio >= 1.5 and not len(strong_miss)
            else "**特徴によっては支持し、別の特徴では支持しない**。"
        )
        + "差の出方が特徴ごとに違うこと自体が読みどころである。",
        "",
    ]
    return lines


def report_md(
    df: pd.DataFrame,
    payload: dict,
    notes: list[str],
    rank: tuple[int, int, float],
) -> str:
    n_hit, n_feat, p_all = rank
    matched = df[df["matched"]]
    miss = df[~df["matched"]]
    n_sig_miss = int((miss["p_two_sided"] < ALPHA).sum())
    n_null_miss = int(miss["null_ok"].sum())
    lines = [
        "# 外した組み合わせでは効かないことの確認（対照実験）",
        "",
        f"設計ハッシュ `{payload['design_hash']}`",
        "",
        "## ねらい",
        "",
        payload["rationale"],
        "",
        "**プロトコル用紙に照らせば意味を持たないはずの組み合わせ**を意図的に作り、"
        "そこで関係が出ないことを確かめる。"
        f"{len(FEATURES)}特徴 × {len(TASKS)}課題 = {len(df)}セルのうち、"
        f"{len(matched)}セルが設計どおりの組（★）、{len(miss)}セルが外した組である。",
        "",
        "## 読むときの注意",
        "",
        "- **「有意でない」ことは「関係が無い」ことの証明にはならない。**"
        "この人数（n≈50）では、本物の ρ=0.25 程度でもふつう有意にならない。"
        f"そこで各セルは「95%区間が0をまたぎ、かつ \\|ρ\\| < {NULL_MAX_ABS_RHO}」"
        "という基準で「ほとんど何も言っていない」と判定する。",
        "- **外した組にBH補正はかけていない。**検定の本数を増やすほど有意になりにくくなり、"
        "それは「外した組では効かない」という主張に都合がよい方向だからである。"
        "補正なしのほうが、外した組にとって有利（＝この主張に厳しい）判定になる。",
        "- 外した組も向きは予想していないので、p 値はすべて両側である。",
        "",
        "## 結果のまとめ",
        "",
        f"- 設計どおりの組（★{len(matched)}セル）の \\|ρ\\| の平均は "
        f"**{matched['abs_rho'].mean():.3f}**"
        f"（{matched['abs_rho'].min():.3f} 〜 {matched['abs_rho'].max():.3f}）。",
        f"- 外した組（{len(miss)}セル）の \\|ρ\\| の平均は "
        f"**{miss['abs_rho'].mean():.3f}**"
        f"（{miss['abs_rho'].min():.3f} 〜 {miss['abs_rho'].max():.3f}）。",
        f"- 外した組のうち、補正なしで p<{ALPHA} に達したのは **{n_sig_miss}/{len(miss)} セル**。",
        f"- 外した組のうち、上の基準で「ほとんど何も言っていない」と判定できたのは "
        f"**{n_null_miss}/{len(miss)} セル**。",
        "",
        "## 特徴ごとに、どの課題がいちばん効いたか",
        "",
        "特徴を固定して4課題を \\|ρ\\| の大きい順に並べたもの。★が設計どおりの課題。"
        "その特徴がどの課題でも同じことを言うなら、★が先頭に来るかどうかは運次第である。",
        "",
        "| 特徴 | \\|ρ\\| の大きい順 | ★が上位を占めたか | 偶然そうなる確率 |",
        "|---|---|---|---|",
        *notes,
        "",
        f"**{n_feat}特徴のうち {n_hit} 特徴で★が上位を占めた。**"
        + (
            f"3特徴すべてで起きる確率は、特徴どうしが独立なら {p_all:.4f}"
            f"（約 1/{round(1 / p_all)}）である。"
            if n_hit == n_feat
            else "すべてで起きたわけではない。したがって"
            f"「3特徴とも上位」を前提にした確率（{p_all:.4f}）は当てはまらない。"
            "×がついた特徴は、設計が指した課題より強く出た課題が別にあるということである。"
        )
        + "特徴は別々の測定なのでおおむね独立と見てよいが、"
        "同じ人・同じコホートである以上、厳密な検定ではなく目安として読むこと。",
        "",
        *interpretation(df),
        f"## {len(df)}セルの数値",
        "",
        "| 組 | 課題 | 特徴 | n | ρ | \\|ρ\\| | p（両側） | 95%区間 | ほぼ0と言えるか |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.sort_values(["feature", "task"]).itertuples():
        lines.append(
            f"| {'★設計どおり' if r.matched else '外した組'} | {r.task} {r.task_ja} | "
            f"{r.feature_ja}<br>`{r.feature}` | {int(r.n)} | **{r.rho:+.3f}** | "
            f"{r.abs_rho:.3f} | {r.p_two_sided:.4f} | "
            f"{r.ci_lo:+.3f} 〜 {r.ci_hi:+.3f} | {'○' if r.null_ok else '×'} |"
        )
    lines += [
        "",
        "## 手続き",
        "",
        f"- {payload['primary_readout']}（並べ替え {payload['n_perm']} 回）",
        f"- 多重比較の補正: {payload['correction']}",
        f"- 区間: {payload['interval']}（ブートストラップ {payload['n_boot']} 回）",
        f"- 判定規則: {payload['null_rule']}",
        f"- コホート: {payload['cohort']}　課題区間: {payload['task_segments']}",
        "",
        "## 収録物",
        "",
        "| ファイル | 中身 |",
        "|---|---|",
        "| `cells.csv` | 12セルの全数値 |",
        "| `points.csv` | 散布図の点そのもの（人ごとの特徴値と SA スコア） |",
        "| `design.json` | この対照実験の設計 |",
        "| `図_行列.png` | 3特徴 × 4課題 の ρ 一覧（★に枠） |",
        "| `図_12セル.png` | 12セルの散布図 |",
        "| `図_個別/課題N_特徴名.png` | 同じ散布図を1セル1枚 |",
        "| `結果.md` | この文書 |",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=sorted(DESIGNS), default="speakerfree")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    use_design(args.design)
    if args.out is None:
        args.out = OUT_DIR
    if args.smoke:
        args.n_perm = min(args.n_perm, 200)
        args.n_boot = min(args.n_boot, 200)
        if args.out == OUT_DIR:
            args.out = ados_config.OUTPUTS2 / "_smoke" / OUT_DIR.name
    use_japanese_font()

    t0 = time.time()
    dyn = load_features()
    win = pd.read_csv(DEFAULT_WINDOWS)
    win["participant_id"] = win["participant_id"].astype(str)
    tables = {"dynamics": dyn, "windows": win}
    lab = load_labels()
    cohort = load_cohort()

    grid = cells()
    rows, pts = [], []
    for c in grid:
        key = f"{c['target']}_{c['task']}_{c['feature']}"
        pids, x, y = cell_points(c, tables, lab, cohort)
        rho, p2 = two_sided_p(x, y, args.n_perm, cell_seed(SEED_PERM, key))
        lo, hi, _n_ok = boot_ci(x, y, args.n_boot, cell_seed(SEED_BOOT, key), ALPHA)
        rows.append(
            {
                **{
                    k: c[k]
                    for k in ("feature", "feature_ja", "task", "task_ja", "matched")
                },
                "n": len(x),
                "rho": rho,
                "abs_rho": abs(rho),
                "p_two_sided": p2,
                "ci_lo": lo,
                "ci_hi": hi,
                "null_ok": bool(lo <= 0.0 <= hi and abs(rho) < NULL_MAX_ABS_RHO),
            }
        )
        pts.append(
            pd.DataFrame(
                {
                    "participant_id": pids,
                    "task": c["task"],
                    "task_ja": c["task_ja"],
                    "feature": c["feature"],
                    "feature_ja": c["feature_ja"],
                    "matched": c["matched"],
                    "x": x,
                    "target": c["target"],
                    "y": y,
                }
            )
        )
        print(
            f"  {'★' if c['matched'] else ' '} task{c['task']:>3} "
            f"{c['feature']:<32} n={len(x):>3} rho={rho:+.3f} p={p2:.4f}"
        )
    df = pd.DataFrame(rows)
    points = pd.concat(pts, ignore_index=True)
    n_hit, n_feat, p_all, notes = rank_check(df)

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "cells.csv", index=False)
    points.to_csv(args.out / "points.csv", index=False)
    payload = design_payload()
    payload["design_hash"] = design_hash()
    payload["n_perm"] = args.n_perm
    payload["n_boot"] = args.n_boot
    payload["seconds"] = round(time.time() - t0, 1)
    (args.out / "design.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    heat_figure(df, args.out / "図_行列.png")
    scatter_figures(
        grid, df, tables, lab, cohort, args.out / "図_12セル.png", args.out / "図_個別"
    )
    (args.out / "結果.md").write_text(
        report_md(df, payload, notes, (n_hit, n_feat, p_all)), encoding="utf-8"
    )

    print()
    print(
        df[["matched", "task_ja", "feature_ja", "n", "rho", "p_two_sided", "null_ok"]]
        .sort_values(["feature_ja", "task_ja"])
        .to_string(index=False)
    )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
