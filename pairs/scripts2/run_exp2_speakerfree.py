#!/usr/bin/env python
"""Run the speaker-free design: five cells, none of them reading a speaker label.

Same machinery as run_exp2_initiator.py -- one-sided permutation on Spearman
rho in the frozen direction, BH within the family, percentile bootstrap
interval, LOPO sign check -- against the design frozen in
outputs2/design_speakerfree_frozen.json.  The run refuses to start unless that
freeze matches design_speakerfree.py.

Every cell is tested here: the design carries no sign-0 cell, so there is no
null-cell rule to apply and no initiator halves to contrast.

Writes cells.csv, points.csv (one row per participant per cell, for the
figures), run_meta.json, a Markdown summary and the figures.

    python scripts2/freeze_design_speakerfree.py   # first, once
    python -u scripts2/run_exp2_speakerfree.py
    python -u scripts2/run_exp2_speakerfree.py --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    DEFAULT_FEATURES,
    DEFAULT_WINDOWS,
    load_cohort,
    load_features,
    load_labels,
)
from ados_ffm.metrics import bh_fdr  # noqa: E402
from ados_pre.confirm import (  # noqa: E402
    boot_ci,
    cell_xy,
    lopo_sign_check,
    perm_test_one_sided,
    required_rho,
)
from ados_pre.design import ALPHA, N_BOOT, N_PERM, SEED_BOOT, SEED_PERM  # noqa: E402
from ados_pre.design_speakerfree import (  # noqa: E402
    CELLS,
    DEPENDENCIES,
    FREEZE_JSON,
    design_hash,
)

DEFAULT_OUT = ados_config.OUTPUTS2 / "exp2_speakerfree"
WARM, COOL = "#c1543f", "#3f6fa8"
# Installed but not in matplotlib's own list, so register the file rather than
# ask for a family name that resolves to DejaVu and prints tofu.
JP_FONTS = ados_config.JA_FONTS  # fonts with kana, from the config


def use_japanese_font() -> None:
    """Pick a font that has kana, so the figures are not full of tofu."""
    for path in JP_FONTS:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=path
            ).get_name()
            return
    print("  警告: 日本語フォントが見つからない。図のラベルが豆腐になる")


def check_freeze() -> dict:
    """Refuse to run unless the frozen design matches design_speakerfree.py."""
    if not FREEZE_JSON.exists():
        raise SystemExit(
            f"no frozen design at {FREEZE_JSON}\n"
            "run python scripts2/freeze_design_speakerfree.py first"
        )
    frozen = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    if frozen.get("design_hash") != design_hash():
        raise SystemExit(
            f"design_speakerfree.py ({design_hash()}) does not match the freeze "
            f"({frozen.get('design_hash')}, {frozen.get('frozen_at')}).\n"
            "either restore the design or re-freeze deliberately with --force"
        )
    return frozen


def cell_seed(base: int, key: str) -> int:
    """Deterministic per-cell seed (built-in hash() is not stable across runs)."""
    return base + sum(ord(ch) for ch in key)


def panel(ax, x, y, cell, row) -> None:
    col = WARM if row.rho > 0 else COOL
    ax.scatter(
        x,
        y,
        s=24,
        facecolor=col,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.85,
        zorder=3,
    )
    if len(x) > 2:
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(float(np.min(x)), float(np.max(x)), 50)
        ax.plot(xs, a + b * xs, color=col, linewidth=1.4, alpha=0.7, zorder=2)
    mark = "＊" if row.fdr_sig else ""
    ax.set_title(
        f"課題{cell.task} {cell.task_ja}{mark}\n{cell.feature_ja}",
        fontsize=9,
    )
    ax.set_xlabel(cell.feature, fontsize=7)
    ax.set_ylabel("SA", fontsize=8)
    ax.text(
        0.03,
        0.95,
        f"ρ={row.rho:+.3f}  p={row.p_one_sided:.3f}\nq={row.q_fdr:.3f}  n={row.n}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
    )
    ax.grid(alpha=0.25, zorder=0)


def write_md(out: Path, df: pd.DataFrame, frozen: dict, meta: dict) -> None:
    prov = frozen["provenance"]
    lines = [
        "# 話者判定に依存しない5セルの結果",
        "",
        f"設計ハッシュ `{meta['design_hash']}`（凍結 {meta['frozen_at']}）／"
        f"並べ替え {meta['n_perm']} 回・ブートストラップ {meta['n_boot']} 回",
        "",
        f"**BH補正後に通過したのは {meta['n_fdr_sig']} / {meta['n_tested']} セル。**",
        "",
        "| 課題 | 特徴 | 向き | n | ρ | p（片側） | q（BH） | 判定 | 95%区間 | LOPO符号一致 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        arrow = "＋" if r.prereg_sign > 0 else "−"
        lines.append(
            f"| {r.task} {r.task_ja} | {r.feature_ja}<br>`{r.feature}` | {arrow} | {r.n} "
            f"| {r.rho:+.3f} | {r.p_one_sided:.4f} | {r.q_fdr:.4f} "
            f"| {'**○**' if r.fdr_sig else '×'} "
            f"| [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.lopo_sign_matches_prereg_frac:.0%} |"
        )
    lines += [
        "",
        "## 各セルが何に依存するか",
        "",
        "| 特徴 | 話者ラベル | 書き起こしの文字 |",
        "|---|---|---|",
    ]
    for feat, d in DEPENDENCIES.items():
        lines.append(
            f"| `{feat}` | {'必要' if d['speaker_label'] else '**不要**'} "
            f"| {'必要' if d['transcript_text'] else '不要'} |"
        )
    lines += [
        "",
        "## なぜこの設計か",
        "",
        prov["origin"],
        "",
        f"人手検証: {prov['audit']}",
        "",
        "## 読み方",
        "",
        prov["status"],
        "",
    ]
    (out / "結果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_perm = min(args.n_perm, 200)
        args.n_boot = min(args.n_boot, 200)
        if args.out == DEFAULT_OUT:
            args.out = ados_config.OUTPUTS2 / "_smoke" / DEFAULT_OUT.name

    use_japanese_font()
    frozen = check_freeze()
    print(f"frozen design {frozen['design_hash']} ({frozen['frozen_at']})")

    t0 = time.time()
    dyn = load_features()
    win = pd.read_csv(DEFAULT_WINDOWS)
    win["participant_id"] = win["participant_id"].astype(str)
    lab = load_labels()
    cohort = load_cohort()

    rows, point_rows, xy = [], [], {}
    for c in CELLS:
        pids, x, y = cell_xy(c, dyn, win, lab, cohort)
        xy[c.key] = (x, y)
        rho, p, _null = perm_test_one_sided(
            x, y, c.sign, args.n_perm, cell_seed(SEED_PERM, c.key)
        )
        lo, hi, n_ok = boot_ci(x, y, args.n_boot, cell_seed(SEED_BOOT, c.key), ALPHA)
        lopo_rho, sign_frac = lopo_sign_check(x, y, c.sign)
        rows.append(
            {
                "family": c.family,
                "task": c.task,
                "task_ja": c.task_ja,
                "feature": c.feature,
                "feature_ja": c.feature_ja,
                "target": c.target,
                "prereg_sign": c.sign,
                "tested": True,
                "n": len(pids),
                "rho": rho,
                "rho_in_prereg_direction": c.sign * rho,
                "p_one_sided": p,
                "ci_lo": lo,
                "ci_hi": hi,
                "n_boot_used": n_ok,
                "lopo_rho": lopo_rho,
                "lopo_sign_matches_prereg_frac": sign_frac,
                "n_perm": args.n_perm,
                "needs_speaker_label": DEPENDENCIES[c.feature]["speaker_label"],
                "needs_transcript_text": DEPENDENCIES[c.feature]["transcript_text"],
            }
        )
        for pid, xv, yv in zip(pids, x, y):
            point_rows.append(
                {
                    "participant_id": pid,
                    "task": c.task,
                    "task_ja": c.task_ja,
                    "feature": c.feature,
                    "feature_ja": c.feature_ja,
                    "x": float(xv),
                    "target": c.target,
                    "y": float(yv),
                }
            )
        print(
            f"  task{c.task:>3} {c.feature:<32} n={len(pids):>3} "
            f"rho={rho:+.3f} p={p:.4f}"
        )

    df = pd.DataFrame(rows)
    df["q_fdr"] = np.nan
    df["m"] = 0
    for fam, g in df.groupby("family"):
        df.loc[g.index, "q_fdr"] = bh_fdr(g["p_one_sided"].to_numpy(dtype=float))
        df.loc[g.index, "m"] = len(g)
    df["fdr_sig"] = df["q_fdr"] <= ALPHA
    df["required_rho"] = [
        required_rho(int(r.n), int(r.m), ALPHA, sided=1) for r in df.itertuples()
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "cells.csv", index=False)
    pd.DataFrame(point_rows).to_csv(args.out / "points.csv", index=False)
    meta = {
        "design_hash": frozen["design_hash"],
        "frozen_at": frozen["frozen_at"],
        "alpha": ALPHA,
        "n_perm": args.n_perm,
        "n_boot": args.n_boot,
        "correction": "BH within family, all cells tested",
        "n_cells": len(df),
        "n_tested": len(df),
        "n_fdr_sig": int(df["fdr_sig"].sum()),
        "features": str(DEFAULT_FEATURES),
        "windows": str(DEFAULT_WINDOWS),
        "smoke": bool(args.smoke),
        "seconds": round(time.time() - t0, 1),
    }
    (args.out / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_md(args.out, df, frozen, meta)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.0))
    for ax, (c, row) in zip(axes.ravel(), zip(CELLS, df.itertuples())):
        panel(ax, *xy[c.key], c, row)
    axes.ravel()[-1].axis("off")
    fig.suptitle(
        f"話者判定に依存しない5セル（{meta['n_fdr_sig']}/{meta['n_tested']} が BH 通過）",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(args.out / "図_5セル.png", dpi=160, facecolor="#fcfcfb")
    plt.close(fig)

    ind = args.out / "図_個別"
    ind.mkdir(exist_ok=True)
    for c, row in zip(CELLS, df.itertuples()):
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        panel(ax, *xy[c.key], c, row)
        fig.tight_layout()
        fig.savefig(ind / f"課題{c.task}_{c.feature}.png", dpi=160, facecolor="#fcfcfb")
        plt.close(fig)

    show = df[
        [
            "task_ja",
            "feature_ja",
            "prereg_sign",
            "n",
            "rho",
            "p_one_sided",
            "q_fdr",
            "fdr_sig",
            "ci_lo",
            "ci_hi",
        ]
    ]
    print()
    print(show.to_string(index=False))
    print(
        f"\nwrote {args.out}  ({meta['n_fdr_sig']}/{meta['n_tested']} cells passed BH)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
