"""Figure 10 of the manuscript (the broad set: span x block), redrawn at print size (2026-10-27).

Reads the saved results of frontiers_map_v2.py (gen3/frontiers/work/gen3_v1/map/cells.tsv); nothing is recomputed. The
content is that of the heat map frontiers_map_v2.py writes (map/heatmap.png): one entry per span (the union of the
activities, then the ten activities) and block of features (child M/F/V, examiner M/F/V, dyad I, covariates only), the
out-of-sample Spearman correlation rho_cv of the nested cross-validated ridge regression. Changes from that heat map:
English labels (it had Japanese activity names), text of at least 8 pt at the final size (7.0 in wide, the text width
of the Frontiers class, included at \\textwidth), no title (the caption carries it), and the colour scale and font of
Figure 9 (gen3/frontiers/code/2_analysis/paper/make_figures.py, grid). 2026-10-29: the child-examiner pair is labelled
the dyad (二者), and the Japanese name of activity 6 is 絵本の語り as in the text. v2 (2026-12-15): the union row is
活動の和 as in the text, and the entries are read at full precision (see load()). v2 (2026-12-19): the union row is
labelled "Ten activities pooled" (10 の活動の合算), the term the text uses for this span.

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/make_fig_broadset_map.py [--lang en ja] [--out-dir DIR]
Outputs: <out-dir>/fig7_map.png (English) and fig7_map_ja.png (Japanese); default gen3/frontiers/paper/latex/figures_v2/
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import ANALYSIS_DIR, FIGURES_OUT, GEN3_ROOT  # noqa: E402

CELLS = ANALYSIS_DIR / "map" / "cells.tsv"
OUT = FIGURES_OUT                            # $ADOS_ROOT/paper/figures
SPANS = ["tasks_union"] + [f"task{k:02d}" for k in range(1, 11)]
BLOCKS = ["child_M", "child_F", "child_V", "examiner_M", "examiner_F", "examiner_V", "I", "covariates_only"]
INK, MUTED = "#1f2328", "#5b6570"
COOL, WARM = "#2f6f9f", "#c2582f"            # the two colours of Figure 9 (make_figures.py)
TXT = {
    "en": {"rows": ["Ten activities pooled", "1  Construction task", "2  Make-believe play", "3  Joint attention",
                    "4  Demonstration task", "5  Picture description", "6  Book story", "7  Free play", "8  Birthday party",
                    "9  Snack", "10  Routine with objects"],
           "top": ["Child", "Examiner", "Dyad", "Covariates\nonly"], "fam": ["Movement", "Face", "Voice"],
           "cbar": "Out-of-sample Spearman ρ"},
    "ja": {"rows": ["10 の活動の合算", "1  構成課題", "2  ごっこ遊び", "3  共同注意への応答", "4  実演課題", "5  絵の説明",
                    "6  絵本の語り", "7  自由遊び", "8  お誕生日ごっこ", "9  おやつ", "10  物を使った日課の予期"],
           "top": ["子ども", "検査者", "二者", "共変量\nのみ"], "fam": ["動き", "顔", "声"],
           "cbar": "交差検証の Spearman ρ"},
}


def setup(lang: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams.update({"font.size": 8.5, "font.weight": "bold", "axes.labelweight": "bold", "axes.unicode_minus": False,
                         "font.family": "sans-serif"})
    if lang == "ja":
        for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
            font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    return plt


def load() -> np.ndarray:
    """v2: full-precision values from observed.json. cells.tsv holds them rounded to 3 decimals, and rounding those again
    to 2 put 8 of the 88 entries 0.01 off (e.g. 0.2052 -> 0.205 -> +0.20); Supplementary Table S9 has the correct ones."""
    import json
    M = np.full((len(SPANS), len(BLOCKS)), np.nan)
    for c in json.loads((ANALYSIS_DIR / "map" / "observed.json").read_text(encoding="utf-8"))["cells"]:
        M[SPANS.index(c["span"]), BLOCKS.index(c["block"])] = float(c["rho_cv"])
    return M


def draw(lang: str, out: Path) -> None:
    plt = setup(lang)
    from matplotlib.colors import LinearSegmentedColormap
    t = TXT[lang]
    M = load()
    cmap = LinearSegmentedColormap.from_list("bo", [COOL, "#eceff1", WARM])
    W, H = 7.0, 3.0                                    # inches; the entries are 0.6 x 0.205 in
    left, cw, rh, bottom = 1.95, 0.6, 0.205, 0.06
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, len(BLOCKS) * cw / W, len(SPANS) * rh / H])
    im = ax.imshow(M, cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto", interpolation="nearest")
    ax.set_xlim(-0.5, len(BLOCKS) - 0.5); ax.set_ylim(len(SPANS) - 0.5, -0.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8.5,
                        color=("white" if abs(v) >= 0.36 else INK))
    # white rules: thin between all entries, thick after the union row and between the persons
    for j in range(len(BLOCKS) + 1):
        ax.axvline(j - 0.5, color="white", lw=(3.0 if j in (3, 6, 7) else 1.0))
    for i in range(len(SPANS) + 1):
        ax.axhline(i - 0.5, color="white", lw=(3.0 if i == 1 else 1.0))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks(range(len(SPANS)))
    ax.set_yticklabels(t["rows"], fontsize=8); ax.tick_params(axis="y", length=0, pad=4)
    # two-level column header above the entries (data units: one row = 0.205 in)
    y_fam, y_top = -0.5 - 0.55, -0.5 - 1.75
    for g, (j0, j1) in enumerate(((0, 2), (3, 5), (6, 6), (7, 7))):
        y = y_top if g < 2 else (y_top + y_fam) / 2
        ax.text((j0 + j1) / 2, y, t["top"][g], ha="center", va="center", fontsize=8.5, color=INK, clip_on=False,
                linespacing=1.0)
        if g < 2:
            ax.plot([j0 - 0.42, j1 + 0.42], [y_top + 0.55, y_top + 0.55], "-", color=MUTED, lw=0.8, clip_on=False)
            for k in range(3):
                ax.text(j0 + k, y_fam, t["fam"][k], ha="center", va="center", fontsize=8, color=INK, clip_on=False)
    # the colour scale in the empty corner above the row labels
    cax = fig.add_axes([0.32 / W, (H - 0.36) / H, 1.25 / W, 0.075 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.6, 0, 0.6])
    cb.ax.set_xticklabels(["−0.6", "0", "+0.6"], fontsize=8)
    cb.ax.tick_params(length=2, pad=1.5)
    cb.outline.set_visible(False)
    cax.set_title(t["cbar"], fontsize=8, fontweight="bold", pad=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=["en", "ja"], choices=["en", "ja"])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    for lang in a.lang:
        draw(lang, a.out_dir / ("fig7_map.png" if lang == "en" else "fig7_map_ja.png"))


if __name__ == "__main__":
    main()
