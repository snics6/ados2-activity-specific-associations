"""Combined figures: the synthetic image of the examiner and the child (Figure 3's source, with the measured elements
drawn in the four modality colours) together with the feature inventory.

  G  photo on top, the modality x person grid (pattern A) below
  H  photo in the centre, one card per modality around it with leader lines to the drawn elements, pair strip below
  I  photo on the left, the stacked bars of feature counts (pattern B) on the right

Usage (repository root): python figures/make_fig_combined.py --pid ID --t SECONDS --image IMAGE [--lang en|ja|both] [--only G H I]
Output: $ADOS_ROOT/paper/figures/feature_modalities/fig_combined_<G-I>_<lang>.png
Release note: used by make_fig_measured_print.py (Figure 2) as a module; the session, the time of the frame and the
synthetic image were fixed in the research copy and are now arguments (no participant data are distributed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import FIGURES_OUT, GEN3_ROOT, participant_output_dir  # noqa: E402
import make_fig_feature_modalities as FM  # noqa: E402

OUT = FIGURES_OUT / "feature_modalities"
IMG: Path | None = None             # the synthetic image drawn on (--image; release: no default)
PID: str | None = None              # the session whose measurements are drawn (--pid)
TSEC: float | None = None           # session time (s) of the frame the image was made from (--t)
W, H = 1920, 1080
SX = 4.0 / 3.0
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
C = FM.COL
TXT = {"en": {"speaking": "speaking", "bubble": "look!", "child": "child", "examiner": "examiner",
              "combined": "Combined across the pair", "title": "What is measured: 55 features in four modalities, for the child, the examiner and the pair"},
       "ja": {"speaking": "発話中", "bubble": "見て！", "child": "子ども", "examiner": "検査者",
              "combined": "2 人の組み合わせ", "title": "何を測るか：4 つのモダリティの 55 特徴を、子ども・検査者・2 人の間について"}}


def load_frame():
    R = np.load(participant_output_dir(PID) / "roles" / f"{PID}_roles_v2.npz")
    D = np.load(participant_output_dir(PID) / "roles_detail" / f"{PID}_roles_detail_v2.npz")
    i = int(np.argmin(np.abs(R["t"] - TSEC)))
    return R, D, i


def draw_photo(ax, lang, R, D, i, label_persons=True):
    """The synthetic image with the measured elements in modality colours; returns anchors in data coordinates."""
    from matplotlib.patches import Rectangle, FancyBboxPatch
    from PIL import Image
    t = TXT[lang]
    px = np.array(Image.open(IMG).convert("RGB").resize((W, H), Image.LANCZOS))
    ax.imshow(px); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    anchors = {}
    for who in ("child", "examiner"):
        k = R[f"{who}_body_kpts"][i].astype(float)
        ok = k[:, 2] > 0.3
        xy = np.column_stack([k[:, 0] * SX, k[:, 1]])
        for p_, q_ in SKELETON:
            if ok[p_] and ok[q_]:
                ax.plot([xy[p_, 0], xy[q_, 0]], [xy[p_, 1], xy[q_, 1]], "-", color=C["body"], lw=3.0, alpha=0.95, solid_capstyle="round")
        ax.plot(xy[ok, 0], xy[ok, 1], "o", color=C["body"], ms=4.5)
        if ok[5] and ok[6] and ok[11] and ok[12]:
            sm, hm = (xy[5] + xy[6]) / 2, (xy[11] + xy[12]) / 2
            ax.plot([sm[0], hm[0]], [sm[1], hm[1]], "--", color="white", lw=2)
            anchors[f"{who}_body"] = hm
        fb = R[f"{who}_face_box"][i]
        if np.all(np.isfinite(fb)) and R[f"{who}_face_score"][i] > 0:
            x0, y0, x1, y1 = fb[0] * SX, fb[1], fb[2] * SX, fb[3]
            pad = 0.25 * (y1 - y0)
            ax.add_patch(Rectangle((x0 - pad, y0 - pad), (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad, fill=False, ec=C["face"], lw=3))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            yaw = float(R[f"{who}_head_pose"][i][1])
            ax.annotate("", xy=(cx + 110 * np.sin(np.radians(yaw)), cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=C["face"], lw=2.5))
            g = D[f"{who}_gat_gaze"][i].astype(float)
            if np.all(np.isfinite(g)):
                g2 = np.array([-g[0], -g[1]]); n = np.linalg.norm(g2)
                if n > 0:
                    ax.annotate("", xy=(cx + 170 * g2[0] / n, cy + 170 * g2[1] / n), xytext=(cx, cy), arrowprops=dict(arrowstyle="-|>", color=C["face"], lw=2.0, ls="--"))
            anchors[f"{who}_face"] = (cx, y0 - pad)
            mx, my = cx + (0.9 * (x1 - x0)) * (1 if who == "child" else -1), y1 - 0.15 * (y1 - y0)
            xs = np.linspace(mx - 45, mx + 45, 80)
            ax.plot(xs, my + 16 * np.exp(-((xs - mx) / 28) ** 2) * np.sin((xs - mx) / 2.2), color=C["voice"], lw=2.2)
            pr = float(R["speech_child_prob" if who == "child" else "speech_adult_prob"][i])
            if pr > 0.5:
                ax.text(mx, my - 30, t["speaking"], fontsize=9, color="white", ha="center", bbox=dict(boxstyle="round,pad=0.2", fc=C["voice"], ec="none"))
            anchors[f"{who}_voice"] = (mx, my)
            if label_persons:
                ax.text(cx, y0 - pad - 10, t[who], fontsize=9, color="white", ha="center", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#444444", ec="none", alpha=0.8))
    if "examiner_voice" in anchors:
        mx, my = anchors["examiner_voice"]
        bx, by = mx - 150, my - 130
        ax.add_patch(FancyBboxPatch((bx - 70, by - 26), 140, 52, boxstyle="round,pad=6", fc="white", ec=C["lang"], lw=2.5))
        ax.plot([bx + 20, mx - 20, bx + 45], [by + 26, my - 10, by + 26], color=C["lang"], lw=2.5)
        ax.text(bx, by, t["bubble"], fontsize=13, ha="center", va="center", color=C["lang"], fontweight="bold")
        anchors["lang"] = (bx, by - 30)
    return anchors


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    return plt


def save(fig, plt, key, lang):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"fig_combined_{key}_{lang}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ G photo + grid
def fig_G(lang):
    plt = setup(); R, D, i = load_frame()
    fig = plt.figure(figsize=(15, 18.0))
    fig.text(0.5, 0.985, TXT[lang]["title"], fontsize=13.5, ha="center", va="center", fontweight="bold")
    ax1 = fig.add_axes([0.03, 0.535, 0.94, 0.44])
    draw_photo(ax1, lang, R, D, i)
    ax1.text(16, 44, "A", color="white", fontsize=15, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.6))
    ax2 = fig.add_axes([0.0, 0.0, 1.0, 0.52])
    FM.fig_A(lang, ax=ax2, title=False)
    ax2.text(1.0, 98.5, "B", fontsize=15, fontweight="bold", va="top")
    save(fig, plt, "G", lang)


# ------------------------------------------------------------------ H photo in the centre, cards around
def fig_H(lang):
    plt = setup(); R, D, i = load_frame()
    from matplotlib.patches import FancyBboxPatch, ConnectionPatch
    t = FM.T[lang]
    fig = plt.figure(figsize=(17, 11))
    fig.text(0.5, 0.975, TXT[lang]["title"], fontsize=13.5, ha="center", va="center", fontweight="bold")
    axp = fig.add_axes([0.255, 0.30, 0.49, 0.63])
    anchors = draw_photo(axp, lang, R, D, i)
    cards = {"body": [0.012, 0.565, 0.235, 0.385], "face": [0.753, 0.39, 0.235, 0.56], "voice": [0.012, 0.045, 0.235, 0.505], "lang": [0.753, 0.045, 0.235, 0.33]}
    card_ax = {}
    for key, rect in cards.items():
        ax = fig.add_axes(rect); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
        card_ax[key] = ax
        ax.add_patch(FancyBboxPatch((1, 1), 98, 98, boxstyle="round,pad=1", fc="white", ec=C[key], lw=2.2))
        ax.add_patch(FancyBboxPatch((1, 87), 98, 12, boxstyle="round,pad=1", fc=C[key], ec=C[key], lw=2.2))
        ax.text(50, 93, f"{t[key]}  {t[key + '_sub']}", fontsize=11, ha="center", va="center", color="white", fontweight="bold")
        ax.text(50, 83.5, t["src_" + key], fontsize=7.6, ha="center", va="center", color="#555555", style="italic")
        y = 78
        for who in ("child", "examiner", "pair"):
            items = [FM.name(f, lang) for f in FM.FEATURES if f[2] == key and f[3] == who]
            if key == "voice" and who == "pair":
                items += [FM.name(f, lang) for f in FM.FEATURES if f[2] == "xmod"]
            if not items:
                continue
            ax.text(6, y, t[who], fontsize=8.4, ha="left", va="top", color=FM.PCOL[who], fontweight="bold"); y -= 4.0
            for s_ in items:
                ax.text(9, y, "• " + s_, fontsize=7.0, ha="left", va="top", color="#222222", fontweight="bold" if "★" in s_ else None); y -= 3.0
            y -= 1.4
    # leader lines from the cards to the drawn elements
    targets = {"body": anchors.get("examiner_body"), "face": anchors.get("examiner_face"), "voice": anchors.get("child_voice"), "lang": anchors.get("lang")}
    starts = {"body": (99, 50), "face": (1, 50), "voice": (99, 50), "lang": (1, 50)}
    for key, tg in targets.items():
        if tg is None:
            continue
        con = ConnectionPatch(xyA=starts[key], coordsA=card_ax[key].transData, xyB=(float(tg[0]), float(tg[1])), coordsB=axp.transData, color=C[key], lw=1.8, alpha=0.85)
        fig.add_artist(con)
    # pair strip
    axs = fig.add_axes([0.255, 0.045, 0.49, 0.235]); axs.set_xlim(0, 100); axs.set_ylim(0, 100); axs.axis("off")
    axs.add_patch(FancyBboxPatch((1, 2), 98, 96, boxstyle="round,pad=1", fc="#f4f4f4", ec="#888888", lw=1.2))
    axs.text(50, 90, t["pairband"], fontsize=9.5, ha="center", va="center", fontweight="bold", color="#444444")
    labs = [(t["links"][3], "body"), (t["links"][2], "face"), (t["links"][0], "voice"), (t["links"][1], "xmod")]
    for k, (lab, key) in enumerate(labs):
        x = 14 + k * 24
        axs.text(x, 45, lab.replace("; ", "\n").replace("、", "\n"), fontsize=7.6, ha="center", va="center", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C[key], lw=1.3))
    # (the footnote marking the four designated features was removed on 2026-10-26 at the user's request)
    save(fig, plt, "H", lang)


# ------------------------------------------------------------------ I photo + bars
def fig_I(lang):
    plt = setup(); R, D, i = load_frame()
    fig = plt.figure(figsize=(18, 6.6))
    fig.text(0.5, 0.97, TXT[lang]["title"], fontsize=13, ha="center", va="center", fontweight="bold")
    ax1 = fig.add_axes([0.01, 0.06, 0.50, 0.84])
    draw_photo(ax1, lang, R, D, i)
    ax2 = fig.add_axes([0.62, 0.17, 0.35, 0.68])
    FM.fig_B(lang, ax=ax2, title=False)
    save(fig, plt, "I", lang)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["en", "ja", "both"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--pid", required=True)
    ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--image", type=Path, required=True)
    a = ap.parse_args()
    global PID, TSEC, IMG
    PID, TSEC, IMG = a.pid, a.t, a.image
    fns = {"G": fig_G, "H": fig_H, "I": fig_I}
    for lang in (["en", "ja"] if a.lang == "both" else [a.lang]):
        for k in (a.only or list(fns)):
            fns[k](lang)


if __name__ == "__main__":
    main()
