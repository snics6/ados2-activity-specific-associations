"""Figure 2 of the v2 manuscript: what is measured (2026-10-30, at the user's request).

The figure of 2026-10-26 (make_fig_combined.py --only H: the synthetic photo with the measured elements drawn in the
four modality colours, one card per modality listing the 55 features of the broad set) redrawn for the print rules of
2026-10-27: 7.0 in wide (\\textwidth of the Frontiers class), no text below 8 pt, no figure title, no Japanese in the
English figure. Changes of layout and wording: the photo sits at the top left with the language card beside it, and the
body, voice and face cards are laid out below it in three columns (at 7.0 in the four cards around the photo would need
text of about 3 pt); 'pair' is now 'dyad' (二者), as everywhere in the manuscript; the separate strip of dyad features is
dropped, the dyad features being listed in their cards (the two 'looks after the other speaks' features, voice ->
gaze, under voice, as in the 2026-10-26 figure). The photo, its overlays and the feature list are those of
make_fig_combined.py and make_fig_feature_modalities.py, imported unchanged.

Usage (repository root): python figures/make_fig_measured_print.py --pid ID --t SECONDS --image IMAGE [--lang en ja]
Output: $ADOS_ROOT/paper/figures/fig_measured.png (English), fig_measured_ja.png (Japanese)
Release note: the session, the time of its frame and the synthetic image made from that frame are required arguments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import FIGURES_OUT, GEN3_ROOT  # noqa: E402
import make_fig_activities_print as AP  # noqa: E402  (print setup, text measurement, wrapping, inch layout)
import make_fig_combined as MC  # noqa: E402  (the synthetic photo and its overlays)
import make_fig_feature_modalities as FM  # noqa: E402  (the 55 features)

OUT = FIGURES_OUT                            # $ADOS_ROOT/paper/figures
FW, FS = AP.FW, AP.FS
LINE = FS * 1.22 / 72          # line height (in)
WHO = ("child", "examiner", "pair")

T = {
    "en": {"body": "Body", "face": "Face", "voice": "Voice", "lang": "Language",
           "body_sub": "movement and posture", "face_sub": "expression, head and gaze", "voice_sub": "speech and prosody",
           "lang_sub": "words",
           "src_body": "video: 17 body keypoints", "src_face": "video: landmarks, action units, head pose, gaze",
           "src_voice": "audio: speech detector, pitch, loudness, laughter", "src_lang": "transcript: attention-bid words",
           "child": "Child", "examiner": "Examiner", "pair": "Dyad"},
    "ja": {"body": "体", "face": "顔", "voice": "声", "lang": "言語",
           "body_sub": "動きと姿勢", "face_sub": "表情・頭の向き・視線", "voice_sub": "発話と韻律", "lang_sub": "語",
           "src_body": "映像：骨格 17 点", "src_face": "映像：顔の特徴点、AU、頭部姿勢、視線",
           "src_voice": "音声：発話検出、声の高さ、大きさ、笑い声", "src_lang": "書き起こし：呼びかけ語",
           "child": "子ども", "examiner": "検査者", "pair": "二者"},
}
# Japanese feature names: 'pair' wording of 2026-10-26 replaced by the manuscript's terms
JA_FIX = {"2 人の距離": "二者の距離", "大人の発話後に子どもが見る（ΔP）": "検査者の発話後に子どもが見る（ΔP）"}


def items(mod: str, who: str, lang: str) -> list[str]:
    out = [FM.name(f, lang) for f in FM.FEATURES if f[2] == mod and f[3] == who]
    if mod == "voice" and who == "pair":
        out += [FM.name(f, lang) for f in FM.FEATURES if f[2] == "xmod"]
    return [JA_FIX.get(s, s) for s in out] if lang == "ja" else out


def card_lines(mod: str, lang: str, width_in: float) -> list[tuple[str, str]]:
    """(kind, text) lines of a card body: 'src', 'who:<person>', 'item' (first line of an item) or 'cont'."""
    t = T[lang]
    w_item = (width_in - 0.22) * 72
    lines = [("src", s) for s in AP.wrap(t["src_" + mod], (width_in - 0.14) * 72, lang)]
    for who in WHO:
        its = items(mod, who, lang)
        if not its:
            continue
        lines.append((f"who:{who}", f"{t[who]} ({len(its)})" if lang == "en" else f"{t[who]}（{len(its)}）"))
        for s in its:
            for k, part in enumerate(AP.wrap(s, w_item, lang)):
                lines.append(("item" if k == 0 else "cont", part))
    return lines


def card_height(lines) -> float:
    head = 0.27
    gaps = sum(1 for k, _ in lines if k.startswith("who:"))
    return head + 0.06 + len(lines) * LINE + gaps * 0.05 + 0.06


def draw_card(L, mod: str, lang: str, x: float, y: float, w: float, lines) -> float:
    from matplotlib.patches import FancyBboxPatch
    t = T[lang]
    h = card_height(lines)
    ax = L.axes(x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.01, 0.01), w - 0.02, h - 0.02, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec=FM.COL[mod], lw=1.2))
    ax.add_patch(FancyBboxPatch((0.01, 0.01), w - 0.02, 0.25, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=FM.COL[mod], ec=FM.COL[mod], lw=1.2))
    sep = ": " if lang == "en" else "："
    ax.text(w / 2, 0.135, f"{t[mod]}{sep}{t[mod + '_sub']}", fontsize=FS + 0.5, ha="center", va="center", color="white",
            fontweight="bold")
    yy = 0.27 + 0.06
    for kind, s in lines:
        if kind == "src":
            ax.text(0.07, yy, s, fontsize=FS, ha="left", va="top", color="#555555", style="italic" if lang == "en" else "normal")
        elif kind.startswith("who:"):
            yy += 0.05
            ax.text(0.07, yy, s, fontsize=FS, ha="left", va="top", color=FM.PCOL[kind[4:]], fontweight="bold")
        elif kind == "item":
            ax.text(0.10, yy, "•", fontsize=FS, ha="left", va="top", color="#222222")
            ax.text(0.20, yy, s, fontsize=FS, ha="left", va="top", color="#222222")
        else:
            ax.text(0.20, yy, s, fontsize=FS, ha="left", va="top", color="#222222")
        yy += LINE
    return h


def draw_photo(ax, lang: str, R, D, i) -> dict:
    """make_fig_combined.draw_photo (2026-10-26) at print size: thinner lines, 9-pt labels, and the speech bubble of the
    attention bid placed between the two faces, above the labels, so that it no longer covers the child's label."""
    import numpy as np
    from matplotlib.patches import Rectangle
    from PIL import Image
    t, C = MC.TXT[lang], MC.C
    px = np.array(Image.open(MC.IMG).convert("RGB").resize((MC.W, MC.H), Image.LANCZOS))
    ax.imshow(px); ax.set_xlim(0, MC.W); ax.set_ylim(MC.H, 0); ax.axis("off")
    anchors, boxes = {}, {}
    for who in ("child", "examiner"):
        k = R[f"{who}_body_kpts"][i].astype(float)
        ok = k[:, 2] > 0.3
        xy = np.column_stack([k[:, 0] * MC.SX, k[:, 1]])
        for p_, q_ in MC.SKELETON:
            if ok[p_] and ok[q_]:
                ax.plot([xy[p_, 0], xy[q_, 0]], [xy[p_, 1], xy[q_, 1]], "-", color=C["body"], lw=2.0, alpha=0.95, solid_capstyle="round")
        ax.plot(xy[ok, 0], xy[ok, 1], "o", color=C["body"], ms=3.0)
        if ok[5] and ok[6] and ok[11] and ok[12]:
            sm, hm = (xy[5] + xy[6]) / 2, (xy[11] + xy[12]) / 2
            ax.plot([sm[0], hm[0]], [sm[1], hm[1]], "--", color="white", lw=1.4)
            anchors[f"{who}_body"] = hm
        fb = R[f"{who}_face_box"][i]
        if np.all(np.isfinite(fb)) and R[f"{who}_face_score"][i] > 0:
            x0, y0, x1, y1 = fb[0] * MC.SX, fb[1], fb[2] * MC.SX, fb[3]
            boxes[who] = (x0, y0, x1, y1)
            pad = 0.25 * (y1 - y0)
            ax.add_patch(Rectangle((x0 - pad, y0 - pad), (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad, fill=False, ec=C["face"], lw=2.0))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            yaw = float(R[f"{who}_head_pose"][i][1])
            ax.annotate("", xy=(cx + 110 * np.sin(np.radians(yaw)), cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=C["face"], lw=1.8))
            g = D[f"{who}_gat_gaze"][i].astype(float)
            if np.all(np.isfinite(g)):
                g2 = np.array([-g[0], -g[1]]); n = np.linalg.norm(g2)
                if n > 0:
                    ax.annotate("", xy=(cx + 170 * g2[0] / n, cy + 170 * g2[1] / n), xytext=(cx, cy),
                                arrowprops=dict(arrowstyle="-|>", color=C["face"], lw=1.4, ls="--"))
            anchors[f"{who}_face"] = (cx, y0 - pad)
            mx, my = cx + (0.9 * (x1 - x0)) * (1 if who == "child" else -1), y1 - 0.15 * (y1 - y0)
            xs = np.linspace(mx - 45, mx + 45, 80)
            ax.plot(xs, my + 16 * np.exp(-((xs - mx) / 28) ** 2) * np.sin((xs - mx) / 2.2), color=C["voice"], lw=1.6)
            anchors[f"{who}_voice"] = (mx, my)
            ax.text(cx, y0 - pad - 10, t[who], fontsize=FS + 1, color="white", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#444444", ec="none", alpha=0.8))
    if "examiner_voice" in anchors and "child" in boxes and "examiner" in boxes:
        mx, my = anchors["examiner_voice"]
        bx = (boxes["child"][2] + boxes["examiner"][0]) / 2 - 45     # clear of the examiner's label (wider in Japanese)
        by = boxes["examiner"][1] - 60
        ax.text(bx, by, t["bubble"], fontsize=FS + 1, ha="center", va="center", color=C["lang"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["lang"], lw=1.4))
        ax.plot([bx + 10, mx - 8], [by + 32, my - 14], color=C["lang"], lw=1.6)
        anchors["lang"] = (bx + 70, by)
    return anchors


def render(lang: str, out: Path, plt) -> None:
    from matplotlib.patches import ConnectionPatch
    R, D, i = MC.load_frame()
    # geometry (inches from the top): photo and language card, then three columns of cards
    m, gap = 0.04, 0.10
    w_photo = 4.35
    h_photo = w_photo * MC.H / MC.W
    x_lang = m + w_photo + 0.25
    w_lang = FW - x_lang - m
    w_col = (FW - 2 * m - 2 * gap) / 3
    cols = {"body": m, "voice": m + w_col + gap, "face": m + 2 * (w_col + gap)}   # left to right: the anchors' order
    y_cards = m + h_photo + 0.40
    lines = {k: card_lines(k, lang, w_col) for k in cols}
    lines["lang"] = card_lines("lang", lang, w_lang)
    fh = y_cards + max(card_height(v) for k, v in lines.items() if k != "lang") + m
    fig = plt.figure(figsize=(FW, fh))
    L = AP.Layout(fig, fh)
    axp = L.axes(m, m, w_photo, h_photo)
    anchors = draw_photo(axp, lang, R, D, i)
    y_lang = m + 0.35
    draw_card(L, "lang", lang, x_lang, y_lang, w_lang, lines["lang"])
    card_ax = {}
    for k, x in cols.items():
        draw_card(L, k, lang, x, y_cards, w_col, lines[k])
        card_ax[k] = (x, y_cards)
    # leader lines from the drawn elements to the top of each card (to the left edge for the language card)
    targets = {"body": anchors.get("child_body"), "voice": anchors.get("child_voice"), "face": anchors.get("examiner_face"),
               "lang": anchors.get("lang")}
    for k, tg in targets.items():
        if tg is None:
            continue
        if k == "lang":
            xy_fig = ((x_lang) / FW, 1 - (y_lang + 0.135) / fh)
        else:
            x, y = card_ax[k]
            xy_fig = ((x + w_col / 2) / FW, 1 - y / fh)
        con = ConnectionPatch(xyA=(float(tg[0]), float(tg[1])), coordsA=axp.transData, xyB=xy_fig, coordsB="figure fraction",
                              color=FM.COL[k], lw=1.1, alpha=0.9)
        fig.add_artist(con)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out, f"({FW:.2f} x {fh:.2f} in)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=["en", "ja"], choices=["en", "ja"])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--pid", required=True, help="the session whose measurements are drawn (release: no default)")
    ap.add_argument("--t", type=float, required=True, help="session time (s) of the frame the synthetic image was made from")
    ap.add_argument("--image", type=Path, required=True, help="the synthetic image")
    a = ap.parse_args()
    MC.PID, MC.TSEC, MC.IMG = a.pid, a.t, a.image
    a.out_dir.mkdir(parents=True, exist_ok=True)
    plt = AP.setup()
    for lang in a.lang:
        render(lang, a.out_dir / ("fig_measured.png" if lang == "en" else "fig_measured_ja.png"), plt)


if __name__ == "__main__":
    main()
