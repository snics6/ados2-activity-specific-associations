"""Figures showing that the 55 features (including the four pre-specified ones) span four modalities, in several
designs, in English and Japanese. The feature inventory follows Supplementary Table S3 / feature_set_v2.json.
v2 (2026-12-15): the Japanese name of mutual gaze is 相互注視 as in the text (was 見つめ合い).

  A  grid       modalities as columns, child / examiner rows, the features of the pair between them
  B  bars       stacked bars of feature counts per modality, split by child / examiner / pair
  C  sunburst   rings: modality -> person -> the 55 features by name
  D  cards      one card per modality listing the features by person, with the combination strip
  E  inventory  a dot matrix: signals x (child, examiner, pair), colour band = modality
  F  alluvial   ribbons from the four modalities to child / examiner / pair, widths = counts

Usage (repo root): gen3/venv/bin/python gen3/scripts/make_fig_feature_modalities.py [--lang en|ja|both] [--only A B ...]
Output: $ADOS_ROOT/paper/figures/feature_modalities/fig_feat_<A-F>_<lang>.png (draft figures; imported by the figure
scripts of the manuscript for the feature list and the colours)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import FIGURES_OUT, GEN3_ROOT  # noqa: E402

OUT = FIGURES_OUT / "feature_modalities"
MODS = ["body", "face", "voice", "lang", "xmod"]
COL = {"body": "#e07b39", "face": "#3a9d5d", "voice": "#3b73b9", "lang": "#8e5bb5", "xmod": "#2a9d8f"}
PCOL = {"child": "#d62728", "examiner": "#1f77b4", "pair": "#555555"}
LIGHT = {"body": "#fbe9dc", "face": "#e3f3e8", "voice": "#e2ebf7", "lang": "#eee6f6", "xmod": "#dff1ef"}

# (name_en, name_ja, modality, who, prespecified)
FEATURES = [
    # child body
    ("upper-body speed (median)", "上半身の速さ（中央値）", "body", "child", False), ("upper-body speed (p90)", "上半身の速さ（90 百分位）", "body", "child", False),
    ("wrist speed (median)", "手首の速さ（中央値）", "body", "child", False), ("wrist speed (p90)", "手首の速さ（90 百分位）", "body", "child", False),
    ("wrist oscillation 2–6 Hz", "手首の揺れ 2〜6 Hz", "body", "child", False), ("trunk tilt (median)", "上体の傾き（中央値）", "body", "child", False),
    ("large trunk tilt rate", "上体の大きな傾きの頻度", "body", "child", True),
    # child face
    ("face visible", "顔の検出率", "face", "child", False), ("smile (median)", "笑顔（中央値）", "face", "child", False), ("smiling (fraction)", "笑顔の割合", "face", "child", False),
    ("AU variability", "AU の変動", "face", "child", False), ("valence", "快不快", "face", "child", False), ("arousal", "覚醒", "face", "child", False),
    ("head yaw speed", "頭の角速度", "face", "child", False), ("looks at the partner", "相手を見る割合", "face", "child", False),
    # child voice
    ("time speaking", "発話時間", "voice", "child", False), ("utterances / min", "発話数/分", "voice", "child", False), ("utterance length", "発話の長さ", "voice", "child", False),
    ("pitch (median)", "声の高さ", "voice", "child", False), ("pitch range", "声の高さの幅", "voice", "child", False),
    ("loudness vs examiner", "大きさ（検査者比）", "voice", "child", False), ("loudness variability ratio", "大きさの変動比", "voice", "child", False), ("laughter", "笑い声", "voice", "child", False),
    # examiner body
    ("upper-body speed (median)", "上半身の速さ（中央値）", "body", "examiner", False), ("upper-body speed (p90)", "上半身の速さ（90 百分位）", "body", "examiner", False),
    ("wrist speed (median)", "手首の速さ（中央値）", "body", "examiner", False), ("wrist speed (p90)", "手首の速さ（90 百分位）", "body", "examiner", False),
    ("wrist oscillation 2–6 Hz", "手首の揺れ 2〜6 Hz", "body", "examiner", False), ("trunk tilt (median)", "上体の傾き（中央値）", "body", "examiner", False),
    # examiner face
    ("face visible", "顔の検出率", "face", "examiner", False), ("smile (median)", "笑顔（中央値）", "face", "examiner", False), ("smiling (fraction)", "笑顔の割合", "face", "examiner", False),
    ("AU variability", "AU の変動", "face", "examiner", False), ("valence", "快不快", "face", "examiner", False), ("arousal", "覚醒", "face", "examiner", False),
    ("head yaw speed", "頭の角速度", "face", "examiner", False), ("looks at the partner", "相手を見る割合", "face", "examiner", False),
    # examiner voice + language
    ("time speaking", "発話時間", "voice", "examiner", False), ("utterances / min", "発話数/分", "voice", "examiner", False), ("utterance length", "発話の長さ", "voice", "examiner", False),
    ("pitch (median)", "声の高さ", "voice", "examiner", False), ("pitch range", "声の高さの幅", "voice", "examiner", False),
    ("attention-bid rate", "呼びかけの頻度", "lang", "examiner", True),
    # pair
    ("child replies within 2 s (ΔP)", "子どもの返事 2 秒（ΔP）", "voice", "pair", False), ("examiner replies within 2 s (ΔP)", "検査者の返事 2 秒（ΔP）", "voice", "pair", False),
    ("child's reply gap", "返事までの間", "voice", "pair", False), ("silent fraction", "沈黙の割合", "voice", "pair", True),
    ("child looks after examiner speaks (ΔP)", "大人の発話後に子どもが見る（ΔP）", "xmod", "pair", False),
    ("examiner looks after child speaks (ΔP)", "子どもの発話後に検査者が見る（ΔP）", "xmod", "pair", False),
    ("child smiles after examiner smiles (ΔP)", "検査者の笑顔後に子どもが笑う（ΔP）", "face", "pair", False),
    ("examiner smiles after child smiles (ΔP)", "子どもの笑顔後に検査者が笑う（ΔP）", "face", "pair", False),
    ("mutual gaze in excess of chance", "相互注視（偶然超過）", "face", "pair", False), ("head turn after a bid", "呼びかけ後の頭の振れ", "face", "pair", True),
    ("movement synchrony in excess of chance", "動きの同期（偶然超過）", "body", "pair", False), ("interpersonal distance", "2 人の距離", "body", "pair", False),
]
assert len(FEATURES) == 55, len(FEATURES)

T = {
    "en": {"body": "Body", "face": "Face", "voice": "Voice", "lang": "Language", "xmod": "Voice → gaze",
           "body_sub": "movement and posture", "face_sub": "expression, head, gaze", "voice_sub": "speech and prosody", "lang_sub": "words", "xmod_sub": "across modalities",
           "child": "Child", "examiner": "Examiner", "pair": "Pair", "n_feat": "features", "pre": "",
           "title": "The 55 features span four modalities of both members of the dyad",
           "pairband": "Features of the pair: one person's behaviour contingent on the other's",
           "src_body": "video: 17 body keypoints", "src_face": "video: landmarks, action units, head pose, gaze", "src_voice": "audio: speech detector, pitch, loudness, laughter", "src_lang": "transcript: attention-bid words",
           "links": ["replies (2 s), reply gap, silence", "looks after the other speaks (3 s)", "smiles after the other smiles (3 s); mutual gaze; head turn after a bid", "movement synchrony; distance"],
           "combined": "Combined across the pair", "inventory_cols": ["Child", "Examiner", "Pair"], "count": "number of features",
           "legend_who": ["child", "examiner", "pair"]},
    "ja": {"body": "体", "face": "顔", "voice": "声", "lang": "言語", "xmod": "声 → 視線",
           "body_sub": "動きと姿勢", "face_sub": "表情・頭の向き・視線", "voice_sub": "発話と韻律", "lang_sub": "語", "xmod_sub": "モダリティをまたぐ",
           "child": "子ども", "examiner": "検査者", "pair": "2 人の間", "n_feat": "特徴", "pre": "",
           "title": "55 の特徴は、子どもと検査者の両方について 4 つのモダリティにまたがる",
           "pairband": "2 人の間の特徴：一方の行動が他方の行動に応じる",
           "src_body": "映像：骨格 17 点", "src_face": "映像：顔の特徴点、AU、頭部姿勢、視線", "src_voice": "音声：発話検出、声の高さ、大きさ、笑い声", "src_lang": "書き起こし：呼びかけ語",
           "links": ["返事（2 秒）、返事までの間、沈黙", "相手が話した後に見る（3 秒）", "相手が笑った後に笑う（3 秒）、相互注視、呼びかけ後の頭の振れ", "動きの同期、距離"],
           "combined": "2 人の組み合わせ", "inventory_cols": ["子ども", "検査者", "2 人の間"], "count": "特徴の数",
           "legend_who": ["子ども", "検査者", "2 人の間"]},
}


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


def name(f, lang):
    return f[0] if lang == "en" else f[1]


def counts():
    c = {m: {w: 0 for w in ("child", "examiner", "pair")} for m in MODS}
    for f in FEATURES:
        c[f[2]][f[3]] += 1
    return c


def save(fig, plt, key, lang):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"fig_feat_{key}_{lang}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ A grid
def fig_A(lang, ax=None, title=True):
    plt = setup(); from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    t = T[lang]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(15, 9.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    if title:
        ax.text(50, 97.5, t["title"], fontsize=13.5, ha="center", va="center", fontweight="bold")
    cols = [("body", 15.5), ("face", 38.5), ("voice", 61.5), ("lang", 84.5)]; cw = 21.5
    for key, cx in cols:
        ax.add_patch(FancyBboxPatch((cx - cw / 2, 84), cw, 9.5, boxstyle="round,pad=0.3", fc=LIGHT[key], ec="none"))
        ax.text(cx, 90.6, f"{t[key]}: {t[key + '_sub']}", fontsize=10.5, ha="center", va="center", fontweight="bold", color=COL[key])
        ax.text(cx, 86.4, t["src_" + key], fontsize=7.8, ha="center", va="center", color="#333333")
    rows = [("child", 66.5, 17.5), ("examiner", 23.0, 17.5)]
    for who, cy, h in rows:
        ax.add_patch(FancyBboxPatch((1.5, cy - h / 2), 2.4, h, boxstyle="round,pad=0.2", fc=PCOL[who], ec="none"))
        ax.text(2.7, cy, t[who], fontsize=11, ha="center", va="center", rotation=90, color="white", fontweight="bold")
        for key, cx in cols[:3]:
            ax.add_patch(FancyBboxPatch((cx - cw / 2, cy - h / 2), cw, h, boxstyle="round,pad=0.3", fc="white", ec=COL[key], lw=1.6))
            items = [name(f, lang) for f in FEATURES if f[2] == key and f[3] == who]
            ax.text(cx - cw / 2 + 1.0, cy + h / 2 - 1.0, "\n".join("• " + s for s in items), fontsize=7.4, ha="left", va="top", color="#222222", linespacing=1.3)
    lx = cols[3][1]
    ax.add_patch(FancyBboxPatch((lx - cw / 2, 14.25), cw, 61.0, boxstyle="round,pad=0.3", fc="white", ec=COL["lang"], lw=1.6))
    ax.text(lx, 45, "• " + name([f for f in FEATURES if f[2] == "lang"][0], lang) + ("\n  (look!, here!, what is it?)\n  whoever says them" if lang == "en" else "\n  （見て、ほら、なんだ？）\n  誰が言っても数える"),
            fontsize=8.2, ha="center", va="center", color="#222222", linespacing=1.5)
    ax.add_patch(FancyBboxPatch((4.5, 33.5), 68.0, 21.5, boxstyle="round,pad=0.3", fc="#f2f2f2", ec="#777777", lw=1.2, ls="--"))
    ax.text(38.5, 53.0, t["pairband"], fontsize=10, ha="center", va="center", color="#555555", fontweight="bold")
    y_top, y_bot = 57.0, 32.0
    def label(x, y, text, col):
        ax.text(x, y, text, fontsize=7.4, ha="center", va="center", color="#222222", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.9), zorder=6)
    def vlink(x, col):
        ax.add_patch(FancyArrowPatch((x, y_top), (x, y_bot), arrowstyle="<|-|>", mutation_scale=14, color=col, lw=1.5, zorder=4))
    vlink(15.5, COL["body"]); label(15.5, 44.0, t["links"][3], COL["body"])
    vlink(38.5, COL["face"]); label(38.5, 40.0, t["links"][2].replace("; ", "\n").replace("、", "\n"), COL["face"])
    vlink(61.5, COL["voice"]); label(61.5, 48.0, t["links"][0], COL["voice"])
    ax.add_patch(FancyArrowPatch((61.5, y_bot), (44.0, y_top), arrowstyle="-|>", mutation_scale=14, color=COL["xmod"], lw=1.3, zorder=4))
    ax.add_patch(FancyArrowPatch((61.5, y_top), (44.0, y_bot), arrowstyle="-|>", mutation_scale=14, color=COL["xmod"], lw=1.3, zorder=4))
    label(52.5, 40.5, t["links"][1], COL["xmod"])
    ax.text(50, 3.5, t["pre"], fontsize=8.5, ha="center", va="center", color="#444444")
    if own:
        save(fig, plt, "A", lang)
    return ax


# ------------------------------------------------------------------ B bars
def fig_B(lang, ax=None, title=True):
    plt = setup(); t = T[lang]; c = counts()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(11, 5.2))
    order = ["face", "voice", "body", "xmod", "lang"]
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for who, alpha in (("child", 1.0), ("examiner", 0.65), ("pair", 0.35)):
        vals = np.array([c[m][who] for m in order], float)
        for k, m in enumerate(order):
            if vals[k] > 0:
                ax.barh(y[k], vals[k], left=left[k], color=COL[m], alpha=alpha, edgecolor="white", height=0.62)
                ax.text(left[k] + vals[k] / 2, y[k], f"{int(vals[k])}", ha="center", va="center", fontsize=9, color="white" if alpha > 0.5 else "#222222")
        left += vals
    for k, m in enumerate(order):
        ax.text(left[k] + 0.4, y[k], f"{int(left[k])} {t['n_feat']}", va="center", fontsize=9.5, color=COL[m], fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([f"{t[m]}  ({t[m + '_sub']})" for m in order], fontsize=10)
    for lab, m in zip(ax.get_yticklabels(), order):
        lab.set_color(COL[m])
    ax.set_xlim(0, 24); ax.set_xlabel(t["count"], fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend([Patch(fc="#777777", alpha=a) for a in (1.0, 0.65, 0.35)], t["legend_who"], loc="lower right", fontsize=9, frameon=False, title=None)
    pre = [name(f, lang).replace("", "") for f in FEATURES if f[4]]
    if title:
        ax.set_title(t["title"], fontsize=12, fontweight="bold", pad=14)
    ax.text(0, -1.15, t["pre"] + ": " + ", ".join(pre), fontsize=8.5, color="#444444", va="top")
    if own:
        save(fig, plt, "B", lang)
    return ax


# ------------------------------------------------------------------ C sunburst
def fig_C(lang):
    plt = setup(); from matplotlib.patches import Wedge
    t = T[lang]
    fig, ax = plt.subplots(figsize=(13, 13)); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.75, 1.75)
    order = ["body", "face", "voice", "xmod", "lang"]
    whos = ["child", "examiner", "pair"]
    gap = 1.0
    total = 55 + gap * len(order)
    start = 90.0
    r1, r2, r3 = 0.42, 0.72, 1.05
    small_legend = []
    for m in order:
        feats = [f for f in FEATURES if f[2] == m]
        feats = sorted(feats, key=lambda f: whos.index(f[3]))
        span = 360.0 * len(feats) / total
        ax.add_patch(Wedge((0, 0), r1, start - span, start, width=r1 - 0.12, fc=COL[m], ec="white", lw=2))
        mid = np.radians(start - span / 2)
        if span >= 15:
            ax.text(0.27 * np.cos(mid), 0.27 * np.sin(mid), f"{t[m]}\n{len(feats)}", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
        else:
            small_legend.append((m, len(feats)))
        a = start
        for who in whos:
            fw = [f for f in feats if f[3] == who]
            if not fw:
                continue
            sp = 360.0 * len(fw) / total
            ax.add_patch(Wedge((0, 0), r2, a - sp, a, width=r2 - r1 - 0.02, fc=LIGHT[m], ec=PCOL[who], lw=2.2))
            midw = np.radians(a - sp / 2)
            if sp > 9:
                ax.text(0.58 * np.cos(midw), 0.58 * np.sin(midw), f"{t[who]}\n{len(fw)}", ha="center", va="center", fontsize=8, color=PCOL[who], fontweight="bold")
            for f in fw:
                fsp = 360.0 / total
                ax.add_patch(Wedge((0, 0), r3, a - fsp, a, width=r3 - r2 - 0.015, fc=COL[m] if f[4] else LIGHT[m], ec="white", lw=1.0))
                ang = a - fsp / 2
                rad = np.radians(ang)
                lab = name(f, lang)
                rot = ang if -90 <= ((ang + 90) % 360) - 90 <= 90 else ang + 180
                ha = "left" if np.cos(rad) >= 0 else "right"
                ax.text(1.08 * np.cos(rad), 1.08 * np.sin(rad), lab, rotation=(ang if np.cos(rad) >= 0 else ang + 180), rotation_mode="anchor",
                        ha=ha, va="center", fontsize=6.6, color="#222222")
                a -= fsp
        start -= span + 360.0 * gap / total
    ax.text(0, 0, "55", ha="center", va="center", fontsize=22, fontweight="bold", color="#333333")
    ax.text(0, -0.12, t["n_feat"], ha="center", va="center", fontsize=9, color="#555555")
    ax.set_title(t["title"], fontsize=12.5, fontweight="bold", y=1.0)
    for k, (m, n) in enumerate(small_legend):
        ax.add_patch(plt.Rectangle((-1.7, 1.55 - 0.1 * k), 0.08, 0.06, fc=COL[m], ec="none"))
        ax.text(-1.58, 1.58 - 0.1 * k, f"{t[m]}  {n}", ha="left", va="center", fontsize=9, color=COL[m], fontweight="bold")
    ax.text(0, -1.68, t["pre"] + ("  (filled segments)" if lang == "en" else "（濃い色の区画）"), ha="center", fontsize=9, color="#444444")
    save(fig, plt, "C", lang)


# ------------------------------------------------------------------ D cards
def fig_D(lang):
    plt = setup(); from matplotlib.patches import FancyBboxPatch
    t = T[lang]
    fig, ax = plt.subplots(figsize=(15, 9)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 97.5, t["title"], fontsize=13.5, ha="center", va="center", fontweight="bold")
    cards = [("body", 13.5), ("face", 37.0), ("voice", 60.5), ("lang", 84.0)]; cw = 22.5
    for key, cx in cards:
        ax.add_patch(FancyBboxPatch((cx - cw / 2, 16), cw, 76, boxstyle="round,pad=0.4", fc="white", ec=COL[key], lw=2.2))
        ax.add_patch(FancyBboxPatch((cx - cw / 2, 83), cw, 9, boxstyle="round,pad=0.4", fc=COL[key], ec=COL[key], lw=2.2))
        ax.text(cx, 89.3, t[key], fontsize=13, ha="center", va="center", color="white", fontweight="bold")
        ax.text(cx, 85.4, t[key + "_sub"], fontsize=8.8, ha="center", va="center", color="white")
        ax.text(cx, 80.5, t["src_" + key], fontsize=7.6, ha="center", va="center", color="#555555", style="italic")
        y = 76.5
        for who in ("child", "examiner", "pair"):
            items = [name(f, lang) for f in FEATURES if f[2] == key and f[3] == who]
            if key == "voice" and who == "pair":
                items += [name(f, lang) for f in FEATURES if f[2] == "xmod"]
            if not items:
                continue
            ax.text(cx - cw / 2 + 1.5, y, t[who], fontsize=8.6, ha="left", va="top", color=PCOL[who], fontweight="bold")
            y -= 2.8
            for s_ in items:
                ax.text(cx - cw / 2 + 2.6, y, "• " + s_, fontsize=7.0, ha="left", va="top", color="#222222", fontweight="bold" if "" in s_ else None)
                y -= 2.3
            y -= 0.9
    ax.add_patch(FancyBboxPatch((2.5, 2.5), 95, 11.5, boxstyle="round,pad=0.4", fc="#f4f4f4", ec="#888888", lw=1.2))
    ax.text(50, 11.8, t["combined"], fontsize=10.5, ha="center", va="center", fontweight="bold", color="#444444")
    xs = [14, 38, 62, 86]
    for x, lab, key in zip(xs, [t["links"][3], t["links"][2], t["links"][0], t["links"][1]], ["body", "face", "voice", "xmod"]):
        ax.text(x, 6.6, lab.replace("; ", "\n").replace("、", "\n"), fontsize=7.4, ha="center", va="center", color="#222222",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COL[key], lw=1.2))
    ax.text(50, 0.3, t["pre"], fontsize=8.5, ha="center", va="center", color="#444444")
    save(fig, plt, "D", lang)


# ------------------------------------------------------------------ E inventory dots
def fig_E(lang):
    plt = setup(); from matplotlib.patches import Rectangle
    t = T[lang]
    # group features into signal rows: same base name across persons
    rows = []
    seen = {}
    for f in FEATURES:
        key = (f[2], name(f, "en").replace("", ""))
        if f[3] == "pair":
            key = (f[2], name(f, "en").replace("", ""))
        if key not in seen:
            seen[key] = {"mod": f[2], "name": name(f, lang).replace("", ""), "pre": f[4], "who": set()}
            rows.append(key)
        seen[key]["who"].add(f[3])
    whos = ["child", "examiner", "pair"]
    rows = sorted(rows, key=lambda k: MODS.index(seen[k]["mod"]))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9.5, 0.26 * n + 2.2)); ax.set_xlim(0, 10); ax.set_ylim(-1, n + 1.5); ax.axis("off")
    ax.text(5, n + 1.1, t["title"], fontsize=11.5, ha="center", va="center", fontweight="bold")
    for j, who in enumerate(whos):
        ax.text(6.3 + j * 1.2, n + 0.2, t["inventory_cols"][j], ha="center", va="center", fontsize=9.5, color=PCOL[who], fontweight="bold")
    y = n - 1
    last_mod = None
    for key in rows:
        r = seen[key]
        if r["mod"] != last_mod:
            ax.add_patch(Rectangle((0.2, y - 0.5), 0.35, 0.0, fc=COL[r["mod"]]))
            last_mod = r["mod"]
        ax.add_patch(Rectangle((0.2, y - 0.45), 0.35, 0.9, fc=COL[r["mod"]], ec="none"))
        ax.text(0.75, y, r["name"] + ("" if r["pre"] else ""), ha="left", va="center", fontsize=8.2, color="#222222", fontweight="bold" if r["pre"] else None)
        for j, who in enumerate(whos):
            if who in r["who"]:
                ax.plot(6.3 + j * 1.2, y, "o", color=COL[r["mod"]], ms=9)
            else:
                ax.plot(6.3 + j * 1.2, y, "o", color="#e6e6e6", ms=5)
        y -= 1
    ym = n - 1
    for m in ["body", "face", "voice", "lang", "xmod"]:
        k = sum(1 for key in rows if seen[key]["mod"] == m)
        if k:
            ax.text(0.0, ym - (k - 1) / 2, t[m], rotation=90, ha="center", va="center", fontsize=8.5, color=COL[m], fontweight="bold")
            ym -= k
    ax.text(5, -0.9, t["pre"], fontsize=8, ha="center", color="#444444")
    save(fig, plt, "E", lang)


# ------------------------------------------------------------------ F alluvial
def fig_F(lang, ax=None, title=True):
    plt = setup(); from matplotlib.patches import Rectangle, PathPatch; from matplotlib.path import Path as MPath
    t = T[lang]; c = counts()
    left_order = ["body", "face", "voice", "lang", "xmod"]
    right_order = ["child", "examiner", "pair"]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    if title:
        ax.text(50, 97, t["title"], fontsize=12.5, ha="center", va="center", fontweight="bold")
    total = 55.0; H = 80.0; gapl, gapr = 2.5, 4.0
    unit = (H - gapl * (len(left_order) - 1)) / total
    unit_r = (H - gapr * (len(right_order) - 1)) / total
    xl, xr, wbar = 14, 78, 5
    ypos_l, y = {}, 8 + H
    for m in left_order:
        n = sum(c[m].values()); h = n * unit
        ax.add_patch(Rectangle((xl, y - h), wbar, h, fc=COL[m], ec="none"))
        ax.text(xl - 1.2, y - h / 2, f"{t[m]}  {n}", ha="right", va="center", fontsize=10.5, color=COL[m], fontweight="bold")
        if n >= 5:
            ax.text(xl - 1.2, y - h / 2 - 2.6, t[m + "_sub"], ha="right", va="center", fontsize=7.8, color="#555555")
        ypos_l[m] = y; y -= h + gapl
    ypos_r, y = {}, 8 + H
    for who in right_order:
        n = sum(c[m][who] for m in left_order); h = n * unit_r
        ax.add_patch(Rectangle((xr, y - h), wbar, h, fc=PCOL[who], ec="none"))
        ax.text(xr + wbar + 1.2, y - h / 2, f"{t[who]}  {n}", ha="left", va="center", fontsize=10.5, color=PCOL[who], fontweight="bold")
        ypos_r[who] = y; y -= h + gapr
    cur_l = {m: ypos_l[m] for m in left_order}; cur_r = {w: ypos_r[w] for w in right_order}
    for m in left_order:
        for who in right_order:
            n = c[m][who]
            if n == 0:
                continue
            hl, hr = n * unit, n * unit_r
            y0l, y0r = cur_l[m], cur_r[who]
            x0, x1 = xl + wbar, xr
            verts = [(x0, y0l), ((x0 + x1) / 2, y0l), ((x0 + x1) / 2, y0r), (x1, y0r), (x1, y0r - hr), ((x0 + x1) / 2, y0r - hr), ((x0 + x1) / 2, y0l - hl), (x0, y0l - hl), (x0, y0l)]
            codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(verts, codes), fc=COL[m], ec="none", alpha=0.45))
            ax.text(x0 + 4.0, y0l - hl / 2, str(n), ha="center", va="center", fontsize=8, color="#222222")
            cur_l[m] -= hl; cur_r[who] -= hr
    ax.text(50, 3, t["pre"] + ("; counts include them" if lang == "en" else "。数に含む"), fontsize=8.5, ha="center", color="#444444")
    if own:
        save(fig, plt, "F", lang)
    return ax


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["en", "ja", "both"])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    fns = {"A": fig_A, "B": fig_B, "C": fig_C, "D": fig_D, "E": fig_E, "F": fig_F}
    keys = a.only or list(fns)
    for lang in (["en", "ja"] if a.lang == "both" else [a.lang]):
        for k in keys:
            fns[k](lang)


if __name__ == "__main__":
    main()
