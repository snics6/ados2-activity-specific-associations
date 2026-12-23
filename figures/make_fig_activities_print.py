"""v2 (2026-12-15, revision 1): panel C headings and texts follow the revised manuscript (designated sign; the
manual's descriptions and the steps to the direction as in Supplementary Table S3; the cohort box is headed by what it
shows, the correlation across the children, n being in the box). Data, layout and drawing unchanged.
v2 (2026-12-16): the bid in panel C of the joint-attention figure is "an occurrence of a bid expression", as in
Section 2.6 and Supplementary Table S2 of the manuscript (was "an utterance with a bid word"); the silent fraction
counts the time in which anyone speaks (the child or an adult), as in Section 2.6 (was "either person").
v2 (2026-12-17): the heading of the sign box is "Designated direction" ("指定した向き"), the term of the manuscript; the
demonstration box states the direction as reasoning (Section 2.8), since the episode rating did not decide between the readings;
so do the bid-rate and free-play boxes, whose directions Section 2.8 also gives as our reasoning.
v2 (2026-12-19): the boxes "What the manual says" and the denominator "length of the activity" are back to the
submitted wording.

Figures 2-5 of the v2 manuscript (one figure per designated activity), redrawn at print size (2026-10-27).

Same session, synthetic stills and signals as make_fig_activities.py, whose data functions this script imports, laid out
for the final size: 7.0 in wide (the text width of the Frontiers class; the manuscript includes the file at \\textwidth)
and no text below 8 pt (the minimum of the journal's figure guidelines). Changes from make_fig_activities.py, made at
the user's request of 2026-10-27 (text too small, explanations may be shorter, no Japanese in the English figures, no
overlapping text):
  - no figure title (the caption carries it); the session strip names only the activity shown;
  - panel B keeps only the signal that defines the feature: the speech of the two persons and the silence between them
    (book story, free play), the trunk angle (demonstration), and the speech with the bids plus the head yaw around the
    first bid (joint attention); the bids are numbered instead of being labelled with the words of the transcript;
  - panel C keeps the five steps in short form; the 59-child result is Spearman's rho with n and the one-sided 95%
    bootstrap bound in the derived direction (2026-10-29, as Table 5 after the user's decision to test the designated
    pairs one-sided; gen3/scripts/onesided_designated_v2.py), the q values being in the text and Table 5;
  - the panel headings are the letters A, B and C only.
Usage (repository root):
  python figures/make_fig_activities_print.py --pid ID --image-dir DIR [--lang en ja] [--only rja demo book free] [--out-dir DIR]
Outputs: <out-dir>/fig_act_<key>.png (English), fig_act_<key>_ja.png (Japanese); default $ADOS_ROOT/paper/figures/
Release note: the session and the folder of its synthetic stills are required arguments (no participant data are distributed).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import FIGURES_OUT, GEN3_ROOT, participant_output_dir  # noqa: E402
import make_fig_activities as MA  # noqa: E402

OUT = FIGURES_OUT                            # $ADOS_ROOT/paper/figures
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
C, PCOL = MA.C, MA.PCOL
INK, GREY = "#222222", "#555555"
FS = 8.0                       # every text of the figure is at least this size (points, at the final size)
FW = 7.0                       # figure width (in) = \textwidth of the Frontiers class (42 pc)
STRIP = False                  # the session strip at the top (set by --strip)
PH = 3.30 * 9 / 16             # height of the still (in): 3.30 in wide, 16:9

NAME = {"en": {3: "Response to joint attention", 4: "Demonstration task", 6: "Telling a story from a book", 7: "Free play"},
        "ja": {3: "共同注意への応答", 4: "実演課題", 6: "絵本の語り", 7: "自由遊び"}}

TXT = {
    "en": {
        "session": "Session", "min": "min",
        "manual_h": "What the manual says", "sign_h": "Designated direction", "def_h": "How it is measured", "val_h": "This child",
        "res_h": "Across children",
        "manual": {"rja": "The examiner calls (\"look!\") with a shift of gaze, then points, then sets the toy in motion; up to five "
                          "attempts (pp. 58–60). Does the child shift attention?",
                   "demo": "The child shows a familiar sequence of actions (e.g. brushing teeth) by gesture and speech (pp. 60–61).",
                   "book": "Examiner and child take turns telling the story; the child's spontaneous speech is observed; at most "
                           "two prompts (p. 62).",
                   "free": "The child plays alone while the examiner talks with the parent (p. 63). Does the child seek "
                           "engagement unprompted?"},
        "sign": {"rja": "Head turn: − (smaller at higher SA); a child who follows less turns the head less.\nBid rate: + (higher at "
                        "higher SA), from the reasoning that a child who responds later draws more bids (Section 2.8).",
                 "demo": "+ (more tilt at higher SA), from the reasoning that a child who complies less moves the whole trunk more (Section 2.8).",
                 "book": "+ (more silence at higher SA): a child who speaks less in the turns leaves more of the activity silent.",
                 "free": "+ (more silence at higher SA), from the reasoning that a child who seeks engagement less and speaks less "
                         "leaves more silence (Section 2.8)."},
        "def": {"rja": "Bid: an occurrence of a bid expression; bids within 3 s merged; per minute.\nHead turn: largest change of head "
                       "yaw within 3 s of bid 1 from the 2 s before, as z within the child.",
                "demo": "Tilt of the shoulder–hip line from vertical, every 0.25 s; time points beyond 20° per minute.",
                "book": "1 − (time in which anyone speaks) / (length of the activity).",
                "free": "1 − (time in which anyone speaks) / (length of the activity)."},
        "child": "child", "examiner": "examiner", "silence": "silence", "xlab": "time in the activity (s)",
        "lean": "trunk tilt (°)", "thr": "20°", "nodet": "not\ndetected", "yaw": "head yaw (°)", "from_bid": "time from bid 1 (s)",
        "baseline": "baseline", "window": "window", "speaking": "speaking", "silent": "silent", "trunk": "trunk axis",
        "vertical": "vertical", "head": "head yaw", "bids": "bids",
        "v_rja": "Bid rate\n{rate:.1f} / min\n({n} bids)\nHead turn\n{sw:.0f}°\nz = {z}",
        "v_demo": "{rate:.1f} / min\n{tilt:.0f} s of {dur:.0f} s",
        "v_sil": "{sf:.2f}\n{sil:.0f} s of {dur:.0f} s",
        "c_one": "ρ = {r}, n = {n}\n[{b}]", "c_bids": "Bid rate", "c_turn": "Head turn",
    },
    "ja": {
        "session": "セッション", "min": "分",
        "manual_h": "手引きの記述", "sign_h": "指定した向き", "def_h": "測り方", "val_h": "この子の値", "res_h": "子どもたち",
        "manual": {"rja": "検査者が「見て！」と視線で示し、次に指さし、次におもちゃを動かす。最大 5 回（pp. 58–60）。子どもが注意を向けるかを見る。",
                   "demo": "歯みがきなど身近な一連の動作を、身ぶりと言葉で伝えてもらう（pp. 60–61）。",
                   "book": "検査者と子どもが交代で語り、子どもの自発的な発話を見る。促しは最大 2 回（p. 62）。",
                   "free": "検査者が親と話す間、子どもは一人で遊ぶ（p. 63）。自分から関わりを求めるかを見る。"},
        "sign": {"rja": "頭の振れ：−（SA が高いほど小さい）。従うことの少ない子どもは頭の振れが小さい。\n呼びかけの頻度：＋（SA が高いほど多い）と指定。応答の遅い子どもほど試みが増える、と推論した（2.8 節）。",
                 "demo": "＋（SA が高いほど多い）と指定。求めに応じない子どもほど上体全体が動く、と推論した（2.8 節）。",
                 "book": "＋（SA が高いほど長い）。交代の中で話すことの少ない子どもほど沈黙が長くなる。",
                 "free": "＋（SA が高いほど長い）と指定。関わりを求めることと話すことの少ない子どもほど沈黙が長くなる、と推論した（2.8 節）。"},
        "def": {"rja": "呼びかけ：呼びかけの表現の出現。3 秒以内は 1 回とし、1 分あたりで数える。\n頭の振れ：呼びかけ 1 から 3 秒以内の頭の向きの最大の変化"
                       "（前 2 秒が基準）。その子の中での z。",
                "demo": "肩と腰を結ぶ線の鉛直からの傾き（0.25 秒ごと）。20° を超えた時点の数を 1 分あたりで。",
                "book": "1 − 誰かが話している時間 ／ 活動の長さ。",
                "free": "1 − 誰かが話している時間 ／ 活動の長さ。"},
        "child": "子ども", "examiner": "検査者", "silence": "沈黙", "xlab": "活動の中の時刻（秒）",
        "lean": "上体の傾き（°）", "thr": "20°", "nodet": "検出\nなし", "yaw": "頭の向き（°）", "from_bid": "呼びかけ 1 からの時刻（秒）",
        "baseline": "基準", "window": "窓", "speaking": "発話中", "silent": "沈黙", "trunk": "上体の軸",
        "vertical": "鉛直", "head": "頭の向き", "bids": "呼びかけ",
        "v_rja": "呼びかけの頻度\n{rate:.1f} / 分\n（{n} 回）\n頭の振れ\n{sw:.0f}°\nz = {z}",
        "v_demo": "{rate:.1f} / 分\n{dur:.0f} 秒中 {tilt:.0f} 秒",
        "v_sil": "{sf:.2f}\n{dur:.0f} 秒中 {sil:.0f} 秒",
        "c_one": "ρ = {r}、n = {n}\n[{b}]", "c_bids": "呼びかけの頻度", "c_turn": "頭の振れ",
    },
}


# ------------------------------------------------------------------ text measurement and wrapping
def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in (FONT_R, FONT_B):
        font_manager.fontManager.addfont(fp)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": FS, "axes.unicode_minus": True,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelsize": FS})
    return plt


def text_width(s: str, fs: float, bold: bool = False) -> float:
    """Width of s in points at font size fs."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    if not s.strip():
        return 0.0
    return TextPath((0, 0), s, size=fs, prop=FontProperties(fname=FONT_B if bold else FONT_R)).get_extents().width


def wrap(text: str, width_pt: float, lang: str, fs: float = FS) -> list[str]:
    """Greedy wrapping by measured width; Japanese breaks between characters, never before 、。）」 ."""
    out = []
    for para in text.split("\n"):
        toks = re.findall(r"\S+\s*", para) if lang == "en" else re.findall(r"[A-Za-z0-9.+\-–−±°%/=,\[\]]+\s?|\s+|.", para)  # v2: en dash kept inside a token ("58–60")
        line = ""
        nostart, noend = "、。）」』]", "（「『["
        for tok in toks:
            cand = line + tok
            if line.strip() and text_width(cand.rstrip(), fs) > width_pt:
                carry = tok.lstrip()
                if lang == "ja":
                    # a closing mark never starts a line and an opening one never ends it: carry characters back
                    asc = re.compile(r"[A-Za-z0-9.+\-–−±°%/=,\[\]]")  # v2: never split an ASCII run such as "63"
                    while line and (carry[0] in nostart or line[-1] in noend or (asc.match(line[-1]) and asc.match(carry[0]))):
                        carry, line = line[-1] + carry, line[:-1]
                out.append(line.rstrip()); line = carry
            else:
                line = cand
        out.append(line.rstrip())
    return out


# ------------------------------------------------------------------ drawing
class Layout:
    """Places axes in inches measured from the top-left corner of the figure."""

    def __init__(self, fig, fh: float):
        self.fig, self.fh = fig, fh

    def axes(self, x, y_top, w, h, **kw):
        return self.fig.add_axes([x / FW, 1 - (y_top + h) / self.fh, w / FW, h / self.fh], **kw)

    def text(self, x, y_top, s, **kw):
        return self.fig.text(x / FW, 1 - y_top / self.fh, s, **kw)


def draw_strip(L: Layout, lang: str, spans: dict, task: int, t: dict, y: float) -> None:
    from matplotlib.patches import Rectangle
    allsp = sorted((a, b, tid) for tid, ivs in spans.items() for a, b in ivs)
    t_end = max(b for _, b, _ in allsp) / 60
    x0, w = 0.75, FW - 0.75 - 0.08
    ax = L.axes(x0, y, w, 0.12)
    ax.set_xlim(0, t_end); ax.set_ylim(0, 1)
    for a, b, tid in allsp:
        cur = tid == task
        ax.add_patch(Rectangle((a / 60, 0), (b - a) / 60, 1, fc=("#f3c9a6" if cur else "#e4e4e4"), ec=("#b25a16" if cur else "#a9a9a9"),
                               lw=(1.0 if cur else 0.5)))
    cur = [(a, b) for a, b, tid in allsp if tid == task]
    xa, xb = cur[0][0] / 60, cur[-1][1] / 60
    f = (xa + xb) / 2 / t_end
    ha, xt = ("left", xa) if f < 0.18 else (("right", xb) if f > 0.82 else ("center", (xa + xb) / 2))
    ax.text(xt, 1.35, NAME[lang][task], ha=ha, va="bottom", fontsize=FS, fontweight="bold", color="#8a3f0a", clip_on=False)
    ticks = list(range(0, int(t_end) + 1, 10))
    ax.set_xticks(ticks); ax.set_xticklabels([str(k) for k in ticks[:-1]] + [f"{ticks[-1]} {t['min']}"])
    ax.tick_params(axis="x", length=2, pad=1.5); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.012, 0.5, t["session"], transform=ax.transAxes, ha="right", va="center", fontsize=FS, color=GREY)


def label_box(ax, x, y, s, fc, color="white", ha="center", va="center", bold=False):
    ax.text(x, y, s, fontsize=FS, color=color, ha=ha, va=va, fontweight=("bold" if bold else "normal"),
            bbox=dict(boxstyle="round,pad=0.18", fc=fc, ec="none", alpha=0.92))


def draw_photo(ax, key: str, lang: str, R, i: int, img_path: Path, t: dict) -> None:
    from matplotlib.patches import Arc, Rectangle
    from PIL import Image
    W, H = MA.W, MA.H
    ax.imshow(np.array(Image.open(img_path).convert("RGB").resize((W, H), Image.LANCZOS)))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    act = MA.ACT[key]
    kp = {who: R[f"{who}_body_kpts"][i].astype(float) for who in ("child", "examiner")}
    xy = {who: np.column_stack([kp[who][:, 0] * MA.SX, kp[who][:, 1]]) for who in kp}
    ok = {who: kp[who][:, 2] > 0.3 for who in kp}
    fb = {who: R[f"{who}_face_box"][i].astype(float) * np.array([MA.SX, 1, MA.SX, 1]) for who in kp}
    fok = {who: bool(np.all(np.isfinite(fb[who])) and R[f"{who}_face_score"][i] > 0) for who in kp}

    def mouth(who):
        x0, y0, x1, y1 = fb[who]
        return (x0 + x1) / 2, y1 - 0.12 * (y1 - y0), (x1 - x0)

    if key == "demo":
        who = "child"
        for p_, q_ in MA.SKELETON:
            if ok[who][p_] and ok[who][q_]:
                ax.plot([xy[who][p_, 0], xy[who][q_, 0]], [xy[who][p_, 1], xy[who][q_, 1]], "-", color=C["body"], lw=1.6, solid_capstyle="round")
        ax.plot(xy[who][ok[who], 0], xy[who][ok[who], 1], "o", color=C["body"], ms=2.4)
        sm, hm = (xy[who][5] + xy[who][6]) / 2, (xy[who][11] + xy[who][12]) / 2
        ax.plot([sm[0], hm[0]], [sm[1], hm[1]], "-", color="white", lw=2.6)
        ax.plot([sm[0], hm[0]], [sm[1], hm[1]], "--", color=C["body"], lw=1.4)
        Lt = np.linalg.norm(sm - hm)
        ax.plot([hm[0], hm[0]], [hm[1], hm[1] - Lt * 1.05], ":", color="white", lw=1.6)
        ang = np.degrees(np.arctan2(sm[0] - hm[0], hm[1] - sm[1]))
        th1, th2 = sorted([-90.0, np.degrees(np.arctan2(sm[1] - hm[1], sm[0] - hm[0]))])
        for col, lw in (("white", 2.2), (C["body"], 1.2)):
            ax.add_patch(Arc((hm[0], hm[1]), 0.9 * Lt, 0.9 * Lt, theta1=th1, theta2=th2, color=col, lw=lw))
        label_box(ax, hm[0] + (0.8 * Lt if ang < 0 else -0.8 * Lt), hm[1] - 0.5 * Lt, f"{abs(ang):.0f}°", C["body"], bold=True)
        label_box(ax, sm[0], sm[1] - 95, t["trunk"], C["body"])
        label_box(ax, hm[0], hm[1] - Lt * 1.05 - 60, t["vertical"], "white", color=INK)
    elif key == "rja":
        who = "child"
        if fok[who]:
            x0, y0, x1, y1 = fb[who]; pad = 0.25 * (y1 - y0)
            ax.add_patch(Rectangle((x0 - pad, y0 - pad), (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad, fill=False, ec=C["face"], lw=1.5))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            yaw = float(R[f"{who}_head_pose"][i][1])
            ax.annotate("", xy=(cx + 170 * np.sin(np.radians(yaw)), cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=C["face"], lw=1.6))
            label_box(ax, cx, y0 - pad - 70, f"{t['head']} {yaw:.0f}°", C["face"])
        mx, my = act["examiner_mouth"][0] * W, act["examiner_mouth"][1] * H
        fw = fb["examiner"][2] - fb["examiner"][0] if fok["examiner"] else 120
        wx = mx - 0.45 * fw
        xs = np.linspace(wx - 0.5 * fw, wx + 0.5 * fw, 80)
        ax.plot(xs, my + 0.12 * fw * np.exp(-((xs - wx) / (0.3 * fw)) ** 2) * np.sin((xs - wx) / (0.02 * fw)), color=C["voice"], lw=1.3)
        bx, by = act["bubble_at"][0] * W, act["bubble_at"][1] * H
        ax.plot([bx + 10, mx - 0.05 * fw, bx + 70], [by + 50, my - 0.4 * fw, by + 50], color=C["lang"], lw=1.2)
        ax.text(bx, by, act["bubble"][lang], fontsize=8.5, ha="center", va="center", color=C["lang"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["lang"], lw=1.2))
    else:
        for who in ("child", "examiner"):
            if not fok[who]:
                continue
            mx, my, fw = mouth(who)
            xs = np.linspace(mx - 0.6 * fw, mx + 0.6 * fw, 90)
            pr = float(R["speech_child_prob" if who == "child" else "speech_adult_prob"][i])
            amp = 0.14 * fw if pr > 0.5 else 0.02 * fw
            ax.plot(xs, my + amp * np.exp(-((xs - mx) / (0.35 * fw)) ** 2) * np.sin((xs - mx) / (0.02 * fw)), color=C["voice"], lw=1.3)
            x0, y0, x1, y1 = fb[who]
            label_box(ax, (x0 + x1) / 2, y0 - 0.3 * (y1 - y0) - 40, t["speaking"] if pr > 0.5 else t["silent"], C["voice"])
    for who in ("child", "examiner"):
        if not fok[who]:
            continue
        x0, y0, x1, y1 = fb[who]
        xc, yb = (x0 + x1) / 2, y1 + (0.25 * (y1 - y0) + 75 if key == "rja" else 0.3 * (y1 - y0) + 45)
        if who == "examiner" and key == "rja":         # composed still: the label under the repainted head
            xc, yb = act["examiner_mouth"][0] * W + 0.1 * (x1 - x0), act["examiner_mouth"][1] * H + 0.85 * (y1 - y0) + 45
        label_box(ax, xc, yb, t[who], "#444444")


def mark_photo_time(ax, x, y, t_label="A", ha="center"):
    ax.axvline(x, color="#333333", lw=0.8, ls=":")
    ax.text(x, y, t_label, ha=ha, va="bottom", fontsize=FS, fontweight="bold", color="#333333", clip_on=False,
            transform=ax.get_xaxis_transform())


def spines(ax, keep=("bottom", "left")):
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(sp in keep)


def panel_B(L: Layout, key, lang, t, d, T, yaw, lean, ivs, a, b, t_img, x, y0, w):
    """Draws panel B; returns the values for panel C."""
    sel = (T >= a) & (T <= b); tt = T[sel] - a
    dur = sum(q - p for p, q in ivs); minutes = dur / 60
    if key in ("book", "free"):
        ax = L.axes(x, y0 + 0.16, w, PH - 0.16 - 0.36)
        segs = MA.speech_in(d, a, b)
        lane = {"child": 2, "examiner": 1}
        for s0, s1, who in segs:
            ax.broken_barh([(s0 - a, s1 - s0)], (lane[who] - 0.32, 0.64), color=PCOL[who], lw=0)
        tot, merged = MA.union_len([(s0, s1) for s0, s1, _ in segs])
        prev = a; gaps = []
        for s0, s1 in merged + [[b, b]]:
            if s0 > prev:
                gaps.append((prev - a, s0 - prev))
            prev = max(prev, s1)
        ax.broken_barh(gaps, (-0.32, 0.64), color="#8c8c8c", lw=0)
        ax.set_xlim(0, b - a); ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels([t["child"], t["examiner"], t["silence"]])
        for lab, col in zip(ax.get_yticklabels(), (PCOL["child"], PCOL["examiner"], "#555555")):
            lab.set_color(col)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, pad=1.5)
        ax.set_xlabel(t["xlab"], labelpad=2)
        spines(ax, ("bottom",))
        mark_photo_time(ax, t_img - a, 1.01)
        sf = 1 - tot / (b - a)
        return {"child": t["v_sil"].format(sf=sf, sil=(b - a) * sf, dur=b - a), "ck": "sil_book" if key == "book" else "sil_free"}
    if key == "demo":
        ax = L.axes(x, y0 + 0.16, w, PH - 0.16 - 0.36)
        # 2026-10-30: the absolute tilt (what the feature thresholds, and what panel A shows), and the time points without
        # a trunk angle (shoulders and hips not all detected) left as gaps on a grey band instead of being joined by
        # straight lines (the signed, interpolated trace of 2026-10-27 looked unlike panel A and drew data that are not there)
        y = np.abs(lean[sel])
        big = y > MA.LEAN_DEG
        ax.fill_between(tt, 0, 62, where=big, color=C["body"], alpha=0.22, lw=0, step="mid")
        miss = ~np.isfinite(y)
        ax.fill_between(tt, 0, 62, where=miss, color="#dddddd", alpha=0.8, lw=0, step="mid")
        ax.plot(tt, y, "-", color=C["body"], lw=1.0)
        ax.axhline(MA.LEAN_DEG, color=GREY, lw=0.7, ls="--")
        ax.text(0.5, MA.LEAN_DEG + 2, t["thr"], ha="left", va="bottom", fontsize=FS, color=GREY)
        if miss.any():                                   # label the longest stretch without a trunk angle, inside it
            idx = np.where(miss)[0]
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            run = max(runs, key=len)
            if len(run) >= 12:
                ax.text((tt[run[0]] + tt[run[-1]]) / 2, 50, t["nodet"], ha="center", va="center", fontsize=FS, color=GREY,
                        linespacing=1.0)
        ax.set_xlim(0, b - a); ax.set_ylim(0, 62); ax.set_yticks([0, 20, 40, 60])
        ax.set_ylabel(t["lean"], labelpad=2); ax.set_xlabel(t["xlab"], labelpad=2)
        ax.tick_params(length=2, pad=1.5)
        spines(ax)
        mark_photo_time(ax, t_img - a, 1.01)
        n_big = int(np.sum(big))
        return {"child": t["v_demo"].format(rate=n_big / minutes, tilt=n_big * 0.25, dur=dur), "ck": "tilt"}
    # rja: speech with the numbered bids over the activity, and the head yaw around the first bid
    segs = MA.speech_in(d, a, b); bids = MA.bids_in(d, a, b)
    ax = L.axes(x, y0 + 0.17, w, 0.36)
    lane = {"child": 1, "examiner": 0}
    for s0, s1, who in segs:
        ax.broken_barh([(s0 - a, s1 - s0)], (lane[who] - 0.32, 0.64), color=PCOL[who], lw=0)
    for k, (s0, _s1, _w) in enumerate(bids):
        ax.plot([s0 - a, s0 - a], [-0.5, 1.5], "-", color=C["lang"], lw=1.2)
        ax.text(s0 - a + 0.4, 1.02, str(k + 1), transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=FS,
                color=C["lang"], fontweight="bold", clip_on=False)
    ax.text(1.0, 1.02, t["bids"], transform=ax.transAxes, ha="right", va="bottom", fontsize=FS, color=C["lang"])
    ax.set_xlim(0, b - a); ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0]); ax.set_yticklabels([t["child"], t["examiner"]])
    for lab, col in zip(ax.get_yticklabels(), (PCOL["child"], PCOL["examiner"])):
        lab.set_color(col)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, pad=1.5)
    ax.set_xlabel(t["xlab"], labelpad=1)
    spines(ax, ("bottom",))
    mark_photo_time(ax, t_img - a, 1.02, ha="right")
    x0 = bids[0][0]
    sw, med, t_peak = MA.head_swing(T, yaw, x0); z = MA.head_swing_z(T, yaw, x0, ivs)
    h3 = PH - (0.17 + 0.36 + 0.37) - 0.36
    ax3 = L.axes(x, y0 + 0.17 + 0.36 + 0.37, w, h3)
    zsel = (T >= x0 - 5) & (T <= x0 + 7)
    yz = yaw[zsel]                                   # undetected frames left as gaps (2026-10-30; was interpolated)
    ax3.axvspan(-MA.GAZE_BASELINE_SEC, 0, color="#d0d0d0", alpha=0.6, lw=0)
    ax3.axvspan(0, MA.GAZE_RESPONSE_SEC, color=C["lang"], alpha=0.16, lw=0)
    ax3.plot(T[zsel] - x0, yz, "-", color=C["face"], lw=1.2)
    ax3.axhline(med, color=GREY, lw=0.7, ls="--")
    k_pk = int(np.argmin(np.abs(T - t_peak)))
    sgn = 1 if yaw[k_pk] > med else -1
    ax3.annotate("", xy=(t_peak - x0, med + sgn * sw), xytext=(t_peak - x0, med), arrowprops=dict(arrowstyle="<->", color=C["face"], lw=1.1))
    ax3.text(t_peak - x0, med + sgn * (sw + 2), f"{sw:.0f}°", fontsize=FS, color=C["face"], ha="center",
             va=("bottom" if sgn > 0 else "top"), fontweight="bold")
    ax3.axvline(0, color=C["lang"], lw=1.2)
    # limits that leave room for the swing label beyond the arrow tip (label about 0.17 in tall)
    lo_n, hi_n = min(np.nanmin(yz), med - sw), max(np.nanmax(yz), med + sw)
    top, bot = hi_n + 0.12 * (hi_n - lo_n), lo_n - 0.12 * (hi_n - lo_n)
    k = 0.17 / h3
    if sgn < 0:
        bot = min(bot, (med - sw - 2 - k * top) / (1 - k))
    else:
        top = max(top, (med + sw + 2 - k * bot) / (1 - k))
    ax3.set_ylim(bot, top)
    ax3.text(-1.0, 0.97, t["baseline"], transform=ax3.get_xaxis_transform(), ha="center", va="top", fontsize=FS, color=GREY)
    ax3.text(1.5, 0.97, t["window"], transform=ax3.get_xaxis_transform(), ha="center", va="top", fontsize=FS, color=C["lang"])
    ax3.set_xlim(-5, 7)
    ax3.set_xlabel(t["from_bid"], labelpad=1); ax3.set_ylabel(t["yaw"], labelpad=2)
    ax3.tick_params(length=2, pad=1.5)
    spines(ax3)
    ztxt = f"{z:+.2f}".replace("-", "−")
    return {"child": t["v_rja"].format(rate=len(bids) / minutes, n=len(bids), sw=sw, z=ztxt), "ck": None}


# one-sided 95% bootstrap bounds in the designated direction (results/onesided_v2/designated_onesided.csv, 2 decimals)
BOUND = {"tilt": "≥ +0.23", "sil_free": "≥ +0.19", "sil_book": "≥ +0.04", "turn": "≤ +0.02", "bids": "≥ −0.09"}


def cohort_text(key: str, t: dict) -> str:
    def one(k):
        r, _lo, _hi, n, _q = MA.COHORT[k]
        return t["c_one"].format(r=r, b=BOUND[k], n=n)
    if key == "rja":
        return f"{t['c_bids']}\n{one('bids')}\n{t['c_turn']}\n{one('turn')}"
    return one({"demo": "tilt", "book": "sil_book", "free": "sil_free"}[key])


def chain_layout(key: str, lang: str, t: dict, values: dict, total_w: float):
    """Wrapped lines of the five boxes and their geometry (inches)."""
    spec = [("manual_h", t["manual"][key], "#555555", 0.24), ("sign_h", t["sign"][key], "#555555", 0.205),
            ("def_h", t["def"][key], "#555555", 0.235), ("val_h", values["child"], "#b25a16", 0.155),
            ("res_h", values["cohort"], "#1f5fa6", 0.165)]
    gap, pad = 0.11, 0.055
    avail = total_w - gap * (len(spec) - 1)
    boxes, x = [], 0.0
    for h, body, col, frac in spec:
        w = frac * avail
        lines = wrap(body, (w - 2 * pad) * 72, lang)
        assert text_width(t[h], FS, bold=True) <= (w - 2 * pad) * 72 + 1, f"heading too wide: {t[h]}"
        boxes.append(dict(x=x, w=w, head=t[h], lines=lines, col=col))
        x += w + gap
    return boxes, gap, pad


def draw_chain(L: Layout, boxes, gap, pad, x0, y_top, head_h, line_h, body_h):
    from matplotlib.patches import FancyBboxPatch
    total_w = boxes[-1]["x"] + boxes[-1]["w"]
    box_h = head_h + body_h
    ax = L.axes(x0, y_top, total_w, box_h)
    ax.set_xlim(0, total_w); ax.set_ylim(box_h, 0); ax.axis("off")
    for k, bx in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((bx["x"], 0), bx["w"], box_h, boxstyle="round,pad=0,rounding_size=0.04", fc="white", ec=bx["col"], lw=0.9))
        ax.add_patch(FancyBboxPatch((bx["x"], 0), bx["w"], head_h, boxstyle="round,pad=0,rounding_size=0.04", fc=bx["col"], ec=bx["col"], lw=0.9))
        ax.text(bx["x"] + bx["w"] / 2, head_h / 2, bx["head"], ha="center", va="center", fontsize=FS, fontweight="bold", color="white")
        ax.text(bx["x"] + pad, head_h + 0.055, "\n".join(bx["lines"]), ha="left", va="top", fontsize=FS, color=INK, linespacing=1.22)
        if k < len(boxes) - 1:
            xa = bx["x"] + bx["w"]
            ax.annotate("", xy=(xa + gap - 0.01, box_h / 2), xytext=(xa + 0.01, box_h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.9, mutation_scale=7))


def render(key: str, lang: str, out: Path, plt, cache: dict) -> None:
    pid = MA.ACT[key].get("pid", MA.PID)
    if pid not in cache:
        cache[pid] = {"session": MA.load_session(pid), "R": np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")}
    d, T, yaw, lean, spans = cache[pid]["session"]
    R = cache[pid]["R"]
    t = TXT[lang]
    task, t_img = MA.ACT[key]["task"], MA.ACT[key]["t_img"]
    ivs = spans[task]; a, b = ivs[0][0], ivs[-1][1]
    i = int(np.argmin(np.abs(R["t"] - t_img)))
    img = MA.IMG_DIR / f"{pid}_{int(t_img)}_final.png"
    if not img.exists():
        img = MA.IMG_DIR / f"{pid}_{int(t_img)}_blur0_s0.75_seed2.png"
    # geometry (inches from the top): strip, row A|B, row C. The session strip was dropped on 2026-10-30 at the user's
    # request (--strip draws it again, as in the figures of 2026-10-29).
    y_strip, y0 = (0.22, 0.70) if STRIP else (None, 0.26)
    x_photo, w_photo = 0.20, 3.30
    x_b, w_b = 4.27, FW - 4.27 - 0.06
    head_h, line_h = 0.21, FS * 1.22 / 72
    # panel B needs a figure to draw into, but panel C's height (hence the figure's) comes from its wrapped text:
    # wrap first with the values of panel B computed on a scratch figure
    tmp = plt.figure(figsize=(FW, 5)); vals = panel_B(Layout(tmp, 5), key, lang, t, d, T, yaw, lean, ivs, a, b, t_img, x_b, y0, w_b)
    plt.close(tmp)
    vals["cohort"] = cohort_text(key, t)
    boxes, gap, pad = chain_layout(key, lang, t, vals, FW - 0.20 - 0.06)
    n_lines = max(len(bx["lines"]) for bx in boxes)
    body_h = 0.055 + n_lines * line_h + 0.07
    y_c = y0 + PH + 0.20
    fh = y_c + head_h + body_h + 0.04
    fig = plt.figure(figsize=(FW, fh))
    L = Layout(fig, fh)
    if STRIP:
        draw_strip(L, lang, spans, task, t, y_strip)
    axp = L.axes(x_photo, y0, w_photo, PH)
    draw_photo(axp, key, lang, R, i, img, t)
    panel_B(L, key, lang, t, d, T, yaw, lean, ivs, a, b, t_img, x_b, y0, w_b)
    draw_chain(L, boxes, gap, pad, 0.20, y_c, head_h, line_h, body_h)
    for letter, (x, y) in (("A", (0.0, y0 - 0.02)), ("B", (x_b - 0.62, y0 - 0.02)), ("C", (0.0, y_c - 0.02))):
        L.text(x, y, letter, fontsize=10, fontweight="bold", va="top", ha="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out, f"({FW:.2f} x {fh:.2f} in; box lines {n_lines})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=["en", "ja"], choices=["en", "ja"])
    ap.add_argument("--only", nargs="+", default=list(MA.ACT), choices=list(MA.ACT))
    ap.add_argument("--pid", required=True, help="the session drawn (release: no default)")
    ap.add_argument("--image-dir", type=Path, required=True, help="folder of the stills <ID>_<int(t_img)>_final.png")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--strip", action="store_true", help="draw the session strip above panels A and B (dropped by default since 2026-10-30)")
    a = ap.parse_args()
    global STRIP
    STRIP = a.strip
    MA.PID, MA.IMG_DIR = a.pid, a.image_dir
    a.out_dir.mkdir(parents=True, exist_ok=True)
    plt = setup()
    cache: dict = {}
    for key in a.only:
        for lang in a.lang:
            render(key, lang, a.out_dir / (f"fig_act_{key}.png" if lang == "en" else f"fig_act_{key}_ja.png"), plt, cache)


if __name__ == "__main__":
    main()
