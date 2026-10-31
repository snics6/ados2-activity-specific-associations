"""Figure "from one recording to the signals of two persons in four modalities" (the separation of the child and the
examiner), for the Frontiers manuscript (replaces the old pipeline figure, 2026-10-26).

Three rows:
  A  flow diagram: recording -> video chain (persons, faces, persons over the session) and audio chain (hand transcripts
     of 15 sessions -> who-is-speaking detector) -> which person is the child (mouth movement) -> child / examiner
  B  the signals each person carries, by modality, and the number of the 55 features built from them
  C  20 s of one session (real data): sound, the detector's two probabilities, the two mouths, the assigned speech
     segments and the voice pitch by speaker

Numbers in the boxes come from gen3/README.md (role detector, person identification) and the manuscript; the real strip
is computed from gen3/outputs/<ID>/roles/<ID>_roles_v2.npz, the session file of the paper and the audio primitives.

Usage (repo root):
  python figures/make_fig_separation.py --pid ID --t0 SECONDS --a-image IMAGE --a-t SECONDS [--win 20] [--lang en ja]
Outputs: $ADOS_ROOT/paper/figures/separation/fig_separation_<lang>.png / .pdf
Release note: the session, its times and the background image were defaults of one child's recording in the research
copy; they are now required arguments (no participant data are distributed).

2026-10-27: --size print (the default) draws panel A alone at its final size (7.0 in wide, text >= 8 pt; draw_A_print),
which is the manuscript's Figure 1 (copied to latex/figures_v2/fig2_separation[_ja].png); --size poster keeps the
former 17-in layout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import (ANALYSIS_DIR, FIGURES_OUT, GEN3_ROOT, PAPER_DIR, PROCESSED_MEDIA_DIR, TABLES_OUT,  # noqa: E402
                        participant_output_dir)
from make_fig_feature_modalities import COL, FEATURES, PCOL  # noqa: E402

PAPER = PAPER_DIR
OUT_DIR = FIGURES_OUT / "separation"
SESS_DIR = ANALYSIS_DIR / "sessions"
RAW_DIR = PROCESSED_MEDIA_DIR
# inputs of panel A and the audio clip (sepA_data.py writes sepA_data.json; moved from a session scratchpad 2026-10-29)
SCRATCH = ANALYSIS_DIR / "fig_separation"

GREY = "#555555"
LIGHT = "#f4f4f4"

TXT = {
    "en": {
        "title": "From one recording to the signals of two persons in four modalities",
        "A": "A  Separating the child and the examiner",
        "B": "B  The signals each person carries, and the 55 features built from them in every activity",
        "C": "C  Twenty seconds of one session (pretend play): the audio and the two mouths agree on who is speaking",
        "rec_h": "Recording",
        "rec": "one camera\nvideo 29.97 frames/s\n1440 × 1080\naudio 48 kHz\n→ 16 kHz mono\nmedian 54 min",
        "video": "Video", "audio": "Audio",
        "v1_h": "1  People and bodies",
        "v1": "YOLO11x-pose: every person and 17 body keypoints in every frame; detections linked into tracks by box overlap",
        "v2_h": "2  Faces",
        "v2": "InsightFace in each person box: face box, 68 3-D landmarks → head orientation and mouth opening; 512-d face embedding",
        "v3_h": "3  Persons over the session",
        "v3": "tracks grouped into persons by clustering their face embeddings; a track is cut where the identity of its faces changes",
        "a1_h": "5  Training data: hand transcripts of 15 sessions",
        "a1": "transcribed by hand with speaker labels (child / examiner / parent) and aligned to the session clock; 22% of the child's speech overlaps the adult's, so the two probabilities are separate",
        "a2_h": "4  Who is speaking",
        "a2": "WavLM-large features + small temporal model → every 20 ms: p(child speaking) and p(adult speaking), both allowed at once. Leave-one-session-out F1: child 0.77, adult 0.90 (an off-the-shelf diarizer, even with oracle assignment: 0.47, 0.74)",
        "trains": "trains",
        "j_h": "6  Which person is the child?",
        "j": "for each person, mouth movement when only the child speaks minus when only the adult speaks, in SD units (d). The largest d is the child; the examiner is the adult present throughout. Checked by eye for all 59 sessions. Mouth movement leads the detector by about 0.2 s in every session.",
        "child": "child", "examiner": "examiner",
        "mouth_lbl": "mouth opening\nper person", "prob_lbl": "p(child), p(adult)\nevery 20 ms",
        "to_B": "signals\nper person (B)",
        "col": ["Body  (video)", "Face  (video)", "Voice  (audio)", "Language  (transcript)"],
        "colcount": ["15 features", "20 features", "17 features", "1 feature"],
        "row": ["Child", "Examiner", "Dyad"], "rowcount": ["23 features", "20 features", "12 features"],
        "cells": [
            ["17 keypoints → upper-body speed, wrist speed, wrist oscillation 2–6 Hz, trunk tilt, large trunk tilt rate",
             "head orientation, looking at the partner (gaze), action units, valence, arousal, smile, face visible",
             "the child's speech segments → time speaking, utterances per min, utterance length; pitch, loudness and laughter within them",
             "—"],
            ["the same signals as for the child",
             "the same signals as for the child",
             "the examiner's speech segments → time speaking, utterances per min, utterance length, pitch",
             "words with their times → attention bids (\"look!\"), attention-bid rate"],
            ["movement synchrony in excess of chance, interpersonal distance",
             "mutual gaze in excess of chance, smile after the other's smile, head turn after a bid; looks after the other speaks (face × voice)",
             "replies within 2 s, reply gap, silent fraction",
             "—"],
        ],
        "foot_B": "Counts are of the 55 features of the broad feature set (Supplementary Table S3).",
        "lanes": ["sound (camera microphone)", "speech detector", "child's mouth (video)", "examiner's mouth (video)", "speech assigned to", "voice pitch by speaker (Hz)"],
        "pc": "p(child speaking)", "pa": "p(adult speaking)",
        "seg_child": "child", "seg_exam": "examiner",
        "xlabel": "time in the session (s)",
        "note_C": "mouth movement: SD of the inner-lip opening in 0.5-s windows (video). Shading: where the detector's probability for that person exceeds 0.5.\nOver the whole session, d = {dc:+.2f} for the person who is the child and {de:+.2f} for the examiner.",
    },
    "ja": {
        "title": "1 本の録画から、2 人 × 4 モダリティの信号へ",
        "A": "A  子どもと検査者を分ける",
        "B": "B  それぞれの人が持つ信号と、そこから活動ごとに作る 55 特徴",
        "C": "C  あるセッションの 20 秒（ごっこ遊び）：音声と 2 人の口の動きが「誰が話しているか」で一致する",
        "rec_h": "録画",
        "rec": "カメラ 1 台\n映像 29.97 フレーム/秒\n1440 × 1080\n音声 48 kHz\n→ 16 kHz モノラル\n中央値 54 分",
        "video": "映像", "audio": "音声",
        "v1_h": "1  人物と体",
        "v1": "YOLO11x-pose：全フレームで全員の人物枠と 17 点の関節。枠の重なりで追跡につなぐ",
        "v2_h": "2  顔",
        "v2": "各人物枠の中で InsightFace：顔枠、68 点の 3 次元ランドマーク → 頭の向きと口の開き、512 次元の顔ベクトル",
        "v3_h": "3  セッション全体の人物",
        "v3": "追跡を顔ベクトルのクラスタリングで人物にまとめる。顔の人物が変わる所で追跡を切る",
        "a1_h": "5  学習データ：15 セッションの人手書き起こし",
        "a1": "話者ラベル（子ども／検査者／保護者）付きで人手で書き起こし、セッション時刻に合わせた。子どもの発話の 22% は大人と重なるので、2 つの確率は別々に出す",
        "a2_h": "4  誰が話しているか",
        "a2": "WavLM-large の特徴 ＋ 小さな時系列モデル → 20 ms ごとに p(子どもが話す) と p(大人が話す)。同時に 1 も許す。1 セッション抜きの F1：子ども 0.77、大人 0.90（既製の話者分離は正解を見て割り当てても 0.47、0.74）",
        "trains": "学習",
        "j_h": "6  どの人物が子どもか",
        "j": "人物ごとに、子どもだけが話す時刻の口の動きから大人だけが話す時刻の口の動きを引き、SD で割る（d）。d が最大の人物が子ども、ずっといる大人が検査者。59 セッションすべて目視で確認。口の動きはどのセッションでも検出器より約 0.2 秒先行する。",
        "child": "子ども", "examiner": "検査者",
        "mouth_lbl": "人物ごとの\n口の開き", "prob_lbl": "p(子ども), p(大人)\n20 ms ごと",
        "to_B": "人ごとの\n信号（B）",
        "col": ["体（映像）", "顔（映像）", "声（音声）", "言語（書き起こし）"],
        "colcount": ["15 特徴", "20 特徴", "17 特徴", "1 特徴"],
        "row": ["子ども", "検査者", "二者"], "rowcount": ["23 特徴", "20 特徴", "12 特徴"],
        "cells": [
            ["17 点の関節 → 上半身の速さ、手首の速さ、手首の 2〜6 Hz の振動、上体の傾き、大きな傾きの頻度",
             "頭の向き、相手を見る（視線）、アクションユニット、快・不快、覚醒度、笑顔、顔が映っている",
             "子どもの発話区間 → 話している時間、1 分あたりの発話数、発話の長さ。その中での声の高さ、大きさ、笑い",
             "—"],
            ["子どもと同じ信号",
             "子どもと同じ信号",
             "検査者の発話区間 → 話している時間、1 分あたりの発話数、発話の長さ、声の高さ",
             "時刻付きの語 → 呼びかけ語（「みて」など）、呼びかけの頻度"],
            ["偶然を超える動きの同期、2 人の距離",
             "偶然を超える見つめ合い、相手の笑顔の後の笑顔、呼びかけ後の頭の振れ。相手の発話の後に見る（顔 × 声）",
             "2 秒以内の返事、返事までの間、沈黙の割合",
             "—"],
        ],
        "foot_B": "数は広い特徴集合の 55 特徴の内訳（補足表 S3）。",
        "lanes": ["音（カメラのマイク）", "発話の検出器", "子どもの口の動き（映像）", "検査者の口の動き（映像）", "発話の割り当て", "声の高さ、話者別（Hz）"],
        "pc": "p(子どもが話す)", "pa": "p(大人が話す)",
        "seg_child": "子ども", "seg_exam": "検査者",
        "xlabel": "セッション時刻（秒）",
        "note_C": "口の動き：唇の内側の開きの 0.5 秒窓での標準偏差（映像）。網掛け：その人の検出器の確率が 0.5 を超える時刻。\nセッション全体での d は、子どもの人物で {dc:+.2f}、検査者で {de:+.2f}。",
    },
}


def wrap(s: str, width: int) -> str:
    """Wrap text; Japanese by character count, English by words."""
    if any(ord(c) > 0x2E80 for c in s):
        out, line, n = [], "", 0
        i = 0
        while i < len(s):
            c = s[i]
            if c == "\n":
                out.append(line); line, n = "", 0; i += 1; continue
            # keep ASCII tokens (numbers, latin words) together
            if c.isascii() and not c.isspace():
                j = i
                while j < len(s) and s[j].isascii() and not s[j].isspace() and s[j] != "\n":
                    j += 1
                tok = s[i:j]; w = len(tok) * 0.55
                if n + w > width and line:
                    out.append(line); line, n = "", 0
                line += tok; n += w; i = j; continue
            w = 0.55 if c.isascii() else 1.0
            if n + w > width and line and c not in "、。）」":
                out.append(line); line, n = "", 0
            line += c; n += w; i += 1
        if line:
            out.append(line)
        return "\n".join(out)
    import textwrap
    return "\n".join(textwrap.fill(p, width=int(width * 1.6)) for p in s.split("\n"))


def setup_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, head, body, fc="white", ec=GREY, hc=None, head_fs=10.5, body_fs=8.6, width=24, lw=1.4):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec=ec, lw=lw, mutation_aspect=1.0))
    if head:
        ax.text(x + w / 2, y + h - 2.2, head, ha="center", va="top", fontsize=head_fs, fontweight="bold", color=hc or ec)
    if body:
        ax.text(x + 1.6, y + h - (9.0 if head else 2.5), wrap(body, width), ha="left", va="top", fontsize=body_fs, color="#222222", linespacing=1.25)


def arrow(ax, p, q, color=GREY, lw=1.6, style="-|>", rad=0.0, ls="-"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def draw_A(ax, t):
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    # recording
    box(ax, 1, 26, 12.5, 48, t["rec_h"], t["rec"], fc="#eeeeee", ec="#333333", body_fs=9.0, width=13)
    # chain headers
    ax.text(16.5, 99.5, t["video"], fontsize=10.5, fontweight="bold", color=COL["body"], va="top")
    ax.text(16.5, 57.5, t["audio"], fontsize=10.5, fontweight="bold", color=COL["voice"], va="top")
    # video chain
    vy, vh = 70, 24
    box(ax, 16, vy, 17.5, vh, t["v1_h"], t["v1"], ec=COL["body"], width=21)
    box(ax, 36, vy, 17.5, vh, t["v2_h"], t["v2"], ec=COL["body"], width=21)
    box(ax, 56, vy, 17.5, vh, t["v3_h"], t["v3"], ec=COL["body"], width=21)
    # audio chain: the detector, with its training data beneath it
    box(ax, 16, 30, 36, 23, t["a2_h"], t["a2"], ec=COL["voice"], width=44)
    box(ax, 16, 2, 36, 20, t["a1_h"], t["a1"], ec=COL["voice"], width=44, fc="#f3f7fc")
    arrow(ax, (34, 22), (34, 30), color=COL["voice"])
    ax.text(35.5, 26, t["trains"], fontsize=8.2, color=COL["voice"], ha="left", va="center")
    # join
    box(ax, 77, 24, 17.5, 62, t["j_h"], t["j"], ec="#333333", fc="#fff8e6", width=21)
    # arrows: recording -> chains
    arrow(ax, (13.5, 64), (16, 82), rad=-0.25)
    arrow(ax, (13.5, 42), (16, 41.5), rad=0.0)
    arrow(ax, (33.5, vy + vh / 2), (36, vy + vh / 2))
    arrow(ax, (53.5, vy + vh / 2), (56, vy + vh / 2))
    # chains -> join
    arrow(ax, (73.5, vy + vh / 2), (77, 74), rad=-0.2)
    ax.text(64.75, 66.5, t["mouth_lbl"], fontsize=8.0, color=COL["body"], ha="center", va="top", linespacing=1.2)
    arrow(ax, (52, 41.5), (77, 41.5), color=COL["voice"])
    ax.text(64.5, 38.5, t["prob_lbl"], fontsize=8.0, color=COL["voice"], ha="center", va="top", linespacing=1.2)
    # join -> child / examiner tags
    from matplotlib.patches import FancyBboxPatch
    for lab, yy, col in ((t["child"], 68, PCOL["child"]), (t["examiner"], 44, PCOL["examiner"])):
        arrow(ax, (94.5, yy), (95.6, yy), color=col)
        ax.add_patch(FancyBboxPatch((95.8, yy - 4.5), 4.6, 9, boxstyle="round,pad=0.4", fc=col, ec="none"))
        ax.text(98.1, yy, lab, fontsize=8.8, color="white", fontweight="bold", ha="center", va="center")
    ax.text(98.1, 26, t["to_B"], fontsize=8.0, color=GREY, ha="center", va="top", linespacing=1.2)
    arrow(ax, (98.1, 37), (98.1, 29), color=GREY, style="-|>")


def draw_B(ax, t):
    from matplotlib.patches import Rectangle
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    cols = [("body", 11, 22.5), ("face", 34, 22.5), ("voice", 57, 22.5), ("lang", 80, 20)]
    rows = [("child", 58, 30), ("examiner", 30, 26), ("pair", 1, 27)]
    for k, (key, x, w) in enumerate(cols):
        ax.add_patch(Rectangle((x, 90), w, 10, fc=COL[key], ec="none"))
        ax.text(x + 1.2, 95, t["col"][k], fontsize=10.5, fontweight="bold", color="white", va="center")
        ax.text(x + w - 1.2, 95, t["colcount"][k], fontsize=9, color="white", va="center", ha="right")
    for r, (who, y, h) in enumerate(rows):
        ax.add_patch(Rectangle((0.3, y), 10.2, h, fc=PCOL[who], ec="none", alpha=0.12))
        ax.text(5.4, y + h / 2 + 4, t["row"][r], fontsize=11, fontweight="bold", color=PCOL[who], ha="center", va="center")
        ax.text(5.4, y + h / 2 - 5, t["rowcount"][r], fontsize=8.8, color=PCOL[who], ha="center", va="center")
        for k, (key, x, w) in enumerate(cols):
            ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=COL[key], lw=1.0, alpha=1.0))
            txt = t["cells"][r][k]
            ax.text(x + 1.0, y + h - 2.0, wrap(txt, 23 if key != "lang" else 20), fontsize=9.2, va="top", ha="left", color="#222222", linespacing=1.25)
    ax.text(0.3, -3.5, t["foot_B"], fontsize=8.4, color=GREY, va="top")


# ---------------------------------------------------------------- visual panel A (stages drawn on a synthetic frame)
COCO_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
              (12, 14), (14, 16)]
PERSON_COL = {0: "#6d597a", 1: "#b56576"}      # unnamed persons at stages 3 and 6 (person 0, person 1)
TXT_A = {
    "en": {
        "rec_h": "Recording", "rec_s": "one camera: video 29.97 frames/s, audio 48 kHz",
        "v1_h": "1  People and bodies", "v1_s": "person boxes and 17 body keypoints in every frame, linked into tracks",
        "v2_h": "2  Faces", "v2_s": "68 landmarks, head orientation, mouth opening and a face embedding per face",
        "v3_h": "3  Persons over the session", "v3_s": "faces of the whole session grouped into persons by their embeddings",
        "v3_t": "when each person's face is seen",
        "a1_h": "5  Training data", "a1_s": "15 sessions transcribed by hand with the speaker of each utterance",
        "a2_h": "4  Who is speaking", "a2_s": "the probability that the child, and that an adult, is speaking, every 20 ms",
        "j_h": "6  Which person is the child?", "j_s": "the person whose mouth moves more when only the child speaks is the child",
        "o_h": "Child and examiner", "o_s": "checked by eye for all 59 sessions; every signal in B carries the role",
        "person": "person", "min": "min", "sound": "sound", "pc": "p(child)", "pa": "p(adult)",
        "child_only": "only the child speaks", "adult_only": "only the adult speaks", "mouth_y": "mouth movement",
        "child": "child", "examiner": "examiner", "lab_child": "child", "lab_exam": "examiner", "trains": "trains",
        "dsub": "d = {d:+.2f}",
    },
    "ja": {
        "rec_h": "録画", "rec_s": "カメラ 1 台：映像 29.97 フレーム/秒、音声 48 kHz",
        "v1_h": "1  人物と体", "v1_s": "全フレームで人物の枠と 17 点の関節を検出し、追跡につなぐ",
        "v2_h": "2  顔", "v2_s": "顔ごとに 68 点、頭の向き、口の開き、顔ベクトルを求める",
        "v3_h": "3  セッション全体の人物", "v3_s": "セッション全体の顔を顔ベクトルで人物にまとめる",
        "v3_t": "各人物の顔が見える時刻",
        "a1_h": "5  学習データ", "a1_s": "各発話の話者を付けて人手で書き起こした 15 セッション",
        "a2_h": "4  誰が話しているか", "a2_s": "子どもが話している確率と大人が話している確率を 20 ms ごとに出す",
        "j_h": "6  どの人物が子どもか", "j_s": "子どもだけが話す時に口がよく動く人物が子ども",
        "o_h": "子どもと検査者", "o_s": "59 セッションすべて目視で確認。B のすべての信号がこの役割を持つ",
        "person": "人物", "min": "分", "sound": "音", "pc": "p(子ども)", "pa": "p(大人)",
        "child_only": "子どもだけが話す", "adult_only": "大人だけが話す", "mouth_y": "口の動き",
        "child": "子ども", "examiner": "検査者", "lab_child": "子ども", "lab_exam": "検査者", "trains": "学習",
        "dsub": "d = {d:+.2f}",
    },
}


def syn_coords(arr, W, H):
    """Stored grid (1440 x 1080, 4:3 pixels) -> pixels of the synthetic image (W x H, 16:9 display)."""
    sx = (4 / 3) * W / 1920; sy = H / 1080
    a = np.asarray(arr, float).copy()
    if a.ndim == 1:
        a[[0, 2]] *= sx; a[[1, 3]] *= sy
    else:
        a[:, 0] *= sx; a[:, 1] *= sy
    return a


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def face_crop(img, box, pad=0.45, size=200):
    from PIL import Image
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * (1 + 2 * pad) / 2
    X0, Y0, X1, Y1 = int(max(0, cx - s)), int(max(0, cy - s)), int(min(W, cx + s)), int(min(H, cy + s))
    crop = Image.fromarray(img[Y0:Y1, X0:X1]).resize((size, size))
    scale = size / (X1 - X0)
    return np.asarray(crop), (X0, Y0, scale)


def load_A(pid, t_img, image_path, data_path):
    from PIL import Image
    img = np.asarray(Image.open(image_path).convert("RGB")); H, W = img.shape[:2]
    det = json.load(open(image_path.with_name(image_path.stem + "_detections.json")))
    R = np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
    i = int(np.argmin(np.abs(R["t"] - t_img)))
    ref = {r: syn_coords(R[f"{r}_body_box"][i], W, H) for r in ("child", "examiner")}
    roles = json.load(open(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.json"))["roles"]
    person_id = {r: int(roles[r]["identity"]) for r in roles}          # pipeline person number of each role
    role_of_person, role_of_face = {}, {}
    for k, p in enumerate(det["persons"]):
        role_of_person[k] = max(ref, key=lambda r: iou(p["box"], ref[r]))
    for k, f in enumerate(det["faces"]):
        cx, cy = (f["box"][0] + f["box"][2]) / 2, (f["box"][1] + f["box"][3]) / 2
        inside = [j for j, p in enumerate(det["persons"]) if p["box"][0] <= cx <= p["box"][2] and p["box"][1] <= cy <= p["box"][3]]
        j = inside[0] if inside else int(np.argmin([np.hypot(cx - (p["box"][0] + p["box"][2]) / 2, cy - p["box"][1]) for p in det["persons"]]))
        role_of_face[k] = role_of_person[j]
    data = json.load(open(data_path))
    return dict(img=img, W=W, H=H, det=det, role_of_person=role_of_person, role_of_face=role_of_face, person_id=person_id,
                data=data, roles=roles)


def draw_frame(ax, A, bodies=False, faces=False, sc=1.0, label_fs=8):
    ax.imshow(A["img"]); ax.set_xlim(0, A["W"]); ax.set_ylim(A["H"], 0); ax.axis("off")
    from matplotlib.patches import Rectangle
    if bodies:
        for k, p in enumerate(A["det"]["persons"]):
            x0, y0, x1, y1 = p["box"]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=COL["body"], lw=1.6 * sc))
            kp = np.asarray(p["kpts"])
            for a_, b_ in COCO_EDGES:
                if kp[a_, 2] > 0.3 and kp[b_, 2] > 0.3:
                    ax.plot([kp[a_, 0], kp[b_, 0]], [kp[a_, 1], kp[b_, 1]], "-", color=COL["body"], lw=1.8 * sc, solid_capstyle="round")
            ok = kp[:, 2] > 0.3
            ax.plot(kp[ok, 0], kp[ok, 1], "o", color=COL["body"], ms=3 * sc)
            ax.text(x0 + 4, y0 + 4, f"{int(A['person_id'][A['role_of_person'][k]])}", fontsize=label_fs, color="white", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc=COL["body"], ec="none"))
    if faces:
        for k, f in enumerate(A["det"]["faces"]):
            x0, y0, x1, y1 = f["box"]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=COL["face"], lw=1.6 * sc))
            l = np.asarray(f["lmk68"])
            ax.plot(l[:, 0], l[:, 1], ".", color=COL["face"], ms=1.6 * sc)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            yaw = np.radians(f["pose"][1]); L = 0.9 * (x1 - x0)
            ax.annotate("", xy=(cx + L * np.sin(yaw), cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=COL["face"], lw=1.8 * sc))


def draw_crop(ax, A, role, lips=False, border=None, label=None, label_col=None, sc=1.0, label_fs=8.5):
    f = next(f for k, f in enumerate(A["det"]["faces"]) if A["role_of_face"][k] == role)
    crop, (X0, Y0, s) = face_crop(A["img"], f["box"])
    ax.imshow(crop); ax.set_xticks([]); ax.set_yticks([])
    if lips:
        l = (np.asarray(f["lmk68"])[:, :2] - [X0, Y0]) * s
        ax.plot(l[:, 0], l[:, 1], ".", color=COL["face"], ms=2.2 * sc)
        inner = l[60:68]
        ax.plot(np.r_[inner[:, 0], inner[0, 0]], np.r_[inner[:, 1], inner[0, 1]], "-", color=COL["voice"], lw=1.6 * sc)
        for a_, b_ in ((61, 67), (62, 66), (63, 65)):
            ax.plot([l[a_, 0], l[b_, 0]], [l[a_, 1], l[b_, 1]], "-", color="white", lw=1.0 * sc)
    for sp in ax.spines.values():
        sp.set_edgecolor(border or "#cccccc"); sp.set_linewidth((2.0 if border else 0.8) * max(sc, 0.75))
    if label:
        ax.text(0.5, -0.06, label, transform=ax.transAxes, ha="center", va="top", fontsize=label_fs, color=label_col or "#222222", fontweight="bold")


def tile_title(ax, head, sub, color="#222222", y=1.02):
    s = wrap(sub, 46); lines = s.count("\n") + 1
    ax.set_title(head, loc="left", fontsize=12.5, fontweight="bold", color=color, pad=15 + 9 * (lines - 1))
    ax.text(0.0, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, color=GREY, linespacing=1.15)


def connect(fig, ax_a, xy_a, ax_b, xy_b, color=GREY, rad=0.0, lw=1.6):
    from matplotlib.patches import ConnectionPatch
    fig.add_artist(ConnectionPatch(xyA=xy_a, coordsA=ax_a.transAxes, xyB=xy_b, coordsB=ax_b.transAxes, arrowstyle="-|>",
                                   mutation_scale=14, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=5))


def draw_A_visual(fig, spec, lang, A, D, t0, win):
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    t = TXT_A[lang]
    g = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=spec, width_ratios=[1.0, 1.0, 1.0, 1.15], height_ratios=[1.0, 1.0], hspace=0.75, wspace=0.22)
    ax_rec = fig.add_subplot(g[0, 0]); draw_frame(ax_rec, A); tile_title(ax_rec, t["rec_h"], t["rec_s"])
    ax_v1 = fig.add_subplot(g[0, 1]); draw_frame(ax_v1, A, bodies=True); tile_title(ax_v1, t["v1_h"], t["v1_s"], COL["body"])
    ax_v2 = fig.add_subplot(g[0, 2]); draw_frame(ax_v2, A, faces=True); tile_title(ax_v2, t["v2_h"], t["v2_s"], COL["face"])
    # stage 3: PCA scatter with face thumbnails, and the coverage timeline
    g3 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=g[0, 3], height_ratios=[3.2, 1.0], hspace=0.45)
    ax_v3 = fig.add_subplot(g3[0]); ax_v3t = fig.add_subplot(g3[1])
    d = A["data"]; px, py, pidn = np.asarray(d["pca_x"]), np.asarray(d["pca_y"]), np.asarray(d["pca_id"])
    other = ~np.isin(pidn, [0, 1])
    ax_v3.plot(px[other], py[other], ".", ms=2, color="#c8c8c8")
    for p in (0, 1):
        m = pidn == p
        ax_v3.plot(px[m], py[m], ".", ms=2.2, color=PERSON_COL[p], alpha=0.55)
    role_of_id = {v: k for k, v in A["person_id"].items()}
    yl = (py.min(), py.max()); yr = yl[1] - yl[0]
    ax_v3.set_ylim(yl[0] - 0.55 * yr, yl[1] + 0.08 * yr)
    xl = (px.min(), px.max()); xr = xl[1] - xl[0]
    ax_v3.set_xlim(xl[0] - 0.05 * xr, xl[1] + 0.05 * xr)
    cents = {p: (np.median(px[pidn == p]), np.median(py[pidn == p])) for p in (0, 1)}
    left_p = min(cents, key=lambda p: cents[p][0])          # the person whose cluster lies to the left gets the left corner
    for p in (0, 1):
        crop, _ = face_crop(A["img"], next(f for k, f in enumerate(A["det"]["faces"]) if A["role_of_face"][k] == role_of_id[p])["box"], size=120)
        fx = 0.16 if p == left_p else 0.84
        ab = AnnotationBbox(OffsetImage(crop, zoom=0.36), cents[p], xybox=(fx, 0.20), boxcoords="axes fraction", frameon=True,
                            bboxprops=dict(edgecolor=PERSON_COL[p], lw=2.0), pad=0.1, zorder=6, arrowprops=dict(arrowstyle="-", color=PERSON_COL[p], lw=1.0))
        ax_v3.add_artist(ab)
        ax_v3.text(fx, 0.01, f"{t['person']} {p}", transform=ax_v3.transAxes, ha="center", va="bottom", fontsize=8.5, color=PERSON_COL[p], fontweight="bold")
    ax_v3.set_xticks([]); ax_v3.set_yticks([])
    ax_v3.set_xlabel("PC 1", fontsize=7.5, labelpad=1); ax_v3.set_ylabel("PC 2", fontsize=7.5, labelpad=1)
    tile_title(ax_v3, t["v3_h"], t["v3_s"], "#333333")
    cov = d["cov"]; nb = len(cov["0"]); mins = np.arange(nb) * d["cov_bin_s"] / 60
    for row, p in enumerate((0, 1)):
        c = np.asarray(cov[str(p)])
        ax_v3t.fill_between(mins, row, row + 0.85 * c, step="mid", color=PERSON_COL[p], lw=0)
    ax_v3t.set_ylim(0, 2); ax_v3t.set_yticks([0.4, 1.4]); ax_v3t.set_yticklabels([f"{t['person']} 0", f"{t['person']} 1"], fontsize=7)
    for lab, p in zip(ax_v3t.get_yticklabels(), (0, 1)):
        lab.set_color(PERSON_COL[p])
    ax_v3t.set_xlim(0, mins[-1]); ax_v3t.tick_params(labelsize=7); ax_v3t.set_xlabel(f"{t['v3_t']} ({t['min']})", fontsize=7.5, labelpad=1)
    for sp in ("top", "right"):
        ax_v3t.spines[sp].set_visible(False)
    # stage 5: hand labels of a labelled session
    ax_a1 = fig.add_subplot(g[1, 0])
    ex = d["labels_example"]; T0 = ex["t0"]
    for who, s, e in ex["segs"]:
        if who not in ("child", "examiner"):
            continue
        y = 1 if who == "child" else 0
        ax_a1.broken_barh([(max(s, T0) - T0, min(e, T0 + 20) - max(s, T0))], (y - 0.32, 0.64), color=PCOL[who])
    ax_a1.set_xlim(0, 20); ax_a1.set_ylim(-0.7, 1.7); ax_a1.set_yticks([1, 0]); ax_a1.set_yticklabels([t["lab_child"], t["lab_exam"]], fontsize=8)
    for lab, col in zip(ax_a1.get_yticklabels(), (PCOL["child"], PCOL["examiner"])):
        lab.set_color(col)
    ax_a1.set_xticks([0, 10, 20]); ax_a1.set_xticklabels(["0", "10", "20 s"], fontsize=7)
    for sp in ("top", "right"):
        ax_a1.spines[sp].set_visible(False)
    tile_title(ax_a1, t["a1_h"], t["a1_s"], COL["voice"])
    # stage 4: sound and the two probabilities (6 s of the strip)
    ax_a2 = fig.add_subplot(g[1, 1])
    w0, w1 = t0 + 2.5, t0 + 9.5
    tx = t0 + np.arange(len(D["x"])) / D["sr"]; m = (tx >= w0) & (tx <= w1)
    xw = D["x"][m]; xw = xw / (np.abs(xw).max() + 1e-9)
    ax_a2.plot(tx[m], 1.45 + 0.4 * xw, color="#777777", lw=0.4)
    ax_a2.text(w0 + 0.05, 1.85, t["sound"], fontsize=7, color=GREY, va="bottom")
    tt = D["t"]; mm = (tt >= w0) & (tt <= w1)
    ax_a2.fill_between(tt[mm], 0, D["pc"][mm], color=PCOL["child"], alpha=0.25, lw=0); ax_a2.plot(tt[mm], D["pc"][mm], color=PCOL["child"], lw=1.2)
    ax_a2.fill_between(tt[mm], 0, D["pa"][mm], color=PCOL["examiner"], alpha=0.25, lw=0); ax_a2.plot(tt[mm], D["pa"][mm], color=PCOL["examiner"], lw=1.2)
    ax_a2.text(w1 - 0.05, 1.02, t["pc"], fontsize=7, color=PCOL["child"], ha="right", va="bottom")
    ax_a2.text(w1 - 0.05, 0.02, t["pa"], fontsize=7, color=PCOL["examiner"], ha="right", va="bottom")
    ax_a2.set_xlim(w0, w1); ax_a2.set_ylim(-0.05, 2.0); ax_a2.set_yticks([0, 1]); ax_a2.tick_params(labelsize=7)
    ax_a2.set_xticks([w0, w1]); ax_a2.set_xticklabels([f"{w0:.0f}", f"{w1:.0f} s"], fontsize=7)
    for sp in ("top", "right"):
        ax_a2.spines[sp].set_visible(False)
    tile_title(ax_a2, t["a2_h"], t["a2_s"], COL["voice"])
    # stage 6: crops with the inner lips, and the bars of mouth movement by who speaks
    g6 = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=g[1, 2], width_ratios=[0.7, 1.3], hspace=0.12, wspace=0.30)
    ax_c0 = fig.add_subplot(g6[0, 0]); ax_c1 = fig.add_subplot(g6[1, 0]); ax_j = fig.add_subplot(g6[:, 1])
    mb = d["mouth_by_speaker"]
    for ax, p in ((ax_c0, 0), (ax_c1, 1)):
        draw_crop(ax, A, role_of_id[p], lips=True, border=PERSON_COL[p])
        ax.text(0.03, 0.97, f"{t['person']} {p}", transform=ax.transAxes, fontsize=7.5, color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc=PERSON_COL[p], ec="none"))
    xs = np.arange(2)
    for p in (0, 1):
        v = mb[str(p)]
        ax_j.bar(p - 0.19, v["child_only"] * 1000, 0.36, color=PCOL["child"], alpha=0.85)
        ax_j.bar(p + 0.19, v["adult_only"] * 1000, 0.36, color=PCOL["examiner"], alpha=0.85)
        dval = A["roles"][role_of_id[p]]["d_audio"]
        ax_j.text(p, max(v["child_only"], v["adult_only"]) * 1000 * 1.06, t["dsub"].format(d=dval), ha="center", va="bottom", fontsize=8.5,
                  color=PERSON_COL[p], fontweight="bold")
    ax_j.set_xticks(xs); ax_j.set_xticklabels([f"{t['person']} 0", f"{t['person']} 1"], fontsize=8)
    for lab, p in zip(ax_j.get_xticklabels(), (0, 1)):
        lab.set_color(PERSON_COL[p])
    ax_j.set_ylabel(f"{t['mouth_y']} (x 0.001)", fontsize=7.5, labelpad=2); ax_j.tick_params(labelsize=7)
    ax_j.set_ylim(0, max(max(v["child_only"], v["adult_only"]) for v in (mb["0"], mb["1"])) * 1000 * 1.6)
    from matplotlib.patches import Patch
    ax_j.legend(handles=[Patch(color=PCOL["child"], alpha=0.85, label=t["child_only"]), Patch(color=PCOL["examiner"], alpha=0.85, label=t["adult_only"])],
                fontsize=6.8, loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.2)
    for sp in ("top", "right"):
        ax_j.spines[sp].set_visible(False)
    tile_title(ax_c0, t["j_h"], t["j_s"], "#333333")
    # output: the two persons named
    g7 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=g[1, 3], hspace=0.35)
    ax_o0 = fig.add_subplot(g7[0]); ax_o1 = fig.add_subplot(g7[1])
    draw_crop(ax_o0, A, "child", border=PCOL["child"], label=t["child"], label_col=PCOL["child"])
    draw_crop(ax_o1, A, "examiner", border=PCOL["examiner"], label=t["examiner"], label_col=PCOL["examiner"])
    for ax in (ax_o0, ax_o1):
        ax.set_anchor("W")
    tile_title(ax_o0, t["o_h"], t["o_s"], "#333333")
    # arrows between the tiles
    connect(fig, ax_rec, (1.0, 0.5), ax_v1, (0.0, 0.5))
    connect(fig, ax_v1, (1.0, 0.5), ax_v2, (0.0, 0.5))
    connect(fig, ax_v2, (1.0, 0.5), ax_v3, (0.0, 0.5))
    connect(fig, ax_rec, (0.5, -0.02), ax_a2, (0.5, 1.22), rad=-0.25)
    connect(fig, ax_a1, (1.0, 0.5), ax_a2, (0.0, 0.5), color=COL["voice"])
    ax_a2.text(-0.02, 0.62, t["trains"], transform=ax_a2.transAxes, fontsize=7.2, color=COL["voice"], ha="right", va="bottom")
    connect(fig, ax_a2, (1.0, 0.5), ax_c0, (0.0, 0.0), color=COL["voice"])
    connect(fig, ax_v3t, (0.3, -0.75), ax_j, (0.6, 1.18), rad=0.3)
    connect(fig, ax_j, (1.0, 0.5), ax_o0, (0.0, 0.0))
    return [ax_rec, ax_v1, ax_v2, ax_v3, ax_v3t, ax_a1, ax_a2, ax_c0, ax_c1, ax_j, ax_o0, ax_o1]


# ------------------------------------------------------------------ print layout (2026-10-27)
# The manuscript's Figure 1 at its final size: 7.0 in wide (the text width of the Frontiers class, included at
# \textwidth) and no text below 8 pt (the journal's minimum). Same stages, data and synthetic frame as draw_A_visual;
# headings only (no subtitles and no note under the output: the caption and the Methods give the details, 2026-10-27),
# no figure title (the caption carries it), the PC axis names dropped (the caption names them), the mouth movement of
# stage 6 as horizontal bars per person with d beside them, and the final tile without a heading.
FW_P = 7.0
FS_P = 8.0
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
TXT_P = {
    "en": {"rec_h": "Recording", "v1_h": "1  People and bodies", "v2_h": "2  Faces", "v3_h": "3  Persons over the session",
           "a1_h": "5  Training data", "a2_h": "4  Who is speaking", "j_h": "6  Who is the child?",
           "person": "person", "min": "min", "sound": "sound", "pc": "p(child)", "pa": "p(adult)", "audio": "audio",
           "child": "child", "examiner": "examiner", "d": "d = {d}"},
    "ja": {"rec_h": "録画", "v1_h": "1  人物と体", "v2_h": "2  顔", "v3_h": "3  セッション全体の人物",
           "a1_h": "5  学習データ", "a2_h": "4  誰が話しているか", "j_h": "6  どちらが子どもか",
           "person": "人物", "min": "分", "sound": "音", "pc": "p(子ども)", "pa": "p(大人)", "audio": "音声",
           "child": "子ども", "examiner": "検査者", "d": "d = {d}"},
}


def text_width_pt(s: str, fs: float, bold: bool = False) -> float:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    if not s.strip():
        return 0.0
    return TextPath((0, 0), s, size=fs, prop=FontProperties(fname=FONT_B if bold else FONT_R)).get_extents().width


def draw_A_print(lang: str, A: dict, D: dict, t0: float, out_base: Path, dpi: int = 300) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    from matplotlib.patches import ConnectionPatch
    for fp in (FONT_R, FONT_B):
        font_manager.fontManager.addfont(fp)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": FS_P, "axes.unicode_minus": True, "axes.linewidth": 0.6,
                         "xtick.labelsize": FS_P, "ytick.labelsize": FS_P, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    t = TXT_P[lang]
    cols = [(0.04, 1.58), (1.80, 1.58), (3.56, 1.58), (5.32, 1.64)]          # (x, width) of the four columns, inches
    for k, c in [("rec", 0), ("v1", 1), ("v2", 2), ("v3", 3), ("a1", 0), ("a2", 1), ("j", 2)]:
        assert text_width_pt(t[f"{k}_h"], 8.5, bold=True) <= cols[c][1] * 72 + 6, f"heading too wide: {t[k + '_h']}"
    tb = 0.24                                                                  # a heading (8.5 pt) and the gap below it
    ih = cols[0][1] * 9 / 16                                                   # height of a frame tile
    y1 = 0.02 + tb                                                             # top of the row-1 pictures
    y2t = y1 + ih + 0.42                                                       # top of the row-2 headings
    y2 = y2t + tb                                                              # top of the row-2 content
    fh = y2 + 0.96
    fig = plt.figure(figsize=(FW_P, fh))

    def axes(x, y_top, w, h):
        return fig.add_axes([x / FW_P, 1 - (y_top + h) / fh, w / FW_P, h / fh])

    def title(c, y_top, k, color):
        fig.text(cols[c][0] / FW_P, 1 - y_top / fh, t[f"{k}_h"], fontsize=8.5, fontweight="bold", color=color, va="top", ha="left")

    def connect(ax_a, xy_a, ax_b, xy_b, color=GREY, rad=0.0):
        fig.add_artist(ConnectionPatch(xyA=xy_a, coordsA=ax_a.transAxes, xyB=xy_b, coordsB=ax_b.transAxes, arrowstyle="-|>",
                                       mutation_scale=8, color=color, lw=0.9, connectionstyle=f"arc3,rad={rad}", zorder=5))

    # ---- row 1: recording, bodies, faces
    ax_rec = axes(cols[0][0], y1, cols[0][1], ih); draw_frame(ax_rec, A); title(0, 0.02, "rec", "#222222")
    ax_v1 = axes(cols[1][0], y1, cols[1][1], ih); draw_frame(ax_v1, A, bodies=True, sc=0.55, label_fs=FS_P); title(1, 0.02, "v1", COL["body"])
    ax_v2 = axes(cols[2][0], y1, cols[2][1], ih); draw_frame(ax_v2, A, faces=True, sc=0.6); title(2, 0.02, "v2", COL["face"])
    # ---- stage 3: embeddings (first two principal components) with the two faces, and when each face is seen
    d = A["data"]; px, py, pidn = np.asarray(d["pca_x"]), np.asarray(d["pca_y"]), np.asarray(d["pca_id"])
    x3, w3 = cols[3]
    ax_v3 = axes(x3, y1, w3, ih * 0.66)
    other = ~np.isin(pidn, [0, 1])
    ax_v3.plot(px[other], py[other], ".", ms=1.2, color="#c8c8c8")
    for p in (0, 1):
        m = pidn == p
        ax_v3.plot(px[m], py[m], ".", ms=1.3, color=PERSON_COL[p], alpha=0.55)
    role_of_id = {v: k for k, v in A["person_id"].items()}
    yl = (py.min(), py.max()); yr = yl[1] - yl[0]; xl = (px.min(), px.max()); xr = xl[1] - xl[0]
    ax_v3.set_ylim(yl[0] - 0.75 * yr, yl[1] + 0.08 * yr); ax_v3.set_xlim(xl[0] - 0.05 * xr, xl[1] + 0.05 * xr)
    cents = {p: (np.median(px[pidn == p]), np.median(py[pidn == p])) for p in (0, 1)}
    left_p = min(cents, key=lambda p: cents[p][0])
    for p in (0, 1):
        crop, _ = face_crop(A["img"], next(f for k, f in enumerate(A["det"]["faces"]) if A["role_of_face"][k] == role_of_id[p])["box"], size=120)
        fx = 0.12 if p == left_p else 0.88
        ax_v3.add_artist(AnnotationBbox(OffsetImage(crop, zoom=0.19), cents[p], xybox=(fx, 0.31), boxcoords="axes fraction", frameon=True,
                                        bboxprops=dict(edgecolor=PERSON_COL[p], lw=1.2), pad=0.05, zorder=6,
                                        arrowprops=dict(arrowstyle="-", color=PERSON_COL[p], lw=0.7)))
    ax_v3.set_xticks([]); ax_v3.set_yticks([])
    for sp in ax_v3.spines.values():
        sp.set_color("#999999")
    title(3, 0.02, "v3", "#333333")
    lab_w = max(text_width_pt(f"{t['person']} {p}", FS_P) for p in (0, 1)) / 72 + 0.08
    ax_v3t = axes(x3 + lab_w, y1 + ih * 0.66 + 0.10, w3 - lab_w, 0.22)
    cov = d["cov"]; nb = len(cov["0"]); mins = np.arange(nb) * d["cov_bin_s"] / 60
    for row, p in enumerate((0, 1)):
        ax_v3t.fill_between(mins, row, row + 0.85 * np.asarray(cov[str(p)]), step="mid", color=PERSON_COL[p], lw=0)
    ax_v3t.set_ylim(0, 2); ax_v3t.set_yticks([0.42, 1.42]); ax_v3t.set_yticklabels([f"{t['person']} 0", f"{t['person']} 1"])
    for lab, p in zip(ax_v3t.get_yticklabels(), (0, 1)):
        lab.set_color(PERSON_COL[p])
    ax_v3t.set_xlim(0, mins[-1])
    tk = [m for m in range(0, int(mins[-1]) + 1, 20)]
    ax_v3t.set_xticks(tk); ax_v3t.set_xticklabels([str(m) for m in tk[:-1]] + [f"{tk[-1]} {t['min']}"])
    ax_v3t.tick_params(length=2, pad=1.5); ax_v3t.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax_v3t.spines[sp].set_visible(False)
    # ---- stage 5: hand labels of one labelled session (20 s)
    lab5 = max(text_width_pt(t[k], FS_P) for k in ("child", "examiner")) / 72 + 0.08
    ax_a1 = axes(cols[0][0] + lab5, y2 + 0.04, cols[0][1] - lab5, 0.62)
    ex = d["labels_example"]; T0 = ex["t0"]
    for who, s0, e0 in ex["segs"]:
        if who in ("child", "examiner"):
            y = 1 if who == "child" else 0
            ax_a1.broken_barh([(max(s0, T0) - T0, min(e0, T0 + 20) - max(s0, T0))], (y - 0.32, 0.64), color=PCOL[who], lw=0)
    ax_a1.set_xlim(0, 20); ax_a1.set_ylim(-0.6, 1.6); ax_a1.set_yticks([1, 0]); ax_a1.set_yticklabels([t["child"], t["examiner"]])
    for lab, col in zip(ax_a1.get_yticklabels(), (PCOL["child"], PCOL["examiner"])):
        lab.set_color(col)
    ax_a1.set_xticks([0, 10, 20]); ax_a1.set_xticklabels(["0", "10", "20 s"]); ax_a1.tick_params(length=2, pad=1.5); ax_a1.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax_a1.spines[sp].set_visible(False)
    title(0, y2t, "a1", COL["voice"])
    # ---- stage 4: the sound and the two probabilities over 7 s of this session
    ax_a2 = axes(cols[1][0] + 0.06, y2 + 0.0, cols[1][1] - 0.06, 0.70)
    w0, w1 = t0 + 2.5, t0 + 9.5
    tx = t0 + np.arange(len(D["x"])) / D["sr"]; m = (tx >= w0) & (tx <= w1)
    xw = D["x"][m]; xw = xw / (np.abs(xw).max() + 1e-9)
    ax_a2.plot(tx[m], 1.86 + 0.24 * xw, color="#888888", lw=0.3)
    ax_a2.text(w0, 2.36, t["sound"], fontsize=FS_P, color=GREY, va="top", ha="left")
    tt = D["t"]; mm = (tt >= w0) & (tt <= w1)
    for key, col in (("pc", PCOL["child"]), ("pa", PCOL["examiner"])):
        ax_a2.fill_between(tt[mm], 0, D[key][mm], color=col, alpha=0.22, lw=0); ax_a2.plot(tt[mm], D[key][mm], color=col, lw=0.9)
    ax_a2.text(w0 + 0.05, 1.08, t["pc"], fontsize=FS_P, color=PCOL["child"], ha="left", va="bottom")
    ax_a2.text(w0 + 0.05 + (w1 - w0) * 0.42, 1.08, t["pa"], fontsize=FS_P, color=PCOL["examiner"], ha="left", va="bottom")
    ax_a2.set_xlim(w0, w1); ax_a2.set_ylim(-0.05, 2.38); ax_a2.set_yticks([])
    ax_a2.set_xticks([w0, w1]); ax_a2.set_xticklabels(["0", f"{w1 - w0:.0f} s"]); ax_a2.tick_params(length=2, pad=1.5)
    for sp in ("top", "right", "left"):
        ax_a2.spines[sp].set_visible(False)
    title(1, y2t, "a2", COL["voice"])
    # ---- stage 6: the two persons' mouths, horizontal bars of mouth movement by who speaks, and d
    x6, w6 = cols[2]
    mb = d["mouth_by_speaker"]
    vmax = max(max(mb[str(p)]["child_only"], mb[str(p)]["adult_only"]) for p in (0, 1))
    d_w = max(text_width_pt(t["d"].format(d=f"{A['roles'][role_of_id[p]]['d_audio']:+.2f}".replace("-", "−")), FS_P, bold=True) for p in (0, 1)) / 72
    cs = 0.40
    for r, p in enumerate((0, 1)):
        yy = y2 + 0.02 + r * (cs + 0.1)
        axc = axes(x6, yy, cs, cs)
        draw_crop(axc, A, role_of_id[p], lips=True, border=PERSON_COL[p], sc=0.6)
        axc.text(0.5, 1.0, f"{p}", transform=axc.transAxes, ha="center", va="top", fontsize=FS_P, fontweight="bold", color="white",
                 bbox=dict(boxstyle="square,pad=0.1", fc=PERSON_COL[p], ec="none"))
        axb = axes(x6 + cs + 0.05, yy + 0.04, w6 - cs - 0.05 - d_w - 0.04, cs - 0.08)
        v = mb[str(p)]
        axb.barh([1, 0], [v["child_only"], v["adult_only"]], height=0.72, color=[PCOL["child"], PCOL["examiner"]], alpha=0.9)
        axb.set_xlim(0, vmax * 1.04); axb.set_ylim(-0.6, 1.6); axb.axis("off")
        axb.plot([0, 0], [-0.5, 1.5], color="#777777", lw=0.6)
        dval = A["roles"][role_of_id[p]]["d_audio"]
        fig.text((x6 + w6) / FW_P, 1 - (yy + cs / 2) / fh, t["d"].format(d=f"{dval:+.2f}".replace("-", "−")), fontsize=FS_P, fontweight="bold",
                 color=PERSON_COL[p], ha="right", va="center")
        if r == 0:
            ax_c0 = axc
        else:
            ax_j = axb
    title(2, y2t, "j", "#333333")
    # ---- output: the two persons named (no heading, so that the arrow from stage 3 crosses no text)
    x7, w7 = cols[3]
    oc = 0.58
    ax_o0 = axes(x7 + 0.06, y2 + 0.02, oc, oc); ax_o1 = axes(x7 + w7 - oc - 0.06, y2 + 0.02, oc, oc)
    draw_crop(ax_o0, A, "child", border=PCOL["child"], label=t["child"], label_col=PCOL["child"], sc=0.7, label_fs=FS_P)
    draw_crop(ax_o1, A, "examiner", border=PCOL["examiner"], label=t["examiner"], label_col=PCOL["examiner"], sc=0.7, label_fs=FS_P)
    # ---- arrows
    connect(ax_rec, (1.0, 0.5), ax_v1, (0.0, 0.5))
    connect(ax_v1, (1.0, 0.5), ax_v2, (0.0, 0.5))
    connect(ax_v2, (1.0, 0.5), ax_v3, (0.0, 0.8))
    fig.add_artist(ConnectionPatch(xyA=(0.62, -0.02), coordsA=ax_rec.transAxes, xyB=((cols[1][0] + 0.55) / FW_P, 1 - (y2t - 0.08) / fh),
                                   coordsB="figure fraction", arrowstyle="-|>", mutation_scale=8, color=COL["voice"], lw=0.9,
                                   connectionstyle="arc3,rad=0.15", zorder=5))
    fig.text((cols[0][0] + 0.62 * cols[0][1] - 0.06) / FW_P, 1 - (y1 + ih + 0.06) / fh, t["audio"], fontsize=FS_P, color=COL["voice"],
             ha="right", va="top")
    connect(ax_a1, (1.0, 0.5), ax_a2, (0.0, 0.5), color=COL["voice"])
    connect(ax_a2, (1.0, 0.5), ax_c0, (0.0, 0.5), color=COL["voice"])
    corner = ((x6 + w6 - 0.18) / FW_P, 1 - (y2 - 0.01) / fh)
    fig.add_artist(ConnectionPatch(xyA=(0.03, -1.0), coordsA=ax_v3t.transAxes, xyB=corner, coordsB="figure fraction", arrowstyle="-|>",
                                   mutation_scale=8, color=GREY, lw=0.9, connectionstyle="arc3,rad=0.1", zorder=5))
    fig.add_artist(ConnectionPatch(xyA=((x6 + w6 + 0.04) / FW_P, 1 - (y2 + 0.02 + cs + 0.05) / fh), coordsA="figure fraction",
                                   xyB=(0.0, 0.5), coordsB=ax_o0.transAxes, arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.9, zorder=5))
    for ext in ("png", "pdf"):
        out = out_base.with_suffix("." + ext)
        fig.savefig(out, dpi=dpi)
        print("wrote", out, f"({FW_P:.2f} x {fh:.2f} in)")
    plt.close(fig)


def mstd(x, k):
    n = len(x); out = np.full(n, np.nan)
    for i in range(0, n - k):
        seg = x[i:i + k]; v = seg[~np.isnan(seg)]
        if len(v) >= 0.6 * k:
            out[i + k // 2] = v.std()
    return out


def load_strip(pid, t0, win):
    R = np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
    t = R["t"]; fps = 1 / np.median(np.diff(t))
    sel = (t >= t0 - 1) & (t <= t0 + win + 1)
    idx = np.where(sel)[0]
    k = int(round(0.5 * fps))
    cm = mstd(R["child_mouth_open"][idx], k); em = mstd(R["examiner_mouth_open"][idx], k)
    S = json.load(open(SESS_DIR / pid / f"{pid}_multimodal_session_v1.json"))
    segs = [s for s in S["speech_segments"] if s["end"] > t0 and s["start"] < t0 + win]
    parts = S["source_parts"]
    part = next(p for p in parts if p["offset_sec"] <= t0 < p["offset_sec"] + p["duration_sec"])
    SCRATCH.mkdir(parents=True, exist_ok=True)
    wav = SCRATCH / f"sep_{pid}_{int(t0)}.wav"
    if not wav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0 - part['offset_sec']:.3f}", "-t", f"{win:.3f}", "-i",
                        str(RAW_DIR / pid / f"{part['video_stem']}.mp4"), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    import wave
    with wave.open(str(wav)) as w:
        sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float) / 32768
    F = np.load(GEN3_ROOT / "work" / pid / "audio_primitives" / f"{pid}_f0.npz")
    fc = F["frame_center_s"]
    n_f0 = len(F["swift_f0_hz"])
    try:
        tf = float(fc) + 0.01 * np.arange(n_f0)
    except (TypeError, ValueError):            # stored as the formula "0.01 * k"
        tf = eval(str(fc), {"__builtins__": {}}, {"k": np.arange(n_f0), "np": np})
    fsel = (tf >= t0) & (tf <= t0 + win)
    f0 = np.where((F["swift_confidence"][fsel] > 0.5) & (F["valid"][fsel] > 0), F["swift_f0_hz"][fsel], np.nan)
    roles = json.load(open(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.json"))["roles"]
    return dict(t=t[idx], pc=R["speech_child_prob"][idx], pa=R["speech_adult_prob"][idx], cm=cm, em=em, segs=segs,
                sr=sr, x=x, tf=tf[fsel], f0=f0, d_child=roles["child"]["d_audio"], d_exam=roles["examiner"]["d_audio"])


def draw_C(axes, t, D, t0, win):
    import matplotlib.pyplot as plt
    a_wav, a_prob, a_cm, a_em, a_seg, a_f0 = axes
    tt = D["t"]
    # sound
    tx = t0 + np.arange(len(D["x"])) / D["sr"]
    a_wav.plot(tx, D["x"], color="#777777", lw=0.4)
    a_wav.set_ylim(-np.nanmax(np.abs(D["x"])) * 1.05, np.nanmax(np.abs(D["x"])) * 1.05); a_wav.set_yticks([])
    # detector
    a_prob.fill_between(tt, 0, D["pc"], color=PCOL["child"], alpha=0.25, lw=0); a_prob.plot(tt, D["pc"], color=PCOL["child"], lw=1.2, label=t["pc"])
    a_prob.fill_between(tt, 0, D["pa"], color=PCOL["examiner"], alpha=0.25, lw=0); a_prob.plot(tt, D["pa"], color=PCOL["examiner"], lw=1.2, label=t["pa"])
    a_prob.axhline(0.5, color="#999999", lw=0.7, ls="--"); a_prob.set_ylim(0, 1.05); a_prob.set_yticks([0, 0.5, 1])
    a_prob.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.25))
    # mouths with the shading of the same person's probability
    for ax, m, p, who in ((a_cm, D["cm"], D["pc"], "child"), (a_em, D["em"], D["pa"], "examiner")):
        ax.fill_between(tt, 0, 1, where=p > 0.5, transform=ax.get_xaxis_transform(), color=PCOL[who], alpha=0.12, lw=0)
        ax.plot(tt, m, color=PCOL[who], lw=1.3)
        top = np.nanpercentile(np.concatenate([D["cm"][~np.isnan(D["cm"])], D["em"][~np.isnan(D["em"])]]), 99) * 1.1
        ax.set_ylim(0, top); ax.set_yticks([])
    # assigned segments
    for s in D["segs"]:
        who = "child" if s["speaker"] == "child" else "examiner"
        y = 1 if who == "child" else 0
        a_seg.broken_barh([(max(s["start"], t0), min(s["end"], t0 + win) - max(s["start"], t0))], (y - 0.35, 0.7), color=PCOL[who])
    a_seg.set_ylim(-0.7, 1.7); a_seg.set_yticks([1, 0]); a_seg.set_yticklabels([t["seg_child"], t["seg_exam"]], fontsize=8)
    for lab, col in zip(a_seg.get_yticklabels(), (PCOL["child"], PCOL["examiner"])):
        lab.set_color(col)
    # pitch by speaker
    role_of = np.full(len(D["tf"]), "", dtype=object)
    for s in D["segs"]:
        role_of[(D["tf"] >= s["start"]) & (D["tf"] <= s["end"])] = s["speaker"]
    for who, col in (("child", PCOL["child"]), ("examiner", PCOL["examiner"])):
        m = (role_of == who) & ~np.isnan(D["f0"])
        a_f0.plot(D["tf"][m], D["f0"][m], ".", ms=2.5, color=col)
    m = (role_of == "") & ~np.isnan(D["f0"])
    a_f0.plot(D["tf"][m], D["f0"][m], ".", ms=2.0, color="#bbbbbb")
    a_f0.set_ylim(80, 520); a_f0.set_yticks([100, 300, 500])
    for ax, lab in zip(axes, t["lanes"]):
        ax.set_xlim(t0, t0 + win)
        ax.text(-0.055, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=9.2, color="#222222")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    a_f0.set_xlabel(t["xlabel"], fontsize=9)


def write_signals_table(path: Path) -> None:
    """The former panel B as a LaTeX table (English) and a Markdown table (Japanese) for the manuscript. 2026-10-29: the
    child-examiner pair is called the dyad (二者), and the reference is the data sheet of the shortened supplement."""
    en, ja = TXT["en"], TXT["ja"]
    def tex_cell(x):
        return x.replace("&", "\\&").replace("%", "\\%").replace("→", "$\\rightarrow$").replace("–", "--").replace("×", "$\\times$").replace("—", "---")
    lines = ["% Generated by gen3/scripts/make_fig_separation.py (write_signals_table); do not edit by hand.",
             "\\begin{table}[htbp]", "\\centering",
             "\\caption{The signals each person carries, by modality, and how many of the 55 features of the broad set are built from "
             "them in every activity (numbers in parentheses; Supplementary Data Sheet 2 (F1)). Every video signal belongs "
             "to the person it was detected on; every voice signal is attributed to the child or to the examiner by the "
             "speech detector's two probabilities (Figure~\\ref{fig:pipeline}). The four features of the designated pairs are "
             "among the 55: the large trunk tilt rate (child, body), the attention-bid rate (examiner, language), the head "
             "turn after a bid (dyad, face) and the silent fraction (dyad, voice). Body and face are the nonverbal aspect of "
             "communication of the Introduction, voice the vocal and language the verbal aspect; the one language feature, "
             "the attention-bid rate, is counted in the voice family (V) of the broad set.}",
             "\\label{tab:signals}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{p{1.6cm}p{3.5cm}p{3.5cm}p{3.5cm}p{2.9cm}}", "\\toprule",
             " & " + " & ".join("%s (%s)" % (tex_cell(c.replace("  ", " ")), n) for c, n in zip(en["col"], en["colcount"])) + " \\\\", "\\midrule"]
    for r, (row, cnt, cells) in enumerate(zip(en["row"], en["rowcount"], en["cells"])):
        lines.append("%s (%s) & " % (row, cnt) + " & ".join(tex_cell(c) for c in cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    md = ["| | " + " | ".join("%s（%s）" % (c.replace("  ", " "), n) for c, n in zip(ja["col"], ja["colcount"])) + " |", "|---|---|---|---|---|"]
    for row, cnt, cells in zip(ja["row"], ja["rowcount"], ja["cells"]):
        md.append("| %s（%s） | " % (row, cnt) + " | ".join(cells) + " |")
    path.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("wrote", path, "and", path.with_suffix(".md"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", required=True, help="session drawn (release: no default)")
    ap.add_argument("--t0", type=float, required=True, help="start (s, session time) of the 20-s strip of panel C")
    ap.add_argument("--win", type=float, default=20.0)
    ap.add_argument("--lang", nargs="+", default=["en", "ja"])
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--a-style", default="visual", choices=["visual", "boxes"], help="panel A drawn on a synthetic frame (visual) or as text boxes")
    ap.add_argument("--a-image", type=Path, required=True,
                    help="synthetic frame for the visual panel A; <stem>_detections.json (detect_on_image.py) must sit beside it")
    ap.add_argument("--a-t", type=float, required=True, help="session time of that frame (for matching the detections to the roles)")
    ap.add_argument("--a-data", type=Path, default=SCRATCH / "sepA_data.json", help="PCA / coverage / mouth-by-speaker data (sepA_data.py)")
    ap.add_argument("--panels", default="A", help="which panels to draw: A (separation only, the manuscript figure) or ABC (with the signal table and the 20-s strip)")
    ap.add_argument("--size", default="print", choices=["print", "poster"],
                    help="print: panel A at its final size, 7.0 in wide, text >= 8 pt (the manuscript's Figure 1, 2026-10-27); "
                         "poster: the former 17-in layout")
    ap.add_argument("--table-out", type=Path, default=TABLES_OUT / "tab_signals.tex",
                    help="write the former panel B as a LaTeX table here (and a Markdown version beside it)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    setup_font()
    D = load_strip(a.pid, a.t0, a.win)
    A = load_A(a.pid, a.a_t, a.a_image, a.a_data) if a.a_style == "visual" else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.table_out:
        write_signals_table(a.table_out)
    for lang in a.lang:
        t = TXT[lang]
        if a.size == "print" and a.panels == "A" and A:
            draw_A_print(lang, A, D, a.t0, OUT_DIR / f"fig_separation_{lang}", dpi=max(a.dpi, 300))
            continue
        if a.panels == "A":
            fig = plt.figure(figsize=(17, 6.9))
            gs = gridspec.GridSpec(1, 1, left=0.04, right=0.985, top=0.90, bottom=0.03)
            fig.suptitle(t["title"], fontsize=15, fontweight="bold", y=0.985)
            if A:
                draw_A_visual(fig, gs[0], lang, A, D, a.t0, a.win)
            else:
                axA = fig.add_subplot(gs[0]); draw_A(axA, t)
        else:
            fig = plt.figure(figsize=(17, 16.0 if A else 15.0))
            gs = gridspec.GridSpec(3, 1, height_ratios=[6.2 if A else 5.4, 3.3, 5.3], hspace=0.17, left=0.015 if not A else 0.04, right=0.985,
                                   top=0.925 if A else 0.955, bottom=0.075)
            fig.suptitle(t["title"], fontsize=15, fontweight="bold", y=0.985)
            if A:
                draw_A_visual(fig, gs[0], lang, A, D, a.t0, a.win)
                fig.text(0.015, 0.952, t["A"], fontsize=12, fontweight="bold", va="bottom")
            else:
                axA = fig.add_subplot(gs[0]); draw_A(axA, t)
                axA.set_title(t["A"], loc="left", fontsize=12, fontweight="bold", pad=6)
            axB = fig.add_subplot(gs[1]); draw_B(axB, t)
            if A:
                pB = axB.get_position(); axB.set_position([0.015, pB.y0, 0.97, pB.height])
            axB.set_title(t["B"], loc="left", fontsize=12, fontweight="bold", pad=6)
            sub = gridspec.GridSpecFromSubplotSpec(6, 1, subplot_spec=gs[2], height_ratios=[0.9, 1.2, 1.0, 1.0, 0.8, 1.2], hspace=0.28)
            axes = [fig.add_subplot(sub[i]) for i in range(6)]
            for ax in axes:
                p = ax.get_position(); ax.set_position([0.165, p.y0, 0.79, p.height])
            draw_C(axes, t, D, a.t0, a.win)
            axes[0].set_title(t["C"], loc="left", fontsize=12, fontweight="bold", pad=22, x=-0.19)
            fig.text(0.165, 0.006, t["note_C"].format(dc=D["d_child"], de=D["d_exam"]), fontsize=8, color=GREY, va="bottom")
        for ext in ("png", "pdf"):
            out = OUT_DIR / f"fig_separation_{lang}.{ext}"
            fig.savefig(out, dpi=a.dpi)
            print("wrote", out)
        plt.close(fig)
    meta = dict(pid=a.pid, t0=a.t0, win=a.win, d_child=D["d_child"], d_examiner=D["d_exam"], n_segments=len(D["segs"]),
                script="make_fig_separation.py", date="2026-10-26")
    (OUT_DIR / "fig_separation.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
