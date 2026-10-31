"""One figure per designated activity: where the activity sits in the session, a synthetic still of the activity with
the measured element drawn on it, the designated feature's signal over the whole activity, and the chain
"manual -> derived sign -> definition -> this child's value -> result over the 59 children".

One session, chosen with --pid (release: no default; the session needs hand-marked spans for the four activities).
The stills are synthetic images made with generative AI from one real frame each (in the research copy: SDXL
image-to-image, strength 0.75, seed 2; the persons are re-synthesised; that tool and the images are not distributed);
any image of the session's frame size can be given in --image-dir as <ID>_<int(t_img)>_final.png. The signals are read from the
paper's session file (work/gen3_v1/sessions/<ID>/<ID>_multimodal_session_v1.json, 0.25 s grid), i.e. exactly what the
feature code of gen3/frontiers/code/2_analysis reads, so the values printed in the figure are the paper's values.
Feature definitions follow ados_extract/windows.py (bids: BID_RE, merge 3 s; head turn: baseline 2 s, response 3 s,
reference step 1 s; tilt: |torso_lean_deg| > 20) and dynamics/conversation.py (silent fraction: 1 - union of speech).

Usage (repository root):
  python figures/make_fig_activities.py --pid ID --image-dir DIR [--lang both] [--only rja demo book free] [--out-dir DIR]
Outputs: <out-dir>/fig_activity_<key>_<lang>.png (default $ADOS_ROOT/paper/figures/activities/)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_paths import ANALYSIS_DIR, FIGURES_OUT, GEN3_ROOT, participant_output_dir  # noqa: E402
import make_fig_feature_modalities as FM  # noqa: E402

PID: str | None = None              # the session drawn; set by --pid (release: no default); an activity may name another one (ACT[key]["pid"])


def session_path(pid: str) -> Path:
    return ANALYSIS_DIR / "sessions" / pid / f"{pid}_multimodal_session_v1.json"
IMG_DIR: Path | None = None         # folder of the stills, set by --image-dir (release: no default)
OUT = FIGURES_OUT / "activities"
W, H = 1920, 1080
SX = 4.0 / 3.0
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
C = FM.COL
PCOL = FM.PCOL
# feature constants (ados_extract/windows.py, dynamics/conversation.py)
LEAN_DEG = 20.0
BID_MERGE_SEC = 3.0
GAZE_BASELINE_SEC, GAZE_RESPONSE_SEC, GAZE_REFERENCE_STEP_SEC = 2.0, 3.0, 1.0
BID_RE = re.compile(r"(?<![てで])見て|(?<![てで])みて|ほら|ホラ|こっち|ここ[見み]|あれ見|そっち|なんだ|何だ|なに[?？]|何[?？]|これ[?？]|なにかな|何かな|うさぎ|ウサギ")

TASKS = {1: ("Construction", "構成課題"), 2: ("Make-believe play", "ごっこあそび"), 3: ("Joint attention", "共同注意"),
         4: ("Demonstration", "実演"), 5: ("Picture", "絵の説明"), 6: ("Book story", "本のストーリー"), 7: ("Free play", "自由遊び"),
         8: ("Birthday party", "誕生日"), 9: ("Snack", "おやつ"), 10: ("Routine", "ルーティン")}

# cohort results (results_v2.tex, RQ1): rho, 95% CI, n, q
COHORT = {"tilt": ("+0.45", "+0.18", "+0.68", 52, "0.002"), "sil_free": ("+0.39", "+0.15", "+0.59", 58, "0.004"),
          "sil_book": ("+0.27", "−0.01", "+0.52", 59, "0.033"), "turn": ("−0.24", "−0.51", "+0.07", 40, "0.084"),
          "bids": ("+0.13", "−0.13", "+0.38", 54, "0.166")}

ACT = {
    "rja": {"task": 3, "t_img": 657.5, "modality": ["lang", "face"], "bubble": {"ja": "なに？", "en": "what's this?"},
            "examiner_mouth": (0.745, 0.235), "bubble_at": (0.60, 0.10)},   # fractions of the image: the examiner's mouth in the still and the bubble
    # Release note: t_img is the session time (s) of the still of each activity in the manuscript's session; set the
    # times of your own session here. The bubble shows one of the fixed attention-bid expressions.
    "demo": {"task": 4, "t_img": 978.0, "modality": ["body"]},
    "book": {"task": 6, "t_img": 1175.0, "modality": ["voice"]},
    "free": {"task": 7, "t_img": 1474.82, "modality": ["voice"]},
}

TXT = {
    "en": {
        "title": {"rja": "Response to joint attention: the examiner's attention bids and the child's head turn after the first bid",
                  "demo": "Demonstration task: large trunk tilts of the child",
                  "book": "Telling a story from a book: the silent fraction",
                  "free": "Free play: the silent fraction"},
        "strip": "This session: the ten activities in the order recorded (minutes)", "photo": "A  one moment of the activity (synthetic rendering of a real frame)",
        "series": "B  the signal over the whole activity", "chain": "C  from the manual to the result",
        "manual_h": "What the manual says", "sign_h": "Derived sign", "def_h": "How it is measured", "val_h": "This child", "res_h": "59 children (RQ1)",
        "manual": {"rja": "The examiner calls (\"look!\") with a shift of gaze, then points, then sets the toy in motion: up to five attempts (pp. 58–60). Observed: does the child shift attention?",
                   "demo": "The child conveys a familiar sequence of actions (e.g. brushing teeth) by gestures with speech (pp. 60–61). Observed: can everyday actions be represented by gesture?",
                   "book": "Examiner and child take turns; the child's spontaneous speech is observed; a child who cannot begin gets at most two prompts (p. 62).",
                   "free": "The child plays alone while the examiner talks with the parent (p. 63). Observed: does the child seek engagement unprompted (pp. 62–64)?"},
        "sign": {"rja": "Head turn after the first bid: − (smaller turn at higher SA). We reasoned that a child with a lower SA score readily follows the examiner's call and turns the head, and a child with a higher SA score does so less.\nAttention-bid rate: + (a child who responds less draws more attempts).",
                 "demo": "Large trunk tilt rate: + (more at higher SA). The demonstration task is the only activity that instructs the child's body movements; we reasoned that not following the examiner's movements shows in the trunk.",
                 "book": "Silent fraction: + (more silence at higher SA). The activity observes the child's spontaneous speech and communication; a child who cannot begin is prompted. A child with less spontaneous speech leaves more of the activity silent, so the silent fraction should rise with the SA score.",
                 "free": "Silent fraction: + (a child who seeks engagement less leaves more of the activity silent)"},
        "def": {"rja": "Bids: examiner utterances with a bid word (look!, here, what's this, …); repeats within 3 s = one bid; per minute.\nHead turn: child's head yaw; baseline = median of the 2 s before the first bid; swing = largest |yaw − baseline| in the 3 s after; z = swing against the same child's swings at other moments of the activity (1-s steps).",
                "demo": "Trunk axis = shoulder midpoint → hip midpoint; its angle from the vertical, 4 frames/s. Frames with |angle| > 20° counted per minute of the activity.",
                "book": "1 − (time either person speaks) / (length of the activity). Speech of the child and the examiner from the audio speaker model.",
                "free": "1 − (time either person speaks) / (length of the activity). Speech of the child and the examiner from the audio speaker model."},
        "lane_child": "child speaks", "lane_exam": "examiner speaks", "silent": "neither speaks", "bid": "bid", "yaw": "child's head yaw (°)",
        "baseline": "baseline (2 s)", "response": "response (3 s)", "swing": "swing", "lean": "child's trunk angle (°)", "thr": "±20° (large tilt)",
        "large": "large tilt", "photo_t": "moment shown in A", "xlab": "time in the activity (s)", "min": "min",
        "look": "look!", "speaking": "speaking", "silent_tag": "silent", "trunk": "trunk axis", "vertical": "vertical", "head": "head yaw",
        "pre": "designated pair of this activity (fixed before measurement)",
    },
    "ja": {
        "title": {"rja": "共同注意：検査者の呼びかけと、最初の呼びかけ後の子どもの頭の振れ",
                  "demo": "実演：子どもの上体の大きな傾き",
                  "book": "本のストーリーの説明：沈黙の割合",
                  "free": "自由遊び：沈黙の割合"},
        "strip": "このセッション：録画された順の 10 活動（分）", "photo": "A  活動の中の 1 場面（実フレームからの合成画像）",
        "series": "B  活動全体にわたる信号", "chain": "C  手引きから結果まで",
        "manual_h": "手引きの記述", "sign_h": "導いた向き", "def_h": "測り方", "val_h": "この子の値", "res_h": "59 名での結果（RQ1）",
        "manual": {"rja": "検査者は「見て！」と呼びかけて視線を向け、次に指さし、次におもちゃを動かす。最大 5 回（pp. 58–60）。見るのは、子どもが注意を向けるか。",
                   "demo": "歯みがきなど一連の動作を、身ぶりと言葉で伝えてもらう（pp. 60–61）。見るのは、日常の動作を身ぶりで表せるか。",
                   "book": "検査者と子どもが交代で語り、子どもの自発的な発話を見る。始められない子には最大 2 回の促し（p. 62）。",
                   "free": "検査者が親と話す間、子どもは一人で遊ぶ（p. 63）。見るのは、子どもが自分から関わりを求めるか（pp. 62–64）。"},
        "sign": {"rja": "最初の呼びかけ後の頭の振れ：−（SA が高いほど小さい）。SA が低い子ほど素直に呼びかけに応じて頭を向け、SA が高い子ほど応じにくいと考えた。\n呼びかけの頻度：+（応じない子ほど検査者の試みが増える）。",
                 "demo": "上体の大きな傾きの頻度：+（SA が高いほど多い）。実演は子どもに体の動きを指示する唯一の活動で、検査者の動きに従わない動作が上体の動きに現れると考えた。",
                 "book": "沈黙の割合：+（SA が高いほど沈黙が長い）。この活動は子どもの自発的な発話とコミュニケーションを見る活動で、話し始められない子には検査者が促す。自発的な発話が少ない子ほど活動の中の沈黙が長くなると考え、沈黙の割合は SA と正の向きに関係すると導いた。",
                 "free": "沈黙の割合：+（関わりを求めない子ほど沈黙が長い）"},
        "def": {"rja": "呼びかけ：呼びかけ語（見て、ほら、こっち、なんだ…）を含む検査者の発話。3 秒以内の繰り返しは 1 回。活動 1 分あたり。\n頭の振れ：子どもの頭の向き（yaw）。最初の呼びかけの前 2 秒の中央値を基準に、後 3 秒での |向き − 基準| の最大（度）。同じ子の活動中の他の時点（1 秒刻み）の値と比べて z 化。",
                "demo": "上体の軸 ＝ 肩の中点 → 腰の中点。その軸と鉛直のなす角を毎秒 4 回。|角| > 20° のフレーム数を活動 1 分あたりで。",
                "book": "1 − どちらかが話している時間 ／ 活動の長さ。子どもと検査者の発話は音声の話者モデルから。",
                "free": "1 − どちらかが話している時間 ／ 活動の長さ。子どもと検査者の発話は音声の話者モデルから。"},
        "lane_child": "子どもの発話", "lane_exam": "検査者の発話", "silent": "どちらも話していない", "bid": "呼びかけ", "yaw": "子どもの頭の向き（度）",
        "baseline": "基準（前 2 秒）", "response": "応答（後 3 秒）", "swing": "振れ", "lean": "子どもの上体の角度（度）", "thr": "±20°（大きな傾き）",
        "large": "大きな傾き", "photo_t": "A の場面", "xlab": "活動の中の時刻（秒）", "min": "分",
        "look": "見て！", "speaking": "話している", "silent_tag": "沈黙", "trunk": "上体の軸", "vertical": "鉛直", "head": "頭の向き",
        "pre": "この活動で事前に決めた組（測定の前に固定）",
    },
}


# ------------------------------------------------------------------ data
def load_session(pid: str):
    d = json.loads(session_path(pid).read_text(encoding="utf-8"))
    tl = d["timeline"]
    T = np.array([fr["time_sec"] for fr in tl], float)
    yaw = np.full(len(tl), np.nan); lean = np.full(len(tl), np.nan)
    for k, fr in enumerate(tl):
        bs = -1.0
        for it in fr.get("face") or []:
            hp = it.get("head_pose") or {}
            if it.get("role") == "child" and hp.get("yaw") is not None and float(it.get("det_score") or 0) > bs:
                yaw[k], bs = float(hp["yaw"]), float(it.get("det_score") or 0)
        for it in fr.get("pose") or []:
            if it.get("role") == "child":
                v = (it.get("features") or {}).get("torso_lean_deg")
                lean[k] = np.nan if v is None else float(v)
    spans = {}
    for s in d["task_segments"]:
        spans.setdefault(s["task_id"], []).append((float(s["session_start_sec"]), float(s["session_end_sec"])))
    return d, T, yaw, lean, spans


def speech_in(d, a, b):
    out = []
    for s in d["speech_segments"]:
        if s["speaker"] in ("child", "examiner") and s["end"] > a and s["start"] < b:
            out.append((max(s["start"], a), min(s["end"], b), s["speaker"]))
    return out


def bids_in(d, a, b):
    utts = [s for s in d["speech_segments"] if s["end"] > a and s["start"] < b and BID_RE.search(str(s.get("text") or ""))]
    utts.sort(key=lambda s: s["start"])
    out = []
    for u in utts:
        x, y = float(u["start"]), float(u["end"])
        if out and x - out[-1][1] <= BID_MERGE_SEC:
            out[-1][1] = y; out[-1][2].append(u["text"]); continue
        out.append([x, y, [u["text"]]])
    return out


def union_len(ivs):
    m = []
    for x, y in sorted(ivs):
        if m and x <= m[-1][1]: m[-1][1] = max(m[-1][1], y)
        else: m.append([x, y])
    return sum(y - x for x, y in m), m


def filled(T, y):
    """y with the undetected frames filled by linear interpolation in time (for drawing only)."""
    y = np.asarray(y, float); ok = np.isfinite(y)
    if ok.sum() < 2:
        return y
    out = y.copy(); out[~ok] = np.interp(T[~ok], T[ok], y[ok])
    return out


def head_swing(T, yaw, anchor):
    base = yaw[(T >= anchor - GAZE_BASELINE_SEC) & (T < anchor)]
    aft = yaw[(T >= anchor) & (T <= anchor + GAZE_RESPONSE_SEC)]
    if np.all(np.isnan(base)) or np.all(np.isnan(aft)):
        return np.nan, np.nan, np.nan
    med = float(np.nanmedian(base)); dev = np.abs(aft - med); k = int(np.nanargmax(dev))
    return float(dev[k]), med, float(T[(T >= anchor) & (T <= anchor + GAZE_RESPONSE_SEC)][k])


def head_swing_z(T, yaw, anchor, ivs):
    sw, _, _ = head_swing(T, yaw, anchor)
    ref = []
    for a, b in ivs:
        x = a + GAZE_BASELINE_SEC
        while x + GAZE_RESPONSE_SEC <= b:
            v, _, _ = head_swing(T, yaw, x)
            if np.isfinite(v): ref.append(v)
            x += GAZE_REFERENCE_STEP_SEC
    if not np.isfinite(sw) or len(ref) < 3 or np.std(ref) <= 0:
        return np.nan
    return float((sw - np.median(ref)) / np.std(ref))


# ------------------------------------------------------------------ drawing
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


def draw_strip(ax, lang, spans, task, t):
    """The ten activities of this session on a time axis (minutes), the current one highlighted."""
    allsp = sorted((a, b, tid) for tid, ivs in spans.items() for a, b in ivs)
    t_end = max(b for _, b, _ in allsp)
    ax.set_xlim(0, t_end / 60); ax.set_ylim(0, 1); ax.axis("off")
    for a, b, tid in allsp:
        cur = tid == task
        ax.add_patch(__import__("matplotlib").patches.Rectangle((a / 60, 0.25), (b - a) / 60, 0.5, fc=("#f3c9a6" if cur else "#e8e8e8"),
                                                                 ec=("#b25a16" if cur else "#9a9a9a"), lw=(1.8 if cur else 0.8)))
        name = TASKS[tid][0 if lang == "en" else 1]
        fits = (b - a) / 60 > (0.22 if lang == "en" else 0.58) * len(name) * (1.25 if cur else 1.0)
        if cur:
            if fits:
                ax.text((a + b) / 120, 0.5, name, fontsize=8.5, ha="center", va="center", color="#5a2d0c", fontweight="bold")
            else:
                ax.text((a + b) / 120, 0.5, str(tid), fontsize=7, ha="center", va="center", color="#5a2d0c", fontweight="bold")
                ax.text((a + b) / 120, 0.92, name, fontsize=8.5, ha="center", va="bottom", color="#5a2d0c", fontweight="bold", clip_on=False)
        elif fits:
            ax.text((a + b) / 120, 0.5, name, fontsize=6.6, ha="center", va="center", color="#555555")
        else:
            ax.text((a + b) / 120, 0.5, str(tid), fontsize=6.2, ha="center", va="center", color="#555555")
    for m in range(0, int(t_end // 60) + 1, 5):
        ax.plot([m, m], [0.12, 0.25], "-", color="#777777", lw=0.6); ax.text(m, 0.0, str(m), fontsize=6.5, ha="center", va="bottom", color="#555555", clip_on=False)
    ax.text(t_end / 60, 0.0, t["min"], fontsize=6.5, ha="left", va="bottom", color="#555555")


def draw_photo(ax, key, lang, R, i, img_path, t, bubble=None, examiner_from_behind=False, mouth_override=None, bubble_at=None):
    from matplotlib.patches import Rectangle, FancyBboxPatch, Arc
    from PIL import Image
    px = np.array(Image.open(img_path).convert("RGB").resize((W, H), Image.LANCZOS))
    ax.imshow(px); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    kp = {who: R[f"{who}_body_kpts"][i].astype(float) for who in ("child", "examiner")}
    xy = {who: np.column_stack([kp[who][:, 0] * SX, kp[who][:, 1]]) for who in kp}
    ok = {who: kp[who][:, 2] > 0.3 for who in kp}
    fb = {who: R[f"{who}_face_box"][i].astype(float) * np.array([SX, 1, SX, 1]) for who in kp}
    fok = {who: np.all(np.isfinite(fb[who])) and R[f"{who}_face_score"][i] > 0 for who in kp}

    def mouth(who):
        x0, y0, x1, y1 = fb[who]
        return (x0 + x1) / 2, y1 - 0.12 * (y1 - y0), (x1 - x0)

    if key == "demo":
        who = "child"
        for p_, q_ in SKELETON:
            if ok[who][p_] and ok[who][q_]:
                ax.plot([xy[who][p_, 0], xy[who][q_, 0]], [xy[who][p_, 1], xy[who][q_, 1]], "-", color=C["body"], lw=3.2, alpha=0.95, solid_capstyle="round")
        ax.plot(xy[who][ok[who], 0], xy[who][ok[who], 1], "o", color=C["body"], ms=5)
        if all(ok[who][j] for j in (5, 6, 11, 12)):
            sm, hm = (xy[who][5] + xy[who][6]) / 2, (xy[who][11] + xy[who][12]) / 2
            ax.plot([sm[0], hm[0]], [sm[1], hm[1]], "-", color="white", lw=4.5)
            ax.plot([sm[0], hm[0]], [sm[1], hm[1]], "--", color=C["body"], lw=2.5)
            L = np.linalg.norm(sm - hm)
            ax.plot([hm[0], hm[0]], [hm[1], hm[1] - L * 1.05], ":", color="white", lw=2.5)
            ang = np.degrees(np.arctan2(sm[0] - hm[0], hm[1] - sm[1]))   # signed angle from the vertical (+ = leaning to the right of the frame)
            th_trunk = np.degrees(np.arctan2(sm[1] - hm[1], sm[0] - hm[0]))   # data coordinates: y grows downwards, so "up" is -90
            th1, th2 = sorted([-90.0, th_trunk])
            ax.add_patch(Arc((hm[0], hm[1]), 0.9 * L, 0.9 * L, angle=0, theta1=th1, theta2=th2, color="white", lw=3.5))
            ax.add_patch(Arc((hm[0], hm[1]), 0.9 * L, 0.9 * L, angle=0, theta1=th1, theta2=th2, color=C["body"], lw=2.0))
            lab_x = hm[0] + (0.75 * L if ang < 0 else -0.75 * L)
            ax.text(lab_x, hm[1] - 0.55 * L, f"{abs(ang):.0f}°", fontsize=14, color="white", ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc=C["body"], ec="none"))
            ax.text(sm[0], sm[1] - 70, t["trunk"], fontsize=9.5, color="white", ha="center", bbox=dict(boxstyle="round,pad=0.2", fc=C["body"], ec="none"))
            ax.text(hm[0], hm[1] - L * 1.05 - 18, t["vertical"], fontsize=8.5, color="#333333", ha="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    elif key == "rja":
        who = "child"
        if fok[who]:
            x0, y0, x1, y1 = fb[who]; pad = 0.25 * (y1 - y0)
            ax.add_patch(Rectangle((x0 - pad, y0 - pad), (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad, fill=False, ec=C["face"], lw=3))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            yaw = float(R[f"{who}_head_pose"][i][1])
            ax.annotate("", xy=(cx + 150 * np.sin(np.radians(yaw)), cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=C["face"], lw=3))
            ax.text(cx, y0 - pad - 12, f"{t['head']}  {yaw:.0f}°", fontsize=10, color="white", ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.2", fc=C["face"], ec="none"))
        if fok["examiner"]:
            mx, my, fw = mouth("examiner")
            if mouth_override is not None:
                mx, my = mouth_override[0] * W, mouth_override[1] * H
            if not examiner_from_behind:
                wx = mx - (0.45 * fw if mouth_override is not None else 0.0)   # a profile: the wave sits in front of the lips
                xs = np.linspace(wx - 0.5 * fw, wx + 0.5 * fw, 80)
                ax.plot(xs, my + 0.12 * fw * np.exp(-((xs - wx) / (0.3 * fw)) ** 2) * np.sin((xs - wx) / (0.02 * fw)), color=C["voice"], lw=2.2)
            bx, by = mx + 1.2 * fw, my - 2.0 * fw
            if by < 70:                      # a standing examiner: put the bubble beside the head instead of above it
                bx, by = mx - 2.3 * fw, max(70, my - 0.4 * fw)
            if bubble_at is not None:
                bx, by = bubble_at[0] * W, bubble_at[1] * H
            bx = min(max(bx, 100), W - 100)
            ax.add_patch(FancyBboxPatch((bx - 80, by - 28), 160, 56, boxstyle="round,pad=6", fc="white", ec=C["lang"], lw=2.5))
            # the leader ends above the lips, so that it does not cross the voice wave
            tip = (mx - 0.05 * fw, my - 0.4 * fw)
            ax.plot([bx + 20, tip[0], bx + 45], [by + 28, tip[1], by + 28], color=C["lang"], lw=2.5)
            ax.text(bx, by, bubble or t["look"], fontsize=(14 if len(bubble or t["look"]) <= 5 else 11), ha="center", va="center", color=C["lang"], fontweight="bold")
    else:  # voice
        for who in ("child", "examiner"):
            if not fok[who]:
                continue
            mx, my, fw = mouth(who)
            xs = np.linspace(mx - 0.6 * fw, mx + 0.6 * fw, 90)
            pr = float(R["speech_child_prob" if who == "child" else "speech_adult_prob"][i])
            amp = 0.14 * fw if pr > 0.5 else 0.02 * fw
            ax.plot(xs, my + amp * np.exp(-((xs - mx) / (0.35 * fw)) ** 2) * np.sin((xs - mx) / (0.02 * fw)), color=C["voice"], lw=2.4)
            x0, y0, x1, y1 = fb[who]
            ax.text((x0 + x1) / 2, y0 - 0.3 * (y1 - y0), (t["speaking"] if pr > 0.5 else t["silent_tag"]), fontsize=10, color="white", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc=C["voice"], ec="none"))
    for who in ("child", "examiner"):
        if fok[who]:
            x0, y0, x1, y1 = fb[who]
            if who == "examiner" and mouth_override is not None:      # a composed still: the label under the repainted head, clear of the wave
                x0, x1 = mouth_override[0] * W - 0.4 * (x1 - x0), mouth_override[0] * W + 0.6 * (x1 - x0); y1 = mouth_override[1] * H + 0.55 * (y1 - y0)
            ax.text((x0 + x1) / 2, y1 + 0.3 * (y1 - y0), FM.T[lang][who], fontsize=8.5, color="white", ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#444444", ec="none", alpha=0.75))


def lanes(ax, segs, a, b, t, lang, show_silence=True):
    """Two speech lanes (child, examiner) and the silent spans between them; returns silent fraction."""
    for x, y, who in segs:
        yy = 1.0 if who == "child" else 0.0
        ax.add_patch(__import__("matplotlib").patches.Rectangle((x - a, yy + 0.1), y - x, 0.8, fc=PCOL[who], ec="none", alpha=0.85))
    tot, merged = union_len([(x, y) for x, y, _ in segs])
    if show_silence:
        prev = a
        for x, y in merged:
            if x > prev:
                ax.axvspan(prev - a, x - a, color="#d9d9d9", alpha=0.7, lw=0)
            prev = y
        if prev < b:
            ax.axvspan(prev - a, b - a, color="#d9d9d9", alpha=0.7, lw=0)
    ax.set_xlim(0, b - a); ax.set_ylim(0, 2)
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels([t["lane_exam"], t["lane_child"]], fontsize=8)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return 1 - tot / (b - a)


def wrap(text, width, lang):
    import textwrap
    out = []
    for para in text.split("\n"):
        if lang == "en":
            out += textwrap.wrap(para, width=width) or [""]
            continue
        # tokens: one CJK character each, but a run of ASCII letters/digits (SA, RQ1, 0.44) stays together
        import re as _re
        tokens = _re.findall(r"[A-Za-z0-9.+\-−]+|.", para)
        line = ""
        for tok in tokens:
            if line and len(line) + len(tok) > width and tok not in "、。）」]":
                out.append(line); line = ""
            line += tok
        if line:
            out.append(line)
        fixed = []
        for ln in out:
            if fixed and ln and ln[0] in "、。）」]":
                fixed[-1] += ln[0]; ln = ln[1:]
            fixed.append(ln)
        out = fixed
    return out


def chain(fig, rect, key, lang, t, values):
    """Panel C: manual -> sign -> definition -> this child's value -> cohort result, as five boxes."""
    from matplotlib.patches import FancyBboxPatch
    ax = fig.add_axes(rect); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    cols = [("manual_h", t["manual"][key], "#555555", 24), ("sign_h", t["sign"][key], "#555555", 19), ("def_h", t["def"][key], "#555555", 27),
            ("val_h", values["child"], "#b25a16", 15), ("res_h", values["cohort"], "#1f5fa6", 12)]
    x = 0.5
    for k, (h, body, col, w) in enumerate(cols):
        ax.add_patch(FancyBboxPatch((x, 2), w - 1.2, 96, boxstyle="round,pad=0.4", fc="white", ec=col, lw=1.4))
        ax.add_patch(FancyBboxPatch((x, 80), w - 1.2, 18, boxstyle="round,pad=0.4", fc=col, ec=col, lw=1.4))
        ax.text(x + (w - 1.2) / 2, 89, t[h], fontsize=9, ha="center", va="center", color="white", fontweight="bold")
        width_chars = int((w - 2.5) * (2.75 if lang == "en" else 1.38))
        lines = body.split("\n") if h in ("val_h", "res_h") else wrap(body, width_chars, lang)
        fs = 8.4 if len(lines) <= 5 else 7.6
        ax.text(x + 1.0, 75, "\n".join(lines), fontsize=fs, ha="left", va="top", color="#222222", linespacing=1.3)
        if k < len(cols) - 1:
            ax.annotate("", xy=(x + w - 0.1, 50), xytext=(x + w - 1.3, 50), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.2, mutation_scale=9))
        x += w


def render(key, lang, out_dir, img_dir, plt, cache):
    from matplotlib.patches import Rectangle
    pid = ACT[key].get("pid", PID)
    if pid not in cache:
        cache[pid] = {"session": load_session(pid), "R": np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")}
    d, T, yaw, lean, spans = cache[pid]["session"]
    R = cache[pid]["R"]
    t = TXT[lang]
    task, t_img = ACT[key]["task"], ACT[key]["t_img"]
    ivs = spans[task]; a, b = ivs[0][0], ivs[-1][1]
    dur = sum(y - x for x, y in ivs); minutes = dur / 60
    i = int(np.argmin(np.abs(R["t"] - t_img)))
    img_path = Path(img_dir) / f"{pid}_{int(t_img)}_final.png"
    if not img_path.exists():
        img_path = Path(img_dir) / f"{pid}_{int(t_img)}_blur0_s0.75_seed2.png"

    fig = plt.figure(figsize=(16, 8.6))
    fig.text(0.5, 0.975, t["title"][key], fontsize=14, ha="center", va="center", fontweight="bold")
    axs = fig.add_axes([0.04, 0.905, 0.92, 0.045]); draw_strip(axs, lang, spans, task, t)
    fig.text(0.04, 0.955, t["strip"], fontsize=8.5, color="#555555", va="center")
    axp = fig.add_axes([0.03, 0.27, 0.46, 0.60])
    draw_photo(axp, key, lang, R, i, img_path, t, bubble=(ACT[key].get("bubble") or {}).get(lang), examiner_from_behind=ACT[key].get("examiner_from_behind", False),
               mouth_override=ACT[key].get("examiner_mouth"), bubble_at=ACT[key].get("bubble_at"))
    fig.text(0.03, 0.882, t["photo"], fontsize=10.5, fontweight="bold", va="center")
    fig.text(0.52, 0.882, t["series"], fontsize=10.5, fontweight="bold", va="center")
    fig.text(0.03, 0.215, t["chain"], fontsize=10.5, fontweight="bold", va="center")
    values = {}
    sel = (T >= a) & (T <= b); tt = T[sel] - a

    if key in ("book", "free"):
        ax = fig.add_axes([0.58, 0.60, 0.39, 0.25])
        segs = speech_in(d, a, b)
        sf = lanes(ax, segs, a, b, t, lang)
        ax.axvline(t_img - a, color="#333333", lw=1.0, ls=":"); ax.text(t_img - a, 2.02, t["photo_t"], fontsize=7.5, ha="center", va="bottom", color="#333333")
        ax.set_xlabel(t["xlab"], fontsize=8.5); ax.tick_params(labelsize=7.5)
        ax.add_patch(Rectangle((0, 0), 0, 0, fc="#d9d9d9", label=t["silent"]))
        ax.legend(fontsize=7.5, loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.22))
        # cumulative silent time
        ax2 = fig.add_axes([0.58, 0.32, 0.39, 0.18])
        tot, merged = union_len([(x, y) for x, y, _ in segs])
        grid = np.arange(0, b - a + 0.25, 0.25); sil = np.ones_like(grid)
        for x, y in merged:
            sil[(grid >= x - a) & (grid < y - a)] = 0
        cum = np.cumsum(sil) * 0.25
        ax2.plot(grid, cum, "-", color=C["voice"], lw=1.8); ax2.plot(grid, grid, "--", color="#aaaaaa", lw=0.8)
        ax2.set_xlim(0, b - a); ax2.set_ylim(0, b - a)
        ax2.set_ylabel(("silent time (s)" if lang == "en" else "沈黙の累積（秒）"), fontsize=8); ax2.set_xlabel(t["xlab"], fontsize=8.5); ax2.tick_params(labelsize=7.5)
        ax2.text(b - a, cum[-1], f"  {cum[-1]:.0f} s / {b - a:.0f} s = {sf:.2f}", fontsize=8.5, color=C["voice"], va="center", ha="left", clip_on=False)
        for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
        ck = "sil_book" if key == "book" else "sil_free"
        values["child"] = (f"Silent fraction\n{sf:.2f}\n({(b - a) * sf:.0f} s of {b - a:.0f} s)" if lang == "en" else f"沈黙の割合\n{sf:.2f}\n（{b - a:.0f} 秒中 {(b - a) * sf:.0f} 秒）")
    elif key == "demo":
        ax = fig.add_axes([0.58, 0.32, 0.39, 0.53])
        y = lean[sel]
        ax.plot(tt, filled(tt, y), "-", color=C["body"], lw=1.3)
        big = np.abs(y) > LEAN_DEG
        ax.fill_between(tt, -90, 90, where=big, color=C["body"], alpha=0.18, lw=0, step="mid", label=t["large"])
        ax.axhline(LEAN_DEG, color="#555555", lw=0.9, ls="--"); ax.axhline(-LEAN_DEG, color="#555555", lw=0.9, ls="--")
        ax.text(b - a, LEAN_DEG + 2, t["thr"], fontsize=7.5, ha="right", va="bottom", color="#555555")
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        ax.axvline(t_img - a, color="#333333", lw=1.0, ls=":"); ax.text(t_img - a, 62, t["photo_t"], fontsize=7.5, ha="right", va="bottom", color="#333333")
        ax.set_xlim(0, b - a); ax.set_ylim(-60, 60)
        ax.set_ylabel(t["lean"], fontsize=8.5); ax.set_xlabel(t["xlab"], fontsize=8.5); ax.tick_params(labelsize=7.5)
        ax.legend(fontsize=7.5, loc="upper left", frameon=False)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        n_big = int(np.sum(big)); rate = n_big / minutes
        ax.text(0.99, 0.04, (f"{n_big} frames of {int(sel.sum())} beyond 20°  →  {rate:.1f} / min" if lang == "en" else f"{int(sel.sum())} フレーム中 {n_big} が 20° 超  →  {rate:.1f} / 分"),
                transform=ax.transAxes, fontsize=8.5, ha="right", va="bottom", color=C["body"])
        ck = "tilt"
        values["child"] = (f"Large trunk tilt rate\n{rate:.1f} / min\n({n_big} frames = {n_big * 0.25:.0f} s of {dur:.0f} s)" if lang == "en"
                           else f"上体の大きな傾き\n{rate:.1f} / 分\n（{n_big} フレーム ＝ {dur:.0f} 秒中 {n_big * 0.25:.0f} 秒）")
    else:  # rja
        segs = speech_in(d, a, b); bids = bids_in(d, a, b)
        ax = fig.add_axes([0.58, 0.685, 0.39, 0.14])
        lanes(ax, segs, a, b, t, lang, show_silence=False)
        ax.set_ylim(0, 2.9)
        for k, (x, y, words) in enumerate(bids):
            ax.axvline(x - a, color=C["lang"], lw=1.4)
            ax.text(x - a, 2.1 + 0.4 * (k % 2), words[0], fontsize=7.5, ha="center", va="bottom", color=C["lang"], fontweight=("bold" if k == 0 else None))
        ax.set_xlabel(t["xlab"], fontsize=8.5); ax.tick_params(labelsize=7.5)
        ax.set_title((f"{t['bid']}: {len(bids)} in {minutes:.1f} min = {len(bids) / minutes:.1f} / min" if lang == "en" else f"{t['bid']}：{minutes:.1f} 分に {len(bids)} 回 ＝ {len(bids) / minutes:.1f} / 分"),
                     fontsize=8.5, loc="left", color=C["lang"], pad=4)
        # yaw over the activity
        ax2 = fig.add_axes([0.58, 0.505, 0.39, 0.12])
        ax2.plot(tt, filled(tt, yaw[sel]), "-", color=C["face"], lw=1.0)
        for x, y, _ in bids:
            ax2.axvline(x - a, color=C["lang"], lw=1.0, alpha=0.7)
        ax2.set_xlim(0, b - a); ax2.set_ylabel(t["yaw"], fontsize=8); ax2.tick_params(labelsize=7.5)
        for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
        # zoom on the first bid
        x0 = bids[0][0]
        sw, med, t_peak = head_swing(T, yaw, x0); z = head_swing_z(T, yaw, x0, ivs)
        ax3 = fig.add_axes([0.58, 0.32, 0.39, 0.13])
        zsel = (T >= x0 - 5) & (T <= x0 + 7)
        ax3.plot(T[zsel] - x0, filled(T[zsel], yaw[zsel]), "-o", color=C["face"], lw=1.4, ms=2.5)
        ax3.axvspan(-GAZE_BASELINE_SEC, 0, color="#cccccc", alpha=0.5, lw=0, label=t["baseline"])
        ax3.axvspan(0, GAZE_RESPONSE_SEC, color=C["lang"], alpha=0.15, lw=0, label=t["response"])
        ax3.axhline(med, color="#555555", lw=0.9, ls="--")
        ax3.annotate("", xy=(t_peak - x0, med + (sw if yaw[np.argmin(np.abs(T - t_peak))] > med else -sw)), xytext=(t_peak - x0, med),
                     arrowprops=dict(arrowstyle="<->", color=C["face"], lw=1.6))
        ax3.text(t_peak - x0 + 0.15, med + 0.5 * (sw if yaw[np.argmin(np.abs(T - t_peak))] > med else -sw), f"{t['swing']} {sw:.0f}°", fontsize=8.5, color=C["face"], va="center")
        ax3.axvline(0, color=C["lang"], lw=1.4); ax3.text(0.05, 0.96, f"{t['bid']} 1: {bids[0][2][0]}", transform=ax3.transAxes, fontsize=8, color=C["lang"], va="top")
        ax3.set_xlim(-5, 7); ax3.set_xlabel(("time from the first bid (s)" if lang == "en" else "最初の呼びかけからの時刻（秒）"), fontsize=8.5)
        ax3.set_ylabel(t["yaw"], fontsize=8); ax3.tick_params(labelsize=7.5); ax3.legend(fontsize=7, loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.0))
        if -5 <= t_img - x0 <= 7:
            ax3.axvline(t_img - x0, color="#333333", lw=1.0, ls=":"); ax3.text(t_img - x0 + 0.1, 0.04, t["photo_t"], transform=ax3.get_xaxis_transform(), fontsize=7.5, color="#333333", va="bottom")
        ax.axvline(t_img - a, color="#333333", lw=1.0, ls=":")
        ax.text(t_img - a + 0.6, 2.62, t["photo_t"], fontsize=7.5, ha="left", va="center", color="#333333", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        for sp in ("top", "right"): ax3.spines[sp].set_visible(False)
        ck = None
        values["child"] = (f"Attention-bid rate\n{len(bids) / minutes:.1f} / min ({len(bids)} bids)\n\nHead turn after bid 1\n{sw:.0f}°, z = {z:+.2f}" if lang == "en"
                           else f"呼びかけの頻度\n{len(bids) / minutes:.1f} / 分（{len(bids)} 回）\n\n呼びかけ 1 後の頭の振れ\n{sw:.0f}°、z = {z:+.2f}")
    def coh(k):
        r, lo, hi, n, q = COHORT[k]
        return (f"ρ = {r} [{lo}, {hi}]\nn = {n}, q = {q}" if lang == "en" else f"ρ = {r} [{lo}, {hi}]\nn = {n}、q = {q}")
    if key == "rja":
        values["cohort"] = (("Bid rate\n" + coh("bids") + "\n\nHead turn\n" + coh("turn")) if lang == "en" else ("呼びかけ\n" + coh("bids") + "\n\n頭の振れ\n" + coh("turn")))
    else:
        values["cohort"] = coh(ck)
    chain(fig, [0.03, 0.035, 0.94, 0.165], key, lang, t, values)
    # (the footnote on the designated pair was removed on 2026-10-26 at the user's request)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"fig_activity_{key}_{lang}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["en", "ja", "both"])
    ap.add_argument("--only", nargs="+", default=list(ACT), choices=list(ACT))
    ap.add_argument("--pid", required=True, help="the session drawn (release: no default)")
    ap.add_argument("--image-dir", type=Path, required=True, help="folder of the stills <ID>_<int(t_img)>_final.png")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    global PID, IMG_DIR
    PID, IMG_DIR = a.pid, a.image_dir
    plt = setup()
    cache = {}
    for key in a.only:
        for lang in (["en", "ja"] if a.lang == "both" else [a.lang]):
            render(key, lang, a.out_dir, a.image_dir, plt, cache)


if __name__ == "__main__":
    main()
