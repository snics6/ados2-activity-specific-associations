#!/usr/bin/env python3
"""Copy of gen3/frontiers/code/2_analysis/paper/make_figures.py (copied 2026-10-27; the manuscript's code itself is left
unchanged). Used for Figures 6 and 7 of the v2 manuscript (fig3_cells.pdf, fig4_adjusted.pdf). Changes from the source:
  1. cells: the y axis runs to 24.5 instead of 22, so that the box of the annotation no longer covers the points at an
     SA score of 15; minus signs in the annotation are U+2212 rather than hyphens.
  2. adjusted: ticks every 0.3 (the MaxNLocator(3) of the source printed 0.00 0.25 0.50 touching one another in the
     free-play panel), and the panel titles written out ("Joint attention", "Demonstration") instead of abbreviated.
  3. across: the panels carry the letters A-D that the caption of Figure 8 cites (outside the plot area, as the
     journal requires), and across and grid print minus signs as U+2212.
  4. ROOT points at gen3/frontiers/code/2_analysis; --out-dir=DIR sets the output directory (default: the configured
     figure directory, as in the source); the figures named on the command line are drawn (default: all).
  6. cells (2026-10-29, the user's decision): the designated pairs are annotated with the one-sided q (numbers.json
     "primary" q, BH of the one-sided permutation p of the frozen design) and the one-sided 95% bootstrap bound in the
     derived direction (results/onesided_v2/designated_onesided.csv, gen3/scripts/onesided_designated_v2.py), written
     [>= b] for a positive sign and [<= b] for a negative one, instead of the two-sided q and interval.
  5. --ja labels use the terms of the Japanese manuscript paper/main_v2_ja.md (2026-10-29; the source used older terms).
     The Japanese figures are written to <out-dir>/ja/ and installed as figures_v2/<name>_ja.pdf.
Usage (repo root):
  ADOS_CONFIG=gen3/frontiers/config/gen3_v1.yaml gen3/venv/bin/python gen3/scripts/make_figures_results_v2.py \
      --out-dir=gen3/frontiers/work/gen3_v1/paper/figures_print cells adjusted
The docstring of the source follows.
"""
# 本文の図を作る．数値は <out_dir>/paper/numbers.json と <out_dir>/outputs2/ の点データ，
# <out_dir>/paper/results/round1/ の調整した相関からのみ取る．
# 
# ファイル名の番号は本文の図番号に合わせてある（投稿時に1枚ずつ上げるため）．
# 関数は作った順に並んでいるので，定義の順序は図番号の順ではない．
# 設計の格子だった fig1_design は，同じ4x4の格子が fig4_grid にあるので本文から外した．
# 

from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1] / "pairs"      # release layout: the manuscript's analysis code
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402

# --ja を付けると，ラベルを日本語にした図を figures/ja/ に書く（日本語の草稿用）．
# 投稿用の英語の図は figures/ 直下のまま触らない．
JA = "--ja" in sys.argv
_OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out-dir=")), None)
FIG = (Path(_OUT) if _OUT else C.FIGURES) / ("ja" if JA else ""); FIG.mkdir(parents=True, exist_ok=True)
plt.style.use(str(C.MPLSTYLE))
# 目盛りは図の内側に向ける（共通スタイルは他の論文にも効くので，ここで上書きする）
# 図の文字はサンセリフにする．Scientific Reports が図の字体をそう指定している
# （"Use a clear, sans-serif typeface (for example, Helvetica) for figure lettering"）．
# 共通スタイルは font.family: serif なので，この論文だけここで上書きする．
plt.rcParams.update({"xtick.direction": "in", "ytick.direction": "in",
                     "xtick.major.size": 3.0, "ytick.major.size": 3.0,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "font.family": "sans-serif",
                     # 図の文字は太字にし，仕上がりで 8〜9 ポイントにする（Frontiers の規程は最小 8 ポイント）．
                     # 図はどれも本文の幅（42pc = 7.0 in）で作り，組版で拡大・縮小されないようにする．
                     # 2026-10-15 に利用者の指示で大きく太くしたが，大きすぎたので同日に 8〜9 ポイントへ戻した
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
W = 7.0                                 # 本文の幅（in）．FrontiersinVancouver.cls の \textwidth


def fs(x: float) -> float:
    """コードに書いた文字の大きさを 1.05 倍にし，8 ポイントを下限にする．"""
    return round(max(8.0, x * 1.05), 2)
if JA:
    import matplotlib.font_manager as fm
    # 太字のある Noto Sans CJK JP を使う（IPAex ゴシックには太字が無い）
    for _f in C.JA_FONTS:               # 設定ファイルの ja_fonts（既定は Noto Sans CJK の標準と太字）
        fm.fontManager.addfont(_f)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False

def flat(c, a):
    """色 c を白地に a の濃さで載せたときの色を返す．
    EPS は透明度を持てないので，alpha を使うと PDF と EPS で見た目がずれる．
    最初から混ぜた色で描けば，どちらも同じになる．"""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return (a * r + 1 - a, a * g + 1 - a, a * b + 1 - a)


EPS = FIG / "eps"                 # 投稿用の個別ファイル．Snapp は PDF を挙げていない


def save(fig, name, **kw):
    """PDF（本文が読む）と EPS（投稿時に個別に上げる）を書く．日本語版は PDF だけ．"""
    fig.savefig(FIG / (name + ".pdf"), **kw)
    if not JA:
        EPS.mkdir(exist_ok=True)
        fig.savefig(EPS / (name + ".eps"), **kw)
    plt.close(fig)


NUM = json.loads(C.NUMBERS.read_text())
TASK_ORDER = [3, 4, 6, 7]
TASK_SHORT = {3: "Joint\nattention", 4: "Demonstration", 6: "Book\nstory", 7: "Free play"}
PRIMARY_DIR = "exp2_speakerfree"
CONTROL_DIR = "exp2_control_speakerfree"
FEAT_ORDER = ["txt_attention_bid_per_min", "ges_child_head_turn_z",
              "dyad_silence_frac_all", "ges_child_leaning_away_per_min"]
FEAT_SHORT = {"txt_attention_bid_per_min": "Attention-bid\nrate",
              "ges_child_head_turn_z": "Head turn\nafter a bid",  # v2 (2026-12-17): "the bid" -> "a bid", as in the text
              "dyad_silence_frac_all": "Silent\nfraction",
              "ges_child_leaning_away_per_min": "Large trunk\ntilt rate"}
FEAT_UNIT = {"txt_attention_bid_per_min": "bids per min",
             "ges_child_head_turn_z": "z, against reference windows",  # v2 (2026-12-17): as in Section 2.6
             "dyad_silence_frac_all": "fraction of the activity",
             "ges_child_leaning_away_per_min": "time points per min"}
SHORT_TITLE = {(3, "txt_attention_bid_per_min"): "Joint attention\nattention-bid rate",
               (3, "ges_child_head_turn_z"): "Joint attention\nhead turn after a bid",
               (6, "dyad_silence_frac_all"): "Book story\nsilent fraction",
               (7, "dyad_silence_frac_all"): "Free play\nsilent fraction",
               (4, "ges_child_leaning_away_per_min"): "Demonstration\nlarge trunk tilt rate"}
JA2ID = {"共同注意": 3, "実演": 4, "本のストーリーの説明": 6, "自由遊び": 7}
TEXT = {"sa": "SA score",
        "rho_axis": "Spearman $\\rho$ with SA score",
        "low": "$\\leftarrow$ lower SA score", "high": "higher SA score $\\rightarrow$",
        "designated": ",  designated", "groups": "groups:"}
if JA:
    # 訳語は日本語版の本文（paper/main_v2_ja.md）に合わせる（2026-10-29）
    TASK_SHORT = {3: "共同注意", 4: "実演", 6: "絵本の語り", 7: "自由遊び"}
    FEAT_SHORT = {"txt_attention_bid_per_min": "呼びかけの\n頻度",
                  "ges_child_head_turn_z": "呼びかけ後の\n頭の振れ",
                  "dyad_silence_frac_all": "沈黙の割合",
                  "ges_child_leaning_away_per_min": "上体の大きな\n傾きの頻度"}
    FEAT_UNIT = {"txt_attention_bid_per_min": "1 分あたりの呼びかけの数",
                 "ges_child_head_turn_z": "z（その子の参照窓に対して）",  # v2 (2026-12-17): 2.6 節に合わせた
                 "dyad_silence_frac_all": "活動に占める割合",
                 "ges_child_leaning_away_per_min": "1 分あたりの時点の数"}
    SHORT_TITLE = {(3, "txt_attention_bid_per_min"): "共同注意\n呼びかけの頻度",
                   (3, "ges_child_head_turn_z"): "共同注意\n呼びかけ後の頭の振れ",
                   (6, "dyad_silence_frac_all"): "絵本の語り\n沈黙の割合",
                   (7, "dyad_silence_frac_all"): "自由遊び\n沈黙の割合",
                   (4, "ges_child_leaning_away_per_min"): "実演\n上体の大きな傾きの頻度"}
    TEXT = {"sa": "SA 得点",
            "rho_axis": "SA 得点との Spearman の $\\rho$",
            "low": "$\\leftarrow$ SA 得点が低い", "high": "SA 得点が高い $\\rightarrow$",
            "designated": "、指定した活動", "groups": "群の人数："}  # v2 (2026-12-17): 「指定した組」→「指定した活動」 (the English label "designated" marks the designated activity)

INK, MUTED, GRID = "#1f2328", "#5b6570", "#d8dce1"
COOL, WARM = "#2f6f9f", "#c2582f"          # 診断色ではなく極性の2色
DIVERGE = LinearSegmentedColormap.from_list("bo", [COOL, "#eceff1", WARM])


def points(path):
    rows = list(csv.DictReader(open(C.OUTPUTS2 / path)))
    for r in rows:
        r["task"] = JA2ID[r["task_ja"]]
    return rows


def q_two_sided() -> dict:
    """指定した5組の両側 q．control の両側 p（並べ替え1万回）を，5組を1つの族として BH で補正する．

    本文の表2・4.2 と同じ値（0.024，0.040）になる．primary の "q" は片側検定の p から作った古い値なので使わない．
    """
    keys = [(c["task"], c["feature"]) for c in NUM["primary"]]
    p = {(c["task"], c["feature"]): c["p_two"] for c in NUM["control"] if c["matched"]}
    ps = np.array([p[k] for k in keys])
    order = np.argsort(ps)
    m = len(ps)
    q = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, ps[i] * m / rank)
        q[i] = running
    return dict(zip(keys, q))


# ------------------------------------------------- 本文 図2 — 指定した5セルの散布図
def cells():
    pts = points(f"{PRIMARY_DIR}/points.csv")
    one = {(int(r["task"]), r["feature"]): float(r["bound1"])
           for r in csv.DictReader(open(C.RESULTS / "onesided_v2" / "designated_onesided.csv", encoding="utf-8"))}
    n = len(NUM["primary"])
    ncol = 3 if n > 4 else 2
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(W, 2.45 * nrow))
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, cell in zip(axes.ravel(), NUM["primary"]):
        rs = [r for r in pts if r["task"] == cell["task"] and r["feature"] == cell["feature"]]
        x = np.array([float(r["x"]) for r in rs]); y = np.array([float(r["y"]) for r in rs])
        col = WARM if cell["rho"] > 0 else COOL
        ax.scatter(x, y, s=16, facecolor=flat(col, .85), edgecolor="white", linewidth=.6, zorder=3)
        # 四分位で区切った群ごとの SA の中央値（順位相関を線形近似で描かないための要約）．
        # 同じ値の子どもは必ず同じ群に入れる（上体の動きは下の四分位が0なので，0の子どもは1つの群にまとまる．
        # 査読ラウンド1の K17．以前は区間の両端を含めたので，0の子どもが複数の群に入っていた）
        edges = np.unique(np.quantile(x, [.25, .5, .75]))
        grp = np.searchsorted(edges, x, side="left")
        bx, byy, bn = [], [], []
        for g in range(len(edges) + 1):
            m = grp == g
            if m.sum() >= 3:
                bx.append(float(np.median(x[m]))); byy.append(float(np.median(y[m]))); bn.append(int(m.sum()))
        ax.plot(bx, byy, color=flat(col, .75), linewidth=1.6, marker="D", markersize=4,
                markerfacecolor="white", markeredgewidth=1.2, zorder=4)
        # 群ごとの人数は左上の欄に左の群から順に書く（査読ラウンド2の ML-O2．印の横に書くと数字が重なる）
        ax.set_title(SHORT_TITLE[(cell["task"], cell["feature"])], fontsize=fs(8.2), linespacing=1.15)
        ax.set_xlabel(FEAT_UNIT[cell["feature"]])
        ax.set_ylabel(TEXT["sa"])
        # SA 得点は整数なので目盛りは 5 点ごと．上に数値の欄の余白を取る
        ax.set_ylim(-1, 24.5); ax.set_yticks([0, 5, 10, 15])
        ax.grid(True, color=flat(GRID, .7), linewidth=.6, zorder=0)
        ax.set_axisbelow(True)
        ax.text(.03, .97, ("$\\rho$ = %+.3f  [%s %+.2f]\nn = %d,  q = %.3f\n%s %s"
                % (cell["rho"], "\u2265" if cell["sign"] > 0 else "\u2264", one[(cell["task"], cell["feature"])],
                   cell["n"], cell["q"],
                   TEXT["groups"], " / ".join(map(str, bn)))).replace("-", "\u2212"),
                transform=ax.transAxes, va="top", ha="left", fontsize=fs(7.5), color=INK,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none"))
    fig.tight_layout()
    save(fig, "fig3_cells")


# ------------------------------------------------- 本文 図4 — 4指標×4課題のグリッド
def grid():
    M = np.full((len(FEAT_ORDER), len(TASK_ORDER)), np.nan)
    for c in NUM["control"]:
        M[FEAT_ORDER.index(c["feature"]), TASK_ORDER.index(c["task"])] = c["rho"]
    fig, ax = plt.subplots(figsize=(W, 0.6 * len(FEAT_ORDER) + 0.9))
    # imshow ではなく pcolormesh で塗る．imshow は EPS に出すとき 4x4 の配列を
    # savefig.dpi(300) まで引き伸ばしたラスタとして埋め込み，1枚で 8.4MB になる．
    # pcolormesh は16個の四角形としてベクタのまま出る．見た目は同じである．
    im = ax.pcolormesh(np.arange(-.5, len(TASK_ORDER) + .5),
                       np.arange(-.5, len(FEAT_ORDER) + .5),
                       M, cmap=DIVERGE, vmin=-.4, vmax=.4)
    ax.invert_yaxis()
    for c in NUM["control"]:
        i, j = FEAT_ORDER.index(c["feature"]), TASK_ORDER.index(c["task"])
        ax.text(j, i, ("%+.3f" % c["rho"]).replace("-", "\u2212"), ha="center", va="center", fontsize=fs(8.5), color=INK)
        if c["matched"]:
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor=INK,
                                   linewidth=1.8, zorder=4))
    ax.set_xticks(range(len(TASK_ORDER)))
    ax.set_xticklabels([TASK_SHORT[t] for t in TASK_ORDER])
    ax.set_yticks(range(len(FEAT_ORDER)))
    ax.set_yticklabels([FEAT_SHORT[f].replace("\n", "" if JA else " ") for f in FEAT_ORDER])
    ax.set_xticks(np.arange(-.5, len(TASK_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(FEAT_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.02)
    cb.set_label(TEXT["rho_axis"], fontsize=fs(8))
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "fig6_grid")


# ------------------------------------------------- 本文 図3 — 同じ指標の課題による違い
# 同じ指標を4課題に当てて，効き方が課題ごとに違うことを見せる．
# 左は沈黙の割合（設計が課題6と7で指定），右は呼びかけ直後の頭の振れ
# （課題3で指定．課題6では符号が反転する）．
# パネル記号（A，B）は図に書き込まない．Frontiers は組版のときに付けるので，図の中には題だけを置く．
ACROSS = (("dyad_silence_frac_all", "Silent fraction"),
          ("ges_child_head_turn_z", "Head turn after a bid"),  # v2 (2026-12-17)
          ("txt_attention_bid_per_min", "Attention-bid rate"),
          ("ges_child_leaning_away_per_min", "Large trunk tilt rate"))
if JA:
    ACROSS = (("dyad_silence_frac_all", "沈黙の割合"),
              ("ges_child_head_turn_z", "呼びかけ後の頭の振れ"),
              ("txt_attention_bid_per_min", "呼びかけの頻度"),
              ("ges_child_leaning_away_per_min", "上体の大きな傾きの頻度"))


def across():
    """4特徴それぞれの，4課題での SA 得点との相関と 95% 区間（本文 図5）．行のラベルは軸の外に置く．
    査読ラウンド1で RQ2 を4特徴すべての比較にしたので，以前の2特徴の図（fig3_reversal）を広げた．"""
    fig, axes = plt.subplots(2, 2, figsize=(W, 6.0))
    XLIM = (-.72, .86)

    def row_label(ax, y, text, sub=None):
        tr = ax.get_yaxis_transform()
        ax.text(-.03, y, text, transform=tr, ha="right", va="center",
                fontsize=8.5, color=INK, clip_on=False)
        if sub:
            ax.text(-.03, y - .34, sub, transform=tr, ha="right", va="center",
                    fontsize=8, color=MUTED, clip_on=False)

    for ax, letter, (feature, title) in zip(axes.ravel(), "ABCD", ACROSS):
        rows = []
        for t in TASK_ORDER:
            hit = [c for c in NUM["control"] if c["task"] == t and c["feature"] == feature]
            if not hit:
                continue
            c = hit[0]
            rows.append((TASK_SHORT[t].replace("\n", " "), c["rho"], c["ci_lo"],
                         c["ci_hi"], c["matched"], c["n"]))
        n = len(rows)
        for k, (lab, r, lo, hi, m, nn) in enumerate(rows):
            y = n - k
            col = WARM if r > 0 else COOL
            if m:
                ax.axhspan(y - .45, y + .45, color="#f4f5f6", zorder=0)
            ax.plot([lo, hi], [y, y], color=flat(col, .9), linewidth=2.2,
                    solid_capstyle="round", zorder=3)
            ax.scatter([r], [y], s=40, facecolor=col,
                       edgecolor=INK if m else "white", linewidth=1.3 if m else .8, zorder=4)
            ax.text(hi + .03, y, ("%+.3f" % r).replace("-", "\u2212"), va="center", fontsize=8, color=INK, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"))
            row_label(ax, y, lab, "n = %d%s" % (nn, TEXT["designated"] if m else ""))
        ax.axvline(0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        ax.set_xlim(*XLIM); ax.set_ylim(.4, n + 1.2)
        ax.set_yticks([]); ax.set_xticks([-.5, 0, .5])
        ax.set_xlabel(TEXT["rho_axis"])
        ax.text(-.04, n + .85, TEXT["low"], ha="right", va="center", fontsize=8, color=COOL)
        ax.text(.04, n + .85, TEXT["high"], ha="left", va="center", fontsize=8, color=WARM)
        ax.set_title(f"{letter}    {title}", fontsize=fs(9), loc="left")
        ax.grid(True, axis="x", color=flat(GRID, .7), linewidth=.6); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(wspace=.70, hspace=.55, left=.18, right=.97)
    save(fig, "fig5_across")


# ------------------------------------------------- 本文 図4 — 指定した5組の調整した相関
ADJ_ROWS = [("unadj", "Unadjusted"), ("agedur", "Age and duration"), ("examiner", "Examiner"),
            ("A1", "Language level (A-1)"), ("E1", "Overactivity (E-1)"), ("SAminusA7", "SA score less A-7")]
PAIR_TITLE = {(3, "txt_attention_bid_per_min"): "Joint attention\nbid rate",
              (3, "ges_child_head_turn_z"): "Joint attention\nhead turn",
              (6, "dyad_silence_frac_all"): "Book story\nsilence",
              (7, "dyad_silence_frac_all"): "Free play\nsilence",
              (4, "ges_child_leaning_away_per_min"): "Demonstration\ntrunk tilt"}
if JA:
    ADJ_ROWS = [("unadj", "調整なし"), ("agedur", "年齢と活動の長さ"), ("examiner", "検査者"),
                ("A1", "言語の水準（A-1）"), ("E1", "多動（E-1）"), ("SAminusA7", "A-7 を除いた SA 得点")]
    PAIR_TITLE = {(3, "txt_attention_bid_per_min"): "共同注意\n呼びかけの頻度",
                  (3, "ges_child_head_turn_z"): "共同注意\n頭の振れ",
                  (6, "dyad_silence_frac_all"): "絵本の語り\n沈黙",
                  (7, "dyad_silence_frac_all"): "自由遊び\n沈黙",
                  (4, "ges_child_leaning_away_per_min"): "実演\n上体の傾き"}


def adjusted():
    """指定した5組の順位相関を，調整なしと5通りの調整で並べる（本文 図4）．
    調整なしは表2と同じ値（control の区間），年齢と課題の長さは results/round1/partial_age_dur.csv，
    ほかは results/round1/adjust.csv（paper/round1_adjustments.py）から読む．"""
    import pandas as pd
    adj = pd.read_csv(C.RESULTS / "round1/adjust.csv")
    ad = pd.read_csv(C.RESULTS / "round1/partial_age_dur.csv")
    order = [(3, "txt_attention_bid_per_min"), (3, "ges_child_head_turn_z"), (6, "dyad_silence_frac_all"),
             (7, "dyad_silence_frac_all"), (4, "ges_child_leaning_away_per_min")]
    fig, axes = plt.subplots(1, 5, figsize=(W, 3.1), sharey=True)
    for k, (ax, (t, f)) in enumerate(zip(axes, order)):
        c = [c for c in NUM["control"] if c["task"] == t and c["feature"] == f][0]
        a = adj[(adj.task == t) & (adj.feature == f)].iloc[0]
        b = ad[(ad.task == t) & (ad.feature == f)].iloc[0]
        vals = {"unadj": (c["rho"], c["ci_lo"], c["ci_hi"]),
                "agedur": (b.rho_age_dur, b.ci_lo, b.ci_hi),
                "examiner": (a.rho_examiner, a.examiner_lo, a.examiner_hi),
                "A1": (a.rho_A1, a.A1_lo, a.A1_hi),
                "E1": (a.rho_E1, a.E1_lo, a.E1_hi),
                "SAminusA7": (a.rho_SAminusA7, a.SAminusA7_lo, a.SAminusA7_hi)}
        col = WARM if c["rho"] > 0 else COOL
        n = len(ADJ_ROWS)
        for i, (key, _lab) in enumerate(ADJ_ROWS):
            y = n - i
            r, lo, hi = vals[key]
            if key == "unadj":
                ax.axhspan(y - .45, y + .45, color="#f4f5f6", zorder=0)
            ax.plot([lo, hi], [y, y], color=flat(col, .9), linewidth=2.0, solid_capstyle="round", zorder=3)
            ax.scatter([r], [y], s=28, facecolor=col, edgecolor=INK if key == "unadj" else "white",
                       linewidth=1.1 if key == "unadj" else .7, zorder=4)
        ax.axvline(0, color=MUTED, linewidth=.9, linestyle=(0, (4, 3)), zorder=2)
        lo_all = min(v[1] for v in vals.values()); hi_all = max(v[2] for v in vals.values())
        pad = .08
        ax.set_xlim(min(lo_all, 0) - pad, max(hi_all, 0) + pad)
        ax.set_title(PAIR_TITLE[(t, f)], fontsize=8.5, loc="left")
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.set_major_locator(MultipleLocator(0.3))
        ax.grid(True, axis="x", color=flat(GRID, .7), linewidth=.6); ax.set_axisbelow(True)
        ax.set_ylim(.4, n + .6)
        if k == 0:
            ax.set_yticks([n - i for i in range(n)])
            ax.set_yticklabels([lab for _k, lab in ADJ_ROWS], fontsize=8.5)
        else:
            ax.tick_params(axis="y", length=0)
        if k == 2:
            ax.set_xlabel(TEXT["rho_axis"], fontsize=fs(8))
    fig.tight_layout()
    fig.subplots_adjust(wspace=.28)
    save(fig, "fig4_adjusted")


# ------------------------------------------------- 本文 図2 — 処理の流れと特徴の定義
def pipeline():
    """録画から4つの特徴までの流れ（上）と，頭の振れと沈黙の割合の測り方の模式図（下）．下段はデータではない．"""
    from matplotlib.patches import FancyBboxPatch
    # 上段の箱は（題, 説明）の2段で書く．題は濃い字，説明は薄い字にして，図1と同じ読み方にする
    if JA:
        L = dict(hdr=("録画", "自動の処理", "特徴（人手で付けた課題の区間ごとに計算）"),
                 rec=("検査全体", "映像と音声"),
                 sp=("発話区間の検出と\n書き起こし", "Whisper large-v3"),
                 face=("顔の検出と\n子どもの同定", "頭の向き（0.25 秒ごと）"),
                 pose=("姿勢の推定と追跡", "YOLOv8-pose\n上体の傾き（0.25 秒ごと）"),
                 f1=("沈黙の割合", "発話の無い時間 ÷ 課題の長さ"),
                 f2=("呼びかけ語の数", "一覧の表現を含む発話の1分あたりの回数\n（3.0 秒以内は1回）"),
                 f3=("呼びかけ直後の頭の振れ", "最初の呼びかけの後 3.0 秒の振れ\n（直前 2.0 秒が基準，z 値）"),
                 f4=("上体の大きな傾きの頻度", "20度を超えて傾いた時点の\n1分あたりの数"),
                 onset="最初の呼びかけが\n観察窓の起点",
                 t_sp="発話区間", t_bid="呼びかけ（「見て」）", t_yaw="子どもの頭の向き",
                 t_base="基準 2.0 秒", t_win="観察窓 3.0 秒", t_max="基準の中央値から\nの最大の振れ",
                 t_sil="発話なし", t_axis="時間（秒）", t_note="下段は測り方を示す模式図で，データではない")
    else:
        L = dict(hdr=("Recording", "Automatic processing", "Feature (computed within each hand-marked activity span)"),
                 rec=("Whole\nsession", "video and\naudio"),
                 sp=("Speech detection\nand transcription", "Whisper large-v3"),
                 face=("Face detection and\nidentification\nof the child", "head yaw every 0.25 s"),
                 pose=("Body pose estimation\nand tracking", "YOLOv8-pose;\ntrunk tilt every 0.25 s"),
                 f1=("Silent fraction", "time without speech / activity duration"),
                 f2=("Attention-bid rate", "utterances with a listed expression per min\n(merged within 3.0 s)"),
                 f3=("Head turn after a bid", "yaw excursion in the 3.0 s after the first bid\n(2.0 s baseline, z-score)"),
                 f4=("Large trunk tilt rate", "time points with the trunk tilted\nover 20° from upright, per min"),
                 onset="the first bid\nopens the window",
                 t_sp="speech", t_bid="bid (“look!”)", t_yaw="child's head yaw",
                 t_base="baseline 2.0 s", t_win="window 3.0 s", t_max="largest deviation\nfrom baseline median",
                 t_sil="no speech", t_axis="time (s)", t_note="The lower panel is a schematic of the definitions, not data")
    fig = plt.figure(figsize=(W, 6.6))
    TOP = (.40, .60)                                  # 上段の軸の下端と高さ（図に対する割合）
    # 左右に余白を取る．0〜1 ちょうどにすると，端の箱の枠（角を丸めた分だけ外にはみ出す）が図の端で切れる（2026-10-15 に利用者が指摘）
    ax = fig.add_axes([0, TOP[0], 1, TOP[1]]); ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.01, 1); ax.axis("off")
    H_PT = 6.6 * TOP[1] * 72.0                        # 上段の軸の高さ（pt）．行の高さの換算に使う
    TS, SS = 8.5, 8.0                                 # 題と説明の文字の大きさ（pt）

    def box(x, y, w, h, title, sub=None, fc="white", ec=INK, scol=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    facecolor=fc, edgecolor=ec, linewidth=.9))
        lt, ls = TS * 1.28 / H_PT, SS * 1.32 / H_PT
        nt = title.count("\n") + 1
        ns = sub.count("\n") + 1 if sub else 0
        gap = .018 if sub else 0.
        top = y + h / 2 + (nt * lt + gap + ns * ls) / 2
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=TS, color=INK,
                weight="bold", linespacing=1.28)
        if sub:
            ax.text(x + w / 2, top - nt * lt - gap, sub, ha="center", va="top", fontsize=SS,
                    color=scol, linespacing=1.32)

    def arw(x0, y0, x1, y1, color=MUTED):
        # 矢じりは mutation_scale で大きさを決める．箱の間は矢じりが潰れない長さ（6 mm 以上）を空ける
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=13,
                                    shrinkA=0, shrinkB=1.5))

    def line(xs, ys_, color=MUTED):
        ax.plot(xs, ys_, color=color, lw=1.2, solid_capstyle="round", solid_joinstyle="round")

    # 列：録画 → 自動の処理 → 特徴．特徴の行に処理の箱をそろえ，矢印をすべて水平にする
    xr, wr = .005, .125
    xp, wp = .215, .245
    xf, wf = .545, .45
    fy = {"f1": .755, "f2": .535, "f3": .245, "f4": .025}
    fh = {"f1": .165, "f2": .165, "f3": .165, "f4": .165}
    mid = {k: fy[k] + fh[k] / 2 for k in fy}
    for cx, cw, label in ((xr, wr, L["hdr"][0]), (xp, wp, L["hdr"][1]), (xf, wf, L["hdr"][2])):
        ax.text(cx + cw / 2, .955, label, ha="center", va="bottom", fontsize=8, color=MUTED, weight="bold")
    proc = {"sp": (fy["f2"], fy["f1"] + fh["f1"]), "face": (fy["f3"], fy["f3"] + fh["f3"]),
            "pose": (fy["f4"], fy["f4"] + fh["f4"])}
    for k, (lo, hi) in proc.items():
        box(xp, lo, wp, hi - lo, *L[k])
    rlo, rhi = mid["f3"] - .02, mid["f2"] + .02
    box(xr, rlo, wr, rhi - rlo, *L["rec"], fc="#f4f5f6")
    # 録画から3つの処理へ：縦の幹を1本立て，各箱へ水平の矢印を出す
    trunk = xr + wr + .035
    pm = {k: (lo + hi) / 2 for k, (lo, hi) in proc.items()}
    line([xr + wr + .006, trunk], [(rlo + rhi) / 2, (rlo + rhi) / 2])
    line([trunk, trunk], [pm["pose"], pm["sp"]])
    for k in proc:
        arw(trunk, pm[k], xp - .007, pm[k])
    for k in fy:
        box(xf, fy[k], wf, fh[k], *L[k], fc=flat(WARM, .08) if k in ("f1", "f2") else flat(COOL, .08))
    xo = xp + wp + .007
    arw(xo, mid["f1"], xf - .007, mid["f1"]); arw(xo, mid["f2"], xf - .007, mid["f2"])
    arw(xo, mid["f3"], xf - .007, mid["f3"]); arw(xo, mid["f4"], xf - .007, mid["f4"])
    # 呼びかけが頭の振れの観察窓の起点になる
    xa = xf + .05
    arw(xa, fy["f2"] - .008, xa, fy["f3"] + fh["f3"] + .008, color=WARM)
    ax.text(xa + .02, (fy["f2"] + fy["f3"] + fh["f3"]) / 2, L["onset"], ha="left", va="center",
            fontsize=8, color=WARM, linespacing=1.2)

    # 下段：模式図
    bx = fig.add_axes([.07, .095, .90, .275])          # 下に軸の名前と注記の2行ぶんを空ける
    t = np.linspace(0, 12, 600)
    rng = np.random.default_rng(3)
    yaw = 4 * np.sin(t * 1.3) * np.exp(-((t - 3) ** 2) / 40) + rng.normal(0, .6, t.size).cumsum() * .08
    turn = np.where((t > 6.2) & (t < 9), 22 * np.sin(np.clip((t - 6.2) / 2.8, 0, 1) * np.pi), 0)
    yaw = yaw + turn
    bx.plot(t, yaw, color=COOL, lw=1.6)
    bx.axvspan(4.0, 6.0, color=flat(MUTED, .18), lw=0)
    bx.axvspan(6.0, 9.0, color=flat(WARM, .14), lw=0)
    base_med = float(np.median(yaw[(t >= 4) & (t < 6)]))
    bx.plot([4, 9], [base_med, base_med], color=MUTED, lw=1.0, linestyle=(0, (3, 2)))
    k = int(np.argmax(np.abs(yaw[(t >= 6) & (t <= 9)] - base_med))) + int(np.searchsorted(t, 6))
    bx.annotate("", xy=(t[k], yaw[k]), xytext=(t[k], base_med),
                arrowprops=dict(arrowstyle="<->", color=WARM, lw=1.2, mutation_scale=11))
    # 説明は山の右肩に置く（矢印の中ほどに置くと，下りの曲線と重なる）
    bx.text(t[k] + .8, yaw[k], L["t_max"], fontsize=fs(6.8), color=WARM, va="top")
    segs = [(.5, 2.0), (2.6, 3.4), (6.0, 6.9), (7.6, 8.2), (10.2, 11.3)]
    top = yaw.max() + 7
    for a, b in segs:
        bx.add_patch(Rectangle((a, top), b - a, 2.4, facecolor=flat(INK, .35) if a != 6.0 else WARM, lw=0))
    bx.text(6.0, top + 3.4, L["t_bid"], fontsize=fs(6.8), color=WARM, ha="left")
    bx.text(.5, top + 3.4, L["t_sp"], fontsize=fs(6.8), color=MUTED, ha="left")
    bx.text(4.7, top + 1.2, L["t_sil"], fontsize=fs(6.4), color=MUTED, ha="center", va="center")
    bx.text(5.0, yaw.min() - 3.0, L["t_base"], fontsize=fs(6.6), color=MUTED, ha="center")
    bx.text(7.5, yaw.min() - 3.0, L["t_win"], fontsize=fs(6.6), color=WARM, ha="center")
    bx.text(.2, yaw[int(np.searchsorted(t, .2))] + 3.0, L["t_yaw"], fontsize=fs(6.8), color=COOL, ha="left")
    bx.set_xlim(0, 12); bx.set_ylim(yaw.min() - 5, top + 6.5)
    bx.set_yticks([]); bx.set_xlabel(L["t_axis"])
    for sname in ("left", "right", "top"):
        bx.spines[sname].set_visible(False)
    fig.text(.5, .008, L["t_note"], ha="center", fontsize=fs(6.4), color=MUTED, style="italic")
    save(fig, "fig2_pipeline")


# ------------------------------------------------- 本文 図1 — 研究の全体図
def overview():
    """研究の全体図：録画 → 人手で取った4課題 → 課題ごとに指定した指標 → SA との順位相関."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from decimal import ROUND_HALF_UP, Decimal

    # 課題の長さの中央値（分）．numbers.json から読み，表1と同じく小数1桁に四捨五入する
    med = {t: str(Decimal(repr(round(float(v), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
           for t, v in NUM["task_duration_median_min"].items()}

    if JA:
        head = ("ADOS-2\nモジュール2", "検査全体の\n映像と音声")
        tail = "SA 得点との\n順位相関"
        unit = "中央値 %s 分"
        rows = [("共同注意", med["3"], "呼びかけ語の数",
                 "注意を向けさせる決まった\n言い方が現れる頻度", "+"),
                (None, None, "呼びかけ直後の頭の振れ",
                 "最初の呼びかけからの3秒で\n頭がどれだけ動くか", "\u2212"),
                ("実演", med["4"], "上体の大きな傾き",
                 "上体が直立から大きく\n傾いている時間の割合", "+"),
                ("本のストーリー\nの説明", med["6"], "沈黙の割合",
                 "課題のうち誰も話していない\n時間の割合", "+"),
                ("自由遊び", med["7"], "沈黙の割合",
                 "課題のうち誰も話していない\n時間の割合", "+")]
        note = ("どの行動特徴をどの課題に割り当てるか，そして各相関の向きは，\n"
                "各課題が何を引き出すかについて ADOS-2 のプロトコルが述べている記述から導いた．\n"
                "区間を付けた10課題のうち4課題を解析し，課題の境界は人手で決めた．")
        cols = ("課題と長さの中央値", "行動特徴", "向き")
    else:
        head = ("ADOS-2\nModule 2", "video and\naudio of\nthe whole\nsession")
        tail = "Rank\ncorrelation\nwith the\nSA score"
        unit = "median %s min"
        rows = [("Response to\njoint attention", med["3"], "Attention-bid rate",
                 "how often a set phrase\nfor directing attention\nis spoken", "+"),
                (None, None, "Head turn after a bid",
                 "how far the child's head\nmoves in the 3 s after\nthe first bid", "\u2212"),
                ("Demonstration", med["4"], "Large trunk tilt rate",
                 "how much of the time\nthe trunk is tilted\nfar from upright", "+"),
                ("Telling a story\nfrom a book", med["6"], "Silent fraction",
                 "share of the activity\nwith nobody speaking", "+"),
                ("Free play", med["7"], "Silent fraction",
                 "share of the activity\nwith nobody speaking", "+")]
        note = ("Which feature goes with which activity, and the sign of each correlation,\n"
                "come from what the ADOS-2 protocol states the activity is designed to elicit.\n"
                "Four of the ten segmented activities were analysed; their boundaries were marked by hand.")
        cols = ("Activity (median duration)", "Behavioural feature", "Sign")

    H_IN = 5.0
    fig = plt.figure(figsize=(W, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])            # 図の全面を使う（余白は bbox_inches="tight" で落とす）
    ax.set_xlim(-.018, 1.060); ax.set_ylim(0, 1); ax.axis("off")
    H_PT = H_IN * 72.0
    PAD = .014                      # 枠は boxstyle の pad ぶん外へ膨らむ
    TINT = "#eef4f9"

    def fitted(text, w, size, weight=None):
        """箱（データ座標で幅 w）に収まるまで文字を小さくする．

        行動特徴の名前は改名で伸びることがあり，はみ出しに気づきにくい．
        いちばん長い行を実測して，収まる大きさまで落とす．
        """
        r = fig.canvas.get_renderer()
        px = (ax.transData.transform((w, 0))[0] - ax.transData.transform((0, 0))[0]) * .90
        for _ in range(24):
            wid = 0.
            for line in text.split("\n"):
                t = ax.text(0, 0, line, fontsize=size, weight=weight)
                wid = max(wid, t.get_window_extent(renderer=r).width)
                t.remove()
            if wid <= px or size <= 8.0:
                return size
            size -= .15
        return size

    def stacked(x, y, w, h, title, sub=None, fc="white", ec=INK, lw=.8,
                ts=fs(7.4), ss=fs(5.9), scol=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.018",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ts = fitted(title, w, ts, "bold")
        if sub:
            ss = fitted(sub, w, ss)
        lt, ls = ts * 1.30 / H_PT, ss * 1.40 / H_PT
        nt = title.count("\n") + 1
        ns = (sub.count("\n") + 1) if sub else 0
        gap = .008 if sub else 0.
        top = y + h / 2 + (nt * lt + gap + ns * ls) / 2
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=ts, color=INK,
                weight="bold", linespacing=1.30, zorder=3)
        if sub:
            ax.text(x + w / 2, top - nt * lt - gap, sub, ha="center", va="top", fontsize=ss,
                    color=scol, linespacing=1.40, zorder=3)

    def arw(x0, y0, x1, y1, color=MUTED):
        # 矢じりが潰れないよう，列の間は 6 mm 以上空けてある
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                     lw=1.1, color=color, zorder=1, shrinkA=0, shrinkB=0))

    h, gap, top = .142, .021, .935
    ys = [top - h - i * (h + gap) for i in range(5)]
    # 列の間を空けて矢印を見せる（以前は活動と特徴の箱の間が 2 mm ほどしかなく，矢じりが潰れていた）
    xa, wa = .004, .125
    xb, wb = .205, .180
    xc, wc = .470, .310          # 行動特徴の名前は長い．箱を広げて字を小さくせずに済ませる
    xd, wd = .895, .155
    xj = xb + wb + .030                       # 共同注意の2本を束ねる分岐点
    ymid = (ys[0] + h + ys[4]) / 2
    spans = {0: (ys[1], ys[0] + h), 2: (ys[2], ys[2] + h),
             3: (ys[3], ys[3] + h), 4: (ys[4], ys[4] + h)}

    for cx, cw, label in ((xb, wb, cols[0]), (xc, wc, cols[1]),
                          (xc + wc + .012, .034, cols[2])):
        ax.text(cx + cw / 2, .962, label, ha="center", va="bottom", fontsize=fs(6.3),
                color=MUTED, weight="bold")

    # 列ごとに，いちばん長いラベルに合わせて文字の大きさをそろえる（不揃いを避ける）
    ts_act = min(fitted(r[0], wb, fs(7.4), "bold") for r in rows if r[0] is not None)
    ts_fea = min(fitted(r[2], wc, fs(7.4), "bold") for r in rows)
    ss_fea = min(fitted(r[3], wc, fs(5.9)) for r in rows)

    hh = h * 1.9                               # 左右の箱は文字が多いので高くする
    stacked(xa, ymid - hh / 2, wa, hh, head[0], head[1])
    stacked(xd, ymid - hh / 2, wd, hh, tail)
    for i, (act, dur, meas, gloss, sign) in enumerate(rows):
        col = WARM if sign == "+" else COOL
        if act is not None:
            lo, hi = spans[i]
            stacked(xb, lo, wb, hi - lo, act, unit % dur, fc=TINT, ec=COOL, lw=1.,
                    ts=ts_act, ss=fs(5.7), scol=COOL)
            arw(xa + wa + PAD, ymid, xb - PAD, (lo + hi) / 2)
        stacked(xc, ys[i], wc, h, meas, gloss, ec=col, lw=1., ts=ts_fea, ss=ss_fea)
        ax.add_patch(FancyBboxPatch((xc + wc + .012, ys[i] + h / 2 - .028), .034, .056,
                                    boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=col, ec=col, lw=.6, zorder=4))
        ax.text(xc + wc + .029, ys[i] + h / 2, sign, ha="center", va="center", fontsize=fs(8.6),
                color="white", weight="bold", zorder=5)
        lo, hi = spans[i if act is not None else 0]
        if i in (0, 1):                        # 共同注意だけ指標が2つある
            ym = (lo + hi) / 2
            if i == 0:
                ax.plot([xb + wb + PAD, xj], [ym, ym], color=MUTED, lw=1.1, zorder=1,
                        solid_capstyle="round")
            ax.plot([xj, xj], [ym, ys[i] + h / 2], color=col, lw=1.1, zorder=1,
                    solid_capstyle="round")
            arw(xj, ys[i] + h / 2, xc - PAD, ys[i] + h / 2, color=col)
        else:
            arw(xb + wb + PAD, (lo + hi) / 2, xc - PAD, ys[i] + h / 2, color=col)
        arw(xc + wc + .054, ys[i] + h / 2, xd - PAD, ymid)

    ax.text((-.018 + xd + wd + .010) / 2, .050, note, ha="center", va="center",
            fontsize=fs(6.4), color=COOL,
            style="italic", linespacing=1.55)
    save(fig, "fig1_overview", bbox_inches="tight")


if __name__ == "__main__":
    _names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["overview", "pipeline", "cells", "adjusted", "across", "grid"]
    for _n in _names:
        globals()[_n]()
    for p in sorted(FIG.glob("*.pdf")):
        print(p.name, p.stat().st_size, "bytes")
