#!/usr/bin/env python3
"""本文・図表に出す数値を一箇所で計算し，<out_dir>/paper/numbers.json に書き出す．

入力はすべて <out_dir>/outputs2/ 配下（scripts2/ の出力）．
本文の数値はこのファイルの出力からのみ取る．
"""
from __future__ import annotations
import csv, json, math, statistics as st, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402

OUT = C.OUTPUTS2
TASKS = {3: "Response to joint attention", 4: "Demonstration task",
         6: "Telling a story from a book", 7: "Free play"}
TASK_JA = {3: "共同注意", 4: "実演", 6: "本のストーリーの説明", 7: "自由遊び"}
JA2ID = {v: k for k, v in TASK_JA.items()}
# 話者判定に依存しない設計（outputs2/design_speakerfree_frozen.json）の特徴。
FEATNAME = {"txt_attention_bid_per_min": "Attention-bid rate",
            "ges_child_head_turn_z": "Head turn after the bid",
            "dyad_silence_frac_all": "Silent fraction",
            "ges_child_leaning_away_per_min": "Child leaning-away rate",
            "dyad_chain_mean": "Mean exchange-chain length",
            "txt_child_n_utt": "Child utterance count"}
SIGN = {(3, "txt_attention_bid_per_min"): +1, (3, "ges_child_head_turn_z"): -1,
        (6, "dyad_silence_frac_all"): +1, (7, "dyad_silence_frac_all"): +1,
        (4, "ges_child_leaning_away_per_min"): +1}
PRIMARY_DIR = "exp2_speakerfree"
CONTROL_DIR = "exp2_control_speakerfree"
SIMILARITY_DIR = "feature_similarity_speakerfree"
DISTRIBUTION_DIR = "feature_distributions_speakerfree"
# 課題をまたいで同じ特徴を比べるとき、どの特徴で比べるか。
# 沈黙の割合・頭の振れ・呼びかけ語の数の3つ。呼びかけ語の一覧は全課題で同じ1つ
# （src/ados_extract/windows.py の BID_RE）なので、頭の振れと同じく比べられる。
# 上体の大きな動きは0が多い（補足表 S6）が，査読ラウンド1の K6 で比べることにした。
CROSS_TASK_FEATURES = ("dyad_silence_frac_all", "ges_child_head_turn_z", "txt_attention_bid_per_min",
                       "ges_child_leaning_away_per_min")
# 比べる課題の組．共同注意を基準にする3特徴と，実演を基準にする上体（実演で指定しているため．査読ラウンド1の K6）．
# 4つ目はどの特徴も自由遊びと本のストーリーの説明．
DIFF_PAIRS = {"ges_child_leaning_away_per_min": [(4, 3), (4, 6), (4, 7), (7, 6)]}
DEFAULT_DIFF_PAIRS = [(3, 7), (3, 6), (3, 4), (7, 6)]


def read(path):
    return list(csv.DictReader(open(OUT / path)))


def partial_spearman(x, y, *ctrl):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.vstack([rankdata(c) for c in ctrl] + [np.ones(len(x))]).T
    res = lambda a: a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def main():
    num: dict = {}

    # ---- 参加者 ----
    lab = {r["participant_id"]: r for r in read("labels_min.csv")}
    sa = np.array([float(r["SA"]) for r in lab.values()])
    age = np.array([float(r["age_days"]) / 365.25 for r in lab.values() if r["age_days"]])
    sex = [r["sex"] for r in lab.values()]
    dx = [r["dx"] for r in lab.values()]
    num["sample"] = {
        "n": len(lab),
        "age_n": int(len(age)), "age_mean": float(age.mean()), "age_sd": float(age.std(ddof=1)),
        "age_min": float(age.min()), "age_max": float(age.max()),
        "sex_m": sex.count("M"), "sex_f": sex.count("F"), "sex_unknown": sex.count(""),
        "dx_autism": dx.count("Autism"), "dx_spectrum": dx.count("Autism-spectrum"),
        "dx_nonasd": dx.count("Non-ASD"),
        "sa_mean": float(sa.mean()), "sa_sd": float(sa.std(ddof=1)),
        "sa_median": float(np.median(sa)), "sa_q1": float(np.percentile(sa, 25)),
        "sa_q3": float(np.percentile(sa, 75)), "sa_min": float(sa.min()), "sa_max": float(sa.max()),
    }
    # 性別の人数は，設定ファイルの sample.sex_boys／sex_girls があればそれを正とする
    # （得点の表の性別の列と一致しないことが分かっているときに使う．出どころは sample.sex_source に書く）．
    if "sex_boys" in C.SAMPLE and "sex_girls" in C.SAMPLE:
        num["sample"]["sex_m"], num["sample"]["sex_f"] = int(C.SAMPLE["sex_boys"]), int(C.SAMPLE["sex_girls"])
        num["sample"]["sex_unknown"] = len(lab) - num["sample"]["sex_m"] - num["sample"]["sex_f"]
        num["sample"]["sex_source"] = str(C.SAMPLE.get("sex_source", "config.yaml: sample"))

    # ---- 課題長 ----
    # 中断・再開した課題は複数行あるので合計する（Methods の定義：区間の合計）
    dur: dict = {}
    for r in read("task_durations.csv"):
        k = (r["participant_id"], int(r["task_id"]))
        dur[k] = dur.get(k, 0.0) + float(r["duration_sec"])
    num["task_duration_median_min"] = {
        str(t): float(np.median([v for (p, tt), v in dur.items() if tt == t]) / 60.0)
        for t in TASKS}
    all_tasks = sorted({tt for (_, tt) in dur})
    num["task_duration_median_min_all"] = {
        str(t): float(np.median([v for (p, tt), v in dur.items() if tt == t]) / 60.0)
        for t in all_tasks}

    # ---- 各課題・各特徴で値が得られた人数（4課題を選んだ理由の裏づけ） ----
    cov: dict = {}
    for r in read(f"{DISTRIBUTION_DIR}/値_長形式.csv"):
        cov.setdefault((int(r["task"]), r["feature"]), set()).add(r["participant_id"])
    num["coverage"] = {"%d|%s" % k: len(v) for k, v in sorted(cov.items())}
    # 課題ごとに，3特徴すべての値が揃っている人数（積集合）
    per_task = {}
    for t in all_tasks:
        s = [v for (tt, f), v in cov.items() if tt == t and f in FEATNAME]
        per_task[t] = len(set.intersection(*s))
    sel = [per_task[t] for t in TASKS]
    non = [per_task[t] for t in all_tasks if t not in TASKS]
    num["coverage_per_task"] = {str(t): n for t, n in per_task.items()}
    num["coverage_summary"] = {"selected_min": min(sel), "selected_max": max(sel),
                               "other_min": min(non), "other_max": max(non)}

    # ---- 抽出品質（子の姿勢が取れたサンプルの割合） ----
    q = {}
    for r in read("quality_task.csv"):
        v = r["ges_child_pose_frame_frac"]
        if v not in ("", None):
            q.setdefault(int(r["task_id"]), []).append(float(v))
    num["pose_frame_frac_median"] = {str(t): float(np.median(q[t])) for t in TASKS if t in q}

    # ---- 主要4セル ----
    pts = read(f"{PRIMARY_DIR}/points.csv")
    cells = read(f"{PRIMARY_DIR}/cells.csv")
    by = {}
    for r in pts:
        by.setdefault((int(JA2ID[r["task_ja"]]), r["feature"]), []).append(r)
    primary = []
    for c in cells:
        t, f = int(c["task"]), c["feature"]
        rs = by[(t, f)]
        x = np.array([float(r["x"]) for r in rs]); y = np.array([float(r["y"]) for r in rs])
        pid = [r["participant_id"] for r in rs]
        a = np.array([float(lab[p]["age_days"]) if lab[p]["age_days"] else np.nan for p in pid])
        d = np.array([dur.get((p, t), np.nan) for p in pid])
        ok_a, ok_d = ~np.isnan(a), ~np.isnan(d)
        ok_b = ok_a & ok_d
        primary.append({
            "task": t, "task_en": TASKS[t], "feature": f, "feature_en": FEATNAME[f],
            "sign": SIGN[(t, f)], "n": int(c["n"]), "rho": float(c["rho"]),
            "ci_lo": float(c["ci_lo"]), "ci_hi": float(c["ci_hi"]),
            "p_one": float(c["p_one_sided"]), "q": float(c["q_fdr"]),
            "lopo_frac": float(c["lopo_sign_matches_prereg_frac"]),
            "n_age": int(ok_a.sum()), "rho_age": partial_spearman(x[ok_a], y[ok_a], a[ok_a]),
            "n_dur": int(ok_d.sum()), "rho_dur": partial_spearman(x[ok_d], y[ok_d], d[ok_d]),
            "rho_both": partial_spearman(x[ok_b], y[ok_b], a[ok_b], d[ok_b]),
        })
    primary.sort(key=lambda r: ([3, 6, 7, 4].index(r["task"]), r["feature"]))
    num["primary"] = primary

    # ---- 対照12セル ----
    ctrl = []
    for c in read(f"{CONTROL_DIR}/cells.csv"):
        ctrl.append({"task": int(c["task"]), "task_en": TASKS[int(c["task"])],
                     "feature": c["feature"], "feature_en": FEATNAME[c["feature"]],
                     "matched": c["matched"].lower() == "true", "n": int(c["n"]),
                     "rho": float(c["rho"]), "abs_rho": float(c["abs_rho"]),
                     "p_two": float(c["p_two_sided"]), "ci_lo": float(c["ci_lo"]),
                     "ci_hi": float(c["ci_hi"]), "null_ok": c["null_ok"].lower() == "true"})
    num["control"] = ctrl
    m = [c["abs_rho"] for c in ctrl if c["matched"]]
    u = [c["abs_rho"] for c in ctrl if not c["matched"]]
    num["control_summary"] = {
        "matched_mean": float(np.mean(m)), "matched_min": float(min(m)), "matched_max": float(max(m)),
        "mismatched_mean": float(np.mean(u)), "mismatched_min": float(min(u)), "mismatched_max": float(max(u)),
        "ratio": float(np.mean(m) / np.mean(u)),
        "mismatched_p05": sum(1 for c in ctrl if not c["matched"] and c["p_two"] < 0.05),
        "mismatched_nullok": sum(1 for c in ctrl if not c["matched"] and c["null_ok"]),
        "n_mismatched": len(u)}

    # ---- 課題間の一貫性 ----
    num["similarity"] = [{"feature": r["feature"], "feature_en": FEATNAME.get(r["feature"], r["feature"]),
                          "mean_rho": float(r["mean_pairwise_rho"]), "min_rho": float(r["min_pairwise_rho"]),
                          "max_rho": float(r["max_pairwise_rho"]), "icc": float(r["icc31_ranks"]),
                          "n_complete": int(r["n_complete_all_tasks"])}
                         for r in read(f"{SIMILARITY_DIR}/summary.csv")
                         if r["feature"] in FEATNAME]
    lv0 = read(f"{SIMILARITY_DIR}/levels.csv")
    num["levels"] = [{"feature": r["feature"], "feature_en": FEATNAME.get(r["feature"], r["feature"]),
                      "task": int(r["task"]), "task_en": TASKS.get(int(r["task"]), r["task"]),
                      "n": int(r["n"]), "median": float(r["median"]),
                      "q25": float(r["q25"]), "q75": float(r["q75"]),
                      "rho_dur": float(r["rho_with_duration"])}
                     for r in lv0 if int(r["task"]) in TASKS and r["feature"] in FEATNAME]
    lv = lv0
    num["length_coupling"] = {r["feature"] + "|" + r["task"]: float(r["rho_with_duration"])
                              for r in lv}

    # ---- ゼロ過多（体を引く） ----
    zero = {}
    for c in read(f"{CONTROL_DIR}/points.csv"):
        if c["feature"] == "ges_child_leaning_away_per_min":
            zero.setdefault(JA2ID[c["task_ja"]], []).append((float(c["x"]), float(c["y"])))
    z = {}
    for t, v in zero.items():
        xs = [a for a, b in v]; n0 = sum(1 for a in xs if a == 0)
        z[str(t)] = {"n": len(v), "n_zero": n0, "frac_zero": n0 / len(v)}
    v4 = zero[4]
    g0 = [b for a, b in v4 if a == 0]; g1 = [b for a, b in v4 if a > 0]
    z["4"].update({"sa_median_zero": float(np.median(g0)), "sa_median_nonzero": float(np.median(g1)),
                   "mwu_p": float(mannwhitneyu(g0, g1, alternative="two-sided")[1]),
                   "rho_nonzero": float(spearmanr([a for a, b in v4 if a > 0], g1)[0]),
                   "n_nonzero": len(g1)})
    num["leaning_zero"] = z

    # ---- 課題どうしの相関の差（対応のあるブートストラップ＋BH） ----
    # 同じ特徴を2課題で測り、SA との相関の差を、両方の値を持つ参加者だけで推定する。
    # 事前に向きを決めていないので記述であり、凍結した5セルの族には入れない。
    ctrl_points = read(f"{CONTROL_DIR}/points.csv")

    def paired_diff(feature, t1, t2, nboot=20000, seed=0):
        vals: dict = {}
        sa_by = {}
        for r in ctrl_points:
            if r["feature"] != feature:
                continue
            vals.setdefault(r["participant_id"], {})[JA2ID[r["task_ja"]]] = float(r["x"])
            sa_by[r["participant_id"]] = float(r["y"])
        pids = [q for q in vals if t1 in vals[q] and t2 in vals[q]]
        x1 = np.array([vals[q][t1] for q in pids]); x2 = np.array([vals[q][t2] for q in pids])
        y = np.array([sa_by[q] for q in pids])
        r1, r2 = spearmanr(x1, y)[0], spearmanr(x2, y)[0]
        rng = np.random.default_rng(seed); d = []
        for _ in range(nboot):
            i = rng.integers(0, len(pids), len(pids))
            if len(set(y[i])) < 3:
                continue
            d.append(spearmanr(x1[i], y[i])[0] - spearmanr(x2[i], y[i])[0])
        d = np.array(d)
        pv = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / (len(d) + 1))
        return {"feature": feature, "feature_en": FEATNAME[feature],
                "task_a": t1, "task_b": t2, "n": len(pids), "rho_a": float(r1),
                "rho_b": float(r2), "diff": float(r1 - r2),
                "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)),
                "p_two": float(pv)}

    def bh(rows):
        order = sorted(range(len(rows)), key=lambda i: rows[i]["p_two"])
        prev = 1.0
        for rank, i in enumerate(reversed(order), start=1):
            k = len(rows) - rank + 1
            prev = min(prev, rows[i]["p_two"] * len(rows) / k)
            rows[i]["q"] = float(prev)
        return rows

    diffs = []
    for feat in CROSS_TASK_FEATURES:
        diffs += bh([paired_diff(feat, a, b) for a, b in DIFF_PAIRS.get(feat, DEFAULT_DIFF_PAIRS)])
    num["task_diffs"] = diffs

    C.NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    C.NUMBERS.write_text(json.dumps(num, ensure_ascii=False, indent=1))
    print("参加者", num["sample"]["n"], "／年齢", "%.2f±%.2f" % (num["sample"]["age_mean"], num["sample"]["age_sd"]))
    for r in num["primary"]:
        print("%-32s n=%2d rho=%+.3f (age %+.3f, dur %+.3f, both %+.3f) q=%.4f"
              % (r["task_en"][:32], r["n"], r["rho"], r["rho_age"], r["rho_dur"], r["rho_both"], r["q"]))
    print("対照: 合致 %.3f 対 非合致 %.3f（%.1f倍）" % (num["control_summary"]["matched_mean"],
          num["control_summary"]["mismatched_mean"], num["control_summary"]["ratio"]))
    print("姿勢が取れた割合の中央値:", {k: round(v, 3) for k, v in num["pose_frame_frac_median"].items()})
    print("課題長の中央値(分):", {k: round(v, 1) for k, v in num["task_duration_median_min"].items()})


if __name__ == "__main__":
    main()
