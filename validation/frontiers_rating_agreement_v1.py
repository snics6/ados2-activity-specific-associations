"""Agreement between the rater's answers and the machine for the two validity items (PLAN_v1 section 9 (c), PLAN_v2 section 7).

Items were cut by make_validity_items.py and rated in annotate_validity.html WITHOUT the machine's values: the manifest
(gen3/manifest/validity_items_v1.tsv) holds the machine's tilt flag and angle, and the head-turn z/degrees live in the
paper's feature table. Neither must be shown to a rater before rating; this script is run only after the rating export
(gen3/manifest/validity_annotation_<code>.tsv, written by the page's "TSV を保存") exists.

Head turn (one 10-s clip per child, task 3): answer none < small < large (ordinal; '?' excluded) against the machine's
ges_child_head_turn_z (primary) and ges_child_head_turn_deg: Spearman rho and Kendall tau-b, AUC of z for large vs none
and for large vs (none + small), the median z per answer, answer counts. Trunk tilt (frames from task 4): answer 1/0
('?' excluded) against the machine's flag |angle| > 20 deg: precision, recall, specificity, F1, Cohen's kappa; the
fraction rated tilted by machine-angle bin (<10, 10-20, 20-30, >30 deg); per-child counts. Two raters: kappa (tilt) and
weighted kappa / Spearman (head) between them on common items, and machine-vs-consensus metrics on items where they agree.
Intervals: 95 % percentile bootstrap over items (10,000). Rating speed: median seconds between consecutive answers.

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/frontiers_rating_agreement_v1.py --annotator A1 [--annotator A2]
  gen3/venv/bin/python gen3/scripts/frontiers_rating_agreement_v1.py --smoke      # synthetic answers, rating_smoke/
Outputs: gen3/frontiers/work/gen3_v1/rating/agreement_<code>.{md,json,tsv}  (smoke: .../rating_smoke/)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
from gen3_common import provenance  # noqa: E402
from gen3_paths import ANALYSIS_DIR, GEN3_ROOT, MANIFEST_DIR  # noqa: E402

VERSION = "rating_agreement_v1"
MANIFEST = MANIFEST_DIR / "validity_items_v1.tsv"
WINDOWS_CSV = ANALYSIS_DIR / "features" / "windows" / "features_task.csv"
OUT_REAL = ANALYSIS_DIR / "rating"
OUT_SMOKE = ANALYSIS_DIR / "rating_smoke"
HEAD_ORDER = {"none": 0, "small": 1, "large": 2}
TILT_BINS = [(-np.inf, 10.0, "<10"), (10.0, 20.0, "10-20"), (20.0, 30.0, "20-30"), (30.0, np.inf, ">30")]
NBOOT = 10000
LEAN_DEG = 20.0


# ------------------------------------------------------------------ inputs
def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def machine_head(csv_path: Path) -> dict[str, dict[str, float]]:
    out = {}
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["task_id"]) != 3:
                continue
            out[r["participant_id"]] = {k: (float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan)
                                        for k in ("ges_child_head_turn_z", "ges_child_head_turn_deg")}
    return out


def load_items(manifest: Path, windows_csv: Path) -> dict[str, dict]:
    head = machine_head(windows_csv)
    items = {}
    for r in read_tsv(manifest):
        it = {"item_id": r["item_id"], "kind": r["kind"], "participant_id": r["participant_id"],
              "session_time": float(r["session_time"])}
        if r["kind"] == "head_turn":
            m = head.get(r["participant_id"], {})
            it["machine_z"] = m.get("ges_child_head_turn_z", np.nan)
            it["machine_deg"] = m.get("ges_child_head_turn_deg", np.nan)
        else:
            it["machine_flag"] = int(r["machine_flag"])
            it["machine_angle"] = float(r["machine_value"])
        items[r["item_id"]] = it
    return items


def load_answers(path: Path) -> dict[str, dict]:
    out = {}
    for r in read_tsv(path):
        if r.get("answer", "") == "":
            continue
        out[r["item_id"]] = {"answer": r["answer"], "annotator": r.get("annotator", ""), "answered_at": r.get("answered_at", "")}
    return out


# ------------------------------------------------------------------ statistics
def boot_ci(stat, n: int, nboot: int = NBOOT, seed: int = 1) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(nboot)], float)
    vals = vals[np.isfinite(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) else [np.nan, np.nan]


def auc(scores: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC: P(score_pos > score_neg) + 0.5 P(equal)."""
    s_pos, s_neg = scores[pos], scores[~pos]
    if len(s_pos) == 0 or len(s_neg) == 0:
        return np.nan
    gt = (s_pos[:, None] > s_neg[None, :]).mean()
    eq = (s_pos[:, None] == s_neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def binary_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(pred & truth)); fp = int(np.sum(pred & ~truth)); fn = int(np.sum(~pred & truth)); tn = int(np.sum(~pred & ~truth))
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    po = (tp + tn) / n if n else np.nan
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2 if n else np.nan
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "specificity": spec, "f1": f1,
            "accuracy": po, "kappa": kappa}


def kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    return binary_metrics(a.astype(bool), b.astype(bool))["kappa"]


def weighted_kappa(a: np.ndarray, b: np.ndarray, k: int = 3) -> float:
    """Quadratically weighted kappa for ordinal codes 0..k-1."""
    n = len(a)
    if n == 0:
        return np.nan
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / n
    denom = (W * E).sum()
    return float(1 - (W * O).sum() / denom) if denom > 0 else np.nan


def rating_speed(answers: dict[str, dict]) -> dict:
    ts = []
    for a in answers.values():
        try:
            ts.append(datetime.fromisoformat(a["answered_at"].replace("Z", "+00:00")))
        except (ValueError, KeyError, AttributeError):
            continue
    if len(ts) < 2:
        return {"n_timestamps": len(ts)}
    ts.sort()
    gaps = np.array([(b - a).total_seconds() for a, b in zip(ts, ts[1:])])
    gaps = gaps[gaps < 600]          # breaks longer than 10 min are not rating time
    return {"n_timestamps": len(ts), "median_s_per_item": float(np.median(gaps)) if len(gaps) else np.nan,
            "total_min_excluding_breaks": float(gaps.sum() / 60) if len(gaps) else np.nan}


# ------------------------------------------------------------------ analyses
def head_turn_analysis(items: dict, answers: dict, nboot: int) -> dict:
    rows = [(it, answers[i]["answer"]) for i, it in items.items() if it["kind"] == "head_turn" and i in answers]
    n_q = sum(1 for _, a in rows if a == "?")
    rows = [(it, a) for it, a in rows if a in HEAD_ORDER]
    res = {"n_rated": len(rows) + n_q, "n_unsure": n_q, "n_used": len(rows),
           "answer_counts": {k: sum(1 for _, a in rows if a == k) for k in HEAD_ORDER}}
    if len(rows) < 5:
        return res
    ans = np.array([HEAD_ORDER[a] for _, a in rows])
    for key, label in (("machine_z", "z"), ("machine_deg", "deg")):
        v = np.array([it[key] for it, _ in rows], float)
        ok = np.isfinite(v)
        a_ok, v_ok = ans[ok], v[ok]
        n = int(ok.sum())
        entry = {"n": n, "spearman": spearman(a_ok, v_ok), "spearman_ci": boot_ci(lambda ix: spearman(a_ok[ix], v_ok[ix]), n, nboot),
                 "kendall_tau_b": float(kendalltau(a_ok, v_ok)[0]) if n >= 4 else np.nan,
                 "median_by_answer": {k: (float(np.median(v_ok[a_ok == c])) if np.any(a_ok == c) else np.nan) for k, c in HEAD_ORDER.items()}}
        for name, pos_set, neg_set in (("auc_large_vs_none", {2}, {0}), ("auc_large_vs_none_small", {2}, {0, 1}),
                                       ("auc_turned_vs_none", {1, 2}, {0})):
            sel = np.isin(a_ok, list(pos_set | neg_set))
            s, p = v_ok[sel], np.isin(a_ok[sel], list(pos_set))
            m = int(sel.sum())
            entry[name] = {"n_pos": int(p.sum()), "n_neg": int((~p).sum()), "auc": auc(s, p),
                           "ci": boot_ci(lambda ix: auc(s[ix], p[ix]), m, nboot) if m >= 4 else [np.nan, np.nan]}
        # binary reading (added 2026-10-26 after the rater reported judging only whether the head turned, not how much):
        # turned = small or large, against none; the machine's natural rule for z is z > 0 (a swing larger than the
        # child's own median reference swing); for degrees the rule is the median of the rated clips
        turned = a_ok >= 1
        entry["binary_turned_vs_none"] = {"n_turned": int(turned.sum()), "n_none": int((~turned).sum()),
                                          "median_turned": float(np.median(v_ok[turned])) if turned.any() else np.nan,
                                          "median_none": float(np.median(v_ok[~turned])) if (~turned).any() else np.nan,
                                          "rank_biserial": float(2 * auc(v_ok, turned) - 1) if turned.any() and (~turned).any() else np.nan}
        if label == "z":
            rule = v_ok > 0
            entry["binary_turned_vs_none"]["rule"] = "z > 0"
        else:
            thr = float(np.median(v_ok))
            rule = v_ok > thr
            entry["binary_turned_vs_none"]["rule"] = f"deg > median ({thr:.1f})"
        bm = binary_metrics(rule, turned)
        entry["binary_turned_vs_none"]["machine_rule_vs_rater"] = bm
        entry["binary_turned_vs_none"]["kappa_ci"] = boot_ci(lambda ix: kappa_binary(rule[ix], turned[ix]), n, nboot)
        res[label] = entry
    return res


def tilt_analysis(items: dict, answers: dict, nboot: int) -> dict:
    rows = [(it, answers[i]["answer"]) for i, it in items.items() if it["kind"] == "trunk_tilt" and i in answers]
    n_q = sum(1 for _, a in rows if a == "?")
    rows = [(it, a) for it, a in rows if a in ("0", "1")]
    res = {"n_rated": len(rows) + n_q, "n_unsure": n_q, "n_used": len(rows)}
    if len(rows) < 5:
        return res
    truth = np.array([a == "1" for _, a in rows])
    pred = np.array([it["machine_flag"] == 1 for it, _ in rows])
    ang = np.array([it["machine_angle"] for it, _ in rows], float)
    n = len(rows)
    m = binary_metrics(pred, truth)
    res["machine_vs_rater"] = {**m, "n_rated_tilted": int(truth.sum()), "n_machine_flag": int(pred.sum())}
    for key in ("precision", "recall", "specificity", "f1", "kappa"):
        res["machine_vs_rater"][f"{key}_ci"] = boot_ci(lambda ix, key=key: binary_metrics(pred[ix], truth[ix])[key], n, nboot)
    res["by_machine_angle"] = {}
    for lo, hi, label in TILT_BINS:
        sel = (ang >= lo) & (ang < hi)
        res["by_machine_angle"][label] = {"n": int(sel.sum()), "frac_rated_tilted": float(truth[sel].mean()) if sel.any() else np.nan}
    per_child: dict[str, dict] = {}
    for it, a in rows:
        d = per_child.setdefault(it["participant_id"], {"n": 0, "rated_tilted": 0, "machine_flag": 0, "agree": 0})
        d["n"] += 1; d["rated_tilted"] += int(a == "1"); d["machine_flag"] += int(it["machine_flag"]); d["agree"] += int((a == "1") == (it["machine_flag"] == 1))
    res["per_child"] = per_child
    res["angle_median_rated_tilted"] = float(np.median(ang[truth])) if truth.any() else np.nan
    res["angle_median_rated_not"] = float(np.median(ang[~truth])) if (~truth).any() else np.nan
    return res


def two_rater_analysis(items: dict, ans_a: dict, ans_b: dict, nboot: int) -> dict:
    res = {}
    common_t = [i for i, it in items.items() if it["kind"] == "trunk_tilt" and i in ans_a and i in ans_b
                and ans_a[i]["answer"] in ("0", "1") and ans_b[i]["answer"] in ("0", "1")]
    if len(common_t) >= 5:
        a = np.array([ans_a[i]["answer"] == "1" for i in common_t]); b = np.array([ans_b[i]["answer"] == "1" for i in common_t])
        n = len(common_t)
        res["tilt_inter_rater"] = {"n": n, "kappa": kappa_binary(a, b), "kappa_ci": boot_ci(lambda ix: kappa_binary(a[ix], b[ix]), n, nboot),
                                   "agreement": float(np.mean(a == b))}
        agree = [i for i, x, y in zip(common_t, a, b) if x == y]
        if len(agree) >= 5:
            truth = np.array([ans_a[i]["answer"] == "1" for i in agree]); pred = np.array([items[i]["machine_flag"] == 1 for i in agree])
            res["tilt_machine_vs_consensus"] = {"n": len(agree), **binary_metrics(pred, truth)}
    common_h = [i for i, it in items.items() if it["kind"] == "head_turn" and i in ans_a and i in ans_b
                and ans_a[i]["answer"] in HEAD_ORDER and ans_b[i]["answer"] in HEAD_ORDER]
    if len(common_h) >= 5:
        a = np.array([HEAD_ORDER[ans_a[i]["answer"]] for i in common_h]); b = np.array([HEAD_ORDER[ans_b[i]["answer"]] for i in common_h])
        n = len(common_h)
        res["head_inter_rater"] = {"n": n, "weighted_kappa": weighted_kappa(a, b), "spearman": spearman(a, b),
                                   "weighted_kappa_ci": boot_ci(lambda ix: weighted_kappa(a[ix], b[ix]), n, nboot), "exact_agreement": float(np.mean(a == b))}
        agree = [i for i, x, y in zip(common_h, a, b) if x == y]
        if len(agree) >= 5:
            cons = {i: {"answer": ans_a[i]["answer"], "annotator": "consensus", "answered_at": ""} for i in agree}
            res["head_machine_vs_consensus"] = head_turn_analysis(items, cons, nboot)
    return res


# ------------------------------------------------------------------ report
def fmt(x) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}"


def ci(d: dict, key: str) -> str:
    return f"{fmt(d.get(key))} [{fmt(d.get(key + '_ci', [np.nan, np.nan])[0])}, {fmt(d.get(key + '_ci', [np.nan, np.nan])[1])}]"


def write_md(res: dict, path: Path, codes: list[str], smoke: bool) -> None:
    L = [f"# 人手の評定と機械の一致（頭の振れ・上体の傾き）{'（試運転：合成した答え）' if smoke else ''}", "",
         f"- 作成 {res['provenance']['created_at']}。評定者 {', '.join(codes)}。スクリプト `gen3/scripts/frontiers_rating_agreement_v1.py`",
         "- 機械の値は評定の前に評定者に見せていない（台帳と特徴表にだけある）。区間は項目の復元抽出 10,000 回の百分位", ""]
    for code in codes:
        r = res["raters"][code]
        h, t = r["head_turn"], r["trunk_tilt"]
        L += [f"## 評定者 {code}", "",
              f"- 頭の振れ：評定 {h['n_rated']} 本（分からない {h['n_unsure']}、使用 {h['n_used']}）。答えの数：動かない {h['answer_counts'].get('none', 0)}、小さく {h['answer_counts'].get('small', 0)}、大きく {h['answer_counts'].get('large', 0)}"]
        if "z" in h:
            for key, label in (("z", "機械の z"), ("deg", "機械の振れ（度）")):
                e = h[key]
                L.append(f"  - {label}（n {e['n']}）：Spearman {ci(e, 'spearman')}、Kendall τ_b {fmt(e['kendall_tau_b'])}。"
                         f"答えごとの中央値：動かない {fmt(e['median_by_answer']['none'])}、小さく {fmt(e['median_by_answer']['small'])}、大きく {fmt(e['median_by_answer']['large'])}。"
                         f"AUC 大きく対動かない {fmt(e['auc_large_vs_none']['auc'])} [{fmt(e['auc_large_vs_none']['ci'][0])}, {fmt(e['auc_large_vs_none']['ci'][1])}]（{e['auc_large_vs_none']['n_pos']} 対 {e['auc_large_vs_none']['n_neg']}）、"
                         f"大きく対それ以外 {fmt(e['auc_large_vs_none_small']['auc'])} [{fmt(e['auc_large_vs_none_small']['ci'][0])}, {fmt(e['auc_large_vs_none_small']['ci'][1])}]")
                if "auc_turned_vs_none" in e:
                    b = e["binary_turned_vs_none"]; m = b["machine_rule_vs_rater"]
                    L.append(f"  - {label}、2 値（振り向いた＝小さく＋大きく 対 動かない。{b['n_turned']} 対 {b['n_none']}）："
                             f"AUC {fmt(e['auc_turned_vs_none']['auc'])} [{fmt(e['auc_turned_vs_none']['ci'][0])}, {fmt(e['auc_turned_vs_none']['ci'][1])}]、"
                             f"中央値 振り向いた {fmt(b['median_turned'])} 対 動かない {fmt(b['median_none'])}、順位双列相関 {fmt(b['rank_biserial'])}。"
                             f"機械の規則 {b['rule']} 対 評定者：適合率 {fmt(m['precision'])}、再現率 {fmt(m['recall'])}、特異度 {fmt(m['specificity'])}、"
                             f"κ {fmt(m['kappa'])} [{fmt(b['kappa_ci'][0])}, {fmt(b['kappa_ci'][1])}]（TP {m['tp']}、FP {m['fp']}、FN {m['fn']}、TN {m['tn']}）")
        L.append(f"- 上体の傾き：評定 {t['n_rated']} 枚（分からない {t['n_unsure']}、使用 {t['n_used']}）")
        if "machine_vs_rater" in t:
            m = t["machine_vs_rater"]
            L += [f"  - 評定者が傾きとした {m['n_rated_tilted']} 枚、機械が傾きとした {m['n_machine_flag']} 枚。TP {m['tp']}、FP {m['fp']}、FN {m['fn']}、TN {m['tn']}",
                  f"  - 適合率 {ci(m, 'precision')}、再現率 {ci(m, 'recall')}、特異度 {ci(m, 'specificity')}、F1 {ci(m, 'f1')}、κ {ci(m, 'kappa')}",
                  f"  - 機械の角度の中央値：評定者が傾きとした枚 {fmt(t['angle_median_rated_tilted'])}°、していない枚 {fmt(t['angle_median_rated_not'])}°", "",
                  "| 機械の角度 | 枚数 | 評定者が傾きとした割合 |", "|---|---|---|"]
            for label, b in t["by_machine_angle"].items():
                L.append(f"| {label} | {b['n']} | {fmt(b['frac_rated_tilted'])} |")
        sp = r.get("rating_speed", {})
        if sp.get("median_s_per_item") is not None:
            L.append(f"- 評定の速さ：1 項目あたりの中央値 {fmt(sp.get('median_s_per_item'))} s、休みを除いた合計 {fmt(sp.get('total_min_excluding_breaks'))} 分")
        L.append("")
    if "two_raters" in res:
        tr = res["two_raters"]
        L += ["## 評定者間", ""]
        if "tilt_inter_rater" in tr:
            e = tr["tilt_inter_rater"]
            L.append(f"- 上体の傾き（共通 {e['n']} 枚）：κ {ci(e, 'kappa')}、一致 {fmt(e['agreement'])}")
        if "tilt_machine_vs_consensus" in tr:
            e = tr["tilt_machine_vs_consensus"]
            L.append(f"- 2 人が一致した {e['n']} 枚に対する機械：適合率 {fmt(e['precision'])}、再現率 {fmt(e['recall'])}、F1 {fmt(e['f1'])}、κ {fmt(e['kappa'])}")
        if "head_inter_rater" in tr:
            e = tr["head_inter_rater"]
            L.append(f"- 頭の振れ（共通 {e['n']} 本）：重み付き κ {ci(e, 'weighted_kappa')}、Spearman {fmt(e['spearman'])}、完全一致 {fmt(e['exact_agreement'])}")
        if "head_machine_vs_consensus" in tr and "z" in tr["head_machine_vs_consensus"]:
            e = tr["head_machine_vs_consensus"]["z"]
            L.append(f"- 2 人が一致した {e['n']} 本に対する機械の z：Spearman {ci(e, 'spearman')}、AUC 大きく対動かない {fmt(e['auc_large_vs_none']['auc'])}")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_tsv(items: dict, answers_by: dict[str, dict], path: Path) -> None:
    codes = list(answers_by)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["item_id", "kind", "participant_id", "machine_z", "machine_deg", "machine_flag", "machine_angle", *[f"answer_{c}" for c in codes]])
        for i, it in sorted(items.items()):
            w.writerow([i, it["kind"], it["participant_id"],
                        f"{it['machine_z']:.3f}" if it["kind"] == "head_turn" and np.isfinite(it["machine_z"]) else "",
                        f"{it['machine_deg']:.2f}" if it["kind"] == "head_turn" and np.isfinite(it["machine_deg"]) else "",
                        it.get("machine_flag", ""), f"{it['machine_angle']:.2f}" if it["kind"] == "trunk_tilt" else "",
                        *[answers_by[c].get(i, {}).get("answer", "") for c in codes]])


# ------------------------------------------------------------------ smoke
def synthetic_answers(items: dict, code: str, seed: int, out_dir: Path) -> Path:
    """Random answers correlated with the machine's value (for checking the pipeline only; never written to gen3/manifest)."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = datetime.now().astimezone()
    for k, (i, it) in enumerate(sorted(items.items())):
        if rng.random() < 0.04:
            ans = "?"
        elif it["kind"] == "head_turn":
            z = it["machine_z"] if np.isfinite(it["machine_z"]) else 0.0
            s = z + rng.normal(scale=1.0)
            ans = "none" if s < -0.3 else ("small" if s < 0.8 else "large")
        else:
            p = 1 / (1 + np.exp(-(it["machine_angle"] - LEAN_DEG) / 5.0))
            ans = "1" if rng.random() < p else "0"
        rows.append([i, it["kind"], ans, code, (t0.replace(microsecond=0)).isoformat()])
        t0 = t0.__class__.fromtimestamp(t0.timestamp() + float(rng.uniform(3, 12)), tz=t0.tzinfo)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"validity_annotation_{code}.tsv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["item_id", "kind", "answer", "annotator", "answered_at"])
        w.writerows(rows)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotator", action="append", default=[], help="rater code(s); the export is gen3/manifest/validity_annotation_<code>.tsv")
    ap.add_argument("--smoke", action="store_true", help="synthetic answers for two raters, outputs under rating_smoke/")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--windows-csv", type=Path, default=WINDOWS_CSV)
    ap.add_argument("--nboot", type=int, default=NBOOT)
    a = ap.parse_args()
    items = load_items(a.manifest, a.windows_csv)
    if a.smoke:
        out_dir = OUT_SMOKE
        codes = ["S1", "S2"]
        paths = {c: synthetic_answers(items, c, seed=k + 1, out_dir=out_dir / "synthetic") for k, c in enumerate(codes)}
        nboot = min(a.nboot, 2000)
    else:
        if not a.annotator:
            raise SystemExit("give --annotator CODE (or --smoke)")
        out_dir = OUT_REAL
        codes = a.annotator
        paths = {c: MANIFEST_DIR / f"validity_annotation_{c}.tsv" for c in codes}
        nboot = a.nboot
    answers_by = {c: load_answers(p) for c, p in paths.items()}
    res = {"version": VERSION, "smoke": a.smoke, "n_items": len(items), "raters": {}}
    for c in codes:
        unknown = [i for i in answers_by[c] if i not in items]
        res["raters"][c] = {"n_answers": len(answers_by[c]), "answers_not_in_manifest": unknown,
                            "head_turn": head_turn_analysis(items, answers_by[c], nboot), "trunk_tilt": tilt_analysis(items, answers_by[c], nboot),
                            "rating_speed": rating_speed(answers_by[c])}
    if len(codes) == 2:
        res["two_raters"] = two_rater_analysis(items, answers_by[codes[0]], answers_by[codes[1]], nboot)
    res["provenance"] = provenance([a.manifest, a.windows_csv, *paths.values()], params={"version": VERSION, "nboot": nboot, "lean_deg": LEAN_DEG,
                                                                                         "tilt_bins": [b[2] for b in TILT_BINS], "annotators": codes})
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"agreement_{'_'.join(codes)}"
    stem.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    write_md(res, stem.with_suffix(".md"), codes, a.smoke)
    write_tsv(items, answers_by, stem.with_suffix(".tsv"))
    print(stem.with_suffix(".md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
