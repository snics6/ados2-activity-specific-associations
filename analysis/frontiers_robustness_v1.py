"""Robustness analyses on the 59 children (PLAN_v2 section 13.9, items 2-7), computed once.

  2  within-ASD  the five pairs (Spearman, bootstrap CI), the specificity statistic delta-bar (RQ3, 10,000 within-child
                 activity-label permutations) and H1 (activity-wise ridge, nested CV, 1,000 label permutations) recomputed
                 on the children whose ADOS-2 classification is Autism or Autism-spectrum (41 of 59). Reading rule fixed in
                 PLAN_v2 13.9: both delta-bar and H1 at p < 0.05 -> "not driven by the diagnostic contrast".
  3  power       for H1-H3 (map/), H4 a/b (map_identity/) and RQ3 (extra/): from the saved permutation null under a shift
                 model, the critical value at the test's level, the power at the observed shift (obs - null mean), and the
                 smallest shift detectable with 80 % power (critical value - 20th percentile of the null). No data needed.
  4  RRB         discriminant target: the five pairs' Spearman with the RRB score beside SA, and the activity-wise map's
                 rho_cv for RRB (same folds, same features), with paired bootstrap differences. RRB ranges 0-6.
  5  map vs pairs  does the map carry information beyond the five pairs? Both models under the map's nested CV (excess
                 predictions, 7 child covariates): five pairs + covariates, covariates only, and the activity-wise map;
                 paired bootstrap of the differences. The v1 raw leave-one-out rho of the five pairs is reported beside.
  6  halves      H1 recomputed on the first and the second half of every activity's spans (mm features only).
  7  non-negative weights  the activity-wise predictions combined with non-negative least-squares weights instead of the
                 plain mean, fitted inside each outer training fold on inner out-of-fold predictions (nested; a missing
                 activity contributes 0). PLAN_v2 4.1 sensitivity analysis.

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/frontiers_robustness_v1.py --smoke                # dummy targets, 3 repeats, few perms
  gen3/venv/bin/python gen3/scripts/frontiers_robustness_v1.py --final [--workers 20] # SA/RRB, once
Outputs: gen3/frontiers/work/gen3_v1/robustness/{robustness.json, summary.md, within_asd/rq3_null.npy, within_asd_h1_null.npy}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
import frontiers_map_v2 as M  # noqa: E402  (sets one BLAS thread per process before numpy is imported)
import frontiers_extra_v1 as E  # noqa: E402
import frontiers_map_features_v1 as F  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

VERSION = "robustness_v1"
OUT = M.ANALYSIS_DIR / "robustness"
ASD_CLASSES = ("Autism", "Autism-spectrum")
LEVELS = {"h1": 0.05 / 3, "h2": 0.05 / 3, "h3": 0.05 / 3, "h4a": 0.05 / 4, "h4b": 0.05 / 4, "rq3": 0.05}
CHILD_COV = ("age", "sex", "E2", "E3", "noise", "sh_c", "sh_e")


def ci_of(stat, n: int, nboot: int, seed: int = 1) -> list[float]:
    return list(M.boot_ci(stat, n, nboot, seed))


def rho_ci(pred: np.ndarray, y: np.ndarray, nboot: int) -> dict:
    return {"rho": M.rho(pred, y), "ci": ci_of(lambda ix: M.rho(pred[ix], y[ix]), len(y), nboot)}


def paired_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, nboot: int) -> dict:
    """rho(a, y) - rho(b, y) with a paired bootstrap over children (both predictions fixed)."""
    return {"value": M.rho(a, y) - M.rho(b, y),
            "ci": ci_of(lambda ix: M.rho(a[ix], y[ix]) - M.rho(b[ix], y[ix]), len(y), nboot)}


def pooled_pred(D: dict, y: np.ndarray, blocks, repeats: int) -> tuple[np.ndarray, dict]:
    pred, per = M.pooled(D, y, blocks, repeats)
    return pred, {a: M.rho(per[a], y) for a in per}


def union_pred(D: dict, y: np.ndarray, blocks, repeats: int) -> np.ndarray:
    sp = D["spans"]["tasks_union"]
    out = np.full(len(y), np.nan)
    out[sp["idx"]] = M.cv_predict(M.design(D, "tasks_union", blocks), y[sp["idx"]], repeats)[1]
    return out


# ------------------------------------------------------------------ 2 within ASD
def item_within_asd(pids: list[str], frozen: dict, new: dict, lab: dict, y_all: np.ndarray, smoke: bool, repeats: int,
                    n_perm_rq3: int, n_perm_h1: int, nboot: int, workers: int, out: Path) -> dict:
    if smoke:
        keep = np.random.default_rng(5).choice(len(pids), 41, replace=False)
        keep.sort()
    else:
        keep = np.array([i for i, p in enumerate(pids) if lab[p]["classification"] in ASD_CLASSES])
    pids41 = [pids[i] for i in keep]
    y41 = y_all[keep]
    res = {"n": len(pids41), "classes": ASD_CLASSES, "pairs": {}, "pairs_full_sample": {}}
    for f, a, s in E.PAIRS:
        key = f"{f}@{E.TASK_JA[a]}"
        x41 = E.matrix(new, pids41, f, [a])[:, 0]
        x59 = E.matrix(new, pids, f, [a])[:, 0]
        res["pairs"][key] = {"sign": s, "n": int(np.isfinite(x41).sum()), **rho_ci(x41, y41, nboot)}
        res["pairs_full_sample"][key] = {"n": int(np.isfinite(x59).sum()), **rho_ci(x59, y_all, nboot)}
    sub = out / "within_asd"
    sub.mkdir(parents=True, exist_ok=True)
    res["rq3"] = E.analysis_rq3(new, pids41, y41, n_perm_rq3, sub)
    D41 = M.build(pids41, frozen, "dummy" if smoke else "sa")
    D41["y"] = y41
    pred, per = pooled_pred(D41, y41, M.BLOCKS, repeats)
    cov_pred, _ = pooled_pred(D41, y41, None, repeats)
    uni = union_pred(D41, y41, M.BLOCKS, repeats)
    res["h1"] = {"activity_wise": rho_ci(pred, y41, nboot), "per_activity": per, "covariates_only": rho_ci(cov_pred, y41, nboot),
                 "union": rho_ci(uni, y41, nboot), "activity_wise_minus_union": paired_diff(pred, uni, y41, nboot)}
    M.G = {**D41, "repeats": repeats}
    seeds = list(range(2_000_000, 2_000_000 + n_perm_h1))
    with Pool(workers) as pool:
        null = np.array(pool.map(M._h1_worker, seeds, chunksize=max(1, n_perm_h1 // (workers * 8))), float)
    null = null[np.isfinite(null)]
    obs = res["h1"]["activity_wise"]["rho"]
    res["h1"]["permutation"] = {"n_perm": int(len(null)), "p_one_sided": float((np.sum(null >= obs) + 1) / (len(null) + 1)),
                                "null_mean": float(null.mean()), "null_q95": float(np.percentile(null, 95))}
    np.save(out / "within_asd_h1_null.npy", null)
    d = res["rq3"]["4_activities__signed"]
    res["reading"] = ("not driven by the diagnostic contrast" if (d["p_one_sided"] < 0.05 and res["h1"]["permutation"]["p_one_sided"] < 0.05)
                      else "the association is carried in part by the contrast between diagnostic groups")
    return res


# ------------------------------------------------------------------ 3 power from the saved nulls
def item_power(smoke: bool) -> dict:
    base = M.ANALYSIS_DIR
    if smoke:
        return {"note": "smoke: nulls of the real runs are read only in --final"}
    src = {}
    for t in ("h1", "h2", "h3"):
        j = json.loads((base / "map" / f"{t}.json").read_text(encoding="utf-8"))
        src[t] = (np.load(base / "map" / f"{t}_null.npy"), j["statistic"], j["p_one_sided"])
    ident = json.loads((base / "map_identity" / "identity.json").read_text(encoding="utf-8"))
    src["h4a"] = (np.load(base / "map_identity" / "null_a.npy"), ident["observed"]["a"]["S4"], ident["a"]["p_one_sided"])
    src["h4b"] = (np.load(base / "map_identity" / "null_b.npy"), ident["observed"]["b"]["S4"], ident["b"]["p_one_sided"])
    ex = json.loads((base / "extra" / "extra_v1.json").read_text(encoding="utf-8"))
    src["rq3"] = (np.load(base / "extra" / "rq3_null.npy"), ex["rq3"]["4_activities__signed"]["delta_bar"],
                  ex["rq3"]["4_activities__signed"]["p_one_sided"])
    res = {}
    for t, (null, obs, p) in src.items():
        null = null[np.isfinite(null)]
        alpha = LEVELS[t]
        c = float(np.quantile(null, 1 - alpha))
        shift = float(obs - null.mean())
        res[t] = {"alpha": alpha, "n_perm": int(len(null)), "observed": float(obs), "p": float(p), "null_mean": float(null.mean()),
                  "null_sd": float(null.std()), "critical_value": c, "observed_shift": shift,
                  "power_at_observed_shift": float(np.mean(null >= c - shift)),
                  "mde_80pct_shift": float(c - np.quantile(null, 0.20)),
                  "mde_80pct_statistic": float(null.mean() + c - np.quantile(null, 0.20))}
    res["pairs_from_extra"] = ex["power"]
    return res


# ------------------------------------------------------------------ 4 RRB as the discriminant target
def item_rrb(pids: list[str], frozen: dict, new: dict, lab: dict, y_sa: np.ndarray, pred_sa: np.ndarray, smoke: bool,
             repeats: int, nboot: int) -> dict:
    y_rrb = np.random.default_rng(12).normal(size=len(pids)) if smoke else np.array([M._num(lab[p]["rrb"]) for p in pids])
    res = {"rrb_range": [float(np.nanmin(y_rrb)), float(np.nanmax(y_rrb))], "rrb_mean": float(np.nanmean(y_rrb)),
           "spearman_sa_rrb": M.rho(y_sa, y_rrb), "pairs": {}}
    for f, a, s in E.PAIRS:
        x = E.matrix(new, pids, f, [a])[:, 0]
        res["pairs"][f"{f}@{E.TASK_JA[a]}"] = {
            "sa": rho_ci(x, y_sa, nboot), "rrb": rho_ci(x, y_rrb, nboot),
            "abs_sa_minus_abs_rrb": {"value": abs(M.rho(x, y_sa)) - abs(M.rho(x, y_rrb)),
                                     "ci": ci_of(lambda ix: abs(M.rho(x[ix], y_sa[ix])) - abs(M.rho(x[ix], y_rrb[ix])), len(pids), nboot)}}
    D = M.build(pids, frozen, "dummy" if smoke else "rrb")
    D["y"] = y_rrb
    pred, per = pooled_pred(D, y_rrb, M.BLOCKS, repeats)
    uni = union_pred(D, y_rrb, M.BLOCKS, repeats)
    cov_pred, _ = pooled_pred(D, y_rrb, None, repeats)
    res["map"] = {"activity_wise_rrb": rho_ci(pred, y_rrb, nboot), "per_activity_rrb": per, "union_rrb": rho_ci(uni, y_rrb, nboot),
                  "covariates_only_rrb": rho_ci(cov_pred, y_rrb, nboot),
                  "activity_wise_sa": rho_ci(pred_sa, y_sa, nboot),
                  "sa_minus_rrb_paired": {"value": M.rho(pred_sa, y_sa) - M.rho(pred, y_rrb),
                                          "ci": ci_of(lambda ix: M.rho(pred_sa[ix], y_sa[ix]) - M.rho(pred[ix], y_rrb[ix]), len(pids), nboot)}}
    return res


# ------------------------------------------------------------------ 5 map vs the five pairs
def item_map_vs_pairs(pids: list[str], new: dict, y: np.ndarray, pred_map: np.ndarray, cov_pred_map: np.ndarray,
                      repeats: int, nboot: int) -> dict:
    cov = E.covariates(pids)
    X5 = np.column_stack([E.matrix(new, pids, f, [a])[:, 0] for f, a, _ in E.PAIRS])
    Xc = np.column_stack([cov[k] for k in CHILD_COV])
    p5c = M.cv_predict(np.hstack([X5, Xc]), y, repeats)[1]
    p5 = M.cv_predict(X5, y, repeats)[1]
    pc = M.cv_predict(Xc, y, repeats)[1]
    loo = E.loo_predict(X5, y)
    return {"five_pairs_plus_covariates": rho_ci(p5c, y, nboot), "five_pairs_only": rho_ci(p5, y, nboot),
            "child_covariates_only": rho_ci(pc, y, nboot), "map_activity_wise": rho_ci(pred_map, y, nboot),
            "map_covariates_only": rho_ci(cov_pred_map, y, nboot),
            "map_minus_five_pairs_plus_covariates": paired_diff(pred_map, p5c, y, nboot),
            "five_pairs_plus_covariates_minus_covariates": paired_diff(p5c, pc, y, nboot),
            "five_pairs_v1_raw_loo": rho_ci(loo, y, nboot)}


# ------------------------------------------------------------------ 6 halves
def item_halves(pids: list[str], frozen: dict, y: np.ndarray, repeats: int, nboot: int) -> dict:
    res, preds = {}, {}
    for suffix in ("half1", "half2"):
        Dh = F.build_suffix(pids, frozen, suffix)
        Dh["y"], Dh["pids"] = y, pids
        pred, per = pooled_pred(Dh, y, M.BLOCKS, repeats)
        preds[suffix] = pred
        res[suffix] = {"activity_wise": rho_ci(pred, y, nboot), "per_activity": per,
                       "n_rows": {a: int(len(Dh["spans"][a]["idx"])) for a in M.ACTIVITIES}}
    res["spearman_between_half_predictions"] = M.rho(preds["half1"], preds["half2"])
    res["half1_minus_half2"] = paired_diff(preds["half1"], preds["half2"], y, nboot)
    return res


# ------------------------------------------------------------------ 7 non-negative weights (nested stacking)
def nonneg_stack(D: dict, y: np.ndarray, repeats: int, inner: int = 5) -> tuple[np.ndarray, dict]:
    n = len(y)
    acts = [a for a in M.ACTIVITIES if len(D["spans"][a]["idx"]) >= M.OUTER_FOLDS + 5]
    X = {a: M.design(D, a, M.BLOCKS) for a in acts}
    rowof = {a: {int(i): k for k, i in enumerate(D["spans"][a]["idx"])} for a in acts}
    acc, cnt, wsum = np.zeros(n), np.zeros(n), np.zeros(len(acts))
    for r in range(repeats):
        perm = np.random.default_rng(M.FOLD_SEED + r).permutation(n)
        for te in np.array_split(perm, M.OUTER_FOLDS):
            tr = np.setdiff1d(perm, te)
            pos_tr = {int(i): k for k, i in enumerate(tr)}
            pos_te = {int(i): k for k, i in enumerate(te)}
            P_tr, P_te = np.zeros((len(tr), len(acts))), np.zeros((len(te), len(acts)))
            for j, a in enumerate(acts):
                tr_a = [int(i) for i in tr if int(i) in rowof[a]]
                te_a = [int(i) for i in te if int(i) in rowof[a]]
                if len(tr_a) < inner + 5:
                    continue
                Xa, ya = X[a][[rowof[a][i] for i in tr_a]], y[tr_a]
                iperm = np.random.default_rng(M.FOLD_SEED + 1000 + r).permutation(len(tr_a))
                oof = np.zeros(len(tr_a))
                for ite in np.array_split(iperm, inner):
                    itr = np.setdiff1d(iperm, ite)
                    p, m = M.ridge_predict(Xa[itr], ya[itr], Xa[ite], seed=M.FOLD_SEED + r)
                    oof[ite] = p - m
                P_tr[[pos_tr[i] for i in tr_a], j] = oof
                if te_a:
                    p, m = M.ridge_predict(Xa, ya, X[a][[rowof[a][i] for i in te_a]], seed=M.FOLD_SEED + r)
                    P_te[[pos_te[i] for i in te_a], j] = p - m
            w, _ = nnls(P_tr, y[tr] - y[tr].mean())
            acc[te] += P_te @ w
            cnt[te] += 1
            wsum += w
    return acc / np.maximum(cnt, 1), {a: float(wsum[j] / (repeats * M.OUTER_FOLDS)) for j, a in enumerate(acts)}


def item_nonneg(D: dict, y: np.ndarray, pred_mean: np.ndarray, repeats: int, nboot: int) -> dict:
    pred, w = nonneg_stack(D, y, repeats)
    return {"nonneg_weights": rho_ci(pred, y, nboot), "plain_mean": rho_ci(pred_mean, y, nboot),
            "nonneg_minus_plain": paired_diff(pred, pred_mean, y, nboot), "mean_weights": w}


# ------------------------------------------------------------------ summary
def fmt(d: dict) -> str:
    return f"{d['rho']:.3f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"


def fmtd(d: dict) -> str:
    return f"{d['value']:+.3f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def summary_md(res: dict, smoke: bool) -> str:
    L = [f"# Robustness ({VERSION}{', SMOKE: dummy targets' if smoke else ''}, {res['n']} children)", ""]
    w = res["within_asd"]
    L += [f"## 2 Within ASD (n = {w['n']}: Autism + Autism-spectrum)", "",
          "| pair | sign | within ASD | full sample |", "|---|---|---|---|"]
    for k, v in w["pairs"].items():
        L.append(f"| {k} | {'+' if v['sign'] > 0 else '-'} | {fmt(v)} (n {v['n']}) | {fmt(w['pairs_full_sample'][k])} |")
    d = w["rq3"]["4_activities__signed"]
    L += ["", f"- delta-bar (4 activities, signed): {d['delta_bar']:.3f}, p = {d['p_one_sided']:.4f} (null mean {d['null_mean']:.3f}, 95th {d['null_q95']:.3f})",
          f"- H1 activity-wise: {fmt(w['h1']['activity_wise'])}; union {fmt(w['h1']['union'])}; covariates only {fmt(w['h1']['covariates_only'])}; "
          f"difference activity-wise minus union {fmtd(w['h1']['activity_wise_minus_union'])}; label permutation p = {w['h1']['permutation']['p_one_sided']:.4f} "
          f"(null 95th {w['h1']['permutation']['null_q95']:.3f})",
          "- per activity: " + ", ".join(f"{a} {r:.2f}" for a, r in w["h1"]["per_activity"].items()),
          f"- reading (rule fixed before): {w['reading']}", ""]
    if "note" not in res["power"]:
        L += ["## 3 Power under a shift model (from the saved permutation nulls)", "",
              "| test | level | observed | p | null mean | null SD | critical | observed shift | power at observed | MDE (80%) shift | MDE statistic |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in ("h1", "h2", "h3", "h4a", "h4b", "rq3"):
            p = res["power"][t]
            L.append(f"| {t} | {p['alpha']:.4f} | {p['observed']:.3f} | {p['p']:.4f} | {p['null_mean']:.3f} | {p['null_sd']:.3f} | {p['critical_value']:.3f} | "
                     f"{p['observed_shift']:.3f} | {p['power_at_observed_shift']:.2f} | {p['mde_80pct_shift']:.3f} | {p['mde_80pct_statistic']:.3f} |")
        L.append("")
    r = res["rrb"]
    L += [f"## 4 RRB as the discriminant target (range {r['rrb_range'][0]:.0f}-{r['rrb_range'][1]:.0f}, mean {r['rrb_mean']:.2f}; Spearman SA-RRB {r['spearman_sa_rrb']:.2f})", "",
          "| pair | SA | RRB | abs SA minus abs RRB |", "|---|---|---|---|"]
    for k, v in r["pairs"].items():
        L.append(f"| {k} | {fmt(v['sa'])} | {fmt(v['rrb'])} | {fmtd(v['abs_sa_minus_abs_rrb'])} |")
    m = r["map"]
    L += ["", f"- map activity-wise: SA {fmt(m['activity_wise_sa'])} vs RRB {fmt(m['activity_wise_rrb'])}; paired difference {fmtd(m['sa_minus_rrb_paired'])}; "
          f"RRB union {fmt(m['union_rrb'])}, covariates only {fmt(m['covariates_only_rrb'])}",
          "- per activity (RRB): " + ", ".join(f"{a} {x:.2f}" for a, x in m["per_activity_rrb"].items()), ""]
    v = res["map_vs_pairs"]
    L += ["## 5 Map versus the five pairs (same nested CV, excess predictions)", "",
          f"- five pairs + 7 child covariates {fmt(v['five_pairs_plus_covariates'])}; five pairs only {fmt(v['five_pairs_only'])}; child covariates only {fmt(v['child_covariates_only'])}",
          f"- map activity-wise {fmt(v['map_activity_wise'])}; map covariates only {fmt(v['map_covariates_only'])}",
          f"- map minus (five pairs + covariates) {fmtd(v['map_minus_five_pairs_plus_covariates'])}; (five pairs + covariates) minus covariates {fmtd(v['five_pairs_plus_covariates_minus_covariates'])}",
          f"- five pairs, v1 raw leave-one-out rho (reference): {fmt(v['five_pairs_v1_raw_loo'])}", ""]
    h = res["halves"]
    L += ["## 6 Halves of the activities", "",
          f"- first half {fmt(h['half1']['activity_wise'])}; second half {fmt(h['half2']['activity_wise'])}; difference {fmtd(h['half1_minus_half2'])}; "
          f"Spearman between the two predictions {h['spearman_between_half_predictions']:.2f}",
          "- per activity half1: " + ", ".join(f"{a} {x:.2f}" for a, x in h["half1"]["per_activity"].items()),
          "- per activity half2: " + ", ".join(f"{a} {x:.2f}" for a, x in h["half2"]["per_activity"].items()), ""]
    nn = res["nonneg"]
    L += ["## 7 Non-negative activity weights (nested stacking)", "",
          f"- non-negative weights {fmt(nn['nonneg_weights'])}; plain mean {fmt(nn['plain_mean'])}; difference {fmtd(nn['nonneg_minus_plain'])}",
          "- mean weights: " + ", ".join(f"{a} {x:.2f}" for a, x in nn["mean_weights"].items()), ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=M.REPEATS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.smoke == a.final:
        raise SystemExit("choose exactly one of --smoke / --final")
    out = a.out or (M.ANALYSIS_DIR / "robustness_smoke" if a.smoke else OUT)
    if a.final and (out / "robustness.json").exists() and not a.force:
        raise SystemExit(f"{out / 'robustness.json'} exists; the analyses are computed once (use --out or --force)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frozen = M.frozen_set()
    pids = [str(x) for x in yaml.safe_load(M.COHORT.read_text(encoding="utf-8"))["participant_ids"]]
    lab = M.load_table(M.LABELS)
    new = E.load_features(E.NEW)
    repeats = 3 if a.smoke else a.repeats
    n_perm_rq3, n_perm_h1, nboot = (100, 20, 200) if a.smoke else (10000, 1000, M.BOOT)
    D = M.build(pids, frozen, "dummy" if a.smoke else "sa")
    y = D["y"]
    pred_map, per_map = pooled_pred(D, y, M.BLOCKS, repeats)
    cov_pred_map, _ = pooled_pred(D, y, None, repeats)
    checks = {"map_rho_cv_recomputed": M.rho(pred_map, y)}
    pfile = M.ANALYSIS_DIR / ("map_smoke" if a.smoke else "map") / "predictions.csv"
    if pfile.exists():
        saved = {r["participant_id"]: float(r["yhat_pooled_all"]) for r in csv.DictReader(open(pfile, encoding="utf-8"))}
        if all(p in saved for p in pids):
            checks["max_abs_diff_vs_saved_predictions"] = float(np.nanmax(np.abs(np.array([saved[p] for p in pids]) - pred_map)))
    print(json.dumps(checks, default=float), flush=True)
    res = {"version": VERSION, "n": len(pids), "smoke": a.smoke, "repeats": repeats, "checks": checks}
    res["within_asd"] = item_within_asd(pids, frozen, new, lab, y, a.smoke, repeats, n_perm_rq3, n_perm_h1, nboot, a.workers, out)
    print("within_asd done", round(time.time() - t0), flush=True)
    res["power"] = item_power(a.smoke)
    res["rrb"] = item_rrb(pids, frozen, new, lab, y, pred_map, a.smoke, repeats, nboot)
    print("rrb done", round(time.time() - t0), flush=True)
    res["map_vs_pairs"] = item_map_vs_pairs(pids, new, y, pred_map, cov_pred_map, repeats, nboot)
    print("map_vs_pairs done", round(time.time() - t0), flush=True)
    res["halves"] = item_halves(pids, frozen, y, repeats, nboot)
    print("halves done", round(time.time() - t0), flush=True)
    res["nonneg"] = item_nonneg(D, y, pred_map, repeats, nboot)
    print("nonneg done", round(time.time() - t0), flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["frozen_sha256"] = frozen["_sha256"]
    res["provenance"] = M.provenance([M.FROZEN, M.LABELS, M.RECORDING, M.COHORT, E.NEW / "windows" / "features_task.csv",
                                      E.NEW / "dynamics" / "features_task.csv"],
                                     params={"version": VERSION, "repeats": repeats, "n_perm_rq3": n_perm_rq3, "n_perm_h1": n_perm_h1,
                                             "boot": nboot, "fold_seed": M.FOLD_SEED, "levels": LEVELS, "smoke": a.smoke})
    (out / "robustness.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    md = summary_md(res, a.smoke)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
