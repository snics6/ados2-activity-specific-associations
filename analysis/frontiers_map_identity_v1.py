"""H4: the identity of the activity (PLAN_v2 section 13.3). The H1 statistic under the H3 null.

S4 = rho_cv of the activity-wise prediction (plain mean over the activities a child has, all 7 blocks). It is H1's S1
(observed 0.472 in work/gen3_v1/map/observed.json). Null: within each child, permute which activity each feature row
belongs to (the span length moves with the row, the seven child covariates stay) -- the same shuffle and the same 1,000
seeds as H3 in frontiers_map_v2.py, so H3's statistic S3 (SD over activities of rho_cv,a) is recomputed on the way and
must reproduce work/gen3_v1/map/h3_null.npy. Two versions of the table:
  (a) raw   the table as in H3. Null hypothesis: a child's records are exchangeable across activities (level and relation).
  (b) z     every feature column and the span length are z-scored within each activity over the children before the
            shuffle (no SA involved). The training-fold preprocessing (median imputation, then standardisation) undoes
            an affine transform of a column, so the observed statistic equals (a)'s; only the null changes: it removes
            the activities' different levels and asks whether the relation with SA still depends on the activity.
p one-sided = (#null >= observed + 1) / (n_perm + 1); level 0.05 / 4 (H1-H3 and H4 read as one family).
Descriptive decomposition (no test): segmentation = null mean - rho_cv(union); identity = observed - null mean.

Usage (repo root):
  gen3/venv/bin/python gen3/scripts/frontiers_map_identity_v1.py --smoke                 # dummy target, 3 repeats, 20 perms
  gen3/venv/bin/python gen3/scripts/frontiers_map_identity_v1.py --final [--workers 20]  # SA, once
Outputs: gen3/frontiers/work/gen3_v1/map_identity/{identity.json, null_a.npy, null_b.npy, null_a_s3.npy,
         per_activity_null_a.npy, per_activity_null_b.npy, summary.md}; every file carries the frozen set's sha256.
Shuffle code copied from frontiers_map_v2._h3_worker (2026-10-25) so that the seeds reproduce H3 exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
import frontiers_map_v2 as M  # noqa: E402  (sets one BLAS thread per process before numpy is imported)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

VERSION = "map_identity_v1"
OUT = M.ANALYSIS_DIR / "map_identity"
ALPHA_LEVEL = 0.05 / 4
NCOV_CHILD = 7                                   # the first 7 covariates stay with the child; span length moves with the row

G: dict = {}


def base_tables(D: dict) -> dict[str, np.ndarray]:
    """The per-activity design matrices (features + 8 covariates) of the activities the map modelled."""
    return {act: M.design(D, act, M.BLOCKS).copy() for act in M.ACTIVITIES
            if len(D["spans"][act]["idx"]) >= M.OUTER_FOLDS + 5}


def zscore_within_activity(tables: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Version (b): z-score the feature columns and the span length within each activity over its children (NaN kept)."""
    out = {}
    for act, X in tables.items():
        Z = X.copy()
        cols = list(range(X.shape[1] - NCOV_CHILD - 1)) + [X.shape[1] - 1]
        for j in cols:
            v = Z[:, j]
            ok = np.isfinite(v)
            if ok.sum() < 2:
                continue
            mu, sd = v[ok].mean(), v[ok].std()
            Z[ok, j] = (v[ok] - mu) / (sd if sd > 0 else 1.0)
        out[act] = Z
    return out


def shuffled_tables(base: dict[str, np.ndarray], rows: dict, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per child, shuffle which activity each feature row (features + span length) belongs to. Same as _h3_worker."""
    Xo = {act: X.copy() for act, X in base.items()}
    for i in range(n):
        acts = [a for a in Xo if i in rows[a]]
        src = [Xo[a][rows[a][i]].copy() for a in acts]
        for a, s in zip(acts, rng.permutation(len(acts))):
            k = rows[a][i]
            Xo[a][k, :-NCOV_CHILD - 1] = src[s][:-NCOV_CHILD - 1]      # features
            Xo[a][k, -1] = src[s][-1]                                   # span length
    return Xo


def _worker(seed: int) -> list[float]:
    """Returns [S4, S3, rho_cv per activity (10, NaN if not modelled)] for one shuffle of G['base']."""
    y = G["y"]
    rng = np.random.default_rng(seed)
    Xo = shuffled_tables(G["base"], G["rows"], len(y), rng)
    pred, per = M.pooled(G["D"], y, M.BLOCKS, G["repeats"], X_override=Xo)
    per_rho = [M.rho(per[a], y) if a in per else np.nan for a in M.ACTIVITIES]
    return [M.rho(pred, y), float(np.nanstd([r for a, r in zip(M.ACTIVITIES, per_rho) if a in per])), *per_rho]


def run_null(base: dict[str, np.ndarray], seeds: list[int], workers: int) -> np.ndarray:
    global G
    G["base"] = base
    with Pool(workers) as pool:                   # fork: the workers inherit G as set here
        res = pool.map(_worker, seeds, chunksize=max(1, len(seeds) // (workers * 8)))
    return np.array(res, float)


def summarise(null: np.ndarray, obs: float) -> dict:
    s4 = null[:, 0]
    s4 = s4[np.isfinite(s4)]
    p = float((np.sum(s4 >= obs) + 1) / (len(s4) + 1))
    return {"n_perm": int(len(s4)), "p_one_sided": p, "reject": bool(p < ALPHA_LEVEL), "null_mean": float(s4.mean()),
            "null_sd": float(s4.std()), "null_q95": float(np.percentile(s4, 95)), "null_q99": float(np.percentile(s4, 99)),
            "null_max": float(s4.max()),
            "per_activity_null_mean": {a: float(np.nanmean(null[:, 2 + k])) for k, a in enumerate(M.ACTIVITIES)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="dummy target, 3 repeats, 20 permutations, output to map_identity_smoke/")
    ap.add_argument("--final", action="store_true", help="the SA score, 1,000 permutations (the H3 seeds), computed once")
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=M.REPEATS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.smoke == a.final:
        raise SystemExit("choose exactly one of --smoke / --final")
    out = a.out or (M.ANALYSIS_DIR / "map_identity_smoke" if a.smoke else OUT)
    if a.final and out.exists() and any(out.glob("*.json")) and not a.force:
        raise SystemExit(f"{out} already holds a real run; H4 is computed once (use --out or --force)")
    frozen = M.frozen_set()
    pids = [str(x) for x in yaml.safe_load(M.COHORT.read_text(encoding="utf-8"))["participant_ids"]]
    target = "dummy" if a.smoke else "sa"
    repeats = 3 if a.smoke else a.repeats
    n_perm = a.n_perm or (20 if a.smoke else 1000)
    t0 = time.time()
    D = M.build(pids, frozen, target)
    y = D["y"]
    global G
    G = {"D": D, "y": y, "repeats": repeats,
         "rows": {act: {int(i): k for k, i in enumerate(D["spans"][act]["idx"])} for act in M.ACTIVITIES}}
    base_a = base_tables(D)
    base_b = zscore_within_activity(base_a)

    # observed statistic, both tables (must agree: affine invariance of the training-fold preprocessing)
    obs = {}
    for tag, base in (("a", base_a), ("b", base_b)):
        pred, per = M.pooled(D, y, M.BLOCKS, repeats, X_override=base)
        obs[tag] = {"S4": M.rho(pred, y), "S3": float(np.nanstd([M.rho(per[x], y) for x in per])),
                    "per_activity": {x: M.rho(per[x], y) for x in per}}
    print(json.dumps({"observed": {k: {"S4": v["S4"], "S3": v["S3"]} for k, v in obs.items()}}, default=float), flush=True)

    # the H3 seeds (frontiers_map_v2.stage_h: 1_000_000 + 2 * n_perm ... ), so that S3 reproduces h3_null.npy
    seeds = list(range(1_000_000 + 2 * n_perm, 1_000_000 + 3 * n_perm))
    null_a = run_null(base_a, seeds, a.workers)
    print(json.dumps({"a": summarise(null_a, obs["a"]["S4"]), "elapsed_s": round(time.time() - t0, 1)}, default=float), flush=True)
    null_b = run_null(base_b, seeds, a.workers)
    print(json.dumps({"b": summarise(null_b, obs["b"]["S4"]), "elapsed_s": round(time.time() - t0, 1)}, default=float), flush=True)

    # reproduction checks against the map run
    checks = {"observed_S4_a_minus_b": float(obs["a"]["S4"] - obs["b"]["S4"])}
    map_dir = M.OUT if a.final else (M.ANALYSIS_DIR / "map_smoke")
    if (map_dir / "observed.json").exists():
        mo = json.loads((map_dir / "observed.json").read_text(encoding="utf-8"))
        checks["map_rho_cv_pooled_all"] = mo["rho_cv"]["pooled_all"]
        checks["map_rho_cv_union_all"] = mo["rho_cv"]["union_all"]
        checks["observed_S4_minus_map"] = float(obs["a"]["S4"] - mo["rho_cv"]["pooled_all"])
        checks["observed_S3_minus_map"] = float(obs["a"]["S3"] - mo["S3_sd_over_activities"])
    if (map_dir / "h3_null.npy").exists():
        h3 = np.load(map_dir / "h3_null.npy")
        s3 = null_a[:, 1]
        if len(h3) == len(s3):
            checks["S3_null_max_abs_diff_vs_h3_null"] = float(np.nanmax(np.abs(h3 - s3)))
        else:
            checks["S3_null_len_mismatch"] = [int(len(h3)), int(len(s3))]
    union = checks.get("map_rho_cv_union_all")
    decomposition = {}
    for tag, null in (("a", null_a), ("b", null_b)):
        m = float(np.nanmean(null[:, 0]))
        decomposition[tag] = {"null_mean": m, "identity_effect": float(obs[tag]["S4"] - m),
                              "segmentation_effect": (float(m - union) if union is not None else None)}

    res = {"test": "h4", "version": VERSION, "target": target, "statistic": "S4 = rho_cv(activity-wise mean prediction, all blocks); "
           "null = within-child activity-label shuffle (H3 seeds); (a) raw table, (b) z-scored within activity before the shuffle",
           "alpha": ALPHA_LEVEL, "repeats": repeats, "n_perm": n_perm, "seeds": [seeds[0], seeds[-1]],
           "observed": obs, "a": summarise(null_a, obs["a"]["S4"]), "b": summarise(null_b, obs["b"]["S4"]),
           "decomposition": decomposition, "checks": checks, "elapsed_s": round(time.time() - t0, 1),
           "frozen_sha256": frozen["_sha256"],
           "provenance": M.provenance([M.FROZEN, M.LABELS, M.RECORDING, M.COHORT],
                                      params={"version": VERSION, "n_perm": n_perm, "repeats": repeats, "fold_seed": M.FOLD_SEED,
                                              "alpha": ALPHA_LEVEL, "target": target})}
    out.mkdir(parents=True, exist_ok=True)
    (out / "identity.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    np.save(out / "null_a.npy", null_a[:, 0])
    np.save(out / "null_b.npy", null_b[:, 0])
    np.save(out / "null_a_s3.npy", null_a[:, 1])
    np.save(out / "per_activity_null_a.npy", null_a[:, 2:])
    np.save(out / "per_activity_null_b.npy", null_b[:, 2:])
    lines = [f"# H4: activity identity ({VERSION}, target {target}, {n_perm} permutations, {repeats} repeats)", "",
             f"Observed S4 = {obs['a']['S4']:.3f} (version b {obs['b']['S4']:.3f}); observed S3 = {obs['a']['S3']:.3f}", ""]
    for tag in ("a", "b"):
        s = res[tag]
        lines.append(f"- ({tag}) null mean {s['null_mean']:.3f}, SD {s['null_sd']:.3f}, 95th {s['null_q95']:.3f}, 99th {s['null_q99']:.3f}, "
                     f"max {s['null_max']:.3f}; p = {s['p_one_sided']:.4f} ({'<' if s['reject'] else '>='} {ALPHA_LEVEL:.4f}); "
                     f"identity effect {decomposition[tag]['identity_effect']:.3f}, segmentation effect "
                     f"{decomposition[tag]['segmentation_effect'] if decomposition[tag]['segmentation_effect'] is None else round(decomposition[tag]['segmentation_effect'], 3)}")
    lines += ["", "Per-activity rho_cv, observed vs null mean (a) / (b):"]
    for k, act in enumerate(M.ACTIVITIES):
        o = obs["a"]["per_activity"].get(act)
        if o is None:
            continue
        lines.append(f"- {act} {M.TASK_JA[k + 1]}: observed {o:.3f}; null mean {np.nanmean(null_a[:, 2 + k]):.3f} / {np.nanmean(null_b[:, 2 + k]):.3f}")
    lines += ["", f"Checks: {json.dumps(checks, default=float)}"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if a.smoke:
        print("NOTE: smoke run on a dummy target; not the pre-specified analysis")


if __name__ == "__main__":
    main()
