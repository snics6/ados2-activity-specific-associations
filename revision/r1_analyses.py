"""First review round (December 2026): the added analyses of the review response, run once with the rules fixed
beforehand (A specificity robustness, B within the children on the autism spectrum, C examiner distributions, E RRB
partials, F binary outcome, CSS sensitivity, H corrected ridge table).

Reads (never writes): $ADOS_ROOT/analysis/features (the paper's feature tables), $ADOS_ROOT/analysis/r1/{odd,even,trunc}
(the same features on odd / even 30-s blocks and on truncated spans: revision/r1_setup_spans.py, revision/r1_extract.sh),
$ADOS_ROOT/manifest/ados_labels_v1.tsv, $ADOS_ROOT/analysis/validation/speech_20.tsv, and for H the file named by
--extra (default $ADOS_ROOT/analysis/extra/extra_v1.json, written by the released analysis/frontiers_extra_v1.py).
Writes: $ADOS_ROOT/analysis/r1/r1_results.json (r1_smoke.json with --smoke).

Uses the paper's own functions (analysis/frontiers_extra_v1.py) for ranks, Delta-bar and the permutation, unchanged.
Usage: .venv-pipeline/bin/python revision/r1_analyses.py [--smoke]

Adapted on 2026-12-15 from the study's copy (sha256 f09e5d3dd1e73329...): the paths now come from $ADOS_ROOT
(pipeline/gen3_paths.py), and the files of H are arguments. In the study, the --extra file came from running the
released code in a separate data root on 2026-11-15, and --extra-submitted named the file behind the submitted table.
The computation is unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from gen3_paths import ANALYSIS_DIR, INPUTS_DIR  # noqa: E402

os.environ["ADOS_CONFIG"] = str(INPUTS_DIR / "analysis_r1_odd.yaml")   # read only by the imported modules
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(REPO / "analysis"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import frontiers_extra_v1 as E  # noqa: E402

OUT = ANALYSIS_DIR / "r1"
R1 = ANALYSIS_DIR / "r1"
SEED_BOOT = 20261214
SEED_PERM = 20261025
ACTS = E.ACTS4
PAIRS = E.PAIRS
PAIR_EN = {("txt_attention_bid_per_min", 3): "bid rate, joint attention", ("ges_child_head_turn_z", 3): "head turn, joint attention",
           ("dyad_silence_frac_all", 6): "silent fraction, book story", ("dyad_silence_frac_all", 7): "silent fraction, free play",
           ("ges_child_leaning_away_per_min", 4): "trunk tilt, demonstration"}
ACT_EN = {3: "joint attention", 4: "demonstration", 6: "book story", 7: "free play"}
REL_MIN = 0.2


def labels(pids):
    lab = E.load_table(E.LABELS)
    g = lambda c: np.array([E._num(lab[p][c]) for p in pids])  # noqa: E731
    cls = np.array([lab[p]["classification"] for p in pids])
    return {"sa": g("sa"), "rrb": g("rrb"), "css": g("css"), "cls": cls,
            "spectrum": np.isin(cls, ["Autism", "Autism-spectrum"]).astype(float),
            "examiner": np.array([lab[p]["examiner"] for p in pids])}


def ranks(feat, pids, acts=ACTS):
    V = {f: E.matrix(feat, pids, f, acts) for f in E.FEATURES}
    avail = np.isfinite(E.matrix(feat, pids, "duration_sec", acts))
    return V, {f: E.within_activity_ranks(V[f]) for f in E.FEATURES}, avail


def perm_p(R, avail, y, obs, n_perm, stat):
    rng = np.random.default_rng(SEED_PERM)
    null = np.array([stat(E.permute_rows(R, avail, rng), y) for _ in range(n_perm)])
    return float((np.sum(null >= obs) + 1) / (len(null) + 1)), float(null.mean()), float(null.std())


def boot_ci(R, y, nboot, stat):
    rng = np.random.default_rng(SEED_BOOT)
    n = len(y)
    v = []
    for _ in range(nboot):
        ix = rng.integers(0, n, n)
        v.append(stat({f: R[f][ix] for f in R}, y[ix]))
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    return {"ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "se": float(v.std()),
            "share_le_0": float(np.mean(v <= 0)), "n_boot": int(len(v))}


def dbar_signed(R, y):
    return E.delta_bar(R, y, ACTS, "signed")[0]


def dbar_weighted(R, y):
    """Delta_k weighted by the inverse of its approximate variance, 1/(n_d-3) + (1/m^2) sum_o 1/(n_o-3)."""
    num = den = 0.0
    for f, a, s in PAIRS:
        zs, ns = {}, {}
        for k, act in enumerate(ACTS):
            ok = np.isfinite(R[f][:, k]) & np.isfinite(y)
            ns[act] = int(ok.sum())
            zs[act] = E.zf(E.rho(R[f][:, k], y))
        others = [o for o in ACTS if o != a and np.isfinite(zs[o]) and ns[o] > 3]
        if not np.isfinite(zs[a]) or not others or ns[a] <= 3:
            continue
        d = s * zs[a] - np.mean([s * zs[o] for o in others])
        var = 1 / (ns[a] - 3) + sum(1 / (ns[o] - 3) for o in others) / len(others) ** 2
        num += d / var
        den += 1 / var
    return num / den if den else np.nan


def make_dbar_corrected(rel, pairs=PAIRS, correct_head_turn=False):
    """Delta-bar with each correlation divided by sqrt(split-half reliability) of its feature x activity cell.
    Cells with reliability < REL_MIN (or unknown) are dropped from the other-activity mean; a designated cell that cannot be
    corrected is left uncorrected. The head turn is not corrected unless asked."""
    def stat(R, y):
        ds = []
        for f, a, s in pairs:
            zs = {}
            for k, act in enumerate(ACTS):
                r = E.rho(R[f][:, k], y)
                c = rel.get(f, {}).get(act, np.nan)
                corr_ok = (f != "ges_child_head_turn_z" or correct_head_turn) and np.isfinite(c) and c >= REL_MIN
                if corr_ok:
                    r = float(np.clip(r / np.sqrt(c), -0.999, 0.999)) if np.isfinite(r) else np.nan
                elif act != a and (f != "ges_child_head_turn_z" or correct_head_turn):
                    r = np.nan                       # unreliable non-designated cell: dropped
                zs[act] = E.zf(r)
            others = [o for o in ACTS if o != a and np.isfinite(zs[o])]
            if not np.isfinite(zs[a]) or not others:
                continue
            ds.append(s * zs[a] - np.mean([s * zs[o] for o in others]))
        return float(np.mean(ds)) if ds else np.nan
    return stat


def make_dbar_subset(pairs):
    def stat(R, y):
        ds = []
        for f, a, s in pairs:
            zs = {act: E.zf(E.rho(R[f][:, k], y)) for k, act in enumerate(ACTS)}
            others = [o for o in ACTS if o != a and np.isfinite(zs[o])]
            ds.append(s * zs[a] - np.mean([s * zs[o] for o in others]))
        return float(np.mean(ds))
    return stat


def full_test(R, avail, y, n_perm, nboot, stat=dbar_signed):
    obs = stat(R, y)
    p, nm, ns = perm_p(R, avail, y, obs, n_perm, stat)
    return {"delta_bar": obs, "p_one_sided": p, "null_mean": nm, "null_sd": ns, "n_perm": n_perm, "boot": boot_ci(R, y, nboot, stat),
            "n_children": int(len(y))}


def split_half(pids):
    odd, even = E.load_features(R1 / "odd" / "features"), E.load_features(R1 / "even" / "features")
    rel, out = {}, {}
    for f in E.FEATURES:
        rel[f], out[f] = {}, {}
        for a in ACTS:
            xo, xe = E.matrix(odd, pids, f, [a])[:, 0], E.matrix(even, pids, f, [a])[:, 0]
            ok = np.isfinite(xo) & np.isfinite(xe)
            rh = E.rho(xo, xe)
            r = 2 * rh / (1 + rh) if np.isfinite(rh) and rh > -1 else np.nan
            rel[f][a] = r
            out[f][ACT_EN[a]] = {"r_half": rh, "r_spearman_brown": r, "n": int(ok.sum())}
    return rel, out


def icc_a1(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    M = np.column_stack([x[ok], y[ok]])
    n, k = M.shape
    if n < 5:
        return np.nan, int(n)
    gm = M.mean()
    msr = k * np.sum((M.mean(1) - gm) ** 2) / (n - 1)
    msc = n * np.sum((M.mean(0) - gm) ** 2) / (k - 1)
    sse = np.sum((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + gm) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)), int(n)


def hand_agreement():
    rows = list(csv.DictReader(open(ANALYSIS_DIR / "validation" / "speech_20.tsv", encoding="utf-8"), delimiter="\t"))
    rel, out = {"dyad_silence_frac_all": {}, "txt_attention_bid_per_min": {}}, {}
    for a in ACTS:
        sub = [r for r in rows if int(r["task_id"]) == a]
        for f, (cm, ca) in {"dyad_silence_frac_all": ("silence_manual", "silence_auto_all"),
                            "txt_attention_bid_per_min": ("bids_manual_per_min", "bids_auto_per_min")}.items():
            x = np.array([E._num(r[cm]) for r in sub])
            y = np.array([E._num(r[ca]) for r in sub])
            v, n = icc_a1(x, y)
            rel[f][a] = v
            out.setdefault(f, {})[ACT_EN[a]] = {"icc_a1": v, "n": n}
    rel["ges_child_leaning_away_per_min"] = {a: (0.975 if a == 4 else 0.954) for a in ACTS}   # two body models (Table 3)
    return rel, out


def pair_rhos(feat, pids, y, nboot):
    out = {}
    for f, a, s in PAIRS:
        x = E.matrix(feat, pids, f, [a])[:, 0]
        out[PAIR_EN[(f, a)]] = {"rho": E.rho(x, y), "n": int((np.isfinite(x) & np.isfinite(y)).sum()),
                                "ci": E.boot(lambda ix: E.rho(x[ix], y[ix]), len(y), nboot), "sign": s}
    return out


def auc_oriented(x, g, s):
    ok = np.isfinite(x)
    a, b = x[ok & (g == 1)], x[ok & (g == 0)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    gt = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return float(gt if s > 0 else 1 - gt)


def examiner_table(new, pids, L):
    ex = L["examiner"]
    out = {}
    for e in sorted(set(ex)):
        m = ex == e
        sa = L["sa"][m]
        ent = {"n": int(m.sum()), "sa_mean": float(np.mean(sa)), "sa_median": float(np.median(sa)),
               "sa_q1_q3": [float(np.percentile(sa, 25)), float(np.percentile(sa, 75))], "sa_min_max": [float(sa.min()), float(sa.max())],
               "sa_sd": float(np.std(sa, ddof=1)), "rrb_mean": float(np.mean(L["rrb"][m])),
               "classification": {c: int(np.sum(L["cls"][m] == c)) for c in ("Autism", "Autism-spectrum", "Non-ASD")}, "pairs": {}}
        for f, a, s in PAIRS:
            x = E.matrix(new, pids, f, [a])[:, 0][m]
            ok = np.isfinite(x)
            ent["pairs"][PAIR_EN[(f, a)]] = {"n": int(ok.sum()), "median": float(np.median(x[ok])) if ok.any() else np.nan,
                                             "q1_q3": [float(np.percentile(x[ok], 25)), float(np.percentile(x[ok], 75))] if ok.any() else [np.nan, np.nan],
                                             "rho_within": E.rho(x, sa)}
        out[e] = ent
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="random target, few resamples, writes r1_smoke.*")
    ap.add_argument("--extra", type=Path, default=ANALYSIS_DIR / "extra" / "extra_v1.json",
                    help="H: extra_v1.json written by the released analysis/frontiers_extra_v1.py")
    ap.add_argument("--extra-submitted", type=Path, default=None,
                    help="H: optional extra_v1.json behind the submitted table, for the side-by-side record")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "r1_smoke" if args.smoke else "r1_results"
    if not args.smoke and (OUT / f"{stem}.json").exists():
        raise SystemExit("r1_results.json exists: the run is done once")
    n_perm, nboot = (200, 200) if args.smoke else (10000, 10000)
    t0 = time.time()
    pids = [str(x) for x in yaml.safe_load(E.COHORT.read_text(encoding="utf-8"))["participant_ids"]]
    L = labels(pids)
    if args.smoke:
        rng = np.random.default_rng(3)
        for k in ("sa", "rrb", "css"):
            L[k] = rng.normal(size=len(pids))
        L["spectrum"] = (rng.random(len(pids)) < 0.7).astype(float)
    y = L["sa"]
    new = E.load_features(E.NEW)
    V, R, avail = ranks(new, pids)
    res = {"n": len(pids), "smoke": args.smoke, "seeds": {"boot": SEED_BOOT, "perm": SEED_PERM}, "n_perm": n_perm, "n_boot": nboot}

    # A0 + A1: the paper's Delta-bar, its permutation p (reproduces 0.235 / 0.0002), and the child bootstrap interval
    res["A1_main"] = full_test(R, avail, y, n_perm, nboot)
    res["A1_main"]["delta_k"] = E.delta_bar(R, y, ACTS, "signed")[1]
    print("A1", round(time.time() - t0), res["A1_main"]["delta_bar"], res["A1_main"]["boot"]["ci"], flush=True)

    # B: within the 41 children on the spectrum (ranks recomputed within the 41, as in the paper)
    m41 = L["spectrum"] == 1
    p41 = [p for p, k in zip(pids, m41) if k]
    _, R41, av41 = ranks(new, p41)
    res["B_within41"] = full_test(R41, av41, y[m41], n_perm, nboot)
    print("B", round(time.time() - t0), flush=True)

    # A4: weighted Delta-bar
    res["A4_weighted"] = full_test(R, avail, y, n_perm, nboot, stat=dbar_weighted)
    print("A4", round(time.time() - t0), flush=True)

    # A3a: children with all four activity records
    mall = avail.all(axis=1)
    pall = [p for p, k in zip(pids, mall) if k]
    _, Rall, avall = ranks(new, pall)
    res["A3a_complete_activities"] = full_test(Rall, avall, y[mall], n_perm, nboot)
    print("A3a", round(time.time() - t0), flush=True)

    # A3b: truncated spans (features recomputed by the paper's code)
    tr = E.load_features(R1 / "trunc" / "features")
    _, Rtr, avtr = ranks(tr, pids)
    res["A3b_truncated"] = full_test(Rtr, avtr, y, n_perm, nboot)
    res["A3b_truncated"]["pairs"] = pair_rhos(tr, pids, y, nboot)
    print("A3b", round(time.time() - t0), flush=True)

    # A2: reliability (split-half primary, agreement with hand transcripts / second model secondary) and corrected Delta-bar
    rel_sh, sh_table = split_half(pids)
    rel_hand, hand_table = hand_agreement()
    res["A2_reliability"] = {"split_half": sh_table, "hand_or_second_model": hand_table}
    for name, rel in (("split_half", rel_sh), ("hand_or_second_model", rel_hand)):
        st = make_dbar_corrected(rel)
        res[f"A2_corrected_{name}"] = {"delta_bar": st(R, y), "boot": boot_ci(R, y, nboot, st)}
        st4 = make_dbar_corrected(rel, pairs=[p for p in PAIRS if p[0] != "ges_child_head_turn_z"])
        res[f"A2_corrected_{name}_without_head_turn"] = {"delta_bar": st4(R, y), "boot": boot_ci(R, y, nboot, st4)}
    st4u = make_dbar_subset([p for p in PAIRS if p[0] != "ges_child_head_turn_z"])
    res["A2_uncorrected_without_head_turn"] = {"delta_bar": st4u(R, y), "boot": boot_ci(R, y, nboot, st4u)}
    print("A2", round(time.time() - t0), flush=True)

    # C: examiner-specific distributions
    res["C_examiner"] = examiner_table(new, pids, L)

    # E: RRB partials
    res["E_rrb"] = {}
    for f, a, s in PAIRS:
        x = E.matrix(new, pids, f, [a])[:, 0]
        ent = {"sign": s}
        for nm, (yy, C) in {"sa": (L["sa"], None), "rrb": (L["rrb"], None), "sa_given_rrb": (L["sa"], L["rrb"][:, None]),
                            "rrb_given_sa": (L["rrb"], L["sa"][:, None])}.items():
            r, n = E.partial_spearman(x, yy, C)
            ci = E.boot(lambda ix, yy=yy, C=C: E.partial_spearman(x[ix], yy[ix], None if C is None else C[ix])[0], len(yy), nboot)
            ent[nm] = {"rho": r, "n": n, "ci": ci}
        res["E_rrb"][PAIR_EN[(f, a)]] = ent
    print("E", round(time.time() - t0), flush=True)

    # F: binary outcome (spectrum vs non-spectrum)
    g = L["spectrum"]
    res["F_binary"] = {"n_spectrum": int(g.sum()), "n_non": int((g == 0).sum()), "pairs": {}}
    for f, a, s in PAIRS:
        x = E.matrix(new, pids, f, [a])[:, 0]
        res["F_binary"]["pairs"][PAIR_EN[(f, a)]] = {"auc_oriented": auc_oriented(x, g, s), "n": int(np.isfinite(x).sum()),
                                                      "ci": E.boot(lambda ix: auc_oriented(x[ix], g[ix], s), len(g), nboot)}
    res["F_binary"]["delta_bar"] = full_test(R, avail, g, n_perm, nboot)
    print("F", round(time.time() - t0), flush=True)

    # CSS sensitivity (total comparative score)
    res["CSS"] = {"pairs": pair_rhos(new, pids, L["css"], nboot), "delta_bar": full_test(R, avail, L["css"], n_perm, nboot)}
    print("CSS", round(time.time() - t0), flush=True)

    # H: the five-pair ridge table recomputed by the released (corrected) code
    ver = args.extra
    if ver.exists() and not args.smoke:
        pr = json.loads(ver.read_text(encoding="utf-8"))["predict"]
        res["H_predict_corrected"] = {k: {kk: pr["models"][k][kk] for kk in ("rho", "mae", "rho_ci", "mae_ci")} for k in pr["models"]}
        res["H_predict_corrected"]["five_pairs_label_permutation"] = pr["five_pairs_label_permutation"]
        if args.extra_submitted is not None:
            old = json.loads(args.extra_submitted.read_text(encoding="utf-8"))["predict"]
            res["H_predict_as_submitted"] = {k: {kk: old["models"][k][kk] for kk in ("rho", "mae")} for k in old["models"]}
            res["H_predict_as_submitted"]["five_pairs_label_permutation"] = old["five_pairs_label_permutation"]

    res["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("written", OUT / f"{stem}.json", res["elapsed_s"], "s")


if __name__ == "__main__":
    main()
