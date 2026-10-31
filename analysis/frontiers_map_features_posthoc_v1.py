"""Post-hoc, descriptive companion of frontiers_map_features_v1.py (2026-10-25 evening, after the pre-specified run).

The pre-specified run named no feature (no cell above the 550-cell line, no feature with pi >= 0.75), so the checks
(g)-(j) of PLAN_v2 section 5.1 were applied to nothing. This script applies the same checks to the K strongest cells
by |partial rho| (K = 10) so that the strongest candidates can be DESCRIBED with their split-half reliability,
examiner dependence and RRB correlation. Nothing here changes the naming rule or its outcome; the output is labelled
post hoc wherever it is used.

Usage (repo root): gen3/venv/bin/python gen3/scripts/frontiers_map_features_posthoc_v1.py [--top 10]
Output: gen3/frontiers/work/gen3_v1/map_features/posthoc_top.{tsv,md,json}
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout
import frontiers_map_features_v1 as F  # noqa: E402
import frontiers_map_v2 as M  # noqa: E402
from gen3_common import provenance  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--src", type=Path, default=F.OUT)
    a = ap.parse_args()
    frozen = M.frozen_set()
    pids = [str(x) for x in yaml.safe_load(M.COHORT.read_text(encoding="utf-8"))["participant_ids"]]
    D = M.build(pids, frozen, "sa")
    y = D["y"]
    extra = F.labels_extra(pids, target_ok=True)
    with open(a.src / "univariate.tsv", encoding="utf-8") as fh:
        cells = [r for r in csv.DictReader(fh, delimiter="\t") if r["rho_partial"] != "nan" and r["span"] in F.ACTIVITIES]
    cells.sort(key=lambda r: -abs(float(r["rho_partial"])))
    top = cells[: a.top]
    with open(a.src / "stability.tsv", encoding="utf-8") as fh:
        pis = {(r["span"], r["feature"]): float(r["pi"]) for r in csv.DictReader(fh, delimiter="\t")}
    with open(a.src / "split_half.tsv", encoding="utf-8") as fh:
        sh = {(r["span"], r["feature"]): r for r in csv.DictReader(fh, delimiter="\t")}
    named = []
    for r in top:
        d = {"span": r["span"], "feature": r["feature"], "block": r["block"], "n": int(r["n"]), "rho_partial": float(r["rho_partial"]),
             "rho_raw": float(r["rho_raw"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]), "p_fwer_550": float(r["p_fwer_550"]),
             "pi": pis.get((r["span"], r["feature"]), np.nan)}
        s = sh.get((r["span"], r["feature"]), {})
        for k_out, k_in in (("icc_halves", "icc_halves"), ("spearman_halves", "spearman_halves"), ("rho_half1", "rho_partial_half1"),
                            ("rho_half2", "rho_partial_half2"), ("rho_first60", "rho_partial_first60")):
            d[k_out] = float(s[k_in]) if s.get(k_in) not in (None, "", "nan") else np.nan
        d["validation"] = F.validation_text(r["feature"])
        named.append(d)
    chk = F.named_checks(D, y, named, extra, 10000)
    exm = {(r["span"], r["feature"]): r for r in chk["examiner"]}
    dsc = {(r["span"], r["feature"]): r for r in chk["discriminant"]}
    for d in named:
        key = (d["span"], d["feature"])
        for k, v in exm.get(key, {}).items():
            if k not in ("span", "feature", "rho_partial"):
                d[k] = v
        d["rho_partial_RRB"] = dsc.get(key, {}).get("rho_partial_RRB", np.nan)
        d["ci_RRB"] = dsc.get(key, {}).get("ci_RRB", (np.nan, np.nan))
    F.write_tsv(a.src / "posthoc_top.tsv", named)
    F.write_tsv(a.src / "posthoc_top_items.tsv", chk["items"])
    F.heatmap_items(chk["items"], a.src / "heatmap_items_posthoc_top.png")
    L = [f"# 事後の記述：|偏 ρ| 上位 {a.top} セルの検査（名指しの規則は変えない。2026-10-25 夜）", "",
         "- 規則どおりの名指しは 0 件だったので、(g)〜(j) の検査を上位のセルに事後に当てたもの。原稿では「事後・記述」と明記して使う。", "",
         "| 活動 | 特徴 | 塊 | n | 偏 ρ [区間] | 族全体 p | π | 前半/後半 ICC | 前半 ρ / 後半 ρ / 最初 60 s | 検査者抜き 生 ρ（E1/E2/E3） | 検査者の中 生 ρ | RRB 偏 ρ [区間] | 検証 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in named:
        L.append(f"| {F.span_label(d['span'])} | `{d['feature']}` | {d['block']} | {d['n']} | {d['rho_partial']:+.2f} {F.fmt_ci((d['ci_lo'], d['ci_hi']))} | {d['p_fwer_550']:.2f} | {d['pi']:.2f} | "
                 f"{d['icc_halves']:.2f} | {d['rho_half1']:+.2f} / {d['rho_half2']:+.2f} / {d['rho_first60']:+.2f} | "
                 f"{d.get('without_E1_raw', np.nan):+.2f} / {d.get('without_E2_raw', np.nan):+.2f} / {d.get('without_E3_raw', np.nan):+.2f} | "
                 f"{d.get('within_E1_raw', np.nan):+.2f} / {d.get('within_E2_raw', np.nan):+.2f} / {d.get('within_E3_raw', np.nan):+.2f} | "
                 f"{d['rho_partial_RRB']:+.2f} {F.fmt_ci(d['ci_RRB'])} | {d['validation']} |")
    (a.src / "posthoc_top.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.src / "posthoc_top.json").write_text(json.dumps({"top": a.top, "rows": named, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                        "provenance": provenance([M.FROZEN, M.LABELS, M.RECORDING, M.COHORT], params={"mode": "posthoc_top", "top": a.top})},
                                                       ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
