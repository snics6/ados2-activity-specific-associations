#!/usr/bin/env python3
"""上体ごと動く大きな動作が「あるかないか」に近いことを，4課題すべてで出す．

本文（限界）は実演課題の1行しか述べていない．補足表18の中身をここで作る．
"""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import ados_config as C  # noqa: E402
TASK = [("3", "Joint attention"), ("4", "Demonstration"),
        ("6", "Book story"), ("7", "Free play")]
rows = [r for r in csv.DictReader(
            open(C.OUTPUTS2 / "exp2_control_speakerfree/points.csv"))
        if r["feature"] == "ges_child_leaning_away_per_min"]

print(f"{'Activity':16s} {'n':>3s} {'zero':>8s} {'SA=0':>5s} {'SA>0':>5s} {'MWU p':>7s} "
      f"{'rho>0':>7s} {'n>0':>4s}")
for tk, name in TASK:
    v = [(float(r["x"]), float(r["y"])) for r in rows if r["task"] == tk]
    z = [y for x, y in v if x == 0]
    nz = [(x, y) for x, y in v if x > 0]
    u = stats.mannwhitneyu([y for _, y in nz], z, alternative="two-sided")
    rho = stats.spearmanr([x for x, _ in nz], [y for _, y in nz])
    print(f"{name:16s} {len(v):3d} {len(z):3d} ({len(z)/len(v):3.0%}) "
          f"{np.median(z):5.0f} {np.median([y for _, y in nz]):5.0f} {u.pvalue:7.3f} "
          f"{rho.statistic:+7.3f} {len(nz):4d}")
