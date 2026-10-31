"""Negative control: put each feature in every activity, not just its own.

The protocol design pairs one feature with one activity because the ADOS-2
Module 2 protocol sheet says that activity is what elicits it.  If that reasoning
is doing any work, the same feature read off a *different* activity should say
much less about the score -- "how much the child spoke during joint attention"
or "how long the exchanges ran while the child told the story from the book"
have no protocol reason to mean anything.

So this builds the full grid: three features x four activities = 12 cells, of
which 4 are the pre-specified pairings and 8 are deliberately mismatched.

Two things to keep straight when reading the result:

    - A mismatched cell failing to reach significance is NOT proof of no
      relation; at n around 50 a real rho of 0.25 usually misses.  Each cell is
      therefore judged by its interval under NULL_MAX_ABS_RHO, and the headline
      quantity is the contrast between matched and mismatched cells, not the
      count of non-significant ones.
    - No BH correction is applied to the mismatched family.  Correcting would
      make non-significance easier to obtain, which is the direction that
      flatters the hypothesis this control is supposed to challenge.

Nothing here is a confirmatory test: the mismatched cells carry no predicted
direction, so every p-value is two-sided and descriptive.
"""

from __future__ import annotations

import hashlib
import json

from ados_config import OUTPUTS2

OUT_DIR = OUTPUTS2 / "exp2_control"

# |rho| below which a cell counts as "says nothing much", same threshold the
# initiator design already uses for its predicted-null cell.
NULL_MAX_ABS_RHO = 0.20

TASKS: tuple[tuple[int, str], ...] = (
    (3, "共同注意"),
    (4, "実演"),
    (6, "本のストーリーの説明"),
    (7, "自由遊び"),
)

# feature, label, table, unit, the activities the protocol design paired it with
FEATURES: tuple[tuple[str, str, str, str, tuple[int, ...]], ...] = (
    ("dyad_chain_mean", "やり取りの平均長", "dynamics", "ターン", (3, 7)),
    ("txt_child_n_utt", "子の発話数", "windows", "回", (6,)),
    (
        "ges_child_leaning_away_per_min",
        "子の体を引く",
        "windows",
        "フレーム／分",
        (4,),
    ),
)

TARGET = "SA"

RATIONALE = (
    "課題と特徴の組を、プロトコル用紙が言う通りに合わせた4セルと、"
    "わざと入れ替えた8セルに分ける。合わせた側だけで関係が出て、"
    "入れ替えた側で関係が薄れるなら、"
    "「どの特徴が効くかは課題ごとに違う」という前提を間接的に支持する。"
)


def cells() -> list[dict]:
    """The 12 (feature, activity) cells, flagged matched / mismatched."""
    out = []
    for feature, feature_ja, table, unit, matched_tasks in FEATURES:
        for task, task_ja in TASKS:
            out.append(
                {
                    "feature": feature,
                    "feature_ja": feature_ja,
                    "table": table,
                    "unit": unit,
                    "task": task,
                    "task_ja": task_ja,
                    "target": TARGET,
                    "matched": task in matched_tasks,
                }
            )
    return out


def design_payload() -> dict:
    return {
        "design": "control_grid12",
        "parent_design": "protocol4",
        "cells": cells(),
        "target": TARGET,
        "primary_readout": "two-sided permutation test on Spearman rho "
        "(no direction is predicted for a mismatched cell)",
        "correction": "none, deliberately: correcting would make "
        "non-significance easier and that favours the hypothesis under test",
        "interval": "percentile bootstrap 95% CI on Spearman rho",
        "null_rule": "a cell reads as saying little when its 95% interval "
        f"covers 0 and |rho| < {NULL_MAX_ABS_RHO}",
        "contrast": "mean |rho| of the matched cells vs the mismatched ones, "
        "and, per feature, whether the matched activity ranks top on |rho|",
        "rationale": RATIONALE,
        "cohort": "configs/cohorts/features_63.yaml (n=59)",
        "task_segments": "data/task_segments.json (manual canonical)",
    }


def design_hash() -> str:
    blob = json.dumps(design_payload(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
