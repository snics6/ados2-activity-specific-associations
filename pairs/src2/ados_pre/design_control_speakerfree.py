"""Negative control for the speaker-free design: every feature in every activity.

Same argument as design_control.py, over the cells that survived the speaker
audit.  The protocol design pairs a feature with an activity because the ADOS-2
Module 2 sheet says that activity is what elicits it.  If that reasoning is
doing any work, the same feature read off a different activity should say much
less -- "how silent the joint-attention activity was" or "how far the child's
head turned while telling a story from the book" have no protocol reason to
mean anything.

Four features x four activities = 16 cells, of which 5 are the pre-specified
pairings and 11 are deliberately mismatched.

The reading rules are unchanged: a mismatched cell missing significance is not
proof of no relation at n around 50, so each is judged by its interval under
NULL_MAX_ABS_RHO and the headline is the contrast between matched and
mismatched, not a count.  No BH correction on the mismatched family, because
correcting makes non-significance easier and that is the direction that
flatters the hypothesis this control exists to challenge.

Nothing here is a confirmatory test: mismatched cells carry no predicted
direction, so every p-value is two-sided and descriptive.
"""

from __future__ import annotations

import hashlib
import json

from ados_config import OUTPUTS2

OUT_DIR = OUTPUTS2 / "exp2_control_speakerfree"

NULL_MAX_ABS_RHO = 0.20

TASKS: tuple[tuple[int, str], ...] = (
    (3, "共同注意"),
    (4, "実演"),
    (6, "本のストーリーの説明"),
    (7, "自由遊び"),
)

# feature, label, table, unit, the activities the speaker-free design paired it with
FEATURES: tuple[tuple[str, str, str, str, tuple[int, ...]], ...] = (
    ("txt_attention_bid_per_min", "呼びかけ語の数", "windows", "回／分", (3,)),
    ("ges_child_head_turn_z", "呼びかけ直後の頭の振れ", "windows", "標準化", (3,)),
    ("dyad_silence_frac_all", "沈黙の割合", "dynamics", "割合", (6, 7)),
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
    "課題と特徴の組を、話者判定に依存しない設計が合わせた5セルと、"
    "わざと入れ替えた11セルに分ける。合わせた側だけで関係が出て、"
    "入れ替えた側で関係が薄れるなら、"
    "「どの特徴が効くかは課題ごとに違う」という前提を間接的に支持する。"
    "課題3の2つの特徴は呼びかけを起点に定義されるので、"
    "呼びかけの少ない課題では欠測が増える。入れ替えたセルの有効nは小さくなる。"
)


def cells() -> list[dict]:
    """The 16 (feature, activity) cells, flagged matched / mismatched."""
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
        "design": "control_grid16_speakerfree",
        "parent_design": "speakerfree5",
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
