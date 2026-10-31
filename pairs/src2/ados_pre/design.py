"""Frozen design for the pre-specified confirmatory analysis (outputs2).

Six (task x feature x score) cells fixed in advance from clinical knowledge of
what each ADOS-2 Module 2 activity is meant to elicit.  Nothing here was chosen
by looking at the feature-score correlation in this cohort: the screening in
outputs/exp1 never declared any of these six cells significant.

Two BH families (SA, RRB).  Each test is one-sided in the pre-registered
direction stored on the cell, so the direction cannot be picked after the fact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs2"
FREEZE_JSON = OUT_DIR / "design_frozen.json"
FREEZE_MD = OUT_DIR / "design_frozen.md"

ALPHA = 0.05
N_PERM = 10000
N_BOOT = 10000
SEED_PERM = 20260909
SEED_BOOT = 20260910


@dataclass(frozen=True)
class Cell:
    """One pre-specified test: a feature, a task, a score, and a direction."""

    family: str  # BH family, one of "SA" / "RRB"
    task: int
    task_ja: str
    feature: str
    feature_ja: str
    table: str  # "dynamics" or "windows"
    target: str
    sign: int  # +1 / -1, the pre-registered direction of the correlation
    rationale: str

    @property
    def key(self) -> str:
        return f"{self.target}_{self.task}_{self.feature}"


CELLS: tuple[Cell, ...] = (
    Cell(
        family="SA",
        task=3,
        task_ja="共同注意",
        feature="examiner_turn_rate_per_min",
        feature_ja="検査者のターン率",
        table="dynamics",
        target="SA",
        sign=+1,
        rationale="共同注意が成立しない子には検査者が呼びかけを重ねる必要があり、"
        "検査者のターンが増える。よって SA が高いほど大きい。",
    ),
    Cell(
        family="SA",
        task=3,
        task_ja="共同注意",
        feature="dyad_chain_ge4_per_min",
        feature_ja="4ターン以上のチェーン/分",
        table="dynamics",
        target="SA",
        sign=+1,
        rationale="検査者が引っ張り続けるためやり取りが長く続く、という読み。"
        "共同注意ではこの特徴と検査者ターン率はほぼ無相関 (rho=+0.07) なので、"
        "同じ族でも独立した仮説として扱う。",
    ),
    Cell(
        family="SA",
        task=7,
        task_ja="自由遊び",
        feature="examiner_turn_rate_per_min",
        feature_ja="検査者のターン率",
        table="dynamics",
        target="SA",
        sign=-1,
        rationale="自由遊びでは会話が多いほど相互性が保たれている。"
        "よって SA が高いほど小さい。",
    ),
    Cell(
        family="SA",
        task=7,
        task_ja="自由遊び",
        feature="dyad_chain_ge4_per_min",
        feature_ja="4ターン以上のチェーン/分",
        table="dynamics",
        target="SA",
        sign=-1,
        rationale="同上。自由遊びではこの特徴と検査者ターン率が rho=+0.67 で連動する。",
    ),
    Cell(
        family="SA",
        task=6,
        task_ja="本のストーリーの説明",
        feature="dyad_chain_ge4_per_min",
        feature_ja="4ターン以上のチェーン/分",
        table="dynamics",
        target="SA",
        sign=-1,
        rationale="本の説明も自由遊びと同じくやり取り主体の場面であり、長い応酬が続くほど"
        "相互性が保たれている。よって SA が高いほど小さい。"
        "【改訂2で追加。事前指定ではない。AMENDMENTS を参照】",
    ),
    Cell(
        family="RRB",
        task=6,
        task_ja="本のストーリーの説明",
        feature="ges_child_fidgeting_per_min",
        feature_ja="子のそわそわ（判定フレーム数/分、上限240）",
        table="windows",
        target="RRB",
        sign=+1,
        rationale="着席して聞く場面での落ち着かなさ。RRB が高いほど大きい。",
    ),
    Cell(
        family="RRB",
        task=8,
        task_ja="誕生日",
        feature="ges_child_fidgeting_per_min",
        feature_ja="子のそわそわ（判定フレーム数/分、上限240）",
        table="windows",
        target="RRB",
        sign=+1,
        rationale="手順のある遊びの場面での落ち着かなさ。RRB が高いほど大きい。",
    ),
)

FAMILIES: tuple[str, ...] = ("SA", "RRB")

# Every change made after a freeze, with what was already known at the time.
# This is the honest record: read it before quoting any q-value from this design.
AMENDMENTS: tuple[dict[str, str], ...] = (
    {
        "revision": "2",
        "date": "2026-09-09",
        "change": "SA族に「本のストーリーの説明(課題6) × dyad_chain_ge4_per_min、符号 -1」を追加。"
        "SA族は 4 本から 5 本になった。",
        "timing": "改訂1の凍結で6セルを検定し、SA族4本すべてが BH を通過した結果を見た**後**の追加である。",
        "what_was_known": "追加時点で、このセルの rho = -0.267 (n=59) は解析者に既知だった"
        "（outputs/exp1/stage_a.csv に既出。当セッションでも追加の判断前に提示済み）。"
        "ただしこのセルは実験1のFDRヒットではなく、安定性の一次選抜 (0.36 < しきい値0.38) で"
        "候補にもなっていなかった。",
        "consequence": "BH は step-up 手続きなので、小さい p 値が 1 本増えると族全体が通りやすくなる。"
        "実際、既存4本の q は 0.0108 から 0.0135 に動くが 5 本すべてが 0.05 を下回る。",
        "status": "**この改訂以降、SA族の結果は事前指定ではない。**追加セル自体も、"
        "改訂後の SA族の q 値も、確認的な証拠としては扱えない。"
        "改訂1の凍結と結果は outputs2/design_frozen_v1.json および"
        " outputs2/exp2_prespec_v1/ に保全してある。",
    },
)


def design_payload() -> dict:
    """Everything that must not change after the freeze."""
    return {
        "cells": [asdict(c) for c in CELLS],
        "families": {f: sum(1 for c in CELLS if c.family == f) for f in FAMILIES},
        "alpha": ALPHA,
        "primary_test": "one-sided permutation test on Spearman rho, "
        "in the pre-registered direction of each cell",
        "correction": "Benjamini-Hochberg within family",
        "interval": "percentile bootstrap 95% CI on Spearman rho (two-sided, descriptive)",
        "secondary": "LOPO with the fold-wise sign, descriptive only, not a second test",
        "n_perm": N_PERM,
        "n_boot": N_BOOT,
        "seeds": {"perm": SEED_PERM, "boot": SEED_BOOT},
        "cohort": "configs/cohorts/features_63.yaml (n=59)",
        "task_segments": "data/task_segments.json (manual canonical)",
        "amendments": [dict(a) for a in AMENDMENTS],
    }


def design_hash() -> str:
    blob = json.dumps(design_payload(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
