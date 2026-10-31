"""Shared data helpers: tasks, cohort, scores and the feature tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

import ados_config as C

# Manual canonical segmentation (task_segments.json): task_id 1–10.
TASKS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
TASK_JA: dict[int, str] = {
    1: "構成課題",
    2: "ごっこあそび",
    3: "共同注意",
    4: "実演",
    5: "絵の説明",
    6: "本のストーリーの説明",
    7: "自由遊び",
    8: "誕生日",
    9: "おやつ",
    10: "ルーティン",
}

# Columns of the dynamics table the analyses read.  load_features() checks they
# are there.
FEATURE_COLS = ["dyad_silence_frac_all", "duration_sec"]

TARGETS: tuple[dict[str, Any], ...] = (
    {"name": "SA", "column": "SA(対人的感情)"},
    {"name": "RRB", "column": "RRB(限定的・反復的行動)"},
    {"name": "CSS", "column": "Comparative Score"},
)

DEFAULT_FEATURES = C.DYNAMICS_CSV
DEFAULT_WINDOWS = C.WINDOWS_CSV
DEFAULT_COHORT = C.COHORT
DEFAULT_LABELS = C.SCORES

# The only columns of the score table that are read.  The table may hold other
# columns (names, free-text notes); they are never loaded.
LABEL_COLUMNS: tuple[str, ...] = (
    "ID",
    *(t["column"] for t in TARGETS),
    "SUM",
    "生活年齢",
    "性別",
    "Diagnosis",
)


def load_cohort(path: Path | None = None) -> list[str]:
    cfg = yaml.safe_load((path or DEFAULT_COHORT).read_text(encoding="utf-8"))
    return [str(x) for x in cfg["participant_ids"]]


def read_score_columns(
    columns, *, path: Path | None = None, dtype: Any = None
) -> pd.DataFrame:
    """Read the named columns of the score table and nothing else.

    Columns are matched by their exact header.  A missing column stops the run
    rather than falling back to anything.
    """
    src = Path(path or DEFAULT_LABELS)
    cols = list(dict.fromkeys(columns))
    if src.suffix.lower() in {".xlsx", ".xls"}:
        head = pd.read_excel(src, sheet_name=C.SCORES_SHEET, nrows=0)
    else:
        head = pd.read_csv(src, nrows=0)
    missing = [c for c in cols if c not in head.columns]
    if missing:
        raise KeyError(f"score table {src.name}: columns not found: {missing}")
    if src.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(src, sheet_name=C.SCORES_SHEET, usecols=cols, dtype=dtype)
    return pd.read_csv(src, usecols=cols, dtype=dtype)


def load_labels(path: Path | None = None) -> pd.DataFrame:
    cols = list(LABEL_COLUMNS)
    for fixes in (load_overrides().get("scores") or {}).values():
        cols += [c for c in fixes if c not in cols]
    lab = read_score_columns(cols, path=path, dtype=str)
    lab["ID"] = lab["ID"].astype(str).str.strip().str.replace("-", "_", regex=False)
    lab = lab.drop_duplicates("ID").set_index("ID")
    return apply_score_overrides(lab)


LABEL_OVERRIDES = C.SCORE_OVERRIDES


def load_overrides() -> dict:
    if LABEL_OVERRIDES is None or not LABEL_OVERRIDES.exists():
        return {}
    return yaml.safe_load(LABEL_OVERRIDES.read_text(encoding="utf-8")) or {}


def apply_score_overrides(lab: pd.DataFrame) -> pd.DataFrame:
    """Apply the score corrections in the score_overrides file (see config).

    The workbook is raw data and is never edited, so a wrong total is fixed
    here, where every analysis reads it.  Each entry names the value the
    workbook currently gives; if that no longer matches, stop rather than
    apply a correction twice.
    """
    cfg = load_overrides()
    for pid, cols in (cfg.get("scores") or {}).items():
        if pid not in lab.index:
            continue
        for column, fix in cols.items():
            current = pd.to_numeric(lab.at[pid, column], errors="coerce")
            if current != fix["was"]:
                raise ValueError(
                    f"label override {pid}/{column}: workbook gives {current}, "
                    f"override expects {fix['was']}"
                )
            lab.at[pid, column] = str(fix["value"])
    return lab


def load_features(path: Path | None = None) -> pd.DataFrame:
    """Load per-task dynamics features. No body-size correction."""
    df = pd.read_csv(path or DEFAULT_FEATURES)
    df["participant_id"] = df["participant_id"].astype(str)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"feature columns missing: {missing[:5]}...")
    return df


def apply_target_y(raw: pd.Series) -> pd.Series:
    return pd.to_numeric(raw, errors="coerce")
