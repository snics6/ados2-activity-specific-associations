"""Paths and study-specific settings, read from one YAML file.

No script names a local directory.  Where the session files are, the
hand-marked activity spans, the cohort list, the score table, and where every
output goes all come from the file named by the environment variable
``ADOS_CONFIG``, or from ``config.yaml`` at the top of the repository when the
variable is unset.  ``config.example.yaml`` lists the keys.  A relative path in
that file is read against the directory the file sits in.

Outputs are laid out under ``out_dir`` as follows:

    features/dynamics/features_task.csv   silent fraction (and the activity length)
    features/windows/features_task.csv    attention bids, head turn, trunk tilt
    outputs2/                             statistics, one folder per analysis
    paper/numbers.json                    every number the manuscript quotes
    paper/results/                        the additional analyses
    paper/figures/                        the manuscript figures
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("ADOS_CONFIG") or REPO / "config.yaml").resolve()

if not CONFIG_PATH.exists():
    raise SystemExit(
        f"no configuration at {CONFIG_PATH}\n"
        "copy config.example.yaml to config.yaml and fill it in, "
        "or point ADOS_CONFIG at a configuration file"
    )
CFG: dict[str, Any] = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def _path(value: Any) -> Path:
    # release (2026-10-30): environment variables such as ${ADOS_ROOT} are expanded, so that one configuration file can
    # point at the single data root of the repository (config/analysis.example.yaml)
    p = Path(os.path.expandvars(str(value))).expanduser()
    return p if p.is_absolute() else (CONFIG_PATH.parent / p).resolve()


def _required(key: str) -> Path:
    if CFG.get(key) in (None, ""):
        raise SystemExit(f"{CONFIG_PATH}: '{key}' is not set")
    return _path(CFG[key])


def _optional(key: str) -> Path | None:
    return None if CFG.get(key) in (None, "") else _path(CFG[key])


# --- inputs ---------------------------------------------------------------
DATA_ROOT = _required("data_root")  # <ID>/<ID>_multimodal_session_v1.json
TASK_SEGMENTS = _required("task_segments")  # hand-marked activity spans
COHORT = _required("cohort")  # YAML with participant_ids
SCORES = _required("scores")  # score table (.xlsx or .csv)
SCORES_SHEET: int | str = CFG.get("scores_sheet", 0)  # used for .xlsx only
SCORE_OVERRIDES = _optional("score_overrides")  # corrections to the score table

# --- outputs --------------------------------------------------------------
OUT_DIR = _required("out_dir")
FEATURES_DIR = OUT_DIR / "features"
DYNAMICS_CSV = FEATURES_DIR / "dynamics" / "features_task.csv"
WINDOWS_CSV = FEATURES_DIR / "windows" / "features_task.csv"
OUTPUTS2 = OUT_DIR / "outputs2"
PAPER_OUT = OUT_DIR / "paper"
NUMBERS = PAPER_OUT / "numbers.json"
RESULTS = PAPER_OUT / "results"
FIGURES = PAPER_OUT / "figures"

# --- figures --------------------------------------------------------------
_DEFAULT_JA = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
)
# Fonts with kana, tried in order, for the Japanese labels of the working
# figures in outputs2/ and for make_figures.py --ja.
JA_FONTS: tuple[str, ...] = tuple(str(_path(p)) for p in CFG.get("ja_fonts") or _DEFAULT_JA)
MPLSTYLE = _optional("mplstyle") or REPO / "paper" / "paper.mplstyle"

# --- facts about the sample that are not in the score table ----------------
SAMPLE: dict[str, Any] = dict(CFG.get("sample") or {})
EXPECTED_N: int | None = CFG.get("expected_n")


def check_n(n: int, what: str) -> None:
    """Stop if ``n`` differs from ``expected_n`` (when the configuration sets it)."""
    if EXPECTED_N is not None and int(n) != int(EXPECTED_N):
        raise SystemExit(f"{what}: {n} participants, configuration expects {EXPECTED_N}")
