"""Path configuration for the whole repository (measurement pipeline, features, analyses, figures and tables).

Release note (2026-10-30): in the research copy these paths pointed at fixed folders of one machine. Here every
location is derived from ONE configurable root, the environment variable ADOS_ROOT (default: <repository>/ados_root).
The user supplies the inputs under $ADOS_ROOT/inputs/ (see README.md, "Inputs"); every script writes under
$ADOS_ROOT only. The code itself (this repository) is never written to.

    $ADOS_ROOT/inputs/recordings/<ID>/video1.mp4, video2.mp4, ...   the recordings (read only)
    $ADOS_ROOT/inputs/transcripts_training/<ID>.csv                  hand transcripts that train the speech-role
                                                                     detector and the Whisper fine-tuning
    $ADOS_ROOT/inputs/transcripts_validation/<ID>.csv                hand transcripts used only for validation
    $ADOS_ROOT/inputs/task_segments.json                             hand-marked activity spans
    $ADOS_ROOT/inputs/cohort.yaml                                    participant IDs analysed (participant_ids: [...])
    $ADOS_ROOT/inputs/score_overrides.yaml                           optional corrections to the score table
    $ADOS_ROOT/inputs/analysis.yaml                                  configuration of pairs/ (see config/)
    $ADOS_ROOT/{outputs,media,work,manifest,models,logs}/            written by the measurement pipeline
    $ADOS_ROOT/analysis/                                             written by the analyses (sessions, features, results)
    $ADOS_ROOT/paper/{figures,tables}/                               written by figures/ and tables/

Use check_writable() on every output path.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
ADOS_ROOT = Path(os.environ.get("ADOS_ROOT") or (REPO_ROOT / "ados_root")).expanduser().resolve()
# The research copy kept outputs under GEN3_ROOT and some inputs under PROJECT_ROOT; both are the configurable root here.
GEN3_ROOT = ADOS_ROOT
PROJECT_ROOT = ADOS_ROOT

# --- inputs supplied by the user (read only) ---
INPUTS_DIR = ADOS_ROOT / "inputs"
# Recordings: <ID>/video{i}.mp4 (H.264 + AAC), front camera only.
PROCESSED_MEDIA_DIR = INPUTS_DIR / "recordings"
# Hand transcripts with speaker labels that train the speech-role detector and the fine-tuned Whisper.
MANUAL_TRANSCRIPT_DIR = INPUTS_DIR / "transcripts_training"
# Further hand transcripts used only to validate the measurements (never for training);
# manual_transcript_path() falls back to this folder.
MANUAL_TRANSCRIPT_DIR_V2 = INPUTS_DIR / "transcripts_validation"
TASK_SEGMENTS_JSON = INPUTS_DIR / "task_segments.json"
COHORT_YAML = INPUTS_DIR / "cohort.yaml"
SCORE_OVERRIDES_YAML = INPUTS_DIR / "score_overrides.yaml"
ANALYSIS_CONFIG = INPUTS_DIR / "analysis.yaml"

# --- code and frozen settings of this repository (read only) ---
CONFIG_DIR = REPO_ROOT / "config"
FEATURE_SET_JSON = CONFIG_DIR / "feature_set_v2.json"
PAIRS_DIR = REPO_ROOT / "pairs"              # the four pre-specified features and the statistics of the five pairs
PAIRS_SRC = PAIRS_DIR / "src"

# --- outputs (writable) ---
OUTPUTS_DIR = ADOS_ROOT / "outputs"
MEDIA_DIR = ADOS_ROOT / "media"
# Large recomputable arrays (e.g. WavLM layer features).
WORK_DIR = ADOS_ROOT / "work"
MANIFEST_DIR = ADOS_ROOT / "manifest"
MODELS_DIR = ADOS_ROOT / "models"
LOG_DIR = ADOS_ROOT / "logs"
# Analyses of the manuscript (was gen3/frontiers/work/gen3_v1 in the research copy): session files, feature tables,
# statistics, the broad set, validation and robustness results.
ANALYSIS_DIR = ADOS_ROOT / "analysis"
# Validation against the hand transcripts delivered after the analysis (headturn anchor check).
VALIDATION_TRANSCRIPTS_DIR = ANALYSIS_DIR / "validation_transcripts"
PAPER_DIR = ADOS_ROOT / "paper"
FIGURES_OUT = PAPER_DIR / "figures"
TABLES_OUT = PAPER_DIR / "tables"
WRITABLE_ROOTS = (OUTPUTS_DIR, MEDIA_DIR, WORK_DIR, MANIFEST_DIR, MODELS_DIR, LOG_DIR, ANALYSIS_DIR, PAPER_DIR)


def check_writable(path: str | Path) -> Path:
    """Return the resolved path, or raise if it is outside the output roots under ADOS_ROOT."""
    p = Path(path).resolve()
    if not any(p == r or p.is_relative_to(r) for r in WRITABLE_ROOTS):
        raise PermissionError(f"must not write outside the output folders of {ADOS_ROOT}: {p}")
    return p


def setup_runtime_env() -> None:
    """Call before importing model libraries.

    Model downloads go to $ADOS_ROOT/models/ (not ~/.cache or the cwd). The Hugging Face
    login token stays at its default place. Usage telemetry is turned off: pyannote.audio 4
    sends pipeline name, audio duration and speaker counts to its developers by default.
    Ultralytics and matplotlib keep their settings/caches under $ADOS_ROOT/models/
    (Ultralytics analytics: see gen3_visual.setup_ultralytics).
    """
    os.environ["HF_HUB_CACHE"] = str(MODELS_DIR / "huggingface")
    os.environ["TORCH_HOME"] = str(MODELS_DIR / "torch")
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # Ultralytics keeps its settings in the user's config folder by default, which other environments may share
    # (an older version resets a newer-schema file). Keep this one apart.
    os.environ["YOLO_CONFIG_DIR"] = str(MODELS_DIR / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(MODELS_DIR / "matplotlib")


def participant_ids() -> list[str]:
    """IDs that have a folder of recordings under inputs/recordings/ (all recordings processed)."""
    return sorted(p.name for p in PROCESSED_MEDIA_DIR.iterdir() if p.is_dir())


def labelled_ids() -> list[str]:
    """IDs with a training hand transcript (child / adult speaker labels): the labelled IDs."""
    return sorted(p.stem for p in MANUAL_TRANSCRIPT_DIR.glob("*.csv"))


def select_ids(participant_id: list[str] | None, all_ids: bool = False) -> list[str]:
    """--participant-id if given, else all IDs (--all), else the labelled IDs."""
    if participant_id:
        return participant_id
    return participant_ids() if all_ids else labelled_ids()


def input_videos(participant_id: str) -> list[Path]:
    """video1.mp4, video2.mp4, ... in numeric order."""
    vids = list((PROCESSED_MEDIA_DIR / participant_id).glob("video*.mp4"))
    return sorted(vids, key=lambda p: int(re.search(r"video(\d+)", p.stem).group(1)))


def manual_transcript_path(participant_id: str) -> Path:
    p = MANUAL_TRANSCRIPT_DIR / f"{participant_id}.csv"
    return p if p.exists() else MANUAL_TRANSCRIPT_DIR_V2 / f"{participant_id}.csv"


def participant_output_dir(participant_id: str) -> Path:
    return OUTPUTS_DIR / participant_id


def reference_dir(participant_id: str) -> Path:
    """Ground-truth labels converted to the session timeline."""
    return participant_output_dir(participant_id) / "reference"


def participant_media_dir(participant_id: str) -> Path:
    return MEDIA_DIR / participant_id


def participant_work_dir(participant_id: str) -> Path:
    return WORK_DIR / participant_id
