"""First review round (December 2026): the broad set without the four manuscript features, step 1 of 3.

Writes $ADOS_ROOT/inputs/feature_set_v2_minus4.json: config/feature_set_v2.json with the four lines of the features of
source "paper" removed (and the comma left at the end of the list), every other byte unchanged. Checks the SHA-256 of
the frozen list (2440e87e...) and of the result (892b082c..., the list used in the study).
Usage: .venv-pipeline/bin/python revision/r1_minus4_featureset.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from gen3_paths import FEATURE_SET_JSON, INPUTS_DIR  # noqa: E402

FROZEN_SHA256 = "2440e87e82137160d084765952ce2f9edd72501dbdd6f97b1067d4b4be38cf8c"
MINUS4_SHA256 = "892b082ced3f03d60c6c99e711a70d6fb1c203acab2f0992d73298b71a20c344"
OUT = INPUTS_DIR / "feature_set_v2_minus4.json"


def main() -> None:
    src = FEATURE_SET_JSON.read_bytes()
    if hashlib.sha256(src).hexdigest() != FROZEN_SHA256:
        raise SystemExit(f"{FEATURE_SET_JSON} is not the frozen list")
    lines = src.split(b"\n")
    drop = [i for i, line in enumerate(lines) if b'"source": "paper"' in line]
    assert len(drop) == 4 and drop == list(range(drop[0], drop[0] + 4)), drop
    keep = lines[:drop[0]] + lines[drop[-1] + 1:]
    k = drop[0] - 1                                    # the line before the removed block ends the list now
    assert keep[drop[0]].strip().startswith(b"]") and keep[k].rstrip().endswith(b"},")
    keep[k] = keep[k].rstrip()[:-1]
    out = b"\n".join(keep)
    if hashlib.sha256(out).hexdigest() != MINUS4_SHA256:
        raise SystemExit("the result differs from the list used in the study")
    OUT.write_bytes(out)
    print("written", OUT, hashlib.sha256(out).hexdigest())


if __name__ == "__main__":
    main()
