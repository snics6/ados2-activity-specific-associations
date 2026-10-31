"""Write the gen3 participant manifest for the 74-ID set (read-only probe of the input mp4s).

Outputs:
  gen3/manifest/participants.json  per-video stream facts + provenance
  gen3/manifest/participants.tsv   one line per ID
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen3_common import probe_media, provenance, write_json, write_text
from gen3_paths import MANIFEST_DIR, input_videos, manual_transcript_path, participant_ids


def main() -> None:
    rows = []
    all_inputs = []
    for pid in participant_ids():
        vids = input_videos(pid)
        all_inputs += vids
        rows.append({
            "participant_id": pid,
            "has_manual_transcript": manual_transcript_path(pid).exists(),
            "videos": [probe_media(v) for v in vids],
        })
        print(pid, len(vids), flush=True)

    write_json(MANIFEST_DIR / "participants.json", {
        "participants": rows,
        "provenance": provenance(all_inputs, params={}),
    })

    lines = ["participant_id\tn_videos\thas_manual_transcript\tvideos"]
    for r in rows:
        desc = "|".join(
            f"{v['file']}:{v['video']['width']}x{v['video']['height']}:"
            f"v{v['video']['duration']:.2f}s/a{v['audio']['duration']:.2f}s"
            for v in r["videos"]
        )
        lines.append(f"{r['participant_id']}\t{len(r['videos'])}\t{int(r['has_manual_transcript'])}\t{desc}")
    write_text(MANIFEST_DIR / "participants.tsv", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
