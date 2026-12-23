"""First review round (December 2026): activity spans for the reliability and truncation analyses.

Reads $ADOS_ROOT/inputs/task_segments.json (the hand-marked spans) and $ADOS_ROOT/inputs/analysis.yaml, and writes to
$ADOS_ROOT/inputs/:
  task_segments_r1_odd.json, task_segments_r1_even.json
      every activity's spans cut into 30-s blocks from the start of each span; odd-numbered / even-numbered blocks
  task_segments_r1_trunc.json
      activities 3, 4, 6, 7 cut to the first T s, T = max(60, the child's shortest of the four); others unchanged
  trunc_T_r1.json
      T and the four durations of each child
  analysis_r1_{odd,even,trunc}.yaml
      copies of analysis.yaml in which only task_segments and out_dir ($ADOS_ROOT/analysis/r1/<name>) are replaced
revision/r1_extract.sh then computes the paper's four features on these spans (pairs/scripts/extract_task_features.py).

Adapted on 2026-12-15 from the study's copy (r1_setup_root.py, sha256 174dfd69f21b38ca...): the study wrote these
files into a separate data root; here they go to $ADOS_ROOT/inputs/, and the configurations are copied from
analysis.yaml instead of being written out key by key. The spans are computed by the same code.
Usage: .venv-pipeline/bin/python revision/r1_setup_spans.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from gen3_paths import ANALYSIS_CONFIG, ANALYSIS_DIR, INPUTS_DIR, TASK_SEGMENTS_JSON  # noqa: E402

BLOCK = 30
ACTS4 = (3, 4, 6, 7)
T_MIN = 60


def parse(text: str) -> int:
    s = re.sub(r"[:;]+", ":", str(text).strip())
    p = s.split(":")
    if len(p) == 3 and all(x.isdigit() for x in p):
        return int(p[0]) * 3600 + int(p[1]) * 60 + int(p[2])
    if len(p) == 2 and all(x.isdigit() for x in p):
        return int(p[0]) * 60 + int(p[1])
    m = re.match(r"^\s*(\d+)分(?:(\d+)(?:秒)?)?\s*$", s)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2) or 0)
    m = re.match(r"^\s*(\d+)秒\s*$", s)
    if m:
        return int(m.group(1))
    raise ValueError(text)


def hms(t: int) -> str:
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def config_for(name: str, template: str) -> str:
    """analysis.yaml with task_segments and out_dir replaced (each key must occur once)."""
    out = template
    for key, value in (("task_segments", str(INPUTS_DIR / f"task_segments_r1_{name}.json")),
                       ("out_dir", str(ANALYSIS_DIR / "r1" / name))):
        out, n = re.subn(rf"^{key}:.*$", f"{key}: {value}", out, flags=re.M)
        if n != 1:
            raise SystemExit(f"{ANALYSIS_CONFIG}: expected one '{key}:' line, found {n}")
    return f"# first review round: '{name}' spans (revision/r1_setup_spans.py)\n" + out


def main() -> None:
    seg = json.loads(TASK_SEGMENTS_JSON.read_text(encoding="utf-8"))
    template = ANALYSIS_CONFIG.read_text(encoding="utf-8")
    odd, even, trunc, log = {}, {}, {}, {}
    for pid, rows in seg.items():
        o, e, t = [], [], []
        spans = {}
        for r in rows:
            if not str(r.get("t0", "")).strip() or not str(r.get("t1", "")).strip():
                continue
            a, b = parse(r["t0"]), parse(r["t1"])
            if b > a:
                spans.setdefault(int(r["task_id"]), []).append((a, b, r))
        # odd / even 30-s blocks, counted per activity across its spans in time order
        for tid, ss in spans.items():
            k = 0
            for a, b, r in sorted(ss, key=lambda x: x[0]):
                x = a
                while x < b:
                    y = min(x + BLOCK, b)
                    row = {"stage": r.get("stage"), "stage_ja": r.get("stage_ja"), "task_id": tid, "t0": hms(x), "t1": hms(y),
                           "note_r1": f"block {k} ({'odd' if k % 2 == 0 else 'even'})"}
                    (o if k % 2 == 0 else e).append(row)
                    k += 1
                    x = y
        # truncation of the four activities
        durs = {tid: sum(b - a for a, b, _ in spans[tid]) for tid in ACTS4 if tid in spans}
        T = max(T_MIN, min(durs.values())) if durs else None
        log[pid] = {"T": T, "durations": durs}
        for tid, ss in spans.items():
            left = T if (tid in ACTS4 and T is not None) else None
            for a, b, r in sorted(ss, key=lambda x: x[0]):
                if left is None:
                    t.append({**{k: r[k] for k in ("stage", "stage_ja", "task_id")}, "t0": hms(a), "t1": hms(b)})
                    continue
                if left <= 0:
                    break
                y = min(b, a + left)
                t.append({**{k: r[k] for k in ("stage", "stage_ja", "task_id")}, "t0": hms(a), "t1": hms(y), "note_r1": f"truncated to T={T}"})
                left -= y - a
        odd[pid], even[pid], trunc[pid] = o, e, t

    for name, doc in (("odd", odd), ("even", even), ("trunc", trunc)):
        (INPUTS_DIR / f"task_segments_r1_{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        (INPUTS_DIR / f"analysis_r1_{name}.yaml").write_text(config_for(name, template), encoding="utf-8")
    (INPUTS_DIR / "trunc_T_r1.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    Ts = [v["T"] for v in log.values() if v["T"] is not None]
    print("ok", INPUTS_DIR, "children", len(seg), "T median", sorted(Ts)[len(Ts) // 2], "T min", min(Ts), "T max", max(Ts))


if __name__ == "__main__":
    main()
