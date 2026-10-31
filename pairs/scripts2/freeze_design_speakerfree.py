#!/usr/bin/env python
"""Freeze the speaker-free design before the test is run.

Writes outputs2/design_speakerfree_frozen.json (+ a readable .md) and refuses to
overwrite an existing freeze unless --force is given.  run_exp2_speakerfree.py
will not run without a freeze whose hash matches design_speakerfree.py.

Three of the five cells use features that are not in the feature tables yet, so
their effective n cannot be counted here.  n is not part of the design hash --
it is a consequence of the data, not a choice -- so the freeze records null for
those and the runner fills them in.

    python scripts2/freeze_design_speakerfree.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src2"))

from ados_ffm.data import (  # noqa: E402
    DEFAULT_WINDOWS,
    TARGETS,
    apply_target_y,
    load_cohort,
    load_features,
    load_labels,
)
from ados_pre.confirm import required_rho  # noqa: E402
from ados_pre.design import ALPHA, N_BOOT, N_PERM  # noqa: E402
from ados_pre.design_speakerfree import (  # noqa: E402
    CELLS,
    FREEZE_JSON,
    FREEZE_MD,
    OUT_DIR,
    design_hash,
    design_payload,
)

TARGET_COLUMN = {t["name"]: t["column"] for t in TARGETS}
ARROW = {
    +1: "＋（大きいほどスコアが高い）",
    -1: "−（大きいほどスコアが低い）",
}


def effective_n(cell, dyn: pd.DataFrame, win: pd.DataFrame, lab, cohort) -> int | None:
    """Participants with both the feature and the score, or None if not extracted yet."""
    table = dyn if cell.table == "dynamics" else win
    if cell.feature not in table.columns:
        return None
    ids = {str(x) for x in cohort}
    d = table[
        (table["task_id"] == cell.task) & table["participant_id"].astype(str).isin(ids)
    ]
    x = pd.to_numeric(d[cell.feature], errors="coerce").to_numpy(dtype=float)
    y = apply_target_y(
        lab.reindex(d["participant_id"].astype(str))[TARGET_COLUMN[cell.target]]
    ).to_numpy(dtype=float)
    return int((np.isfinite(x) & np.isfinite(y)).sum())


def build_md(payload: dict, stamp: str) -> str:
    m = payload["families"]["SA"]
    n_by = payload["n_by_cell"]
    prov = payload["provenance"]
    dep = payload["dependencies"]
    lines = [
        "# 事前指定の設計（凍結）— 話者判定に依存しない版",
        "",
        f"凍結日時: {stamp}　設計ハッシュ: `{payload['design_hash']}`",
        "",
        f"この設計は `{prov['supersedes']}` を置き換える。"
        f"以下の{len(payload['cells'])}セル・符号・族分けは、結果を見た後に変更しない。",
        "",
        "## なぜ置き換えたか",
        "",
        prov["origin"],
        "",
        f"人手検証の結果: {prov['audit']}",
        "",
        "## 対象の5セル（すべて検定する）",
        "",
        "| 課題 | 特徴 | 予想する向き | 有効n | 通過に必要な \\|ρ\\| |",
        "|---|---|---|---|---|",
    ]
    for c in payload["cells"]:
        key = f"{c['target']}_{c['task']}_{c['feature']}"
        n = n_by.get(key)
        n_s = "未抽出" if n is None else str(n)
        need = "—" if n is None else f"{required_rho(n, m, ALPHA, sided=1):.3f}"
        lines.append(
            f"| {c['task']} {c['task_ja']} | {c['feature_ja']}<br>`{c['feature']}` "
            f"| {ARROW[c['sign']]} | {n_s} | {need} |"
        )
    lines += [
        "",
        "## 各セルが何に依存するか",
        "",
        "| 特徴 | 話者ラベル | 書き起こしの文字 |",
        "|---|---|---|",
    ]
    for feat, d in dep.items():
        lines.append(
            f"| `{feat}` | {'必要' if d['speaker_label'] else '**不要**'} "
            f"| {'必要' if d['transcript_text'] else '不要'} |"
        )
    lines += [
        "",
        "自動が第三者（`other`）とした区間について: " + prov["third_party"],
        "",
        "## 向きを決めた理由",
        "",
    ]
    for c in payload["cells"]:
        lines.append(
            f"- **{c['task_ja']} × {c['feature_ja']} → {c['target']}**: {c['rationale']}"
        )
    bid = payload["bid_definition"]
    gaze = payload["gaze_definition"]
    lines += [
        "",
        "## 特徴の定義（凍結）",
        "",
        "**呼びかけ語の数（1分あたり）**",
        "",
        f"- 語: {'、'.join(bid['lexicon'])}",
        f"- 除外: {bid['exclude']}",
        f"- {bid['merge_sec']} 秒以内に続く呼びかけは1回にまとめる",
        f"- 話者による絞り込み: {bid['speaker_filter']}",
        "- 課題区間の合計の長さで割る",
        "",
        "**呼びかけ直後の頭の振れ**",
        "",
        f"- 起点: {gaze['anchor']}",
        f"- 直前 {gaze['baseline_sec']} 秒を基準、直後 {gaze['response_sec']} 秒を観測窓",
        f"- 測る量: {gaze['measure']}",
        f"- 出どころ: {gaze['source']}",
        "",
        "**沈黙の割合**",
        "",
        f"- {payload['silence_definition']}",
        "",
        "## 手続き",
        "",
        f"- 主要な検定: {payload['primary_test']}（並べ替え {N_PERM} 回）",
        f"- 多重比較の補正: {payload['correction']}（SA族 {m} 本）",
        f"- 有意水準: {ALPHA}",
        f"- 区間: {payload['interval']}（ブートストラップ {N_BOOT} 回）",
        f"- 副次: {payload['secondary']}",
        f"- コホート: {payload['cohort']}",
        f"- 課題区間: {payload['task_segments']}",
        "",
        "## この設計の位置づけ",
        "",
        f"- **向きの出どころ**: {prov['directions_source']}",
        f"- **指定した組の出どころ**: {prov['pairs_source']}",
        f"- **凍結時点で既知だったこと**: {prov['what_was_known']}",
        f"- **位置づけ**: {prov['status']}",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing freeze")
    args = ap.parse_args()

    if FREEZE_JSON.exists() and not args.force:
        cur = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
        print(f"already frozen: {FREEZE_JSON}")
        print(f"  hash {cur.get('design_hash')} at {cur.get('frozen_at')}")
        if cur.get("design_hash") != design_hash():
            print(f"  WARNING: design now hashes to {design_hash()} -- they disagree")
            return 1
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dyn = load_features()
    win = pd.read_csv(DEFAULT_WINDOWS)
    win["participant_id"] = win["participant_id"].astype(str)
    lab = load_labels()
    cohort = load_cohort()

    payload = design_payload()
    payload["design_hash"] = design_hash()
    payload["frozen_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    payload["n_by_cell"] = {c.key: effective_n(c, dyn, win, lab, cohort) for c in CELLS}
    payload["required_rho_one_sided"] = {
        c.key: (
            None
            if payload["n_by_cell"][c.key] is None
            else required_rho(
                payload["n_by_cell"][c.key], payload["families"]["SA"], ALPHA, 1
            )
        )
        for c in CELLS
    }

    FREEZE_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    FREEZE_MD.write_text(build_md(payload, payload["frozen_at"]), encoding="utf-8")
    print(f"frozen: {FREEZE_JSON}")
    print(f"        {FREEZE_MD}")
    print(f"  hash {payload['design_hash']}  cells {len(CELLS)} (all tested)")
    for c in CELLS:
        n = payload["n_by_cell"][c.key]
        need = payload["required_rho_one_sided"][c.key]
        n_s = "n=未抽出" if n is None else f"n={n:>3}"
        need_s = "" if need is None else f" need|rho|>={need:.3f}"
        print(f"  task{c.task:>3} {c.feature:<32} sign{c.sign:+d} {n_s}{need_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
