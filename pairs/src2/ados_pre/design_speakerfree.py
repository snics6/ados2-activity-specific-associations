"""Design round 3: the cells that do not rest on the automatic speaker labels.

A human listened to every utterance of activity 3 (55 participants, 1673
utterances) and named the speaker.  The automatic labels agree on 53.6% of
them, below the 80.1% that answering "examiner" every time would score, and
only 24.6% of the utterances called the child are the child
(outputs2/speech_audit).  Exchange-chain length is counted in changes of
speaker, so it inherits that error directly: rebuilt from the hand labels, the
activity-3 cell of the previous design turns rho = +0.356 (q = 0.012) into
-0.155 on the same 49 participants.

This design therefore keeps only quantities that a wrong speaker label cannot
move:

    activity 3   how often an attention bid is called for, and how far the
                 child's head turns right after the first one.  The bid count
                 does not ask who spoke; the head turn reads the face track and
                 the hand-marked activity boundary, and no transcript at all.
    activity 6   fraction of the activity with no voice in it.  Child and
                 examiner are merged before the fraction is taken, and segments
                 the diariser could not attribute are counted as voice too
                 (no third party is present in this material), so the speaker
                 label never enters.
    activity 7   the same.
    activity 4   unchanged from the original protocol: a pose measure.

Directions follow what each activity is meant to elicit.  Joint attention is an
adult-led demand, so a child who does not take it up leaves the examiner calling
again and turning his head less; a dyad that exchanges little leaves more of the
activity silent.

The pairs and the directions come from the protocol, not from the data: the two
joint-attention measures were named -- where the examiner bids for attention,
where the child answers -- before any correlation on them existed, and each
direction follows from what the item scores.  The same practice was applied to
activity 6, where the same directions were stated before the numbers and turned
out to be wrong; that failure is recorded rather than quietly dropped.

What differs from the earlier round, and belongs in Methods: the specification
hash was recorded *after* the correlations had been computed, because this round
began with an audit of the previous one and the audit is what produced them.
This is a specification fixed in advance, not a public preregistration.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from ados_pre.design import ALPHA, N_BOOT, N_PERM, SEED_BOOT, SEED_PERM, Cell

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs2"
FREEZE_JSON = OUT_DIR / "design_speakerfree_frozen.json"
FREEZE_MD = OUT_DIR / "design_speakerfree_frozen.md"

FAMILIES: tuple[str, ...] = ("SA",)

# Fixed here so the definition cannot drift after the fact.
BID_LEXICON = (
    "見て",
    "みて",
    "ほら",
    "ホラ",
    "こっち",
    "ここ見",
    "ここみ",
    "あれ見",
    "そっち",
    "なんだ",
    "何だ",
    "なに?",
    "何?",
    "これ?",
    "なにかな",
    "何かな",
    "うさぎ",
    "ウサギ",
)
BID_EXCLUDE_JA = (
    "直前が「て」「で」の「見て」（「押してみて」等）は呼びかけとみなさない"
)
BID_MERGE_SEC = 3.0  # bids closer than this are one bid, called repeatedly
GAZE_RESPONSE_SEC = 3.0  # window after the bid in which the head may turn
GAZE_BASELINE_SEC = 2.0  # window before the bid that sets where the head was

CELLS: tuple[Cell, ...] = (
    Cell(
        family="SA",
        task=3,
        task_ja="共同注意",
        feature="txt_attention_bid_per_min",
        feature_ja="呼びかけ語の数（1分あたり）",
        table="windows",
        target="SA",
        sign=+1,
        rationale="共同注意は大人が仕掛ける課題である。子が応じないほど検査者は"
        "呼びかけを重ねる必要があるので、呼びかけ語は多くなる。"
        "話者を問わずに語を数えるので、話者判定の誤りが入らない。"
        "生の回数ではなく1分あたりにするのは、課題長が課題によってはスコアと"
        "結びつくためである（課題6では課題長と SA が ρ=-0.307）。",
    ),
    Cell(
        family="SA",
        task=3,
        task_ja="共同注意",
        feature="ges_child_head_turn_z",
        feature_ja="呼びかけ直後の頭の振れ",
        table="windows",
        target="SA",
        sign=-1,
        rationale="共同注意の項目が採点しているのは、呼びかけに対して子が"
        "対象へ目を向けるかである。SA が高い子ほど向き直る動きが小さい。"
        "その子自身が課題中に見せる首の振れ幅で標準化するので、"
        "もともとよく動く子が反応ありになることはない。"
        "顔追跡と人手の課題区切りだけを使い、書き起こしも話者ラベルも使わない。",
    ),
    Cell(
        family="SA",
        task=6,
        task_ja="本のストーリーの説明",
        feature="dyad_silence_frac_all",
        table="dynamics",
        feature_ja="沈黙の割合",
        target="SA",
        sign=+1,
        rationale="子の自発的発話が明確に問われる課題である。やり取りが乏しいほど"
        "声の出ていない時間が長くなり、SA は高い。"
        "子と検査者を合併してから割合を取るので、両者の取り違えは値に影響しない。",
    ),
    Cell(
        family="SA",
        task=7,
        task_ja="自由遊び",
        feature="dyad_silence_frac_all",
        table="dynamics",
        feature_ja="沈黙の割合",
        target="SA",
        sign=+1,
        rationale="自由遊びでもやり取りが続くほど相互性が保たれており、"
        "声の出ていない時間は短い。課題6と同じ向きを予想する。",
    ),
    Cell(
        family="SA",
        task=4,
        task_ja="実演",
        feature="ges_child_leaning_away_per_min",
        feature_ja="子の体を引く（胴体が20度以上傾いたフレーム/分）",
        table="windows",
        target="SA",
        sign=+1,
        rationale="大人の身体的動作の指示に子が従うかを明確に見る課題。"
        "子の身体動作を代表する量であり、指示から身を引く姿勢が多いほど SA は高い。"
        "最初の設計から変えていない。姿勢追跡のみで、音声の話者判定を使わない。",
    ),
)

# What each cell needs, so a reader can check the claim that the speaker label
# is out of the loop.
DEPENDENCIES: dict[str, dict[str, bool]] = {
    "txt_attention_bid_per_min": {"speaker_label": False, "transcript_text": True},
    "ges_child_head_turn_z": {"speaker_label": False, "transcript_text": False},
    "dyad_silence_frac_all": {"speaker_label": False, "transcript_text": False},
    "ges_child_leaning_away_per_min": {
        "speaker_label": False,
        "transcript_text": False,
    },
}

PROVENANCE: dict[str, str] = {
    "date": "2026-09-16",
    "supersedes": "outputs2/design_initiator_frozen.json (protocol_initiator6)",
    "origin": "課題3の話者判定を人手で検証した結果（outputs2/speech_audit）を受けて、"
    "話者ラベルに依存する特徴をすべて外した。課題3の2セルは新設、"
    "課題6は子の発話数から沈黙の割合へ、課題7は連鎖の平均長から沈黙の割合へ、"
    "課題4は据え置き。",
    "audit": "課題3・55人・1673発話。発話単位の一致 53.6%（全て検査者と答える"
    "基準値 80.1% を下回る）、時間重み 61.9%、子の適合率 24.6%、子の再現率 64.6%、"
    "誰も話していないのに書き起こされた行 6.2%。"
    "連鎖の平均長は自動 ρ=+0.369 に対し人手 ρ=-0.074（同じ52人）。",
    "third_party": "自動が other とした区間は、課題3では95.0%（133/140）が"
    "実際には検査者か子の発話であった。課題6・7についても人手で目視確認し、"
    "第三者の発話は無く、8割が検査者・2割が子であることを確かめた。"
    "よって沈黙の割合では other も声として数える。",
    "directions_source": "向きは各課題が引き出そうとしているものから決めた。"
    "課題6の沈黙は、課題7と同じ理屈（やり取りが乏しいほど症状が重い）による。",
    "pairs_source": "課題3の2セルは、相関を1つも計算する前に、"
    "「検査者が対象への注意を呼びかける箇所」と「子がそれに反応する箇所」として"
    "名指しされた。ADOS-2 の共同注意項目が採点しているものそのものであり、"
    "指定した組も向きもプロトコルから来ていて、データから来ていない。"
    "同じ作法は課題6でも守られており、そこでは同じ向きを計算前に宣言して"
    "予想が外れ、外れたまま記録している（outputs2/design_swap/cells_other_tasks.csv）。",
    "what_was_known": "ハッシュを記録したのは、5セルの ρ を計算した後である。"
    "このラウンドが前ラウンドの監査から始まり、監査そのものが ρ を出す作業だったため。"
    "指定した組と向きが事前であることは変わらないが、"
    "「ハッシュを相関より先に記録した」とは書けない。"
    "課題6・7の沈黙の割合は、話者判定の誤りを受けないという方法上の理由で選ばれたが、"
    "選ぶ時点でその ρ は見えていた。"
    "課題3の2つの量の運用上の細部（語彙の広さ、起点、1分あたりにするか）は、"
    "4通りを比べたうえで決めた。4通りとも5セルすべてが BH を通過する"
    "（outputs2/design_swap/cells.csv）ので、この選択が結果を決めてはいない。",
    "status": "**公開の事前登録ではなく、事前に固定した仕様である。**"
    "指定した組と向きはプロトコルから決めており、データから決めていない。"
    "ただしハッシュの記録は相関の計算より後であり、コホートも前ラウンドと同一である。"
    "確認的に主張しきるには、まだ見ていない標本で検定する必要がある。"
    "この設計が加えるのは、セルが測定済みの誤りに乗っていないことの保証である。",
}


def tested_cells() -> tuple[Cell, ...]:
    return tuple(c for c in CELLS if c.sign != 0)


def design_payload() -> dict:
    return {
        "design": "speakerfree5",
        "parent_design": "protocol_initiator6",
        "cells": [asdict(c) for c in CELLS],
        "dependencies": {k: dict(v) for k, v in DEPENDENCIES.items()},
        "families": {
            f: sum(1 for c in tested_cells() if c.family == f) for f in FAMILIES
        },
        "alpha": ALPHA,
        "primary_test": "one-sided permutation test on Spearman rho, "
        "in the frozen direction of each cell",
        "correction": "Benjamini-Hochberg within family, over the tested cells only",
        "interval": "percentile bootstrap 95% CI on Spearman rho (two-sided, descriptive)",
        "secondary": "LOPO with the fold-wise sign, descriptive only, not a second test",
        "n_perm": N_PERM,
        "n_boot": N_BOOT,
        "seeds": {"perm": SEED_PERM, "boot": SEED_BOOT},
        "cohort": "configs/cohorts/features_63.yaml (n=59)",
        "task_segments": "data/task_segments.json (manual canonical)",
        "bid_definition": {
            "lexicon": list(BID_LEXICON),
            "exclude": BID_EXCLUDE_JA,
            "merge_sec": BID_MERGE_SEC,
            "speaker_filter": "none -- the speaker label is deliberately not used",
        },
        "gaze_definition": {
            "anchor": "the start of the first attention bid in the activity "
            "(not its end: a child who turns often does so while the examiner "
            "is still saying the name, and the baseline window has to sit "
            "before the bid)",
            "response_sec": GAZE_RESPONSE_SEC,
            "baseline_sec": GAZE_BASELINE_SEC,
            "measure": "max |yaw - median(yaw over the baseline)| in the response "
            "window, as a z against the same child's swings elsewhere in the activity",
            "source": "the session timeline (data/<pid>/<pid>_multimodal_session_v1.json), "
            "face role=child, 0.25 s sampling, taken over the whole session so the "
            "baseline exists when the bid opens the activity; where a frame carries "
            "two faces tracked as the child, the higher det_score wins",
        },
        "silence_definition": "1 - (union of every detected speech segment) / "
        "(total length of the activity's spans); segments the diariser left "
        "unattributed are counted as speech",
        "provenance": dict(PROVENANCE),
    }


def design_hash() -> str:
    blob = json.dumps(design_payload(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
