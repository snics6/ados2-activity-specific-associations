"""Character error rate (CER) of an ASR system against the manual transcripts of the 15 labelled IDs.

Hypothesis systems (--system):
  gen2_whisper  transcripts of the earlier pipeline, read-only: data/processed/<ID>/transcripts/video{i}_whisper.json
                (scripts/transcription/whisper_transcribe.py: faster-whisper large-v3, language ja, beam 5,
                VAD off, condition_on_previous_text off, initial prompt "自閉症児童の観察のための大人と子供の会話です",
                loop filter), one file per video of the 1440x1080 camera. Word times are moved to the session
                timeline: t_session = session_start(part) + t_word (the mp3 is as long as the part's mp4 audio,
                which starts with its video).
  <name>        gen3 ASR output gen3/outputs/<ID>/asr/<ID>_<name>.json with "words": [{start, end, word}]
                on the session timeline.

Text normalisation (both sides): NFKC; manual tags removed: bare (?) (unintelligible) and (L) (S) (C) (U)
(laughing, shouting, crying, singing without words); tags with words keep the words: (? x) uncertain
hearing, (L x) laughing while saying x, (S x), (C x), (U x); punctuation, symbols and spaces removed.
Two views are scored: "surface" (the normalised characters) and "kana" (the katakana reading from MeCab with
UniDic-lite, so that spelling variants of one word, such as kanji against kana or hiragana against katakana, do not
count as errors).

Scoring:
  1. Chunks: reference utterances (all speakers) whose gaps are shorter than GAP s are merged into one chunk.
     The chunk reference is the normalised texts in order of start time; each character keeps its speaker.
  2. Each hypothesis word goes to the chunk that contains its midpoint, else to the nearest chunk within
     TOL s; the remaining words are "outside" (text where the reference has nobody speaking).
  3. Per chunk, the Levenshtein alignment (substitution, deletion and insertion cost 1 each) of reference
     and hypothesis characters gives S, D, I, and over all chunks
       CER = (S + D + I) / N        N = reference characters
     Per speaker, S and D are counted on that speaker's reference characters and an insertion is charged
     to the speaker of the previous reference character in the alignment (the next one at a chunk start).
  "clean" repeats the count on chunks without unintelligible (?) parts.

Output: gen3/outputs/evaluation/asr_<system>.tsv (one row per ID and a total row; n_chars and cer on the
surface view, kana_* on the kana view, *_sub / _del / _ins = S, D, I per reference character),
asr_<system>.json (all counts, params, provenance) and asr_<system>_chunks.jsonl (every chunk with reference,
hypothesis and counts in both views).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("pipeline", "features", "analysis", "validation", "figures")]  # release layout

from gen3_common import provenance, write_json, write_text  # noqa: E402
from gen3_paths import OUTPUTS_DIR, PROJECT_ROOT, participant_output_dir, reference_dir, select_ids  # noqa: E402

GAP = 1.0   # s, reference gaps shorter than this stay inside one chunk
TOL = 0.5   # s, a hypothesis word outside every chunk joins the nearest chunk within this distance
GEN2_DIR = PROJECT_ROOT / "data" / "processed"   # only for --system gen2_whisper (earlier transcripts; not distributed)
TAG_BARE = re.compile(r"\((?:\?|L|S|C|U)\)")
TAG_OPEN = re.compile(r"\((?:\?|L|S|C|U)\s+")
DROP = re.compile(r"[^\wー]")   # keep letters, digits, kana, kanji and the long-vowel mark ー
VIEWS = ("surface", "kana")
SPEAKERS = ("child", "adult")


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = TAG_OPEN.sub("(", TAG_BARE.sub("", t))
    return DROP.sub("", t).replace("_", "")


_TAGGER = None


def kana(text: str) -> str:
    """Katakana reading: UniDic-lite 'kana' field per word (the surface for unknown words), hiragana -> katakana."""
    global _TAGGER
    if _TAGGER is None:
        import fugashi
        import unidic_lite
        _TAGGER = fugashi.Tagger("-d " + unidic_lite.DICDIR)
    out = "".join(w.feature.kana if w.feature.kana and w.feature.kana != "*" else w.surface for w in _TAGGER(text))
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in out)


def load_reference(pid: str) -> tuple[list[dict], list[dict]]:
    ref = json.loads((reference_dir(pid) / f"{pid}_manual_labels_v1.json").read_text())
    utts = []
    for u in sorted(ref["utterances"], key=lambda u: u["start"]):
        t = normalise(u["text"])
        utts.append({"start": u["start"], "end": u["end"], "speaker": "child" if u["speaker"] == "child" else "adult",
                     "surface": t, "kana": kana(t), "unintelligible": "(?" in u["text"]})
    return utts, ref["timeline"]["parts"]


def load_gen2_whisper(pid: str, parts: list[dict]) -> tuple[list[dict], list[Path]]:
    words, files = [], []
    for p in parts:
        f = GEN2_DIR / pid / "transcripts" / f"{Path(p['file']).stem}_whisper.json"
        files.append(f)
        for s in json.loads(f.read_text())["segments"]:
            for w in s["words"]:
                words.append({"start": p["session_start"] + w["start"], "end": p["session_start"] + w["end"],
                              "word": w["word"]})
    return words, files


def load_gen3(pid: str, system: str) -> tuple[list[dict], list[Path]]:
    f = participant_output_dir(pid) / "asr" / f"{pid}_{system}.json"
    return json.loads(f.read_text())["words"], [f]


def align(ref: str, hyp: str) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment as a list of (op, i_ref, j_hyp), op in '=', 'S', 'D', 'I'."""
    n, m = len(ref), len(hyp)
    r = np.frombuffer(ref.encode("utf-32-le"), np.uint32)
    h = np.frombuffer(hyp.encode("utf-32-le"), np.uint32)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0] = np.arange(m + 1)
    j = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        # D[i, j] = min(D[i-1, j] + 1, D[i-1, j-1] + [r_i != h_j], D[i, j-1] + 1); the last term runs along
        # the row, so D[i, j] = min over k <= j of (tmp[k] + j - k) = j + cumulative min of (tmp[k] - k)
        tmp = np.empty(m + 1, np.int32)
        tmp[0] = i
        tmp[1:] = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + (h != r[i - 1]))
        D[i] = np.minimum.accumulate(tmp - j) + j
    ops, i, k = [], n, m
    while i > 0 or k > 0:
        if i > 0 and k > 0 and D[i, k] == D[i - 1, k - 1] + (r[i - 1] != h[k - 1]):
            ops.append(("=" if r[i - 1] == h[k - 1] else "S", i - 1, k - 1))
            i, k = i - 1, k - 1
        elif i > 0 and D[i, k] == D[i - 1, k] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, k - 1))
            k -= 1
    return ops[::-1]


def chunks_of(utts: list[dict]) -> list[dict]:
    chunks = []
    for u in utts:
        if chunks and u["start"] - chunks[-1]["end"] < GAP:
            c = chunks[-1]
            c["end"] = max(c["end"], u["end"])
        else:
            c = {"start": u["start"], "end": u["end"], "unintelligible": False, "hyp": [],
                 **{v: "" for v in VIEWS}, **{f"{v}_spk": [] for v in VIEWS}}
            chunks.append(c)
        for v in VIEWS:
            c[v] += u[v]
            c[f"{v}_spk"] += [u["speaker"]] * len(u[v])
        c["unintelligible"] |= u["unintelligible"]
    return chunks


def count(ref_spk: list[str], ops: list[tuple]) -> dict:
    """S, D, I and N per speaker; an insertion goes to the speaker of the previous reference character."""
    last = ref_spk[0] if ref_spk else "adult"
    per = {s: {"N": 0, "S": 0, "D": 0, "I": 0} for s in SPEAKERS}
    for op, i, _ in ops:
        if i is not None:
            last = ref_spk[i]
            per[last]["N"] += 1
        if op != "=":
            per[last][op] += 1
    return per


def score_id(pid: str, system: str) -> tuple[dict, list[dict], list[Path]]:
    utts, parts = load_reference(pid)
    words, files = load_gen2_whisper(pid, parts) if system == "gen2_whisper" else load_gen3(pid, system)
    chunks = chunks_of(utts)
    starts = np.array([c["start"] for c in chunks])
    ends = np.array([c["end"] for c in chunks])
    outside, beyond = [], []   # no reference speech nearby, inside / beyond the transcribed span
    for w in sorted(words, key=lambda w: w["start"]):
        mid = (w["start"] + w["end"]) / 2
        dist = np.maximum(starts - mid, 0) + np.maximum(mid - ends, 0)
        k = int(np.argmin(dist))
        if dist[k] <= TOL:
            chunks[k]["hyp"].append(w["word"])
        else:
            (outside if starts[0] <= mid <= ends[-1] else beyond).append(w["word"])
    cnt = {f"{v}_{sub}_{s}": {"N": 0, "S": 0, "D": 0, "I": 0}
           for v in VIEWS for sub in ("all", "clean") for s in SPEAKERS}
    records = []
    for c in chunks:
        hyp = {"surface": normalise("".join(c["hyp"]))}
        hyp["kana"] = kana(hyp["surface"])
        rec = {"pid": pid, "start": round(c["start"], 3), "end": round(c["end"], 3),
               "speakers": "+".join(sorted(set(c["surface_spk"]))), "unintelligible": c["unintelligible"]}
        for v in VIEWS:
            per = count(c[f"{v}_spk"], align(c[v], hyp[v]))
            for s in SPEAKERS:
                for sub in ("all", "clean") if not c["unintelligible"] else ("all",):
                    for x in "NSDI":
                        cnt[f"{v}_{sub}_{s}"][x] += per[s][x]
            rec[v] = {"ref": c[v], "hyp": hyp[v], **{f"{s}_{x}": per[s][x] for s in SPEAKERS for x in "NSDI"}}
        records.append(rec)
    res = {"pid": pid, "n_chunks": len(chunks), "chunk_time_s": sum(c["end"] - c["start"] for c in chunks),
           "transcribed_span_s": ends[-1] - starts[0], "outside_chars": len(normalise("".join(outside))),
           "beyond_span_chars": len(normalise("".join(beyond))),
           "prompt_echo": normalise("".join(w["word"] for w in words)).count("観察のため"), "counts": cnt}
    return res, records, files


def cer(c: dict) -> float:
    return (c["S"] + c["D"] + c["I"]) / c["N"] if c["N"] else float("nan")


def merge(cs: list[dict]) -> dict:
    return {x: sum(c[x] for c in cs) for x in "NSDI"}


HEAD = ["pid", "n_chars", "n_child", "n_adult", "cer", "cer_child", "cer_adult",
        "kana_cer", "kana_cer_child", "kana_cer_adult",
        "kana_child_sub", "kana_child_del", "kana_child_ins", "kana_adult_sub", "kana_adult_del", "kana_adult_ins",
        "clean_kana_cer_child", "clean_kana_cer_adult", "outside_chars_per_h", "beyond_span_chars", "prompt_echo"]


def row(name: str, cnt: dict, extra: list) -> list:
    sc, sa = cnt["surface_all_child"], cnt["surface_all_adult"]
    kc, ka = cnt["kana_all_child"], cnt["kana_all_adult"]
    return [name, sc["N"] + sa["N"], sc["N"], sa["N"],
            *(f"{cer(c):.3f}" for c in (merge([sc, sa]), sc, sa, merge([kc, ka]), kc, ka)),
            *(f"{c[x] / c['N']:.3f}" for c in (kc, ka) for x in "SDI"),
            f"{cer(cnt['kana_clean_child']):.3f}", f"{cer(cnt['kana_clean_adult']):.3f}", *extra]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant-id", nargs="*", help="default: the 15 labelled IDs")
    ap.add_argument("--system", default="gen2_whisper")
    ap.add_argument("--out-suffix", default="",
                    help="appended to the output name, so that an evaluation on other IDs keeps the 15-ID files")
    args = ap.parse_args()
    results, records, inputs = [], [], []
    for pid in select_ids(args.participant_id):
        res, rec, files = score_id(pid, args.system)
        results.append(res)
        records += rec
        inputs += files + [reference_dir(pid) / f"{pid}_manual_labels_v1.json"]
        print(pid, " ".join(f"{k} {cer(c):.3f}" for k, c in res["counts"].items() if "_all_" in k), flush=True)
    lines = ["\t".join(HEAD)]
    for r in results:
        lines.append("\t".join(map(str, row(r["pid"], r["counts"], [
            f"{r['outside_chars'] / (r['transcribed_span_s'] / 3600):.0f}", r["beyond_span_chars"],
            r["prompt_echo"]]))))
    total = {k: merge([r["counts"][k] for r in results]) for k in results[0]["counts"]}
    span = sum(r["transcribed_span_s"] for r in results)
    lines.append("\t".join(map(str, row("total", total, [
        f"{sum(r['outside_chars'] for r in results) / (span / 3600):.0f}",
        sum(r["beyond_span_chars"] for r in results), sum(r["prompt_echo"] for r in results)]))))
    out = OUTPUTS_DIR / "evaluation" / f"asr_{args.system}{args.out_suffix}"
    write_text(out.with_suffix(".tsv"), "\n".join(lines) + "\n")
    write_text(out.parent / f"{out.name}_chunks.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                              for r in records))
    write_json(out.with_suffix(".json"), {
        "system": args.system, "total": total, "per_id": results,
        "note": "outside_chars_per_h = hypothesis characters where the reference has nobody speaking (within "
                "the transcribed span), per hour of that span; beyond_span_chars = characters before the first "
                "or after the last reference utterance",
        "provenance": provenance(inputs, params={"gap_s": GAP, "tol_s": TOL})})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
