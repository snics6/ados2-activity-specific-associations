"""Data for the visual panel A of the separation figure (Figure 1; make_fig_separation.py --a-data): face-embedding PCA
by person, person coverage over the session, mouth movement by who-speaks per person (the d statistic), and the
hand-label bars (speaker and times only, no text) of 20 s of a session with a hand transcript.
(Moved from a session scratchpad on 2026-10-29 so that Figure 1 can be redrawn.)

Release note (2026-10-30): the two sessions were hard-coded in the research copy; they are now required arguments.
Usage (repository root):
  python figures/sepA_data.py --pid ID --labelled-pid ID [--parts 1 2]
Output: $ADOS_ROOT/analysis/fig_separation/sepA_data.json
"""
import argparse, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))   # release layout
from gen3_paths import ANALYSIS_DIR, GEN3_ROOT, participant_output_dir
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("--pid", required=True, help="the session drawn in panel A")
_ap.add_argument("--labelled-pid", required=True, help="a session with a hand transcript (outputs/<ID>/reference/), for the label bars")
_ap.add_argument("--parts", type=int, nargs="+", default=[1, 2], help="1440x1080 parts of the session to use (the manuscript's session had two)")
_a = _ap.parse_args()
pid = _a.pid
I = np.load(GEN3_ROOT / "work" / pid / "visual" / f"{pid}_identity_v2.npz")
R = np.load(participant_output_dir(pid) / "roles" / f"{pid}_roles_v2.npz")
t_sess = R["t"]; fps = 29.97
pc, pa = R["speech_child_prob"], R["speech_adult_prob"]
out = {}
emb, ident, mouth_t, mouth_v, mouth_id = [], [], [], [], []
offset = 0.0
for part in _a.parts:
    V = np.load(GEN3_ROOT / "work" / pid / "visual" / f"{pid}_part{part}_visual.npz")
    fid = I[f"part{part}_face_identity"]; n = len(fid)
    sub = np.random.RandomState(0).choice(n, size=min(4000, n), replace=False)
    emb.append(V["face_embedding"][sub].astype(np.float32)); ident.append(fid[sub])
    ft = float(V["session_start"]) + V["face_frame"] / float(V["fps"])
    mouth_t.append(ft); mouth_v.append(I[f"part{part}_face_mouth_open"]); mouth_id.append(fid)
    if part == 1:
        out["person_cov"] = None
emb = np.concatenate(emb); ident = np.concatenate(ident)
keep = ident >= 0
X = emb[keep]; X = X / np.linalg.norm(X, axis=1, keepdims=True); mu = X.mean(0)
U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
pcs = (X - mu) @ Vt[:2].T
out["pca_x"] = pcs[:, 0].tolist(); out["pca_y"] = pcs[:, 1].tolist(); out["pca_id"] = ident[keep].astype(int).tolist()
out["pca_var"] = (S[:2] ** 2 / (S ** 2).sum()).tolist()
print("faces in PCA", keep.sum(), "identities", np.unique(ident[keep], return_counts=True), "explained", out["pca_var"])
# coverage per person per 10 s bin over the session (fraction of frames with a face of that person)
mt = np.concatenate(mouth_t); mid = np.concatenate(mouth_id); mv = np.concatenate(mouth_v)
T = float(t_sess[-1]); nb = int(T // 10) + 1
cov = {}
for p in np.unique(mid[mid >= 0]):
    h, _ = np.histogram(mt[mid == p], bins=nb, range=(0, nb * 10))
    cov[int(p)] = (h / (10 * fps)).clip(0, 1).tolist()
out["cov"] = cov; out["cov_bin_s"] = 10
print("coverage persons", {p: round(float(np.mean(v)), 3) for p, v in cov.items()})
# mouth movement (0.5-s window SD of mouth_open) per person vs who speaks (audio detector)
k = int(round(0.5 * fps))
res = {}
for p in np.unique(mid[mid >= 0]):
    sel = (mid == p) & ~np.isnan(mv)
    tp, vp = mt[sel], mv[sel]
    o = np.argsort(tp); tp, vp = tp[o], vp[o]
    fr = np.round(tp * fps).astype(int)
    series = np.full(len(t_sess), np.nan); ok = (fr >= 0) & (fr < len(t_sess)); series[fr[ok]] = vp[ok]
    # moving SD, valid if >= 60% of the window present
    n = len(series); s = np.full(n, np.nan)
    v = ~np.isnan(series); x = np.where(v, series, 0.0)
    c1 = np.convolve(x, np.ones(k), "same"); c2 = np.convolve(x * x, np.ones(k), "same"); cn = np.convolve(v.astype(float), np.ones(k), "same")
    good = cn >= 0.6 * k
    m1 = c1[good] / cn[good]; m2 = c2[good] / cn[good]
    s[good] = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
    co = (pc > 0.5) & (pa <= 0.5); ao = (pa > 0.5) & (pc <= 0.5)
    a = s[co & ~np.isnan(s)]; b = s[ao & ~np.isnan(s)]
    sd = np.nanstd(s)
    res[int(p)] = dict(child_only=float(a.mean()), adult_only=float(b.mean()), sd=float(sd), d=float((a.mean() - b.mean()) / sd), n_child=int(len(a)), n_adult=int(len(b)))
    print("person", p, res[int(p)])
out["mouth_by_speaker"] = res
# hand labels of a labelled session: 20 s of child / examiner bars (no text)
L = json.load(open(participant_output_dir(_a.labelled_pid) / "reference" / f"{_a.labelled_pid}_manual_labels_v1.json"))
utt = L["utterances"]
best = None
for t0 in range(60, 2400, 5):
    seg = [u for u in utt if u["end"] > t0 and u["start"] < t0 + 20]
    nc = sum(1 for u in seg if u["speaker"] == "child"); ne = sum(1 for u in seg if u["speaker"] == "examiner")
    if nc >= 4 and ne >= 4 and (best is None or nc + ne > best[0]):
        best = (nc + ne, t0, [(u["speaker"], u["start"], u["end"]) for u in seg])
out["labels_example"] = dict(pid=_a.labelled_pid, t0=best[1], segs=best[2])
print("label example t0", best[1], "n", best[0])
(ANALYSIS_DIR / "fig_separation").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ANALYSIS_DIR / "fig_separation" / "sepA_data.json", "w"))
print("wrote sepA_data.json")
