"""Token times for Whisper output by dynamic time warping (DTW) of cross-attention, as in openai-whisper.

Written for gen3 after the method of openai/whisper whisper/timing.py (find_alignment; MIT licence); no code copied.

For one decoded window:
  1. Run the decoder once on the full token sequence (start-of-transcript prefix + text tokens + end) with the
     encoder output, and take the cross-attention maps of the model's alignment heads
     (generation_config.alignment_heads, pairs (layer, head); alignment_heads() covers models without a usable
     list): A_h[i, f] = attention of token i to audio frame f
     (1500 frames per 30 s window, 20 ms each); only the frames that hold audio are kept.
  2. Per head, standardise each frame column over the tokens, smooth along the frames with a median filter of
     width 7, and average the heads:  M[i, f] = mean_h median7( (A_h[i, f] - mean_i A_h[:, f]) / std_i A_h[:, f] ).
  3. DTW on the cost C = -M over the text tokens (rows) and frames (columns): the monotone path from (0, 0) to
     (n - 1, m - 1) with steps (1, 1), (1, 0), (0, 1) that minimises the summed cost:
       D[i, j] = C[i, j] + min(D[i-1, j-1], D[i-1, j], D[i, j-1])
  4. Token i starts at the first frame where the path enters row i; it ends where token i + 1 starts
     (the last text token ends where the end token starts).
Row recurrence used in step 3 (vectorised over j): with a_j = min(D[i-1, j-1], D[i-1, j]) and the running sum
S_j = Σ_{l<=j} C[i, l], unrolling the horizontal steps gives D[i, j] = S_j + min_{k<=j} (a_k - S_{k-1}).
"""

from __future__ import annotations

import numpy as np
import torch

FRAME_S = 0.02     # one encoder frame
MEDIAN_WIDTH = 7


def dtw_path(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monotone minimum-cost path through cost (n, m); returns row and column indices along the path."""
    n, m = cost.shape
    D = np.full((n, m), np.inf)
    D[0] = np.cumsum(cost[0])
    for i in range(1, n):
        a = np.empty(m)
        a[0] = D[i - 1, 0]
        a[1:] = np.minimum(D[i - 1, :-1], D[i - 1, 1:])
        S = np.cumsum(cost[i])
        S_prev = np.concatenate([[0.0], S[:-1]])
        D[i] = S + np.minimum.accumulate(a - S_prev)
    rows, cols = [n - 1], [m - 1]
    i, j = n - 1, m - 1
    while i > 0 or j > 0:
        cands = []
        if i > 0 and j > 0:
            cands.append((D[i - 1, j - 1], i - 1, j - 1))
        if i > 0:
            cands.append((D[i - 1, j], i - 1, j))
        if j > 0:
            cands.append((D[i, j - 1], i, j - 1))
        _, i, j = min(cands)
        rows.append(i)
        cols.append(j)
    return np.array(rows[::-1]), np.array(cols[::-1])


def median_filter(x: torch.Tensor, width: int) -> torch.Tensor:
    pad = width // 2
    y = torch.nn.functional.pad(x, (pad, pad), mode="reflect")
    return y.unfold(-1, width, 1).median(dim=-1).values


def alignment_heads(model) -> list[tuple[int, int]]:
    """The model's alignment heads; if they do not fit its decoder (kotoba-whisper keeps large-v3's 32-layer list
    with a 2-layer decoder), all heads of the upper half of the decoder layers (openai-whisper's default)."""
    n_layers, n_heads = model.config.decoder_layers, model.config.decoder_attention_heads
    heads = getattr(model.generation_config, "alignment_heads", None) or []
    if heads and all(layer < n_layers and head < n_heads for layer, head in heads):
        return [tuple(h) for h in heads]
    return [(layer, head) for layer in range(n_layers // 2, n_layers) for head in range(n_heads)]


@torch.inference_mode()
def token_times(model, encoder_hidden: torch.Tensor, sequences: list[list[int]], n_prefix: int,
                durations: list[float]) -> list[list[tuple[float, float]]]:
    """(start, end) in seconds from the window start for each text token of each sequence.

    sequences: full decoder inputs (prefix of n_prefix tokens, text tokens, end token).
    encoder_hidden: (B, 1500, d) encoder output of the same windows; durations: audio seconds per window.
    """
    heads = alignment_heads(model)
    lengths = [len(s) for s in sequences]
    T = max(lengths)
    pad_id = model.generation_config.eos_token_id
    ids = torch.tensor([s + [pad_id] * (T - len(s)) for s in sequences], device=encoder_hidden.device)
    mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in sequences], device=encoder_hidden.device)
    out = model.model.decoder(input_ids=ids, attention_mask=mask, encoder_hidden_states=encoder_hidden,
                              output_attentions=True, use_cache=False)
    w = torch.stack([out.cross_attentions[layer][:, head] for layer, head in heads], dim=1).float()  # B, H, T, F
    result = []
    for b, (L, dur) in enumerate(zip(lengths, durations)):
        n_text = L - n_prefix - 1
        if n_text <= 0:
            result.append([])
            continue
        frames = max(1, min(w.shape[-1], int(round(dur / FRAME_S))))
        a = w[b, :, :L, :frames]
        std, mean = torch.std_mean(a, dim=-2, keepdim=True, unbiased=False)
        a = median_filter((a - mean) / (std + 1e-8), MEDIAN_WIDTH).mean(dim=0)
        a = a[n_prefix:L].cpu().numpy()          # text tokens and the end token
        rows, cols = dtw_path(-a)
        starts = np.array([cols[np.argmax(rows == i)] for i in range(len(a))]) * FRAME_S
        result.append([(float(starts[i]), float(max(starts[i + 1], starts[i]))) for i in range(n_text)])
    return result
