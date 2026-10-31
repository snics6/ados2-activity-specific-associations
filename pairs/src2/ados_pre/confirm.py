"""Statistics for the pre-specified cells.

Primary test: one-sided permutation on Spearman rho, in the cell's frozen
direction.  Everything else here (bootstrap interval, LOPO sign check) is
descriptive and must not be counted as an extra test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ados_ffm.data import TARGETS, apply_target_y
from ados_pre.design import Cell

TARGET_COLUMN = {t["name"]: t["column"] for t in TARGETS}


def cell_xy(
    cell: Cell,
    dyn: pd.DataFrame,
    win: pd.DataFrame,
    lab: pd.DataFrame,
    cohort: list[str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Participants with both the feature and the score for this cell."""
    table = dyn if cell.table == "dynamics" else win
    ids = {str(x) for x in cohort}
    d = table[
        (table["task_id"] == cell.task) & table["participant_id"].astype(str).isin(ids)
    ]
    if cell.feature not in d.columns:
        raise KeyError(f"{cell.feature} not in the {cell.table} table")
    pids = d["participant_id"].astype(str)
    x = pd.to_numeric(d[cell.feature], errors="coerce").to_numpy(dtype=float)
    y = apply_target_y(lab.reindex(pids)[TARGET_COLUMN[cell.target]]).to_numpy(
        dtype=float
    )
    ok = np.isfinite(x) & np.isfinite(y)
    return pids.to_numpy()[ok].tolist(), x[ok], y[ok]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.spearmanr(x, y).statistic)


def perm_test_one_sided(
    x: np.ndarray,
    y: np.ndarray,
    sign: int,
    n_perm: int,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    """Permute the score; count nulls at least as extreme in the frozen direction.

    Spearman with ties equals Pearson on midranks, so the null is built on ranks.
    """
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rho = spearman(x, y)
    rng = np.random.default_rng(seed)
    perms = np.empty((n_perm, len(ry)), dtype=float)
    for i in range(n_perm):
        perms[i] = rng.permutation(ry)
    xc = rx - rx.mean()
    pc = perms - perms.mean(axis=1, keepdims=True)
    denom = np.sqrt((pc**2).sum(axis=1) * (xc**2).sum())
    null = (pc @ xc) / denom
    n_ge = int((sign * null >= sign * rho - 1e-12).sum())
    p = (1.0 + n_ge) / (n_perm + 1.0)
    return rho, p, null


def boot_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float, int]:
    """Percentile bootstrap interval on Spearman rho (two-sided, descriptive)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if np.unique(xb).size < 3 or np.unique(yb).size < 3:
            continue
        out[b] = stats.spearmanr(xb, yb).statistic
    out = out[np.isfinite(out)]
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), int(out.size)


def lopo_sign_check(
    x: np.ndarray, y: np.ndarray, prereg_sign: int
) -> tuple[float, float]:
    """Leave-one-participant-out with the fold-wise sign, as in outputs/exp2.

    The feature is fixed here, so this only asks whether the direction is stable
    across folds.  Returns (rho of the LOPO prediction, fraction of folds whose
    training sign matched the pre-registered one).
    """
    n = len(x)
    pred = np.empty(n, dtype=float)
    signs = np.empty(n, dtype=float)
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        r = stats.spearmanr(x[m], y[m]).statistic
        s = 1.0 if (np.isfinite(r) and r >= 0) else -1.0
        signs[i] = s
        pred[i] = s * x[i]
    return spearman(pred, y), float((signs == prereg_sign).mean())


def required_rho(n: int, m: int, alpha: float, sided: int) -> float:
    """|rho| the strongest cell in a family of m needs to clear BH at alpha."""
    a = alpha / m
    t = stats.t.isf(a if sided == 1 else a / 2, n - 2)
    return float(t / np.sqrt(n - 2 + t * t))
