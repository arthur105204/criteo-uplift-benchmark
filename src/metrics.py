"""Uplift-ranking evaluation: Qini curve, uplift curve, AUUC, uplift@K.

Qini definition: rank rows by predicted uplift score, descending. At each
prefix of size r,

    qini_gain(r) = cum_y1(r) - cum_y0(r) * cum_n1(r) / cum_n0(r)

The uplift curve instead takes the difference of the two arms' response
*rates*, scaled by prefix size:

    uplift_gain(r) = (cum_y1(r)/cum_n1(r) - cum_y0(r)/cum_n0(r)) * r

Both curves start at (0, 0) and their theoretical random-targeting reference
is the straight line from (0, 0) to (1, full_gain) -- a model beats random
targeting wherever its curve sits above that line. AUUC here means area
under the uplift curve.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import results_dir


def _sorted_arms(scores, T, Y) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(scores), kind="stable")
    return np.asarray(T)[order], np.asarray(Y)[order]


def _cumulative_arms(T: np.ndarray, Y: np.ndarray):
    is_treated = T == 1
    cum_n1 = np.cumsum(is_treated)
    cum_n0 = np.cumsum(~is_treated)
    cum_y1 = np.cumsum(is_treated * Y)
    cum_y0 = np.cumsum((~is_treated) * Y)
    return cum_n1, cum_n0, cum_y1, cum_y0


def qini_curve(scores, T, Y) -> pd.DataFrame:
    T, Y = _sorted_arms(scores, T, Y)
    n = len(T)
    cum_n1, cum_n0, cum_y1, cum_y0 = _cumulative_arms(T, Y)
    valid = cum_n0 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = cum_y1 - cum_y0 * cum_n1 / np.where(valid, cum_n0, np.nan)
    coverage = np.arange(1, n + 1) / n
    return pd.DataFrame({
        "coverage": np.concatenate([[0.0], coverage[valid]]),
        "qini_gain": np.concatenate([[0.0], gain[valid]]),
    })


def uplift_curve(scores, T, Y) -> pd.DataFrame:
    T, Y = _sorted_arms(scores, T, Y)
    n = len(T)
    cum_n1, cum_n0, cum_y1, cum_y0 = _cumulative_arms(T, Y)
    valid = (cum_n0 > 0) & (cum_n1 > 0)
    ranks = np.arange(1, n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate1 = cum_y1 / np.where(cum_n1 > 0, cum_n1, np.nan)
        rate0 = cum_y0 / np.where(cum_n0 > 0, cum_n0, np.nan)
        gain = (rate1 - rate0) * ranks
    coverage = ranks / n
    return pd.DataFrame({
        "coverage": np.concatenate([[0.0], coverage[valid]]),
        "uplift_gain": np.concatenate([[0.0], gain[valid]]),
    })


def area_under_curve(curve: pd.DataFrame, gain_col: str) -> float:
    c, g = curve["coverage"].to_numpy(), curve[gain_col].to_numpy()
    return float(np.sum(0.5 * (g[1:] + g[:-1]) * (c[1:] - c[:-1])))


def qini_score(scores, T, Y) -> float:
    return area_under_curve(qini_curve(scores, T, Y), "qini_gain")


def auuc(scores, T, Y) -> float:
    return area_under_curve(uplift_curve(scores, T, Y), "uplift_gain")


def uplift_at_k(scores, T, Y, k: float = 0.10) -> float | None:
    """Observed (rate1 - rate0) uplift within the top-k fraction targeted."""

    T, Y = _sorted_arms(scores, T, Y)
    n = len(T)
    m = max(1, int(np.ceil(k * n)))
    t_k, y_k = T[:m], Y[:m]
    n1, n0 = int((t_k == 1).sum()), int((t_k == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    return float(y_k[t_k == 1].mean() - y_k[t_k == 0].mean())


def random_targeting_ate(T, Y) -> float:
    """Population ATE -- the uplift a model would achieve on average if it
    targeted at random, used as the baseline comparator."""

    T, Y = np.asarray(T), np.asarray(Y)
    return float(Y[T == 1].mean() - Y[T == 0].mean())


def save_metrics_csv(rows: list[dict], outcome: str, filename: str = "metrics.csv") -> Path:
    """Write `rows` to results/<outcome>/metrics.csv.

    Each outcome has its own results directory (src.data.results_dir), so
    visit_experiment.ipynb and conversion_experiment.ipynb can each run in a
    separate, fresh Kaggle session without reading or clobbering the other's
    saved output.
    """

    path = results_dir(outcome) / filename
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
