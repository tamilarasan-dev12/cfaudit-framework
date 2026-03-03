"""Calibration bias utilities placeholder."""
from __future__ import annotations

from typing import Any, Hashable

import numpy as np


def _mean_prob(y_prob: np.ndarray, group: np.ndarray, group_value: Hashable) -> float:
    mask = group == group_value
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(y_prob[mask]))


def calibration_bias_difference(
    y_prob,
    group,
    *,
    privileged_value: Hashable,
    unprivileged_value: Hashable,
) -> float:
    y_prob_arr = np.asarray(y_prob, dtype=float)
    group_arr = np.asarray(group)

    mp_unpriv = _mean_prob(y_prob_arr, group_arr, unprivileged_value)
    mp_priv = _mean_prob(y_prob_arr, group_arr, privileged_value)
    return float(mp_unpriv - mp_priv)
