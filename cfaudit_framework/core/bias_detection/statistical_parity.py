"""Statistical parity metric utilities."""
from __future__ import annotations

from typing import Any, Hashable

import numpy as np


def _positive_rate(y_pred: np.ndarray, group: np.ndarray, group_value: Hashable, positive_label: Any = 1) -> float:
    mask = group == group_value
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(y_pred[mask] == positive_label))


def statistical_parity_difference(
    y_pred,
    group,
    *,
    privileged_value: Hashable,
    unprivileged_value: Hashable,
    positive_label: Any = 1,
) -> float:
    y_pred_arr = np.asarray(y_pred)
    group_arr = np.asarray(group)

    pr_unpriv = _positive_rate(y_pred_arr, group_arr, unprivileged_value, positive_label)
    pr_priv = _positive_rate(y_pred_arr, group_arr, privileged_value, positive_label)
    return float(pr_unpriv - pr_priv)
