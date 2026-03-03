"""Equal opportunity metric utilities."""
from __future__ import annotations

from typing import Any, Hashable

import numpy as np


def _tpr(y_true: np.ndarray, y_pred: np.ndarray, group: np.ndarray, group_value: Hashable, positive_label: Any = 1) -> float:
    mask = group == group_value
    if mask.sum() == 0:
        return float("nan")
    positives = (y_true[mask] == positive_label)
    if positives.sum() == 0:
        return float("nan")
    return float(np.mean((y_pred[mask][positives]) == positive_label))


def equal_opportunity_difference(
    y_true,
    y_pred,
    group,
    *,
    privileged_value: Hashable,
    unprivileged_value: Hashable,
    positive_label: Any = 1,
) -> float:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    group_arr = np.asarray(group)

    tpr_unpriv = _tpr(y_true_arr, y_pred_arr, group_arr, unprivileged_value, positive_label)
    tpr_priv = _tpr(y_true_arr, y_pred_arr, group_arr, privileged_value, positive_label)
    return float(tpr_unpriv - tpr_priv)
