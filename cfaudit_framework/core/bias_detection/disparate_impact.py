"""Disparate impact calculation placeholder."""
from __future__ import annotations

from typing import Any, Hashable

import numpy as np

from .statistical_parity import _positive_rate


def disparate_impact(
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

    if np.isnan(pr_unpriv) or np.isnan(pr_priv) or pr_priv == 0:
        return float("nan")
    return float(pr_unpriv / pr_priv)
