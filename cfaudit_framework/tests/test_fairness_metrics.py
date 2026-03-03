import numpy as np

from cfaudit_framework.core.bias_detection.disparate_impact import disparate_impact
from cfaudit_framework.core.bias_detection.equal_opportunity import equal_opportunity_difference
from cfaudit_framework.core.bias_detection.statistical_parity import statistical_parity_difference


def test_statistical_parity_difference():
    y_pred = np.array([1, 1, 0, 0])
    group = np.array(["A", "A", "B", "B"])
    spd = statistical_parity_difference(y_pred, group, privileged_value="A", unprivileged_value="B", positive_label=1)
    assert spd == -1.0


def test_disparate_impact():
    y_pred = np.array([1, 1, 0, 0])
    group = np.array(["A", "A", "B", "B"])
    di = disparate_impact(y_pred, group, privileged_value="A", unprivileged_value="B", positive_label=1)
    assert di == 0.0


def test_equal_opportunity_difference():
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([1, 0, 1, 0])
    group = np.array(["A", "A", "B", "B"])
    eod = equal_opportunity_difference(y_true, y_pred, group, privileged_value="A", unprivileged_value="B", positive_label=1)
    assert eod == 0.0
