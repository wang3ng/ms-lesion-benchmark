"""Agreement statistics on synthetic paired values."""

from __future__ import annotations

import numpy as np
import pytest

from msbench.metrics.agreement import bland_altman, icc_two_way_absolute, summarize_agreement


def test_perfect_agreement():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s = summarize_agreement(x, x)
    assert s.n == 5
    assert s.pearson_r == pytest.approx(1.0)
    assert s.mae == pytest.approx(0.0)
    assert s.bias == pytest.approx(0.0)
    assert s.loa_low == pytest.approx(0.0)
    assert s.loa_high == pytest.approx(0.0)
    assert s.icc == pytest.approx(1.0)


def test_constant_bias():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    pred = ref + 2.0
    ba = bland_altman(ref, pred)
    assert ba.mean_diff == pytest.approx(2.0)
    assert ba.sd_diff == pytest.approx(0.0)
    s = summarize_agreement(ref, pred)
    assert s.bias == pytest.approx(2.0)
    assert s.mae == pytest.approx(2.0)
    assert s.pearson_r == pytest.approx(1.0)


def test_icc_penalizes_bias():
    ref = np.linspace(0, 10, 20)
    pred_biased = ref + 3.0
    pred_noisy = ref + np.array([(-1) ** i * 0.1 for i in range(20)])
    icc_bias = icc_two_way_absolute(ref, pred_biased)
    icc_noise = icc_two_way_absolute(ref, pred_noisy)
    assert icc_noise > icc_bias
