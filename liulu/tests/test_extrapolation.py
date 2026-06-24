"""Tests for liulu.numerics.extrapolation.extend_table."""

import numpy as np
import pytest

from liulu.numerics.extrapolation import extend_table, _RISE_CEILING


class TestEdgeZeroFloat:
    def test_edge_both_sides(self):
        r = np.array([2.0, 4.0, 8.0]); y = np.array([3.0, 2.0, 1.0])
        re, ye = extend_table(r, y, 0.5, 32.0, low="edge", high="edge")
        assert re[0] == pytest.approx(0.5) and re[-1] == pytest.approx(32.0)
        assert ye[0] == pytest.approx(3.0)    # low edge
        assert ye[-1] == pytest.approx(1.0)   # high edge

    def test_zero_and_float_high(self):
        r = np.array([2.0, 4.0, 8.0]); y = np.array([3.0, 2.0, 1.0])
        assert extend_table(r, y, 1.0, 20.0, high="zero")[1][-1] == pytest.approx(0.0)
        assert extend_table(r, y, 1.0, 20.0, high=0.7)[1][-1] == pytest.approx(0.7)

    def test_no_padding_when_bounds_inside(self):
        r = np.array([2.0, 4.0, 8.0]); y = np.array([3.0, 2.0, 1.0])
        re, ye = extend_table(r, y, 2.0, 8.0)
        np.testing.assert_allclose(re, r); np.testing.assert_allclose(ye, y)


class TestPowerTail:
    def test_continues_power_law(self):
        r = np.geomspace(1.0, 10.0, 8); y = 3.0 * r ** -1.8
        re, ye = extend_table(r, y, 1.0, 100.0, low="edge", high="power")
        above = re > 10.0
        np.testing.assert_allclose(ye[above], 3.0 * re[above] ** -1.8, rtol=1e-6)

    def test_rising_input_is_clamped_not_growing(self):
        # an up-turning table must NOT produce a growing tail
        r = np.geomspace(1.0, 10.0, 6); y = np.array([1, 1.2, 1.5, 2.0, 2.8, 4.0])
        re, ye = extend_table(r, y, 1.0, 100.0, high="power")
        above = re > 10.0
        assert np.all(ye[above] <= y[-1] + 1e-9)         # bounded by edge
        assert np.all(np.diff(ye[above]) <= 0)           # weakly falling

    def test_power_falls_back_when_too_few_positive(self):
        r = np.array([1.0, 2.0, 4.0, 8.0]); y = np.array([-1.0, -0.5, -0.1, 0.2])
        re, ye = extend_table(r, y, 1.0, 32.0, high="power")
        assert np.all(np.isfinite(ye))
        assert ye[re > 8.0][-1] == pytest.approx(max(y[-1], 0.0))


class TestRiseTail:
    def test_rise_is_monotonic_and_capped(self):
        # variance still rising at r_max -> continue upward, but capped
        r = np.geomspace(5.0, 50.0, 8); y = 100.0 + 4.0 * r       # rising linearly
        re, ye = extend_table(r, y, 5.0, 300.0, high="rise")
        above = re > 50.0
        assert np.all(ye[above] >= y[-1] - 1e-9)                  # never drops
        assert np.all(ye[above] <= _RISE_CEILING * y[-1] + 1e-9)  # capped
        assert ye[-1] == pytest.approx(_RISE_CEILING * y[-1])     # ceiling reached far out
