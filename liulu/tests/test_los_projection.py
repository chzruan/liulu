"""Tests for the general binomial LOS projection.

Tests at mu_r = 0 (pure tangential), mu_r = 1 (pure radial),
and mu_r = 1/sqrt(2) (45 degrees) with hand-computed expected values.
"""

import numpy as np
import pytest

from liulu.physics.base import PairwiseVelocityMoments
from liulu.physics.los_projection import project_to_los


class MockMoments(PairwiseVelocityMoments):
    """Mock moments with constant values for testing."""

    def __init__(self, v_r=-200.0, sigma_r=300.0, sigma_t=250.0,
                 gamma_r=-0.5, kappa_r=1.0, kappa_t=0.5):
        self._v_r = v_r
        self._sigma_r = sigma_r
        self._sigma_t = sigma_t
        self._gamma_r = gamma_r
        self._kappa_r = kappa_r
        self._kappa_t = kappa_t

    def m_10(self, r):
        return np.full_like(np.atleast_1d(r), self._v_r, dtype=np.float64)

    def c_20(self, r):
        return np.full_like(np.atleast_1d(r), self._sigma_r ** 2, dtype=np.float64)

    def c_02(self, r):
        return np.full_like(np.atleast_1d(r), self._sigma_t ** 2, dtype=np.float64)

    def c_30(self, r):
        return np.full_like(np.atleast_1d(r),
                            self._gamma_r * self._sigma_r ** 3, dtype=np.float64)

    def c_40(self, r):
        return np.full_like(np.atleast_1d(r),
                            (self._kappa_r + 3.0) * self._sigma_r ** 4, dtype=np.float64)

    def c_04(self, r):
        return np.full_like(np.atleast_1d(r),
                            (self._kappa_t + 3.0) * self._sigma_t ** 4, dtype=np.float64)


@pytest.fixture
def mom():
    return MockMoments()


@pytest.fixture
def r_par():
    return np.array([10.0])


@pytest.fixture
def r_perp():
    return np.array([0.0])


class TestMuZero:
    """mu_r = 0: pure tangential separation (r_par=0, r_perp=10)."""

    def test_mean(self, mom):
        mean_los = project_to_los(mom, 1, "m")
        assert mean_los(np.array([10.0]), np.array([0.0])) == pytest.approx(0.0, abs=1e-10)

    def test_variance(self, mom):
        c2_los = project_to_los(mom, 2, "c")
        expected = 250.0 ** 2
        assert c2_los(np.array([10.0]), np.array([0.0])) == pytest.approx(expected, rel=1e-10)

    def test_third_moment(self, mom):
        c3_los = project_to_los(mom, 3, "c")
        assert c3_los(np.array([10.0]), np.array([0.0])) == pytest.approx(0.0, abs=1e-10)

    def test_fourth_moment(self, mom):
        c4_los = project_to_los(mom, 4, "c")
        expected = (0.5 + 3.0) * 250.0 ** 4
        assert c4_los(np.array([10.0]), np.array([0.0])) == pytest.approx(expected, rel=1e-10)


class TestMuOne:
    """mu_r = 1: pure radial separation (r_par=10, r_perp=0.001)."""

    def test_mean(self, mom):
        mean_los = project_to_los(mom, 1, "m")
        # At r_par >> r_perp: mu ~ 1, mean ~ 1 * v_r = -200
        val = mean_los(np.array([1e-6]), np.array([10.0]))
        assert val == pytest.approx(-200.0, abs=0.1)

    def test_variance(self, mom):
        c2_los = project_to_los(mom, 2, "c")
        expected = 300.0 ** 2
        val = c2_los(np.array([1e-6]), np.array([10.0]))
        assert val == pytest.approx(expected, rel=1e-4)

    def test_third_moment(self, mom):
        c3_los = project_to_los(mom, 3, "c")
        expected = -0.5 * 300.0 ** 3
        val = c3_los(np.array([1e-6]), np.array([10.0]))
        assert val == pytest.approx(expected, rel=1e-3)


class TestMu45:
    """mu_r = 1/sqrt(2): 45-degree angle."""

    def test_mean(self, mom):
        mean_los = project_to_los(mom, 1, "m")
        r_val = 10.0
        r_perp = r_val / np.sqrt(2.0)
        r_par = r_val / np.sqrt(2.0)
        mu = 1.0 / np.sqrt(2.0)
        expected = mu * (-200.0)
        val = mean_los(np.array([r_perp]), np.array([r_par]))
        assert val == pytest.approx(expected, rel=1e-10)

    def test_variance(self, mom):
        c2_los = project_to_los(mom, 2, "c")
        r_val = 10.0
        r_perp = r_val / np.sqrt(2.0)
        r_par = r_val / np.sqrt(2.0)
        mu2 = 0.5
        expected = mu2 * 300.0 ** 2 + (1 - mu2) * 250.0 ** 2
        val = c2_los(np.array([r_perp]), np.array([r_par]))
        assert val == pytest.approx(expected, rel=1e-10)

    def test_third_moment(self, mom):
        c3_los = project_to_los(mom, 3, "c")
        r_val = 10.0
        r_perp = r_val / np.sqrt(2.0)
        r_par = r_val / np.sqrt(2.0)
        mu = 1.0 / np.sqrt(2.0)
        # C3_los = mu^3 * c_30 + 3*mu*(1-mu^2)*c_12
        # c_12 = 0 by default
        expected = mu ** 3 * (-0.5 * 300.0 ** 3)
        val = c3_los(np.array([r_perp]), np.array([r_par]))
        assert val == pytest.approx(expected, rel=1e-10)


class TestVariancePositive:
    """Check variance >= 0 for random (r_perp, r_par) samples."""

    def test_random_positive(self, mom):
        c2_los = project_to_los(mom, 2, "c")
        rng = np.random.default_rng(42)
        r_perp = rng.uniform(0.1, 100.0, size=100)
        r_par = rng.uniform(0.0, 100.0, size=100)
        var = c2_los(r_perp, r_par)
        assert np.all(var >= 0)
