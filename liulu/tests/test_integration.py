"""End-to-end integration tests.

Sanity checks: output is not NaN, is finite, and positive at small scales.
"""

import numpy as np
import pytest

from liulu.physics.base import RealSpaceCorrelation, PairwiseVelocityMoments
from liulu.physics.velocity_pdf import GaussianPDF
from liulu.physics.cosmology import Cosmology
from liulu.model import StreamingModel


class PowerLawXi(RealSpaceCorrelation):
    """Simple power-law xi(r) = (r0/r)^gamma for testing."""

    def __init__(self, r0=5.0, gamma=1.8):
        self.r0 = r0
        self.gamma = gamma

    def __call__(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=np.float64))
        return (self.r0 / np.maximum(r, 1e-10)) ** self.gamma


class SimpleMoments(PairwiseVelocityMoments):
    """Simple constant-dispersion moments for testing."""

    def __init__(self, f, aH, xi_func, sigma_v=100.0):
        self._f = f
        self._aH = aH
        self._xi = xi_func
        self._sigma_v = sigma_v

    def m_10(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=np.float64))
        xi = self._xi(r)
        gamma_pow = 1.8
        xi_bar = 3.0 / (3.0 - gamma_pow) * xi
        return -2.0 / 3.0 * self._f * self._aH * r * xi_bar / (1.0 + xi)

    def c_20(self, r):
        return np.full_like(np.atleast_1d(r), self._sigma_v ** 2, dtype=np.float64)

    def c_02(self, r):
        return np.full_like(np.atleast_1d(r), self._sigma_v ** 2, dtype=np.float64)


class TestStreamingModelBasic:
    """Basic sanity checks for the streaming model."""

    def _make_model(self, sigma_v=100.0):
        cosmo = Cosmology(Om0=0.3, H0=70.0, z=0.5)
        xi_real = PowerLawXi()
        moments = SimpleMoments(cosmo.f(), cosmo.aH(), xi_real, sigma_v=sigma_v)
        pdf = GaussianPDF(moments)
        return StreamingModel(
            xi_real=xi_real,
            velocity_pdf=pdf,
            aH=cosmo.aH(),
            y_max=150.0,
            n_y=300,
        )

    def test_no_nans(self):
        """Output should not contain NaNs."""
        model = self._make_model()
        s = np.array([10.0, 20.0, 50.0])
        mu = np.array([0.3, 0.6, 0.9])
        xi_s = model.xi_s_smu(s, mu)
        assert not np.any(np.isnan(xi_s))

    def test_xi_s_finite(self):
        """xi^s should be finite."""
        model = self._make_model()
        s = np.array([30.0])
        mu = np.array([0.5])
        xi_s = model.xi_s_smu(s, mu)
        assert np.all(np.isfinite(xi_s))

    def test_positive_at_small_scales(self):
        """xi^s should be positive at small separations."""
        model = self._make_model()
        s = np.array([5.0])
        mu = np.array([0.1])
        xi_s = model.xi_s_smu(s, mu)
        assert xi_s[0, 0] > 0

    def test_multipoles_shape(self):
        """Multipoles should return arrays of the correct length."""
        model = self._make_model()
        s = np.linspace(10.0, 60.0, 6)
        mp = model.multipoles(s, ell_max=4)
        assert mp[0].shape == (6,)
        assert mp[2].shape == (6,)
        assert mp[4].shape == (6,)
