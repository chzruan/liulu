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


class TestKaiserLimit:
    """Quantitative correctness anchor: recover the linear Kaiser limit.

    In the linear, coherent-infall limit (small clustering, mean pairwise
    velocity from linear theory v_r = -2/3 f aH r xibar/(1+xi), vanishing
    velocity dispersion) the streaming-model multipoles must reduce to the
    O(f) Kaiser/Hamilton prediction. For a power law xi(r) = (r0/r)^gamma the
    volume average is xibar = 3/(3-gamma) * xi, so the ratios are analytic and
    scale-independent:

        xi0^s / xi = 1 + 2f/3
        xi2^s / xi = (4f/3) * (1 - xibar/xi) = (4f/3) * (1 - 3/(3-gamma))
        xi4^s / xi ~ 0

    Note: the O(f^2) Kaiser terms (the f^2/5 in the monopole, 4f^2/7 in the
    quadrupole, and the entire 8f^2/35 hexadecapole) are sourced by the
    SCALE-DEPENDENT linear-theory velocity dispersions sigma_r(r), sigma_t(r),
    which are not provided here (see plan.md "As-built addendum"). With a small
    constant dispersion they vanish, so this test pins the coherent-flow
    physics, the aH Jacobian, the LOS projection, and the (2l+1) multipole
    normalisation against analytic values.
    """

    def test_recovers_linear_kaiser_multipoles(self):
        cosmo = Cosmology(Om0=0.3, H0=70.0, z=0.5)
        f, aH = cosmo.f(), cosmo.aH()
        xi_real = PowerLawXi(r0=5.0, gamma=1.8)
        # small dispersion -> isolate the O(f) coherent-infall limit
        moments = SimpleMoments(f, aH, xi_real, sigma_v=30.0)
        model = StreamingModel(
            xi_real=xi_real, velocity_pdf=GaussianPDF(moments),
            aH=aH, y_max=120.0, n_y=1500, n_mu=60,
        )

        s = np.array([40.0, 60.0, 80.0])
        xi_s = xi_real(s)
        mp = model.multipoles(s, ell_max=4)

        xibar_ratio = 3.0 / (3.0 - 1.8)          # = 2.5
        target0 = 1.0 + 2.0 * f / 3.0
        target2 = (4.0 * f / 3.0) * (1.0 - xibar_ratio)

        ratio0 = mp[0] / xi_s
        ratio2 = mp[2] / xi_s
        ratio4 = mp[4] / xi_s

        np.testing.assert_allclose(ratio0, target0, rtol=0.01)
        np.testing.assert_allclose(ratio2, target2, rtol=0.02)
        # hexadecapole is O(f^2): negligible without scale-dependent dispersion
        assert np.all(np.abs(ratio4) < 0.1 * abs(target0))
