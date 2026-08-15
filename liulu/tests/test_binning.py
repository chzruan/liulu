"""Tests for bin-geometry helpers: pair-weighted bin centres and the
bin-averaged model multipoles (the estimator-consistent comparison)."""

import numpy as np
import pytest

from liulu import StreamingModel
from liulu.numerics.binning import pair_weighted_centres
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF


class TestPairWeightedCentres:
    def test_pure_geometric_weight(self):
        # f = 0 -> weight r^2: r_eff = (3/4)(hi^4-lo^4)/(hi^3-lo^3)
        edges = np.array([1.0, 2.0, 4.0, 8.0])
        got = pair_weighted_centres(edges, lambda r: np.zeros_like(r))
        lo, hi = edges[:-1], edges[1:]
        exact = 0.75 * (hi ** 4 - lo ** 4) / (hi ** 3 - lo ** 3)
        assert np.allclose(got, exact, rtol=1e-10)

    def test_power_law_boost(self):
        # f(r) = r^-2 -> weight r^2 + 1; both integrals analytic
        edges = np.array([0.5, 1.0])
        got = pair_weighted_centres(edges, lambda r: r ** -2.0)
        lo, hi = 0.5, 1.0
        num = (hi ** 4 - lo ** 4) / 4 + (hi ** 2 - lo ** 2) / 2
        den = (hi ** 3 - lo ** 3) / 3 + (hi - lo)
        assert np.allclose(got, num / den, rtol=1e-10)

    def test_steep_xi_pulls_centre_down_but_above_geo_mean(self):
        # For xi ~ r^-2 on a wide bin the boost weights small r (pulls r_eff
        # below the pure-geometric centre) while the r^2 measure keeps it
        # above the geometric mean sqrt(lo*hi).
        edges = np.array([1.0, 2.0])
        big = pair_weighted_centres(edges, lambda r: 50.0 * r ** -2.0)[0]
        geo0 = pair_weighted_centres(edges, lambda r: np.zeros_like(r))[0]
        assert big < geo0
        assert big > np.sqrt(edges[0] * edges[1])


class TestMultipolesBinned:
    def _model(self):
        import warnings
        r = np.geomspace(0.1, 200.0, 120)
        xi = TabulatedXi(r, 20.0 * r ** -1.8, tail="power")
        mom = TabulatedMoments(
            r_table=r, v_r=np.full(r.size, -100.0),
            sigma_r=np.full(r.size, 300.0), sigma_t=np.full(r.size, 250.0))
        with warnings.catch_warnings():
            # deliberately coarse n_y (smooth Gaussian case, cheap test)
            warnings.simplefilter("ignore", RuntimeWarning)
            return StreamingModel(xi, GaussianPDF(mom), aH=92.0,
                                  y_max=30.0, n_y=100, n_mu=20)

    def test_matches_fine_grid_average(self):
        model = self._model()
        edges = np.array([2.0, 3.0, 4.5])
        binned = model.multipoles_binned(edges, ell_max=2, n_sub=7)
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            ss = np.linspace(lo, hi, 41)
            mp = model.multipoles(ss, ell_max=2)
            w = ss ** 2
            for ell in (0, 2):
                ref = np.trapezoid(w * mp[ell], ss) / np.trapezoid(w, ss)
                assert binned[ell][i] == pytest.approx(ref, rel=2e-3), (
                    f"ell={ell} bin={i}")

    def test_differs_from_centre_evaluation_for_steep_multipole(self):
        # The whole point: for a steep xi_0 on a wide log bin the bin average
        # sits measurably below the geometric-centre value.
        model = self._model()
        edges = np.array([2.0, 3.2])
        binned = model.multipoles_binned(edges, ell_max=0)[0][0]
        centre = model.multipoles(np.sqrt(edges[0] * edges[1]), ell_max=0)[0][0]
        assert binned < centre
        assert abs(binned / centre - 1.0) > 0.005
