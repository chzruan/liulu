"""Tests for numerical quadrature routines.

Tests on known integrals unrelated to cosmology.
"""

import numpy as np
import pytest

from liulu.numerics.quadrature import (
    gauss_kronrod, gauss_legendre, trapezoid
)


class TestGaussKronrod:

    def test_polynomial(self):
        """int_0^1 x^2 dx = 1/3"""
        result = gauss_kronrod(lambda x: x**2, 0, 1)
        assert result == pytest.approx(1.0 / 3.0, abs=1e-10)

    def test_gaussian(self):
        """int_{-inf}^{inf} exp(-x^2/2)/sqrt(2*pi) dx = 1"""
        f = lambda x: np.exp(-x**2 / 2.0) / np.sqrt(2 * np.pi)
        result = gauss_kronrod(f, -10, 10)
        assert result == pytest.approx(1.0, abs=1e-8)

    def test_sin(self):
        """int_0^pi sin(x) dx = 2"""
        result = gauss_kronrod(np.sin, 0, np.pi)
        assert result == pytest.approx(2.0, abs=1e-10)


class TestGaussLegendre:

    def test_polynomial(self):
        result = gauss_legendre(lambda x: x**2, 0, 1, n=10)
        assert result == pytest.approx(1.0 / 3.0, abs=1e-10)

    def test_gaussian(self):
        f = lambda x: np.exp(-x**2 / 2.0) / np.sqrt(2 * np.pi)
        result = gauss_legendre(f, -10, 10, n=200)
        assert result == pytest.approx(1.0, abs=1e-6)


class TestTrapezoid:

    def test_polynomial(self):
        result = trapezoid(lambda x: x**2, 0, 1, n=10000)
        assert result == pytest.approx(1.0 / 3.0, abs=1e-5)
