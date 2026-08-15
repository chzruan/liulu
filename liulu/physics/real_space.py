"""Real-space two-point correlation function xi(r) providers.

Concrete implementations of RealSpaceCorrelation:
- TabulatedXi: interpolate from simulation measurement or external file.
- LinearTheoryXi: from P_lin(k) via Hankel transform.
- HalofitXi: from Halofit/HMCode P(k) via Hankel transform.
"""

import numpy as np

from .base import RealSpaceCorrelation


class TabulatedXi(RealSpaceCorrelation):
    """Interpolate xi(r) from tabulated data.

    Parameters
    ----------
    r_table : array_like
        Separation values, Mpc/h.
    xi_table : array_like
        Correlation function values.
    interpolator : callable, optional
        Interpolation factory with signature (r, xi) -> callable.
        Defaults to log-log interpolation (:func:`numerics.loglog_interp`).
    tail : {"zero", "power"}, optional
        Large-r extrapolation above the last tabulated point (ignored when a
        custom ``interpolator`` is given). ``"zero"`` (default) sets
        ``xi -> 0``; ``"power"`` continues the power law of the trailing
        consistent-sign points -- for a table ending in the negative
        post-BAO regime this is a decaying *negative* tail (``xi -> 0^-``).
        A short table fed straight to the streaming model should use
        ``tail="power"``: the integral probes r well beyond the table, and a
        hard ``xi -> 0`` truncation biases the large-separation quadrupole.

    Notes
    -----
    Interpolation is the hybrid :func:`~liulu.numerics.interpolation.loglog_interp`:
    linear in (log r, log xi) across intervals where both tabulated values are
    positive (exact for power laws), and linear in (log r, xi) across any
    interval touching ``xi <= 0`` -- so tabulated negative values (BAO zero
    crossing, halo-exclusion dip) are honoured exactly, never bridged over or
    zeroed. The streaming integral needs ``xi`` bounded as ``r -> 0``; the
    constant edge fill below ``r_min`` guarantees this for tabulated input.
    """

    def __init__(self, r_table, xi_table, interpolator=None, tail="zero"):
        if tail not in ("zero", "power"):
            raise ValueError(f"tail must be 'zero' or 'power', got {tail!r}.")
        self._r = np.asarray(r_table, dtype=np.float64)
        self._xi = np.asarray(xi_table, dtype=np.float64)

        if interpolator is not None:
            self._interp = interpolator(self._r, self._xi)
        else:
            from ..numerics.interpolation import loglog_interp
            # Hybrid power-law interpolation: log-log across positive-positive
            # intervals (near-exact for the steeply falling xi; avoids the
            # convex overestimate of log-linear, which biased the model
            # monopole ~1.4% high) and linear-in-xi across any interval with a
            # non-positive value, so measured negative xi is honoured. Constant
            # (edge) extrapolation below r_min keeps clustering on small
            # scales; above r_max, xi -> 0 (tail="zero") or a sign-aware
            # power-law continuation (tail="power").
            high = "power" if tail == "power" else 0.0
            self._interp = loglog_interp(
                self._r, self._xi, fill_value=("edge", high),
                name="TabulatedXi xi(r)")

    def __call__(self, r):
        return self._interp(r)


class LinearTheoryXi(RealSpaceCorrelation):
    """xi(r) from linear theory power spectrum via Hankel transform.

    Parameters
    ----------
    k : array_like
        Wavenumbers, h/Mpc.
    pk : array_like
        Linear power spectrum P(k), (Mpc/h)^3.
    hankel_transform : callable, optional
        Transform function with signature (k, pk, r) -> xi.
        Defaults to numerics.hankel.pk_to_xi.
    """

    def __init__(self, k, pk, hankel_transform=None):
        self._k = np.asarray(k, dtype=np.float64)
        self._pk = np.asarray(pk, dtype=np.float64)

        if hankel_transform is not None:
            self._transform = hankel_transform
        else:
            from ..numerics.hankel import pk_to_xi
            self._transform = pk_to_xi

    def __call__(self, r):
        return self._transform(self._k, self._pk, r)


class HalofitXi(RealSpaceCorrelation):
    """xi(r) from Halofit/HMCode nonlinear P(k) via Hankel transform.

    Same interface as LinearTheoryXi but expects nonlinear P(k).
    """

    def __init__(self, k, pk_nl, hankel_transform=None):
        self._k = np.asarray(k, dtype=np.float64)
        self._pk = np.asarray(pk_nl, dtype=np.float64)

        if hankel_transform is not None:
            self._transform = hankel_transform
        else:
            from ..numerics.hankel import pk_to_xi
            self._transform = pk_to_xi

    def __call__(self, r):
        return self._transform(self._k, self._pk, r)
