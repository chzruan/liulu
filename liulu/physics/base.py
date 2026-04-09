"""Abstract base classes for the physics layer.

Defines the interfaces that all physics components must implement.
"""

from abc import ABC, abstractmethod

import numpy as np
from numpy import ndarray


class RealSpaceCorrelation(ABC):
    """Real-space two-point correlation function xi(r)."""

    @abstractmethod
    def __call__(self, r: ndarray) -> ndarray:
        ...


class PairwiseVelocityMoments(ABC):
    """Radial-tangential pairwise velocity moments as functions of r.

    Naming convention
    -----------------
    - ``m_ij(r)``: moment about the origin, i-th radial order, j-th tangential order.
    - ``c_ij(r)``: central moment, i-th radial order, j-th tangential order.

    Odd tangential orders vanish by isotropy and are handled automatically.

    Required for Gaussian PDF: m_10, c_20, c_02
    Required for skew-t PDF:   additionally c_30, c_12, c_40, c_04, c_22
    """

    # ── required (Gaussian-level) ─────────────────────────────────────

    @abstractmethod
    def m_10(self, r: ndarray) -> ndarray:
        """Mean radial pairwise velocity (km/s). Negative = infall."""
        ...

    @abstractmethod
    def c_20(self, r: ndarray) -> ndarray:
        """Radial velocity variance sigma_r^2 (km/s)^2."""
        ...

    @abstractmethod
    def c_02(self, r: ndarray) -> ndarray:
        """Tangential velocity variance per component sigma_t^2 (km/s)^2."""
        ...

    # ── optional (skew-t level, defaults assume Gaussian + independent) ──

    def c_30(self, r: ndarray) -> ndarray:
        """Third radial central moment <(v_r - <v_r>)^3>."""
        return np.zeros_like(np.atleast_1d(np.asarray(r, dtype=np.float64)))

    def c_12(self, r: ndarray) -> ndarray:
        """Cross central moment <(v_r - <v_r>) v_t^2>."""
        return np.zeros_like(np.atleast_1d(np.asarray(r, dtype=np.float64)))

    def c_40(self, r: ndarray) -> ndarray:
        """Fourth radial central moment."""
        return 3.0 * self.c_20(r) ** 2

    def c_04(self, r: ndarray) -> ndarray:
        """Fourth tangential central moment."""
        return 3.0 * self.c_02(r) ** 2

    def c_22(self, r: ndarray) -> ndarray:
        """Cross central moment <(v_r - <v_r>)^2 v_t^2>."""
        return self.c_20(r) * self.c_02(r)

    # ── dispatcher ────────────────────────────────────────────────────

    def get_moment(self, r: ndarray, r_order: int, t_order: int,
                   mode: str) -> ndarray:
        """Retrieve a moment by radial/tangential order.

        Parameters
        ----------
        r : ndarray
            Pair separation.
        r_order, t_order : int
            Radial and tangential orders.
        mode : str
            ``'m'`` for moments about the origin, ``'c'`` for central moments.
        """
        r = np.atleast_1d(np.asarray(r, dtype=np.float64))
        if t_order % 2 != 0:
            return np.zeros_like(r)
        if r_order == 0 and t_order == 0:
            return np.ones_like(r)
        if mode == "c" and r_order + t_order == 1:
            return np.zeros_like(r)
        return getattr(self, f"{mode}_{r_order}{t_order}")(r)


class VelocityPDF(ABC):
    """Line-of-sight pairwise velocity PDF P(v_los | r_perp, r_par)."""

    @abstractmethod
    def __call__(self, v_los: ndarray, r_perp: ndarray,
                 r_par: ndarray) -> ndarray:
        """Evaluate the PDF.

        Parameters
        ----------
        v_los : ndarray
            Line-of-sight pairwise velocity (km/s).
        r_perp : ndarray
            Transverse pair separation (Mpc/h).
        r_par : ndarray
            Parallel pair separation (Mpc/h), non-negative.

        Returns
        -------
        ndarray
            PDF values, (km/s)^{-1}.
        """
        ...
