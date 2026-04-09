"""Line-of-sight pairwise velocity PDF models.

Two implementations:
- GaussianPDF: uses first and second LOS moments.
- SkewTPDF: Azzalini & Capitanio (2003) skew-t, uses moments up to fourth order.

Both are constructed from a PairwiseVelocityMoments object. The radial-tangential
moments are projected to the line of sight internally via the general binomial
projection (los_projection.project_to_los).

Adapted from gsm/models/gaussian/ and gsm/models/skewt/.
"""

import numpy as np
from scipy import special
from scipy.stats import t as student_t
from scipy.optimize import fsolve

from .base import VelocityPDF, PairwiseVelocityMoments
from .los_projection import project_to_los


# ─── Gaussian ─────────────────────────────────────────────────────────

class GaussianPDF(VelocityPDF):
    """Gaussian LOS pairwise velocity PDF.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
        Radial-tangential moment functions.
    """

    def __init__(self, moments: PairwiseVelocityMoments):
        self._mean_los = project_to_los(moments, n=1, mode="m")
        self._c2_los = project_to_los(moments, n=2, mode="c")

    def __call__(self, v_los, r_perp, r_par):
        mean = self._mean_los(r_perp, r_par)
        var = self._c2_los(r_perp, r_par)
        safe_var = np.where(var > 0, var, 1.0)
        inv_sigma = 1.0 / np.sqrt(safe_var)
        z = (v_los - mean) * inv_sigma
        pdf = np.exp(-0.5 * z * z) * inv_sigma / np.sqrt(2.0 * np.pi)
        return np.where(var > 0, pdf, 0.0)


# ─── Skew-t ───────────────────────────────────────────────────────────

def _skewt_pdf(v, w, v_c, alpha, nu):
    """Skew-t density (Azzalini & Capitanio 2003).

    Parameters
    ----------
    v : ndarray
        Random variable.
    w : ndarray
        Scale parameter.
    v_c : ndarray
        Location parameter.
    alpha : ndarray
        Skewness parameter.
    nu : ndarray
        Degrees of freedom.
    """
    z = (v - v_c) / w
    cdf_arg = alpha * z * np.sqrt((nu + 1.0) / (z ** 2 + nu))
    return 2.0 / w * student_t.pdf(z, df=nu) * student_t.cdf(cdf_arg, df=nu + 1.0)


def _gamma1_constraint(alpha, nu, target):
    """Skewness constraint for moment matching."""
    b = np.sqrt(nu / np.pi) * special.gamma(0.5 * (nu - 1)) / special.gamma(0.5 * nu)
    delta = alpha / np.sqrt(1 + alpha ** 2)
    gamma = (
        delta * b
        * (nu * (3 - delta ** 2) / (nu - 3) - 3 * nu / (nu - 2) + 2 * delta ** 2 * b ** 2)
        * (nu / (nu - 2) - delta ** 2 * b ** 2) ** (-1.5)
    )
    return gamma - target


def _gamma2_constraint(alpha, nu, target):
    """Excess kurtosis constraint for moment matching."""
    b = np.sqrt(nu / np.pi) * special.gamma(0.5 * (nu - 1)) / special.gamma(0.5 * nu)
    delta = alpha / np.sqrt(1 + alpha ** 2)
    kurt = (
        3 * nu ** 2 / ((nu - 2) * (nu - 4))
        - 4 * delta ** 2 * b ** 2 * nu * (3 - delta ** 2) / (nu - 3)
        + 6 * delta ** 2 * b ** 2 * nu / (nu - 2)
        - 3 * delta ** 4 * b ** 4
    ) * (nu / (nu - 2) - delta ** 2 * b ** 2) ** (-2.0) - 3.0
    return kurt - target


def _moments_to_st_params(mean, std, gamma1, gamma2, p0=(-0.7, 5.0)):
    """Convert (mean, std, skewness, excess kurtosis) to skew-t parameters.

    Returns (w, v_c, alpha, nu).
    """
    def constraints(x):
        alpha, nu = x
        return (
            _gamma1_constraint(alpha, nu, gamma1),
            _gamma2_constraint(alpha, nu, gamma2),
        )

    alpha, nu = fsolve(constraints, p0, full_output=False)

    delta = alpha / np.sqrt(1 + alpha ** 2)
    b = np.sqrt(nu / np.pi) * special.gamma((nu - 1) / 2.0) / special.gamma(nu / 2.0)
    w = std / np.sqrt(nu / (nu - 2) - delta ** 2 * b ** 2)
    v_c = mean - w * delta * b
    return w, v_c, alpha, nu


class SkewTPDF(VelocityPDF):
    """Skew-t LOS pairwise velocity PDF (Azzalini & Capitanio 2003).

    Constructed from PairwiseVelocityMoments. Projects radial-tangential
    moments to the four LOS moments (mean, variance, skewness, kurtosis),
    then converts to skew-t parameters.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
        Radial-tangential moment functions.
    """

    def __init__(self, moments: PairwiseVelocityMoments):
        self._mean_los = project_to_los(moments, n=1, mode="m")
        self._c2_los = project_to_los(moments, n=2, mode="c")
        self._c3_los = project_to_los(moments, n=3, mode="c")
        self._c4_los = project_to_los(moments, n=4, mode="c")

    def _los_moments(self, r_perp, r_par):
        """Compute the four LOS moments at (r_perp, r_par)."""
        mean = self._mean_los(r_perp, r_par)
        c2 = self._c2_los(r_perp, r_par)
        c3 = self._c3_los(r_perp, r_par)
        c4 = self._c4_los(r_perp, r_par)

        std = np.sqrt(np.maximum(c2, 0.0))
        safe_c2 = np.where(c2 > 0, c2, 1.0)
        gamma1 = np.where(c2 > 0, c3 / safe_c2 ** 1.5, 0.0)
        gamma2 = np.where(c2 > 0, c4 / safe_c2 ** 2 - 3.0, 0.0)
        return mean, std, gamma1, gamma2

    def __call__(self, v_los, r_perp, r_par):
        mean, std, gamma1, gamma2 = self._los_moments(r_perp, r_par)

        mean = np.atleast_1d(np.asarray(mean, dtype=np.float64))
        std = np.atleast_1d(np.asarray(std, dtype=np.float64))
        gamma1 = np.atleast_1d(np.asarray(gamma1, dtype=np.float64))
        gamma2 = np.atleast_1d(np.asarray(gamma2, dtype=np.float64))
        v_los = np.asarray(v_los, dtype=np.float64)

        mean_f = mean.ravel()
        std_f = std.ravel()
        g1_f = gamma1.ravel()
        g2_f = gamma2.ravel()

        if mean_f.size == 1:
            # Single spatial point: return array with same shape as v_los
            if std_f[0] <= 0:
                return np.zeros_like(v_los)
            if np.abs(g1_f[0]) < 1e-8 and np.abs(g2_f[0]) < 1e-4:
                inv_s = 1.0 / std_f[0]
                z = (v_los - mean_f[0]) * inv_s
                return np.exp(-0.5 * z * z) * inv_s / np.sqrt(2.0 * np.pi)
            else:
                w, v_c, alpha, nu = _moments_to_st_params(
                    mean_f[0], std_f[0], g1_f[0], g2_f[0]
                )
                return _skewt_pdf(v_los, w, v_c, alpha, nu)

        # Multiple spatial points: ravel, loop, reshape
        out_shape = np.broadcast_shapes(v_los.shape, mean.shape)
        v_flat = np.broadcast_to(v_los, out_shape).ravel()
        mean_flat = np.broadcast_to(mean, out_shape).ravel()
        std_flat = np.broadcast_to(std, out_shape).ravel()
        g1_flat = np.broadcast_to(gamma1, out_shape).ravel()
        g2_flat = np.broadcast_to(gamma2, out_shape).ravel()

        # Group by unique (mean, std, g1, g2) to amortise fsolve calls
        params = np.column_stack([mean_flat, std_flat, g1_flat, g2_flat])
        _, inverse, counts = np.unique(
            params, axis=0, return_inverse=True, return_counts=True,
        )
        result = np.empty_like(v_flat)
        for uid in range(len(counts)):
            mask = inverse == uid
            m, s, g1, g2 = params[mask][0]
            v_sub = v_flat[mask]
            if s <= 0:
                result[mask] = 0.0
            elif np.abs(g1) < 1e-8 and np.abs(g2) < 1e-4:
                inv_s = 1.0 / s
                z = (v_sub - m) * inv_s
                result[mask] = np.exp(-0.5 * z * z) * inv_s / np.sqrt(2.0 * np.pi)
            else:
                w, v_c, alpha, nu = _moments_to_st_params(m, s, g1, g2)
                result[mask] = _skewt_pdf(v_sub, w, v_c, alpha, nu)
        return result.reshape(out_shape)
