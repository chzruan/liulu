"""Line-of-sight projection of radial-tangential pairwise velocity moments.

Projects the n-th order radial-tangential moment onto the line of sight
using the general binomial expansion:

    M_n^{los}(r_perp, r_par) = sum_{k=0}^{n} C(n,k) mu^k (1-mu^2)^{(n-k)/2}
                                 * moment(r, r_order=k, t_order=n-k)

where r = sqrt(r_perp^2 + r_par^2) and mu = r_par / r.

Adapted from gsm/moments/project_to_los.py.
"""

import numpy as np
from scipy.special import comb

from .base import PairwiseVelocityMoments


def separation_geometry(r_perp, r_par):
    """(r, mu) from transverse/parallel separations -- the shared geometric
    prelude of every LOS projection (``mu = 0`` at ``r = 0`` by convention).

    Callers evaluating several projections at the same separations can
    compute this once and pass it to each ``los_moment`` via the private
    ``_r`` / ``_mu`` keywords to avoid recomputing sqrt on large grids.
    """
    r_perp = np.atleast_1d(np.asarray(r_perp, dtype=np.float64))
    r_par = np.atleast_1d(np.asarray(r_par, dtype=np.float64))
    r = np.sqrt(r_par ** 2 + r_perp ** 2)
    mu = np.where(r > 0, r_par / r, 0.0)
    return r, mu


def project_to_los(moments: PairwiseVelocityMoments, n: int,
                   mode: str = "c"):
    """Project the n-th order r-t moment onto the line of sight.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
        Object providing ``get_moment(r, r_order, t_order, mode)``.
    n : int
        Order of the LOS moment.
    mode : str
        ``'c'`` for central moments, ``'m'`` for moments about the origin.

    Returns
    -------
    callable
        ``los_moment(r_perp, r_par) -> ndarray`` returning the projected
        n-th LOS moment.
    """

    def los_moment(r_perp, r_par, *, _r=None, _mu=None):
        if _r is None:
            r, mu = separation_geometry(r_perp, r_par)
        else:
            r, mu = _r, _mu

        result = np.zeros_like(r)
        for k in range(n + 1):
            t_order = n - k
            coeff = comb(n, k, exact=True)
            m = moments.get_moment(r, r_order=k, t_order=t_order, mode=mode)
            result = result + coeff * mu ** k * (1.0 - mu ** 2) ** (t_order / 2.0) * m

        return result

    return los_moment
