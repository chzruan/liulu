"""Bin-geometry helpers for comparing smooth models with binned pair-count
estimators.

A pair-count estimator does not sample a function at the bin centre: within a
bin it reports the count-weighted average, whose effective abscissa is the
count-weighted mean separation. For a 3-D pair count the random-pair measure is
``r^2 dr`` and the data pairs add the clustering boost ``(1 + f(r))``, so the
effective abscissa is

    r_eff = int r^3 (1 + f) dr / int r^2 (1 + f) dr        (per bin)

-- the expectation value of e.g. pycorr's ``return_sep``.  For a steeply
falling ``f`` tabulated on wide bins, using the geometric bin centre instead of
``r_eff`` mis-assigns the tabulated values by O(1%) (systematically low for
convex, falling ``f``).

Pure numerics: ``f`` is an arbitrary callable; no cosmology enters.
"""

import numpy as np


def pair_weighted_centres(edges, f, n_sub=64):
    """Effective (count-weighted) abscissa of each bin of a pair-count estimator.

    Parameters
    ----------
    edges : array_like, shape (n_bins + 1,)
        Bin edges (positive, ascending).
    f : callable
        The binned function itself, ``f(r) -> ndarray`` (e.g. an interpolation
        of the measured values); enters through the pair-count weight
        ``r^2 (1 + f(r))``. Pass ``lambda r: np.zeros_like(r)`` for the pure
        geometric (random-pair) weighting.
    n_sub : int
        Gauss-Legendre nodes per bin.

    Returns
    -------
    ndarray, shape (n_bins,)
        ``r_eff`` per bin: ``int r^3 (1+f) dr / int r^2 (1+f) dr``.
    """
    edges = np.asarray(edges, dtype=np.float64)
    x, w = np.polynomial.legendre.leggauss(n_sub)
    lo, hi = edges[:-1], edges[1:]
    r = 0.5 * (hi + lo)[:, None] + 0.5 * (hi - lo)[:, None] * x[None, :]
    wt = 0.5 * (hi - lo)[:, None] * w[None, :] * r ** 2 * (1.0 + f(r))
    return (wt * r).sum(axis=1) / wt.sum(axis=1)
