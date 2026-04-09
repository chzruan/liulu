"""Bracketed root-finding wrappers.

Pure numerical routines. Used by skew-t moment matching.
Knows no physics.
"""

from scipy import optimize


def bracketed_root(f, a, b, method='brentq', **kwargs):
    """Find root of scalar function f on [a, b].

    Parameters
    ----------
    f : callable
        Scalar function.
    a, b : float
        Bracket endpoints.
    method : str
        Root-finding method: 'brentq' or 'bisect'.

    Returns
    -------
    float
        Root x such that f(x) ~ 0.
    """
    if method == 'brentq':
        return optimize.brentq(f, a, b, **kwargs)
    elif method == 'bisect':
        return optimize.bisect(f, a, b, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")
