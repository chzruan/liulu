"""Tabulated-input extrapolation onto a wider grid for the streaming integral.

Pure numerics: extend a sampled r-function ``y(r)`` onto ``[r_lo, r_hi]``. The
streaming integral probes ``r = sqrt(s_perp^2 + y^2)`` well beyond the measured
range, so the large-r extension of the inputs has a measurable effect on the
large-separation multipoles (a naive ``xi -> 0`` truncation plus a frozen,
still-rising velocity dispersion biased the quadrupole at the largest s).

No cosmology knowledge here -- callers decide which tail is physical for which
quantity (e.g. ``"power"`` for ``xi(r)``, ``"rise"`` for the velocity variances,
``"edge"`` for the mean infall and the dimensionless shape moments).
"""

import numpy as np

# Linear "rise" continuation is clamped to this multiple of the edge value so a
# steep local slope cannot drive an unbounded extrapolation far outside the data.
_RISE_CEILING = 1.5


def extend_table(r, y, r_lo, r_hi, low="edge", high="edge", n_pad=24):
    """Extend ``(r, y)`` onto ``[r_lo, r_hi]``.

    Parameters
    ----------
    r, y : array_like
        Tabulated abscissae (positive, ascending) and ordinates.
    r_lo, r_hi : float
        Target lower/upper bounds. Padding is added only where it widens ``r``.
    low : {"edge"} or float
        Fill below ``r[0]``: the edge value (constant) or a fixed number.
    high : {"edge", "zero", "power", "rise"} or float
        Tail above ``r[-1]``:

        - ``"edge"``  -- hold the last value (mean infall, shape moments);
        - ``"zero"``  -- drop to 0;
        - a float     -- constant fill;
        - ``"power"`` -- power-law (log-log) continuation of the last (up to 4)
          positive points, with the slope clamped weakly negative so an
          up-turning table cannot grow without bound (for ``xi(r)``);
        - ``"rise"``  -- linear-in-r continuation of the last-4 slope, clamped to
          ``[y[-1], _RISE_CEILING * y[-1]]`` (for the velocity variances, which
          are still rising at ``r_max`` but must stay bounded).
    n_pad : int
        Number of padding points added per side.

    Returns
    -------
    (ndarray, ndarray)
        Extended ``(r, y)``.
    """
    r = np.asarray(r, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lo = y[0] if low == "edge" else float(low)
    rr, yy = [], []
    if r_lo < r[0]:
        rp = np.geomspace(r_lo, r[0], n_pad + 1)[:-1]
        rr.append(rp); yy.append(np.full_like(rp, lo))
    rr.append(r); yy.append(y)
    if r_hi > r[-1]:
        rp = np.geomspace(r[-1], r_hi, n_pad + 1)[1:]
        if high == "edge":
            yp = np.full_like(rp, y[-1])
        elif high == "zero":
            yp = np.zeros_like(rp)
        elif high == "power":
            yp = _power_tail(r, y, rp)
        elif high == "rise":
            slope, intercept = np.polyfit(r[-4:], y[-4:], 1)
            yp = np.clip(slope * rp + intercept, y[-1], _RISE_CEILING * y[-1])
        else:
            yp = np.full_like(rp, float(high))
        rr.append(rp); yy.append(yp)
    return np.concatenate(rr), np.concatenate(yy)


def _power_tail(r, y, rp):
    """Power-law (log-log) continuation, slope clamped weakly negative.

    Falls back to a constant edge tail if there are fewer than two positive
    trailing points to fit.
    """
    pos = y > 0
    if pos.sum() >= 4 and pos[-4:].all():
        k = 4
    elif pos[-2:].all():
        k = 2
    else:
        return np.full_like(rp, max(y[-1], 0.0))
    slope, intercept = np.polyfit(np.log(r[-k:]), np.log(y[-k:]), 1)
    slope = min(slope, -1e-3)
    return np.exp(intercept + slope * np.log(rp))
