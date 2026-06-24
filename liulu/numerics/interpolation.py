"""Interpolation wrappers for tabulated physics inputs.

Provides log-spline and log-linear interpolators.

Out-of-range policy
-------------------
Both interpolators accept a ``fill_value`` describing what to return for
queries outside the tabulated range. It may be:

- a scalar, applied on both sides (e.g. ``0.0``);
- a 2-tuple ``(below, above)`` giving separate values for queries below the
  minimum and above the maximum abscissa;

where each side may be the string ``"edge"`` to request **constant
extrapolation** (the nearest tabulated value). For :func:`loglog_interp` the
*above* side additionally accepts ``"power"``, which continues the power law
defined by the last few tabulated points (the natural extension of a falling
``xi(r)``; avoids the large-separation bias that a hard ``xi -> 0`` truncation
introduces in the streaming integral). When a query falls outside the table a
``RuntimeWarning`` is emitted once (stable message, so it does not spam the
streaming integral), unless ``warn=False``.
"""

import warnings

import numpy as np
from scipy.interpolate import CubicSpline, interp1d


def _resolve_fill(fill_value, y):
    """Resolve a fill spec to numeric (below, above) values.

    ``"edge"`` maps to the boundary ordinate (constant extrapolation).
    Assumes ``y`` is ordered to match an ascending abscissa.
    """
    below, above = fill_value if isinstance(fill_value, tuple) else (fill_value, fill_value)
    below = float(y[0]) if isinstance(below, str) else float(below)
    above = float(y[-1]) if isinstance(above, str) else float(above)
    return below, above


def _warn_out_of_range(x_new, x_min, x_max, name):
    """Emit a stable out-of-range warning (deduplicated by Python's filter)."""
    if np.any(x_new < x_min):
        warnings.warn(
            f"{name}: query below table minimum r={x_min:.4g} Mpc/h; "
            f"extrapolating with the configured fill/edge value.",
            RuntimeWarning, stacklevel=3)
    if np.any(x_new > x_max):
        warnings.warn(
            f"{name}: query above table maximum r={x_max:.4g} Mpc/h; "
            f"extrapolating with the configured fill/edge value.",
            RuntimeWarning, stacklevel=3)


def log_linear_interp(x, y, fill_value=0.0, name="table", warn=True):
    """Log-linear interpolation: linear in log(x), linear in y.

    Handles negative y values (e.g. pairwise velocities) by interpolating
    y directly (not log(y)).

    Parameters
    ----------
    x : ndarray
        Abscissae (must be positive, ascending).
    y : ndarray
        Ordinates.
    fill_value : float or tuple
        Out-of-range policy; see the module docstring. Defaults to ``0.0``.
    name : str
        Label used in the out-of-range warning.
    warn : bool
        Whether to warn on out-of-range queries.

    Returns
    -------
    callable
        Interpolator f(x_new) -> y_new.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    below, above = _resolve_fill(fill_value, y)
    x_min, x_max = float(x[0]), float(x[-1])

    _interp = interp1d(np.log(x), y, kind='linear',
                       bounds_error=False, fill_value=(below, above))

    def interpolator(x_new):
        x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
        if warn:
            _warn_out_of_range(x_new, x_min, x_max, name)
        with np.errstate(divide='ignore', invalid='ignore'):
            result = _interp(np.log(x_new))
        # Non-positive x_new -> log is nan/-inf; treat as below-range.
        return np.where(np.isnan(result), below, result)

    return interpolator


def log_spline_interp(x, y, fill_value=0.0, name="table", warn=True):
    """Cubic spline interpolation in log(x) space.

    Parameters
    ----------
    x : ndarray
        Abscissae (must be positive, ascending).
    y : ndarray
        Ordinates.
    fill_value : float or tuple
        Out-of-range policy; see the module docstring. Defaults to ``0.0``.
    name : str
        Label used in the out-of-range warning.
    warn : bool
        Whether to warn on out-of-range queries.

    Returns
    -------
    callable
        Interpolator f(x_new) -> y_new.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    below, above = _resolve_fill(fill_value, y)
    x_min, x_max = float(x[0]), float(x[-1])

    _spline = CubicSpline(np.log(x), y, extrapolate=False)

    def interpolator(x_new):
        x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
        if warn:
            _warn_out_of_range(x_new, x_min, x_max, name)
        with np.errstate(divide='ignore', invalid='ignore'):
            result = _spline(np.log(x_new))
        # CubicSpline(extrapolate=False) yields nan outside the range (and for
        # non-positive x_new); map below/above range to the configured fills.
        result = np.where(x_new > x_max, above, result)
        result = np.where(np.isnan(result), below, result)
        return result

    return interpolator


def loglog_interp(x, y, fill_value=0.0, name="table", warn=True):
    """Power-law interpolation: linear in (log x, log y). Near-exact for the
    steeply-falling, ~power-law xi(r) of the streaming weight, where ordinary
    log-linear interpolation overestimates the convex curve between bins and
    biases the model monopole high.

    Robust to non-positive y: points with y <= 0 are excluded from the log-log
    fit, and queries beyond the positive support fall back to the configured
    fill (`fill_value` follows the same scalar / (below, above) / "edge"
    convention as :func:`log_linear_interp`). If fewer than two positive points
    exist it delegates to :func:`log_linear_interp`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pos = y > 0
    if pos.sum() < 2:
        return log_linear_interp(x, y, fill_value=fill_value, name=name, warn=warn)

    xp, yp = x[pos], y[pos]
    below_spec, above_spec = (fill_value if isinstance(fill_value, tuple)
                              else (fill_value, fill_value))
    power_tail = isinstance(above_spec, str) and above_spec.lower() == "power"
    below = float(y[0]) if isinstance(below_spec, str) else float(below_spec)
    if power_tail:
        # continue the power law of the last (up to 4) positive points
        k = min(4, xp.size)
        slope, intercept = np.polyfit(np.log(xp[-k:]), np.log(yp[-k:]), 1)
    else:
        above = float(y[-1]) if isinstance(above_spec, str) else float(above_spec)
    x_min, x_max = float(x[0]), float(x[-1])
    xp_lo, xp_hi = float(xp[0]), float(xp[-1])
    _interp = interp1d(np.log(xp), np.log(yp), kind='linear',
                       bounds_error=False, fill_value=np.nan)

    def interpolator(x_new):
        x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
        if warn:
            _warn_out_of_range(x_new, x_min, x_max, name)
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.exp(_interp(np.log(x_new)))
            # below / above the positive log-log support -> configured fills
            out = np.where(x_new < xp_lo, below, out)
            if power_tail:
                tail = np.exp(intercept + slope * np.log(x_new))
                out = np.where(x_new > xp_hi, tail, out)
            else:
                out = np.where(x_new > xp_hi, above, out)
        out = np.where(np.isfinite(out), out, 0.0)
        return out

    return interpolator
