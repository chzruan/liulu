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
of the trailing consistent-sign points (the natural extension of a falling
``xi(r)``; avoids the large-separation bias that a hard ``xi -> 0`` truncation
introduces in the streaming integral). When a query falls outside the table a
``RuntimeWarning`` is emitted once (stable message, so it does not spam the
streaming integral), unless ``warn=False``.

Non-positive ordinates and :func:`loglog_interp`
------------------------------------------------
``loglog_interp`` is a *hybrid*: it interpolates linearly in
``(log x, log y)`` only across table intervals whose **both** endpoint
ordinates are positive; any interval touching a value ``y <= 0`` is
interpolated linearly in ``(log x, y)`` instead, so tabulated negative
values (e.g. ``xi(r)`` beyond its zero crossing) and sign changes are
honoured exactly at the nodes and bridged with the correct sign in
between. It never discards or sign-flips in-range table values.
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


def _warn_out_of_range(x_new, x_min, x_max, name, above_desc=None):
    """Emit a stable out-of-range warning (deduplicated by Python's filter).

    ``above_desc`` (optional) describes what the high-side extrapolation actually
    does (e.g. ``"xi -> 0"`` or ``"a power-law tail"``), so a silent ``xi -> 0``
    truncation is distinguishable from a benign continuation in the log.
    """
    if np.any(x_new < x_min):
        warnings.warn(
            f"{name}: query below table minimum r={x_min:.4g} Mpc/h; "
            f"extrapolating with the configured fill/edge value.",
            RuntimeWarning, stacklevel=3)
    if np.any(x_new > x_max):
        how = above_desc if above_desc else "the configured fill/edge value"
        warnings.warn(
            f"{name}: query above table maximum r={x_max:.4g} Mpc/h; "
            f"extrapolating with {how}.",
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
    """Hybrid power-law interpolation. Within a table interval whose both
    endpoint ordinates are positive it is linear in (log x, log y) -- exact
    for power laws, so the steeply-falling xi(r) of the streaming weight is
    captured without the convex overestimate of log-linear interpolation.
    Any interval touching a non-positive ordinate is instead interpolated
    linearly in (log x, y), which honours tabulated negative values and sign
    changes (e.g. xi(r) beyond its zero crossing): node values are always
    reproduced exactly, whatever their sign.

    Out-of-range: `fill_value` follows the same scalar / (below, above) /
    "edge" convention as :func:`log_linear_interp`; the above side also
    accepts "power", continuing the power law of the trailing (up to 4)
    consistent-sign points -- a table ending negative yields a *decaying
    negative* tail, so a BAO-style xi -> 0^- continuation is preserved. If
    the table does not end with at least two points of consistent sign, a
    requested power tail degrades to edge extrapolation (announced with a
    RuntimeWarning).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    below_spec, above_spec = (fill_value if isinstance(fill_value, tuple)
                              else (fill_value, fill_value))
    # Validate string fill specs early so a typo fails loudly instead of being
    # silently coerced to a constant.
    if isinstance(below_spec, str) and below_spec.lower() != "edge":
        raise ValueError(f"{name}: unknown below-fill {below_spec!r}; "
                         f"expected a float or 'edge'.")
    if isinstance(above_spec, str) and above_spec.lower() not in ("edge", "power"):
        raise ValueError(f"{name}: unknown above-fill {above_spec!r}; "
                         f"expected a float, 'edge', or 'power'.")
    power_tail = isinstance(above_spec, str) and above_spec.lower() == "power"

    pos = y > 0
    t = np.log(x)
    # log-ordinates where defined; NaN elsewhere (never selected: the log-log
    # branch is taken only when both interval endpoints are positive).
    with np.errstate(divide='ignore', invalid='ignore'):
        ly = np.where(pos, np.log(np.where(pos, y, 1.0)), np.nan)

    below = float(y[0]) if isinstance(below_spec, str) else float(below_spec)

    if power_tail:
        # Length of the trailing run of consistent (non-zero) sign.
        sign_last = np.sign(y[-1])
        run = 0
        if sign_last != 0:
            same = np.sign(y[::-1]) == sign_last
            run = int(np.argmin(same)) if not same.all() else same.size
        if run >= 2:
            k = min(4, run)
            slope, intercept = np.polyfit(np.log(x[-k:]), np.log(np.abs(y[-k:])), 1)
            # A non-falling fit (e.g. an up-turning table) would make the tail
            # GROW with r and over-weight distant pairs in the (1+xi) streaming
            # integrand; force a weakly-falling tail. We clamp only the sign,
            # not the exponent, so no tracer-specific slope is baked in.
            slope = min(slope, -1e-3)
            tail_sign = float(sign_last)
            above_desc = ("a decaying negative power-law tail" if sign_last < 0
                          else "a power-law tail")
        else:
            warnings.warn(
                f"{name}: power-law tail requested but the table does not end "
                f"with two or more points of consistent sign; using edge "
                f"extrapolation above the table instead.",
                RuntimeWarning, stacklevel=2)
            power_tail = False
    if not power_tail:
        above = float(y[-1]) if isinstance(above_spec, str) else float(above_spec)
        above_desc = "xi -> 0" if above == 0.0 else "the edge value"

    x_min, x_max = float(x[0]), float(x[-1])
    n = x.size

    def interpolator(x_new):
        x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
        if warn:
            _warn_out_of_range(x_new, x_min, x_max, name, above_desc=above_desc)
        with np.errstate(divide='ignore', invalid='ignore'):
            # Non-positive x_new -> NaN abscissa, sorts past the end and is
            # overwritten by the below-range fill at the bottom.
            tn = np.log(np.where(x_new > 0, x_new, np.nan))
            i = np.clip(np.searchsorted(t, tn, side='right') - 1, 0, n - 2)
            w = (tn - t[i]) / (t[i + 1] - t[i])
            lin = y[i] + w * (y[i + 1] - y[i])
            ll = np.exp(ly[i] + w * (ly[i + 1] - ly[i]))
            out = np.where(pos[i] & pos[i + 1], ll, lin)
            if power_tail:
                tail = tail_sign * np.exp(intercept + slope * tn)
            else:
                tail = above
            out = np.where(x_new > x_max, tail, out)
            out = np.where((x_new < x_min) | ~(x_new > 0), below, out)
        return out

    return interpolator
