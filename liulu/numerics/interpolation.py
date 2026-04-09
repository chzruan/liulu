"""Interpolation wrappers for tabulated physics inputs.

Provides log-spline and log-linear interpolators.
"""

import numpy as np
from scipy.interpolate import CubicSpline, interp1d


def log_linear_interp(x, y, fill_value=0.0):
    """Log-linear interpolation: linear in log(x), linear in y.

    Handles negative y values (e.g. pairwise velocities) by interpolating
    y directly (not log(y)).

    Parameters
    ----------
    x : ndarray
        Abscissae (must be positive).
    y : ndarray
        Ordinates.
    fill_value : float
        Value returned for extrapolation.

    Returns
    -------
    callable
        Interpolator f(x_new) -> y_new.
    """
    log_x = np.log(x)
    _interp = interp1d(log_x, y, kind='linear',
                       bounds_error=False, fill_value=fill_value)

    def interpolator(x_new):
        x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
        return _interp(np.log(x_new))

    return interpolator


def log_spline_interp(x, y, fill_value=0.0):
    """Cubic spline interpolation in log(x) space.

    Parameters
    ----------
    x : ndarray
        Abscissae (must be positive).
    y : ndarray
        Ordinates.
    fill_value : float
        Value returned for extrapolation.

    Returns
    -------
    callable
        Interpolator f(x_new) -> y_new.
    """
    log_x = np.log(x)
    _spline = CubicSpline(log_x, y, extrapolate=False)

    def interpolator(x_new):
        x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
        result = _spline(np.log(x_new))
        # Replace NaN from extrapolation with fill_value
        result = np.where(np.isnan(result), fill_value, result)
        return result

    return interpolator
