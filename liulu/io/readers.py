"""Readers for simulation outputs and tabulated data files.

Supported formats:
- Plain text (whitespace or comma separated)
- NumPy binary (.npy)
"""

import numpy as np


def read_columns(filename, usecols=None, skiprows=0, delimiter=None):
    """Read columnar data from a text file.

    Parameters
    ----------
    filename : str
        Path to file.
    usecols : tuple of int, optional
        Column indices to read.
    skiprows : int
        Number of header rows to skip.
    delimiter : str, optional
        Column delimiter. None = whitespace.

    Returns
    -------
    ndarray
        Data array, shape (n_rows, n_cols) or (n_rows,) if single column.
    """
    return np.loadtxt(filename, usecols=usecols, skiprows=skiprows,
                      delimiter=delimiter)


def read_xi_table(filename, r_col=0, xi_col=1, **kwargs):
    """Read a tabulated xi(r) file.

    Returns
    -------
    r : ndarray
        Separation, Mpc/h.
    xi : ndarray
        Correlation function.
    """
    data = read_columns(filename, usecols=(r_col, xi_col), **kwargs)
    return data[:, 0], data[:, 1]


def read_moments_table(filename, r_col=0, vr_col=1, sr_col=2, st_col=3,
                       gr_col=None, kr_col=None, kt_col=None, **kwargs):
    """Read a tabulated pairwise velocity moments file.

    Returns
    -------
    dict
        Keys: 'r', 'v_r', 'sigma_r', 'sigma_t', and optionally
        'gamma_r', 'kappa_r', 'kappa_t'.
    """
    cols = [r_col, vr_col, sr_col, st_col]
    opt_cols = {'gamma_r': gr_col, 'kappa_r': kr_col, 'kappa_t': kt_col}
    for key, col in opt_cols.items():
        if col is not None:
            cols.append(col)

    data = read_columns(filename, usecols=tuple(cols), **kwargs)

    result = {
        'r': data[:, 0],
        'v_r': data[:, 1],
        'sigma_r': data[:, 2],
        'sigma_t': data[:, 3],
    }

    idx = 4
    for key, col in opt_cols.items():
        if col is not None:
            result[key] = data[:, idx]
            idx += 1

    return result


def read_pk_table(filename, k_col=0, pk_col=1, **kwargs):
    """Read a tabulated P(k) file.

    Returns
    -------
    k : ndarray
        Wavenumbers, h/Mpc.
    pk : ndarray
        Power spectrum, (Mpc/h)^3.
    """
    data = read_columns(filename, usecols=(k_col, pk_col), **kwargs)
    return data[:, 0], data[:, 1]
