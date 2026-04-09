"""Writers for streaming model results."""

import numpy as np


def write_xi_2d(filename, s_perp, s_par, xi_s, header=""):
    """Write 2D xi^s(s_perp, s_par) to file.

    Parameters
    ----------
    filename : str
        Output path.
    s_perp : ndarray
        Unique s_perp values.
    s_par : ndarray
        Unique s_par values.
    xi_s : ndarray, shape (len(s_perp), len(s_par))
        2D correlation function.
    header : str
        Optional header string.
    """
    with open(filename, 'w') as f:
        f.write(f"# {header}\n" if header else "")
        f.write(f"# s_perp: {len(s_perp)} values from "
                f"{s_perp[0]:.4f} to {s_perp[-1]:.4f}\n")
        f.write(f"# s_par: {len(s_par)} values from "
                f"{s_par[0]:.4f} to {s_par[-1]:.4f}\n")
        f.write("# Columns: s_perp  s_par  xi_s\n")
        for i, sp in enumerate(s_perp):
            for j, sl in enumerate(s_par):
                f.write(f"{sp:12.6f} {sl:12.6f} {xi_s[i, j]:16.8e}\n")


def write_multipoles(filename, s, multipoles_dict, header=""):
    """Write multipoles to file.

    Parameters
    ----------
    filename : str
        Output path.
    s : ndarray
        Separation values.
    multipoles_dict : dict
        {ell: xi_ell(s)} dictionary.
    header : str
        Optional header string.
    """
    ells = sorted(multipoles_dict.keys())
    col_header = "s  " + "  ".join(f"xi_{ell}" for ell in ells)

    data = np.column_stack([s] + [multipoles_dict[ell] for ell in ells])
    np.savetxt(filename, data,
               header=f"{header}\n{col_header}" if header else col_header,
               fmt='%16.8e')
