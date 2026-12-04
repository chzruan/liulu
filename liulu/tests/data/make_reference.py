"""Regenerate the stored-reference multipoles for test_reference.py.

Run only when an *intentional* physics/numerics change invalidates the
reference (and say so in the commit message):

    micromamba run -n cosemu python liulu/tests/data/make_reference.py
"""

import os

import numpy as np


def reference_setup():
    """The deterministic synthetic model shared by generator and test."""
    from liulu import (StreamingModel, TabulatedXi, TabulatedMoments,
                       GaussianPDF, SkewTPDF, NormInvGaussPDF)

    r = np.geomspace(0.1, 250.0, 160)
    xi = TabulatedXi(r, 20.0 * r ** -1.8, tail="power")
    moments = TabulatedMoments(
        r_table=r,
        v_r=-120.0 * r / (r + 5.0),
        sigma_r=350.0 + 100.0 * np.exp(-r / 30.0),
        sigma_t=300.0 + 80.0 * np.exp(-r / 30.0),
        gamma_r=-0.5 * np.exp(-r / 40.0),
        kappa_r=2.0 * np.exp(-r / 30.0),
        kappa_t=1.0 * np.exp(-r / 30.0),
    )
    s = np.array([3.0, 8.0, 20.0, 45.0, 90.0])
    models = {
        "gauss": StreamingModel(xi, GaussianPDF(moments), aH=92.0, n_mu=60),
        "skewt": StreamingModel(xi, SkewTPDF(moments), aH=92.0, n_mu=60),
        "norminvgauss": StreamingModel(xi, NormInvGaussPDF(moments),
                                       aH=92.0, n_mu=60),
    }
    return s, models


def main():
    import warnings
    warnings.simplefilter("ignore")
    s, models = reference_setup()
    out = {"s": s}
    for name, model in models.items():
        mp = model.multipoles(s, ell_max=4)
        for ell in (0, 2, 4):
            out[f"{name}_xi{ell}"] = mp[ell]
    path = os.path.join(os.path.dirname(__file__), "reference_multipoles.npz")
    np.savez(path, **out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
