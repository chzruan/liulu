"""Does a generalised-hyperbolic (NIG) velocity PDF beat the skew-t in the
actual streaming model for xi2? Builds a NIG-based VelocityPDF (GH with
lambda=-1/2: a normal variance-mean / Gaussian mixture, moment-matched to the
same projected LOS moments the skew-t uses) and runs liulu's StreamingModel.

Compares, in the dip region, xi2 from: measured (truth), skew-t, NIG, empirical
PDF, Gaussian.
"""
import sys
from pathlib import Path
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from liulu import StreamingModel
from liulu.physics.velocity_pdf import SkewTPDF, GaussianPDF, NIGPDF
from empirical_pdf_test import build_skewt_and_xi, EmpiricalPDF, DATA, DV, S_EDGES

Y_MAX = 30.0


def main():
    th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
    aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h
    xi_real, mm = build_skewt_and_xi(aH, Y_MAX)

    S = np.loadtxt(DATA / "xi_S024.dat")
    s_c, x2m, e2m = S[:, 0], S[:, 2], S[:, 5]
    keep = s_c <= 6.5
    s_c, x2m, e2m = s_c[keep], x2m[keep], e2m[keep]

    z = np.load(DATA / "empirical_pdf_hist.npz")
    emp = EmpiricalPDF(z["H"], z["rp_c"], z["rpar_c"], z["v_c"], DV)

    nigpdf = NIGPDF(mm)
    import warnings; warnings.simplefilter("ignore")
    # bin-averaged over the measurement's s bins (estimator-consistent)
    edges_keep = S_EDGES[: keep.sum() + 1]
    mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH, y_max=Y_MAX,
                                    n_y=600).multipoles_binned(edges_keep, ell_max=4)
    g = mk(GaussianPDF(mm)); st = mk(SkewTPDF(mm)); ni = mk(nigpdf); em = mk(emp)

    print(f"\n{'s':>6} | {'xi2_meas':>9} {'err':>6} {'gauss':>9} {'skewt':>9} {'NIG(GH)':>9} {'emp':>9}")
    for i in range(len(s_c)):
        print(f"{s_c[i]:6.2f} | {x2m[i]:9.4f} {e2m[i]:6.3f} {g[2][i]:9.4f} "
              f"{st[2][i]:9.4f} {ni[2][i]:9.4f} {em[2][i]:9.4f}")

    dip = (s_c >= 3.0) & (s_c <= 5.5)
    mf = lambda p: np.nanmedian(np.abs((p - x2m) / x2m)[dip])
    print(f"\nDip (3-5.5 Mpc/h) median |frac resid| in xi2:")
    print(f"  Gaussian={mf(g[2]):.1%}  skew-t={mf(st[2]):.1%}  NIG(GH)={mf(ni[2]):.1%}  empirical={mf(em[2]):.1%}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(s_c, s_c**2 * x2m, yerr=s_c**2 * e2m, fmt="o", ms=5, capsize=2,
                color="k", label="Measured (N-body)", zorder=5)
    ax.plot(s_c, s_c**2 * g[2], ":", lw=1.5, color="C0", label="Gaussian")
    ax.plot(s_c, s_c**2 * st[2], "--", lw=2, color="C3", label="skew-t (current)")
    ax.plot(s_c, s_c**2 * ni[2], "-", lw=2.5, color="C2", label="NIG / generalised hyperbolic")
    ax.plot(s_c, s_c**2 * em[2], "-.", lw=1.5, color="C5", label="empirical PDF")
    ax.set_xlabel(r"$s$ [Mpc/$h$]"); ax.set_ylabel(r"$s^2\,\xi_2(s)$")
    ax.set_title("Quadrupole: generalised-hyperbolic vs skew-t velocity PDF")
    ax.legend(); fig.tight_layout()
    fig.savefig("plots/nig_vs_skewt_xi2.pdf", bbox_inches="tight")
    print("Saved plots/nig_vs_skewt_xi2.pdf")


if __name__ == "__main__":
    main()
