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
from scipy.special import kv
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from liulu import StreamingModel
from liulu.physics.base import VelocityPDF
from liulu.physics.los_projection import project_to_los
from liulu.physics.velocity_pdf import SkewTPDF, GaussianPDF
from empirical_pdf_test import build_skewt_and_xi, EmpiricalPDF, DATA, DV
from pdf_bakeoff import gh_pdf

Y_MAX = 30.0


class NIGPDF(VelocityPDF):
    """GH(lambda=-1/2) LOS velocity PDF, moment-matched per (r_perp,r_par);
    Gaussian fallback where the (skew,kurt) are outside the NIG domain."""

    def __init__(self, moments):
        self._mean = project_to_los(moments, 1, "m")
        self._c2 = project_to_los(moments, 2, "c")
        self._c3 = project_to_los(moments, 3, "c")
        self._c4 = project_to_los(moments, 4, "c")
        self.fallback_frac = None

    def __call__(self, v_los, r_perp, r_par):
        v_los, r_perp, r_par = np.broadcast_arrays(
            np.asarray(v_los, float), np.asarray(r_perp, float), np.asarray(r_par, float))
        mean = self._mean(r_perp, r_par); c2 = self._c2(r_perp, r_par)
        c3 = self._c3(r_perp, r_par); c4 = self._c4(r_perp, r_par)
        safe = np.where(c2 > 0, c2, 1.0)
        std = np.sqrt(safe)
        S = np.where(c2 > 0, c3 / safe**1.5, 0.0)
        K = np.where(c2 > 0, c4 / safe**2 - 3.0, 0.0)
        feas = (c2 > 0) & (3 * K - 4 * S**2 > 1e-4) & (K > 5.0 / 3.0 * S**2 + 1e-4) & (np.abs(S) > 1e-4)
        self.fallback_frac = 1.0 - feas.mean()
        with np.errstate(all="ignore"):
            denom = np.where(3 * K - 4 * S**2 > 0, 3 * K - 4 * S**2, 1.0)
            rho2 = np.clip(S**2 / denom, 0.0, 0.999)
            rho = np.sign(S) * np.sqrt(rho2)
            chi = 9 * rho2 / np.where(np.abs(S) > 0, S**2, 1.0)
            alpha = np.sqrt(chi / (safe * (1 - rho2)**2))
            beta = rho * alpha
            gamma = alpha * np.sqrt(np.clip(1 - rho2, 1e-6, 1.0))
            delta = chi / gamma
            mu = mean - delta * beta / gamma
            pnig = gh_pdf(v_los, alpha, beta, delta, -0.5, mu)
            z = (v_los - mean) / std
            pg = np.exp(-0.5 * z * z) / (std * np.sqrt(2 * np.pi))
        out = np.where(feas & np.isfinite(pnig) & (pnig > 0), pnig, pg)
        return np.where(c2 > 0, out, 0.0)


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
    mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH, y_max=Y_MAX, n_y=600).multipoles(s_c, ell_max=4)
    g = mk(GaussianPDF(mm)); st = mk(SkewTPDF(mm)); ni = mk(nigpdf); em = mk(emp)
    print(f"NIG Gaussian-fallback fraction (last call): {nigpdf.fallback_frac:.1%}")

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
