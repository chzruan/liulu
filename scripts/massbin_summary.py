"""Robust NIG-vs-skew-t comparison across mass cuts (100-box averages).

The dip fractional residual is ill-defined where xi2 crosses zero (high-mass
samples), so we use zero-crossing-robust metrics:
  - frac_rms  = rms(pred-meas)/rms(meas)   over a region (dimensionless),
  - chi2/ndof = sum[((pred-meas)/err)^2]/N (uses the 100-box errors),
and also print the dip xi2 curve so the zero-crossing is visible.
"""
import sys
from pathlib import Path
import numpy as np
import warnings
warnings.simplefilter("ignore")
sys.path.insert(0, ".")
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology
from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF, NIGPDF

MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
Y_MAX = 120.0
CUTS = [("12.5", "halos_LCDM_imodel0_M12p5"), ("13.0", "halos_LCDM_imodel0"),
        ("13.5", "halos_LCDM_imodel0_M13p5"), ("14.0", "halos_LCDM_imodel0_M14p0")]

th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h


def extend(r, y, lo, hi, r_hi, n=24):
    a = y[0] if lo == "edge" else lo; b = y[-1] if hi == "edge" else hi
    rp = np.geomspace(1e-3, r[0], n + 1)[:-1]; rq = np.geomspace(r[-1], r_hi, n + 1)[1:]
    return np.concatenate([rp, r, rq]), np.concatenate([np.full_like(rp, a), y, np.full_like(rq, b)])


def models_for(outdir):
    D = Path("data/measurements") / outdir
    R = np.loadtxt(D / "xi_R.dat"); r_c, xiR = R[:, 0], R[:, 1]
    M = np.loadtxt(D / "velmom.csv"); mom = {k: M[:, i + 1] for i, k in enumerate(MOM_KEYS)}
    S = np.loadtxt(D / "xi_S024.dat"); s_c = S[:, 0]
    x2m, e2m, x0m, e0m = S[:, 2], S[:, 5], S[:, 1], S[:, 4]
    v = np.isfinite(xiR) & (xiR > -1) & (mom["c20"] > 0) & (mom["c02"] > 0)
    rv = r_c[v]; r_hi = 1.02 * np.sqrt(s_c.max() ** 2 + Y_MAX ** 2)
    rxe, xe = extend(rv, xiR[v], "edge", 0.0, r_hi); xi_real = TabulatedXi(rxe, xe)
    E = lambda c: extend(rv, c[v], "edge", "edge", r_hi)[1]
    rme = extend(rv, mom["c20"][v], "edge", "edge", r_hi)[0]
    mm = TabulatedMoments(r_table=rme, v_r=E(mom["m10"]),
                          sigma_r=np.sqrt(E(mom["c20"])), sigma_t=np.sqrt(E(mom["c02"])),
                          gamma_r=E(mom["c30"]) / E(mom["c20"]) ** 1.5,
                          kappa_r=E(mom["c40"]) / E(mom["c20"]) ** 2 - 3,
                          kappa_t=E(mom["c04"]) / E(mom["c02"]) ** 2 - 3,
                          c_12_table=E(mom["c12"]), c_22_table=E(mom["c22"]))
    mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH, y_max=Y_MAX).multipoles(s_c, ell_max=4)
    return s_c, x2m, e2m, x0m, e0m, mk(GaussianPDF(mm)), mk(SkewTPDF(mm)), mk(NIGPDF(mm))


def frac_rms(pred, meas, msk):
    return np.sqrt(np.mean((pred[msk] - meas[msk]) ** 2)) / np.sqrt(np.mean(meas[msk] ** 2))


def chi2n(pred, meas, err, msk):
    return np.sum(((pred[msk] - meas[msk]) / err[msk]) ** 2) / msk.sum()


def main():
    print(f"{'cut':>5} {'metric':>16} | {'Gauss':>8} {'SkewT':>8} {'NIG':>8}")
    print("-" * 56)
    for lab, outdir in CUTS:
        s, x2, e2, x0, e0, G, T, N = models_for(outdir)
        full = s > 0; dip = (s >= 3) & (s <= 5.5)
        for name, msk in [("xi2 fracRMS full", full), ("xi2 fracRMS dip", dip)]:
            print(f"{lab:>5} {name:>16} | {frac_rms(G[2],x2,msk):8.1%} {frac_rms(T[2],x2,msk):8.1%} {frac_rms(N[2],x2,msk):8.1%}")
        print(f"{lab:>5} {'xi2 chi2/ndof ful':>16} | {chi2n(G[2],x2,e2,full):8.0f} {chi2n(T[2],x2,e2,full):8.0f} {chi2n(N[2],x2,e2,full):8.0f}")
        print(f"{lab:>5} {'xi0 fracRMS full':>16} | {frac_rms(G[0],x0,full):8.1%} {frac_rms(T[0],x0,full):8.1%} {frac_rms(N[0],x0,full):8.1%}")
        print("-" * 56)

    # inspect the 14.0 dip (zero-crossing) explicitly
    print("\n=== log10M>=14.0 xi2 in/near the dip (zero-crossing) ===")
    s, x2, e2, _, _, G, T, N = models_for("halos_LCDM_imodel0_M14p0")
    print(f"{'s':>6} {'meas':>9} {'err':>7} {'SkewT':>9} {'NIG':>9}")
    for i in range(len(s)):
        if 2.0 <= s[i] <= 9.0:
            print(f"{s[i]:6.2f} {x2[i]:9.4f} {e2[i]:7.4f} {T[2][i]:9.4f} {N[2][i]:9.4f}")


if __name__ == "__main__":
    main()
