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
from liulu.numerics.extrapolation import extend_table
from liulu.numerics.binning import pair_weighted_centres
from liulu.numerics.interpolation import log_linear_interp

MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
Y_MAX = 120.0
# measurement grids -- must match test_streaming_vs_halos.py
R_EDGES = np.geomspace(0.5, 60.0, 25)
S_EDGES = np.geomspace(1.0, 50.0, 19)
CUTS = [("12.5", "halos_LCDM_imodel0_M12p5"), ("13.0", "halos_LCDM_imodel0"),
        ("13.5", "halos_LCDM_imodel0_M13p5"), ("14.0", "halos_LCDM_imodel0_M14p0")]

th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h


def models_for(outdir):
    D = Path("data/measurements") / outdir
    R = np.loadtxt(D / "xi_R.dat"); r_c, xiR = R[:, 0], R[:, 1]
    M = np.loadtxt(D / "velmom.csv"); mom = {k: M[:, i + 1] for i, k in enumerate(MOM_KEYS)}
    S = np.loadtxt(D / "xi_S024.dat"); s_c = S[:, 0]
    x2m, e2m, x0m, e0m = S[:, 2], S[:, 5], S[:, 1], S[:, 4]
    v = np.isfinite(xiR) & (xiR > -1) & (mom["c20"] > 0) & (mom["c02"] > 0)
    rv = r_c[v]; r_lo, r_hi = 1e-3, 1.02 * np.sqrt(s_c.max() ** 2 + Y_MAX ** 2)
    # xi(r) at the pair-weighted bin centre (geo-centre biases steep xi ~2% low)
    vx = np.isfinite(xiR)
    xi_i = log_linear_interp(r_c[vx], xiR[vx], fill_value=("edge", "edge"),
                             warn=False)
    r_pw = pair_weighted_centres(R_EDGES, xi_i)
    # xi power-law tail; variances rise; shape moments edge-normalised (matches
    # test_streaming_vs_halos.py -- the large-s quadrupole de-bias).
    xi_real = TabulatedXi(r_pw[v], xiR[v], tail="power")
    ext = lambda c, high="edge": extend_table(rv, c[v], r_lo, r_hi, low="edge", high=high)[1]
    rme = extend_table(rv, mom["c20"][v], r_lo, r_hi, high="rise")[0]
    c20s, c02s = ext(mom["c20"], "rise"), ext(mom["c02"], "rise")
    c20n, c02n = ext(mom["c20"], "edge"), ext(mom["c02"], "edge")
    mm = TabulatedMoments(r_table=rme, v_r=ext(mom["m10"]),
                          sigma_r=np.sqrt(c20s), sigma_t=np.sqrt(c02s),
                          gamma_r=ext(mom["c30"]) / c20n ** 1.5,
                          kappa_r=ext(mom["c40"]) / c20n ** 2 - 3,
                          kappa_t=ext(mom["c04"]) / c02n ** 2 - 3,
                          c_12_table=ext(mom["c12"]), c_22_table=ext(mom["c22"]))
    # bin-averaged over the measurement's s bins (estimator-consistent)
    mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH,
                                    y_max=Y_MAX).multipoles_binned(S_EDGES, ell_max=4)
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
        big = s > 3
        print(f"{lab:>5} {'xi0 fracRMS s>3':>16} | {frac_rms(G[0],x0,big):8.1%} {frac_rms(T[0],x0,big):8.1%} {frac_rms(N[0],x0,big):8.1%}")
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
