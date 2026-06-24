"""Calibrate the GH class index lambda against the xi2 OBSERVABLE, not the PDF
shape.

The earlier per-cell KL calibration (calibrate_gh_lambda.py) optimised the LOS
PDF shape at each (r_perp, r_par) cell -- which is NOT the same objective as the
redshift-space quadrupole, and lost to a single well-chosen constant lambda.
Here we instead minimise the xi2 chi^2/ndof directly over low-dimensional
lambda(r) functional forms, so lambda is tuned to the thing we actually predict.

Forms for lambda(r_perp, r_par), with r = sqrt(rp^2 + rpar^2), lr = ln r,
mu2 = (rpar/r)^2 (clipped to a solvable GH range):
  const :  a
  linr  :  a + b*lr
  quadr :  a + b*lr + c*lr^2
  mu    :  a + b*mu2
  rmu   :  a + b*lr + c*mu2

Each form's parameters are fit by Nelder-Mead against xi2 chi^2/ndof (full
range). We report, per sample, every form vs the NIG (lambda=-1/2) and
best-constant baselines, so we can answer: does an OBSERVABLE-calibrated
scale-dependent lambda finally beat the best constant?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from scipy.optimize import minimize
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology
from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF, NIGPDF, TabulatedGHPDF
from liulu.numerics.extrapolation import extend_table

MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
Y_MAX = 120.0
LAM_LO, LAM_HI = -2.0, 5.0          # keep the moment->param solve well-posed
# Fast config for the optimizer loop (~1.6 s/eval, chi2 within ~10% of full);
# full config for the final reported curve (~11 s/eval). n_y must stay >=300:
# below that the LOS integral under-resolves the FoG dip and the chi2 objective
# is systematically wrong, not merely noisier.
FIT_GRID = dict(n_rp=14, n_rpar=22); FIT_NY, FIT_NMU = 300, 32
FULL_GRID = dict(n_rp=48, n_rpar=80); FULL_NY, FULL_NMU = 600, 100


def _aH(gravity):
    th = get_cosmology(gravity, 0); Om0, h = float(th["Omega_m"]), float(th["h"])
    return (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h


def load_sample(outdir):
    gravity = "LCDM" if "LCDM" in outdir else "fRn1"
    D = Path("data/measurements") / outdir
    R = np.loadtxt(D / "xi_R.dat"); r_c, xiR = R[:, 0], R[:, 1]
    M = np.loadtxt(D / "velmom.csv"); mom = {k: M[:, i + 1] for i, k in enumerate(MOM_KEYS)}
    S = np.loadtxt(D / "xi_S024.dat"); s_c = S[:, 0]
    x2m, e2m, x0m, e0m = S[:, 2], S[:, 5], S[:, 1], S[:, 4]
    v = np.isfinite(xiR) & (xiR > -1) & (mom["c20"] > 0) & (mom["c02"] > 0)
    rv = r_c[v]; r_lo, r_hi = 1e-3, 1.02 * np.sqrt(s_c.max() ** 2 + Y_MAX ** 2)
    # Same input assembly as test_streaming_vs_halos.py: xi(r) power-law tail;
    # velocity variances rise; shape moments normalised by the EDGE-extended
    # variance (a frozen-sigma / xi->0 extension biased the large-s quadrupole).
    xi_real = TabulatedXi(rv, xiR[v], tail="power")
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
    return dict(s=s_c, x2=x2m, e2=e2m, x0=x0m, e0=e0m, xi=xi_real, mm=mm, aH=_aH(gravity))


def _feats(rp, rpar):
    r = np.sqrt(np.asarray(rp, float) ** 2 + np.asarray(rpar, float) ** 2)
    lr = np.log(np.maximum(r, 1e-3))
    mu2 = np.asarray(rpar, float) ** 2 / np.maximum(r ** 2, 1e-12)
    return r, lr, mu2


def make_lambda(name, p):
    def lam(rp, rpar):
        r, lr, mu2 = _feats(rp, rpar)
        if name == "const":  val = p[0] + 0.0 * r
        elif name == "linr": val = p[0] + p[1] * lr
        elif name == "quadr": val = p[0] + p[1] * lr + p[2] * lr ** 2
        elif name == "mu":   val = p[0] + p[1] * mu2
        elif name == "rmu":  val = p[0] + p[1] * lr + p[2] * mu2
        else: raise ValueError(name)
        return np.clip(val, LAM_LO, LAM_HI)
    return lam


# const + linr (scale-dependent in r) are the cross-sample workhorses; a
# mu^2 (angle) term was tried on LCDM 13.0 and added nothing, so it is dropped.
FORMS = {"const": [0.5], "linr": [0.5, 0.0]}


def xi2_model(lam, d, grid, n_y=FULL_NY, n_mu=FULL_NMU):
    pdf = TabulatedGHPDF(d["mm"], lam=lam, **grid)
    return StreamingModel(d["xi"], pdf, aH=d["aH"], y_max=Y_MAX,
                          n_y=n_y, n_mu=n_mu).multipoles(d["s"], ell_max=4)[2]


def chi2n(x2p, d, msk):
    return float(np.sum(((x2p - d["x2"])[msk] / d["e2"][msk]) ** 2) / msk.sum())


def fit_form(name, d):
    s = d["s"]; full = s > 0
    def obj(p):
        try:
            return chi2n(xi2_model(make_lambda(name, p), d, FIT_GRID, FIT_NY, FIT_NMU), d, full)
        except Exception:
            return 1e12
    p0 = np.array(FORMS[name], float)
    res = minimize(obj, p0, method="Nelder-Mead",
                   options=dict(xatol=2e-3, fatol=5e-2, maxiter=35 * len(p0)))
    p = res.x
    x2p = xi2_model(make_lambda(name, p), d, FULL_GRID, FULL_NY, FULL_NMU)  # final on full grid
    dip = (s >= 3) & (s <= 5.5)
    return dict(form=name, params=[float(x) for x in p],
                chi2_full=chi2n(x2p, d, full), chi2_dip=chi2n(x2p, d, dip),
                x2=x2p.tolist())


def calibrate(outdir, want_curves=False):
    d = load_sample(outdir)
    s = d["s"]; full = s > 0; dip = (s >= 3) & (s <= 5.5)
    # baselines
    nig = StreamingModel(d["xi"], NIGPDF(d["mm"]), aH=d["aH"], y_max=Y_MAX).multipoles(s, ell_max=4)[2]
    base = {"NIG": dict(form="NIG(lam=-0.5)", params=[-0.5],
                        chi2_full=chi2n(nig, d, full), chi2_dip=chi2n(nig, d, dip),
                        x2=nig.tolist())}
    fits = {name: fit_form(name, d) for name in FORMS}
    out = dict(outdir=outdir, s=s.tolist(), x2_meas=d["x2"].tolist(), e2=d["e2"].tolist(),
               baselines=base, fits=fits)
    return out


def _print(out):
    print(f"\n=== {out['outdir']} : xi2 chi^2/ndof (calibrated against xi2) ===")
    print(f"{'model':>10} {'chi2_full':>10} {'chi2_dip':>9}  params")
    rows = [("NIG", out["baselines"]["NIG"])] + [(k, out["fits"][k]) for k in FORMS]
    cbest = out["fits"]["const"]["chi2_full"]
    for k, r in rows:
        flag = ""
        if k not in ("NIG", "const") and r["chi2_full"] < cbest - 0.5:
            flag = "  <-- beats best const"
        pr = ", ".join(f"{x:+.3f}" for x in r["params"])
        print(f"{k:>10} {r['chi2_full']:10.1f} {r['chi2_dip']:9.1f}  [{pr}]{flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="halos_LCDM_imodel0")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", action="store_true",
                    help="write full results incl. curves to <outdir>/xi2_lambda_fit.json")
    a = ap.parse_args()
    out = calibrate(a.outdir)
    _print(out)
    if a.save:
        fp = Path("data/measurements") / a.outdir / "xi2_lambda_fit.json"
        fp.write_text(json.dumps(out))
        print(f"saved {fp}")
    if a.json:
        slim = {k: v for k, v in out.items() if k not in ("s", "x2_meas", "e2")}
        for r in list(slim["fits"].values()) + list(slim["baselines"].values()):
            r.pop("x2", None)
        print("JSON " + json.dumps(slim))
