"""Bake-off: which 4-moment-matched velocity PDF best fits the EMPIRICAL
LOS pairwise-velocity distribution of distinct haloes?

Candidates (all constrained to the SAME first four moments of the measured
histogram, so the comparison is purely about SHAPE):
  - Gaussian (2 moments; skew/kurt ignored)         [baseline]
  - skew-t  (Azzalini-Capitanio; liulu's model)     [current]
  - NIG     (normal-inverse-Gaussian = generalised hyperbolic with lambda=-1/2;
             a normal variance-mean mixture -- Kuruvilla & Porciani 2018)
  - GH      (generalised hyperbolic, lambda fitted to the empirical shape at
             fixed 4 moments -- shows the value of the 5th parameter)

Metric: KL divergence D(emp || model) over the measured velocity bins (nats);
lower is better. Uses the cached empirical histogram from empirical_pdf_test.py.
"""

import numpy as np
from pathlib import Path
from scipy.special import kv
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liulu.physics.velocity_pdf import _moments_to_st_params, _skewt_pdf

DATA = Path("data/measurements/halos_LCDM_imodel0")


# ---- generalised hyperbolic family ---------------------------------------
def gh_pdf(x, alpha, beta, delta, lam, mu):
    """GH density, Kuruvilla & Porciani eq.(47) (Prause 1999 parameterisation)."""
    g = np.sqrt(alpha**2 - beta**2)
    logC = (lam * np.log(g) - 0.5 * np.log(2 * np.pi) - (lam - 0.5) * np.log(alpha)
            - lam * np.log(delta) - np.log(kv(lam, delta * g)))
    q = np.sqrt(delta**2 + (x - mu)**2)
    return np.exp(logC) * q**(lam - 0.5) * np.exp(beta * (x - mu)) * kv(lam - 0.5, alpha * q)


def nig_params_from_moments(mean, var, skew, exkurt):
    """Analytic NIG (lambda=-1/2) parameters from the first four moments.
    Valid when exkurt > 5/3 skew^2.  Returns (alpha,beta,delta,mu)."""
    S, K = skew, exkurt
    rho2 = S**2 / (3 * K - 4 * S**2)
    rho = np.sign(S) * np.sqrt(rho2)
    chi = 9 * rho2 / S**2                  # = delta*gamma
    alpha = np.sqrt(chi / (var * (1 - rho2)**2))
    beta = rho * alpha
    gamma = alpha * np.sqrt(1 - rho2)
    delta = chi / gamma
    mu = mean - delta * beta / gamma
    return alpha, beta, delta, mu


def moments_of(p, v):
    dv = v[1] - v[0]
    p = p / (p.sum() * dv)
    m = np.sum(v * p) * dv
    var = np.sum((v - m)**2 * p) * dv
    sd = np.sqrt(var)
    g1 = np.sum((v - m)**3 * p) * dv / sd**3
    g2 = np.sum((v - m)**4 * p) * dv / sd**4 - 3
    return m, sd, g1, g2


def kl(p_emp, p_mod, v):
    dv = v[1] - v[0]
    p_emp = p_emp / (p_emp.sum() * dv)
    p_mod = np.where(p_mod > 0, p_mod, 1e-300)
    p_mod = p_mod / (p_mod.sum() * dv)
    m = p_emp > 0
    return np.sum(p_emp[m] * np.log(p_emp[m] / p_mod[m])) * dv


def fit_gh_lambda(v, p_emp, mean, var, skew, exkurt):
    """Fit lambda of a GH that keeps the 4 moments (via NIG-like seed) by
    matching the empirical shape (min KL). For simplicity we re-solve
    (alpha,beta,delta,mu) numerically for each lambda to hold the 4 moments."""
    def gh_from_moments(lam):
        # numeric 4-moment match: seed from NIG, adjust (alpha,beta,delta,mu)
        a0, b0, d0, m0 = nig_params_from_moments(mean, var, skew, exkurt)
        from scipy.optimize import least_squares
        def resid(theta):
            la, lb, ld, mu = theta
            a = np.exp(la); d = np.exp(ld); b = a * np.tanh(lb)  # enforce |b|<a, d>0
            pp = gh_pdf(v, a, b, d, lam, mu)
            mm, sd, g1, g2 = moments_of(pp, v)
            return [(mm - mean) / (abs(mean) + 1), (sd**2 - var) / var, g1 - skew, g2 - exkurt]
        seed = [np.log(a0), np.arctanh(np.clip(b0 / a0, -0.99, 0.99)), np.log(d0), m0]
        sol = least_squares(resid, seed, max_nfev=2000)
        la, lb, ld, mu = sol.x
        a = np.exp(la); d = np.exp(ld); b = a * np.tanh(lb)
        return a, b, d, mu
    def negscore(lam):
        try:
            a, b, d, mu = gh_from_moments(lam)
            return kl(p_emp, gh_pdf(v, a, b, d, lam, mu), v)
        except Exception:
            return 1e9
    r = minimize_scalar(negscore, bounds=(-6.0, 3.0), method="bounded")
    lam = r.x
    return (lam,) + gh_from_moments(lam)


def main():
    z = np.load(DATA / "empirical_pdf_hist.npz")
    H, rp_c, rpar_c, v_c = z["H"], z["rp_c"], z["rpar_c"], z["v_c"]
    dv = v_c[1] - v_c[0]

    # representative dip cells (r ~ 3-6 Mpc/h): (radial-ish, mixed, transverse-ish)
    cells = [
        ("near-radial r_perp~0.6, r_par~4.0", np.argmin(np.abs(rp_c - 0.6)), np.argmin(np.abs(rpar_c - 4.0))),
        ("mixed     r_perp~2.6, r_par~3.0", np.argmin(np.abs(rp_c - 2.6)), np.argmin(np.abs(rpar_c - 3.0))),
        ("transverse r_perp~4.0, r_par~0.6", np.argmin(np.abs(rp_c - 4.0)), np.argmin(np.abs(rpar_c - 0.6))),
    ]

    fig, axes = plt.subplots(1, len(cells), figsize=(16, 4.5))
    print(f"{'cell':38} {'N_pair':>9} {'mean':>7} {'sd':>6} {'g1':>6} {'g2':>6} |"
          f" {'KL_gauss':>9} {'KL_skewt':>9} {'KL_NIG':>9} {'KL_GH':>9} {'GH_lam':>7}")
    for ax, (name, i, j) in zip(axes, cells):
        p = H[i, j].astype(float)
        n = p.sum()
        if n < 2000:
            print(f"{name:38} low stats ({int(n)})"); continue
        p = p / (n * dv)
        mean, sd, g1, g2 = moments_of(p, v_c)
        var = sd**2

        gauss = np.exp(-0.5 * ((v_c - mean) / sd)**2) / (sd * np.sqrt(2 * np.pi))
        try:
            w, vc, al, nu = _moments_to_st_params(mean, sd, g1, g2)
            skewt = _skewt_pdf(v_c, w, vc, al, nu)
        except Exception:
            skewt = np.full_like(v_c, np.nan)
        if g2 > 5 / 3 * g1**2 + 1e-3:
            a, b, d, mu = nig_params_from_moments(mean, var, g1, g2)
            nig = gh_pdf(v_c, a, b, d, -0.5, mu)
            lam, ga, gb, gd, gmu = fit_gh_lambda(v_c, p, mean, var, g1, g2)
            gh = gh_pdf(v_c, ga, gb, gd, lam, gmu)
        else:
            nig = gh = np.full_like(v_c, np.nan); lam = np.nan

        kg = kl(p, gauss, v_c); ks = kl(p, skewt, v_c)
        kn = kl(p, nig, v_c) if np.all(np.isfinite(nig)) else np.nan
        kh = kl(p, gh, v_c) if np.all(np.isfinite(gh)) else np.nan
        print(f"{name:38} {int(n):9d} {mean:7.1f} {sd:6.1f} {g1:6.2f} {g2:6.2f} |"
              f" {kg:9.4f} {ks:9.4f} {kn:9.4f} {kh:9.4f} {lam:7.2f}")

        ax.semilogy(v_c, p, "k-", lw=2, label="N-body (empirical)")
        ax.semilogy(v_c, gauss, ":", color="C0", label="Gaussian")
        ax.semilogy(v_c, skewt, "--", color="C3", label="skew-t")
        ax.semilogy(v_c, nig, "-", color="C2", label="NIG (GH, λ=-½)")
        ax.semilogy(v_c, gh, "-.", color="C4", label=f"GH (λ={lam:.1f})")
        ax.set_ylim(p.max() * 1e-4, p.max() * 2)
        ax.set_xlim(mean - 6 * sd, mean + 6 * sd)
        ax.set_xlabel(r"$w_\mathrm{los}$ [km/s]"); ax.set_title(name, fontsize=9)
        if name.startswith("near"):
            ax.legend(fontsize=8); ax.set_ylabel("P(w_los)")
    fig.suptitle("LOS pairwise-velocity PDF: 4-moment-matched models vs N-body (distinct LCDM halos)")
    fig.tight_layout(); fig.savefig("plots/pdf_bakeoff.pdf", bbox_inches="tight")
    print("\nSaved plots/pdf_bakeoff.pdf   (KL in nats; lower = better shape at fixed 4 moments)")


if __name__ == "__main__":
    main()
