"""Demonstrate the liulu streaming model using tabulated test data.

Reads real-space xi(r) and pairwise velocity moments from data/,
computes redshift-space multipoles xi_0, xi_2, xi_4 via the Gaussian, skew-t
and NIG/generalised-hyperbolic streaming models (NIG is the recommended
default -- it best reproduces the simulated quadrupole), and plots them against
the reference measurement.
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.cosmology import Planck15

from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF, NIGPDF

# ── paths ────────────────────────────────────────────────────────────
DATA = "data"
xi_file = f"{DATA}/xi-R-cc_LOWZ-13.5-13.7_cos0_z0.25.dat"
mom_file = f"{DATA}/velmom_LOWZ-13.5-13.7_cc_cos0_z0.25.csv"
xis_file = f"{DATA}/xi-S024-cc_LOWZ-13.5-13.7_cos0_z0.25.dat"

# ── numerics ─────────────────────────────────────────────────────────
Y_MAX = 150.0   # LOS integration limit, Mpc/h (StreamingModel default)


def extend_table(r, y, r_lo, r_hi, low="edge", high="edge", n_pad=24):
    """Pad a tabulated (r, y) curve onto [r_lo, r_hi] (log-spaced) so the
    streaming integral never queries outside the table.

    The fill policy mirrors the library defaults (see the plan.md as-built
    addendum): ``"edge"`` = constant extrapolation (nearest measured value),
    or a float for a fixed value. Results are therefore identical to relying
    on the interpolator's built-in extrapolation; doing it here just makes the
    extension explicit and keeps the run free of out-of-range warnings.
    """
    lo = y[0] if low == "edge" else float(low)
    hi = y[-1] if high == "edge" else float(high)
    r_parts, y_parts = [], []
    if r_lo < r[0]:
        rp = np.geomspace(r_lo, r[0], n_pad + 1)[:-1]
        r_parts.append(rp); y_parts.append(np.full_like(rp, lo))
    r_parts.append(r); y_parts.append(y)
    if r_hi > r[-1]:
        rp = np.geomspace(r[-1], r_hi, n_pad + 1)[1:]
        r_parts.append(rp); y_parts.append(np.full_like(rp, hi))
    return np.concatenate(r_parts), np.concatenate(y_parts)


# ── cosmology ────────────────────────────────────────────────────────
z = 0.25
a = 1.0 / (1.0 + z)
aH = a * Planck15.H(z).value / Planck15.h  # km/s / (Mpc/h)
print(f"Planck15 at z={z}: aH = {aH:.2f} km/s/(Mpc/h)")

# ── load reference xiS multipoles (also sets the s-range we evaluate) ──
xis_data = np.loadtxt(xis_file, skiprows=1)
s_ref = xis_data[:, 0]
xi0_ref, xi2_ref, xi4_ref = xis_data[:, 1], xis_data[:, 2], xis_data[:, 3]
xi0_err, xi2_err, xi4_err = xis_data[:, 4], xis_data[:, 5], xis_data[:, 6]

# r range the streaming integral probes: r = sqrt(s_perp^2 + y^2), with
# s_perp <= s_max and |y| in (0, Y_MAX]. Extend tables to span it (+2% margin).
r_lo = 1e-3
r_hi = 1.02 * np.sqrt(s_ref.max() ** 2 + Y_MAX ** 2)

# ── load real-space xi(r), extended to the integral's r range ────────
xi_data = np.loadtxt(xi_file, skiprows=1)
r_xi, xi_r = xi_data[:, 0], xi_data[:, 1]
# small r: constant (edge); large r: xi -> 0 (physical large-separation limit)
r_xi, xi_r = extend_table(r_xi, xi_r, r_lo, r_hi, low="edge", high=0.0)
xi_real = TabulatedXi(r_xi, xi_r)

# ── load pairwise velocity moments, extended to the integral's r range ─
#  columns: r, m10, c20, c02, c12, c30, c40, c04, c22
mom = np.loadtxt(mom_file, skiprows=1, delimiter=None)
r_mom0 = mom[:, 0]   # original (measured) grid

def _ext(col):  # edge-extend a moment column onto the shared extended grid
    return extend_table(r_mom0, col, r_lo, r_hi, low="edge", high="edge")[1]

r_mom = extend_table(r_mom0, mom[:, 1], r_lo, r_hi)[0]
m10 = _ext(mom[:, 1])
c20 = _ext(mom[:, 2])
c02 = _ext(mom[:, 3])
c12 = _ext(mom[:, 4])
c30 = _ext(mom[:, 5])
c40 = _ext(mom[:, 6])
c04 = _ext(mom[:, 7])
c22 = _ext(mom[:, 8])

# Convert raw central moments to the format TabulatedMoments expects
sigma_r = np.sqrt(c20)
sigma_t = np.sqrt(c02)
gamma_r = c30 / c20**1.5            # standardised skewness
kappa_r = c40 / c20**2 - 3.0        # excess kurtosis (radial)
kappa_t = c04 / c02**2 - 3.0        # excess kurtosis (tangential)

moments = TabulatedMoments(
    r_table=r_mom,
    v_r=m10,
    sigma_r=sigma_r,
    sigma_t=sigma_t,
    gamma_r=gamma_r,
    kappa_r=kappa_r,
    kappa_t=kappa_t,
    c_12_table=c12,
    c_22_table=c22,
)

# ── Gaussian streaming model ────────────────────────────────────────
print("Computing Gaussian streaming model ...")
gauss_model = StreamingModel(xi_real, GaussianPDF(moments), aH=aH, y_max=Y_MAX)
gauss = gauss_model.multipoles(s_ref, ell_max=4)
print("  Done.")

# ── Skew-t streaming model ───────────────────────────────────────────
print("Computing skew-t streaming model ...")
skewt_model = StreamingModel(xi_real, SkewTPDF(moments), aH=aH, y_max=Y_MAX)
skewt = skewt_model.multipoles(s_ref, ell_max=4)
print("  Done.")

# ── NIG / generalised-hyperbolic streaming model (recommended default) ─
print("Computing NIG (generalised-hyperbolic) streaming model ...")
nig_model = StreamingModel(xi_real, NIGPDF(moments), aH=aH, y_max=Y_MAX)
nig = nig_model.multipoles(s_ref, ell_max=4)
print("  Done.")

# ── plot ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True)

for ax, ell in zip(axes, [0, 2, 4]):
    ref = [xi0_ref, xi2_ref, xi4_ref][[0, 2, 4].index(ell)]
    err = [xi0_err, xi2_err, xi4_err][[0, 2, 4].index(ell)]

    ax.errorbar(s_ref, s_ref**2 * ref, yerr=s_ref**2 * err,
                fmt="o", ms=4, capsize=2, label="Data", color="C0",
                zorder=3)
    ax.plot(s_ref, s_ref**2 * gauss[ell], ":", lw=1.5,
            label="Gaussian", color="C1")
    ax.plot(s_ref, s_ref**2 * skewt[ell], "--", lw=1.5,
            label="Skew-t", color="C3")
    ax.plot(s_ref, s_ref**2 * nig[ell], "-", lw=2,
            label="NIG/GH (default)", color="C2")
    ax.set_xscale("log")
    ax.set_xlabel(r"$s$ [Mpc/$h$]")
    ax.set_ylabel(r"$s^2 \xi_{%d}(s)$ [(Mpc/$h$)$^2$]" % ell)
    ax.legend()
    ax.set_title(r"$\ell = %d$" % ell)

fig.suptitle(r"Streaming model vs. data (Planck15, $z=0.25$)", fontsize=14)
fig.tight_layout()
fig.savefig("plots/demo_streaming_model.pdf", bbox_inches="tight")
print("Saved plots/demo_streaming_model.pdf")
plt.show()
