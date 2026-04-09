"""Example: compute xi^s(s, mu), multipoles, and wedges.

This script demonstrates the full streaming-model pipeline using
synthetic (power-law) inputs.

Usage:
    python scripts/example_liulu.py
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from liulu import StreamingModel
from liulu.physics.cosmology import Cosmology
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF


# ── 1. Set up cosmology ─────────────────────────────────────────────
cosmo = Cosmology(Om0=0.3111, H0=67.66, z=0.5)
print(f"Cosmology: z = {cosmo.z}")
print(f"  aH   = {cosmo.aH():.2f} km/s/(Mpc/h)")
print(f"  f(z) = {cosmo.f():.4f}")
print(f"  D(z) = {cosmo.D():.4f}")


# ── 2. Build synthetic physics inputs ───────────────────────────────

r_tab = np.geomspace(0.9, 120, 120)

# Power-law xi(r) = (r0/r)^gamma
r0, gamma = 5.0, 1.8
xi_tab = (r0 / r_tab) ** gamma

# Mean radial infall: v_r ~ -f*aH*r*xi_bar/(1+xi), simplified
xi_bar = (3.0 / (3.0 - gamma)) * xi_tab
v_r_tab = -2.0 / 3.0 * cosmo.f() * cosmo.aH() * r_tab * xi_bar / (1.0 + xi_tab)

# Constant dispersions for simplicity
sigma_r_tab = np.full_like(r_tab, 350.0)  # km/s
sigma_t_tab = np.full_like(r_tab, 300.0)  # km/s

xi_real = TabulatedXi(r_tab, xi_tab)
moments = TabulatedMoments(r_tab, v_r_tab, sigma_r_tab, sigma_t_tab)

print("\nPhysics inputs:")
print(f"  xi(r=10) = {xi_real(np.array([10.0]))[0]:.4f}")
print(f"  v_r(r=20) = {moments.m_10(np.array([20.0]))[0]:.1f} km/s")


# ── 3. Create the streaming model ──────────────────────────────────
pdf = GaussianPDF(moments)
model = StreamingModel(
    xi_real=xi_real,
    velocity_pdf=pdf,
    aH=cosmo.aH(),
    y_max=150.0,
    n_y=400,
    n_mu=80,
)


# ── 4. Compute xi^s on a (s, mu) grid ──────────────────────────────
print("\nComputing xi^s(s, mu) on 2D grid ...")

s_1d = np.linspace(1.0, 60.0, 30)
mu_1d = np.linspace(0.0, 1.0, 64)
xi_s_grid = model.xi_s_smu(s_1d, mu_1d)

print(f"  Grid shape: {xi_s_grid.shape}")
print(f"  xi^s range: [{xi_s_grid.min():.4f}, {xi_s_grid.max():.4f}]")


# ── 5. Compute multipoles ──────────────────────────────────────────
print("\nComputing multipoles xi_0, xi_2, xi_4 ...")

s_array = np.linspace(5.0, 60.0, 12)
multipoles = model.multipoles(s_array, ell_max=4)

print(f"  s (Mpc/h)  |  xi_0      xi_2      xi_4")
print(f"  -----------|-------------------------------")
for i in range(len(s_array)):
    print(
        f"  {s_array[i]:8.1f}   | {multipoles[0][i]:+9.4f}"
        f"  {multipoles[2][i]:+9.4f}  {multipoles[4][i]:+9.4f}"
    )


# ── 6. Compute wedges ──────────────────────────────────────────────
print("\nComputing wedges ...")

mu_edges = [(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0)]
wedges = model.wedges(s_array, mu_edges)

labels = ["mu in [0, 1/3]", "mu in [1/3, 2/3]", "mu in [2/3, 1]"]
for label, w in zip(labels, wedges):
    print(f"  {label}: xi(s=20) = {w[np.argmin(np.abs(s_array - 20))]:.4f}")


# ── 7. Plot results ────────────────────────────────────────────────
outdir = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(outdir, exist_ok=True)

# 7a. 2D contour plot in (s_perp, s_par)
S, MU = np.meshgrid(s_1d, mu_1d, indexing="ij")
s_perp_2d = S * np.sqrt(1 - MU**2)
s_par_2d = S * MU

fig, ax = plt.subplots(figsize=(6, 6))
levels = np.concatenate(
    [
        -np.logspace(-1, 1, 5)[::-1],
        np.logspace(-2, 1.5, 15),
    ]
)
cs = ax.contourf(
    s_perp_2d, s_par_2d, xi_s_grid, levels=levels, cmap="RdBu_r", extend="both"
)
ax.contour(s_perp_2d, s_par_2d, xi_s_grid, levels=levels, colors="k", linewidths=0.3)
ax.set_xlabel(r"$s_\perp$ [Mpc/$h$]")
ax.set_ylabel(r"$s_\parallel$ [Mpc/$h$]")
ax.set_title(r"$\xi^s(s_\perp, s_\parallel)$ — Streaming Model")
ax.set_aspect("equal")
fig.colorbar(cs, ax=ax, label=r"$\xi^s$")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "xi_s_2d.png"), dpi=150)
print(f"\n  Saved plots/xi_s_2d.png")

# 7b. Multipoles
fig, ax = plt.subplots(figsize=(7, 5))
for ell in [0, 2, 4]:
    ax.plot(
        s_array,
        s_array**2 * multipoles[ell],
        label=rf"$\ell = {ell}$",
        marker="o",
        ms=4,
    )
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel(r"$s$ [Mpc/$h$]")
ax.set_ylabel(r"$s^2 \, \xi_\ell(s)$ [(Mpc/$h$)$^2$]")
ax.set_title("Multipoles — Streaming Model")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, "multipoles.png"), dpi=150)
print(f"  Saved plots/multipoles.png")

# 7c. Wedges
fig, ax = plt.subplots(figsize=(7, 5))
for label, w in zip(labels, wedges):
    ax.plot(s_array, s_array**2 * w, label=label, marker="s", ms=4)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel(r"$s$ [Mpc/$h$]")
ax.set_ylabel(r"$s^2 \, \xi(s, \Delta\mu)$ [(Mpc/$h$)$^2$]")
ax.set_title("Clustering Wedges — Streaming Model")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, "wedges.png"), dpi=150)
print(f"  Saved plots/wedges.png")

print("\nDone.")
