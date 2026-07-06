"""Environment-conditioned pairwise-velocity PDF on AbacusSummit c000:
measurements M1-M4 of docs/env_superposition_note.tex.

M1  Pair environment: (1+delta_R) at the minimum-image pair midpoint, R=10 and
    15 Mpc/h spherical top-hat, density traced by ALL haloes in the reduced
    catalogue (the M>=13 sample is too sparse: <N(R=10)> ~ 1.6). The pair's
    own two members are subtracted analytically (each contributes
    1/(nbar_tr V_R) to 1+delta when within R of the midpoint).
M2  Conditioned PDF: per-(r_perp, r_par) cell and per density slice (sextiles
    of the pair-weighted 1+delta at r3d<10), the first four moments of
    v_los -- the direct test of H1 (fixed-environment Gaussianity at small r)
    and of the mixture budget (how much of the global kurtosis/skewness the
    across-slice terms explain, Eq. 3-6 of the note).
M3  Mixture reconstruction at the PDF level: per representative FoG cell,
    KL(empirical || sum of slice Gaussians) vs KL(empirical || NIG at the
    cell's own four moments) vs Gaussian.
M4  Density-split streaming: a semi-parametric GaussianMixturePDF -- slice
    weights w_q(r_perp,r_par) and slice (m_q, sigma_q) measured from the
    pairs, Gaussian components analytic in v -- run through the identical
    streaming integral (y_max = 40) and scored against the same boxes'
    multipoles, with NIG and the raw empirical PDF as baselines.

Usage:
  --phase N   build the per-phase raw pair cache (positions read once;
              ~8 GB RAM, ~10 min; cache ~1 GB under data/measurements/)
  (no args)   run the M2/M3/M4 analysis from the caches
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import h5py
from scipy.spatial import cKDTree
from scipy import fft as sfft
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, "scripts")
import warnings
warnings.simplefilter("ignore")

import measure_abacus as MA
import streaming_vs_abacus as SVA
from calibrate_gh_lambda import gh_on_grid, kl
from empirical_pdf_test import EmpiricalPDF
from liulu import StreamingModel
from liulu.physics.base import VelocityPDF
from liulu.physics.velocity_pdf import (NIGPDF, SkewTPDF,
                                        _nig_params_from_moments, _gh_density)

OUTDIR = Path("data/measurements/abacus_envpdf")
ABACUS_DIR = "data/measurements/abacus_c000_z0p2_fine_M13p0"
PHASES = list(range(10))
LOGM_MIN = 13.0
RP_MAX, RPAR_MAX, VMAX = 15.0, 40.0, 4500.0
# smoothing radius -> FFT grid size (cells must stay well below R)
R_FIELDS = {3.0: 800, 5.0: 800, 10.0: 400, 15.0: 400}
N_SLICE = 6
CHUNK = 20_000_000

# conditioning-table grids: LOGARITHMIC at small separations (the moments are
# steep there; +-7% bins resolve them), widening naturally at large r where
# they vary slowly (fewer, better-populated cells -> less table noise). The
# caches store raw per-pair values, so the binning is an analysis-time choice.
RP_EDGES = np.concatenate([[0.0], np.geomspace(0.3, RP_MAX, 28)])
RPAR_EDGES = np.concatenate([[0.0], np.geomspace(0.3, RPAR_MAX, 36)])

# fine log s-grid for the deep-FoG figure (production grid is +-13%): +-3.5%
# bins down to s=0.8 -- the 2 x (2 Gpc/h)^3 volume keeps per-bin errors at the
# per-mille-to-percent level even this fine
S_EDGES_FINE = np.geomspace(0.8, 11.0, 39)


def _centres(edges):
    """Geometric centres for the log part; linear midpoint for the [0, e1) bin."""
    c = np.sqrt(edges[:-1] * edges[1:])
    c[0] = 0.5 * (edges[0] + edges[1])
    return c


RP_C = _centres(RP_EDGES)
RPAR_C = _centres(RPAR_EDGES)


def _phase_tag(phases):
    return "-".join(f"{p:03d}" for p in phases)


def _emp_cache_path():
    """Empirical-PDF histogram cache for the current PHASES (additive over
    phases; see scripts/empirical_pdf_abacus.py for the naming convention)."""
    return Path(ABACUS_DIR) / f"empirical_pdf_hist_rp15_rpar40_ph{_phase_tag(PHASES)}.npz"


# ── M1: per-phase pair cache with midpoint densities ─────────────────────

def tophat_smooth(counts, box, R):
    """FFT spherical top-hat smoothing of a gridded counts field."""
    n = counts.shape[0]
    ck = sfft.rfftn(counts.astype(np.float32))
    k1 = 2 * np.pi * sfft.fftfreq(n, d=box / n)
    kz = 2 * np.pi * sfft.rfftfreq(n, d=box / n)
    KR = R * np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2
                     + kz[None, None, :] ** 2)
    KR = np.where(KR > 0, KR, 1e-12)
    W = 3.0 * (np.sin(KR) - KR * np.cos(KR)) / KR ** 3
    W[0, 0, 0] = 1.0
    return sfft.irfftn(ck * W.astype(np.complex64), s=counts.shape)


def build_phase(ph):
    """v2 cache: midpoint (1+delta_R) for R in R_FIELDS, plus per-member
    (1+delta_R) at R=5,10 (for max/mean-member conditioning labels, M5)."""
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cache = OUTDIR / f"pairs_ph{ph:03d}_v2.npz"
    if cache.is_file():
        print(f"ph{ph:03d}: cached", flush=True)
        return
    t0 = time.time()
    path = MA.TEMPLATE.format(ph)
    with h5py.File(path, "r") as f:
        box = float(f.attrs["BoxSize"])
        mass = f["mass"][:]
        full = f["position"][:]
        pos_all = np.mod((full + box / 2.0).astype(np.float64), box)
        del full
        sel = np.log10(mass) >= LOGM_MIN
        del mass
        pos = pos_all[sel]
        full = f["velocity"][:]
        vel = full[sel].astype(np.float64)
        del full
    n_all = len(pos_all)
    nbar_tr = n_all / box ** 3
    print(f"ph{ph:03d}: {n_all:,} density tracers (nbar={nbar_tr:.2e}), "
          f"{len(pos):,} sample haloes ({time.time()-t0:.0f}s)", flush=True)

    # gridded counts (NGP) -> smoothed (1+delta) field per R, cells << R
    t1 = time.time()
    fields = {}
    for ngrid in sorted(set(R_FIELDS.values()), reverse=True):
        cellsz = box / ngrid
        idx = np.floor(pos_all / cellsz).astype(np.int64) % ngrid
        flat = (idx[:, 0] * ngrid + idx[:, 1]) * ngrid + idx[:, 2]
        counts = np.bincount(flat, minlength=ngrid ** 3).reshape(
            ngrid, ngrid, ngrid).astype(np.float32)
        del idx, flat
        mean_c = n_all / ngrid ** 3
        for R, ng in R_FIELDS.items():
            if ng == ngrid:
                fields[R] = (tophat_smooth(counts, box, R)
                             / mean_c).astype(np.float32)
        del counts
    del pos_all
    print(f"ph{ph:03d}: density fields built "
          f"(R={sorted(R_FIELDS)}, {time.time()-t1:.0f}s)", flush=True)

    def lookup(field, R, xyz):
        ngrid = R_FIELDS[R]
        gi = np.floor(xyz / (box / ngrid)).astype(np.int64) % ngrid
        return field[gi[:, 0], gi[:, 1], gi[:, 2]].astype(np.float64)

    # pair enumeration + label lookups
    t2 = time.time()
    tree = cKDTree(pos, boxsize=box)
    pairs = tree.query_pairs(float(np.hypot(RP_MAX, RPAR_MAX)),
                             output_type="ndarray")
    keys = (["rp", "rpar", "dvz"]
            + [f"mid{R:g}" for R in R_FIELDS]
            + [f"mem{R:g}{ab}" for R in (5.0, 10.0) for ab in "ij"])
    out = {k: [] for k in keys}
    kept = 0
    for k0 in range(0, len(pairs), CHUNK):
        pi = pairs[k0:k0 + CHUNK]
        i, j = pi[:, 0], pi[:, 1]
        d = pos[i] - pos[j]
        d -= box * np.round(d / box)
        rp = np.hypot(d[:, 0], d[:, 1])
        dz = d[:, 2]
        dvz = (vel[i, 2] - vel[j, 2]) * np.sign(dz)
        m = (rp < RP_MAX) & (np.abs(dz) < RPAR_MAX) & (np.abs(dvz) < VMAX)
        im, jm, dm = i[m], j[m], d[m]
        mid = np.mod(pos[im] - 0.5 * dm, box)
        dist = np.linalg.norm(dm, axis=1)
        out["rp"].append(rp[m].astype(np.float32))
        out["rpar"].append(np.abs(dz)[m].astype(np.float32))
        out["dvz"].append(dvz[m].astype(np.float32))
        for R in R_FIELDS:
            v_r = 1.0 / (nbar_tr * 4.0 / 3.0 * np.pi * R ** 3)
            opd = lookup(fields[R], R, mid) - 2.0 * (0.5 * dist < R) * v_r
            out[f"mid{R:g}"].append(np.maximum(opd, 0.0).astype(np.float32))
        for R in (5.0, 10.0):
            v_r = 1.0 / (nbar_tr * 4.0 / 3.0 * np.pi * R ** 3)
            self_mem = (1.0 + (dist < R)) * v_r    # the halo itself + partner
            for ab, hh in (("i", im), ("j", jm)):
                opd = lookup(fields[R], R, pos[hh]) - self_mem
                out[f"mem{R:g}{ab}"].append(
                    np.maximum(opd, 0.0).astype(np.float32))
        kept += int(m.sum())
    print(f"ph{ph:03d}: {len(pairs):,} pairs, {kept:,} kept "
          f"({time.time()-t2:.0f}s)", flush=True)
    np.savez(cache, **{k: np.concatenate(v) for k, v in out.items()},
             nbar_tr=nbar_tr, n_sample=len(pos), box=box)


# ── analysis helpers ─────────────────────────────────────────────────────

def load_pairs():
    """Load cached per-pair arrays; prefers the v2 caches (M5 labels)."""
    arr = None
    for ph in PHASES:
        p2 = OUTDIR / f"pairs_ph{ph:03d}_v2.npz"
        z = np.load(p2 if p2.is_file() else OUTDIR / f"pairs_ph{ph:03d}.npz")
        cols = [k for k in z.files if np.ndim(z[k]) == 1 and z[k].size > 1000]
        if arr is None:
            arr = {k: [] for k in cols}
        for k in arr:
            arr[k].append(z[k])
    P = {k: np.concatenate(v) for k, v in arr.items()}
    if "mid10" in P:                      # aliases for the v1 analysis paths
        P["opd10"], P["opd15"] = P["mid10"], P["mid15"]
    return P


def _pair_tag():
    """Conditioning label ('mem5max' if the v2 M5 caches are present, else
    'mid10') detected WITHOUT loading the big per-pair arrays -- np.load on a
    .npz is lazy, so reading `.files` is cheap. Lets _m4_curves check its plot
    cache before paying the ~20 GB pair load on a cached rerun."""
    for ph in PHASES:
        for name in (f"pairs_ph{ph:03d}_v2.npz", f"pairs_ph{ph:03d}.npz"):
            p = OUTDIR / name
            if p.is_file():
                return "mem5max" if "mem5i" in np.load(p).files else "mid10"
    return "mid10"


def cell_slice_moments(P, label, edges):
    """Per-(rp,rpar) cell, per label slice: counts and v-moment sums.
    `label` is a column name or a per-pair values array."""
    vals = P[label] if isinstance(label, str) else label
    n_sl = len(edges) - 1
    n_rp = len(RP_C)
    n_rpar = len(RPAR_C)
    irp = np.clip(np.searchsorted(RP_EDGES, P["rp"]) - 1, 0, n_rp - 1
                  ).astype(np.int32)
    irpar = np.clip(np.searchsorted(RPAR_EDGES, P["rpar"]) - 1, 0, n_rpar - 1
                    ).astype(np.int32)
    isl = np.clip(np.searchsorted(edges, vals) - 1, 0, n_sl - 1)
    flat = (irp.astype(np.int64) * n_rpar + irpar) * n_sl + isl
    nbins = n_rp * n_rpar * n_sl
    v = P["dvz"].astype(np.float64)
    sums = {}
    sums["n"] = np.bincount(flat, minlength=nbins).astype(np.float64)
    for p in (1, 2, 3, 4):
        sums[p] = np.bincount(flat, weights=v ** p, minlength=nbins)
    shape = (n_rp, n_rpar, n_sl)
    return {k: a.reshape(shape) for k, a in sums.items()}


def moments_from_sums(S):
    """(mean, var, gamma1, gamma2) from raw power sums; NaN where n<30."""
    with np.errstate(all="ignore"):
        n = S["n"]
        m1 = S[1] / n
        m2 = S[2] / n - m1 ** 2
        m3 = S[3] / n - 3 * m1 * S[2] / n + 2 * m1 ** 3
        m4 = (S[4] / n - 4 * m1 * S[3] / n + 6 * m1 ** 2 * S[2] / n
              - 3 * m1 ** 4)
        g1 = m3 / m2 ** 1.5
        g2 = m4 / m2 ** 2 - 3.0
        bad = n < 30
        for a in (m1, m2, g1, g2):
            a[bad] = np.nan
    return m1, m2, g1, g2


class MixturePDF(VelocityPDF):
    """Semi-parametric density-split mixture: measured slice weights and
    moments per (r_perp, r_par); components analytic in v, either Gaussian
    (slice mean+sigma) or NIG (slice mean+sigma+skewness+kurtosis via the
    closed-form inversion, Gaussian fallback outside the NIG domain).
    Falls back to `fallback` (global NIG) where cell statistics are poor."""

    def __init__(self, S, m1, m2, g1, g2, fallback, components="gauss",
                 min_cell=500, min_slice=30):
        self.components = components
        rp_c, rpar_c = RP_C, RPAR_C
        tot = S["n"].sum(axis=2)
        w = S["n"] / np.maximum(tot[:, :, None], 1.0)
        ok = (tot >= min_cell) & np.all(
            (S["n"] >= min_slice) | (w < 1e-3), axis=2) & np.all(
            np.isfinite(np.where(w > 1e-3, m2, 1.0)) &
            (np.where(w > 1e-3, m2, 1.0) > 0), axis=2)
        # edge-pad grids to zero separation (cf. EmpiricalPDF)
        rp_g = np.concatenate([[0.0], rp_c])
        rpar_g = np.concatenate([[0.0], rpar_c])

        def pad(a):
            a = np.concatenate([a[:1], a], axis=0)
            return np.concatenate([a[:, :1], a], axis=1)
        kw = dict(method="linear", bounds_error=False, fill_value=np.nan)
        self._interp = []
        for q in range(S["n"].shape[2]):
            m1q = np.where(np.isfinite(m1[:, :, q]), m1[:, :, q], 0.0)
            m2q = np.where(np.isfinite(m2[:, :, q]) & (m2[:, :, q] > 0),
                           m2[:, :, q], 1.0)
            g1q = np.where(np.isfinite(g1[:, :, q]), g1[:, :, q], 0.0)
            g2q = np.where(np.isfinite(g2[:, :, q]), g2[:, :, q], 0.0)
            self._interp.append(tuple(
                RegularGridInterpolator((rp_g, rpar_g), pad(a), **kw)
                for a in (w[:, :, q], m1q, np.sqrt(m2q), g1q, g2q)))
        self._ok = RegularGridInterpolator((rp_g, rpar_g),
                                           pad(ok.astype(np.float64)), **kw)
        self._fallback = fallback

    def __call__(self, v_los, r_perp, r_par):
        v, rp, rpar = np.broadcast_arrays(
            np.asarray(v_los, float), np.asarray(r_perp, float),
            np.asarray(r_par, float))
        pts = np.column_stack([rp.ravel(), rpar.ravel()])
        vf = v.ravel()
        p = np.zeros(v.size)
        wsum = np.zeros(v.size)
        for wi, mi, si, g1i, g2i in self._interp:
            w = wi(pts)
            m = mi(pts)
            s = np.maximum(si(pts), 1.0)
            z = (vf - m) / s
            comp = np.exp(-0.5 * z * z) / (s * np.sqrt(2 * np.pi))
            if self.components == "nig":
                g1 = g1i(pts)
                g2 = g2i(pts)
                with np.errstate(all="ignore"):
                    al, be, de, mu, valid = _nig_params_from_moments(
                        m, s ** 2, g1, g2)
                    pn = _gh_density(vf, al, be, de, -0.5, mu)
                use = valid & np.isfinite(pn) & (pn >= 0)
                comp = np.where(use, pn, comp)
            p += w * comp
            wsum += w
        with np.errstate(invalid="ignore"):
            p = np.where(wsum > 0, p / np.where(wsum > 0, wsum, 1.0), np.nan)
        good = (self._ok(pts) > 0.5) & np.isfinite(p)
        if not np.all(good):
            pf = self._fallback(v, rp, rpar).ravel()
            p = np.where(good, p, pf)
        return p.reshape(v.shape)


class SingleSlicePDF(VelocityPDF):
    """One environment slice of a fitted MixturePDF: that slice's conditional
    v-PDF evaluated at every (r_perp, r_par) -- i.e. the redshift-space signal
    of a single density slice on its own. The mixture weight is dropped (the
    slice component is already a normalised density in v); we fall back to the
    mixture's global fallback where the slice is unpopulated (w<1e-3) or the
    cell is ill-determined, exactly as MixturePDF gates its own components, so
    the weighted sum of the slice signals tracks the total mixture."""

    def __init__(self, mix, q):
        self.components = mix.components
        (self._wi, self._mi, self._si,
         self._g1i, self._g2i) = mix._interp[q]
        self._ok = mix._ok
        self._fallback = mix._fallback

    def __call__(self, v_los, r_perp, r_par):
        v, rp, rpar = np.broadcast_arrays(
            np.asarray(v_los, float), np.asarray(r_perp, float),
            np.asarray(r_par, float))
        pts = np.column_stack([rp.ravel(), rpar.ravel()])
        vf = v.ravel()
        m = self._mi(pts)
        s = np.maximum(self._si(pts), 1.0)
        z = (vf - m) / s
        comp = np.exp(-0.5 * z * z) / (s * np.sqrt(2 * np.pi))
        if self.components == "nig":
            with np.errstate(all="ignore"):
                al, be, de, mu, valid = _nig_params_from_moments(
                    m, s ** 2, self._g1i(pts), self._g2i(pts))
                pn = _gh_density(vf, al, be, de, -0.5, mu)
            use = valid & np.isfinite(pn) & (pn >= 0)
            comp = np.where(use, pn, comp)
        good = ((self._ok(pts) > 0.5) & (self._wi(pts) > 1e-3)
                & np.isfinite(comp))
        if not np.all(good):
            pf = self._fallback(v, rp, rpar).ravel()
            comp = np.where(good, comp, pf)
        return comp.reshape(v.shape)


# ── analysis driver ──────────────────────────────────────────────────────

def analyse():
    P = load_pairs()
    npair = len(P["rp"])
    r3d = np.hypot(P["rp"], P["rpar"])
    print(f"{npair:,} pairs loaded ({len(PHASES)} phases)")

    for opd_key, R in (("opd10", 10.0), ("opd15", 15.0)):
        print(f"\n{'='*88}\n===== conditioning on (1+delta_{R:g}) at the pair "
              f"midpoint =====\n{'='*88}")
        sub = P[opd_key][r3d < 10.0]
        edges = np.quantile(sub, np.linspace(0, 1, N_SLICE + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        print("slice edges (1+delta), pair-weighted sextiles at r3d<10: "
              + " ".join(f"{e:.2f}" for e in edges[1:-1]))
        S = cell_slice_moments(P, opd_key, edges)
        m1, m2, g1, g2 = moments_from_sums(S)

        # ── H1: per-slice Gaussianity, pair-weighted over cell groups ──
        R3 = np.hypot(RP_C[:, None], RPAR_C[None, :])
        groups = {"FoG (r3d<6)": R3 < 6,
                  "transition (6-15)": (R3 >= 6) & (R3 < 15)}
        # global per-cell moments = slice-summed sums
        Sg = {k: S[k].sum(axis=2) for k in S}
        m1g, m2g, g1g, g2g = moments_from_sums(
            {k: v[:, :, None] for k, v in Sg.items()})
        for gname, gmask in groups.items():
            w_cell = np.where(gmask, Sg["n"], 0.0)

            def wavg(x, w3=None):
                w = w_cell[:, :, None] * (S["n"] / np.maximum(
                    Sg["n"][:, :, None], 1)) if w3 is None else w3
                good = np.isfinite(x) & (w > 0)
                return (np.where(good, x * w, 0).sum(axis=(0, 1))
                        / np.maximum(np.where(good, w, 0).sum(axis=(0, 1)), 1))
            g1_s = wavg(np.abs(g1))
            g2_s = wavg(g2)
            gg1 = np.nansum(np.abs(g1g[:, :, 0]) * w_cell) / w_cell.sum()
            gg2 = np.nansum(g2g[:, :, 0] * w_cell) / w_cell.sum()
            print(f"\n  [{gname}]  global per-cell: <|g1|>={gg1:.2f} "
                  f"<g2>={gg2:.2f}")
            print("    slice:      " + " ".join(f"q{q+1:d}" .rjust(7)
                                                for q in range(N_SLICE)))
            print("    <|gamma1|>: " + " ".join(f"{x:7.2f}" for x in g1_s))
            print("    <gamma2>:   " + " ".join(f"{x:7.2f}" for x in g2_s))

            # mixture budget: kurtosis of slice-Gaussian mixture vs actual
            with np.errstate(all="ignore"):
                w3 = S["n"] / np.maximum(Sg["n"][:, :, None], 1)
                mbar = np.nansum(w3 * m1, axis=2)
                dm = m1 - mbar[:, :, None]
                mu2 = np.nansum(w3 * (m2 + dm ** 2), axis=2)
                mu3 = np.nansum(w3 * (dm ** 3 + 3 * dm * m2), axis=2)
                mu4 = np.nansum(w3 * (dm ** 4 + 6 * dm ** 2 * m2
                                      + 3 * m2 ** 2), axis=2)
                g1_mix = mu3 / mu2 ** 1.5
                g2_mix = mu4 / mu2 ** 2 - 3.0
            f1 = np.nansum(g1_mix * w_cell) / w_cell.sum()
            f2 = np.nansum(g2_mix * w_cell) / w_cell.sum()
            print(f"    slice-Gaussian mixture reproduces: <g1>={f1:.2f} "
                  f"<g2>={f2:.2f}  (vs actual "
                  f"{np.nansum(g1g[:, :, 0]*w_cell)/w_cell.sum():.2f} / "
                  f"{gg2:.2f})")

        # ── M3: KL per representative FoG cell ─────────────────────────
        print("\n  M3: KL(emp || model) per cell [nats]; "
              "mixG/mixN = slice Gaussians / slice NIGs")
        print(f"  {'rp':>5} {'rpar':>5} | {'npair':>8} | {'mixG':>8} "
              f"{'mixN':>8} {'NIG':>8} {'Gauss':>8}")
        v_edges = np.arange(-VMAX, VMAX + 1e-9, 15.0)
        v_c = 0.5 * (v_edges[:-1] + v_edges[1:])
        dv = 15.0
        for (rp0, rpar0) in [(1.25, 1.25), (1.25, 3.75), (2.75, 2.75),
                             (4.75, 1.25), (2.75, 7.75), (7.75, 3.75)]:
            irp0 = int(np.clip(np.searchsorted(RP_EDGES, rp0) - 1, 0,
                               len(RP_C) - 1))
            irpar0 = int(np.clip(np.searchsorted(RPAR_EDGES, rpar0) - 1, 0,
                                 len(RPAR_C) - 1))
            msk = ((P["rp"] >= RP_EDGES[irp0])
                   & (P["rp"] < RP_EDGES[irp0 + 1])
                   & (P["rpar"] >= RPAR_EDGES[irpar0])
                   & (P["rpar"] < RPAR_EDGES[irpar0 + 1]))
            vv = P["dvz"][msk]
            if len(vv) < 2000:
                continue
            h, _ = np.histogram(vv, bins=v_edges)
            pn = h / (h.sum() * dv)
            rp0, rpar0 = RP_C[irp0], RPAR_C[irpar0]   # report true centres
            # mixtures over slices (Gaussian and NIG components)
            q_mixg = np.zeros_like(v_c)
            q_mixn = np.zeros_like(v_c)
            for q in range(N_SLICE):
                nq = S["n"][irp0, irpar0, q]
                if nq < 30 or not np.isfinite(m2[irp0, irpar0, q]):
                    continue
                wq = nq / Sg["n"][irp0, irpar0]
                mq, vq = m1[irp0, irpar0, q], m2[irp0, irpar0, q]
                sq = np.sqrt(vq)
                gau = (np.exp(-0.5 * ((v_c - mq) / sq) ** 2)
                       / (sq * np.sqrt(2 * np.pi)))
                q_mixg += wq * gau
                comp = gh_on_grid(-0.5, mq, vq, g1[irp0, irpar0, q],
                                  g2[irp0, irpar0, q], v_c)
                q_mixn += wq * (comp if comp is not None
                                and np.all(np.isfinite(comp)) else gau)
            # cell-global moments -> NIG and Gaussian
            mg, vg = m1g[irp0, irpar0, 0], m2g[irp0, irpar0, 0]
            gg1c, gg2c = g1g[irp0, irpar0, 0], g2g[irp0, irpar0, 0]
            q_nig = gh_on_grid(-0.5, mg, vg, gg1c, gg2c, v_c)
            q_gau = (np.exp(-0.5 * ((v_c - mg) ** 2 / vg))
                     / np.sqrt(2 * np.pi * vg))
            kls = [kl(pn, qq, dv) if qq is not None else np.nan
                   for qq in (q_mixg, q_mixn, q_nig, q_gau)]
            print(f"  {rp0:5.2f} {rpar0:5.2f} | {int(len(vv)):8,} | "
                  + " ".join(f"{x:8.4f}" for x in kls))

        # ── M4: density-split streaming vs baselines ───────────────────
        print("\n  M4: streaming with the density-split Gaussian mixture "
              f"(R={R:g})")
        xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR, phases=PHASES)
        xiS_avg = xiS.mean(0)
        mom_avg = SVA.weighted_mean_moments(moms)
        xi_real, mm = SVA.build_inputs(meta["r"], meta["s_edges"][-1],
                                       xiR.mean(0), mom_avg, meta["r_xi"])
        s_c = meta["s"]
        keep = s_c <= 10.5
        sk = s_c[keep]
        edges_keep = meta["s_edges"][: keep.sum() + 1]
        nig_pdf = NIGPDF(mm)

        def binned(pdf):
            return StreamingModel(xi_real, pdf, aH=meta["aH"], y_max=RPAR_MAX,
                                  n_y=1200).multipoles_binned(edges_keep,
                                                              ell_max=2)
        mp = {"mixG": binned(MixturePDF(S, m1, m2, g1, g2, fallback=nig_pdf,
                                        components="gauss")),
              "mixN": binned(MixturePDF(S, m1, m2, g1, g2, fallback=nig_pdf,
                                        components="nig")),
              "NIG": binned(nig_pdf)}
        emp_cache = _emp_cache_path()
        if emp_cache.is_file():
            z = np.load(emp_cache)
            mp["emp"] = binned(EmpiricalPDF(z["H"], z["rp_c"], z["rpar_c"],
                                            z["v_c"], 15.0))
        for ell, mi in ((0, 0), (2, 1)):
            print(f"    frac resid xi_{ell} [%]:  s = "
                  + " ".join(f"{s:>6.2f}" for s in sk))
            for t in mp:
                fr = ((mp[t][ell] - xiS_avg[mi][: len(sk)])
                      / xiS_avg[mi][: len(sk)] * 100)
                print(f"      {t:4s} " + " ".join(f"{x:+6.1f}" for x in fr))


STYLE_M4 = {"NIG mixture (6 density slices)": ("#2ca02c", "-", 2.4),
            "global NIG": ("#1f77b4", "--", 1.8),
            "Gaussian mixture": ("#ff7f0e", ":", 1.8),
            "empirical PDF": ("#737373", "-.", 1.6)}


def _m4_curves():
    """Compute (or load cached) M4 multipoles for the figure. Conditions on
    the M5-winning label (max-member 1+delta_5) when the v2 caches are
    present, else the midpoint 1+delta_10."""
    tag = _pair_tag()
    fine = _load_fine_multipoles()
    grid = (f"sfine{len(S_EDGES_FINE) - 1}" if fine is not None else "prod")
    # box count is in the name so the 2-box and 10-box caches never collide
    cache = OUTDIR / f"m4_plot_cache_{tag}_{grid}_{len(PHASES)}box_loggrid.npz"
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        return (z["sk"], z["meas"], z["err"], str(z["tag"]),
                {str(n): (z[f"mp0_{i}"], z[f"mp2_{i}"])
                 for i, n in enumerate(z["names"])})
    P = load_pairs()                  # only the recompute path needs the arrays
    r3d = np.hypot(P["rp"], P["rpar"])
    vals = (np.maximum(P["mem5i"], P["mem5j"]) if tag == "mem5max"
            else P["opd10"])
    edges = np.quantile(vals[r3d < 10.0], np.linspace(0, 1, N_SLICE + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    S = cell_slice_moments(P, vals, edges)
    m1, m2, g1, g2 = moments_from_sums(S)

    xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR, phases=PHASES)
    mom_avg = SVA.weighted_mean_moments(moms)
    xi_real, mm = SVA.build_inputs(meta["r"], meta["s_edges"][-1],
                                   xiR.mean(0), mom_avg, meta["r_xi"])
    if fine is not None:
        sk, meas_f, err_f, edges_keep = fine
        meas = np.stack([meas_f[0], meas_f[1]])
        err = np.stack([err_f[0], err_f[1]])
    else:
        _, xiS_all, _, _, _ = SVA.load_boxes(ABACUS_DIR)  # 25-box scatter
        xiS_avg = xiS.mean(0)
        xiS_err = xiS_all.std(0, ddof=1) / np.sqrt(len(PHASES))
        s_c = meta["s"]
        keep = s_c <= 10.5
        sk = s_c[keep]
        edges_keep = meta["s_edges"][: keep.sum() + 1]
        meas = np.stack([xiS_avg[0][: len(sk)], xiS_avg[1][: len(sk)]])
        err = np.stack([xiS_err[0][: len(sk)], xiS_err[1][: len(sk)]])
    nig_pdf = NIGPDF(mm)

    def binned(pdf):
        return StreamingModel(xi_real, pdf, aH=meta["aH"], y_max=RPAR_MAX,
                              n_y=1200).multipoles_binned(edges_keep, ell_max=2)
    curves = {
        "NIG mixture (6 density slices)": binned(
            MixturePDF(S, m1, m2, g1, g2, fallback=nig_pdf, components="nig")),
        "global NIG": binned(nig_pdf),
        "Gaussian mixture": binned(
            MixturePDF(S, m1, m2, g1, g2, fallback=nig_pdf,
                       components="gauss")),
    }
    emp_cache = _emp_cache_path()
    if emp_cache.is_file():
        z = np.load(emp_cache)
        curves["empirical PDF"] = binned(
            EmpiricalPDF(z["H"], z["rp_c"], z["rpar_c"], z["v_c"], 15.0))
    names = list(curves)
    np.savez(cache, sk=sk, meas=meas, err=err, names=np.array(names), tag=tag,
             **{f"mp0_{i}": curves[n][0] for i, n in enumerate(names)},
             **{f"mp2_{i}": curves[n][2] for i, n in enumerate(names)})
    return (sk, meas, err, tag,
            {n: (curves[n][0], curves[n][2]) for n in names})


def measure_fine_multipoles():
    """Redshift-space multipoles of the SAME boxes on the fine log s-grid
    (for the deep-FoG figure; the production grid's +-13% bins are coarse
    there). Cheap: one catalogue load + one pycorr smu call per phase."""
    from pycorr import TwoPointCorrelationFunction
    mu_edges = np.linspace(-1.0, 1.0, 201)
    nb = len(S_EDGES_FINE) - 1
    for ph in PHASES:
        cache = OUTDIR / f"xiS_sfine{nb}_ph{ph:03d}.npz"
        if cache.is_file():
            print(f"ph{ph:03d}: fine multipoles cached", flush=True)
            continue
        t0 = time.time()
        pos, vel, m_sel, box, z, Om0, H0 = MA.load_halos_min(ph, LOGM_MIN)
        aH = MA.cosmo_aH(z, Om0, H0)
        p = pos.copy()
        p[:, 2] = np.mod(pos[:, 2] + vel[:, 2] / aH, box)
        res = TwoPointCorrelationFunction(
            mode="smu", edges=(S_EDGES_FINE, mu_edges), boxsize=box, los="z",
            position_type="xyz", data_positions1=MA.xyz(p))
        _, poles = res(ells=(0, 2), return_sep=True)
        np.savez(cache, xiS=np.asarray(poles, float), s_edges=S_EDGES_FINE,
                 s_c=MA.geo_centres(S_EDGES_FINE), aH=aH, n=len(p))
        print(f"ph{ph:03d}: fine multipoles measured "
              f"({time.time()-t0:.0f}s)", flush=True)


def _load_fine_multipoles():
    """(sk, meas[2,n], err[2,n], edges) from the fine-grid caches, or None."""
    nb = len(S_EDGES_FINE) - 1
    paths = [OUTDIR / f"xiS_sfine{nb}_ph{ph:03d}.npz" for ph in PHASES]
    if not all(p.is_file() for p in paths):
        return None
    xiS = np.stack([np.load(p)["xiS"] for p in paths])
    z0 = np.load(paths[0])
    err = xiS.std(0, ddof=1) / np.sqrt(len(paths))
    return z0["s_c"], xiS.mean(0), err, z0["s_edges"]


def _streaming_setup():
    xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR, phases=PHASES)
    xiS_avg = xiS.mean(0)
    mom_avg = SVA.weighted_mean_moments(moms)
    xi_real, mm = SVA.build_inputs(meta["r"], meta["s_edges"][-1],
                                   xiR.mean(0), mom_avg, meta["r_xi"])
    s_c = meta["s"]
    keep = s_c <= 10.5
    return dict(xi_real=xi_real, mm=mm, aH=meta["aH"], sk=s_c[keep],
                edges_keep=meta["s_edges"][: keep.sum() + 1],
                meas0=xiS_avg[0][: keep.sum()], meas2=xiS_avg[1][: keep.sum()])


def m5():
    """Conditioning-variable sweep: rank candidate pair-environment labels by
    the residual within-slice kurtosis over FoG cells, then run the
    density-split NIG-mixture streaming model for the leading candidates."""
    P = load_pairs()
    if "mid3" not in P:
        raise SystemExit("v2 pair caches required -- rerun --phase builds")
    r3d = np.hypot(P["rp"], P["rpar"])
    labels = {
        "mid3": P["mid3"], "mid5": P["mid5"],
        "mid10": P["mid10"], "mid15": P["mid15"],
        "mem5max": np.maximum(P["mem5i"], P["mem5j"]),
        "mem5mean": 0.5 * (P["mem5i"] + P["mem5j"]),
        "mem10max": np.maximum(P["mem10i"], P["mem10j"]),
        "mem10mean": 0.5 * (P["mem10i"] + P["mem10j"]),
    }
    R3 = np.hypot(RP_C[:, None], RPAR_C[None, :])
    gmask = R3 < 6

    def sextile_edges(vals, n_slice=N_SLICE):
        e = np.quantile(vals[r3d < 10.0], np.linspace(0, 1, n_slice + 1))
        e[0], e[-1] = -np.inf, np.inf
        return e

    def rank_metrics(S):
        m1, m2, g1, g2 = moments_from_sums(S)
        tot = S["n"].sum(axis=2)
        w_cell = np.where(gmask, tot, 0.0)
        w3 = S["n"] / np.maximum(tot[:, :, None], 1)
        wfull = w_cell[:, :, None] * w3
        good = np.isfinite(g2) & (wfull > 0)
        res_g2 = (np.where(good, g2 * wfull, 0).sum()
                  / np.where(good, wfull, 0).sum())
        good1 = np.isfinite(g1) & (wfull > 0)
        res_g1 = (np.where(good1, np.abs(g1) * wfull, 0).sum()
                  / np.where(good1, wfull, 0).sum())
        # kurtosis of the slice-Gaussian mixture (across-slice part)
        with np.errstate(all="ignore"):
            mbar = np.nansum(w3 * m1, axis=2)
            dm = m1 - mbar[:, :, None]
            mu2 = np.nansum(w3 * (m2 + dm ** 2), axis=2)
            mu4 = np.nansum(w3 * (dm ** 4 + 6 * dm ** 2 * m2
                                  + 3 * m2 ** 2), axis=2)
            g2_mix = mu4 / mu2 ** 2 - 3.0
        f_mix = np.nansum(g2_mix * w_cell) / w_cell.sum()
        return res_g1, res_g2, f_mix

    print(f"{len(P['rp']):,} pairs | ranking over FoG cells (r3d<6), "
          f"{N_SLICE} pair-weighted sextiles per label")
    print(f"{'label':>10} | {'resid <|g1|>':>12} {'resid <g2>':>11} "
          f"{'mix-explained g2':>16}")
    S_cache = {}
    scores = {}
    for name, vals in labels.items():
        S = cell_slice_moments(P, vals, sextile_edges(vals))
        S_cache[name] = (S, vals)
        r1, r2, fm = rank_metrics(S)
        scores[name] = r2
        print(f"{name:>10} | {r1:12.2f} {r2:11.2f} {fm:16.2f}")
    order = sorted(scores, key=scores.get)
    print("ranking (lower residual <g2> = better): " + " > ".join(order))

    # ── streaming test: baseline + top candidates (+ winner at 12 slices) ─
    st = _streaming_setup()
    nig_pdf = NIGPDF(st["mm"])

    def binned(pdf):
        return StreamingModel(st["xi_real"], pdf, aH=st["aH"],
                              y_max=RPAR_MAX,
                              n_y=1200).multipoles_binned(st["edges_keep"],
                                                          ell_max=2)
    cands = list(dict.fromkeys(["mid10"] + order[:2]))
    runs = {}
    for name in cands:
        S, vals = S_cache[name]
        m1, m2, g1, g2 = moments_from_sums(S)
        runs[f"{name} x{S['n'].shape[2]}"] = binned(
            MixturePDF(S, m1, m2, g1, g2, fallback=nig_pdf, components="nig"))
    # winner with 12 slices
    wname = order[0]
    vals = labels[wname]
    S12 = cell_slice_moments(P, vals, sextile_edges(vals, 12))
    m1, m2, g1, g2 = moments_from_sums(S12)
    runs[f"{wname} x12"] = binned(
        MixturePDF(S12, m1, m2, g1, g2, fallback=nig_pdf, components="nig"))
    runs["global NIG"] = binned(nig_pdf)

    for ell, meas in ((0, st["meas0"]), (2, st["meas2"])):
        print(f"\nfrac resid xi_{ell} [%]:  s = "
              + " ".join(f"{s:>6.2f}" for s in st["sk"]))
        for name, mp in runs.items():
            fr = (mp[ell] - meas) / meas * 100
            print(f"  {name:>14s} " + " ".join(f"{x:+6.1f}" for x in fr))


def plot_m4(out="plots/env_split_streaming.pdf"):
    """Figure: monopole/quadrupole, density-split mixtures vs baselines vs
    the same-box measurement (M4 comparison, M5-winning label)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sk, measA, errA, tag, curves = _m4_curves()
    cond = (r"$\max_{\rm member}(1+\delta_5)$" if tag == "mem5max"
            else r"$1+\delta_{10}$ at the pair midpoint")
    models = {n: (mp, *STYLE_M4[n]) for n, mp in curves.items()}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.1, 1]})
    for col, (ell, mi) in enumerate(((0, 0), (2, 1))):
        top, bot = axes[0, col], axes[1, col]
        meas, err = measA[mi], errA[mi]
        top.errorbar(sk, sk ** 2 * meas, yerr=sk ** 2 * err, fmt="o", ms=3.2,
                     capsize=1.5, color="k",
                     label=f"measured ({len(PHASES)} boxes)", zorder=6)
        # xi0 stays positive over this s-range, so a fractional residual is fine;
        # xi2 crosses zero (twice), where Dxi2/xi2 diverges -- show the s^2-weighted
        # DIFFERENCE s^2(model-data) instead, which is finite everywhere and reads
        # off directly as the vertical gap in the s^2 xi2 panel above.
        with np.errstate(invalid="ignore", divide="ignore"):
            band = 100 * err / np.abs(meas) if ell == 0 else sk ** 2 * err
            bot.fill_between(sk, -band, band, color="0.88", zorder=0)
        bot.axhline(0, color="k", lw=0.6)
        resid_max = 0.0
        for name, (mp, c, ls, lw) in models.items():
            pl = mp[0] if ell == 0 else mp[1]
            top.plot(sk, sk ** 2 * pl, ls, color=c, lw=lw, label=name)
            with np.errstate(invalid="ignore", divide="ignore"):
                resid = (100 * (pl - meas) / meas if ell == 0
                         else sk ** 2 * (pl - meas))
            bot.plot(sk, resid, ls, color=c, lw=lw)
            resid_max = max(resid_max, float(np.nanmax(np.abs(resid))))
        top.set_xscale("log")
        bot.set_xscale("log")
        bot.set_xlim(sk.min() * 0.94, sk.max() * 1.06)
        ticks = [t for t in (0.8, 1, 1.5, 2, 3, 5, 7, 10)
                 if sk.min() * 0.94 <= t <= sk.max() * 1.06]
        bot.set_xticks(ticks)
        bot.set_xticklabels([f"{t:g}" for t in ticks])
        bot.minorticks_off()
        top.set_ylabel(rf"$s^2\,\xi_{{{ell}}}(s)$  $[(\mathrm{{Mpc}}/h)^2]$")
        top.set_title(rf"$\ell={ell}$")
        top.grid(alpha=0.15, lw=0.5)
        bot.grid(alpha=0.15, lw=0.5)
        bot.set_xlabel(r"$s$  $[\mathrm{Mpc}/h]$")
        if ell == 0:
            bot.set_ylabel(r"$\Delta\xi_0/\xi_0$  [%]")
            bot.set_ylim(-11, 11)
        else:
            bot.set_ylabel(r"$s^2\,\Delta\xi_2$  $[(\mathrm{Mpc}/h)^2]$")
            lim = 1.15 * max(resid_max, float(np.nanmax(band)))
            bot.set_ylim(-lim, lim)
    axes[0, 0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle(r"Density-split streaming model, AbacusSummit c000 "
                 r"$\log_{10}M\geq13$ ($z=0.2$): conditioning on " + cond
                 + r", 6 slices, $y_{\max}=40\,\mathrm{Mpc}/h$", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


def plot_env_slices(out="plots/env_split_slices.pdf"):
    """Figure: the streaming-model redshift-space multipoles of EACH density
    slice on its own (the mixture's environment components), coloured
    underdense->overdense, with the total mixture and the measured multipoles
    for reference. Each curve is the streaming integral of the GLOBAL 1+xi(r)
    with that one slice's conditional v-PDF -- isolating how the FoG quadrupole
    deepens with environment density, the physics the density split captures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    tag = _pair_tag()
    cond = (r"$\max_{\rm member}(1+\delta_5)$" if tag == "mem5max"
            else r"$1+\delta_{10}$ at the pair midpoint")

    # measured multipoles (cheap: the fine-grid caches, else the box scatter)
    fine = _load_fine_multipoles()
    if fine is not None:
        sk, meas_f, err_f, edges_keep = fine
        meas = np.stack([meas_f[0], meas_f[1]])
        err = np.stack([err_f[0], err_f[1]])
    else:
        xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR, phases=PHASES)
        s_c = meta["s"]; keep = s_c <= 10.5
        sk = s_c[keep]; edges_keep = meta["s_edges"][: keep.sum() + 1]
        _, xiS_all, _, _, _ = SVA.load_boxes(ABACUS_DIR)
        xiS_err = xiS_all.std(0, ddof=1) / np.sqrt(len(PHASES))
        meas = np.stack([xiS.mean(0)[0][: len(sk)], xiS.mean(0)[1][: len(sk)]])
        err = np.stack([xiS_err[0][: len(sk)], xiS_err[1][: len(sk)]])

    # the per-slice curves are cached; check BEFORE the ~20 GB pair load
    grid = f"sfine{len(S_EDGES_FINE) - 1}" if fine is not None else "prod"
    cache = OUTDIR / f"env_slices_cache_{tag}_{grid}_{len(PHASES)}box.npz"
    if cache.is_file():
        z = np.load(cache)
        mp0, mp2 = z["mp0"], z["mp2"]
        tot0, tot2 = z["tot0"], z["tot2"]
        slice_med, sk = z["slice_med"], z["sk"]
    else:
        P = load_pairs()
        vals = (np.maximum(P["mem5i"], P["mem5j"]) if tag == "mem5max"
                else P["opd10"])
        r3d = np.hypot(P["rp"], P["rpar"])
        sub = vals[r3d < 10.0]
        qedges = np.quantile(sub, np.linspace(0, 1, N_SLICE + 1))
        isl = np.clip(np.searchsorted(qedges, sub) - 1, 0, N_SLICE - 1)
        slice_med = np.array([np.median(sub[isl == q]) for q in range(N_SLICE)])
        edges = qedges.copy(); edges[0], edges[-1] = -np.inf, np.inf
        S = cell_slice_moments(P, vals, edges)
        m1, m2, g1, g2 = moments_from_sums(S)
        xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR, phases=PHASES)
        mom_avg = SVA.weighted_mean_moments(moms)
        xi_real, mm = SVA.build_inputs(meta["r"], meta["s_edges"][-1],
                                       xiR.mean(0), mom_avg, meta["r_xi"])
        nig_pdf = NIGPDF(mm)
        mix = MixturePDF(S, m1, m2, g1, g2, fallback=nig_pdf, components="nig")

        def binned(pdf):
            return StreamingModel(xi_real, pdf, aH=meta["aH"], y_max=RPAR_MAX,
                                  n_y=1200).multipoles_binned(edges_keep,
                                                              ell_max=2)
        slc = [binned(SingleSlicePDF(mix, q)) for q in range(N_SLICE)]
        mp0 = np.stack([c[0] for c in slc])
        mp2 = np.stack([c[2] for c in slc])
        tc = binned(mix)
        tot0, tot2 = tc[0], tc[2]
        np.savez(cache, mp0=mp0, mp2=mp2, tot0=tot0, tot2=tot2, sk=sk,
                 slice_med=slice_med)
    mp = [mp0, mp2]
    tot = [tot0, tot2]

    cmap = plt.cm.coolwarm
    norm = Normalize(vmin=0, vmax=N_SLICE - 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    for col, ell in enumerate((0, 2)):
        ax = axes[col]
        ax.errorbar(sk, sk ** 2 * meas[col], yerr=sk ** 2 * err[col], fmt="o",
                    ms=3.0, capsize=1.5, color="k", zorder=6,
                    label="measured (all env.)")
        ax.plot(sk, sk ** 2 * tot[col], "-", color="k", lw=1.7, zorder=5,
                label="total mixture")
        for q in range(N_SLICE):
            ax.plot(sk, sk ** 2 * mp[col][q], color=cmap(norm(q)), lw=1.6)
        ax.set_xscale("log")
        ax.set_xlim(sk.min() * 0.94, sk.max() * 1.06)
        ticks = [t for t in (0.8, 1, 1.5, 2, 3, 5, 7, 10)
                 if sk.min() * 0.94 <= t <= sk.max() * 1.06]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xlabel(r"$s$  $[\mathrm{Mpc}/h]$")
        ax.set_ylabel(rf"$s^2\,\xi_{{{ell}}}(s)$  $[(\mathrm{{Mpc}}/h)^2]$")
        ax.set_title(rf"$\ell={ell}$")
        ax.grid(alpha=0.15, lw=0.5)
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle(r"Per-environment streaming RSD signal, AbacusSummit c000 "
                 r"$\log_{10}M\geq13$ ($z=0.2$): conditioning on " + cond
                 + rf", {N_SLICE} slices, {len(PHASES)} boxes", fontsize=11)
    # reserve the right strip, then put the colourbar in its own axes so it
    # never overlaps the right (ell=2) panel
    fig.tight_layout(rect=[0, 0, 0.90, 0.95])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.915, 0.14, 0.016, 0.72])
    cb = fig.colorbar(sm, cax=cax, ticks=range(N_SLICE))
    cb.set_ticklabels([f"{m:.2f}" for m in slice_med])
    cb.set_label(r"slice median $1+\delta_5$  (underdense $\to$ overdense)")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--plot", action="store_true",
                    help="make the M4 multipole comparison figure (R=10)")
    ap.add_argument("--plot_slices", action="store_true",
                    help="make the per-environment-slice RSD signal figure")
    ap.add_argument("--m5", action="store_true",
                    help="conditioning-variable sweep (needs v2 pair caches)")
    ap.add_argument("--measure_fine", action="store_true",
                    help="measure the fine log s-grid multipoles for --plot")
    a = ap.parse_args()
    if a.phase is not None:
        build_phase(a.phase)
    elif a.measure_fine:
        measure_fine_multipoles()
    elif a.plot:
        plot_m4()
    elif a.plot_slices:
        plot_env_slices()
    elif a.m5:
        m5()
    else:
        analyse()
