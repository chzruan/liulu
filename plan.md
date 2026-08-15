# plan.md — Streaming Model of Redshift-Space Distortions

> ## 0. As-built addendum (supersedes the sections below where they conflict)
>
> This document was the original design spec. The implementation deliberately
> evolved past it; `CLAUDE.md` is the operative source of truth. The points
> below record where the shipped code intentionally diverges from §1–§9. The
> load-bearing physics (streaming integral, LOS projection, skew-t PDF,
> cosmology units) is unchanged and verified correct.
>
> **Moment interface (cf. §2.1 `base.py`).** The named-method ABC
> (`mean_radial`, `sigma_radial`, `skewness_radial`, …) was replaced by a
> raw/central-moment dispatcher: `m_ij(r)`, `c_ij(r)` and
> `get_moment(r, r_order, t_order, mode)`, with odd tangential orders
> auto-zeroed by isotropy. `TabulatedMoments` still accepts
> `sigma_r/gamma_r/kappa_t` for convenience but stores `c_ij`.
>
> **LOS projection (cf. §2.1 `los_projection.py`).** Implemented as the free
> function `project_to_los(moments, n, mode)` using the general binomial
> expansion (handles arbitrary order, including the `c_12`/`c_22` cross terms),
> not a `LOSProjection` class with named `mean/variance/skewness/kurtosis`
> methods. This is the mandated, more general form.
>
> **Geometry (cf. §2.1 `mapping.py`).** There is no `mapping.py`. The geometry
> is inlined in `model.py` and the streaming integral is taken over
> `y` = real-space parallel separation rather than over `v_par`:
> `1 + xi^s = aH * int [1+xi(r)] P(v_los | s_perp, |y|) dy`, with
> `r = sqrt(s_perp^2 + y^2)`, `v_los = aH*(s_par - y)*sign(y)`, and the PDF
> evaluated at `r_par = |y|` (the `y < 0` branch uses the reflection symmetry
> `P(v|mu) = P(-v|-mu)`). The leading `aH` is the `dv_par = aH·dy` Jacobian.
> This is mathematically equivalent to the §1 / §2.1 velocity-space form.
>
> **Driver (cf. §2.3).** `StreamingModel(xi_real, velocity_pdf, aH, y_max=150,
> n_y=600, n_mu=100)`. The pairwise moments are pre-baked into `velocity_pdf`
> (`GaussianPDF`/`SkewTPDF` are constructed from a `PairwiseVelocityMoments`),
> so there is no separate `pairwise_moments`/`cosmology` argument. The `y`
> integral uses `scipy.integrate.simpson` on a fixed symmetric grid; there is
> no injectable `integrator`.
>
> **Numerics layer (cf. §2.2).** `quadrature.py`, `grids.py`,
> `root_finding.py`, and `multipoles.py` were unused and have been **removed**;
> the driver does its integral (Simpson) and multipole/wedge projection
> (Gauss–Legendre, `(2l+1)` normalisation) inline. Retained: `hankel.py`
> (`P(k) <-> xi(r)`) and `interpolation.py`. Skew-t root-finding uses
> `scipy.optimize.fsolve` directly inside `physics/velocity_pdf.py` (the
> moment→parameter *relations* remain in physics); the default path
> pre-tabulates `(gamma1, gamma2) -> (alpha, nu)` on a cached grid.
>
> **Kaiser limit (cf. §7).** The §7 formulas
> `xi2^s = (4f/3 + 4f^2/7) xi`, `xi4^s = (8f^2/35) xi` are the *power-spectrum*
> multipole coefficients and are **not** correct in configuration space — the
> linear configuration-space result is the Hamilton (1992) form, in which the
> quadrupole and hexadecapole carry volume-averaged `xibar`, `xibarbar` terms.
> The shipped test (`tests/test_integration.py::TestKaiserLimit`) verifies the
> analytic **O(f) coherent-infall** limit (`xi0/xi = 1+2f/3`,
> `xi2/xi = (4f/3)(1 - xibar/xi)`, `xi4 ~ 0`). The O(f²) Kaiser terms are
> sourced by the scale-dependent linear-theory dispersions `sigma_r(r)`,
> `sigma_t(r)` and are out of scope until such a provider exists.
>
> **`LinearTheoryMoments` removed (cf. §2.1 `pairwise_velocity.py`).** It set
> `sigma_t^2 = sigma_r^2` (perpendicular kernel only) — wrong linear theory —
> and was unused/slow. `TabulatedMoments` (simulation measurements) is the
> supported path. A correct provider would use
> `sigma_r^2 = 2(sigma_v^2 - psi_par)`, `sigma_t^2 = 2(sigma_v^2 - psi_perp)`
> with the parallel/perpendicular velocity-correlation kernels.
>
> **Tabulated-input extrapolation (cf. §2.2 `interpolation.py`).** Out-of-range
> queries no longer silently return 0. `TabulatedMoments` uses constant (edge)
> extrapolation on both sides — so dispersions plateau instead of collapsing to
> 0 (which the PDF would read as "no pairs" and drop from the integral).
> `TabulatedXi` edge-extrapolates below `r_min` (keeping small-scale clustering
> in `1+xi`); above `r_max` it returns 0 by default (`tail="zero"`) or continues
> the power law (`tail="power"`, recommended for tables short relative to the
> integral's `r` reach, since a hard `xi->0` biases the large-`s` quadrupole).
> Both emit a one-shot `RuntimeWarning` (naming the fill applied) when queried
> outside the table. For tables fed to the streaming model, extend them onto the
> integral's `r` range with `numerics.extrapolation.extend_table` — `"power"` for
> `xi`, `"rise"` for the still-rising velocity variances, `"edge"` for the mean
> infall and dimensionless shape moments.
>
> **Repo hygiene.** Byte-compiled files are no longer tracked (`.gitignore`
> added). The pre-built skew-t parameter table `liulu/data/skewt_param_table.npz`
> **is** tracked and ships with the package (so first use needs no ~2-minute
> rebuild and read-only installs work); it regenerates automatically -- with an
> atomic, concurrency-safe write -- only for non-default table grids or a
> version bump of `_SKEWT_TABLE_VERSION`.

## 1. Scientific Scope

Implement the streaming model for RSD (Scoccimarro 2004; Reid & White 2011):

    1 + ξˢ(s⊥, s‖) = ∫ [1 + ξ(r)] 𝒫(v‖ | r, μ_r) dv‖

where r² = s⊥² + (s‖ - v‖/(aH))² and 𝒫 is the line-of-sight
pairwise velocity PDF.

Deliverables:
- ξˢ(s⊥, s‖) on a 2D grid
- Multipoles ξ₀(s), ξ₂(s), ξ₄(s)
- Wedges ξ(s, Δμ)

---

## 2. Architecture — Physics / Numerics Split

### 2.1 Physics layer (`streaming_model/physics/`)

All astrophysical content lives here. No quadrature rules, no grid
construction, no FFT calls. Each component exposes **evaluation
methods** that return values at requested coordinates.

Design rules for this layer:
- Classes expose `__call__(self, r)` or `evaluate(self, r)`.
- All inputs/outputs in consistent internal units (Mpc/h, km/s).
- No `np.trapz`, no `scipy.integrate`, no grid generation.
- Each physics model is a **class** inheriting from an ABC,
  so new models are added without touching numerics.


#### `physics/base.py` — Abstract interfaces

```python
from abc import ABC, abstractmethod
from numpy import ndarray

class RealSpaceCorrelation(ABC):
    """Real-space two-point correlation function ξ(r)."""
    @abstractmethod
    def __call__(self, r: ndarray) -> ndarray: ...

class PairwiseVelocityMoments(ABC):
    """Radial-tangential pairwise velocity moments in real space.

    Convention:
    - Radial = along pair separation vector r̂
    - Tangential = perpendicular to r̂ (per component)
    - Negative v_r = infall
    - Tangential mean and skewness are zero by symmetry
      and are NOT included in the interface.
    """

    @abstractmethod
    def mean_radial(self, r: ndarray) -> ndarray:
        """v_r(r) — mean radial pairwise infall, km/s.
        Convention: negative = infall."""
        ...

    @abstractmethod
    def sigma_radial(self, r: ndarray) -> ndarray:
        """σ_r(r) — radial pairwise velocity dispersion, km/s."""
        ...

    @abstractmethod
    def sigma_tangential(self, r: ndarray) -> ndarray:
        """σ_t(r) — tangential pairwise velocity dispersion
        (per component), km/s."""
        ...

    @abstractmethod
    def skewness_radial(self, r: ndarray) -> ndarray:
        """γ_r(r) — standardised skewness of radial pairwise velocity.
        Only needed for skew-t PDF."""
        ...

    @abstractmethod
    def kurtosis_radial(self, r: ndarray) -> ndarray:
        """κ_r(r) — standardised excess kurtosis of radial
        pairwise velocity. Only needed for skew-t PDF."""
        ...

    @abstractmethod
    def kurtosis_tangential(self, r: ndarray) -> ndarray:
        """κ_t(r) — standardised excess kurtosis of tangential
        pairwise velocity. Only needed for skew-t PDF."""
        ...

class VelocityPDF(ABC):
    """Line-of-sight pairwise velocity PDF 𝒫(v‖ | r, μ_r)."""
    @abstractmethod
    def __call__(self, v_los: ndarray, r: ndarray, mu_r: ndarray,
                 los_projection) -> ndarray:
        """Evaluate the PDF at given v_los for separation (r, μ_r).
        los_projection: a LOSProjection instance providing
        the projected moments."""
        ...
```


#### `physics/cosmology.py` — Background quantities

Thin wrapper providing quantities needed by the streaming integral.
Delegate to astropy or colossus, or accept user-supplied values.

Provides:
- `aH(z)` — a × H(z) in km/s/(Mpc/h) for the v‖ → real-space mapping
- `f(z)` — linear growth rate (if using linear theory moments)
- `D(z)` — linear growth factor


#### `physics/real_space.py` — ξ(r) providers

Concrete implementations of `RealSpaceCorrelation`:
- `LinearTheoryXi`: from P_lin(k) via Hankel transform (calls numerics)
- `HalofitXi`: from Halofit/HMCode P(k) via Hankel transform
- `TabulatedXi`: interpolate from simulation measurement or external file

Each inherits from `RealSpaceCorrelation`.


#### `physics/pairwise_velocity.py` — Real-space r-t moments

Users provide the **radial-tangential pairwise velocity moments**
as functions of real-space separation r. These are the fundamental
physics inputs.

Concrete implementations of `PairwiseVelocityMoments`:
- `LinearTheoryMoments`: from f, σ₈, P(k) via pair-conservation equation.
  Higher moments (skewness, kurtosis) return zero (Gaussian assumption).
- `TabulatedMoments`: interpolate all moments from simulation measurements.


#### `physics/los_projection.py` — r-t → LOS projection

**This module contains the most error-prone part of the code.**
It projects the r-t moments onto the line of sight at angle μ_r,
where μ_r = cos(angle between pair separation vector r̂ and LOS ẑ).

This is NOT an ABC — there is only one set of projection relations
(geometry, not a model choice). This is a fixed part of the physics,
not swappable.

##### Notation

    r   = real-space pair separation
    μ_r = r̂ · ẑ = cosine of angle between separation and LOS

    v_r(r)   = mean radial pairwise velocity  (from PairwiseVelocityMoments)
    σ_r(r)   = radial dispersion
    σ_t(r)   = tangential dispersion (per component)
    γ_r(r)   = radial skewness   (standardised 3rd moment)
    κ_r(r)   = radial excess kurtosis
    κ_t(r)   = tangential excess kurtosis

##### First moment (LOS mean pairwise velocity)

    v_‖(r, μ_r) = μ_r · v_r(r)

Note: only the radial component contributes because ⟨v_t⟩ = 0.

##### Second central moment (LOS pairwise velocity dispersion²)

    σ²_‖(r, μ_r) = μ_r² · σ²_r(r) + (1 − μ_r²) · σ²_t(r)

##### Third central moment

Needed for skew-t PDF fitting. Define μ₃ as the (un-standardised)
third central moment of the LOS pairwise velocity:

    μ₃_‖(r, μ_r) = μ_r³ · γ_r(r) · σ_r(r)³

The tangential part vanishes because γ_t = 0 by symmetry.
The standardised LOS skewness is then:

    γ_‖(r, μ_r) = μ₃_‖ / σ³_‖

##### Fourth central moment

    μ₄_‖(r, μ_r) = μ_r⁴ · (κ_r + 3) · σ_r⁴
                  + (1 − μ_r²)² · (κ_t + 3) · σ_t⁴
                  + 6 μ_r²(1 − μ_r²) · σ_r² · σ_t²

This follows from the independence of radial and tangential
components and the multinomial expansion. The excess kurtosis is:

    κ_‖(r, μ_r) = μ₄_‖ / σ⁴_‖ − 3

##### Implementation class

```python
class LOSProjection:
    """Projects r-t moments onto the line of sight.

    NOT an ABC — there is only one set of projection relations
    (geometry, not a model choice). This is a fixed part of the
    physics, not swappable.
    """

    def __init__(self, pairwise_moments: PairwiseVelocityMoments):
        self.pm = pairwise_moments

    def mean(self, r, mu_r) -> ndarray:
        """v_‖(r, μ_r) — see §2.1 LOS projection, first moment"""
        ...

    def variance(self, r, mu_r) -> ndarray:
        """σ²_‖(r, μ_r) — see §2.1 LOS projection, second moment"""
        ...

    def skewness(self, r, mu_r) -> ndarray:
        """γ_‖(r, μ_r) — standardised, see §2.1 third moment"""
        ...

    def kurtosis(self, r, mu_r) -> ndarray:
        """κ_‖(r, μ_r) — standardised excess, see §2.1 fourth moment"""
        ...
```

Claude Code: each method should be 3–6 lines of numpy. If you
find yourself writing more, you are overcomplicating it.


#### `physics/velocity_pdf.py` — LOS velocity PDF models

Only two models. Both take the **LOS-projected moments** as input.

##### Gaussian PDF

    𝒫_G(v_‖ | r, μ_r) = (2π σ²_‖)^{-1/2}
                         × exp[ −(v_‖ − v_‖_mean)² / (2σ²_‖) ]

Uses only first and second LOS moments.

##### Skew-t (ST) PDF

Use the Azzalini & Capitanio (2003) parameterisation with
four parameters (ξ, ω, α, ν) determined by matching the
first four LOS moments:

    ξ  = location
    ω  = scale  (> 0)
    α  = shape  (controls skewness)
    ν  = degrees of freedom  (> 2, controls kurtosis)

The moment-matching procedure:
1. From (v_‖_mean, σ²_‖, γ_‖, κ_‖) solve for (ξ, ω, α, ν).
2. This is a nonlinear system. Use the standard approach:
   - Solve for ν from κ_‖ (1D root-find).
   - Solve for α from γ_‖ given ν (1D root-find).
   - Then ξ, ω follow analytically from mean and variance.
3. See Appendix A of Cuesta-Lazaro et al. (2020) or
   the relations in Reid & White (2011).

Claude Code: the ST moment-matching involves special functions
(beta functions, gamma functions). Use scipy.special. The
root-finding (solving for ν and α) belongs in `numerics/`,
but the moment-to-parameter RELATIONS belong here in physics.

```python
# physics/velocity_pdf.py

class GaussianPDF(VelocityPDF):
    """Gaussian LOS pairwise velocity PDF.
    Uses only first and second LOS moments."""

    def __call__(self, v_los, r, mu_r, los_projection):
        mean = los_projection.mean(r, mu_r)
        var  = los_projection.variance(r, mu_r)
        return (2 * np.pi * var)**(-0.5) \
             * np.exp(-(v_los - mean)**2 / (2 * var))


class SkewTPDF(VelocityPDF):
    """Skew-t LOS pairwise velocity PDF (Azzalini & Capitanio 2003).
    Uses all four LOS moments."""

    def __init__(self, root_finder=None):
        """root_finder: callable from numerics.root_finding"""
        self.root_finder = root_finder or default_brentq

    def _st_params_from_moments(self, mean, var, skew, kurt):
        """Return (xi, omega, alpha, nu) from LOS moments.

        The analytic RELATIONS between (α, ν) and (γ, κ) live here.
        The numerical ROOT-FINDING is delegated to self.root_finder.
        """
        # Step 1: solve for nu from kurtosis (1D root-find)
        # Step 2: solve for alpha from skewness given nu (1D root-find)
        # Step 3: omega from variance (analytic)
        # Step 4: xi from mean (analytic)
        ...
        return xi, omega, alpha, nu

    def _st_density(self, x, xi, omega, alpha, nu):
        """Azzalini & Capitanio skew-t density.
        Uses scipy.special.gammaln, scipy.special.betainc, etc."""
        ...

    def __call__(self, v_los, r, mu_r, los_projection):
        mean = los_projection.mean(r, mu_r)
        var  = los_projection.variance(r, mu_r)
        skew = los_projection.skewness(r, mu_r)
        kurt = los_projection.kurtosis(r, mu_r)
        xi, omega, alpha, nu = self._st_params_from_moments(
            mean, var, skew, kurt
        )
        return self._st_density(v_los, xi, omega, alpha, nu)
```


#### `physics/mapping.py` — Geometric kernel

The real-space separation r and angle μ_r are determined from
the redshift-space coordinates (s_⊥, s_‖) and the LOS velocity v_‖:

    r_‖  = s_‖ − v_‖ / (aH)
    r    = sqrt(s_⊥² + r_‖²)
    μ_r  = r_‖ / r

Claude Code: handle the r → 0 limit safely (set μ_r = 0 or 1
when r < epsilon to avoid division by zero).


---

### 2.2 Numerics layer (`streaming_model/numerics/`)

Pure numerical routines. No cosmological parameters, no knowledge
of what ξ or 𝒫 represent — they operate on callables and arrays.

Design rules for this layer:
- Functions accept callables, arrays, tolerances — never
  cosmological objects.
- Signature example:
  `def streaming_integral(integrand_func, v_min, v_max, method)`.
- Stateless where possible; no hidden global config.

| Module              | Responsibility                                            |
|---------------------|-----------------------------------------------------------|
| `quadrature.py`     | 1D integration strategies for the streaming integral:     |
|                     | adaptive Gauss-Kronrod, fixed Gauss-Legendre,             |
|                     | trapezoidal on pre-built grid. All accept `f(x)`,        |
|                     | `x_min`, `x_max`.                                        |
| `multipoles.py`     | ξˢ(s⊥, s‖) → ξₗ(s): Legendre decomposition via           |
|                     | GL quadrature over μ. Also wedge projections.             |
| `interpolation.py`  | Wrappers around scipy or hand-rolled log-spline           |
|                     | interpolators for tabulated inputs.                       |
| `hankel.py`         | P(k) ↔ ξ(r) transforms (FFTLog or direct quadrature),    |
|                     | needed to go from a power spectrum input to ξ(r).         |
| `grids.py`          | Build (s⊥, s‖) grids, (s, μ) grids; handle symmetry.     |
| `root_finding.py`   | Bracketed root-finding wrappers (Brent, bisection).       |
|                     | Used by skew-t moment matching. Knows no physics.         |

```python
# numerics/root_finding.py  (knows no physics)
def bracketed_root(f, a, b, method='brentq', **kwargs):
    """Find root of scalar function f on [a, b]."""
    return scipy.optimize.brentq(f, a, b, **kwargs)
```


---

### 2.3 Driver / orchestration (`streaming_model/model.py`)

A single `StreamingModel` class that:
1. Accepts physics components via constructor injection.
2. Accepts numerical strategy choices (quadrature method, grid size).
3. Wires them together: builds the integrand from physics,
   passes it to the numerics, returns results.

```python
class StreamingModel:
    def __init__(
        self,
        xi_real: RealSpaceCorrelation,
        pairwise_moments: PairwiseVelocityMoments,
        velocity_pdf: VelocityPDF,
        cosmology,
        integrator=gauss_kronrod,   # numerics choice
        n_mu: int = 100,            # numerics choice
        v_max: float = 3000.0,      # integration limit, km/s
    ):
        self.xi = xi_real
        self.los_proj = LOSProjection(pairwise_moments)
        self.pdf = velocity_pdf
        self.cosmo = cosmology
        self.integrator = integrator
        self.n_mu = n_mu
        self.v_max = v_max

    def xi_s_2d(self, s_perp, s_par):
        """Evaluate ξˢ on a 2D grid of (s⊥, s‖)."""
        ...

    def multipoles(self, s_array, ell_max=4):
        """Return dict {0: ξ₀(s), 2: ξ₂(s), 4: ξ₄(s)}."""
        ...

    def multipoles_binned(self, s_edges, ell_max=4, n_sub=7):
        """s²-weighted bin-averaged multipoles. Use this (with the estimator's
        bin edges) whenever comparing to binned pair-count measurements
        (pycorr reports bin averages, not bin-centre values)."""
        ...

    def wedges(self, s_array, mu_edges):
        """Return wedge-averaged ξ(s, Δμ)."""
        ...
```


---

## 3. Data Flow Diagram

Show how quantities flow through the layers:

    User provides           Physics layer              Numerics
    ───────────         ──────────────────          ─────────────
    P(k) or ξ(r) ──→  RealSpaceCorrelation
                              │
    v_r, σ_r, σ_t ──→ PairwiseVelocityMoments
    γ_r, κ_r, κ_t            │
                              ▼
                       LOSProjection(r, μ_r)
                       → v_‖, σ²_‖, γ_‖, κ_‖
                              │
                              ▼
                       VelocityPDF (Gauss or ST)
                       → 𝒫(v_‖ | r, μ_r)
                              │
                              ▼
                       Mapping(s_⊥, s_‖, v_‖)         quadrature.py
                       → r, μ_r                    ←── integrates over v_‖
                              │                         │
                              ▼                         ▼
                         model.py (driver)          grids.py
                         → ξˢ(s_⊥, s_‖)           multipoles.py
                         → ξ₀, ξ₂, ξ₄              → Legendre proj.


---

## 4. Unit Convention

- Distances: Mpc/h
- Velocities: km/s
- Correlation function: dimensionless
- Conversions happen only at I/O boundaries (reading
  simulation catalogues, writing output files).
- Store aH in km/s/(Mpc/h) for the v‖ → real-space mapping.


---

## 5. Module / Directory Structure

```
streaming_model/
    __init__.py
    model.py                    # Driver / orchestration (§2.3)
    physics/
        __init__.py
        base.py                 # ABCs: RealSpaceCorrelation,
                                #   PairwiseVelocityMoments, VelocityPDF
        cosmology.py            # aH(z), f(z), D(z)
        real_space.py           # ξ(r) implementations
        pairwise_velocity.py    # r-t moment implementations
        los_projection.py       # r-t → LOS projection (not an ABC)
        velocity_pdf.py         # Gaussian and skew-t PDFs
        mapping.py              # (s⊥, s‖, v‖) → (r, μ_r) geometry
    numerics/
        __init__.py
        quadrature.py           # 1D integration strategies
        multipoles.py           # Legendre decomposition, wedges
        interpolation.py        # Log-spline interpolation wrappers
        hankel.py               # P(k) ↔ ξ(r) transforms
        grids.py                # 2D grid construction
        root_finding.py         # Bracketed root-finding wrappers
    io/
        __init__.py
        readers.py              # Read simulation outputs, tables
        writers.py              # Write results
    tests/
        test_los_projection.py
        test_velocity_pdf.py
        test_quadrature.py
        test_multipoles.py
        test_integration.py     # End-to-end: Kaiser limit, etc.
```


---

## 6. Implementation Order

1.  `physics/base.py` — ABCs
2.  `physics/cosmology.py` — background quantities
3.  `physics/mapping.py` — geometric kernel
4.  `physics/los_projection.py` — r-t → LOS projection
5.  `tests/test_los_projection.py` — test at μ_r = 0, 1, 1/√2
6.  `numerics/quadrature.py` — streaming integral
7.  `numerics/grids.py` — 2D grid construction
8.  `numerics/root_finding.py` — bracketed root-finding
9.  `physics/real_space.py` — linear-theory ξ(r)
10. `physics/pairwise_velocity.py` — linear v₁₂, σ₁₂ (+ tabulated)
11. `physics/velocity_pdf.py` — Gaussian PDF first, then skew-t
12. `tests/test_velocity_pdf.py` — test PDFs normalise to 1, etc.
13. `model.py` — driver, wiring
14. `numerics/multipoles.py` — Legendre projection
15. `tests/test_integration.py` — Kaiser limit recovery
16. Add Halofit ξ(r), tabulated moments as extensions


---

## 7. Testing Strategy

### Unit tests per layer

**Physics — `los_projection.py`:**
- μ_r = 0 (pure tangential): v_‖ = 0, σ²_‖ = σ²_t, γ_‖ = 0
- μ_r = 1 (pure radial): v_‖ = v_r, σ²_‖ = σ²_r, γ_‖ = γ_r
- μ_r = 1/√2: hand-compute expected values
- Check σ²_‖ ≥ 0 for random (r, μ_r) samples

**Physics — `velocity_pdf.py`:**
- Gaussian: ∫𝒫 dv = 1 for various (r, μ_r)
- Gaussian: mean and variance of 𝒫 match input moments
- Skew-t: ∫𝒫 dv = 1
- Skew-t: first four moments of 𝒫 match input moments
- Skew-t degenerates to Gaussian when γ → 0, κ → 0

**Numerics:**
- Quadrature: test on known integrals unrelated to cosmology
  (e.g. Gaussian convolution of a polynomial)
- Multipoles: test Legendre projection of known analytic ξ(s, μ)
- Root-finding: test on simple functions with known roots

### Integration tests
- Recover Kaiser formula in the linear / zero-dispersion limit
  (σ_r = σ_t = 0, v_r = linear theory):
      ξˢ₀ = (1 + 2f/3 + f²/5) ξ(r)
      ξˢ₂ = (4f/3 + 4f²/7) ξ(r)
      ξˢ₄ = (8f²/35) ξ(r)
- Compare ξ₀(s) against published figures from
  Reid & White (2011) or Kuruvilla & Porciani (2018)

### Regression tests
- Store reference outputs; assert future changes stay within tolerance


---

## 8. Extensibility Checklist

After the base implementation, these should each be achievable
by adding a **single new file** in `physics/`, with no edits
to `numerics/` or `model.py`:

- [ ] wCDM or modified-gravity cosmology
- [ ] Halofit / HMCode ξ(r)
- [ ] Scale-dependent σ₁₂(r) from simulation
- [ ] Additional velocity PDF models (e.g. Gram-Charlier expansion)

And these by adding to `numerics/` only:

- [ ] Switch from Gauss-Kronrod to Clenshaw-Curtis quadrature
- [ ] FFTLog-based Hankel transform
- [ ] GPU-accelerated grid evaluation


---

## 9. Configuration

Separate parameter choices (physics) from algorithm choices (numerics)
in configuration:

```yaml
# physics
cosmology:
  model: LambdaCDM
  Om0: 0.3111
  Ode0: 0.6889
  H0: 67.66
  z: 0.5

velocity_pdf:
  model: skew_t          # or "gaussian"

pairwise_velocity:
  source: tabulated       # or "linear_theory"
  file: "moments_z0.5.dat"

real_space_xi:
  source: tabulated       # or "linear_theory", "halofit"
  file: "xi_r_z0.5.dat"

# numerics
solver:
  quadrature_method: gauss_kronrod
  v_max: 3000.0           # km/s, integration limit
  n_v: 500                # quadrature points
  n_mu: 100               # Legendre projection points
  s_min: 0.1              # Mpc/h
  s_max: 200.0            # Mpc/h
  n_s: 80
```


---

## Appendix A: How to Communicate Exact Formulae to Claude Code

Claude Code implements mathematics **reliably** when given explicit
formulae but tends to **invent** physics when given vague descriptions.

Rules for this project:
1. Every equation in this plan.md is CANONICAL. Implement it
   as written. Do not rearrange or "optimise" unless asked.
2. If a formula seems wrong, ASK rather than silently fixing it.
3. Write each formula as a standalone numpy expression.
   Intermediate variables are encouraged for readability:
   ```python
   # GOOD
   mu2 = mu_r**2
   sigma2_los = mu2 * sigma_r**2 + (1 - mu2) * sigma_t**2

   # BAD — "clever" one-liner with no intermediate names
   s = mu_r**2*sr**2+(1-mu_r**2)*st**2
   ```
4. Reference the section number (e.g. "§2.1, third moment") in
   code comments so the formula can be traced back to this plan.
5. Add a unit test for every projection formula using at least:
   - μ_r = 0  (pure tangential)
   - μ_r = 1  (pure radial)
   - μ_r = 1/√2  (45 degrees)
   with hand-computed expected values.
