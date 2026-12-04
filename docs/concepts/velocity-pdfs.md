# Velocity PDFs

The line-of-sight pairwise velocity PDF
$\mathcal{P}(v_\text{los}\mid r_\perp, r_\parallel)$ is the heart of the
streaming model — its shape sets the prediction accuracy. `liulu` provides a
ladder of PDFs, all subclasses of [`VelocityPDF`](../api/physics.md#velocity-pdfs),
built from the same [`PairwiseVelocityMoments`](../api/physics.md#pairwise-velocity-moments).

Each PDF takes the radial–tangential moments, **projects them to the line of
sight** via [`project_to_los`](conventions.md#los-projection) to get the LOS
moments at $(r_\perp, r_\parallel)$, then realises a distribution matching those
moments.

## Gaussian

[`GaussianPDF`](../api/physics.md#gaussian) — matches the LOS **mean and
variance** only. Fast, robust, and the right baseline, but it cannot capture the
skewed, leptokurtic shape of the real pairwise velocity PDF, so it badly
over-/under-shoots the $\xi_2$ Fingers-of-God dip.

## Skew-$t$

[`SkewTPDF`](../api/physics.md#skew-t) — the Azzalini–Capitanio skew-$t$, matching
**four** LOS moments (mean, variance, skewness, excess kurtosis). The
moment-matching map $(\gamma_1, \gamma_2) \to (\alpha, \nu)$ has no closed form,
so it is **pre-tabulated** on a $(\gamma_1, \gamma_2)$ grid and cached at
`liulu/data/skewt_param_table.npz` (rebuilt on first use; bump
`_SKEWT_TABLE_VERSION` if the grid format changes). Points where the solver fails
fall back to Gaussian automatically.

## Generalized hyperbolic family (recommended)

The generalized-hyperbolic distribution (GHD) is a **normal variance–mean
mixture**: a Gaussian whose variance is itself a generalized-inverse-Gaussian
(GIG) random variable. It reproduces the same four moments as the skew-$t$ but
with a sharper peak and semi-heavy exponential tails that match the measured
PDF far better — at fixed moments it beats the skew-$t$ shape.

Writing $v \equiv v_\text{los}$, the GH density (Kuruvilla & Porciani 2018,
eq. 47) is

$$
\mathcal{P}_\text{GH}(v) =
\frac{\gamma^{\lambda}}{\sqrt{2\pi}\,\alpha^{\lambda-1/2}\,\delta^{\lambda}\,K_\lambda(\delta\gamma)}\,
\big[\delta^2+(v-\mu)^2\big]^{(\lambda-1/2)/2}\,
e^{\beta(v-\mu)}\,
K_{\lambda-1/2}\!\Big(\alpha\sqrt{\delta^2+(v-\mu)^2}\Big),
\qquad \gamma \equiv \sqrt{\alpha^2-\beta^2},
$$

with location $\mu$, scale $\delta>0$, tail steepness $\alpha$, asymmetry
$\beta$ ($|\beta|<\alpha$) and class index $\lambda$. $K_\nu$ is the modified
Bessel function of the second kind. Note that $\gamma$ without a subscript is
this combination of $\alpha$ and $\beta$, not a moment; $\gamma_1$ and $\gamma_2$
below are the skewness and excess kurtosis. At each $(r_\perp, r_\parallel)$
the LOS moments set $\alpha$, $\beta$, $\delta$ and $\mu$; the class index
$\lambda$ is chosen by the user, as a constant or as a function of
$(r_\perp, r_\parallel)$.

### Normal-inverse-Gaussian — the default

[`NormInvGaussPDF`](../api/physics.md#normal-inverse-gaussian) is the GHD with class index $\lambda=-1/2$
(the *normal-inverse-Gaussian* special case). Its key advantage: the
moment→parameter inversion is **closed-form**, so no tabulation is needed
(unlike the skew-$t$).

**The density.** Setting $\lambda=-1/2$ in $\mathcal{P}_\text{GH}$ and using
$K_{-1/2}(z) = K_{1/2}(z) = \sqrt{\pi/(2z)}\,e^{-z}$ and $K_{-1}=K_1$ gives

$$
\mathcal{P}_\text{NormInvGauss}(v) =
\frac{\alpha\,\delta}{\pi}\,
\exp\!\big[\delta\gamma + \beta(v-\mu)\big]\,
\frac{K_1\!\Big(\alpha\sqrt{\delta^2+(v-\mu)^2}\Big)}{\sqrt{\delta^2+(v-\mu)^2}} .
$$

**As a Gaussian mixture.** Equivalently, $v = \mu + \beta p + \sqrt{p}\,Z$ with
$Z\sim\mathcal{N}(0,1)$: a Gaussian whose variance $p$ is drawn from an inverse
Gaussian with mean $\delta/\gamma$ and shape $\delta^2$, which gives the name:

$$
\mathcal{P}_\text{NormInvGauss}(v) = \int_0^\infty
\frac{1}{\sqrt{2\pi p}}\exp\!\left[-\frac{(v-\mu-\beta p)^2}{2p}\right]
\frac{\delta}{\sqrt{2\pi p^3}}\exp\!\left[-\frac{(\delta-\gamma p)^2}{2p}\right]
\mathrm{d}p .
$$

**Its moments.** Mean $m$, variance $\sigma^2$, skewness $\gamma_1$ and excess
kurtosis $\gamma_2$ are

$$
m = \mu + \frac{\delta\beta}{\gamma}, \quad
\sigma^2 = \frac{\delta\,\alpha^2}{\gamma^3}, \quad
\gamma_1 = \frac{3\beta}{\alpha\sqrt{\delta\gamma}} = \frac{3\rho}{\sqrt{\zeta}}, \quad
\gamma_2 = \frac{3\,(1+4\beta^2/\alpha^2)}{\delta\gamma} = \frac{3\,(1+4\rho^2)}{\zeta},
$$

where $\rho \equiv \beta/\alpha$ and $\zeta \equiv \delta\gamma$ fix the shape,
and $\delta$ (or $1/\alpha$) sets the width.

**From the LOS moments to the parameters.** Inverting these gives every
parameter explicitly in terms of $(m, \sigma, \gamma_1, \gamma_2)$:

$$
\zeta = \frac{9}{3\gamma_2 - 4\gamma_1^2}, \quad
\rho = \frac{\gamma_1\sqrt{\zeta}}{3}, \quad
\alpha = \frac{\sqrt{\zeta}}{\sigma\,(1-\rho^2)}, \quad
\beta = \rho\,\alpha, \quad
\delta = \sigma\sqrt{\zeta\,(1-\rho^2)}, \quad
\mu = m - \rho\,\sigma\sqrt{\zeta} = m - \frac{3\sigma\gamma_1}{3\gamma_2-4\gamma_1^2} .
$$

This is the same map the code evaluates (`_norminvgauss_params_from_moments`, which goes
via $\rho^2=\gamma_1^2/(3\gamma_2-4\gamma_1^2)$, $\delta=\zeta/\gamma$,
$\mu=m-\delta\beta/\gamma$). It also covers the symmetric case: $\gamma_1=0$
gives $\rho=\beta=0$, $\zeta=3/\gamma_2$, $\mu=m$. Substituting into
$\mathcal{P}_\text{NormInvGauss}$ gives the PDF directly from the four projected moments.

**Where it exists.** The map gives a valid distribution only when $\zeta>0$
and $\rho^2<1$ (so that $|\beta|<\alpha$). Together these two conditions are

$$
\gamma_2 > \tfrac{5}{3}\,\gamma_1^2 .
$$

At points outside this region `NormInvGaussPDF` uses a Gaussian with the same $m$ and
$\sigma^2$ instead, and counts them in `fallback_fraction`. A zero or negative
projected variance is different: it raises an error rather than falling back,
because it would silently drop those pairs from the streaming integral. As
$\gamma_1, \gamma_2 \to 0$, $\zeta\to\infty$ and the normal-inverse-Gaussian itself tends to that
Gaussian.

**Its tails.** Far from the peak, where $|v-\mu|$ is much larger than all of
$\delta$, $1/\alpha$ and $\alpha\delta^2 = \zeta^{3/2}\sigma$,

$$
\mathcal{P}_\text{NormInvGauss}(v) \propto |v-\mu|^{-3/2}\, e^{-\alpha|v-\mu| + \beta(v-\mu)},
$$

so the PDF falls off exponentially, as $e^{-(\alpha-\beta)v}$ on the positive
side and $e^{-(\alpha+\beta)|v|}$ on the negative side. That is slower than a
Gaussian but faster than the power-law tails of the skew-$t$. A negative
skewness ($\beta<0$) makes the negative-velocity tail the longer one. Close to
a Gaussian ($\zeta$ large) the last scale, $\zeta^{3/2}\sigma$, is many $\sigma$,
so this form is only reached far out in the tail.

This is **`NormInvGaussPDF`**, the recommended production default: analytic, no table,
and the best four-moment shape.

### General $\lambda$ and tabulation

[`GeneralizedHyperbolicPDF`](../api/physics.md#generalized-hyperbolic) lets the
class index $\lambda$ be **any value** (scalar or a callable
`lam(r_perp, r_par)`). Away from $\lambda=-1/2$ the shape match
$(\gamma_1,\gamma_2)\to(\zeta,\rho)$ has no closed form and is solved
numerically (a vectorized damped Newton step). The GIG mixing cumulants enter
through ratios $R_n = K_{\lambda+n}(\zeta)/K_\lambda(\zeta)$ of modified Bessel
functions; note the mean offset is $\beta\delta R_1/\gamma$ (with $R_1=1$ only
for the normal-inverse-Gaussian).

[`TabulatedGHPDF`](../api/physics.md#tabulated-gh) makes a scale-dependent
$\lambda(r_\perp,r_\parallel)$ affordable: it solves the expensive shape once on
a coarse $(r_\perp, r_\parallel)$ grid and interpolates, taking the first two
moments from the exact local projection. Outside the grid it degrades gracefully
to the analytic normal-inverse-Gaussian. Build a $\lambda$ table into a callable with
[`scale_dependent_lambda`](../api/physics.md#scale-dependent).

## Which should I use?

The halo-catalogue [validation](../validation.md) settled the ranking:

!!! tip "Recommended ladder"
    1. **`NormInvGaussPDF`** — analytic, zero-tuning, the production default. ~10× lower
       $\xi_2$-dip residual than the skew-$t$ at fixed moments.
    2. **A single tuned constant-$\lambda$ GHD** — cheap accuracy upgrade if you
       can fit one $\lambda$ to your sample.
    3. **A measured-PDF emulator** — for the last percent.

    A **scale-dependent** $\lambda(r)$ is *not* recommended: calibrated either on
    the PDF shape or directly on the $\xi_2$ observable, it at best ties a single
    tuned constant in-sample and fails to generalise across bias and gravity
    (overfitting). See the [validation](../validation.md#is-a-scale-dependent-lambda-worth-it)
    for the evidence.
