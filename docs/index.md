# liulu

<p align="center">
  <img src="img/liulu_v1.jpg" alt="liulu logo" width="220">
</p>

**`liulu`** is a Python package implementing the **streaming model of
redshift-space distortions** (RSD) — the mapping from the real-space galaxy/halo
correlation function and the pairwise velocity distribution to the
redshift-space correlation function (Scoccimarro 2004; Reid & White 2011):

$$
1 + \xi^s(s_\perp, s_\parallel) = aH \int \bigl[1 + \xi(r)\bigr]\,
\mathcal{P}(v_\text{los} \mid r_\perp, r_\parallel)\, \mathrm{d}y
$$

where $y$ is the real-space line-of-sight separation, $r=\sqrt{s_\perp^2+y^2}$,
and $v_\text{los}=aH\,(s_\parallel-y)$.

Given a real-space $\xi(r)$ and a model for the pairwise velocity moments,
`liulu` evaluates the redshift-space 2-point function $\xi^s(s_\perp,s_\parallel)$
and its Legendre multipoles $\xi_0, \xi_2, \xi_4$.

## Why it exists

The quality of a streaming-model prediction is set almost entirely by the
**velocity PDF** $\mathcal{P}(v_\text{los}\mid r_\perp,r_\parallel)$. `liulu`
treats the PDF as a pluggable component and ships several, from a Gaussian up to
the generalized-hyperbolic family, so you can trade accuracy against cost:

| PDF | moments used | best for |
|-----|--------------|----------|
| [`GaussianPDF`](api/physics.md#gaussian) | mean, variance | quick baselines |
| [`SkewTPDF`](api/physics.md#skew-t) | + skewness, kurtosis | skewed/leptokurtic tails |
| [`NormInvGaussPDF`](api/physics.md#normal-inverse-gaussian) | same 4 moments, analytic | **recommended default** — best shape at fixed moments |
| [`GeneralizedHyperbolicPDF`](api/physics.md#generalized-hyperbolic) / [`TabulatedGHPDF`](api/physics.md#tabulated-gh) | + free class index $\lambda$ | research / last-percent tuning |

The validation against $N$-body halo catalogues (see [Validation](validation.md))
shows the normal-inverse-Gaussian cuts the quadrupole-dip residual ~10× over the skew-$t$ at fixed
moments, and is the recommended production choice.

## 30-second example

```python
import numpy as np
from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import NormInvGaussPDF

xi_real = TabulatedXi(r_table=r, xi_table=xi)                  # measured xi(r)
moments = TabulatedMoments(r_table=r, v_r=v_r,                 # pairwise v moments
                           sigma_r=sigma_r, sigma_t=sigma_t,
                           gamma_r=gamma_r, kappa_r=kappa_r, kappa_t=kappa_t)
model = StreamingModel(xi_real, NormInvGaussPDF(moments), aH=aH)

s = np.geomspace(1, 50, 19)
xi0, _, xi2, _, xi4 = model.multipoles(s, ell_max=4)
```

See the [Quickstart](guide/quickstart.md) for an end-to-end runnable version.

## Where to go next

- **[Installation](installation.md)** — environment and editable install.
- **[Architecture](concepts/architecture.md)** — the strict physics/numerics split.
- **[The streaming model](concepts/streaming-model.md)** — the integral, geometry, and assumptions.
- **[Velocity PDFs](concepts/velocity-pdfs.md)** — the PDF families and the moment→parameter maths.
- **[Conventions](concepts/conventions.md)** — units, moment naming, LOS projection.
- **[API reference](api/index.md)** — auto-generated from docstrings.
- **[For AI agents](ai.md)** — a machine-oriented map of the package and its rules.
