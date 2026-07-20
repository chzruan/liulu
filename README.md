<p align="center">
  <img src="docs/img/liulu_v1.jpg" alt="liulu logo" width="220">
</p>

# liulu

**`liulu`** is a Python package implementing the **streaming model of
redshift-space distortions** (Scoccimarro 2004; Reid & White 2011):

$$
1 + \xi^s(s_\perp, s_\parallel) = aH \int \bigl[1 + \xi(r)\bigr]\,
\mathcal{P}(v_\mathrm{los} \mid r_\perp, r_\parallel)\, \mathrm{d}y
$$

Given a real-space correlation function $\xi(r)$ and the pairwise velocity
moments, it returns the redshift-space correlation function
$\xi^s(s_\perp, s_\parallel)$ and its Legendre multipoles
$\xi_0, \xi_2, \xi_4$. The velocity PDF $\mathcal{P}$ is a pluggable
component — Gaussian, skew-t, normal-inverse-Gaussian (NIG, the recommended
default), and generalized-hyperbolic families ship out of the box.

**Documentation:** https://chzruan.github.io/liulu/

## Installation

Requires Python ≥ 3.9; depends on NumPy, SciPy, and Astropy.

```bash
git clone https://github.com/chzruan/liulu.git
cd liulu
pip install -e .
```

## Quick example

```python
import numpy as np
from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import NIGPDF

xi_real = TabulatedXi(r_table=r, xi_table=xi)                  # measured xi(r)
moments = TabulatedMoments(r_table=r, v_r=v_r,                 # pairwise v moments
                           sigma_r=sigma_r, sigma_t=sigma_t,
                           gamma_r=gamma_r, kappa_r=kappa_r, kappa_t=kappa_t)
model = StreamingModel(xi_real, NIGPDF(moments), aH=aH, y_max=120.0)

s = np.geomspace(1, 50, 19)
xi0, _, xi2, _, xi4 = model.multipoles(s, ell_max=4)
```

An end-to-end demo using tabulated halo-catalogue data bundled in `data/`
(requires matplotlib):

```bash
python scripts/demo_streaming_model.py    # writes a PDF figure to plots/
```

## Tests

The test suite is self-contained (no external data):

```bash
python -m pytest liulu/tests/ -v
```

## Repository layout

- `liulu/physics/` — astrophysical content (correlation functions, velocity
  moments, velocity PDFs); `liulu/numerics/` — pure numerical routines;
  `liulu/model.py` — the `StreamingModel` driver. The split is strict; see the
  [architecture docs](https://chzruan.github.io/liulu/concepts/architecture/).
- `plan.md` — the canonical scientific / interface specification.
- `scripts/` — validation and measurement scripts used to test the model
  against N-body simulations (DEGRACE/GLAM, AbacusSummit). These depend on
  simulation catalogues and external tools (pycorr, PairVel.jl) that live on
  the machine where the validation was run; they are **not** needed to use the
  package.
- `AGENTS.md`, `llms.txt`, `docs/ai.md` — entry points for AI coding agents.

## Citation

A methods paper is in preparation (Ruan, in prep.). Until then, please cite
this repository directly.

## License

MIT — see [LICENSE](LICENSE).
