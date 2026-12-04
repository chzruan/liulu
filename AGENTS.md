# liulu — guide for AI agents

Start here, then read `llms.txt` (repo-root AI index) and `docs/ai.md` (dense
rule-oriented map: architecture rules, conventions, gotchas). The canonical
scientific / interface spec is `plan.md` — every equation there is
authoritative: implement as written, ask before rearranging.

## Invariants — do not violate

- **Physics/numerics split.** `liulu/physics/` holds astrophysical content only
  (no `np.trapz`, `scipy.integrate`, FFTs, or grid construction);
  `liulu/numerics/` holds pure numerical routines (no cosmological parameters,
  no knowledge of what ξ or 𝒫 mean). `liulu/model.py` is the only wiring
  point, via constructor injection.
- **Units:** distances Mpc/h, velocities km/s, `aH` in km/s/(Mpc/h).
  Conversions only at I/O boundaries.
- **Moment naming:** `m_ij(r)` = moment about origin, `c_ij(r)` = central
  moment (`i` radial, `j` tangential order), dispatched through
  `PairwiseVelocityMoments.get_moment`. Do not introduce parallel
  `sigma_r`/`gamma_r`-style APIs.
- **PDF signature:** `pdf(v_los, r_perp, r_par)` with `r_par >= 0` — callers
  pass `|y|`.
- **Normal-inverse-Gaussian naming** (user decision 2026-12-04): new code,
  text, plot labels, legends, variable and file names use `NormInvGaussPDF` /
  "normal-inverse-Gaussian" (short label "NormInvGauss"), never the
  abbreviation "NIG". Existing scripts, LaTeX and figures keep the old name on
  purpose: do not rename them. `NIGPDF` and `_nig_params_from_moments` stay as
  silent aliases for those scripts; never remove them or make them warn.
- **LOS projection** (`physics/los_projection.py`) uses the general binomial
  expansion; never hand-unroll per-order formulae.

## Commands

Run these with the Python environment the package is installed in (no specific
environment manager is assumed):

```bash
python -m pytest liulu/tests/ -v      # test suite (self-contained, no external data)
mkdocs serve                          # docs preview (pip install -r docs/requirements.txt)
```

## Gotchas

- Keep `StreamingModel` `n_y >= 300` (an under-resolved LOS grid shows up as a
  spurious quadrupole dip).
- `TabulatedXi` defaults to log-log interpolation.
- The skew-t `(gamma1, gamma2) -> (alpha, nu)` table is cached at
  `liulu/data/skewt_param_table.npz` (tracked); bump `_SKEWT_TABLE_VERSION` if
  the grid format changes.
- `scripts/` contains simulation-validation scripts with hardcoded paths to
  catalogues and tools on the machine where the validation ran — they are not
  runnable from a plain checkout and are not part of the package.
- Keep docstrings current: the API reference is generated from them by
  `mkdocstrings`.
