# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`liulu` is a Python package implementing the **streaming model of redshift-space distortions** (Scoccimarro 2004; Reid & White 2011):

    1 + xi^s(s_perp, s_par) = aH * int [1 + xi(r)] P(v_los | r_perp, r_par) dy

The canonical spec — scientific scope, interfaces, formulae, and module layout — lives in `plan.md`. Every equation there is authoritative: implement as written, ask before rearranging.

User-facing documentation lives under `docs/` as a MkDocs site (build with `micromamba run -n cosemu mkdocs serve`); `docs/ai.md` is a dense rule-oriented map for agents and `llms.txt` (repo root) is the AI index. Keep docstrings current — the API reference is generated from them by `mkdocstrings`.

**Docs sync (two locations).** The published site at https://chzruan.github.io/liulu/ is served from a *vendored copy* in the separate, **public** Pages repo `/cosma8/data/dp203/dc-ruan1/chzruan.github.io/liulu/` — its own `mkdocs.yml`, a copy of `docs/` (markdown + `img/`, no LaTeX report), and a vendored copy of the `liulu/` package source **without `tests/`** (needed because `mkdocstrings` builds the API reference via griffe static analysis). When you change docs or public docstrings here, mirror the change into that copy, in this order:

1. Re-copy the changed `docs/` files. Re-sync the package source without tests: `rsync -a -m -c --exclude='tests/' --exclude='__pycache__/' --include='*/' --include='*.py' --exclude='*' liulu/ /cosma8/data/dp203/dc-ruan1/chzruan.github.io/liulu/liulu/`
2. Before committing there, delete the former-name aliases from the Pages copy (user decision 2026-12-04; keep them in this repo, where old scripts need them): in `liulu/__init__.py` the `NIGPDF` import line and its `__all__` entry; in `liulu/physics/velocity_pdf.py` the two `# Former name, ...` comment lines, each with the alias line under it.
3. Check: `git -C /cosma8/data/dp203/dc-ruan1/chzruan.github.io grep -nE 'NIGPDF|_nig_params' -- liulu/` must print nothing. Stage only `liulu/` paths: the Pages repo also hosts other projects' docs.
4. Commit there; the user runs the push (no GitHub credentials on COSMA). A push to `master` triggers the `deplot-docs.yml` Action that rebuilds and deploys. The Pages repo `.gitignore`s `liulu/site/`; pushing workflow changes needs a `workflow`-scoped token.

## Environment

Always prefix Python / pip with `micromamba run -n cosemu` (e.g. `micromamba run -n cosemu python3 -m pytest`). The package is installed editable into that env.

## Common commands

- Run tests: `micromamba run -n cosemu python -m pytest liulu/tests/ -v`
- Single test file: `micromamba run -n cosemu python -m pytest liulu/tests/test_los_projection.py -v`
- Demo end-to-end: `micromamba run -n cosemu python scripts/demo_streaming_model.py` (reads from `data/`, writes PDF to `plots/`)

## Architecture — physics / numerics split

Strict separation, enforced by directory and by design rules. Violating it is the main way to break the codebase's extensibility.

- **`liulu/physics/`** — astrophysical content only. Classes expose `__call__` / `evaluate`. **No** `np.trapz`, `scipy.integrate`, FFT calls, or grid construction here. New physics models are added as new classes inheriting from the ABCs in `base.py`.
- **`liulu/numerics/`** — pure numerical routines operating on callables and arrays. **No** cosmological parameters or knowledge of what ξ or 𝒫 mean. Signatures take `f, a, b, tol` — never a `Cosmology` or moment object.
- **`liulu/model.py`** — single `StreamingModel` driver that wires physics components + numerical strategy together via constructor injection.

Data flow: user provides `xi_real` + `PairwiseVelocityMoments` → physics layer projects r-t moments to LOS via `project_to_los` → `VelocityPDF` evaluates 𝒫 → `StreamingModel` integrates over `y` using numerics.

## Key conventions

- **Units**: distances Mpc/h, velocities km/s, `aH` in km/s/(Mpc/h). Conversions only at I/O boundaries.
- **Moment naming**: `m_ij(r)` = moment about origin, `c_ij(r)` = central moment, where `i` is radial order and `j` is tangential order. `PairwiseVelocityMoments.get_moment(r, r_order, t_order, mode)` is the dispatcher. Odd tangential orders vanish by isotropy and are auto-zero. **Do not** introduce parallel `sigma_r` / `gamma_r` / `kappa_t` APIs — `TabulatedMoments` accepts those as inputs for user convenience but converts to `c_ij`.
- **Normal-inverse-Gaussian naming** (user decision 2026-12-04): in all new code, text, plot labels, legends, variable and file names write `NormInvGaussPDF` / "normal-inverse-Gaussian" (short label "NormInvGauss"), never the abbreviation "NIG". Existing scripts, LaTeX documents and figures keep the old name on purpose: do not rename them. `NIGPDF` and `_nig_params_from_moments` stay in the package as silent aliases for those old scripts; never remove them or make them warn. Commit messages need no scrubbing.
- **LOS projection** (`physics/los_projection.py`): uses the general binomial expansion `project_to_los(moments, n, mode)`. Not an ABC — geometry, not a model choice. Do not hand-unroll per-order formulae; extend by adding higher `c_ij` methods on the moments class instead.
- **Skew-t PDF** (`physics/velocity_pdf.py`): moment-matching `(gamma1, gamma2) → (alpha, nu)` is pre-tabulated on a grid and cached at `liulu/data/skewt_param_table.npz`. Bump `_SKEWT_TABLE_VERSION` if the grid format changes. Points where the solver fails fall back to Gaussian automatically.
- **Geometry**: the parametrisation in `model.py` integrates over `y = real-space parallel separation`, with `r = sqrt(s_perp^2 + y^2)` and `v_los = aH * (s_par - y) * sign(y)`. The PDF signature is `pdf(v_los, r_perp, r_par)` with `r_par >= 0` — callers must pass `|y|`.

## Testing

Tests live in `liulu/tests/` (configured via `pyproject.toml`). Projection correctness is checked at `mu_r ∈ {0, 1, 1/√2}` with hand-computed expectations — follow that pattern when adding new projection formulae.
