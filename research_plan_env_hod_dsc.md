# Research plan — Density-split RSD as a probe of galaxy assembly bias

**Status:** proposed (2026-07-06); to be executed in a *new session*.
**Owner:** Cheng-Zong Ruan. **Package:** `liulu` (this repo).
**Companion write-up:** the "Outlook" paragraph in
`manuscript/liulu_paper.tex` (§Conclusions).

---

## 0. TL;DR / goal

Test whether **density-split RSD** (run through `liulu`) is a *velocity-side*
observable handle on **galaxy assembly bias (AB)** that real-space clustering
cannot see. Then extend to $f(R)$ gravity, where AB and velocities are both
environment-amplified, as a modified-gravity (MG) discriminator.

## 1. Central hypothesis

Build two galaxy mocks on the *same* halo catalogue:

- **(A) mass-only HOD** — occupation depends on halo mass alone.
- **(B) environment-augmented HOD** — occupation $N(M\,|\,\delta_{\rm env})$
  carries assembly bias, following Collier, Bose & Li 2026 (arXiv:2606.12565).

Tune (A) and (B) to the **same** number density **and** the same real-space
large-scale clustering $\xi_{\rm LS}$ (volume-averaged $\xi$ over
$s\in[5,20]\,h^{-1}$Mpc). They are then *indistinguishable in real-space
large-scale clustering.*

**Prediction:** the two mocks nonetheless **diverge in the density-split RSD
multipoles** — especially the DS1 (void) and DS5 (cluster) quadrupoles — beyond
the measurement error. If confirmed, density-split RSD carries AB information
invisible to $\xi_{\rm LS}$. In $f(R)$ the divergence is amplified (chameleon
screening makes occupation more environment-dependent; the fifth force makes
velocities more environment-dependent) and concentrated in the unscreened voids.

**Why it matters twice over.** (i) A *new observable* handle on AB. (ii) A
*modelling-systematics* result: density-split observables are split *by*
environment, so an AB-blind HOD propagates Collier et al.'s $10$–$20\%$
real-space clustering error straight into the density-conditioned multipoles and
hence into $f\sigma_8$ — i.e. environment-aware occupation is arguably
*necessary* for unbiased galaxy density-split RSD, not just compatible.

## 2. Background (read first)

- **Collier, Bose & Li 2026** (arXiv:2606.12565), "Galaxy formation in modified
  gravity – II". Env-aware HOD, **real space only, no velocities**. Mass-only
  HOD underestimates clustering by $10$–$20\%$ at $z\lesssim1$; adding
  environment (overdensity of a $2R_{200\rm m}$–$8\,h^{-1}$Mpc annulus, quartiles
  within mass bins) cuts the deficit to $2$–$3\%$. $f(R)$ amplifies AB via
  screening. Also tests concentration $c_{200c}$ as an alternative secondary.
- **Paillas, Cai, Padilla & Sánchez 2021** (arXiv:2101.09854) — density-split
  clustering (DSC): random query seeds, $R=15\,h^{-1}$Mpc top-hat, 5 quintiles,
  cross-correlate each with the tracer field; per-quintile Gaussian streaming.
  $\sim30\%$ tighter $f\sigma_{12}$, $\sim6\times$ tighter AP than the 2PCF.
- **This repo's `liulu` results** (see memory files below): the streaming model
  *commutes with any real-space pair partition* (manuscript §6.1), so DSC runs
  through `liulu` unchanged as cross-correlation streaming — **validated on 25
  AbacusSummit boxes**. The environment-conditioning FoG velocity mixture peaks
  at the **group scale $\sim5\,h^{-1}$Mpc**. **Galaxy** deep-FoG $\xi_2$ is
  dominated by **satellite virial motions supplied by the HOD**, not the
  distinct-halo mixture.

## 3. Assets to reuse (already in this repo)

- `scripts/measure_dsc_abacus.py` — DSC measurement (FFT top-hat density at
  seeds, 5 quintiles, pycorr cross $\xi_R^q$/$\xi_\ell^q$, PairVel cross moments).
  **Generalise it to accept an arbitrary tracer catalogue** (galaxies), not just
  the `logM>=13` halo cut.
- `scripts/dsc_vs_abacus.py` — per-quintile `liulu` streaming (Gauss+NIG) vs the
  measured CCF; the plotting is publication-ready (s²ξ, ±1σ bands, log-s).
- `scripts/env_conditioned_pdf_abacus.py` — the $\delta_R$ top-hat machinery
  (`tophat_smooth`, per-pair labels) and the max-member $\delta_5$ label.
- `scripts/measure_abacus.py` — `MA.load_halos_min`, `MA.cosmo_aH`, `MA.xyz`,
  `MA.geo_centres`.
- `liulu` core: `StreamingModel`, `TabulatedXi`, `TabulatedMoments`,
  Gaussian/skew-t/NIG PDFs. **Do not modify the core** — this is an application.

**Conventions that already bit us (obey them):** s²-weighted bin-averaged model
(`multipoles_binned`) over the estimator's bins; **log-spaced small-s grids**;
$y_{\max}$ comfortably $>$ largest $s$ (use 60). PairVel needs
`JULIA_NUM_THREADS=1`. All Python via `micromamba run -n cosemu`. SLURM: account
dp004, 128-core nodes, box-parallel `xargs`. AbacusSummit `base_c000`: 25 phases,
$(2\,h^{-1}$Gpc$)^3$, $z=0.2$, $aH=92.401$.

## 4. Method — step by step

**Step 0 — target & catalogue.** Start with 1 AbacusSummit `c000` box at
$z=0.2$. Pick a target galaxy sample (e.g. LRG-like $\bar n\sim5\times10^{-4}$,
or simply a fixed $N_{\rm gal}$). Keep the LOS along a box axis.

**Step 1 — build the two HODs.**
- (A) Mass-only HOD (Zheng+2007 5-parameter, or `AbacusHOD`/`abacusutils` if
  present in `cosemu`). Central: $\langle N_c\rangle=\tfrac12[1+{\rm
  erf}((\log M-\log M_{\min})/\sigma)]$; satellites: $\langle N_s\rangle=
  ((M-M_0)/M_1)^\alpha$.
- (B) Environment-augmented HOD. Compute $\delta_{\rm env}$ per halo (Collier's
  $2R_{200\rm m}$–$8\,h^{-1}$Mpc annulus overdensity; need $R_{200\rm m}$ from
  mass; excise the halo's own one-halo region). Split into env quartiles within
  each mass bin and modulate occupation by env rank (either reproduce Collier's
  measured per-quartile HOD if tabulated, or add an assembly-bias parameter that
  shifts $M_{\min}$/$M_1$ with env rank).
- **Match constraint (crux):** re-tune (B) so it has the *same* $\bar n_{\rm
  gal}$ **and** the same $\xi_{\rm LS}$ ($\bar\xi$ over $s\in[5,20]$) as (A), to
  within the density-split measurement error. If they cannot be matched, that is
  itself an informative (null) result.

**Step 2 — velocities (critical for galaxy RSD).**
- Centrals inherit the host halo velocity.
- Satellites: halo velocity $+$ virial dispersion draw
  ($\sigma_v\propto V_{\rm rms}$ or from $M$), with a velocity-bias parameter.
- **Keep the velocity model identical between (A) and (B)** initially, so the
  *only* difference is which halos host galaxies (the AB). (A later variant can
  let velocity bias depend on environment.)

**Step 3 — real-space validation.** Measure $\xi(r)$ for both mocks (pycorr);
confirm $\xi_{\rm LS}$ matched; report the residual. This is the
"indistinguishable in real space" baseline.

**Step 4 — density-split measurement.** Run the (generalised) DSC pipeline on
**both** mocks: random seeds, $R=15$ top-hat $\delta$, 5 quintiles,
cross-correlate seeds×galaxies → redshift-space $\xi_\ell^q(s)$, real-space
$\xi_R^q(r)$, PairVel cross moments. Log grids, $y_{\max}=60$.

**Step 5 — compare & quantify.** Overlay the density-split multipoles (A) vs (B);
compute $\Delta(s^2\xi_\ell^q)$ and its significance against the box-to-box
scatter. Focus on the DS1 and DS5 quadrupoles. **Hypothesis test:** is the
divergence $>$ the measurement error while $\xi_{\rm LS}$ is matched?

**Step 6 — `liulu` prediction.** Feed each mock's per-quintile
$(\xi_R^q,c_{ij}^q)$ through `liulu` (Gauss + NIG). Ask: (i) does `liulu`
reproduce each mock's density-split multipoles? (ii) is the AB signal fully
carried by the *measured conditional ingredients* (so `liulu` reproduces it as a
remapping), or does it need new physics? This decides whether AB is "just"
conditional-ingredient physics the streaming model already handles.

**Step 7 — MG extension (later phase).** Repeat on $f(R)$ vs $\Lambda$CDM
(MG-GLAM boxes, or Collier et al.'s hydro). Prediction: larger density-split
quadrupole divergence in $f(R)$, concentrated in the unscreened voids (DS1) →
density-split RSD as an MG discriminator, complementary to the real-space AB
signal Collier et al. find.

## 5. Frictions / open questions to resolve

1. **Two environment scales.** Occupation env ($\sim8\,h^{-1}$Mpc annulus,
   Collier) vs velocity-closure env (group $\sim5\,h^{-1}$Mpc, our M5 winner) vs
   DSC seed smoothing ($R=15$). Measure their cross-correlation; decide whether
   one $\delta$ suffices or a two-scale label is needed.
2. **Satellite-FoG dominance.** Galaxy deep-FoG $\xi_2$ is dominated by satellite
   virial motions (HOD), which AB modulates via the satellite fraction per
   environment. Disentangle the AB signal from the velocity-bias / satellite-
   fraction degeneracy — vary velocity bias in (A) and see if it can *mimic*
   (B)'s density-split signature (a degeneracy check / potential kill criterion).
3. **Match quality.** Ensure (A)/(B) are matched in $\xi_{\rm LS}$ at the level of
   the *density-split* error, not just loosely — a residual large-scale bias
   difference would masquerade as AB.
4. **Detectability.** Is the AB imprint on $\xi_2$ distinct from linear bias,
   velocity bias, and $f\sigma_8$? Needs a small Fisher/degeneracy study.

## 6. Deliverables

- A comparison figure: density-split multipoles, mass-only vs env-HOD, matched
  $\xi_{\rm LS}$ (mirror the `dsc_vs_abacus.py` style).
- Quantified divergence + significance (single box → 25 boxes).
- `liulu` per-quintile prediction on both mocks.
- If positive: a short paper / manuscript section ("density-split RSD as a probe
  of galaxy assembly bias"); the $f(R)$ version as a follow-up.

## 7. First concrete session task (minimal viable experiment)

On **one** AbacusSummit `c000` box: build (A) mass-only + (B) env-augmented HOD
matched in $\bar n_{\rm gal}$ and $\xi_{\rm LS}$; add central+satellite velocities
(same model for both); run DSC on both; overlay the DS1 & DS5 quadrupoles. If
they diverge beyond the single-box error → scale to 25 boxes and write up. If not
→ recheck the $\xi_{\rm LS}$ match and the env-scale choice before concluding.

## 8. Risks / kill criteria

- (A) and (B) cannot be matched in $\xi_{\rm LS}$ without also matching the
  density-split signal → AB may have no independent RSD handle (useful null).
- The density-split divergence is fully degenerate with a velocity-bias re-tuning
  of (A) → not a clean AB probe.
- Satellite FoG swamps the distinct-halo AB signal → refocus on intermediate $s$
  rather than the deepest FoG.

## 9. Pointers for the new session

- Recall memory: `project-liulu-density-split`, `project-liulu-abacus-validation`,
  `project-liulu-binavg-artefact`, `project-liulu-manuscript`.
- The manuscript's §6 (density-conditioned streaming) and its Conclusions
  "Outlook" paragraph state the synthesis and the necessity argument.
- Check whether `AbacusHOD` (`abacusutils`) is installed in `cosemu`
  (`micromamba run -n cosemu python -c "import abacusnbody"`); if not, a hand-
  rolled Zheng+07 populator + the existing $\delta_R$ machinery is enough.
