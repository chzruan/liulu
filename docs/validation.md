# Validation

`liulu` is validated against $N$-body **halo catalogues** (LCDM and $f(R)$
fiducial cosmologies, $z=0.25$, up to 100 boxes, four mass cuts), plus an
independent cross-validation on 25 AbacusSummit `base_c000` boxes
($2\,\mathrm{Gpc}/h$, $z=0.2$, Planck cosmology). The full study is in the
companion LaTeX report (`docs/streaming_model_report.tex`); this page
summarises the conclusions and key figures.

## Compare like with like

A pair-count estimator does not sample $\xi_\ell$ at the bin centre: pycorr's
multipole per $s$ bin is the **$s^2$-weighted average over the bin**, and the
measured $\xi(r)$ per bin belongs at the **pair-weighted** separation, not the
geometric centre. Every comparison here therefore uses
`StreamingModel.multipoles_binned(s_edges)` and a pair-weighted $\xi(r)$
abscissa. Neither is optional: each side is an $\mathcal{O}(2\%)$ effect on
the steep monopole — and on the DEGRACE grids the two *cancel*, which long hid
both. On AbacusSummit the surviving output-side artefact masqueraded as a
$\sim$15% small-$s$ quadrupole "failure" that is really $\sim$4% once the
model is bin-averaged like the measurement.

## The model is correct and literature-consistent

Feeding measured $\xi(r)$ and pairwise velocity moments through the streaming
integral reproduces the measured redshift-space multipoles at (or beyond) the
expected accuracy: $\xi_0$ to a **few per mille** at $s>3\,\mathrm{Mpc}/h$
(0.1–0.4% fracRMS across mass cuts) and the skew-$t$ $\xi_2$ to a few percent
on quasi-linear scales.

![Streaming model vs LCDM halos](img/streaming_vs_halos_100box.png)

## The quadrupole-dip problem and its fix

The residual in $s^2\xi_2$ around $s\sim3$–$5\,\mathrm{Mpc}/h$ — the
Fingers-of-God → Kaiser transition — is **not** numerical: it is the intrinsic
limitation of the four-moment **skew-$t$** shape. The distinct-halo pairwise
velocity PDF there is skewed and leptokurtic (from the intrinsic non-Gaussianity
of the velocity field plus an environmental superposition over pairs; there is no
1-halo term for distinct haloes).

Feeding the **empirically measured** velocity PDF through the identical
integral reproduces the measurement — $\xi_0$ to $\lesssim$0.8% at *every*
scale down to $s\sim1\,\mathrm{Mpc}/h$ and $\xi_2$ to $\sim$8% (median) through
the dip — so the framework and its numerics are exact, and whatever gap a
parametric PDF leaves is its four-moment *shape* error. (An earlier version of
this test appeared to miss the monopole by up to 12%; that was the test's own
estimator artefacts — a $P=0$ hole below the first histogram bin centres and
centre evaluation — both since fixed.)

![Empirical-PDF test](img/empirical_pdf_test.png)

## NIG fixes most of it

Replacing the skew-$t$ with the **NIG** (generalized-hyperbolic) PDF — same four
moments, a Gaussian-mixture shape — cuts the $\xi_2$-dip residual from ~34% to
**~3%**, while keeping the monopole at a few per mille. The improvement is
robust across tracer bias (four mass cuts) and to modified gravity ($f(R)$):
NIG improves the $\xi_2$ $\chi^2/\mathrm{ndof}$ over the skew-$t$ by ~17–29×
for well-populated samples. On AbacusSummit — a different simulation code,
cosmology and redshift, with per-mille errors — NIG lands within a few times
the measurement error at $s>5\,\mathrm{Mpc}/h$. The genuine four-moment
breakdown is confined to the deepest Fingers-of-God ($s\lesssim2\,
\mathrm{Mpc}/h$, worse on Abacus whose FoG is stronger and more leptokurtic),
as the Abacus empirical-PDF test confirms.

![PDF comparison, fiducial LCDM](img/pdf_comparison_fiducial.png)

![Quadrupole across mass cuts, LCDM](img/pdf_comparison_massbins_LCDM.png)

## Is a scale-dependent $\lambda$ worth it?

**No.** This was tested two independent ways and both agree.

*Calibrating on the PDF shape* (per-cell KL divergence) actually loses to a
well-chosen constant $\lambda$: the per-cell $\lambda(r)$ lands at
$\chi^2/\mathrm{ndof}=35$ versus $21$ for a constant $\lambda\simeq0.5$, both far
below NIG's $71$.

![Scale-dependent vs constant lambda (PDF-shape calibration)](img/lambda_improvement.png)

*Calibrating on the $\xi_2$ observable itself* lets a scale-dependent
$\lambda(r)=a+b\ln r$ nudge ahead **in-sample** (LCDM $\log_{10}M\ge13$:
$20.7$ vs $21.7$ full, and a real ~30% gain in the dip). But it **does not
generalise**: refit independently across four masses and on $f(R)$, the slope
$b$ has no consistent sign, the full-range gains are all $\lesssim1$ in
$\chi^2/\mathrm{ndof}$, and on the out-of-distribution $f(R)$ sample $\lambda(r)$
is *worse* than the constant — the signature of overfitting.

(The $\chi^2$ values in this comparison pre-date the estimator-consistent
comparison — self-consistently for every $\lambda$, so the ranking stands;
NIG's own consistent baseline is better still, $71\to42$, leaving even less
for a tuned $\lambda$ to recover.)

![Observable-calibrated lambda across samples](img/lambda_xi2_calibration.png)

## Bottom line

!!! success "Recommended velocity-PDF ladder"
    **NIG** (analytic, zero-tuning) → a single tuned **constant-$\lambda$** GHD →
    a measured-PDF emulator for the last percent. A scale-dependent $\lambda(r)$
    is not worth the extra parameter.

!!! warning "And always compare estimator-consistently"
    `multipoles_binned(s_edges)` against binned measurements; pair-weighted
    $r$ for the $\xi(r)$ table. Two ~2% artefacts that can *cancel* on one
    simulation and *masquerade as model failure* on another.

See [Velocity PDFs](concepts/velocity-pdfs.md) for the models and the
moment→parameter maths.
