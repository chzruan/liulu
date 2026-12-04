# Physics

Astrophysical content only — concrete models inherit the ABCs in
`liulu.physics.base`. See [Architecture](../concepts/architecture.md).

## Base classes

### Real-space correlation

::: liulu.physics.base.RealSpaceCorrelation

### Pairwise velocity moments

::: liulu.physics.base.PairwiseVelocityMoments

### Velocity PDF

::: liulu.physics.base.VelocityPDF

## Real-space correlation providers

### TabulatedXi

::: liulu.physics.real_space.TabulatedXi

### Linear-theory / Halofit

::: liulu.physics.real_space.LinearTheoryXi

::: liulu.physics.real_space.HalofitXi

## Pairwise velocity moments

### TabulatedMoments

::: liulu.physics.pairwise_velocity.TabulatedMoments

## Velocity PDFs

### Gaussian

::: liulu.physics.velocity_pdf.GaussianPDF

### Skew-t

::: liulu.physics.velocity_pdf.SkewTPDF

### Generalized hyperbolic

::: liulu.physics.velocity_pdf.GeneralizedHyperbolicPDF

### Normal-inverse-Gaussian

::: liulu.physics.velocity_pdf.NormInvGaussPDF

### Tabulated GH

::: liulu.physics.velocity_pdf.TabulatedGHPDF

### Scale-dependent

::: liulu.physics.velocity_pdf.scale_dependent_lambda

## LOS projection

::: liulu.physics.los_projection.project_to_los

## Cosmology

::: liulu.physics.cosmology.Cosmology
