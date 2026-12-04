# API reference

The reference below is generated directly from the in-code docstrings by
[`mkdocstrings`](https://mkdocstrings.github.io/), so it always matches the
source.

| Page | Contents |
|------|----------|
| [StreamingModel](model.md) | the driver: `xi_s_smu`, `xi_s_2d`, `multipoles`, `wedges` |
| [Physics](physics.md) | ABCs, `xi(r)` providers, moments, velocity PDFs, LOS projection, cosmology |
| [Numerics](numerics.md) | interpolation routines, Hankel transforms |
| [I/O](io.md) | table readers and writers |

## Public surface at a glance

```python
from liulu import StreamingModel

from liulu.physics.real_space import TabulatedXi, LinearTheoryXi, HalofitXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import (
    GaussianPDF, SkewTPDF, NormInvGaussPDF,
    GeneralizedHyperbolicPDF, TabulatedGHPDF, scale_dependent_lambda,
)
from liulu.physics.los_projection import project_to_los
from liulu.physics.base import (
    RealSpaceCorrelation, PairwiseVelocityMoments, VelocityPDF,
)

from liulu.numerics.interpolation import (
    loglog_interp, log_linear_interp, log_spline_interp,
)
from liulu.numerics.hankel import pk_to_xi, xi_to_pk
```
