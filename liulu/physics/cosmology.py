"""Background cosmological quantities needed by the streaming integral.

Provides aH(z), f(z), D(z) via astropy's FlatLambdaCDM cosmology.
"""

import numpy as np
from astropy.cosmology import FlatLambdaCDM


class Cosmology(FlatLambdaCDM):
    """Background cosmology based on :class:`astropy.cosmology.FlatLambdaCDM`.

    Parameters
    ----------
    Om0 : float
        Present-day matter density parameter.
    H0 : float
        Hubble constant in km/s/Mpc.
    z : float
        Redshift of evaluation.
    gamma_growth : float, optional
        Growth index gamma in ``f = Omega_m(z)**gamma`` (Linder 2005).
        Default 0.55 (GR/LCDM, ~0.2% accurate). Override for
        modified-gravity growth (e.g. ~0.42-0.46 for scalar-tensor /
        f(R)-like enhancement); note the true MG growth rate is generally
        scale-dependent, so a single gamma is itself an approximation.
    """

    def __init__(self, Om0: float, H0: float, z: float,
                 gamma_growth: float = 0.55, **kwargs):
        super().__init__(H0=H0, Om0=Om0, **kwargs)
        self.z = z
        self.gamma_growth = float(gamma_growth)

    @property
    def a(self) -> float:
        """Scale factor."""
        return 1.0 / (1.0 + self.z)

    def Hz(self) -> float:
        """Hubble parameter H(z) in km/s/Mpc."""
        return self.H(self.z).value

    def aH(self) -> float:
        """a * H(z) in km/s/(Mpc/h).

        For distances in Mpc/h:
            v[km/s] = a*H(z)[km/s/Mpc] * delta_r[Mpc/h] * (1/h)[Mpc/(Mpc/h)]

        So aH in km/s/(Mpc/h) = a * H(z) / h.
        """
        return self.a * self.Hz() / self.h

    def f(self) -> float:
        """Linear growth rate f = d ln D / d ln a.

        Uses the approximation f ~ Omega_m(z)**gamma_growth (Linder 2005);
        gamma_growth defaults to 0.55 (GR/LCDM, ~0.2% accurate) and can be
        overridden at construction for modified-gravity growth.
        """
        Omz = self.Om0 * (1 + self.z)**3 / self.efunc(self.z)**2
        return Omz**self.gamma_growth

    def D(self) -> float:
        """Linear growth factor D(z), normalised to D(0) = 1.

        Uses the Carroll, Press & Turner (1992) fitting formula
        (~1-2% accurate for LCDM; not valid for modified gravity).
        """
        def _growth_unnorm(Om, Ode):
            return (5.0 / 2.0) * Om / (
                Om**(4.0 / 7.0) - Ode
                + (1.0 + Om / 2.0) * (1.0 + Ode / 70.0)
            )

        Ez2 = self.efunc(self.z)**2
        Omz = self.Om0 * (1 + self.z)**3 / Ez2
        Odez = self.Ode0 / Ez2

        Dz = _growth_unnorm(Omz, Odez) / (1.0 + self.z)
        D0 = _growth_unnorm(self.Om0, self.Ode0)
        return Dz / D0
