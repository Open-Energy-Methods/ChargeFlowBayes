"""Fluid property sets and derived electrical scales.

Every number below is copied from the cited source; nothing is fitted.
Derived quantities (Debye length, relaxation time, Stokes-Einstein
diffusivity) use the formulas stated in Calero et al. (2022, 2024).
"""
from dataclasses import dataclass, replace
import math

E0 = 1.602176634e-19        # elementary charge, C (SI exact)
KB = 1.380649e-23           # Boltzmann constant, J/K (SI exact)
EPS0 = 8.8541878128e-12     # vacuum permittivity, F/m (CODATA 2018)


def relaxation_time(eps, sigma):
    """Charge relaxation time tau = eps/sigma (s)."""
    return eps / sigma


def debye_length(eps, D, sigma):
    """lambda_D = sqrt(eps D / sigma), Calero et al. (2022) eq. 14."""
    return math.sqrt(eps * D / sigma)


def debye_length_from_ions(eps, T, n0):
    """lambda_D = sqrt(eps kB T / (e0^2 n0)), Calero et al. (2022) eq. 13."""
    return math.sqrt(eps * KB * T / (E0 ** 2 * n0))


def conductivity_from_ions(D, n0, T):
    """sigma = e0^2 D n0 / (kB T), Calero et al. (2022) eq. 11."""
    return E0 ** 2 * D * n0 / (KB * T)


def stokes_einstein(T, mu, d):
    """D = kB T / (3 pi mu d) for an ion of diameter d, as used by Calero et al. (2024)."""
    return KB * T / (3.0 * math.pi * mu * d)


@dataclass(frozen=True)
class Fluid:
    name: str
    rho: float      # kg/m3
    nu: float       # m2/s
    eps: float      # F/m
    sigma: float    # S/m
    D: float        # m2/s, ionic diffusivity
    T: float        # K
    source: str

    @property
    def tau(self):
        return relaxation_time(self.eps, self.sigma)

    @property
    def debye(self):
        return debye_length(self.eps, self.D, self.sigma)

    @property
    def Sc(self):
        return self.nu / self.D

    def with_D(self, D):
        return replace(self, D=D)


# Calero, Grosshans & Papalexandris (2024), Table 1, benzene at 298.23 K.
# The paper reports lambda_D ~ 5.73e-5 m and D from Stokes-Einstein with d = 4 nm.
BENZENE_CALERO2024 = Fluid(
    name="benzene (Calero et al. 2024, Table 1)",
    rho=874.0, nu=6.95e-7, eps=2.01e-11, sigma=1.1e-12, D=1.8e-10, T=298.23,
    source="Calero, Grosshans & Papalexandris, ISHPMIE 2024, Table 1")

# Calero, Grosshans & Papalexandris (2022), Table 1, benzene at 298 K
# (n0 = 7.97e13 ions/m3 chosen there to match sigma ~ 1.1e-12 S/m).
BENZENE_CALERO2022_N0 = 7.97e13
BENZENE_CALERO2022 = Fluid(
    name="benzene (Calero et al. 2022, Table 1)",
    rho=879.0, nu=7.24e-7, eps=2.04e-11,
    sigma=conductivity_from_ions(2.21e-9, BENZENE_CALERO2022_N0, 298.0),
    D=2.21e-9, T=298.0,
    source="Calero, Grosshans & Papalexandris, J. Loss Prev. Proc. Ind. 74 (2022) 104637, Table 1")

# Zdanowski (2020), Energies 13, 3225, Table 1, oil 1 (fresh mineral oil) at 20 C.
# D is NOT reported there; it is set by Stokes-Einstein with an assumed 4 nm ion,
# following the Calero et al. (2024) procedure. It is an inferred parameter below.
_MO_RHO, _MO_NU, _MO_T = 871.0, 2.20e-5, 293.15
MINERAL_OIL_ZDANOWSKI2020 = Fluid(
    name="mineral oil 1 (Zdanowski 2020, Table 1, 20 C)",
    rho=_MO_RHO, nu=_MO_NU, eps=2.20 * EPS0, sigma=1.22e-13,
    D=stokes_einstein(_MO_T, _MO_RHO * _MO_NU, 4e-9), T=_MO_T,
    source="Zdanowski, Energies 13 (2020) 3225, Table 1; D assumed (Stokes-Einstein, d = 4 nm)")
