"""Bayesian inference and experimental design on top of the turbulent model.

Unknowns: theta = (log10 rho_w [C/m3], log10 D [m2/s]).
Because rho is linear in the wall charge, every prediction factorises as
I(design; theta) = rho_w * G(design; D), so the expensive physics is evaluated
once per D value and stored as a forward table; the posterior is then exact on a
grid (no sampler convergence issues) and SBC / design studies are cheap.

Noise model (a declared synthetic assumption, not instrument data):
y = I + e,  e ~ N(0, sigma_abs^2 + (s_rel I)^2).
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp, xlogy

from .properties import stokes_einstein
from .transport import ChargeModel

U_CANDIDATES = (1.5, 2.5, 3.5, 4.5, 6.0)          # m/s, v0.1 design space
L_CANDIDATES = (0.5, 2.0, 5.0, 12.0, 30.0)        # m
DESIGNS = np.array([(u, l) for u in U_CANDIDATES for l in L_CANDIDATES])
FIXED = (0, 24, 7, 17, 12)                        # v0.1 space-spanning sequence
LOG_RHO_W = (-6.0, -3.0)                          # prior bounds, log10 C/m3


def log_d_bounds(fluid, d_min=0.5e-9, d_max=20e-9):
    """Prior bounds on log10 D from Stokes-Einstein over an ion-diameter range."""
    mu = fluid.rho * fluid.nu
    return (np.log10(stokes_einstein(fluid.T, mu, d_max)), np.log10(stokes_einstein(fluid.T, mu, d_min)))


def forward_table(fluid, R, log_D, Sct=1.0, damping_power=2.0, steps=800, n=400):
    """log G[i_D, i_design] with G = I / rho_w (A per C/m3)."""
    out = np.empty((len(log_D), len(DESIGNS)))
    for i, lD in enumerate(log_D):
        fl = fluid.with_D(10.0 ** lD)
        for iu, U in enumerate(U_CANDIDATES):
            m = ChargeModel(fl, R, U, Sct=Sct, damping_power=damping_power, n=n)
            _, prof = m.march(L_CANDIDATES, steps=steps)
            out[i, iu * len(L_CANDIDATES):(iu + 1) * len(L_CANDIDATES)] = np.log([m.current(p) for p in prof])
    return out


@dataclass
class Problem:
    """Grid posterior over (log10 rho_w, log10 D)."""
    log_D_table: np.ndarray
    logG_table: np.ndarray
    n_rho: int = 121
    n_D: int = 81
    sigma_abs: float = 1e-12      # A
    s_rel: float = 0.05
    log_rho_bounds: tuple = LOG_RHO_W

    def __post_init__(self):
        self.spline = CubicSpline(self.log_D_table, self.logG_table, axis=0)
        lo, hi = self.log_D_table[0], self.log_D_table[-1]
        # cell-centred uniform grid => uniform prior has equal cell masses
        self.gD = lo + (np.arange(self.n_D) + 0.5) * (hi - lo) / self.n_D
        a, b = self.log_rho_bounds
        self.gR = a + (np.arange(self.n_rho) + 0.5) * (b - a) / self.n_rho
        R, Dg = np.meshgrid(self.gR, self.gD, indexing="ij")
        self.theta = np.column_stack([R.ravel(), Dg.ravel()])
        G = np.exp(self.spline(self.gD))                       # n_D x designs
        self.mu = (10.0 ** self.gR)[:, None, None] * G[None, :, :]   # n_rho x n_D x designs
        self.mu = self.mu.reshape(-1, len(DESIGNS)).T          # designs x N
        self.sd = np.sqrt(self.sigma_abs ** 2 + (self.s_rel * self.mu) ** 2)
        self.N = self.theta.shape[0]

    # ------------------------------------------------------------- forward
    def predict(self, theta, spline=None):
        spline = self.spline if spline is None else spline
        theta = np.atleast_2d(theta)
        return (10.0 ** theta[:, 0])[:, None] * np.exp(spline(theta[:, 1]))   # n x designs

    def noise_sd(self, I):
        return np.sqrt(self.sigma_abs ** 2 + (self.s_rel * I) ** 2)

    def sample_prior(self, rng, n):
        a, b = self.log_rho_bounds
        lo, hi = self.log_D_table[0], self.log_D_table[-1]
        return np.column_stack([rng.uniform(a, b, n), rng.uniform(lo, hi, n)])

    # ------------------------------------------------------------ inference
    def loglik(self, j, y):
        return -0.5 * ((y - self.mu[j]) / self.sd[j]) ** 2 - np.log(self.sd[j])

    def posterior(self, obs):
        """obs: iterable of (design index, observed current)."""
        lp = np.zeros(self.N)
        for j, y in obs:
            lp += self.loglik(j, y)
        return np.exp(lp - logsumexp(lp))

    def entropy_reduction(self, p):
        """Prior minus posterior entropy (nats); equals the differential-entropy
        reduction while the posterior is resolved by the grid."""
        return float(np.log(self.N) + np.sum(xlogy(p, p)))

    def summaries(self, p, truth):
        m = p @ self.theta
        sd = np.sqrt(p @ (self.theta - m) ** 2)
        pit = [float(p[self.theta[:, k] < truth[k]].sum()) for k in range(2)]
        cover = []
        for k in range(2):
            vals = self.theta[:, k]
            order = np.argsort(vals)
            cdf = np.cumsum(p[order])
            lo = vals[order][np.searchsorted(cdf, 0.05)]
            hi = vals[order][min(np.searchsorted(cdf, 0.95), len(cdf) - 1)]
            cover.append(bool(lo <= truth[k] <= hi))
        cov = (p * (self.theta[:, 0] - m[0])) @ (self.theta[:, 1] - m[1])
        return dict(mean=m.tolist(), sd=sd.tolist(), pit=pit, covered90=cover,
                    corr=float(cov / (sd[0] * sd[1])), err=(m - truth).tolist())

    # ---------------------------------------------------- experimental design
    def eig(self, p, rng, M=300, exclude=()):
        """Expected information gain for every candidate design by nested Monte
        Carlo with the exact grid marginal (unbiased in the inner sum)."""
        idx = rng.choice(self.N, size=M, p=p)
        out = np.full(len(DESIGNS), -np.inf)
        logp = np.log(np.maximum(p, 1e-300))
        for j in range(len(DESIGNS)):
            if j in exclude:
                continue
            mu_m, sd_m = self.mu[j, idx], self.sd[j, idx]
            y = mu_m + sd_m * rng.standard_normal(M)
            lcond = -0.5 * ((y - mu_m) / sd_m) ** 2 - np.log(sd_m)
            ll = -0.5 * ((y[:, None] - self.mu[j][None, :]) / self.sd[j][None, :]) ** 2 - np.log(self.sd[j])[None, :]
            lmarg = logsumexp(ll + logp[None, :], axis=1)
            out[j] = float(np.mean(lcond - lmarg))
        return out
