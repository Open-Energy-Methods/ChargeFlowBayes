"""Checks of the v0.2 inference layer on small synthetic tables (fast, no physics solves)."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp

from chargeflow.bayes import Problem, DESIGNS


def toy_problem(**kw):
    logD = np.linspace(-12.0, -10.5, 7)
    # log G linear in log D with a design-dependent slope, so D is (weakly) identifiable
    slopes = np.linspace(1.0, 2.0, len(DESIGNS))
    logG = -15.0 + slopes[None, :] * (logD[:, None] + 11.25) + np.log(np.arange(1, len(DESIGNS) + 1))[None, :]
    return Problem(logD, logG, **kw)


def test_prediction_is_linear_in_wall_charge():
    p = toy_problem(n_rho=11, n_D=9)
    a = p.predict(np.array([[-4.0, -11.0]]))
    b = p.predict(np.array([[-3.0, -11.0]]))
    assert np.allclose(b, 10 * a, rtol=1e-12)


def test_grid_tables_match_direct_prediction():
    p = toy_problem(n_rho=11, n_D=9)
    k = 37
    assert np.allclose(p.mu[:, k], p.predict(p.theta[k])[0], rtol=1e-12)


def test_posterior_is_normalised_and_concentrates():
    p = toy_problem(n_rho=41, n_D=31)
    truth = p.theta[700]
    I = p.mu[:, 700]
    post = p.posterior([(j, I[j]) for j in range(len(DESIGNS))])
    assert post.sum() == pytest.approx(1.0, abs=1e-12)
    m = post @ p.theta
    assert np.all(np.abs(m - truth) < 0.15)


def test_eig_against_quadrature_for_a_discrete_prior():
    """Nested Monte Carlo EIG (exact grid marginal) vs 1-D quadrature of the mutual
    information between y and a discrete theta, for one design."""
    p = toy_problem(n_rho=5, n_D=5, s_rel=0.3)
    prior = np.full(p.N, 1.0 / p.N)
    j = 3
    mu, sd = p.mu[j], p.sd[j]

    def dens(y):
        return np.sum(prior * np.exp(-0.5 * ((y - mu) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd))

    def integrand(y):
        f = dens(y)
        return -f * np.log(f) if f > 0 else 0.0
    lo, hi = (mu - 8 * sd).min(), (mu + 8 * sd).max()
    edges = np.unique(np.concatenate([np.linspace(lo, hi, 400), mu]))
    h_y = sum(quad(integrand, a, b, limit=200)[0] for a, b in zip(edges[:-1], edges[1:]))
    h_y_given_theta = np.sum(prior * (0.5 * np.log(2 * np.pi * np.e * sd ** 2)))
    exact = h_y - h_y_given_theta
    est = p.eig(prior, np.random.default_rng(0), M=40000)[j]
    assert est == pytest.approx(exact, abs=0.02)


def test_eig_excludes_designs_and_is_nonnegative_on_average():
    p = toy_problem(n_rho=21, n_D=15)
    prior = np.full(p.N, 1.0 / p.N)
    e = p.eig(prior, np.random.default_rng(1), M=2000, exclude=[0, 5])
    assert np.isneginf(e[0]) and np.isneginf(e[5])
    assert np.all(e[np.isfinite(e)] > -0.05)


def test_entropy_reduction_bounds():
    p = toy_problem(n_rho=21, n_D=15)
    assert p.entropy_reduction(np.full(p.N, 1.0 / p.N)) == pytest.approx(0.0, abs=1e-12)
    delta = np.zeros(p.N); delta[3] = 1.0
    assert p.entropy_reduction(delta) == pytest.approx(np.log(p.N))
