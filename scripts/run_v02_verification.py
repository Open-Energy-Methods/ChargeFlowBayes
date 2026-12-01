"""Record the G1 verification numbers and the reduced-vs-full model comparison.
Writes results/v02/verification.json. Runtime ~1 min."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import i0e

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargeflow.properties import (BENZENE_CALERO2022, BENZENE_CALERO2022_N0, BENZENE_CALERO2024,  # noqa: E402
                                   MINERAL_OIL_ZDANOWSKI2020 as MO, conductivity_from_ions, debye_length,
                                   stokes_einstein)
from chargeflow.hydro import friction_factor_model, prandtl_smooth, blasius          # noqa: E402
from chargeflow.transport import ChargeModel, exchange_velocity                      # noqa: E402
from chargeflow.physics import current as reduced_current                            # noqa: E402
from chargeflow.bayes import U_CANDIDATES, L_CANDIDATES                              # noqa: E402

R = 0.04


def rel(a, b):
    return float(a / b - 1)


def main():
    out = {}
    b22 = BENZENE_CALERO2022
    lam22 = debye_length(b22.eps, 100 * b22.D, conductivity_from_ions(100 * b22.D, BENZENE_CALERO2022_N0, b22.T))
    D24 = stokes_einstein(298.23, 874.0 * 6.95e-7, 4e-9)
    out["published_values"] = {
        "benzene_2024_D_stokes_einstein": dict(computed=D24, published=1.8e-10, rel_diff=rel(D24, 1.8e-10)),
        "benzene_2024_debye_length_m": dict(computed=BENZENE_CALERO2024.debye, published=5.73e-5, rel_diff=rel(BENZENE_CALERO2024.debye, 5.73e-5)),
        "benzene_2022_conductivity_S_per_m": dict(computed=b22.sigma, published=1.1e-12, rel_diff=rel(b22.sigma, 1.1e-12)),
        "benzene_2022_debye_length_m": dict(computed=lam22, published=2.02e-4, rel_diff=rel(lam22, 2.02e-4)),
        "mineral_oil_relaxation_time_s": dict(computed=MO.tau, note="eps_r 2.20, sigma 1.22e-13 S/m (Zdanowski 2020 Table 1)"),
        "mineral_oil_assumed_D_m2_per_s": dict(computed=MO.D, note="Stokes-Einstein, d = 4 nm (assumption)"),
        "mineral_oil_debye_length_m": dict(computed=MO.debye),
    }
    fr = []
    for Re in (5455.0, 1e4, 21818.0, 5e4, 1e5):
        f, Rp = friction_factor_model(Re)
        fr.append(dict(Re=Re, R_plus=Rp, f_model=f, f_prandtl=prandtl_smooth(Re), f_blasius=blasius(Re),
                       rel_vs_prandtl=rel(f, prandtl_smooth(Re)), rel_vs_blasius=rel(f, blasius(Re))))
    out["friction_factor"] = fr

    base = ChargeModel(MO, R, 3.0, n=50)
    bessel = {}
    for ratio in (5.0, 50.0):
        Kp = (base.flow.Rp / ratio) ** 2 / base.taup
        ell = np.sqrt(Kp * base.taup)
        errs = []
        for n in (50, 100, 200, 400, 800):
            m = ChargeModel(MO, R, 3.0, n=n, y1p=0.2 * base.flow.Rp / n, laminar_K=Kp)
            rho = m.fully_developed()
            ex = i0e(m.rp / ell) / i0e(base.flow.Rp / ell) * np.exp(m.rp / ell - base.flow.Rp / ell)
            errs.append(float(np.max(np.abs(rho - ex))))
        bessel[f"R_over_l={ratio:g}"] = dict(n=[50, 100, 200, 400, 800], max_err=errs,
                                            observed_order=np.log2(np.array(errs[:-1]) / np.array(errs[1:])).tolist())
    out["exact_bessel"] = bessel

    cc = []
    for Sc in (100.0, 1000.0, 3000.0, 3.9e4, MO.Sc):
        for U in (1.5, 3.0, 6.0):
            m = ChargeModel(replace(MO, D=MO.nu / Sc), R, U, n=500)
            k = exchange_velocity(m, m.fully_developed())
            kc = U * m.flow.f / 8 * Sc ** (-2 / 3)
            cc.append(dict(Sc=Sc, U=U, Re=m.flow.Re, k_model=k, k_chilton_colburn=kc, ratio=k / kc,
                           within_correlation_range=bool(Sc <= 3000)))
    out["chilton_colburn"] = cc

    m = ChargeModel(MO, R, 3.0)
    rho = m.fully_developed()
    out["conservation"] = dict(
        discrete_identity_rel=rel(m.cond[0] * (rho[0] - rho[1]), np.sum(m.V[1:] * rho[1:]) / m.taup),
        wall_flux_vs_quadrature_sink_rel=rel(m.wall_flux(rho), m.relaxation_sink(rho)))

    # reduced (v0.1 plug-flow axial) model with the physics-derived exchange velocity vs full model
    hier = []
    for d in (0.5e-9, 4e-9, 20e-9):
        fl = MO.with_D(stokes_einstein(MO.T, MO.rho * MO.nu, d))
        for U in U_CANDIDATES:
            m = ChargeModel(fl, R, U)
            rfd = m.fully_developed()
            k = exchange_velocity(m, rfd)
            _, prof = m.march(L_CANDIDATES, steps=800)
            full = np.array([m.current(p) for p in prof])
            red = np.array([reduced_current(U, L, 1.0, k, exponent=0.0, tau=fl.tau, radius=R) for L in L_CANDIDATES])
            hier.append(dict(ion_diameter_nm=d * 1e9, D=fl.D, U=U, Re=m.flow.Re, k_physics=k,
                             axis_to_mean_charge=float(rfd[-1] / m.mean_charge(rfd)),
                             full_over_reduced=(full / red).tolist(),
                             full_over_reduced_fully_developed=float(m.current(rfd) / reduced_current(U, 1e8, 1.0, k, exponent=0.0, tau=fl.tau, radius=R))))
    out["model_hierarchy"] = dict(lengths=list(L_CANDIDATES), rows=hier,
                                  v01_prior_k0_range_m_per_s=[10 ** -4.3, 10 ** -2.3],
                                  physics_k_range_m_per_s=[min(h["k_physics"] for h in hier), max(h["k_physics"] for h in hier)])
    (ROOT / "results" / "v02" / "verification.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("published_values", "conservation")}, indent=2))
    print("k physics range", out["model_hierarchy"]["physics_k_range_m_per_s"])


if __name__ == "__main__":
    main()
