# Literature and equation register

Status legend: **read** = full text read and the quoted items checked against it;
**metadata** = title, authors, venue or abstract checked only; **not audited** =
listed by an earlier version and not yet re-checked. No external figure has been
digitised and no published dataset is used for calibration.

## Sources used by the v0.2 physics model

| Source | Status | What is taken from it | Check in this repository |
|---|---|---|---|
| Calero, Grosshans & Papalexandris (2022), *A computational framework for electrification of liquid flows*, J. Loss Prev. Process Ind. 74, 104637. Open access: https://research.dial.uclouvain.be/bitstreams/03e5312e-d93a-4cf6-85db-8cbecde14e52/download | read | Charge balance eq. 12/15, current density eq. 10, conductivity eq. 11, Debye length eq. 13-14; benzene Table 1; laminar test with D x 100 and lambda_D = 2.02e-4 m | `test_benzene_2022_conductivity_and_debye_length` reproduces sigma (0.10 %) and lambda_D (0.27 %) |
| Calero, Grosshans & Papalexandris (2024), *Large eddy simulations of flow electrification of liquid dielectrics*, 15th ISHPMIE, Naples. Open access: https://research.dial.uclouvain.be/bitstreams/b331474f-9749-4721-987d-2c130e37907e/download | read | Gradient-diffusion closure of the unresolved charge flux, D_t = nu_t / Sc_t (eq. 10-11); constant (Dirichlet) wall charge; benzene Table 1; Stokes-Einstein D with d = 4 nm; lambda_D ~ 5.73e-5 m | `test_benzene_2024_debye_length_and_diffusivity` reproduces D (0.11 %) and lambda_D (0.09 %). Their LES used Sc_t = 4 for the *subgrid* flux; a RANS Sc_t is a different quantity, so Sc_t = 1 is used here and 0.7 is a stress test |
| Zdanowski (2020), *Streaming Electrification Phenomenon of Electrical Insulating Oils for Power Transformers*, Energies 13, 3225, https://doi.org/10.3390/en13123225 | read (HTML) | Table 1, oil 1 at 20 C: rho 871 kg/m3, viscosity 2.20e-5 m2/s, sigma 1.22e-13 S/m, eps_r 2.20; rig: 400 mm x 4 mm pipes, 0.34-1.75 m/s | tau = 159.67 s (`test_mineral_oil_relaxation_time`). The rig is laminar (Re 62-318 at 20 C), so it is not used as a turbulent benchmark. D is not reported there and is an inferred parameter here |
| Calero, Grosshans & Papalexandris (2023), *Electrification in turbulent channel flows of liquid dielectrics*, Phys. Fluids 35, 045119, https://doi.org/10.1063/5.0138425 | metadata | Context only (DNS of the same equations) | none |
| Chilton-Colburn analogy, as stated in Incropera et al., *Fundamentals of Heat and Mass Transfer* (stated range 0.6 < Sc < 3000) | textbook | Benchmark for the wall mass-transfer rate of the closure | `test_wall_transfer_against_chilton_colburn`: within -18 % to +25 % for Sc 100-3000 |
| Prandtl smooth-pipe law and Blasius correlation (e.g. White, *Fluid Mechanics*); Nikuradse mixing length with van Driest damping (e.g. Schlichting & Gersten, *Boundary-Layer Theory*) | textbook | Mean-flow closure and its check | `test_friction_factor_against_smooth_pipe_laws`: within 8.3 % at Re 5455, within 3.8 % for Re >= 1e4 |
| Talts et al. (2018), *Validating Bayesian Inference Algorithms with Simulation-Based Calibration*, https://arxiv.org/abs/1804.06788 | metadata | SBC procedure | `scripts/run_v02_study.py` |

## Sources listed by v0.1 (not re-audited in v0.2)

| Source | v0.1 note | v0.2 status |
|---|---|---|
| Abedian & Sonin (1982), JFM 120, 199-217, https://doi.org/10.1017/S0022112082002730 | Turbulent pipe charging theory | not audited; full text not accessible from this environment. The v0.2 model is *not* a reproduction of it |
| Abedian & Sonin (1986), Chem. Eng. Sci. 41, 3183-3189 | Comparison with hydrocarbon data | not audited |
| Cabaleiro, Paillat, Artana & Touchard (2019), IEEE Trans. Ind. Appl. 55, 5235-5238, https://doi.org/10.1109/TIA.2019.2917053 | Resting-layer eq. 2 (v0.1 reproduced 11.38 vs a reported 11.32) and an Re = 4000 case | not audited; the 11.32 value and the transcription are unverified. This is the intended G2 benchmark once the full text is in hand |
| Zmarzly & Boczar (2008), *Distribution measurement of streaming electrification current in pipes* | Laminar and turbulent measurements (abstract) | not audited |
| *Large eddy simulations of electrification of liquid dielectrics in channel flow* (2024), ScienceDirect S0950423024002237 | Future closure comparison | not audited (the ISHPMIE 2024 paper above, by the same authors, was read) |
| Pyro OED documentation | EIG methodology | not used in v0.2 |

## Equation audit (v0.2)

Mean-field charge balance in a fully developed turbulent pipe flow, axisymmetric,
with streamwise diffusion neglected against convection:

    U(r) d(rho)/dx = (1/r) d/dr [ r (D + nu_t/Sc_t) d(rho)/dr ] - rho/tau,   tau = eps/sigma

All terms are C m^-3 s^-1. This is Calero et al. (2022) eq. 12 averaged in time, with
the turbulent flux in gradient-diffusion form as in Calero et al. (2024) eq. 10-11.
The relaxation term is the divergence of the ohmic current sigma E combined with
Gauss's law; it is exact for a homogeneous liquid of constant conductivity.
Neglected: the Lorentz force in the mean momentum balance (reported to be very weak
for this class of flow by Calero et al. 2024, citing their 2023 DNS), streamwise diffusion, and any
wall physicochemistry beyond a constant wall charge density rho_w.
Streaming current I = 2 pi int U rho r dr (A). Because the equation is linear and
the boundary data scale with rho_w, I = rho_w G(U, L; D, closure).
