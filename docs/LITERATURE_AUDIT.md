# Initial literature and equation register

Status: preliminary text-based source audit, not a full-resolution PDF review. No external figures or datasets have been digitized. No physical validation is claimed.

| Source | Access / use | Outstanding |
|---|---|---|
| Abedian & Sonin (1982), JFM 120, 199–217, https://doi.org/10.1017/S0022112082002730 | Publisher abstract and author-uploaded text: charge conservation, convection current, simplified turbulent velocity and diffusivity profiles, exponential current development. | Audit original typeset equations, applicability, boundary conditions and published curves. Direct PDF retrieval failed. |
| Abedian & Sonin (1986), Chem Eng Sci 41, 3183–3189, https://www.sciencedirect.com/science/article/pii/0009250986850552 | Abstract identifies comparisons with smooth-pipe hydrocarbon data. | Obtain full paper and recover data and uncertainty. |
| Cabaleiro et al. (2019), IEEE TIA 55, 5235–5238, https://doi.org/10.1109/TIA.2019.2917053 | Indexed article text at https://www.academia.edu/108792431/ ; Eq. 2 resting layer, Eq. 9 eddy diffusivity model, distinct model assumptions, example Re=4000. | HAL PDF unavailable in this session. Visually confirm signs/radicals and exact parameter precision, reproduce turbulent cases and figures 2–5. |
| Zdanowski (2020), Energies 13, 3225, https://doi.org/10.3390/en13123225 | Publisher HTML, Table 1 Oil 1: density 871 kg/m³, viscosity 2.20e-5 m²/s, conductivity 1.22e-13 S/m, relative permittivity 2.20 at 20 C. Apparatus 4 mm diameter, 400 mm length, U 0.34–1.75 m/s. | Re=61.8–318.2 at 20 C; cannot validate turbulent case. Eq. 1 as rendered mixes a dimensionless term with an area term; do not use until original checked. |
| Zmarzly & Boczar (2008), Distribution measurement of streaming electrification current in pipes, https://www.researchgate.net/publication/251861548_Distribution_measurement_of_streaming_electrification_current_in_pipes | Abstract states laminar and turbulent measurements. | Obtain full text, identify conditions and usable data. |
| Large eddy simulations of electrification of liquid dielectrics in channel flow (2024), https://www.sciencedirect.com/science/article/abs/pii/S0950423024002237 | Abstract/indexed text, motivation for future closure comparison. | Full text and data access. |
| Talts et al. (2018), https://arxiv.org/abs/1804.06788 | SBC methodology reference. | Extend discrete randomized PIT check to continuous posterior and NUTS. |
| Pyro optimal experiment design documentation, https://docs.pyro.ai/en/stable/contrib.oed.html | EIG methodology reference. | Independent continuous EIG estimate and convergence. |

## Equation audit

The axial model in this repository is a newly chosen surrogate, not Abedian–Sonin's derivation. Cross-section averaging with plug convection gives U dq/dz = 2k(qw-q)/R - q/tau. Here k is a phenomenological wall exchange velocity, not turbulent eddy diffusivity. tau=epsilon/sigma. The bulk relaxation term represents a simplified electrical sink and is not an explicit Poisson/current boundary-value solution. The inferred q_w is a surrogate wall equilibrium parameter, not a measured wall charge. All terms have units C m^-3 s^-1; I=pi R² U q has units A. The model requires a physical wall exchange and effective electrical sink closure; no extrapolation to transformer geometry or safe operating limits is intended.

The independent resting-layer numerical check uses provisional transcription of Cabaleiro Eq. 2: q' = sqrt(1+q²) F/r, F'=rq, F=-r psi'. Regularity requires F(0)=0. Weak-charge limit gives q proportional to I0(r) and is verified analytically. With centre charge 3.5 and radius 1, the solver gives wall charge 11.38189533 vs reported 11.32 (0.547% discrepancy). This is not exact reproduction; source rounding or transcription/model details remain unresolved. No turbulent curve reproduced.
