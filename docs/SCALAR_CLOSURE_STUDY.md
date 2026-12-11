# Passive-scalar closure comparison and charge-transport sensitivity

This is a partial reconciliation of previously developed work, sourced from local commit 31a66aa0f437d538fbacb6cb08f2511830c0ad46. The default charge solver is unchanged. The optional scalar_closure argument supports exploratory transfer sensitivity.

## Method

The scalar wall-normal flux balance is integrated at the published friction Reynolds number with the existing mean velocity closure. UIH flux is r/R; CHF flux follows the integrated thermally developed energy balance. Nu = 2 Re_tau Pr / Theta_m+, with velocity-weighted mixed mean Theta_m+. Nominal and cubic momentum closures use the original nut_plus damping powers 2 and 1, respectively. The scalar-specific closure uses 0.459 z (1-exp(-z/19.2))^2, with z=y+(1-y+/(2 Re_tau)). The coefficient and damping scale come from Pirozzoli (2023), eq. 3.5 and accompanying text; the smooth outer extension is an additional modelling assumption. No fit to these cases was performed here.

## Previously computed results (local study; regenerate to verify)

| Group | Nominal | Cubic momentum | Scalar-specific |
|---|---:|---:|---:|
| UIH all 11 | 9.30% | 25.56% | 17.56% |
| UIH Pr>=0.25 (6) | 4.70% | 31.54% | 3.74% |
| CHF Pr=1 (6) | 5.57% | 23.55% | 4.02% |

Entries are mean absolute relative Nu errors. UIH is reproduction, not independent validation. Quadrature refinement previously changed results by at most 4.94e-7 relative.

For the synthetic oil (Sc approximately 3.93 million), U=3 m/s and L=30 m, current per unit wall charge was 1.47969e-6, 8.22271e-6 and 4.71597e-6 m^3/s respectively. These predictions are unvalidated extrapolations far beyond the thermal DNS range (Pr <= 16). They cannot identify the correct charge closure. No charge-transport experimental validation is claimed.

## Reproduction

Run python -m pytest -q and python scripts/scalar_closure_study.py. The latter writes study.json and two plots to results/scalar_closure/. No historical Bayesian study files are changed by this import.
