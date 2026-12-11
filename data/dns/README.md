# Passive-scalar DNS reference values

The 17 rows in pipe_scalar_nusselt.csv are transcribed from the published Cases table at https://newton.dma.uniroma1.it/pipe_prandtl/ (accessed 2026-12-11). Eleven uniform internal heating (UIH) cases and six constant wall heat flux (CHF) cases are included. Source folder identifiers are preserved. Database license: CC BY 4.0, per its README.

References: S. Pirozzoli (2023), JFM 965 A7, https://doi.org/10.1017/jfm.2023.387; S. Pirozzoli and T. Wei (2026), JFM 1047 A7, https://doi.org/10.1017/jfm.2026.12214. The UIH dataset informed the original scalar law, so it is not an independent holdout. The later CHF cases are an external comparison, not a preregistered holdout.

No raw radial profiles are included. These are passive thermal scalar statistics, not charge-transport observations.

## Bulk-flow comparison and source correction

pipe_chf_pr1.csv contains six global Reynolds-number pairs from the same source. The earlier local v0.3.0 transcription was reconciled with the current catalogue: Re_tau for CHF180 181.19 to 179.95, CHF500 497.26 to 495.54, CHF1140 1132.11 to 1131.77 (Re_b 44000 to 44001), CHF2000 1972.0 to 1971.75. Cause of discrepancy unknown. The corrected mean absolute friction-factor error is 2.106%, not 1.78%. Lowest-Re error 8.327%; remaining maximum 1.113%. No raw radial statistics were ingested. Darcy friction factor is derived from the published pairs using f=32(Re_tau/Re_b)^2. No fitting was performed. This tests bulk mean-flow hydrodynamics only.
