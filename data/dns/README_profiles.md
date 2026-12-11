# Radial passive-scalar DNS profiles

Source: https://newton.dma.uniroma1.it/pipe_prandtl/ (Sapienza University of Rome CFD group, Sergio Pirozzoli et al.). Data CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. Cite Pirozzoli (2023), JFM 965 A7, DOI 10.1017/jfm.2023.387 and Pirozzoli & Wei (2026), JFM 1047 A7, DOI 10.1017/jfm.2026.12214. The files are publicly provided ASCII stats_inn.dat; downloads are stored unmodified with SHA-256 provenance.

The manifest is a separate catalogue snapshot (2026-12-11). Two UIH entries differ from the previously frozen scalar integral benchmark: Pr=0.0625 Re_tau 1130.69 -> 1129.55 and Nu 20.78 -> 21.51; Pr=0.25 Nu 55.58 -> 53.82. The reason is unknown. Historical reference results and the historical reconciliation gate are unchanged; new profile results use the new manifest. This is a catalogue discrepancy, not evidence that the underlying DNS changed.

Face coordinates (column 1) must be used for turbulent flux (14) and molecular flux (15). Centre coordinates (2) are used for U+ (5) and Theta+ (11). The first face molecular flux is prescribed -1 by the source, so it is excluded from the diffusivity ratio. The axis is omitted; points with tiny gradients and countergradient transport are flagged, not replaced with positive values.

The source is thermal passive-scalar DNS, not electrical charge transport. No high-Schmidt-number validation is implied.

Acquired files: data/dns/profiles/<case>.dat. Per-file SHA-256 and exact source URL: results/dns_profiles/summary.json. Acquisition workflow: https://github.com/Open-Energy-Methods/ChargeFlowBayes/actions/runs/48837842602. Source files are CC BY 4.0, separately from the repository software license.
