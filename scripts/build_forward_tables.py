"""Build the forward tables log G(D, design) for the nominal closure and the two
model-form variants used as synthetic 'truth' in the misspecification study.
Also checks spline interpolation error at the table midpoints."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargeflow.bayes import forward_table, log_d_bounds, DESIGNS          # noqa: E402
from chargeflow.properties import MINERAL_OIL_ZDANOWSKI2020 as FLUID       # noqa: E402

R_PIPE = 0.04
N_TABLE = 41
VARIANTS = {
    "nominal": dict(Sct=1.0, damping_power=2.0),
    "cubic_wall": dict(Sct=1.0, damping_power=1.0),
    "sct_0p7": dict(Sct=0.7, damping_power=2.0),
}

if __name__ == "__main__":
    out = ROOT / "results" / "v02"
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = log_d_bounds(FLUID)
    logD = np.linspace(lo, hi, N_TABLE)
    mids = 0.5 * (logD[1:] + logD[:-1])
    meta = dict(fluid=FLUID.name, source=FLUID.source, R=R_PIPE, log10D_bounds=[lo, hi],
                designs=DESIGNS.tolist(), variants={}, n_table=N_TABLE)
    for name, kw in VARIANTS.items():
        t0 = time.time()
        tab = forward_table(FLUID, R_PIPE, logD, **kw)
        np.savez(out / f"forward_{name}.npz", log_D=logD, logG=tab)
        entry = dict(kw, seconds=round(time.time() - t0, 1))
        if name == "nominal":
            direct = forward_table(FLUID, R_PIPE, mids[::4], **kw)
            spl = CubicSpline(logD, tab, axis=0)(mids[::4])
            entry["max_abs_spline_error_logG"] = float(np.max(np.abs(spl - direct)))
            steps_fine = forward_table(FLUID, R_PIPE, logD[::10], steps=3200, **kw)
            entry["max_abs_axial_step_error_logG"] = float(np.max(np.abs(steps_fine - tab[::10])))
            radial_fine = forward_table(FLUID, R_PIPE, logD[::10], n=800, **kw)
            entry["max_abs_radial_grid_error_logG"] = float(np.max(np.abs(radial_fine - tab[::10])))
        meta["variants"][name] = entry
        print(name, entry, flush=True)
    (out / "forward_tables.json").write_text(json.dumps(meta, indent=2))
