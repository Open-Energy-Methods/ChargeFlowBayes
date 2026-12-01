"""v0.2 study: calibration (G3), identifiability and misspecification (G4),
experimental design (G5) on the turbulent forward model.

All observations are synthetic. Usage:  python scripts/run_v02_study.py [--quick]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import kstest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargeflow.bayes import Problem, DESIGNS, FIXED, L_CANDIDATES   # noqa: E402

OUT = ROOT / "results" / "v02"


def load(name):
    z = np.load(OUT / f"forward_{name}.npz")
    return z["log_D"], z["logG"]


def simulate(prob, rng, truth, spline, designs):
    I = prob.predict(truth, spline)[0]
    return [(j, I[j] + prob.noise_sd(I[j]) * rng.standard_normal()) for j in designs]


def calibration(prob, rng, n_rep, designs, spline=None, label=""):
    pits, cover, ents, errs, corrs = [], [], [], [], []
    for _ in range(n_rep):
        truth = prob.sample_prior(rng, 1)[0]
        p = prob.posterior(simulate(prob, rng, truth, spline, designs))
        s = prob.summaries(p, truth)
        pits.append(s["pit"]); cover.append(s["covered90"]); errs.append(s["err"]); corrs.append(s["corr"])
        ents.append(prob.entropy_reduction(p))
    pits, cover, errs = np.array(pits), np.array(cover), np.array(errs)
    res = dict(label=label, n=n_rep,
               ks_p=[float(kstest(pits[:, k], "uniform").pvalue) for k in range(2)],
               coverage90=cover.mean(axis=0).tolist(),
               mean_err=errs.mean(axis=0).tolist(),
               rmse=np.sqrt((errs ** 2).mean(axis=0)).tolist(),
               mean_entropy_reduction=float(np.mean(ents)),
               median_corr=float(np.median(corrs)))
    print(json.dumps(res), flush=True)
    return res, pits


def run_design(prob, seed, strategy, truth_spline=None, steps=5, M=1000):
    rng = np.random.default_rng(seed)
    truth = prob.sample_prior(rng, 1)[0]
    I = prob.predict(truth, truth_spline)[0]
    noise = rng.standard_normal(len(DESIGNS))          # common random numbers across strategies
    y = I + prob.noise_sd(I) * noise
    order = rng.permutation(len(DESIGNS))
    erng = np.random.default_rng(10_000 + seed)
    chosen, obs = [], []
    p = np.full(prob.N, 1.0 / prob.N)
    for i in range(steps):
        if strategy == "eig":
            j = int(np.argmax(prob.eig(p, erng, M=M, exclude=chosen)))
        elif strategy == "fixed":
            j = FIXED[i]
        elif strategy == "random":
            j = int(order[i])
        else:
            raise ValueError(strategy)
        chosen.append(j); obs.append((j, y[j]))
        p = prob.posterior(obs)
    s = prob.summaries(p, truth)
    return dict(seed=seed, strategy=strategy, chosen=chosen, truth=truth.tolist(),
                entropy_reduction=prob.entropy_reduction(p), **s)


def paired(a, b, rng):
    d = np.array(a) - np.array(b)
    boot = rng.choice(d, (4000, len(d)), replace=True).mean(axis=1)
    return dict(mean=float(d.mean()), ci95=np.quantile(boot, [0.025, 0.975]).tolist(), frac_positive=float((d > 0).mean()))


def main(quick=False):
    t0 = time.time()
    logD, nominal = load("nominal")
    prob = Problem(logD, nominal)
    alt = {k: CubicSpline(*load(k), axis=0) for k in ("cubic_wall", "sct_0p7")}
    rng = np.random.default_rng(2026)
    res = dict(setup=dict(n_grid=[prob.n_rho, prob.n_D], sigma_abs_A=prob.sigma_abs, s_rel=prob.s_rel,
                          log10_rho_w_bounds=list(prob.log_rho_bounds), log10_D_bounds=[float(logD[0]), float(logD[-1])],
                          designs=DESIGNS.tolist(), fixed=list(FIXED)))
    nrep = 100 if quick else 400

    # ---------------- grid convergence of the posterior (fine grid as reference)
    fine = Problem(logD, nominal, n_rho=241, n_D=161)
    gc = []
    for _ in range(20 if not quick else 5):
        truth = prob.sample_prior(rng, 1)[0]
        obs = simulate(prob, rng, truth, None, FIXED)
        a, b = prob.summaries(prob.posterior(obs), truth), fine.summaries(fine.posterior(obs), truth)
        gc.append(dict(d_mean=np.abs(np.subtract(a["mean"], b["mean"])).tolist(),
                       sd_ratio=np.divide(a["sd"], b["sd"]).tolist(),
                       d_entropy=prob.entropy_reduction(prob.posterior(obs)) - fine.entropy_reduction(fine.posterior(obs))))
    res["grid_convergence"] = dict(max_abs_mean_shift=np.max([g["d_mean"] for g in gc], axis=0).tolist(),
                                   sd_ratio_range=[float(np.min([g["sd_ratio"] for g in gc])), float(np.max([g["sd_ratio"] for g in gc]))],
                                   max_abs_entropy_diff=float(np.max(np.abs([g["d_entropy"] for g in gc]))))
    print("grid", res["grid_convergence"], flush=True)

    # ---------------- G3: simulation-based calibration, matched model
    res["sbc_fixed"], pits = calibration(prob, rng, nrep, FIXED, label="matched, fixed 5-design")
    np.save(OUT / "sbc_pits_fixed.npy", pits)

    # ---------------- G4: identifiability by design family (matched model)
    short = [j for j, (u, l) in enumerate(DESIGNS) if l <= 2.0]
    long_ = [j for j, (u, l) in enumerate(DESIGNS) if l >= 12.0]
    one_len = [j for j, (u, l) in enumerate(DESIGNS) if l == 5.0]
    ident = {}
    for name, des in [("short_L<=2m", short), ("long_L>=12m", long_), ("single_L=5m", one_len), ("all_25", list(range(25)))]:
        ident[name], _ = calibration(prob, rng, nrep // 2, des, label=name)
    res["identifiability"] = ident

    # ---------------- G4: misspecified truth, nominal inference
    mis = {}
    for name, spl in alt.items():
        mis[name], _ = calibration(prob, rng, nrep // 2, FIXED, spline=spl, label=f"truth={name}, fixed")
    res["misspecification"] = mis

    # ---------------- EIG estimator check at the prior
    p0 = np.full(prob.N, 1.0 / prob.N)
    e1 = prob.eig(p0, np.random.default_rng(1), M=1000)
    e1b = prob.eig(p0, np.random.default_rng(3), M=1000)
    e2 = prob.eig(p0, np.random.default_rng(2), M=8000)
    res["eig_check"] = dict(max_abs_diff_M1000_vs_M8000=float(np.max(np.abs(e1 - e2))),
                            max_abs_diff_two_M1000_seeds=float(np.max(np.abs(e1 - e1b))),
                            best_design_M1000=DESIGNS[int(np.argmax(e1))].tolist(),
                            best_design_M8000=DESIGNS[int(np.argmax(e2))].tolist(),
                            eig_M8000=e2.tolist())
    print("eig", {k: v for k, v in res["eig_check"].items() if k != "eig_M8000"}, flush=True)

    # ---------------- G5: sequential design comparison
    seeds = range(20 if quick else 60)
    trials = []
    for scen, spl in [("matched", None), ("cubic_wall_truth", alt["cubic_wall"])]:
        for s in seeds:
            for strat in ("eig", "fixed", "random"):
                trials.append(dict(scenario=scen, **run_design(prob, s, strat, spl)))
        print("design scenario done", scen, round(time.time() - t0), "s", flush=True)
    summ = {}
    brng = np.random.default_rng(7)
    for scen in ("matched", "cubic_wall_truth"):
        summ[scen] = {}
        by = {st: [t for t in trials if t["scenario"] == scen and t["strategy"] == st] for st in ("eig", "fixed", "random")}
        for st, rows in by.items():
            err = np.array([r["err"] for r in rows])
            summ[scen][st] = dict(mean_entropy_reduction=float(np.mean([r["entropy_reduction"] for r in rows])),
                                  rmse=np.sqrt((err ** 2).mean(axis=0)).tolist(),
                                  coverage90=np.mean([r["covered90"] for r in rows], axis=0).tolist())
        for b in ("fixed", "random"):
            summ[scen][f"eig_minus_{b}_entropy"] = paired([r["entropy_reduction"] for r in by["eig"]], [r["entropy_reduction"] for r in by[b]], brng)
            for k, nm in enumerate(("log_rho_w", "log_D")):
                summ[scen][f"{b}_minus_eig_sq_err_{nm}"] = paired([r["err"][k] ** 2 for r in by[b]], [r["err"][k] ** 2 for r in by["eig"]], brng)
        first = [r["chosen"][0] for r in by["eig"]]
        summ[scen]["eig_first_choices"] = {str(DESIGNS[j].tolist()): first.count(j) for j in sorted(set(first))}
    res["design"] = summ
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "study.json").write_text(json.dumps(res, indent=2))
    (OUT / "design_trials.json").write_text(json.dumps(trials))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
