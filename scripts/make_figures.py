"""Figures for the v0.2 README from results/v02/*.json (run after the study)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargeflow.bayes import Problem, DESIGNS  # noqa: E402

OUT = ROOT / "results" / "v02"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]   # Okabe-Ito, colour-blind safe
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6, "lines.linewidth": 1.6})


def verification():
    v = json.loads((OUT / "verification.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for i, (k, d) in enumerate(v["exact_bessel"].items()):
        ax[0].loglog(d["n"], d["max_err"], "o-", color=C[i], label=k.replace("R_over_l", "R/ℓ"))
    n = np.array([50, 800.0])
    ax[0].loglog(n, 1e-4 * (n / 50) ** -2, "--", color="#888888", label="slope −2")
    ax[0].set(xlabel="radial nodes", ylabel="max |error| vs exact I₀ solution", title="Exact solution, 2nd order")
    ax[0].set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"])
    ax[0].minorticks_off()
    ax[0].legend(frameon=False)
    fr = v["friction_factor"]
    Re = [r["Re"] for r in fr]
    ax[1].semilogx(Re, [r["f_model"] for r in fr], "o-", color=C[0], label="mixing-length model")
    ax[1].semilogx(Re, [r["f_prandtl"] for r in fr], "s--", color=C[1], label="Prandtl smooth-pipe law")
    ax[1].semilogx(Re, [r["f_blasius"] for r in fr], "^:", color=C[2], label="Blasius")
    ax[1].set(xlabel="Re", ylabel="Darcy friction factor", title="Hydrodynamics")
    ax[1].legend(frameon=False)
    cc = v["chilton_colburn"]
    for i, U in enumerate((1.5, 3.0, 6.0)):
        rows = [r for r in cc if r["U"] == U]
        ax[2].semilogx([r["Sc"] for r in rows], [r["ratio"] for r in rows], "o-", color=C[i], label=f"U = {U} m/s")
    ax[2].axvspan(80, 3000, color="#eeeeee", zorder=0)
    ax[2].axhline(1, color="#888888", lw=0.8)
    ax[2].text(110, 1.32, "correlation range", fontsize=8, color="#555555")
    ax[2].set(xlabel="Schmidt number", ylabel="k_model / k_Chilton–Colburn", title="Wall transfer (oil Sc ≈ 4×10⁶)", ylim=(0.4, 1.45))
    ax[2].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "verification.png", dpi=160)
    plt.close(fig)


def hierarchy():
    v = json.loads((OUT / "verification.json").read_text())["model_hierarchy"]
    L = v["lengths"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    styles = {1.5: "-", 6.0: "--"}
    for i, d in enumerate((0.5, 4.0, 20.0)):
        for U, ls in styles.items():
            row = [r for r in v["rows"] if abs(r["ion_diameter_nm"] - d) < 1e-9 and r["U"] == U][0]
            ax.semilogx(L, row["full_over_reduced"], ls, marker="o", color=C[i], label=f"d = {d:g} nm, U = {U} m/s")
    ax.axhline(1, color="#888888", lw=0.8)
    ax.set(xlabel="pipe length (m)", ylabel="I_full / I_reduced", title="Plug-flow reduced model vs radial model")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "model_hierarchy.png", dpi=160)
    plt.close(fig)


def identifiability():
    z = np.load(OUT / "forward_nominal.npz")
    prob = Problem(z["log_D"], z["logG"], n_rho=241, n_D=161)
    truth = np.array([-4.0, float(np.log10(5.6027e-12))])
    rng = np.random.default_rng(11)
    I = prob.predict(truth)[0]
    y = I + prob.noise_sd(I) * rng.standard_normal(len(I))
    fams = {"short pipes (L ≤ 2 m), 10 runs": [j for j, (u, l) in enumerate(DESIGNS) if l <= 2],
            "long pipes (L ≥ 12 m), 10 runs": [j for j, (u, l) in enumerate(DESIGNS) if l >= 12],
            "all 25 runs": list(range(25))}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3), sharex=True, sharey=True)
    for a, (name, des) in zip(ax, fams.items()):
        p = prob.posterior([(j, y[j]) for j in des]).reshape(prob.n_rho, prob.n_D)
        flat = np.sort(p.ravel())[::-1]
        cdf = np.cumsum(flat)
        levels = sorted({flat[np.searchsorted(cdf, q)] for q in (0.95, 0.5)})
        a.contour(prob.gD, prob.gR, p, levels=levels + [p.max() * 1.0001], colors=[C[0], C[3], C[3]], linewidths=1.2)
        a.plot(truth[1], truth[0], "x", color=C[5], ms=8, mew=2, label="truth")
        a.set(title=name, xlabel="log₁₀ D (m²/s)", ylim=(-5.0, -3.0))
    ax[0].set_ylabel("log₁₀ ρ_w (C/m³)")
    ax[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Posterior 50 % and 95 % regions, matched model, 5 % noise", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "identifiability.png", dpi=160)
    plt.close(fig)


def sbc():
    pits = np.load(OUT / "sbc_pits_fixed.npy")
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for k, nm in enumerate(("log₁₀ ρ_w", "log₁₀ D")):
        ax[k].hist(pits[:, k], bins=10, range=(0, 1), color=C[k], edgecolor="white")
        ax[k].axhline(len(pits) / 10, color="#555555", lw=0.8, ls="--")
        ax[k].set(xlabel=f"posterior CDF at truth, {nm}", title="uniform = calibrated")
    ax[0].set_ylabel("count")
    fig.tight_layout()
    fig.savefig(FIG / "sbc.png", dpi=160)
    plt.close(fig)


def design():
    s = json.loads((OUT / "study.json").read_text())["design"]
    strategies = ("eig", "fixed", "random")
    labels = {"eig": "adaptive (EIG)", "fixed": "fixed", "random": "random"}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    x = np.arange(2)
    for i, st in enumerate(strategies):
        ax[0].bar(x + (i - 1) * 0.26, [s[sc][st]["mean_entropy_reduction"] for sc in ("matched", "cubic_wall_truth")], 0.24, color=C[i], label=labels[st])
        ax[1].bar(x + (i - 1) * 0.26, [s[sc][st]["rmse"][1] for sc in ("matched", "cubic_wall_truth")], 0.24, color=C[i])
        ax[2].bar(x + (i - 1) * 0.26, [s[sc][st]["coverage90"][1] for sc in ("matched", "cubic_wall_truth")], 0.24, color=C[i])
    for a, t in zip(ax, ("entropy reduction (nats)", "RMSE, log₁₀ D", "90 % interval coverage, log₁₀ D")):
        a.set_xticks(x, ["matched model", "misspecified truth"])
        a.set_title(t)
        a.grid(axis="x", visible=False)
    ax[0].set_ylim(0, 7.8)
    ax[2].axhline(0.9, color="#555555", lw=0.8, ls="--")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "design.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    verification()
    hierarchy()
    identifiability()
    if (OUT / "sbc_pits_fixed.npy").exists():
        sbc()
    if (OUT / "study.json").exists():
        design()
    print("figures written to", FIG)
