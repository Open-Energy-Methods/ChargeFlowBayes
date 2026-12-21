"""Retrospective selective-risk audit; no fitted thresholds or new truth cases."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargeflow.trust import screen_diffusivity

SCENARIOS = ("matched_bank", "fresh_transfer", "excluded_quartic")
ARMS = ("nominal", "fixed_transfer", "shape_only", "joint")
WIDTHS = (0.5, 1.0, 1.5)


def wilson(success, n, z=1.959963984540054):
    if not 0 <= success <= n:
        raise ValueError("invalid count")
    if not n:
        return None
    p = success / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return [0. if success == 0 else max(0., center-half), 1. if success == n else min(1., center+half)]


def score(rows, selected):
    n = len(rows)
    kept = [r for r, accept in zip(rows, selected, strict=True) if accept]
    covered = sum(r["covered90"][1] for r in kept)
    k = len(kept)
    return {
        "n": n, "accepted": k,
        "acceptance": k/n,
        "acceptance_wilson95": wilson(k, n),
        "accepted_coverage90": covered/k if k else None,
        "accepted_coverage_wilson95": wilson(covered, k),
        "accepted_rmse_log10": math.sqrt(mean(r["err"][1]**2 for r in kept)) if k else None,
        "accepted_mean_width_log10": mean(r["width90"][1] for r in kept) if k else None,
        "accepted_miss_fraction_all": (k-covered)/n,
        "rejected": n-k,
    }


def audit(data):
    n = data["n_per_scenario"]
    rows = data["rows"]
    keys = [(r["scenario"], r["arm"], r["seed"]) for r in rows]
    expected = {(s, a, i) for s in SCENARIOS for a in ARMS for i in range(n)}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("incomplete or duplicate scenario/arm/seed keys")
    truths = {(r["scenario"], r["seed"]): r for r in data["truth_cases"]}
    if len(truths) != n*len(SCENARIOS) or len(data["truth_cases"]) != len(truths):
        raise ValueError("missing or duplicate truth keys")
    if data["sites"][-1] != data["holdout"] or data["holdout"] in data["sites"][:-1]:
        raise ValueError("held-out site not properly reserved")
    out = []
    for s in SCENARIOS:
        for a in ARMS:
            block = sorted((r for r in rows if r["scenario"]==s and r["arm"]==a),
                           key=lambda r:r["seed"])
            for r in block:
                truth = truths[s, r["seed"]]["truth"][1]
                lo, hi = r["bounds90"][1]
                if (r["truth"][1] != truth or
                    not math.isclose(r["mean"][1]-truth, r["err"][1], abs_tol=1e-12) or
                    not math.isclose(hi-lo, r["width90"][1], abs_tol=1e-12) or
                    bool(lo <= truth <= hi) != r["covered90"][1]):
                    raise ValueError("inconsistent D scoring")
                screen_diffusivity(r["width90"][1], r["holdout_pit"])
            rules = [("all", None, False, [True]*n),
                     ("pit_only", None, True, [.05 <= r["holdout_pit"] <= .95 for r in block])]
            for w in WIDTHS:
                for use_pit in (False, True):
                    rules.append(("width_and_pit" if use_pit else "width_only", w, use_pit,
                                  [screen_diffusivity(r["width90"][1],
                                   r["holdout_pit"] if use_pit else None,w).accepted for r in block]))
            for rule,w,use_pit,selected in rules:
                out.append({"scenario":s,"arm":a,"rule":rule,"max_width":w,
                            "uses_reserved_measurement":use_pit, **score(block,selected)})
    return {"scope":"retrospective synthetic selection audit; not independently validated",
            "source_records":len(rows),"independent_truths":len(truths),
            "primary_width_log10":1.0,"sensitivity_widths_log10":list(WIDTHS),
            "pit_range":[.05,.95],"rows":out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"results/joint_inverse/study.json")
    parser.add_argument("--output",type=Path,default=ROOT/"results/trust_audit/summary.json")
    args = parser.parse_args()
    raw=args.source.read_bytes()
    out=audit(json.loads(raw))
    out["source_sha256"]=hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for row in out["rows"]:
        if row["arm"]=="joint" and (row["rule"]=="all" or
            row["max_width"]==1.0 or row["rule"]=="pit_only"):
            print(row["scenario"],row["rule"],row["accepted"],row["accepted_rmse_log10"],
                  row["accepted_coverage90"])
if __name__=="__main__":
    main()
