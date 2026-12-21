"""Verify original prospective artifact byte hashes and recompute all summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HASHES = {
    "protocol.json": "a2bf257555110696f0a1d21e377d0aaf52ec86a5e6e1e2e11e5c8ad824ea314b",
    "records.json": "00a866eee068b05bdcc61b6b9a2ed61489c62139ad0bd98c1845f23588368374",
    "summary.json": "ee42279677906fe12041ac290a19981c92a9daaf0f7470d0a19fcb595631d95f",
}
SCENARIOS = ("matched_bank","fresh_transfer","excluded_quartic")
POLICIES = {"all5":5,"width5":5,"all6":6,"predictive6":6}


def audit(folder, table):
    folder = Path(folder)
    data = {}
    for name,digest in HASHES.items():
        raw = (folder/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError(f"source hash mismatch: {name}")
        data[name]=json.loads(raw)
    p=data["protocol.json"]
    if hashlib.sha256(Path(table).read_bytes()).hexdigest()!=p["table_sha256"]:
        raise ValueError("forward table mismatch")
    rows=data["records.json"]
    keys={(r["scenario"],r["case"],r["policy"]) for r in rows}
    expected={(s,i,a) for s in SCENARIOS for i in range(60) for a in POLICIES}
    if keys!=expected or len(rows)!=len(expected):
        raise ValueError("missing or duplicate keys")
    lookup={(r["scenario"],r["case"],r["policy"]):r for r in rows}
    for s,i,a in expected:
        r=lookup[s,i,a]
        base=lookup[s,i,"all5"]
        if r["truth"]!=base["truth"] or r["cost"]!=POLICIES[a]:
            raise ValueError("unmatched truth or incorrect cost")
        if not all(math.isfinite(r[k]) for k in ("truth","estimate","width")) or r["width"]<0:
            raise ValueError("invalid numeric record")
        if a.startswith("all") and not r["accepted"]:
            raise ValueError("unconditional policy abstained")
        if a in ("width5","predictive6"):
            if any(r[k]!=base[k] for k in ("estimate","width","covered")):
                raise ValueError("screen changed posterior")
            if a=="width5" and r["accepted"]!=(r["width"]<=p["threshold"]):
                raise ValueError("width decision mismatch")
            if a=="predictive6" and r["accepted"] and r["width"]>p["threshold"]:
                raise ValueError("predictive decision violates width gate")
    summary=data["summary.json"]
    if len(summary)!=12 or {(r["scenario"],r["policy"]) for r in summary}!={(s,a) for s in SCENARIOS for a in POLICIES}:
        raise ValueError("incomplete summaries")
    for item in summary:
        block=[r for r in rows if (r["scenario"],r["policy"])==(item["scenario"],item["policy"])]
        kept=[r for r in block if r["accepted"]]
        def rmse(rr):
            return math.sqrt(mean((r["estimate"]-r["truth"])**2 for r in rr)) if rr else None
        values=dict(n=len(block),accepted=len(kept),coverage=len(kept)/len(block),
                    unconditional_rmse=rmse(block),conditional_rmse=rmse(kept),
                    total_measurements=sum(r["cost"] for r in block),
                    mean_measurements=mean(r["cost"] for r in block),
                    conditional_interval_coverage=mean(r["covered"] for r in kept) if kept else None)
        for k,v in values.items():
            w=item[k]
            if (v is None and w is not None) or (v is not None and (w is None or not math.isclose(v,w,rel_tol=1e-12,abs_tol=1e-12))):
                raise ValueError(f"summary mismatch: {item['scenario']} {item['policy']} {k}")
    return dict(records=len(rows),summaries=len(summary),truths=180,hashes=HASHES,
                forward_table_sha256=p["table_sha256"],status="passed",
                limitation="PIT and observations absent from original records; no full posterior replay")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--table",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(audit(a.folder,a.table),indent=2))
