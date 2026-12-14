"""Supplementary descriptive checks using paired first-run observations.

One paired draw always carries all three methods. Resample exactly twelve
prompt IDs within each task. This cannot characterize new seeds, engine
initializations, device variation or variation in the wider prompt population.
"""
import csv
import json
from math import fsum
from pathlib import Path
import random
import statistics

def calculate(source, draws=20000, seed=42):
    with source.open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    pairs=[(float(r["baseline_latency_s"]),float(r["n3_latency_s"]),float(r["n5_latency_s"]),
            float(r["baseline_f1"]),float(r["n3_f1"]),float(r["n5_f1"]))for r in rows]
    strata={task:[i for i,r in enumerate(rows) if r["category"]==task]
            for task in ("summarization","math_reasoning")}
    if len(rows)!=24 or any(len(g)!=12 for g in strata.values()):
        raise ValueError("Expected two equal prompt sets")
    def statistics_for(group):
        b,a,c,f,g,h=map(fsum,zip(*(pairs[i] for i in group)))
        return dict(ratio_3=b/a,ratio_5=b/c,ratio_5_over_3=c/a,
                    delta_f1_3=(g-f)/len(group),delta_f1_5=(h-f)/len(group))
    original=statistics_for(range(24))
    jack=[statistics_for([x for x in range(24)if x!=i]) for i in range(24)]
    rng=random.Random(seed)
    simulated=[statistics_for([rng.choice(s) for s in strata.values() for _ in s]) for _ in range(draws)]
    out={}
    for k,v in original.items():
        qs=statistics.quantiles([s[k]for s in simulated],n=40,method="inclusive")
        out[k]=dict(observed=v, p025=qs[0],p975=qs[-1],leave_one_out_min=min(j[k] for j in jack),leave_one_out_max=max(j[k] for j in jack))
    return {"draws":draws,"seed":seed,"conditional_on":"Fixed observed runs, 12 prompts within each task",
            "scope":"Descriptive prompt resampling only. Each sampled item carries all three observations.","metrics":out}

if __name__=="__main__":
    print(json.dumps(calculate(Path(__file__).with_name("study2_pairs.csv")),indent=2))
