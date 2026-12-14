"""Reconstruct the paper's evidence offline with Python 3.11+. No model imports."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from crosscheck_followup import summarize
from paper_numbers import generate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "paired-decoding-v2"
HF = DATA / "transformers"
ANALYSIS = DATA / "transformers-analysis"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def equivalent(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if type(a) is float and type(b) in (float, int):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def run(*args):
    return subprocess.check_output([sys.executable, "-B", *args], cwd=ROOT)


def verify_diagnostic():
    d = load(ANALYSIS / "diagnostics.json")
    check(d["measured_rows_sha256"] == sha(HF / "rows.jsonl"), "Diagnostic measured rows")
    check(d["measured_manifest_sha256"] == sha(HF / "manifest.json"), "Diagnostic manifest")
    check(d["diagnostic_sha256"] == sha(ROOT / "experiments/transformers/diagnose_study1.py"),
          "Diagnostic program")
    check(d["runner_sha256"] == sha(ROOT / "experiments/transformers/study1.py"), "Timing program")
    check(d["post_hoc"] and not d["measured_logits_observed"], "Diagnostic scope")
    measured = {(r["input_sha256"], r["condition"], r["repeat"]): r for r in rows(HF / "rows.jsonl")
                if r["phase"] == "measured"}
    check(len(d["items"]) == len({item["input_sha256"] for item in d["items"]}) == 12, "Diagnostic grid")
    positions, ties, fresh = [], Counter(), Counter()
    for item in d["items"]:
        check(item["all_decisions_match_argmax"], "Observed decision")
        for arm in ("vanilla", "assisted"):
            for i in range(1, 5):
                r = measured[item["input_sha256"], arm, i]
                for field in ("output_sha256", "text_sha256"):
                    check(item[arm]["rerun_"+field] == r[field], "Rerun hash")
                check(item["rerun_first_mismatch"] == r["first_mismatch"], "Divergence position")
        diff = item["divergence"]
        if diff is None:
            check(item["rerun_first_mismatch"] is None, "Missing divergence scores")
            continue
        check(diff["position"] == item["rerun_first_mismatch"], "Diagnostic offset")
        positions.append(diff["position"])
        a, b = diff["vanilla_observed"], diff["assisted_observed"]
        check(a["vanilla"]["argmax"] and b["assisted"]["argmax"], "Target decisions")
        gap = a["vanilla_minus_assisted"] - b["vanilla_minus_assisted"]
        check(0 <= a["top_two_margin"] + b["top_two_margin"] <= gap + 1e-9 and
              gap <= 2 * diff["vanilla_assisted_linf"] + 1e-9, "Joint margin bound")
        for key in ("vanilla_observed", "assisted_observed", "fresh_no_cache"):
            ties[key] += int(diff[key]["top_tied"])
        for arm in ("vanilla", "assisted"):
            fresh[arm] += int(diff["fresh_no_cache"][arm]["argmax"])
    check((len(positions), min(positions), max(positions)) == (9, 2, 50), "Divergence counts")
    check(ties == {"vanilla_observed":1,"assisted_observed":3,"fresh_no_cache":3}, "Ties")
    check(fresh == {"vanilla":5,"assisted":4}, "Full context choices")


def main():
    run("scripts/check_recorded_results.py", "--verify", "artifacts/colab-archive/audit")
    recovered = ROOT / "artifacts/colab-archive/recovered"
    run("scripts/check_drive.py", "--release", recovered)
    check(equivalent(json.loads(run(recovered/"historical_sensitivity.py")),
                     load(recovered/"historical_sensitivity.json")), "Historical sensitivities")
    print("Historical notebook, three CSVs, 72 recovered observations and task resampling agree.")
    run("experiments/eagle3/verify_public.py", "--evidence", DATA/"vllm")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)/"analysis"
        run("experiments/transformers/analyze_study1.py", HF, "--out", folder)
        check(equivalent(load(folder/"summary.json"), load(ANALYSIS/"summary.json")), "HF summary")
        def tab(folder):
            with (folder/"pairs.csv").open(newline="") as stream:
                return list(csv.DictReader(stream))
        check(tab(folder) == tab(ANALYSIS), "HF pairs")
    for kind in ("transformers", "vllm"):
        stats = summarize(DATA/kind, kind)
        check(equivalent(stats, load(DATA/(kind+"-check.json"))), "Independent check "+kind)
        check(stats["unstable_questions"] == {"baseline":0,"candidate":0}, "Changed stability")
        print(f"{kind}: {stats['overall']['pairs']} pairs, ratio {stats['overall']['ratio']:.6f}")
    verify_diagnostic()
    spec = [r for r in rows(DATA/"vllm/measurements.jsonl") if r["mode"] == "B"]
    excess = Counter(1 + r["spec_counters"]["num_accepted_tokens"] +
                     r["spec_counters"]["num_drafts"] - r["output_tokens"] for r in spec)
    check(excess == {0:28,1:44,2:16,3:8}, "vLLM boundary accounting")
    generate(check=True)
    print("First-divergence diagnostics, boundary accounting, figure and tables agree.")
    path = ROOT / "artifacts/factorial-serving-v1/audit"
    for entry in (path/"SHA256SUMS").read_text().splitlines():
        digest, name = entry.split()
        check(sha(path/name) == digest, "Cache audit digest "+name)
    run(path/"review_serving.py", "--repo", ROOT)
    print("Separate prefix-cache audit verified against published stage summaries.")
    for entry in (DATA/"SHA256SUMS").read_text().splitlines():
        digest,name = entry.split()
        check(sha(DATA/name)==digest, "Changed evidence: "+name)
    print("All paired evidence digests agree.")


if __name__ == "__main__":
    main()
