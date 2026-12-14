#!/usr/bin/env python3
"""Reconstruct the public serving tables and planned inputs, offline and stdlib-only."""

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from pathlib import Path

GPUS = ("rtx4090", "a10080")
MODELS = ("1.5b", "7b")
PREFIXES = ("shared", "unique")
LOADS = (1, 4, 16, 32)
REPEATS = (1, 2, 3, 4)
METRICS = ("completion_tokens_per_s", "latency_p95_s", "ttft_p95_s")
FROZEN = "a020a05f5f01c9d480116102497801cc26122f6fcafed7dbcd214755664fbee8"
_directory = Path(__file__).resolve().parent
DEFAULT_REPO = next(
    (p for p in _directory.parents if (p / "protocols/factorial-serving-v1-freeze.json").is_file()),
    _directory.parent.parent / "repo",
)


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def freeze_check(root):
    data = json.loads((root / "protocols/factorial-serving-v1-freeze.json").read_text())
    check(data.pop("sha256") == FROZEN == sha(data), "Frozen manifest digest")
    for filename, expected in data["sources"].items():
        check(hashlib.sha256((root / filename).read_bytes()).hexdigest() == expected, filename)
    config = data["configuration"]
    cells = config["cells_per_hardware"]
    check(len(cells) == 32 and len({c["id"] for c in cells}) == 32, "Server restart matrix")
    for rep, model, prefix in itertools.product(REPEATS, MODELS, PREFIXES):
        pair = [
            c
            for c in cells
            if (c["replicate"], c["model_alias"], c["prefix_kind"]) == (rep, "qwen-" + model, prefix)
        ]
        check(
            [c["prefix_cache"] for c in pair] == ([False, True] if rep in (1, 4) else [True, False]),
            "Cache order",
        )
        check(
            pair[0]["seed"] == pair[1]["seed"] and pair[0]["concurrency"] == pair[1]["concurrency"],
            "Unpaired setup",
        )
    orders = [next(c for c in cells if c["replicate"] == i)["concurrency"] for i in REPEATS]
    check(all(set(o) == set(LOADS) for o in orders + list(zip(*orders))), "Stage order")
    # Read only the literal sentence bank, without executing repository code.
    tree = ast.parse((root / "inference_lab/pilot.py").read_text())
    sentences = next(
        ast.literal_eval(s.value)
        for s in tree.body
        if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", None) == "SENTENCES"
    )
    words = " ".join(sentences).split()
    lengths = (64, 192, 448, 896)
    prefixes = {p: set() for p in PREFIXES}
    seen = set()
    for rep, kind, c in itertools.product(REPEATS, PREFIXES, LOADS):
        key = f"r{rep}-{kind}-c{c}"
        for trial in ("measured", "warmup"):
            rows = []
            for length in lengths:
                document = " ".join(itertools.islice(itertools.cycle(words), length))
                for i in range(16 if trial == "measured" else 1):
                    name = key + f"-w{length}-{i}"
                    if trial == "warmup":
                        name = "warmup-" + name
                        head = "Warmup reference " + name + "."
                    elif kind == "shared":
                        head = f"Shared reference r{rep} c{c} w{length}."
                    else:
                        head = (
                            "Independent reference " + hashlib.sha256(name.encode()).hexdigest() + "."
                        )
                    if trial == "measured":
                        prefixes[kind].add(len(head))
                    prompt = (
                        head
                        + "\n"
                        + document
                        + f"\n\nTask {i}: summarize the supplied operations, records and checks. Use only these notes."
                    )
                    check(prompt not in seen, "Repeated rendered input")
                    seen.add(prompt)
                    rows.append({"id": name, "prompt": prompt})
            check(sha(rows) == config["workload_hashes"][key][trial], (key, trial))
    return {key: sorted(values) for key, values in prefixes.items()}


def reconstruct(cells, aggregates):
    dims = ("hardware", "model", "prefix", "cache", "concurrency")

    def key(row):
        return tuple(row[d] if i < 3 else int(row[d]) for i, d in enumerate(dims))

    data = {}
    for row in cells:
        k = key(row) + (int(row["repeat"]),)
        check(k not in data, ("Duplicate stage", k))
        check(
            tuple(int(row[f]) for f in ("requests", "successful", "failed")) == (64, 64, 0),
            ("Stage counts", k),
        )
        metrics = tuple(float(row[f]) for f in METRICS)
        check(
            all(math.isfinite(n) and n > 0 for n in metrics) and metrics[2] <= metrics[1],
            ("Invalid stage metric", k),
        )
        data[k] = metrics
    grid = set(itertools.product(GPUS, MODELS, PREFIXES, (0, 1), LOADS))
    check(set(data) == {k + (i,) for k in grid for i in REPEATS}, "Incomplete or unexpected matrix")
    check(len(aggregates) == len(grid) and {key(r) for r in aggregates} == grid, "Aggregate keys")
    for row in aggregates:
        k = key(row)
        check(
            [int(row[f]) for f in ["repeats", "requests", "successful", "failed"]]
            == [4, 256, 256, 0],
            ("Aggregate counts", k),
        )
        metrics = list(zip(*(data[k + (r,)] for r in REPEATS)))
        expected = {"mean_" + name: statistics.mean(vals) for name, vals in zip(METRICS, metrics)}
        expected.update(
            min_completion_tokens_per_s=min(metrics[0]), max_completion_tokens_per_s=max(metrics[0])
        )
        for field, value in expected.items():
            check(
                math.isclose(float(row[field]), value, rel_tol=1e-12),
                ("Aggregate mismatch", k, field),
            )
    results = []
    for gpu, model, kind, c in itertools.product(GPUS, MODELS, PREFIXES, LOADS):
        result = dict(hardware=gpu, model=model, prefix=kind, concurrency=c)
        off, on = ([data[gpu, model, kind, cache, c, i] for i in REPEATS] for cache in (0, 1))
        for j, name in enumerate(("throughput", "latency_p95", "first_text_p95")):
            ratios = [b[j] / a[j] for a, b in zip(off, on)]
            for label, statistic in [("mean", statistics.mean), ("min", min), ("max", max)]:
                result[name + "_" + label] = statistic(ratios)
        results.append(result)
    return results


def review(root, site_js=None):
    header_lengths = freeze_check(root)
    folder = root / "artifacts/factorial-serving-v1"
    cells = read_csv(folder / "cells.csv")
    results = reconstruct(cells, read_csv(folder / "aggregates.csv"))
    summary = json.loads((folder / "summary.json").read_text())
    comparisons = json.loads((folder / "comparisons.json").read_text())
    check(
        summary["comparisons"] == comparisons and summary["freeze_sha256"] == FROZEN,
        "Summary mismatch",
    )
    for row_field, summary_field in [
        ("requests", "total_measured_requests"),
        ("successful", "total_http_successful"),
        ("failed", "total_http_failed"),
    ]:
        check(sum(int(row[row_field]) for row in cells) == summary[summary_field], summary_field)
    check(
        math.isclose(
            sum(x["allocation_rate_estimate_usd"] for x in summary["hardware"]),
            summary["runpod_allocation_rate_estimate_usd"],
            rel_tol=1e-12,
        ),
        "Allocation arithmetic",
    )
    check(set(comparisons["within_hardware_cache"]) == set(GPUS), "Hash count device keys")
    check(
        len(summary["hardware"]) == 2 and {h["hardware"] for h in summary["hardware"]} == set(GPUS),
        "Summary hardware labels",
    )
    for h in summary["hardware"]:
        check(
            (h["cells"], h["stages"], h["requests"], h["successful"], h["failed"])
            == (32, 128, 8192, 8192, 0),
            "Summary device counts",
        )
        check(h["freeze_sha256"] == FROZEN and h["vllm_version"] == "0.10.2", "Device freeze")
    for sample, n in [(comp, 2048) for comp in comparisons["within_hardware_cache"].values()] + [
        (comparisons["across_hardware"], 4096)
    ]:
        check(set(sample) == set(MODELS), "Hash count model keys")
        for m in MODELS:
            check(all(type(x) is int and x >= 0 for x in sample[m].values()), "Hash cell bounds")
            check(
                sample[m]["hash_equal"] + sample[m]["hash_mismatch"] == n == sample[m]["paired"],
                "Hash count arithmetic",
            )
    within = sum(
        r["hash_equal"] for g in GPUS for r in comparisons["within_hardware_cache"][g].values()
    )
    if site_js:
        text = Path(site_js).read_text()
        for c in LOADS:
            published = json.loads(
                re.search(r"^\s*" + str(c) + r": (\[.*?\]),?$", text, re.M).group(1)
            )
            actual = [round(row["throughput_mean"], 6) for row in results if row["concurrency"] == c]
            check(actual == published, ("Portfolio means mismatch", c))
    return dict(
        stages=len(cells),
        aggregates=len(results) * 2,
        successes=summary["total_http_successful"],
        matched_cache_hashes_as_reported=within,
        paired=8192,
        header_lengths_in_characters=header_lengths,
        planned_input_hashes=64,
        source_scope="Public stage aggregates and frozen design only",
    ), results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--site-js", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    audit, rows = review(opts.repo, opts.site_js)
    if opts.output:
        with opts.output.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(audit, indent=2))
