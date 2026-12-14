"""Check complete paired evidence and compute conditional, equal-work speed ratios (stdlib)."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
import statistics

from prepare_study1 import HERE, LOCK, check, file_sha
from study1 import CONDITIONS, K, LENGTH, PROTOCOL, schedule

SEED = 20261213
DRAWS = 20000


def valid_digest(s):
    return (
        isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
    )


def validate(rows):
    check(len(rows) == 98, "Expected 2 warmups plus all 96 measurements")
    identity = {}
    for i, (phase, repeat, index, order) in enumerate(schedule()):
        pair = rows[i * 2 : i * 2 + 2]
        for position, (row, letter) in enumerate(zip(pair, order), 1):
            condition = CONDITIONS[letter == "B"]
            check(
                (
                    row["phase"],
                    row["repeat"],
                    row["order"],
                    row["position"],
                    row["condition"],
                )
                == (phase, repeat, order, position, condition),
                "Unexpected run order or incomplete pair",
            )
            check(
                row["split"] == PROTOCOL["split"] and row["output_tokens"] == LENGTH,
                "Wrong prompt type or unequal generation lengths",
            )
            signature = tuple(
                row[k]
                for k in (
                    "prompt_id",
                    "example_index",
                    "input_sha256",
                    "input_tokens",
                    "input_bytes",
                    "context_sha256",
                    "prompt_sha256",
                )
            )
            check(
                identity.setdefault(index, signature) == signature,
                "Input changed between arms or repeats",
            )
            check(
                all(
                    valid_digest(row[k])
                    for k in (
                        "input_sha256",
                        "output_sha256",
                        "text_sha256",
                        "context_sha256",
                        "prompt_sha256",
                    )
                ),
                "Invalid digest",
            )
            check(
                all(
                    type(row[k]) is int and row[k] > 0
                    for k in (
                        "input_tokens",
                        "input_bytes",
                        "wall_ns",
                        "peak_allocated_bytes",
                    )
                ),
                "Invalid counts",
            )
            check(
                type(row["output_bytes"]) is int and row["output_bytes"] >= 0,
                "Invalid output size",
            )
            check(
                row["wall_ns"] / 1e9 == row["latency_s"]
                and row["cuda_ms"] > 0
                and math.isfinite(row["cuda_ms"]),
                "Invalid timing",
            )
            rounds = row["rounds"]
            check(
                all(
                    type(n) is int and type(a) is int and 0 <= a <= n <= K
                    for n, a in rounds
                ),
                "Bad proposal counts",
            )
            check(
                len(rounds) == row["verification_rounds"]
                and sum(n for n, _ in rounds) == row["proposed"]
                and sum(a for _, a in rounds) == row["accepted"],
                "Inconsistent proposal sums",
            )
            check(
                len(rounds) + row["accepted"]
                == (LENGTH if condition == "assisted" else 0),
                "Inconsistent verification rounds",
            )
        a, b = pair
        token_match = a["output_sha256"] == b["output_sha256"]
        byte_match = a["text_sha256"] == b["text_sha256"]
        if token_match:
            check(
                byte_match, "Identical token IDs did not yield identical decoded bytes"
            )
        if byte_match:
            check(a["output_bytes"] == b["output_bytes"], "Inconsistent decoded length")
        check(
            a["first_mismatch"] == b["first_mismatch"], "Inconsistent mismatch offset"
        )
        for row in pair:
            check(
                row["byte_match"] is byte_match and row["token_match"] is token_match,
                "Parity flag disagrees with hashes",
            )
            offset = row["first_mismatch"]
            check(
                offset is None
                if token_match
                else type(offset) is int and 0 <= offset < LENGTH,
                "Invalid mismatch offset",
            )
    check(
        len({s[0] for s in identity.values()})
        == len({s[2] for s in identity.values()})
        == 13,
        "Non-distinct input set",
    )
    check(len({s[5] for s in identity.values()}) == 1, "Unexpected context count")
    return rows[2:]


def load(folder):
    folder = Path(folder)
    done = json.loads((folder / "complete.json").read_text())
    for name, field in (
        ("rows.jsonl", "rows_sha256"),
        ("manifest.json", "manifest_sha256"),
    ):
        check(file_sha(folder / name) == done[field], "Evidence digest mismatch")
    meta = json.loads((folder / "manifest.json").read_text())
    check(
        meta["protocol"] == PROTOCOL and meta["assets"] == LOCK,
        "Incompatible protocol or model locks",
    )
    for path, key in (
        ("study1.py", "source_sha256"),
        ("prepare_study1.py", "preparation_sha256"),
        ("study1_lock.json", "lock_sha256"),
    ):
        check(
            file_sha(HERE / path) == meta[key],
            "Reproduction source differs from recorded run: " + path,
        )
    return validate(
        [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    )


def quantile(sorted_values, q):
    p = (len(sorted_values) - 1) * q
    low = int(p)
    return sorted_values[low] + (p - low) * (
        sorted_values[math.ceil(p)] - sorted_values[low]
    )


def paired_bootstrap(prompts, draws=DRAWS, seed=SEED):
    """Resample complete question blocks. No cross-context or hardware inference."""
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        chosen = rng.choices(prompts, k=len(prompts))
        ratios.append(sum(v for v, _ in chosen) / sum(b for _, b in chosen))
    ratios.sort()
    return dict(
        seed=seed,
        draws=draws,
        unit="question with all four pairs retained",
        p025=quantile(ratios, 0.025),
        p975=quantile(ratios, 0.975),
    )


def ratio(rows, key):
    return sum(x[key] for x in rows if x["condition"] == "vanilla") / sum(
        x[key] for x in rows if x["condition"] == "assisted"
    )


def analyze(rows):
    arms = {name: [r for r in rows if r["condition"] == name] for name in CONDITIONS}
    by_arm = {}
    for name, sample in arms.items():
        elapsed = [r["latency_s"] for r in sample]
        t = sum(elapsed)
        by_arm[name] = dict(
            measurements=len(sample),
            seconds=t,
            median_s=statistics.median(elapsed),
            p95_s=quantile(sorted(elapsed), 0.95),
            tokens=sum(r["output_tokens"] for r in sample),
            tokens_per_s=sum(r["output_tokens"] for r in sample) / t,
            decoded_bytes=sum(r["output_bytes"] for r in sample),
            eos_token_count=sum(r["eos_count"] for r in sample),
            cuda_seconds=sum(r["cuda_ms"] for r in sample) / 1000,
            peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in sample),
        )
    paired = []
    for a, b in zip(arms["vanilla"], arms["assisted"], strict=True):
        check(
            a["prompt_id"] == b["prompt_id"] and a["repeat"] == b["repeat"],
            "Unpaired data",
        )
        paired.append(
            dict(
                example_index=a["example_index"],
                repeat=a["repeat"],
                order=a["order"],
                vanilla_s=a["latency_s"],
                assisted_s=b["latency_s"],
                wall_speed_ratio=a["latency_s"] / b["latency_s"],
                cuda_speed_ratio=a["cuda_ms"] / b["cuda_ms"],
                token_match=a["token_match"],
                byte_match=a["byte_match"],
                first_mismatch=a["first_mismatch"],
                proposed=b["proposed"],
                accepted=b["accepted"],
                verification_rounds=b["verification_rounds"],
            )
        )
    items = sorted({x["example_index"] for x in paired})
    blocks = [
        (
            sum(x["vanilla_s"] for x in paired if x["example_index"] == i),
            sum(x["assisted_s"] for x in paired if x["example_index"] == i),
        )
        for i in items
    ]
    changed = {
        name: sum(
            len({r["output_sha256"] for r in sample if r["example_index"] == i}) > 1
            for i in items
        )
        for name, sample in arms.items()
    }
    n = by_arm["assisted"]["tokens"]
    rounds = sum(x["verification_rounds"] for x in paired)
    proposed = sum(x["proposed"] for x in paired)
    accepted = sum(x["accepted"] for x in paired)
    check(n == rounds + accepted and proposed > 0, "Invalid assisted totals")
    y = n / rounds
    cost = (by_arm["assisted"]["seconds"] / rounds) / (by_arm["vanilla"]["seconds"] / n)
    speed = ratio(rows, "latency_s")
    check(math.isclose(y / cost, speed, rel_tol=1e-12), "Decomposition failed")
    stats = dict(
        schema=PROTOCOL["schema"],
        arms=by_arm,
        pairs=len(paired),
        distinct_questions=len(items),
        distinct_contexts=1,
        wall_speed_ratio=speed,
        cuda_speed_ratio=ratio(rows, "cuda_ms"),
        paired_log_geomean=math.exp(
            statistics.mean(math.log(p["wall_speed_ratio"]) for p in paired)
        ),
        assisted_faster_pairs=sum(p["wall_speed_ratio"] > 1 for p in paired),
        assisted_faster_questions=sum(v > a for v, a in blocks),
        wall_ratio_by_repeat=[
            ratio([r for r in rows if r["repeat"] == k], "latency_s")
            for k in range(1, 5)
        ],
        wall_ratio_by_order={
            o: ratio([r for r in rows if r["order"] == o], "latency_s")
            for o in ("AB", "BA")
        },
        question_resampling_sensitivity=paired_bootstrap(blocks),
        token_match_pairs=sum(p["token_match"] for p in paired),
        byte_match_pairs=sum(p["byte_match"] for p in paired),
        nonrepeatable_questions=changed,
        proposal_count=proposed,
        accepted_draft_tokens=accepted,
        accepted_per_proposed=accepted / proposed,
        verification_rounds=rounds,
        mean_proposals_per_round=proposed / rounds,
        output_tokens_per_round=y,
        effective_round_cost_in_baseline_tokens=cost,
        proposal_length_histogram=dict(
            sorted(Counter(m for r in arms["assisted"] for m, _ in r["rounds"]).items())
        ),
    )
    return stats, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, help="Create a fresh analysis directory")
    args = parser.parse_args()
    stats, paired = analyze(load(args.evidence))
    report = json.dumps(stats, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "summary.json").write_text(report)
        with (args.out / "pairs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, paired[0].keys())
            writer.writeheader()
            writer.writerows(paired)
    print(report, end="")


if __name__ == "__main__":
    main()
