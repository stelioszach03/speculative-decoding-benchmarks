"""Independent offline checks for the fixed, complete paired GPU follow-up.

Consumes only hashed logs and run manifests. Never starts an engine. Refuses
partial designs and changed inputs. Cold starts and warmups are out of scope.
The resampling bands describe sensitivity to the prompt mix on one machine.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import re
import statistics

ORDERS = ("AB", "BA", "BA", "AB")
KINDS = ("summarization", "math_reasoning")
FILES = {
    "transformers": "6bf2d8c117fb39a1f7e492f613d203fa3f44dc728d13ad08f13de2e5f98e88d7",
    "vllm": "9e33c1d05ba2849845143f3bf64beee4d60d7db3ead7a2daedee6acdabc77f79",
}
# Hashes of sorted (example key, text digest, input token digest, token count)
# from the independently checked bundles. Includes the disjoint warmups.
IDENTITY = {
    "transformers": "dc68677ead15ceb8189831b45705f3216856aa05c4b355756c8692b3c65dbe75",
    "vllm": "4643376c4c88622bd8d5beba6b4459e1af65030174fc1add249b7e013434372c",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(root, name):
    body = (root / name).read_bytes()
    return [json.loads(s) for s in body.splitlines()] if name.endswith(".jsonl") else json.loads(body)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_inputs(mode, table):
    rows = sorted((key, *identity) for key, identity in table.items())
    require(sha(json.dumps(rows, separators=(",", ":")).encode()) == IDENTITY[mode], "Input metadata mismatch")


def fixed_order(rows, orders, names):
    require(len(rows) == len(orders), "Unexpected grid length")
    for row, expected in zip(rows, orders):
        require(tuple(row[n] for n in names) == expected, "Incomplete or reordered paired grid")


def transformers(root):
    manifest = read(root, "manifest.json")
    complete = read(root, "complete.json")
    for key in ("rows.jsonl", "manifest.json"):
        require(sha((root / key).read_bytes()) == complete[key.split(".")[0]+"_sha256"], "Bad file digest")
    protocol = manifest["protocol"]
    options = dict(inputs_sha256=FILES["transformers"], assistant_max_tokens=8,
                   assistant_schedule="constant", assistant_confidence_threshold=.4,
                   do_sample=False, seed=42, new_tokens=64, dtype="bfloat16")
    require(all(protocol[k] == x for k, x in options.items()), "Transformers settings differ")
    records = read(root, "rows.jsonl")
    items = [*range(8), 9, 10, 11, 12]
    expected = []
    for repeat, order in enumerate(("AB", *ORDERS)):
        for question in (items if repeat else [13]):
            for pos, arm in enumerate(order, 1):
                expected.append(("measured" if repeat else "warmup", repeat, question, order, pos,
                                 "vanilla" if arm == "A" else "assisted"))
    fixed_order(records, expected, ("phase", "repeat", "example_index", "order", "position", "condition"))
    require(len({r["context_sha256"] for r in records}) == 1, "Context changed")
    table, paired = {}, []
    for r in records:
        signature = r["prompt_sha256"], r["input_sha256"], r["input_tokens"]
        require(table.setdefault(r["example_index"], signature) == signature, "Prompt changed")
        proposed = sum(a for a, _ in r["rounds"])
        accepted = sum(b for _, b in r["rounds"])
        require(all(0 <= b <= a <= 8 for a, b in r["rounds"]), "Invalid proposal block")
        require(proposed == r["proposed"] and accepted == r["accepted"]
                and len(r["rounds"]) == r["verification_rounds"], "Incorrect telemetry sum")
        require(len(r["rounds"]) + accepted == (64 if r["condition"] == "assisted" else 0),
                "Inconsistent assisted accounting")
        require(r["output_tokens"] == 64 and r["latency_s"] == r["wall_ns"] / 1e9, "Nonfixed length or timing")
    verify_inputs("transformers", table)
    for i in range(2, 98, 2):
        a, b = sorted(records[i:i+2], key=lambda x: x["condition"] != "vanilla")
        require(a["token_match"] == b["token_match"] == (a["output_sha256"] == b["output_sha256"]),
                "Token parity inconsistency")
        require(a["byte_match"] == b["byte_match"] == (a["text_sha256"] == b["text_sha256"]),
                "Decoded byte parity inconsistency")
        paired.append((a["repeat"], "qa", a["example_index"], a, b))
    return paired


def vllm(root):
    protocol = read(root, "protocol.json")
    require(protocol["full_design"] and protocol["bundle_sha256"] == FILES["vllm"], "Invalid vLLM workload")
    require(protocol["seed"] == protocol["sampling"]["seed"] == protocol["settings"]["seed"] == 42
            and protocol["sampling"]["temperature"] == 0 and not protocol["sampling"]["detokenize"]
            and protocol["sampling"]["ignore_eos"] and protocol["sampling"]["max_tokens"] == 128
            and protocol["settings"]["max_num_seqs"] == 1, "Incompatible vLLM parameters")
    engines = read(root, "engines.jsonl")
    warmup = read(root, "warmups.jsonl")
    records = read(root, "measurements.jsonl")
    names = ("pair", "period", "order", "mode")
    schedule, warm, measured = [], [], []
    for repeat, order in enumerate(ORDERS, 1):
        ids = [f"{k}-{i:02d}" for i in range(1, 13) for k in KINDS]
        Random(41 + repeat).shuffle(ids)
        for position, arm in enumerate(order, 1):
            token = (repeat, position, order, arm)
            schedule += [(*token, "ready"), (*token, "completed")]
            warm.extend([(*token, i, k+"-13") for i, k in enumerate(KINDS, 1)])
            measured.extend([(*token, i, k) for i, k in enumerate(ids, 1)])
    fixed_order(engines, schedule, (*names, "event"))
    fixed_order(warmup, warm, (*names, "position", "id"))
    fixed_order(records, measured, (*names, "position", "id"))
    for row in engines[::2]:
        method, proposals = ("vanilla", 0) if row["mode"] == "A" else ("eagle3", 3)
        require(row["eager"] and not row["prefix_cache"] and row["method"] == method and row["k"] == proposals
                and row["dtype"] == "torch.bfloat16", "Runtime configuration mismatch")
    table = {}
    for r in records + warmup:
        signature = r["prompt_sha256"], r["input_token_sha256"], r["prompt_tokens"]
        require(r["category"] == r["id"].split("-")[0] and table.setdefault(r["id"], signature) == signature,
                "Prompt or category changed")
        require(r["output_tokens"] == 128 and r["finish"] == "length", "Nonfixed output length")
    verify_inputs("vllm", table)
    index = {(row["pair"], row["mode"], row["id"]): row for row in records}
    return [(r["pair"], r["category"], r["id"], r, index[r["pair"], "B", r["id"]])
            for r in records if r["mode"] == "A"]


def bands(groups, mode):
    rounds, seed = (20000, 20261213) if mode == "transformers" else (10000, 42)
    rng = Random(seed)
    values = []
    for _ in range(rounds):
        a = b = 0
        for group in groups:
            size = len(group)
            if mode == "transformers":
                indices = (int(rng.random() * size) for _ in group)
            else:
                indices = (rng.randrange(size) for _ in group)
            for j in indices:
                x, y = group[j]
                a += x
                b += y
        values.append(a / b)
    # Inclusive quantiles use interpolation at (N-1)*p.
    edges = statistics.quantiles(values, n=40, method="inclusive")
    return dict(seed=seed, draws=rounds, p025=edges[0], p975=edges[-1])


def summarize(root, mode):
    require(not (root / "failure.json").exists(), "Failed run")
    pairs = transformers(root) if mode == "transformers" else vllm(root)
    t = "wall_ns" if mode == "transformers" else "elapsed_ns"
    for _, _, _, a, b in pairs:
        for r in (a, b):
            require(type(r[t]) is int and r[t] > 0 and re.fullmatch("[a-f0-9]{64}", r["output_sha256"]),
                    "Invalid time or output hash")

    def stats(selected):
        left = [a[t] for _, _, _, a, b in selected]
        right = [b[t] for _, _, _, a, b in selected]
        sa, sb = sum(left), sum(right)
        matches = sum(a["output_sha256"] == b["output_sha256"] for _, _, _, a, b in selected)
        tokens = len(selected) * selected[0][3]["output_tokens"]
        return dict(pairs=len(left), token_matches=matches, mismatches=len(left)-matches,
                    baseline_ns=sa, candidate_ns=sb, ratio=sa/sb,
                    latency_reduction_pct=100*(sa-sb)/sa, tokens_per_arm=tokens,
                    baseline_tps=tokens*10**9/sa, candidate_tps=tokens*10**9/sb,
                    baseline_mean_s=sa/(len(left)*10**9), candidate_mean_s=sb/(len(left)*10**9),
                    baseline_median_s=statistics.median(left)/10**9, candidate_median_s=statistics.median(right)/10**9,
                    baseline_p95_s=statistics.quantiles(left, n=20, method="inclusive")[-1]/10**9,
                    candidate_p95_s=statistics.quantiles(right, n=20, method="inclusive")[-1]/10**9)

    base = {(r, q): a for r, c, q, a, b in pairs}
    questions = [(c, q) for r, c, q, a, b in pairs if r == 1]
    groups = {}
    for cat, ident in questions:
        group = [(a[t], b[t]) for _, c, q, a, b in pairs if c == cat and ident == q]
        require(len(group) == 4, "Incomplete prompt cluster")
        groups.setdefault(cat, []).append(tuple(map(sum, zip(*group))))
    arms = [[x[i] for x in pairs] for i in (3,4)]
    unstable = [sum(len({p[i]["output_sha256"] for p in pairs if p[2] == q}) > 1 for _, q in questions)
                for i in (3, 4)]
    result = dict(stack=mode, overall=stats(pairs), by_repeat=[stats([p for p in pairs if p[0]==r]) for r in range(1,5)],
                  by_order={o: stats([p for p in pairs if ORDERS[p[0]-1] == o]) for o in ("AB", "BA")},
                  by_task={c: stats([p for p in pairs if p[1] == c]) for c in groups},
                  vanilla_repeat_1_vs_2=stats([(1,c,q,base[1,q],base[2,q]) for c,q in questions]),
                  unstable_questions=dict(baseline=unstable[0], candidate=unstable[1]),
                  resampling=bands([groups[k] for k in (("qa",) if mode == "transformers" else KINDS)], mode))
    if mode == "transformers":
        proposed = sum(r["proposed"] for r in arms[1])
        accepted = sum(r["accepted"] for r in arms[1])
        rounds = sum(r["verification_rounds"] for r in arms[1])
        result["byte_matches"] = sum(x["byte_match"] for x in arms[1])
        result["proposal_counters"] = dict(proposed=proposed, accepted=accepted, rounds=rounds,
                                            acceptance=accepted/proposed, tokens_per_round=3072/rounds)
    else:
        metrics = [r["spec_counters"] for r in arms[1]]
        if all(metrics):
            counts = Counter()
            for m in metrics:
                require(0 <= m["num_accepted_tokens"] <= m["num_draft_tokens"] and m["num_drafts"] >= 0,
                        "Invalid speculation counter delta")
                counts.update(m)
            n = counts["num_draft_tokens"]
            result["proposal_counters"] = dict(counts, acceptance=counts["num_accepted_tokens"]/n if n else None)
        else:
            result["proposal_counters"] = None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack", choices=tuple(FILES))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.stack), indent=2, allow_nan=False))
