#!/usr/bin/env python3
"""Read two pre-hashed serving archives serially, without filesystem extraction.

Only whitelisted aggregate fields leave this program. Keep the input files private.
Run alongside review_serving.py using Python 3.11+ and the standard library.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import statistics
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from review_serving import DEFAULT_REPO, GPUS, PREFIXES, MODELS, LOADS, check, read_csv, review, sha

PINS = {
    "rtx4090": "139ad9fa602fb1329c8fcb14529b92f9c023a4a34a3f1919e7d1d8024a6b16e1",
    "a10080": "2fb4e264925586c6d8ca152dcb8c3c76b5fea78c8e079cfb772e8a8f0e69d77b",
}
METRIC_NAMES = (
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "prompt_tokens_total",
    "generation_tokens_total",
    "num_preemptions_total",
    "request_success_total",
)
SHA = re.compile(r"[a-f0-9]{64}")


def file_digest(path):
    check(0 < path.stat().st_size <= 40 * 1024**2, "Unexpected compressed file size")
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for piece in iter(lambda: stream.read(1024**2), b""):
            h.update(piece)
        return h.hexdigest()


def expected_paths(freeze):
    files = {"tests.log", "runtime-packages.txt"}
    files.update(
        "output/" + s
        for s in ["environment.json", "freeze.json", "manifest.json", "gpu-identity.json"]
    )
    for cell in freeze["configuration"]["cells_per_hardware"]:
        root = "output/" + cell["id"] + "/"
        files.update(
            root + s for s in ["server-settings.json", "server.log", "gpu.csv", "gpu.stderr"]
        )
        for c in LOADS:
            stage = root + "c" + str(c) + "/"
            files.update(
                stage + s
                for s in [
                    "workload.jsonl",
                    "warmup-workload.jsonl",
                    "warmups.jsonl",
                    "metrics-before.txt",
                    "metrics-after.txt",
                    "client.log",
                    "client/manifest.json",
                    "client/requests.jsonl",
                    "client/summary.json",
                    "client/workload.jsonl",
                ]
            )
    return files


def verified_files(path, hardware, freeze):
    check(file_digest(path) == PINS[hardware], "Archive does not match public SHA-256")
    expected = expected_paths(freeze)
    directories = {
        str(p) for f in expected for p in PurePosixPath(f).parents if p != PurePosixPath(".")
    }
    allowed = expected | directories
    seen = set()
    size = 0
    files = {}
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            check(m.name not in seen and m.name in allowed, "Unexpected or duplicate tar path")
            seen.add(m.name)
            if m.isdir():
                check(m.name in directories and m.size == 0, "Unexpected directory")
                continue
            size += m.size
            check(
                m.isfile()
                and not m.issparse()
                and m.name in expected
                and 0 <= m.size <= 2 * 1024**2
                and size <= 200 * 1024**2,
                "Unexpected tar member type or size",
            )
            if not m.name.endswith((".log", ".stderr", "runtime-packages.txt")):
                with tar.extractfile(m) as stream:
                    raw = stream.read(m.size + 1)
                check(len(raw) == m.size, "Truncated member")
                files[m.name] = raw
    check(expected <= seen, "Missing archive members")
    return files


def number_close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def lines(data):
    return [json.loads(v) for v in data.splitlines()]


def stamp(text):
    return datetime.fromisoformat(text).timestamp()


def metrics(data, model, cache):
    vals = Counter()
    flags = []
    for text in data.decode("utf-8").splitlines():
        if not text.startswith("vllm:"):
            continue
        name = text.split("{", 1)[0][5:]
        if name == "cache_config_info":
            flags.append(('enable_prefix_caching="' + str(cache) + '"') in text)
        if name in METRIC_NAMES:
            check('model_name="' + model + '"' in text, "Prometheus model")
            value = float(text.split()[-1])
            check(value.is_integer() and value >= 0, "Nonintegral counter")
            vals[name] += int(value)
            if name == "request_success_total" and 'finished_reason="length"' in text:
                vals["length_total"] = int(value)
    check(
        flags == [True] and set(vals) == set(METRIC_NAMES) | {"length_total"},
        "Prometheus counters or cache flag",
    )
    return vals


def gpu_samples(blob, device, uuid):
    rows = []
    for record in csv.DictReader(io.StringIO(blob.decode()), skipinitialspace=True):
        check(
            record["name"] == device and record["uuid"] == uuid and int(record["index"]) == 0,
            "GPU identity",
        )
        at = (
            datetime.strptime(record["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        util = float(record["utilization.gpu"])
        used = int(record["memory.used"])
        check(
            0 <= util <= 100 and 0 <= used <= int(record["memory.total"]), "GPU utilization or memory"
        )
        check(not rows or rows[-1][0] < at, "Telemetry clock regression")
        rows.append((at, util, used))
    check(len(rows) > 1, "Missing telemetry")
    return rows


def validate_row(row, model):
    check(
        row["ok"] is True
        and row["error"] is None
        and row["http_status"] == 200
        and row["stream_done"] is True
        and not row["non_text_output_seen"],
        "HTTP/stream status",
    )
    check(
        row["actual_model"] == model
        and row["prompt_tokens"] > 0
        and row["completion_tokens"] == 128
        and row["finish_reason"] == "length",
        "Model or output length",
    )
    check(
        SHA.fullmatch(row["content_sha256"])
        and row["content_sha256"] != hashlib.sha256(b"").hexdigest(),
        "Digest format",
    )
    events = [e["elapsed_s"] for e in row["events"]]
    check(
        events and events == sorted(events) and 0 < events[0] <= events[-1] <= row["latency_s"],
        "Event times",
    )
    check(all(e["utf8_bytes"] > 0 for e in row["events"]), "Empty chunk")
    check(number_close(row["ttft_s"], events[0]), "First text chunk timing")
    gaps = [x - y for x, y in zip(events[1:], events)]
    check(gaps == row["itl_stream_s"], "Inter-chunk timing")
    check(
        len(events) >= 2 and number_close(row["tpot_s"], (events[-1] - events[0]) / 127),
        "Chunk-derived TPOT proxy",
    )
    return abs(stamp(row["finished_at"]) - stamp(row["started_at"]) - row["latency_s"])


def percentile(series, q):
    x = sorted(series)
    a, b = divmod((len(x) - 1) * q, 100)
    return ((100 - b) * x[a] + b * x[min(a + 1, len(x) - 1)]) / 100


def check_distribution(data, ref, label):
    check(
        ref["count"] == len(data) and number_close(statistics.mean(data), ref["mean"]),
        label + " counts/means",
    )
    for q in (50, 95, 99):
        check(number_close(percentile(data, q), ref["p" + str(q)]), label + " percentiles")


def peak_inflight(rows):
    events = sorted(
        (stamp(r[field]), delta)
        for r in rows
        for field, delta in [("started_at", 1), ("finished_at", -1)]
    )
    n = peak = 0
    for _, value in events:
        n += value
        peak = max(n, peak)
    return peak


def verify_slot(hardware, archive_dir, freeze, public, hashes):
    files = verified_files(archive_dir / (hardware + "-output.tar.gz"), hardware, freeze)
    cfg = freeze["configuration"]

    def get(name):
        return json.loads(files["output/" + name])

    env = get("environment.json")
    check(
        env["hardware"] == hardware
        and env["packages"]["vllm"] == "0.10.2"
        and env["source_hashes"] == freeze["sources"]
        and get("freeze.json") == freeze,
        "Environment or freeze",
    )
    identity = get("gpu-identity.json")
    parts = [x.strip() for x in identity["stdout"].strip().split(",")]
    check(
        identity["returncode"] == 0 and len(parts) == 4 and parts[0] == cfg["hardware"][hardware],
        "GPU identity",
    )
    manifest = get("manifest.json")
    check(
        manifest["hardware"] == hardware
        and manifest["status"] == "complete"
        and manifest["cells"] == [c["id"] for c in cfg["cells_per_hardware"]],
        "Cell sequence",
    )
    earlier = stamp(manifest["started_at"])
    results = []
    for cell in cfg["cells_per_hardware"]:
        folder = "output/" + cell["id"] + "/"
        settings = json.loads(files[folder + "server-settings.json"])
        cache = cell["prefix_cache"]
        model = cell["model"]
        check(
            all(settings[k] == v for k, v in cell.items())
            and settings["hardware"] == hardware
            and settings["gpu_identity_measured"] == identity["stdout"]
            and settings["packages_measured"] == env["packages"]
            and settings["image_expected"] == cfg["image"],
            "Server manifest",
        )
        cmd = settings["launch_command"]
        expected = [
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--revision",
            cell["revision"],
            "--tokenizer-revision",
            cell["revision"],
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "32",
            "--max-num-batched-tokens",
            "4096",
            "--gpu-memory-utilization",
            "0.8",
            "--tensor-parallel-size",
            "1",
            "--seed",
            "17",
            "--generation-config",
            "vllm",
            "--disable-log-requests",
            "--enable-prefix-caching" if cache else "--no-enable-prefix-caching",
        ]
        check(cmd[1:] == expected, "vLLM command")
        gpu = gpu_samples(files[folder + "gpu.csv"], parts[0], parts[1])
        for concurrency in cell["concurrency"]:
            key = (
                hardware,
                cell["replicate"],
                cell["model_alias"][5:],
                cell["prefix_kind"],
                int(cache),
                concurrency,
            )
            stage = folder + "c" + str(concurrency) + "/"

            def raw(name):
                return files[stage + name]

            workload = lines(raw("workload.jsonl"))
            warm = lines(raw("warmup-workload.jsonl"))
            active = lines(raw("client/workload.jsonl"))
            expected_hashes = cfg["workload_hashes"]["r%d-%s-c%d" % (key[1], key[3], concurrency)]
            check(
                sha(workload) == expected_hashes["measured"]
                and sha(warm) == expected_hashes["warmup"],
                "Prompt identity",
            )
            random.Random(cell["seed"]).shuffle(workload)
            check(active == workload, "Shuffled workload")
            client = json.loads(raw("client/manifest.json"))
            fields = dict(
                status="completed",
                requested_model=model,
                runner_sha256=freeze["sources"]["inference_lab/benchmark.py"],
                concurrency=[concurrency],
                requests_per_stage=64,
                warmup_per_stage=0,
                max_tokens=128,
                fixed_output_tokens=True,
                temperature=0,
                workload_order_seed=cell["seed"],
                workload_sha256=hashlib.sha256(raw("workload.jsonl")).hexdigest(),
                server_metadata_user_reported=settings,
            )
            check(all(client.get(k) == v for k, v in fields.items()), "Client manifest")
            warms = lines(raw("warmups.jsonl"))
            rows = lines(raw("client/requests.jsonl"))
            check(
                len(warms) == len(warm) == 4 and len(rows) == len(active) == 64,
                "Warmup and measured counts",
            )
            check(
                [r["workload_id"] for r in warms] == [x["id"] for x in warm]
                and all(r["warmup"] for r in warms),
                "Warmup ID",
            )
            rows.sort(key=lambda row: int(row["request_id"].split("-")[-1]))
            check(
                all(
                    r["workload_id"] == x["id"]
                    and r["request_id"] == f"c{concurrency}-measured-{i}"
                    and not r["warmup"]
                    and r["concurrency"] == concurrency
                    for i, (r, x) in enumerate(zip(rows, active))
                ),
                "Measured request ID or assigned order",
            )
            drift = max(validate_row(r, model) for r in rows + warms)
            for r in rows:
                hashes[key + (r["workload_id"],)] = (r["content_sha256"], r["prompt_tokens"])
            summaries = json.loads(raw("client/summary.json"))["stages"]
            check(len(summaries) == 1, "Summary count")
            summary = summaries[0]
            start = stamp(summary["started_at"])
            end = stamp(summary["finished_at"])
            check(
                earlier <= min(stamp(r["started_at"]) for r in warms)
                and max(stamp(r["finished_at"]) for r in warms) <= start,
                "Warmup overlap or stage order",
            )
            check(
                start <= min(stamp(r["started_at"]) for r in rows)
                and max(stamp(r["finished_at"]) for r in rows) <= end,
                "Measured requests outside stage",
            )
            earlier = end
            check(
                summary["concurrency"] == concurrency
                and summary["successful"] == summary["requests"] == 64
                and summary["failed"] == 0
                and not summary["failures_by_kind"],
                "Summary counts",
            )
            elapsed = summary["elapsed_s"]
            latency = [r["latency_s"] for r in rows]
            first = [r["events"][0]["elapsed_s"] for r in rows]
            gaps = [v for r in rows for v in r["itl_stream_s"]]
            for metric, series in [
                ("latency_all_s", latency),
                ("latency_success_s", latency),
                ("ttft_s", first),
                ("itl_stream_s", gaps),
                ("tpot_s", [r["tpot_s"] for r in rows]),
            ]:
                check_distribution(series, summary[metric], metric)
            tokens = sum(r["completion_tokens"] for r in rows)
            input_tokens = sum(r["prompt_tokens"] for r in rows)
            check(
                tokens == summary["completion_tokens"] == 8192
                and number_close(summary["successful_requests_per_s"], 64 / elapsed)
                and number_close(summary["completion_tokens_per_s"], tokens / elapsed),
                "Stage throughput",
            )
            cell_summary = public[key]
            for metric, value in [
                ("completion_tokens_per_s", tokens / elapsed),
                ("latency_p95_s", percentile(latency, 95)),
                ("ttft_p95_s", percentile(first, 95)),
            ]:
                check(
                    number_close(float(cell_summary[metric]), value),
                    "Public value mismatch " + metric,
                )
            before, after = (
                metrics(raw("metrics-" + phase + ".txt"), model, cache)
                for phase in ("before", "after")
            )
            increments = {k: int(after[k] - before[k]) for k in before}
            check(all(v >= 0 for v in increments.values()), "Counter reset")
            readings = [t for t in gpu if start <= t[0] <= end]
            within = [
                t
                for t in readings
                if any(stamp(r["started_at"]) <= t[0] <= stamp(r["finished_at"]) for r in rows)
            ]
            results.append(
                dict(
                    hardware=hardware,
                    repeat=key[1],
                    model=key[2],
                    prefix=key[3],
                    cache=int(cache),
                    concurrency=concurrency,
                    elapsed_s=elapsed,
                    stage_clock_abs_ms=abs(end - start - elapsed) * 1e3,
                    request_clock_max_abs_ms=drift * 1e3,
                    peak_clients=peak_inflight(rows),
                    mean_clients=sum(latency) / elapsed,
                    start_order_changed=not all(
                        a["started_at"] <= b["started_at"] for a, b in zip(rows, rows[1:])
                    ),
                    completion_tokens=tokens,
                    prompt_tokens=input_tokens,
                    first_text_p50_s=percentile(first, 50),
                    latency_p50_s=percentile(latency, 50),
                    within_stage_samples=len(readings),
                    active_samples=len(within),
                    active_util_mean_pct=statistics.mean(t[1] for t in within) if within else None,
                    active_memory_peak_mib=max((t[2] for t in within), default=None),
                    **increments,
                )
            )
    check(earlier <= stamp(manifest["finished_at"]), "Run time")
    return results


def paired_hashes(hashes):
    """Pair by recorded workload ID and design cell, never by completion order."""
    check(len(hashes) == 16384, "Unexpected request keys")
    totals = defaultdict(Counter)
    strata = defaultdict(Counter)
    for (gpu, rep, model, prefix, mode, c, uid), (value, n_tokens) in hashes.items():

        def pair(other_gpu, other_mode):
            other, other_n = hashes[other_gpu, rep, model, prefix, other_mode, c, uid]
            check(n_tokens == other_n, "Input token counts differ within a pair")
            return Counter(
                paired=1, hash_equal=int(value == other), hash_mismatch=int(value != other)
            )

        if mode == 0:
            delta = pair(gpu, 1)
            totals[gpu, model].update(delta)
            strata[model, prefix, c].update(delta)
        if gpu == GPUS[0]:
            totals["cross", model].update(pair(GPUS[1], mode))
    grouped = {
        "within_hardware_cache": {h: {m: dict(totals[h, m]) for m in MODELS} for h in GPUS},
        "across_hardware": {m: dict(totals["cross", m]) for m in MODELS},
    }
    return grouped, [
        dict(model=m, prefix=p, concurrency=c, **counts)
        for (m, p, c), counts in sorted(strata.items())
    ]


def audit(root, private):
    public_review, ratios = review(root)
    base = root / "artifacts/factorial-serving-v1"
    freeze = json.loads((root / "protocols/factorial-serving-v1-freeze.json").read_text())
    summary = json.loads((base / "summary.json").read_text())
    check(
        {h["hardware"]: h["archive_sha256"] for h in summary["hardware"]} == PINS,
        "Archive SHA-256 references",
    )
    public = {
        (
            r["hardware"],
            int(r["repeat"]),
            r["model"],
            r["prefix"],
            int(r["cache"]),
            int(r["concurrency"]),
        ): r
        for r in read_csv(base / "cells.csv")
    }
    hashes = {}
    stages = []
    for gpu in GPUS:
        stages.extend(verify_slot(gpu, private, freeze, public, hashes))
    comparisons, strata = paired_hashes(hashes)
    check(
        comparisons == json.loads((base / "comparisons.json").read_text()),
        "Published hash counts differ",
    )
    check(len(stages) == 256, "Incomplete stage matrix")
    for r in stages:
        check(r["length_total"] == r["request_success_total"] == 64, "Length/completion counters")
        check(
            r["generation_tokens_total"] == r["completion_tokens"] == 8192, "Generated token counter"
        )
        check(r["prompt_tokens_total"] == r["prompt_tokens"], "Prompt token counter")
        check(
            0
            <= r["prefix_cache_hits_total"]
            <= r["prefix_cache_queries_total"]
            == r["prompt_tokens"] * r["cache"],
            "Query/hit counters out of bounds",
        )
        check(
            r["request_clock_max_abs_ms"] < 10 and r["stage_clock_abs_ms"] < 10,
            "Wall clock versus monotonic timestamps",
        )
        check(r["peak_clients"] == r["concurrency"], "Configured concurrency not reached")
    report = dict(
        public_checks=public_review,
        archive_sha256=PINS,
        measured_requests=256 * 64,
        disjoint_warmup_requests=256 * 4,
        completion_tokens=sum(r["completion_tokens"] for r in stages),
        measured_prompt_tokens=sum(r["prompt_tokens"] for r in stages),
        hardware={},
        prefix_conditions={},
        matched_output_text_digests=comparisons,
        max_clock_difference_ms={
            k: max(row[k] for row in stages)
            for k in ("request_clock_max_abs_ms", "stage_clock_abs_ms")
        },
        stages_start_order_differs_from_workload=sum(int(r["start_order_changed"]) for r in stages),
        max_stage_clock_relative_error_pct=max(
            100 * r["stage_clock_abs_ms"] / 1000 / r["elapsed_s"] for r in stages
        ),
        preemptions=sum(r["num_preemptions_total"] for r in stages),
    )
    for gpu in GPUS:
        observed = [r for r in stages if r["hardware"] == gpu]
        recorded = [r for r in observed if r["active_samples"]]
        report["hardware"][gpu] = dict(
            stage_count=len(observed),
            stages_with_active_samples=len(recorded),
            stage_samples=sum(r["within_stage_samples"] for r in observed),
            active_samples=sum(r["active_samples"] for r in observed),
            smallest_active_count=min(r["active_samples"] for r in observed),
            largest_active_count=max(r["active_samples"] for r in observed),
            sampled_peak_memory_mib=max(
                (r["active_memory_peak_mib"] for r in recorded), default=None
            ),
            weighted_active_utilization_pct=(
                sum(r["active_util_mean_pct"] * r["active_samples"] for r in recorded)
                / sum(r["active_samples"] for r in recorded)
            )
            if recorded
            else None,
        )
    for kind in PREFIXES:
        observed = [r for r in stages if r["prefix"] == kind and r["cache"] == 1]

        def part(records):
            hits = sum(r["prefix_cache_hits_total"] for r in records)
            queries = sum(r["prefix_cache_queries_total"] for r in records)
            return dict(
                query_tokens=queries,
                hit_tokens=hits,
                token_hit_fraction=hits / queries,
                mean_prompt_tokens=queries / (64 * len(records)),
            )

        report["prefix_conditions"][kind] = dict(
            overall=part(observed),
            by_concurrency={
                str(c): part([r for r in observed if r["concurrency"] == c]) for c in LOADS
            },
        )
    return report, stages, strata, ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists(), "Output must be a new directory")
    report, stages, strata, ratios = audit(args.repo, args.private)
    args.output.mkdir(parents=True)
    for filename, data in [
        ("stages.csv", stages),
        ("paired-hash-counts.csv", strata),
        ("paired-ratios.csv", ratios),
    ]:
        with (args.output / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        "Validated 256 stages, 16,384 measured requests, 1,024 warmups, and all published hash-count totals."
    )


if __name__ == "__main__":
    main()
