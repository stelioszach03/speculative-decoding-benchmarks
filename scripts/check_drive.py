"""Verify the recovered historical Study 2 without model calls or network access.

Public mode recomputes arithmetic from 24 safe paired rows. Private mode
rebuilds those rows from the original exports and checks every prompt,
reference, output and logged score. Private mode alone needs tokenizers.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics

TASKS = ("summarization", "math_reasoning")
ARMS = ("baseline", "n3", "n5")
COUNTS = ("output_tokens", "pred_words", "overlap", "reference_em")
FLAGS = ("token_equal", "text_equal", "normalized_equal")
ALIGNMENT = ("matching_positions", "prefix_tokens", *FLAGS)
SOURCES = {
    "summarization": "640c3a2d223f4d6a2369548164098c51d656fc9dcc1659d68f3c5a2456273302",
    "math_reasoning": "30c994252af44141d6fbc97f242168a002ca8317e754d988a25cda64d82a2bb3",
    "tokenizer": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "token_bundle": "9e33c1d05ba2849845143f3bf64beee4d60d7db3ead7a2daedee6acdabc77f79",
    "config": "7b6111efb4503bd7af6b105b952930757a35118be8b009995cc8e2badb36b77c",
    "baseline": "75aad6fc38a36cc39cf190ca8b0e24b9a958453a912c90b597835ad52d530a00",
    "n3": "b89241ddcde7d94631fe4650682080e9c8558312d736eab8b1385d7ca859a645",
    "n5": "45b0d199764e5ec6e4ab7255bb2b6ed4cc821eedd7e38835fdd47d9dd5c1a9df",
}
NOTEBOOK = "Colab_Scale_Study_of_Speculative_Decoding.ipynb"
COLUMNS = ("prompt_id", "category", "reference_words") + tuple(
    f"{arm}_{field}" for arm in ARMS
    for field in ("latency_s", *COUNTS, "f1", *(ALIGNMENT if arm != "baseline" else ()))
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b, label, tol=1e-9):
    require(math.isfinite(float(a)) and abs(float(a)-float(b)) <= tol, "Mismatch in " + label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def words(text):
    # This is the subprocess normalization, which keeps English articles.
    return re.sub("[^a-z0-9 ]", " ", text.lower().strip()).split()


def f1(shared, pred, ref):
    require(0 <= shared <= min(pred, ref), "Invalid overlap")
    return 2 * shared / (pred + ref) if pred + ref else 1.


def agreement(base, test):
    n = min(len(base), len(test))
    prefix = next((i for i in range(n) if base[i] != test[i]), n)
    return sum(base[i] == test[i] for i in range(n)), prefix


def fields(i, source, rows):
    """Strict allowlist. Reject any unexpected category or nonnumeric output."""
    category = TASKS[i // 12]
    require(source["category"] == category, "Unexpected category")
    gold = words(source["reference"])
    item = dict(prompt_id=i + 1, category=category, reference_words=len(gold))
    base = rows["baseline"]
    for arm in ARMS:
        data = rows[arm]
        require(data["idx"] == i and all(data[key] == source[key] for key in ("category", "prompt", "reference")),
                "Mismatched prompt, order, task or reference")
        ids, elapsed = data["token_ids"], data["latency_s"]
        require(type(elapsed) is float and elapsed > 0 and math.isfinite(elapsed), "Bad timing")
        require(data["new_tokens"] == len(ids) == 128, "Unexpected generation length")
        near(data["tps"], len(ids) / elapsed, "per-item throughput", 1e-8)
        tokens = words(data["text"])
        common = sum((Counter(tokens) & Counter(gold)).values())
        values = dict(latency_s=elapsed, output_tokens=len(ids), pred_words=len(tokens), overlap=common,
                      reference_em=int(tokens == gold), f1=f1(common, len(tokens), len(gold)))
        if arm != "baseline":
            same, prefix = agreement(base["token_ids"], ids)
            values.update(matching_positions=same, prefix_tokens=prefix,
                          token_equal=int(base["token_ids"] == ids), text_equal=int(base["text"] == data["text"]),
                          normalized_equal=int(words(base["text"]) == tokens))
        item.update({arm + "_" + key: value for key, value in values.items()})
    require(tuple(item) == COLUMNS, "Unexpected output fields")
    return item


def private_rows(raw, data, tokenizer, bundle, archive):
    """Read only the named private and public files. No execution of saved code."""
    from tokenizers import Tokenizer
    config_file = raw / "phase3_config.json"
    config = json.loads(config_file.read_bytes())
    require(sha(config_file.read_bytes()) == SOURCES["config"] and config["seed"] == 42, "Wrong saved seed or settings")
    cells = json.loads((archive / NOTEBOOK).read_bytes())["cells"]
    code = ast.parse("".join(cells[18]["source"]))
    runners = [x.value.value for x in code.body if isinstance(x, ast.Assign) and isinstance(x.targets[0],ast.Name)
               and x.targets[0].id == "runner_code"]
    require(runners == [(raw/"phase3_vllm_runner.py").read_text(encoding="utf8")], "Different runner")
    require(sha(tokenizer.read_bytes()) == SOURCES["tokenizer"], "Wrong Qwen tokenizer")
    require(sha(bundle.read_bytes()) == SOURCES["token_bundle"], "Unexpected frozen token inputs")
    tok = Tokenizer.from_file(str(tokenizer))
    vocab_size = tok.get_vocab_size()
    public = []
    for task in TASKS:
        file = data / (task + ".jsonl")
        require(sha(file.read_bytes()) == SOURCES[task], "Wrong public dataset version")
        public.extend(read_lines(file)[:12])
    frozen = [r for r in json.loads(bundle.read_bytes())["records"] if not r["warmup"]]
    inputs = read_lines(raw / "phase3_inputs.jsonl")
    runs = {}
    for name in ARMS:
        f = raw / ("phase3_baseline_outputs.jsonl" if name == "baseline" else "phase3_outputs_eagle3_" + name + ".jsonl")
        require(sha(f.read_bytes()) == SOURCES[name], "Changed output log")
        runs[name] = read_lines(f)
    require(all(len(group) == 24 for group in (public, frozen, inputs, *runs.values())), "Incomplete grid")
    rows = []
    for i, source in enumerate(inputs):
        reference = public[i]["reference"]
        require(reference and source["reference"] == str(reference[0]) and source["reference"], "Reference mismatch")
        prompt = str(public[i]["turns"][0])[:6500]
        require(prompt == source["prompt"] and len(prompt) == source["prompt_len_chars"], "Prompt mismatch")
        reduced = frozen[i]
        require(reduced["category"] == source["category"] and sha(prompt.encode()) == reduced["prompt_sha256"],
                "Prompt identity changed")
        ids = tok.encode(prompt, add_special_tokens=True).ids
        require(ids == reduced["token_ids"] and sha(json.dumps(ids, separators=(",", ":")).encode()) == reduced["token_sha256"],
                "Public tokenization differs from the pinned reconstruction")
        arms = {k: runs[k][i] for k in ARMS}
        for candidate in arms.values():
            emitted = candidate["token_ids"]
            require(all(type(x) is int and 0 <= x < vocab_size for x in emitted), "Invalid generated IDs")
            require(tok.decode(emitted, skip_special_tokens=False) == candidate["text"], "Output decoding mismatch")
        rows.append(fields(i, source, arms))
    return rows


def stable_csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def parse_pairs(file):
    with file.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames) == COLUMNS, "Unexpected release columns")
        rows = []
        for item in reader:
            require(set(item) == set(COLUMNS), "Malformed paired record")
            rows.append({k: (v if k == "category" else float(v) if k.endswith(("_latency_s", "_f1")) else int(v))
                         for k, v in item.items()})
    return rows


def validate(rows):
    require(len(rows) == 24, "Expected 24 paired rows")
    for i, row in enumerate(rows):
        require(tuple(row) == COLUMNS, "Unexpected release schema")
        require(row["prompt_id"] == i + 1 and row["category"] == TASKS[i//12], "Duplicated or missing observations")
        for arm in ARMS:
            r = {k[len(arm)+1:]: v for k, v in row.items() if k.startswith(arm+"_")}
            require(r["output_tokens"] == 128 and math.isfinite(r["latency_s"]) and r["latency_s"] > 0, "Invalid timings")
            near(r["f1"], f1(r["overlap"],r["pred_words"],row["reference_words"]), "reference F1", 1e-14)
            require(r["reference_em"] in (0,1) and (not r["reference_em"] or r["f1"] == 1), "Invalid reference match")
            if arm != "baseline":
                require(all(r[k] in (0,1) for k in FLAGS), "Invalid equality flags")
                require(0 <= r["prefix_tokens"] <= r["matching_positions"] <= 128, "Bad prefix or position count")
                require((r["prefix_tokens"] == 128) == (r["matching_positions"] == 128) == bool(r["token_equal"]),
                        "Full token agreement inconsistent")
                require(r["token_equal"] <= r["text_equal"] <= r["normalized_equal"], "Impossible match hierarchy")


def metrics(rows, arm):
    def col(field):
        return [r[arm+"_"+field] for r in rows]

    latencies = col("latency_s")
    tokens = col("output_tokens")
    base = math.fsum(r["baseline_latency_s"] for r in rows)
    total = math.fsum(latencies)
    n = len(rows)
    record = dict(n=n, mean_latency_s=total/n, p50_latency_s=statistics.median(latencies),
                  total_time_s=total, total_tokens=sum(tokens), global_tps=sum(tokens)/total,
                  mean_tps=statistics.mean(x/y for x, y in zip(tokens, latencies)),
                  reference_f1=statistics.mean(col("f1")), reference_em=statistics.mean(col("reference_em")))
    if arm == "baseline":
        return record
    lengths = [min(t, r["baseline_output_tokens"]) for r,t in zip(rows,tokens)]
    positions = col("matching_positions")
    prefixes = col("prefix_tokens")
    record.update(latency_ratio=base/total, latency_reduction_pct=100*(base-total)/base,
                  faster_pairs=sum(r["baseline_latency_s"] > r[arm+"_latency_s"] for r in rows),
                  normalized_em_vs_baseline=sum(col("normalized_equal"))/n,
                  normalized_match_count=sum(col("normalized_equal")), token_match_count=sum(col("token_equal")),
                  raw_text_match_count=sum(col("text_equal")), matching_positions=sum(positions),
                  position_rate=statistics.mean(x/y for x,y in zip(positions,lengths)),
                  mean_common_prefix_tokens=statistics.mean(prefixes),
                  common_prefix_rate=statistics.mean(x/y for x,y in zip(prefixes,lengths)),
                  f1_delta=statistics.mean(r[arm+"_f1"]-r["baseline_f1"] for r in rows))
    return record


def summarize(rows):
    validate(rows)
    result = {}
    for category in ("all", *TASKS):
        subset = [r for r in rows if category == "all" or r["category"] == category]
        result[category] = {name: metrics(subset, name) for name in ARMS}
    return dict(schema="colab-study2-paired-v1", seed=42, pairs_sha256=sha(stable_csv(rows)),
                provenance_sha256=SOURCES, dataset_revision="9cd06abd805756468855258a30f6bf7bc10afafa",
                tokenizer_revision="b968826d9c46dd6066d109eabc6255188de91218", results=result,
                notes=[
                    "Recovered request seed matches the saved notebook source. The engine seed is separate.",
                    "Prompt numbers follow the historical input order. Each candidate is paired to the same baseline.",
                    "Input text matched pinned public records. Prompt tokens were reconstructed with the pinned tokenizer.",
                    "All generated token lists decoded exactly to their saved output strings in the private check.",
                    "Public arithmetic checks reproduce F1 from multiset word counts and positional rates from match counts.",
                    "Raw and normalized equality flags require the restricted originals for direct verification.",
                    "A common prefix ends before the first unequal ID. Positional matches count equal IDs anywhere at aligned indices.",
                    "Neither is an engine acceptance count. F1 measures token overlap with one reference. No semantic equivalence follows.",
                    "Latency reduction equals 100 times one minus candidate total seconds divided by baseline total seconds."
                ])


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def crosscheck(result, archive, raw=None):
    totals = result["results"]["all"]
    notebook = json.loads((archive/"extracted_metrics.json").read_bytes())["summaries"]
    for arm in ARMS:
        ref = (json.loads((raw / "phase3_baseline_summary.json").read_bytes()) if raw else None) if arm == "baseline" else notebook["phase3_eagle3_"+arm]
        if ref:
            for key in ("n","total_tokens","total_time_s","global_tps","mean_tps","mean_latency_s","p50_latency_s"):
                near(ref[key], totals[arm][key], arm + " " + key, 1e-8)
    records = [(archive/"data", .0000005001)]
    if raw:
        records.append((raw, 1e-8))
    for directory, tol in records:
        results = table(directory / ("phase3_results.csv" if directory != raw else "phase3_speculative_results.csv"))
        require([r["config"] for r in results] == ["eagle3_n3","eagle3_n5"], "Incomplete results table")
        for key, row in zip(ARMS[1:],results):
            for printed, computed in (("latency_mean_s","mean_latency_s"), ("global_tps","global_tps"),
                                      ("speedup","latency_ratio"), ("quality_f1_vs_reference","reference_f1"),
                                      ("exact_match_vs_baseline","normalized_em_vs_baseline"),
                                      ("acceptance_rate_proxy","position_rate")):
                near(row[printed], totals[key][computed], "Saved " + printed, tol)
        cats = table(directory/"phase3_latency_by_category.csv")
        require(sorted(r["category"] for r in cats) == sorted(TASKS), "Incomplete category table")
        for row in cats:
            r = result["results"][row["category"]]
            require(row["best_config"] == "eagle3_n3", "Category label mismatch")
            near(row["baseline_latency_s"],r["baseline"]["mean_latency_s"],"Baseline category mean",tol)
            near(row["best_spec_latency_s"],r["n3"]["mean_latency_s"],"Candidate category mean",tol)
            near(row["speedup"],r["n3"]["latency_ratio"],"Category ratio",tol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path(__file__).resolve().parents[1]/"artifacts"/"colab-archive"/"source")
    parser.add_argument("--release",type=Path,required=True,help="Folder for the two public files")
    parser.add_argument("--private",type=Path,help="Original Study 2 exports. Private mode only.")
    parser.add_argument("--dataset",type=Path,help="Directory of the two pinned public JSONL files")
    parser.add_argument("--tokenizer",type=Path,help="Pinned tokenizer.json")
    parser.add_argument("--bundle",type=Path,help="Pinned pretokenized prompt bundle")
    args = parser.parse_args()
    private = all([args.private,args.dataset,args.tokenizer,args.bundle])
    if not private and any([args.private,args.dataset,args.tokenizer,args.bundle]):
        parser.error("Private reconstruction needs --private, --dataset, --tokenizer and --bundle together")
    pairs_file = args.release/"study2_pairs.csv"
    summary_file = args.release/"study2_summary.json"
    rows = (private_rows(args.private,args.dataset,args.tokenizer,args.bundle,args.archive)
            if private else parse_pairs(pairs_file))
    result = summarize(rows)
    crosscheck(result, args.archive, args.private)
    if private:
        args.release.mkdir(parents=True,exist_ok=True)
        pairs_file.write_bytes(stable_csv(rows))
        summary_file.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    else:
        require(sha(pairs_file.read_bytes()) == result["pairs_sha256"], "Paired file bytes differ")
        require(json.loads(summary_file.read_bytes()) == result, "Aggregate report mismatch")
    print("PASS: 24 paired prompts, 72 generations, all three arms and both categories.")
    print("Checked protected originals and rebuilt aggregate inputs." if private else
          "Public verification only. Equality flags and overlap counts come from the protected originals.")


if __name__ == "__main__":
    main()
