"""Audit two archived Colab experiments with the Python standard library.

This reads saved outputs, never executes notebook code, and needs no network.
Default is read-only. --write DIR exports aggregates, --verify DIR checks them.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "colab-archive" / "source"
NOTEBOOK = "Colab_Scale_Study_of_Speculative_Decoding.ipynb"
CSVS = ("phase2_results.csv", "phase3_results.csv", "phase3_latency_by_category.csv")
DRAFTS = ("close_match_b8", "close_match_b16", "mismatch_b16")
PASSES = ("short", "long", "qa")
EAGLE = ("eagle3_n3", "eagle3_n5")
CATS = ("math_reasoning", "summarization")
HALF = 0.0000005
EPS = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(not isinstance(value, bool), "Unexpected Boolean")
    x = float(value)
    require(math.isfinite(x), "Nonfinite value")
    return x


def near(a, b, name, tolerance=EPS):
    require(abs(number(a) - number(b)) <= tolerance, f"{name}: {a} differs from {b}")


def rate(x):
    x = number(x)
    require(0 <= x <= 1, "Rate outside [0,1]")
    return x


def successes(x, n):
    k = round(rate(x) * n)
    near(x, k / n, "Impossible rounded binary fraction", HALF + EPS)
    return k


def interval(x, half=HALF):
    return (x - half, x + half)


def intersect(*intervals):
    lower = max(r[0] for r in intervals)
    upper = min(r[1] for r in intervals)
    require(lower <= upper + EPS, "Incompatible rounded measurements")
    return lower, upper


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def keyed(rows, key, expected):
    indexed = {r[key]: r for r in rows}
    require(len(rows) == len(indexed) and set(indexed) == set(expected),
            f"Missing, duplicate or unexpected {key}")
    return indexed


class Frame(HTMLParser):
    """Parse the one pandas table in a saved Colab HTML output, ignoring UI."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.field = None
        self.row = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.field = []

    def handle_data(self, data):
        if self.field is not None:
            self.field.append(data)

    def handle_endtag(self, tag):
        if tag == "tr":
            self.rows.append(self.row)
        if tag in ("td", "th"):
            self.row.append("".join(self.field).strip())
            self.field = None


def frame(cell):
    outputs = [o["data"] for o in cell["outputs"] if "text/html" in o.get("data", {})]
    require(len(outputs) == 1, "Expected one saved dataframe")
    parser = Frame()
    parser.feed("".join(outputs[0]["text/html"]))
    head, *rows = parser.rows
    require(head[0] == "" and len(set(head)) == len(head), "Malformed dataframe headings")
    require(all(r[0] == str(i) and len(r) == len(head) for i, r in enumerate(rows)), "Invalid table rows")
    html = [dict(zip(head[1:], row[1:])) for row in rows]
    # Cross-check the independent MIME representations of the same rendering.
    plain = "".join(outputs[0]["text/plain"])
    decoded = [{} for _ in rows]
    for block in plain.strip().split("\n\n"):
        heading, *body = block.splitlines()
        fields = heading.rstrip(" \\").split()
        require(len(body) == len(rows), "Missing text rows")
        for i, line in enumerate(body):
            idx, *values = line.split()
            require(len(values) == len(fields) and idx == str(i), "Malformed text row")
            decoded[i].update(zip(fields, values))
    require(decoded == html, "HTML/text dataframe disagreement")
    return html, plain


def stdout(cell):
    return "".join("".join(o["text"]) for o in cell["outputs"] if o.get("name") == "stdout")


def summaries(cells):
    result, samples = {}, []
    for i in (8, 9, 18):
        output = stdout(cells[i])
        last = 0
        for m in re.finditer(r"Summary \[([\w_]+)\]:\s*(\{[^{}]*\})", output):
            label = m.group(1)
            s = json.loads(m.group(2))
            require(label not in result and s["label"] == label, "Duplicate or mislabeled timing")
            n, tokens = s["n"], s["total_tokens"]
            require(n == 24 and tokens == 128 * n, f"Unexpected counts in {label}")
            total, mean = number(s["total_time_s"]), number(s["mean_latency_s"])
            median = number(s["p50_latency_s"])
            require(total > 0 and 0 < median <= total / (n // 2 + 1), "Impossible time")
            near(mean, total / n, label + " mean")
            near(s["global_tps"], tokens / total, label + " throughput")
            # Each request reached the 128-token cap in these 14 summaries.
            require(number(s["mean_tps"]) + EPS >= s["global_tps"], "Mean reciprocal inequality failed")
            section = output[last:m.start()]
            last = m.end()
            require("warmup complete (excluded from metrics)" in section.lower(), "Warmup missing")
            events = re.findall(r"(\d+)/24 \| latency=([\d.]+)s \| new_tokens=(\d+) \| tps=([\d.]+)", section)
            expected = [1, 4, 8, 12, 16, 20, 24] if i == 18 else [1, 5, 10, 15, 20, 24]
            require([int(e[0]) for e in events] == expected, "Unexpected progress sample")
            time_min = tps_min = 0.0
            for idx, seconds, count, tps in events:
                t, v = number(seconds), number(tps)
                require(int(count) == 128 and t > .0005 and v > .005, "Invalid logged request")
                low, high = intersect(interval(t, .0005), (128 / (v + .005), 128 / (v - .005)))
                time_min += low
                tps_min += 128 / high
                samples.append(dict(label=label, position=int(idx), latency_s_printed=t,
                                    new_tokens=int(count), tps_printed=v))
            left = n - len(events)
            require(total > time_min, "Logged subset exceeds suite time")
            require(s["mean_tps"] * n + EPS >= tps_min + 128 * left**2 / (total - time_min),
                    "Request TPS inconsistent with the retained sample")
            result[label] = s
    expected = {f"{d}_{suite}" for d in ("baseline", *DRAFTS) for suite in PASSES}
    require(set(result) == expected | {"phase3_" + m for m in EAGLE}, "Incomplete suite summaries")
    return result, samples


def category_bounds(categories, n3_mean):
    """Exact projection of six-decimal rounding constraints for equal strata.

    Set x = unrounded n3 math mean. Then the other mean is 2*n3_mean - x.
    For each stratum, baseline b must satisfy both its printed interval and
    the printed speedup interval times the speculative stratum mean.
    The extrema of the resulting piecewise linear sums occur at endpoints
    or at slope changes. These are printing bounds, not confidence intervals.
    """
    total = 2 * n3_mean
    constraints = []
    feasible = (0, total)
    knots = []
    for i, key in enumerate(CATS):
        row = categories[key]
        b = interval(number(row["baseline_latency_s"]))
        spec = interval(number(row["best_spec_latency_s"]))
        ratio = interval(number(row["speedup"]))
        require(min(b + spec + ratio) > 0, "Nonpositive category value")
        lo, hi = intersect(spec, (b[0] / ratio[1], b[1] / ratio[0]))
        feasible = intersect(feasible, (total - hi, total - lo) if i else (lo, hi))
        for k in (0, 1):
            t = b[k] / ratio[k]
            knots.append(total - t if i else t)
        constraints.append((b, ratio))
    endpoints = []
    for x in (*feasible, *knots):
        if feasible[0] <= x <= feasible[1]:
            ranges = [intersect(b, (r[0] * t, r[1] * t))
                      for (b, r), t in zip(constraints, (x, total - x))]
            endpoints.extend(sum(q[k] for q in ranges) / 2 for k in (0, 1))
    return min(endpoints), max(endpoints)


def timing(study, suite, model, n, baseline, mean, reported, basis, saved=None):
    s = saved or {}
    return dict(study=study, suite=suite, model=model, n=n, baseline_mean_s=baseline,
                mean_latency_s=mean, median_latency_s=s.get("p50_latency_s"),
                total_time_s=s.get("total_time_s"), total_tokens=s.get("total_tokens"),
                global_tps=s["total_tokens"] / s["total_time_s"] if s else None,
                mean_request_tps=s.get("mean_tps"), printed_ratio=reported,
                ratio_from_means=baseline / mean, latency_change_pct=100 * (mean / baseline - 1),
                seconds_saved_per_request=baseline - mean, basis=basis)


def quality(study, model, f1=None, gold=None, equal=None, agreement=None, base_f1=None):
    delta = f1 - base_f1 if base_f1 is not None else None
    return dict(study=study, model=model, n=24, reference_f1=f1, reference_em=gold,
                baseline_normalized_em=equal,
                baseline_normalized_matches=successes(equal, 24) if equal is not None else None,
                f1_delta_from_printed_baseline=delta,
                f1_delta_rounding_low=delta - .0000505 if delta is not None else None,
                f1_delta_rounding_high=delta + .0000505 if delta is not None else None,
                agreement_definition=("greedy_draft_replay" if study == 1 else "position_match")
                if agreement is not None else None,
                agreement_n=(12 if study == 1 else 24) if agreement is not None else None,
                agreement=agreement)


def verify_csv(root, name, rendered, key):
    with (root / "data" / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = keyed(list(reader), key, rendered)
        required = set(rendered[next(iter(rendered))])
        if name == CSVS[0]:
            required -= {"draft_model_id", "do_sample", "temperature", "tps_short", "tps_long", "qa_em_vs_baseline"}
        require(len(reader.fieldnames) == len(required) and set(reader.fieldnames) == required,
                f"Unexpected columns in {name}")
    for config, row in rows.items():
        for field, value in row.items():
            require(value == rendered[config][field], f"{name}: {config}/{field} differs from notebook")


def audit(root):
    paths = [NOTEBOOK, "extracted_metrics.json"] + ["data/" + f for f in CSVS]
    hashes = {p: digest((root / p).read_bytes()) for p in paths}
    cells = json.loads((root / NOTEBOOK).read_text(encoding="utf-8"))["cells"]
    sources = {i: "".join(c["source"]) for i, c in enumerate(cells)}
    require("SEED = 42" in sources[4] and '"seed": int(SEED)' in sources[18] and
            "seed=seed," in sources[18], "Seed source changed")
    require('"qa_prompt": long_prompt' in sources[7] and "max_chars=1400" in sources[7],
            "Study 1 prompt construction changed")
    require("Prepared prompts: 24" in stdout(cells[7]), "Unexpected Study 1 count")
    require("Prepared phase3 prompts: 24" in stdout(cells[16]), "Unexpected Study 2 count")
    counts = {k: int(v) for k, v in re.findall(r"^(math_reasoning|summarization)\s+(\d+)\s*$",
                                                stdout(cells[16]), re.M)}
    require(counts == {k: 12 for k in CATS}, "The equal category weighting requires 12 + 12 prompts")
    settings = [json.JSONDecoder().raw_decode(o[o.index("{"):])[0] for o in
                (stdout(cells[4]), stdout(cells[16]))]
    settings[0].pop("results_dir", None)
    require([q["max_new_tokens"] for q in settings] == [128, 128] and
            settings[0]["acceptance_eval_size"] == 12 and settings[0]["dataset_size"] == 24 and
            settings[0]["block_sizes"] == [8, 16] and settings[1]["num_speculative_tokens_grid"] == [3, 5],
            "Saved setup mismatch")
    saved, samples = summaries(cells)
    extract = json.loads((root / paths[1]).read_text(encoding="utf-8"))
    require(extract["summaries"] == saved, "Extracted summaries differ from saved stdout")
    frames = {i: frame(cells[i]) for i in (9, 10, 18, 19)}
    require(frames[18][1] == extract["phase3_table"] and frames[19][1] == extract["phase3_latency_table"],
            "Extracted tables differ from notebook")
    d = keyed(frames[9][0], "config", DRAFTS)
    replay = keyed(frames[10][0], "config", ("baseline", *DRAFTS))
    e = keyed(frames[18][0], "config", EAGLE)
    c = keyed(frames[19][0], "category", CATS)
    for name, table, key in zip(CSVS, (d, e, c), ("config", "config", "category")):
        verify_csv(root, name, table, key)
    f1 = re.search(r"Baseline QA F1: (\d+\.\d{4})\b", stdout(cells[8]))[1]
    em = re.search(r"Baseline QA Exact Match: (\d+\.\d{4})\b", stdout(cells[8]))[1]
    require(f1 == extract["baseline_f1"] and em == extract["baseline_em"], "QA baseline mismatch")
    require(successes(em, 24) == 0, "QA baseline reference matches changed")
    times, scores, figures = [], [quality(1, "baseline", rate(f1), rate(em))], []

    def point(plot, model, x_name, x, y_name, y):
        figures.append(dict(plot=plot, model=model, x_metric=x_name, x=number(x), y_metric=y_name, y=number(y)))

    for model in ("baseline", *DRAFTS):
        row = d.get(model)
        for suite in PASSES:
            summ = saved[f"{model}_{suite}"]
            base = saved["baseline_" + suite]
            ratio = base["total_time_s"] / summ["total_time_s"]
            reported = number(row["speedup_" + suite]) if row else 1.0
            near(reported, ratio, model + "/" + suite + " ratio", HALF + EPS)
            if suite != "qa":
                near(replay[model][f"latency_{suite}_s"], summ["mean_latency_s"], "Pass latency", HALF + EPS)
                near(replay[model]["speedup_" + suite], ratio, "Pass ratio", HALF + EPS)
                if row:
                    near(row[f"latency_{suite}_s"], summ["mean_latency_s"], "Mean latency", HALF + EPS)
                    near(row[f"tps_{suite}"], summ["mean_tps"], "Mean request rate", HALF + EPS)
            times.append(timing(1, suite, model, summ["n"], base["mean_latency_s"], summ["mean_latency_s"],
                                reported, "saved_suite_summaries", summ))
        if row:
            block = int(row["block_size"])
            require(model == row["draft_key"] + "_b" + str(block) and row["do_sample"] == "False"
                    and row["draft_model_id"] == settings[0]["draft_models"][row["draft_key"]],
                    "Draft configuration mismatch")
            require(successes(row["qa_em"], 24) == 0, "Reference EM mismatch")
            scores.append(quality(1, model, rate(row["qa_f1"]), rate(row["qa_em"]),
                                  rate(row["qa_em_vs_baseline"]), rate(row["acceptance_rate"]), rate(f1)))
            point("study1_scatter", model, "qa_f1", row["qa_f1"], "qa_ratio", row["speedup_qa"])
            if row["draft_key"] == "close_match":
                point("study1_block_latency", model, "block", block, "qa_ratio", row["speedup_qa"])
                point("study1_block_proxy", model, "block", block, "replay_agreement", row["acceptance_rate"])
    base = sum(counts[k] * number(c[k]["baseline_latency_s"]) for k in CATS) / sum(counts.values())
    bounds = category_bounds(c, saved["phase3_eagle3_n3"]["mean_latency_s"])
    times.append(timing(2, "all", "baseline", 24, base, base, None, "weighted_rounded_category_means"))
    scores.append(quality(2, "baseline"))
    for model in EAGLE:
        row, summ = e[model], saved["phase3_" + model]
        budget = int(row["num_speculative_tokens"])
        require(row["method"] == "eagle3" and model == f"eagle3_n{budget}", "EAGLE fallback or label mismatch")
        near(row["latency_mean_s"], summ["total_time_s"] / 24, "Study 2 mean", HALF + EPS)
        near(row["global_tps"], summ["total_tokens"] / summ["total_time_s"], "Study 2 global rate", HALF + EPS)
        ratio = number(row["speedup"])
        bounds = intersect(bounds, tuple(x * summ["mean_latency_s"] for x in interval(ratio)))
        times.append(timing(2, "all", model, 24, base, summ["mean_latency_s"], ratio,
                            "rounded_baseline_and_saved_candidate", summ))
        scores.append(quality(2, model, rate(row["quality_f1_vs_reference"]), None,
                              rate(row["exact_match_vs_baseline"]), rate(row["acceptance_rate_proxy"])))
        point("study2_scatter", model, "reference_f1", row["quality_f1_vs_reference"], "ratio", ratio)
        point("study2_budget", model, "tokens", budget, "ratio", ratio)
    best = max(EAGLE, key=lambda k: number(e[k]["speedup"]))
    for cat in CATS:
        row = c[cat]
        require(row["best_config"] == best == EAGLE[0], "Category winner mismatch")
        times.append(timing(2, cat, best, counts[cat], number(row["baseline_latency_s"]),
                            number(row["best_spec_latency_s"]), number(row["speedup"]),
                            "rounded_category_means"))
    images = [dict(cell=i, output=j, png_sha256=digest(base64.b64decode("".join(o["data"]["image/png"]))))
              for i in (10, 19) for j, o in enumerate(cells[i]["outputs"]) if "image/png" in o.get("data", {})]
    require(len(images) == 4, "Missing notebook plots")
    result = dict(
        schema="colab-recorded-audit-v1", input_sha256=hashes, saved_plot_hashes=images,
        notebook_cells_zero_based={"runtime": 2, "study1_settings": 4, "study1_baseline": 8,
                                   "study1_candidates": 9, "study1_latency_frame": 10, "study2_settings": 16,
                                   "study2_candidates": 18, "study2_categories": 19},
        execution_counts=[c.get("execution_count") for c in cells],
        settings=settings, configured_seed=42, study2_category_sizes=counts,
        audit_scope={"saved_timing_summaries": len(saved), "progress_samples": len(samples),
                     "study1_measured_calls": 12 * 24, "study2_measured_calls": 3 * 24,
                     "embedded_figures": len(images), "verified_csv_fields": sum(
                         len(r) for name in CSVS for r in csv.DictReader(io.StringIO(
                             (root/"data"/name).read_text(encoding="utf-8"))))},
        reconstruction={"study2_baseline_mean_s": base, "study2_baseline_total_s": 24 * base,
                        "baseline_mean_feasible_interval_s": bounds,
                        "interval_definition": "Compatible rounding of category latencies and all speed ratios at six decimals. This is a precision check only."},
        formulas={
            "mean_latency_s": "total_time_s / n",
            "global_tps": "total_tokens / total_time_s",
            "mean_request_tps": "mean of individual tokens / seconds, read from notebook",
            "ratio_from_means": "baseline_mean_s / mean_latency_s, equivalent to the ratio of totals when counts match",
            "latency_change_pct": "100 * (mean_latency_s / baseline_mean_s - 1), negative means faster",
            "seconds_saved_per_request": "baseline_mean_s - mean_latency_s",
            "study2_baseline": "sum(category_count * printed baseline mean) / sum(category_count)",
            "f1_delta_rounding": "reported candidate minus printed baseline, plus or minus 0.0000505",
            "reference_f1": "Mean normalized multiset token overlap F1. Study 1 takes the best gold span. Study 2 uses the first supplied reference or an empty string.",
            "baseline_normalized_matches": "unique integer compatible with the displayed normalized match fraction times n",
            "greedy_draft_replay": "mean over the first 12 QA items of matching draft block prefixes / proposed tokens in separate replay",
            "position_match": "mean per item of equal token IDs at aligned positions up to the shorter length"},
        limits=[
            "Original Colab artifacts only. No GPU run and no fresh inference.",
            "Study 1 long and QA time the same prompt strings in separate passes.",
            "The Study 2 baseline summary is absent. Its token total, throughput, median and F1 are unknown.",
            "Reported medians, mean request rates, F1 and agreement proxies lack complete underlying rows.",
            "Logged examples are deterministic progress prints with rounded values, not random samples.",
            "No actual draft acceptance, population uncertainty, output equivalence or isolated backend effect is established."],
        timings=times, quality=scores, plot_points=figures)
    return result, samples


def render(root):
    result, samples = audit(root)
    files = {"colab_audit.json": json.dumps(result, indent=2, allow_nan=False, ensure_ascii=True) + "\n"}
    for name, rows in (("timings", result["timings"]), ("quality", result["quality"]),
                       ("figure_points", result["plot_points"]), ("logged_examples", samples)):
        handle = io.StringIO()
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[f"colab_{name}.csv"] = handle.getvalue()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    files = render(args.root)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        for name, contents in files.items():
            (args.write / name).write_bytes(contents.encode())
    if args.verify:
        for name, contents in files.items():
            require((args.verify / name).read_bytes() == contents.encode(), f"Derived file differs: {name}")
    a = json.loads(files["colab_audit.json"])
    q = a["audit_scope"]
    print(f"PASS: {q['saved_timing_summaries']} timing summaries, {q['progress_samples']} progress rows, "
          f"{q['verified_csv_fields']} CSV fields and {q['embedded_figures']} saved plots.")
    print("Study 2 baseline reconstructed from rounded category means. No inference or independent replication.")


if __name__ == "__main__":
    main()
