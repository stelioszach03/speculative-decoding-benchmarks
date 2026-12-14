"""Post-hoc decision audit. No timings or generated token IDs are exported."""

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import analyze_study1 as analysis
import study1 as frozen
from prepare_study1 import VOCAB, check, encoded, file_sha, token_sha

SOURCE = "a306768d7726f2a7964779851757376c289312c4ccf250fa5d60d6759aadb3aa"
ORIGINAL_GENERATE = frozen.generate_one
ORIGINAL_PAIR = frozen.pair
ORIGINAL_SCHEDULE = frozen.schedule


def observed_generation(
    target, draft, tokens, *, gpu=True, vocab=VOCAB, length=frozen.LENGTH
):
    """Copy the result of the frozen mask unchanged. Keep the final visit to each position.

    At a rejected candidate prefix, subsequent speculative logits are tentative.
    Their entries are replaced when the verifier returns to these positions.
    """
    import torch

    owner = None
    decisions = {}
    hooks = Counter()
    widths = []
    original_mask = frozen.SuppressPadding.__call__
    prompt_len = tokens.shape[1]

    def owner_hook(module, args, output):
        nonlocal owner
        owner = "target" if module is target else "draft"
        hooks[owner] += 1
        if module is target:
            widths.append(0)

    def observe(self, input_ids, scores):
        result = original_mask(self, input_ids, scores)
        if owner == "target":
            offset = input_ids.shape[1] - prompt_len
            widths[-1] += 1
            decisions[offset] = (
                input_ids[0].detach().clone(),
                result[0, :vocab].detach().clone(),
            )
        return result

    with ExitStack() as ctx:
        ctx.enter_context(target.register_forward_hook(owner_hook))
        if draft is not None:
            ctx.enter_context(draft.register_forward_hook(owner_hook))
        ctx.enter_context(patch.object(frozen.SuppressPadding, "__call__", observe))
        ids, metrics = ORIGINAL_GENERATE(
            target, draft, tokens, gpu=gpu, vocab=vocab, length=length
        )
    expected = (
        [n + 1 for n, _ in metrics["rounds"]] if draft is not None else [1] * length
    )
    check(
        widths == expected and hooks["target"] == len(expected),
        "Unrecognized target decision sequence",
    )
    check(set(decisions) == set(range(length)), "Missing target decisions")
    complete = torch.cat((tokens[0], tokens.new_tensor(ids)))
    for i, (prefix, _) in decisions.items():
        check(
            torch.equal(prefix, complete[: prompt_len + i]),
            "Decision prefix is not the emitted prefix",
        )
    logits = torch.stack([decisions[i][1] for i in range(length)])
    check(logits.isfinite().all().item(), "Non-finite valid-token score")
    check(
        logits.argmax(-1).tolist() == ids,
        "Observed target argmax differs from the emitted ID",
    )
    return ids, metrics, logits


def score_summary(vector, vanilla, assisted):
    """Rank one is largest. Report the inclusive rank range for ties."""
    check(vector.ndim == 1 and vector.isfinite().all().item(), "Invalid score vector")
    top = vector.topk(2).values
    best = int(vector.argmax().item())
    result = {
        "top_two_margin": float((top[0] - top[1]).item()),
        "vanilla_minus_assisted": float((vector[vanilla] - vector[assisted]).item()),
        "top_tied": bool(top[0] == top[1]),
    }
    for key, chosen in (("vanilla", vanilla), ("assisted", assisted)):
        v = vector[chosen]
        result[key] = dict(
            best_rank=1 + int((vector > v).sum().item()),
            worst_rank=int((vector >= v).sum().item()),
            argmax=best == chosen,
            gap_to_top=float((top[0] - v).item()),
        )
    return result


def compare(target, tokens, runs, *, vocab=VOCAB):
    """Recompute the common prefix once, outside both observed generation calls."""
    import torch

    a, va = runs["vanilla"]
    b, vb = runs["assisted"]
    pos = frozen.parity(a, b)
    if pos is None:
        return None
    check(a[:pos] == b[:pos] and a[pos] != b[pos], "Prefix alignment failure")
    with torch.inference_mode():
        prefix = torch.cat((tokens, tokens.new_tensor([a[:pos]])), dim=1)
        fresh = (
            target(
                input_ids=prefix,
                attention_mask=torch.ones_like(prefix),
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
            .logits[0, -1, :vocab]
            .float()
        )
        v, w = va[pos], vb[pos]
        results = {
            key: score_summary(vec, a[pos], b[pos])
            for key, vec in (
                ("vanilla_observed", v),
                ("assisted_observed", w),
                ("fresh_no_cache", fresh),
            )
        }
        check(
            results["vanilla_observed"]["vanilla"]["argmax"]
            and results["assisted_observed"]["assisted"]["argmax"],
            "Post-mask scores cannot explain the rerun choices",
        )
        results.update(
            position=pos,
            common_prefix_sha256=token_sha(prefix[0].tolist()),
            vanilla_assisted_linf=float((v - w).abs().max().item()),
            vanilla_fresh_linf=float((v - fresh).abs().max().item()),
            assisted_fresh_linf=float((w - fresh).abs().max().item()),
        )
    return results


def inspect_pair(
    target, draft, tokenizer, item, tokens, phase, repeat, order, reference, transient_rows=None
):
    """Same original pair function and calls. Observe only the twelve repeat-one pairs."""
    if phase == "warmup":
        warmup = ORIGINAL_PAIR(target, draft, tokenizer, item, tokens, phase, repeat, order)
        if transient_rows is not None:
            transient_rows.extend(warmup)
        return None
    check(repeat == 1 and order == "AB", "Unexpected diagnostic order")
    observed = {}

    def capture(model, assistant, prefix):
        ids, timing, scores = observed_generation(model, assistant, prefix)
        observed["vanilla" if assistant is None else "assisted"] = (ids, scores)
        return ids, timing

    with patch.object(frozen, "generate_one", capture):
        pair = ORIGINAL_PAIR(
            target, draft, tokenizer, item, tokens, phase, repeat, order
        )
    if transient_rows is not None:
        transient_rows.extend(pair)
    entry = dict(input_sha256=item["input_sha256"], all_decisions_match_argmax=True)
    for row in pair:
        name = row["condition"]
        recorded = [reference[(row["input_sha256"], name, i)] for i in range(1, 5)]
        old = recorded[0]
        entry[name] = dict(
            measured_output_sha256=old["output_sha256"],
            measured_output_sha256_by_repeat=[x["output_sha256"] for x in recorded],
            measured_text_sha256_by_repeat=[x["text_sha256"] for x in recorded],
            token_match_by_repeat=[
                x["output_sha256"] == row["output_sha256"] for x in recorded
            ],
            byte_match_by_repeat=[
                x["text_sha256"] == row["text_sha256"] for x in recorded
            ],
            rerun_output_sha256=row["output_sha256"],
            measured_text_sha256=old["text_sha256"],
            rerun_text_sha256=row["text_sha256"],
            token_hash_match=old["output_sha256"] == row["output_sha256"],
            byte_hash_match=old["text_sha256"] == row["text_sha256"],
        )
        entry["measured_first_mismatch"] = old["first_mismatch"]
    entry["measured_first_mismatch_by_repeat"] = [x["first_mismatch"] for x in recorded]
    entry["rerun_first_mismatch"] = pair[0]["first_mismatch"]
    entry["reproduced_by_repeat"] = [
        all(
            entry[c]["token_match_by_repeat"][i] and entry[c]["byte_match_by_repeat"][i]
            for c in frozen.CONDITIONS
        )
        for i in range(4)
    ]
    for index, reproduced in enumerate(entry["reproduced_by_repeat"]):
        if reproduced:
            check(
                entry["measured_first_mismatch_by_repeat"][index]
                == entry["rerun_first_mismatch"],
                "Hash and position disagree",
            )
    entry["both_trajectories_reproduced"] = entry["reproduced_by_repeat"][0]
    entry["divergence"] = compare(target, tokens, observed)
    return entry


def diagnose(args):
    check(file_sha(frozen.__file__) == SOURCE, "Unexpected frozen runner")
    check(not args.out.exists(), "Use a new diagnostics directory")
    measured = analysis.load(args.evidence)
    reference = {(r["input_sha256"], r["condition"], r["repeat"]): r for r in measured}
    check(len(reference) == 96, "Need all four measured repeats")
    record = json.loads((args.evidence / "manifest.json").read_bytes())
    pairs = []

    def once():
        for entry in ORIGINAL_SCHEDULE():
            if entry[1] <= 1:
                yield entry

    def collect(*params):
        transient = []
        row = inspect_pair(*params, reference=reference, transient_rows=transient)
        if row is not None:
            pairs.append(row)
        # The temporary run has no reportable timings.
        return transient

    # Run the original environment checks, loading, alignment, configuration and
    # warmup unchanged. Only shorten the schedule and observe the first pass.
    with tempfile.TemporaryDirectory() as temp:
        scratch = argparse.Namespace(
            cache=args.cache,
            inputs=args.inputs,
            out=Path(temp) / "transient",
            wall_seconds=900,
        )
        with (
            patch.object(frozen, "schedule", once),
            patch.object(frozen, "pair", collect),
            redirect_stdout(io.StringIO()),
        ):
            frozen.run(scratch)
        current = json.loads((scratch.out / "manifest.json").read_bytes())
        for key in (
            "device",
            "total_memory",
            "driver",
            "compute_capability",
            "python",
            "packages",
            "cuda_version",
            "source_sha256",
            "preparation_sha256",
            "lock_sha256",
            "protocol",
            "assets",
        ):
            check(current[key] == record[key], "Environment mismatch: " + key)
    check(
        len(pairs) == 12 and len({p["input_sha256"] for p in pairs}) == 12,
        "Incomplete diagnostic",
    )
    different = [p["divergence"] for p in pairs if p["divergence"] is not None]
    summary = dict(
        questions=len(pairs),
        reproduced_pairs_by_repeat=[
            sum(p["reproduced_by_repeat"][i] for p in pairs) for i in range(4)
        ],
        reproduced_questions_all_repeats=sum(
            all(p["reproduced_by_repeat"]) for p in pairs
        ),
        measured_divergences=sum(
            p["measured_first_mismatch"] is not None for p in pairs
        ),
        rerun_divergences=len(different),
        both_trajectories_reproduced=sum(
            p["both_trajectories_reproduced"] for p in pairs
        ),
        reproduced_divergences=sum(
            p["both_trajectories_reproduced"] and p["divergence"] is not None
            for p in pairs
        ),
        fresh_argmax_vanilla=sum(
            d["fresh_no_cache"]["vanilla"]["argmax"] for d in different
        ),
        fresh_argmax_assisted=sum(
            d["fresh_no_cache"]["assisted"]["argmax"] for d in different
        ),
        fresh_argmax_neither=sum(
            not (
                d["fresh_no_cache"]["vanilla"]["argmax"]
                or d["fresh_no_cache"]["assisted"]["argmax"]
            )
            for d in different
        ),
        vanilla_tied_top=sum(d["vanilla_observed"]["top_tied"] for d in different),
        assisted_tied_top=sum(d["assisted_observed"]["top_tied"] for d in different),
        fresh_tied_top=sum(d["fresh_no_cache"]["top_tied"] for d in different),
    )
    output = dict(
        schema="qwen2.5-decision-audit-v1",
        post_hoc=True,
        measured_logits_observed=False,
        observed_repeat_order="AB",
        measured_manifest_sha256=file_sha(args.evidence / "manifest.json"),
        diagnostic_sha256=file_sha(__file__),
        runner_sha256=SOURCE,
        measured_rows_sha256=file_sha(args.evidence / "rows.jsonl"),
        summary=summary,
        items=pairs,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "diagnostics.json").write_bytes(encoded(output))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("cache", "inputs", "evidence", "out"):
        parser.add_argument("--" + param, type=Path, required=True)
    parser.add_argument("--execute", action="store_true", required=True)
    diagnose(parser.parse_args())
