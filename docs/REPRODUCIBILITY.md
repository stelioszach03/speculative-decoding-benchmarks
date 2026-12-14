# Reproduction guide

## Audit the public evidence

Use Python 3.11 or 3.12 from the repository root. All commands in this section run on CPU. No pod is created.

```sh
python3 scripts/verify_release.py
python3 scripts/plot_pairs.py --check
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s experiments/eagle3 -v
python3 -m unittest discover -s experiments/transformers -v
python3 -m unittest discover -s artifacts/factorial-serving-v1/audit -v
```

The main verifier checks stored inputs and output hashes, the paired schedule, both primary analyses, an independent calculation from integer nanoseconds, the untimed score audit, pre-trim counter arithmetic, historical tables and paper fragments. The optional tiny-model tests need PyTorch and Transformers. The private-archive test requires the two original serving archives. The public clone intentionally leaves those archives and reversible token bundles out.

## Trace a claim

| Question | Evidence | Recalculation |
|---|---|---|
| Does each pair have the same input and output budget? | [Transformers rows](../artifacts/paired-decoding-v2/transformers/rows.jsonl) and [vLLM measurements](../artifacts/paired-decoding-v2/vllm/measurements.jsonl) | [Two independent readers](../scripts/crosscheck_followup.py) plus the stack-specific analyzers |
| Where did greedy outputs diverge? | [Untimed diagnostic](../artifacts/paired-decoding-v2/transformers-analysis/diagnostics.json) | [Method and assumptions](../experiments/transformers/DIAGNOSTICS.md) |
| Why do the speculative counters differ from emitted length? | [vLLM accounting](../experiments/eagle3/TELEMETRY.md) | [Release checks](../scripts/verify_release.py) |
| Can the original 1.387× be recovered? | [Paired historical observations](../artifacts/colab-archive/recovered/study2_pairs.csv) | [Notebook and saved-run audit](../artifacts/colab-archive/README.md) |
| Does rejection sampling preserve a finite target law? | [Rational oracle](../inference_lab/speculation.py) | [Finite tests](../tests/test_speculation.py) |

## Repeat inference on new hardware

Read the [design](../protocols/confirmatory-v2.md) first. Use separate environments and fresh output directories. Record the resolved device, driver, package versions and program hashes. Do not replace failed runs or existing results. Budget GPU time independently. No deployment credentials belong in the repository.

1. Follow the [external draft procedure](../experiments/transformers/STUDY1.md). The assistant projection is padded, the target is unchanged and both paths suppress the same unused IDs. Retain the original completed run for the optional untimed investigation.
2. Follow the [EAGLE-3 procedure](../experiments/eagle3/METHODS.md). Recreate the input bundle from pinned public sources with the specified tokenizer. Verify every file before launching. The complete design requires four pairs of 24 inputs and eight independent engine processes.
3. Compare [software and GPU inventories](../artifacts/paired-decoding-v2/environment/). These are observations from a particular machine. Other kernels, drivers or package builds can change both time and output sequences. Identical benchmark numbers are not a prerequisite for a valid new experiment.
4. Preserve the original observations. Report every mismatch, the number of complete matched pairs and any differences in hardware or configuration.

For the paper, see the [LaTeX build instructions](../paper/README.md). For the separate streaming client, see [Serving benchmark](SERVING_BENCHMARK.md).
