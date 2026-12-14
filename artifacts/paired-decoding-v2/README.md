# Paired decoding measurements

The [protocol](../../protocols/confirmatory-v2.md) and both input digests were [committed before allocation](https://github.com/stelioszach03/speculative-decoding-benchmarks/commit/d117fa186bc2d451c0bde403c14b7e2553e17be0). The experiment code and analyses were committed after execution. The two studies ran sequentially on one device. Keep their observations separate.

| Path | Contents |
|---|---|
| [transformers](transformers/) | 96 timed rows and two warmups in one log. Phase labels distinguish them. The manifest pins software, asset and program hashes. |
| [transformers-analysis](transformers-analysis/) | Matched pairs, summary and a separate untimed score diagnostic |
| [vllm](vllm/) | Eight engines, 192 timed rows, 16 warmups, protocol, software and summary |
| [transformers-check.json](transformers-check.json) and [vllm-check.json](vllm-check.json) | Independent arithmetic from integer nanoseconds, including order and prompt sensitivities |
| [environment](environment/) | Package inventories, model-file hashes, two-second device samples and an allocation receipt |

## Reading the counters

Transformers measured the number proposed and the number accepted at each verification update. The log includes terminal rounds without a proposal. vLLM records draft counters before length clipping. [Detailed boundary check](../../experiments/eagle3/TELEMETRY.md). The output digests use different serialization formats for each stack. Compare them within that stack only.

## Integrity and scope

The raw inputs were generated from versioned public data. The release omits raw prompts, generated text and reversible token arrays. Warmup rows do not enter either time comparison. All 144 measured pairs enter the headline ratios. Hashes verify consistency of the stored rows, not the quality of the answers. The package inventories describe environments observed during the run. They are not portable installation locks.

The observed image tag was resolved in the registry before launch. The provider did not independently attest the running digest. The time-based estimate uses the allocation window and hourly quote. The billing endpoint did not grant invoice access. No private pod identifiers are published.

## Post-hoc check

The first untimed diagnostic exited in its warmup when the observation wrapper returned an empty list to a progress printer. The wrapper was corrected to return both original transient rows. The frozen timing runner and all measured records were unchanged. A fresh diagnostic run covered all 12 questions. Its values are separate from benchmark timings. See [the observer method](../../experiments/transformers/DIAGNOSTICS.md).
