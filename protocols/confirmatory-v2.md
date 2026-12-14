# Paired GPU follow-up | frozen design

Prepared on 13 December 2026 (New York). This is a prospective within-machine check motivated by an already observed historical result. It cannot replicate the original runtime exactly. Retain failed attempts and record setup deviations before inspecting timing summaries. The original Colab notebook, serving pilot and prefix-cache study remain separate.

## Quantities

Analyze each stack separately. Let A be the unassisted target and B the assisted target. The primary statistic is the sum of timed A latencies divided by the sum of timed B latencies on the complete paired grid. Report the percent change in latency as 100 × (1 − 1/ratio), with a negative reduction denoting a slowdown. The co-primary diagnostic counts exact equality of generated token IDs using digests on the same target tokenizer. No semantic quality or distributional-equivalence claim is planned. Report a mismatch even if it hurts the apparent result.

Use one A100-SXM4-80GB if available, CUDA 12.8, PyTorch 2.8, BF16, one request at a time. Initialize seed 42. Alternate A/B order as AB, BA, BA, AB per matched repeat. Use the same prompt order for both arms of a pair. Exclude model initialization and disjoint warmups. Require fresh run directories and fixed generated lengths. Do not pool different stacks. Report per-repeat ratios and a paired prompt-resampling sensitivity analysis that keeps a prompt's repeated measurements together. Use the first two vanilla repeats as a run-order diagnostic. Time sequential wall-clock generation with synchronization at the GPU boundaries or a blocking call that returns the token IDs. Preserve all eligible rows. No timing-based exclusions.

## Workloads

- Transformers 4.57.6. Qwen2.5-7B-Instruct with and without the Qwen2.5-0.5B-Instruct assistant. First twelve distinct long input strings from the first 24 SQuAD validation records, one shared passage. A separate warmup item. Fixed 64 new tokens, greedy. Configure the assistant itself for up to eight proposals, constant schedule and a 0.4 confidence threshold. Verify token IDs. Reconcile unused output padding on the assistant only if necessary, never resize the target. Apply the same invalid-ID exclusion to both arms. The pretokenized input SHA-256 is 6bf2d8c117fb39a1f7e492f613d203fa3f44dc728d13ad08f13de2e5f98e88d7.
- vLLM 0.11.0. Qwen3-8B with and without the Red Hat EAGLE-3 speculator, three proposals. Use a new process per engine run, eager execution, prefix caching disabled, greedy decoding, fixed 128 new tokens, no text decoding. Use 12 math and 12 summarization prompts from the pinned Red Hat dataset in the notebook's raw format. Warmups use separate records. The pretokenized input SHA-256 is 9e33c1d05ba2849845143f3bf64beee4d60d7db3ead7a2daedee6acdabc77f79.

## Completion and interpretation

This design implies 96 and 192 timed generations respectively. Incomplete grids do not produce headline estimates. If provisioning, compatibility, time or budget prevents completion, report the missing run as such. No result-dependent retries, model substitution or switching to a shorter workload. A revised implementation may fix a startup error before measurement, with the reason recorded. Keep raw prompt text, reversible input token sequences, credentials, host details and generated text out of public artifacts. The authority for each implementation is its versioned executable and input digest.
