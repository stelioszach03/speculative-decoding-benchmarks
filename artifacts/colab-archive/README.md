# Historical Colab measurements

The [notebook audit](audit/colab_audit.json) reads the saved tables and progress logs. Separately recovered Study 2 records supply all 72 timed generations across the three arms. The [public paired CSV](recovered/study2_pairs.csv) contains numeric checks and timings for all 24 prompts. Both audits run offline without model execution.

The check reconciles all 61 original paper CSV fields against four notebook dataframes, each preserved as both HTML and plain text. It also verifies that the extracted JSON agrees with the original stdout, checks 14 complete timing summaries, tests consistency of the 86 printed request samples and records hashes of the four embedded plots. The figure coordinates derive from the displayed tables. Pixel hashes document the original renderings. They cannot establish whether the historical run was conducted correctly.

## Study 1

Each of the four configurations had three timed passes of 24 requests. The long and QA passes used the same prompts. They cannot be counted as independent datasets. The nine assisted ratios range from 0.251255 to 0.356633. For QA, the fastest assisted setting took 11.428739 seconds on average versus 4.052055 seconds for the unassisted target. That is 182.05% more time per request.

All four QA reference exact-match means were zero. The two close-match settings each reproduced 6 of 24 normalized baseline answers. The other draft reproduced 4 of 24. These counts follow uniquely from the reported fractions and sample size. The baseline reference F1 appeared to only four decimal places. Each tabulated difference from the printed baseline therefore carries up to 0.0000505 of printing uncertainty. This is distinct from sampling variability.

The first study's agreement values are from a separate 12-item replay. Only the replay explicitly used the labeled block lengths for constructing proposals. In [Transformers v4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/candidate_generator.py#L115-L124), the generator reads the proposal cap from the assistant's own configuration. The historical code passed the settings to the target. The original timing labels do not demonstrate that two different caps took effect.

## Study 2

The printed category means give an approximate baseline latency of (1.575138 + 1.626783) / 2 = 1.6009605 seconds. The recovered baseline is 1.600960345 seconds, within the rounding bounds of the original tables. The baseline median was 1.594076 seconds. The two speed ratios share the same baseline.

| Setting | Mean latency, s | Global output tokens/s | Ratio | Math ratio | Summary ratio | Reference F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.600960 | 79.952012 | 1.000000 | 1.000000 | 1.000000 | 0.282744 |
| 3 proposals | 1.153923 | 110.925965 | 1.387407 | 1.460399 | 1.323364 | 0.287993 |
| 5 proposals | 1.208656 | 105.902785 | 1.324579 | 1.374741 | 1.279379 | 0.282986 |

Both speculative settings had lower latency than baseline on all 24 prompts. Three proposals beat five on 15 of 24. Total latency fell 27.92% and 24.50% respectively. The three-proposal result combines a 0.02114 increase in summarization F1 with a 0.01064 decrease in math F1. These scores measure word overlap with a single reference. Normalized reference exact matches were zero across all three arms.

No speculative output matched the corresponding baseline by full token sequence, raw text or normalized text. The three-proposal setting matched 262 of 3,072 token positions. Only 154 were part of uninterrupted matching prefixes. The five-proposal counts were 279 and 135. None of these quantities measures draft tokens accepted by an engine. Each arm used stochastic decoding, so output differences alone cannot disprove distribution preservation.

The recovered request configuration specifies seed 42. The [vLLM engine seed](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/config/model.py#L360-L370) of zero is independent of the [sampling parameter](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/sampling_params.py#L137). Notebook execution counters do not establish a clean sequential run.

### How the recovery was checked

The saved runner matched the notebook subprocess byte for byte. All 24 prompts and references matched the pinned [Red Hat dataset](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/tree/9cd06abd805756468855258a30f6bf7bc10afafa). The [Qwen3 tokenizer](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) reproduced the follow-up prompt IDs from the historical strings. Original prompt token IDs were not logged. Each of the 72 stored output token sequences decoded exactly to the corresponding stored text.

The public verifier recomputes latency, rates and F1 from paired numeric fields. The private verifier additionally checks the texts, token IDs, normalization, equality flags and word overlap counts. It keeps the English articles in the Study 2 subprocess normalizer. The public aggregate [summary](recovered/study2_summary.json) identifies files by SHA-256. Prompt text, references, generations and reversible token IDs remain private.

## Calculations and limits

For equal sample counts the ratio of total baseline to total candidate time equals the ratio of mean times. The timing CSV's signed latency change is 100 × (candidate / baseline − 1). A reduction reverses that sign. Throughput is the sum of generated token counts divided by total timed seconds. The unweighted mean of individual request rates is separate.

The checker calculates rounding feasibility for both category ratios and both aggregate ratios together. Each of the printed means and ratios has a six-decimal rounding interval. Fix the sum of the two candidate category means at twice the full-precision three-proposal mean. For each feasible candidate category mean, intersect the printed baseline interval with the product of the candidate mean and the printed ratio interval. The extrema of the resulting piecewise-linear sums occur at endpoints or slope changes. Intersect this result with the baseline ranges implied by both aggregate ratios. The resulting interval describes decimal precision only.

Only Study 2 has a complete set of recovered generations. Study 1 medians, individual-rate means, text scores and agreement are transcribed and consistency-checked where possible. All four plot coordinate sets can be recovered at display precision. The logged request rows were printed at predetermined positions, so they cannot support inference about the full latency distribution. The two studies differ in tasks, target checkpoints, timing boundaries and generation settings. They do not identify the causal effect of switching backends.

## Offline commands

Run from the repository root with Python 3.11 or newer.

~~~sh
python3 scripts/check_recorded_results.py
python3 scripts/check_recorded_results.py --verify artifacts/colab-archive/audit
python3 scripts/check_drive.py --release artifacts/colab-archive/recovered
python3 -m unittest discover -s tests -p test_recorded_results.py -v
python3 -m unittest discover -s tests -p test_check_drive.py -v
~~~
