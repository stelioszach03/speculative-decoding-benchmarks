# How to read the EAGLE-3 counters

The 96 measured speculative requests returned **12,288 tokens**. Every request finished at its 128-token limit. Excluding the eight EAGLE-3 warmups, vLLM recorded 5,064 draft rounds, 15,192 proposed tokens and 7,228 accepted drafts. Every measured call had exactly three proposals per round. The engine-level acceptance fraction is **47.58%** of proposed drafts before final length trimming.

## Why the two totals differ

In vLLM 0.11.0 a [new request starts without draft IDs](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/request.py#L89-L94). Its initial target token is outside the speculative counters. For steps with scheduled draft tokens, the [scheduler records the generated batch length minus one as accepted drafts](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py#L897-L923). The extra token is a [target correction or bonus](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/sample/rejection_sampler.py). The [draft counter](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/spec_decode/metrics.py#L37-L43) increments once per such step. The scheduler then [checks the stop condition token by token and trims excess IDs](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py#L1027-L1042) when the [request length cap](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/utils.py#L43-L50) is reached.

| Accepted drafts plus rounds minus 128 | Measured requests | Inferred excess at the length cap per request |
|---:|---:|---:|
| −1 | 28 | 0 |
| 0 | 44 | 1 |
| +1 | 16 | 2 |
| +2 | 8 | 3 |

Under the single initial target-token accounting above, the last round would supply 100 excess tokens across 68 calls. The identity is **96 + 7,228 + 5,064 − 100 = 12,288**. The final column is inferred from the counters and implementation order. The experiment did not retain individual scheduler steps. In particular, the net difference of four is not a count of trimmed drafts. Use the returned sequence lengths for throughput and the paired ID digests for agreement.

## What repeated

Every repeat recorded the same 1,807 accepted drafts, 3,798 proposals and 1,266 rounds. The count pattern also held per prompt. Exact token hashes matched across modes on 40 of 96 paired requests, covering 10 of 24 distinct prompts. Five of 12 prompts matched in each category. Within each mode all four repeats returned identical hashes for each prompt. These data support a fixed-length timing comparison with frequent exact-output differences. No answer-quality assessment was performed.
