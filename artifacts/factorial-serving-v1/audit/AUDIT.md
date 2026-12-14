# Prefix caching in vLLM 0.10.2

## What the records support

The archived request rows reproduce all 256 published stage throughput values and 95th percentiles for total latency and time to first text chunk. The 64 published four-repeat aggregates and the reported hash-match counts also reconcile. This is an offline audit of the September 2026 experiment. It adds no hardware runs.

At a peak of 32 concurrent clients, the mean cache-on/cache-off completion throughput ratio ranged from **1.227× to 1.470×** with shared prefixes and **1.002× to 1.010×** with distinct document identifiers. These are means of four matched stage ratios for each GPU/model combination. The startup and drain of each 64-request stage are included. The client clock also includes thread setup and request-log writes.

| Prefix condition at concurrency 32 | Mean input tokens | Cache hits / queried tokens with caching on | Identical output text hashes, cache on vs off |
|---|---:|---:|---:|
| Shared | 501.875 | 454,912 / 513,920 (88.52%) | 662 / 1,024 |
| Distinct identifiers | 550.402 | 16,384 / 563,612 (2.91%) | 632 / 1,024 |

Each row pools both machines, both models and all four repeats. Hit fractions use the differences between the engine counters recorded immediately before and after each measured stage. The denominator counts queried tokens. It does not count requests. See [stage summaries](report/stages.csv), [matched ratio means and ranges](report/paired-ratios.csv), [text-hash counts](report/paired-hash-counts.csv) and [audit totals](report/audit.json).

## What was checked

- Both compressed archive hashes match the published checksums. The embedded experiment design, recorded source hashes, server commands, model and tokenizer revisions, hardware labels and order match the frozen records. The container digest is the recorded expected image. These files alone cannot independently attest to the running image.
- The frozen generator reproduces 2,048 distinct measured inputs and 128 distinct warmup inputs. Each is reused across the two machines, two models and two cache settings. All measured workload identifiers, assigned prompt order and client start order agree with the planned permutations. Network arrival and scheduler order are unobserved.
- All 16,384 measured requests and 1,024 separate warmups have HTTP 200, a complete text stream, a length stop and 128 reported completion tokens each. The measured total is 2,097,152 completion tokens. The engine counter differences agree with measured completion tokens, prompt tokens and successful length stops for every stage. No preemptions were recorded.
- The checker recomputes throughput from summed server-reported usage and the recorded monotonic stage duration. The UTC stage boundaries differ from that duration by at most 3.55 ms (0.171% at most). Stage percentiles use linear interpolation over the 64 client observations. First text chunk timing is distinct from token-level timing. Across the concurrency-32 stages, peak client concurrency was 32 and average occupancy ranged from 31.43 to 31.87.
- All stages contained device samples during measured request intervals. The RTX 4090 logged 8,169 such samples and the A100 logged 5,878. Peak sampled memory was 20,661 MiB and 66,595 MiB respectively. Device-wide readings were sampled about every 500 ms. Some stages had just three samples. These measurements cannot isolate process utilization or exact peaks.
- Across all loads, 5,378 of 8,192 matched on/off pairs had identical recorded text digests. The archive stores digests and chunk metadata without generated text. The audit compares those digests directly and cannot rehash the responses or assess semantic quality.

## Interpretation

The strongest comparison switches caching within a fixed combination of hardware, model, prefix condition and workload. Cross-condition differences also reflect longer identifier strings and different prompt lengths. The shared headers have 27–29 characters, compared with 87 for the distinct-identifier condition. The latter still allows common leading tokens to hit the cache. The same short bank of sentences supplies all four context lengths (64, 192, 448 and 896 words). The 16 suffixes per length change only a task number.

The study used one machine per GPU type. Model and cache order followed the same four-repeat pattern. The repeat ranges describe these runs. They do not estimate population uncertainty. Completion throughput is a serving measurement. It cannot establish output equivalence, answer accuracy, general hardware superiority or a speculative-decoding effect.

## Reproduction

Use Python 3.11 or newer from this directory. The public check requires the repository containing the frozen source files and published tables. Set `SERVING_REPO` to that checkout. The tests skip the archive check when the private directory is absent.

```sh
python3 review_serving.py --repo "$SERVING_REPO" --output recomputed-ratios.csv
python3 -m unittest -v test_serving_review.py
```

The deeper check requires authorized access to the two original archives in a private directory, named `rtx4090-output.tar.gz` and `a10080-output.tar.gz`. The checker verifies pinned SHA-256 digests before reading a limited set of archive members serially. It writes only aggregate fields to a new directory and never unpacks the raw files.

```sh
python3 verify_archives.py --repo "$SERVING_REPO" --private "$SERVING_PRIVATE" --output recomputed-audit
python3 -O -m unittest -v test_serving_review.py
```
