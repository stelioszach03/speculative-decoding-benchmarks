# Speculative Decoding in Practice

**Latency and token agreement in Transformers and vLLM**

[Read the paper (PDF)](paper/main.pdf) · [Inspect the paired data](artifacts/paired-decoding-v2/) · [Reproduce the analysis](docs/REPRODUCIBILITY.md) · [Interactive comparison](https://stelioszach.com/#inference-systems) · [Project timeline](TIMELINE.md)

Does speculation save time when the target, input and output length are held fixed? In 288 timed calls, an external draft took **80.0% longer** in Transformers. An EAGLE-3 head took **49.9% less time** in vLLM. Neither method reproduced every target-only greedy continuation.

| Within-stack comparison | Output length | Target only | Speculative | Time ratio A/B | Identical token sequences |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct + 0.5B-Instruct | 64 | 1.924 s | 3.463 s | 0.556× | 12/48 pairs |
| Qwen3-8B + EAGLE-3, K=3 | 128 | 2.315 s | 1.160 s | 1.996× | 40/96 pairs |

![Paired latency by prompt. The external draft was slower on all twelve questions, while the EAGLE-3 head was faster on all twenty-four prompts.](artifacts/paired-decoding-v2/paired-latency.svg)

Each arm was repeatable across four passes. Across arms, 3 of 12 and 10 of 24 distinct prompts matched. A [separate diagnostic](experiments/transformers/DIAGNOSTICS.md) reproduced the Transformers divergences and checked the target scores at the first differing token. The [vLLM counter audit](experiments/eagle3/TELEMETRY.md) reconciles pre-trim counts with returned lengths.

## Verify the results offline

From the repository root, use Python 3.11 or 3.12. These checks require no third-party packages, API key, model weights or network connection.

```sh
python3 scripts/verify_release.py
python3 -m unittest discover -s tests
python3 scripts/plot_pairs.py --check
```

The verifier reconstructs the recorded comparisons, checks all 288 timed calls plus 18 warmups, validates the first-divergence evidence, and regenerates the numbers behind the manuscript figure and timing tables. The [test workflow](.github/workflows/artifact-consistency.yml) also runs stack-specific and serving tests.

## How to read the results

- **Same work within a pair.** A is target-only and B speculative. The ratio is total A time divided by total B time. All mismatches count. Model initialization, tokenization and separate warmups are excluded. The two rows change models, tasks and timing boundaries together.
- **Limits.** One hardware configuration, one model family, one shared SQuAD passage and 24 additional prompts. Forced lengths and exact hashes do not measure answer quality, production traffic or equivalence in distribution.
- **Provenance.** The [paired protocol and input hashes](protocols/confirmatory-v2.md) preceded allocation. The [Transformers](experiments/transformers/STUDY1.md) and [vLLM](experiments/eagle3/METHODS.md) runners document the actual execution. The paper is a research preprint.

## Other evidence

| Study | Material |
|---|---|
| Original Colab experiments | [Corrections and recovered measurements](artifacts/colab-archive/README.md) · [Preserved notebook](artifacts/colab-archive/source/Colab_Scale_Study_of_Speculative_Decoding.ipynb) |
| Prefix reuse and serving throughput | [16,384 measured requests](artifacts/factorial-serving-v1/RESULTS.md) · [Independent archive audit](artifacts/factorial-serving-v1/audit/AUDIT.md) |
| Earlier serving pilot | [1,536 measured requests and traces](artifacts/controlled-pilot-v1/RESULTS.md) |
| Streaming benchmark client | [Loopback-only protocol and CLI](docs/SERVING_BENCHMARK.md) |

The original notebook is historical evidence. Use the versioned runners for new experiments. The prefix-cache data address a different question and do not enter the speculative-decoding ratios.

[MIT license](LICENSE) for repository code. Model weights, datasets and third-party materials retain their own terms. [Citation metadata](CITATION.cff).
