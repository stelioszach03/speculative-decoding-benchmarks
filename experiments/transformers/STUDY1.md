# Fixed-work Qwen2.5 assisted generation

This protocol asks whether a 0.5B assistant reduces elapsed generation time for a 7B target on twelve specific questions. It changes several historical settings together. Its comparison is between the two arms of this experiment.

## Inputs and computation

The source is [SQuAD validation](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text). The preparation script reconstructs the historical long prompt exactly, including the first 1,400 context characters, the stripped question, the newline placement and the final answer cue. It does not use a chat template. The historical QA prompt is the same as the long prompt.

In the first 24 validation rows, zero-based rows 5 and 8 give the same prompt, as do 13 and 17. That leaves 22 distinct long prompts, all from one context. The first twelve distinct prompts come from rows 0 through 7 and 9 through 12. Row 13 supplies the excluded warmup. Tokenize once before timing and verify equality across tokenizers. The immutable lock covers the dataset file, checkpoints, tokenizer assets and private prepared-input file. The latter contains token IDs and stays outside published artifacts.

* A runs [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) alone. B uses that same target and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
* Both models remain resident in BF16 on one A100. Each call uses batch size one, SDPA, greedy decoding, a fresh KV cache and repetition penalty 1. EOS stopping is disabled and the output must contain exactly 64 tokens. This treats EOS as an ordinary output token for a fixed-work timing comparison. Generated text may continue past an EOS, so these measurements cannot establish natural answer quality.
* Warm up A and B once each. Visit questions in the same fixed order in four passes. Each question gets an adjacent pair ordered AB, BA, BA and AB respectively. This gives 48 pairs and 96 measured calls. Pairing balances first position and permits a comparison of the two orders. The design does not eliminate all time trends or carryover.
* Keep the target projection and weights unchanged. Both pinned tokenizers have the identical 151,665-entry mapping, with contiguous IDs 0 through 151,664. Model projection widths differ. Extend only the tied draft embedding from 151,936 to 152,064 rows using [resize_token_embeddings](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings), zero the additional 128 entries and check the old rows exactly. A common logits processor suppresses every unmapped ID in both arms, including the assistant's proposals. The script checks every returned ID.
* The [pinned generation dispatcher](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py#L1008-L1087) checks projection widths and selects a different candidate generator when both tokenizers are supplied. After alignment, the runner supplies neither tokenizer to generate. The [direct generator](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/candidate_generator.py#L116-L194) reads the proposal cap and confidence threshold from the assistant model. The runner sets the cap to 8 and threshold to 0.4 there before each assisted call. The schedule is constant. Earlier stopping can arise from confidence and the remaining generation budget. The environment excludes scikit-learn to avoid the optional adaptive ROC path.
* The historical notebook supplied both tokenizers and sent the nominal cap to the target. The pinned implementation reads that setting from the assistant. The historical labels alone cannot demonstrate distinct effective caps. The new execution checks direct dispatch and the effective cap and threshold on each update.

## Reproduction

Keep the Python files, lock, requirements and shell script together. Use Linux with Python 3.11 or 3.12. Provisioning and explicit download commands require network access. The dry plan performs no inference, allocation or download.

```sh
python3 study1.py
export CACHE=/workspace/models
export INPUTS=/workspace/private/inputs.json
export OUT=/workspace/evidence
export ANALYSIS=/workspace/analysis
bash bootstrap_study1.sh provision
bash bootstrap_study1.sh prepare
bash bootstrap_study1.sh models
.venv/bin/python -m unittest -v test_study1.py
bash bootstrap_study1.sh measure
bash bootstrap_study1.sh analyze
```

The input preparation host may be separate. It needs the pinned tokenizer files and validation Parquet, plus pyarrow 24.0.0. Transfer only the private input file to the inference host if staging separately. The inference host needs the cached checkpoint files, the prepared inputs, and the Python environment. Keep at least 17 GB free for the raw model files alone. Loading the target onto the CPU before transfer also requires sufficient host memory. A compatible preinstalled Python environment can use the scripts directly.

```sh
python prepare_study1.py --cache "$CACHE" --inputs "$INPUTS" --download
python prepare_study1.py --cache "$CACHE" --weights --download
HF_HUB_OFFLINE=1 timeout --kill-after=20s 1850s python -u study1.py \
  --cache "$CACHE" --inputs "$INPUTS" --out "$OUT" --execute --wall-seconds 1800
python analyze_study1.py "$OUT" --out "$ANALYSIS"
```

The 1,800-second internal budget is checked between pairs. The outer Linux timeout bounds blocked calls. Both output directories must be new. All checkpoint hashes are checked before loading. A partial run lacks the completion record and is ineligible for this analysis. Preserve failed attempts separately. A source change requires a distinct protocol record. Do not overwrite earlier evidence.

## Measurement and analysis

The primary duration is host monotonic elapsed time from the first CUDA event enqueue through synchronization after generation. This includes prompt prefill, host scheduling, verifier and draft calls, and the proposal-count observer in B. Both paths exclude model loading, tokenization, host-to-device input transfer, output decoding, hashing, parity comparison and file I/O. [CUDA event elapsed time](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution) tracks the corresponding stream interval, which may include idle time between host submissions. It does not measure kernel busy time. Peak allocated memory covers the allocator footprint of both resident models and the call.

The observer wraps the pinned candidate strategy update. It records proposed length from the verifier logits shape minus one and retains the matched-count scalar until after synchronization. It avoids an extra device-to-host scalar read in the timed loop. This small Python observer is included in assisted timings. These are instrumented system measurements. They do not isolate model computation or individual sources of overhead.

For measured wall totals T_A and T_B, both arms produce N = 3,072 tokens. The primary ratio is T_A/T_B, also the ratio of B to A pooled token throughput. A value above one favors assistance. For R verification rounds, P proposed draft tokens and M accepted draft tokens, the runner verifies 0 ≤ accepted ≤ proposed ≤ 8 in each round and N = R + M across rounds. Thus

```text
yield per round       Y = N / R = 1 + (P / R)(M / P)
relative cost         C = (T_B / R) / (T_A / N)
equal-work ratio      S = Y / C
```

The exact break-even condition is Y > C for a gain. Both cost averages include prefill and host work. This accounting identity describes a measured run and cannot by itself predict what would happen after changing the cap or hardware.

Keep all paired calls in the primary result, including divergent outputs. Compare exact token IDs and exact UTF-8 bytes separately, preserving special tokens in decoding. The first differing token position is zero-based. Report within-arm changes across repeats. A match on the observed prompts does not prove equality for other prompts or sampling regimes.

The analyzer also reports pooled ratios by pass and order, the geometric mean of pair ratios, interpolated timing percentiles and a question-block sensitivity interval. Each of 20,000 seeded draws samples twelve question indices with replacement, retaining both arms and all four repeats for each selected question. The 2.5th and 97.5th percentiles describe sensitivity to reweighting those questions. They do not quantify uncertainty across contexts, hardware, processes or prompt populations. No pass is treated as an independent corpus.

## Evidence boundaries

* Keep logs limited to manifest.json, rows.jsonl and complete.json, plus derived pairs.csv and summary.json. Each row contains only counts, identifiers, hashes, timing, pair flags and numeric per-round counts. Hash token sequences as unsigned 32-bit integers in little-endian order. Hash rendered output as UTF-8 bytes with special tokens retained and whitespace cleanup disabled.
* Keep private inputs, caches, model files, environment variables, setup console logs and output content outside the evidence directory. No network credentials are required for these public Hub downloads.
* Hash verification checks consistency of the provided files and pinned source. It is not a cryptographic attestation of the execution environment. Random CPU fixtures exercise the generation interface and verifier accounting without measuring model quality or reporting GPU performance.
