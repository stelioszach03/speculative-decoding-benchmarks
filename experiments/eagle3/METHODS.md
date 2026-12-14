# Controlled EAGLE-3 follow-up

The question is whether a three-token EAGLE-3 head changes wall time for the same Qwen3-8B target, raw prompts and fixed generation budget. This prospective design changes the historical sampling policy and execution mode. It assesses those specific conditions on a single machine.

## Verify the public schedule and results offline

From this directory, use Python 3.11 or later. No model, tokenizer, network request or private input file is needed for these checks.

```sh
python verify_public.py
python -m unittest -v test_study.py
```

To check a complete results directory, run `python verify_public.py --evidence /path/to/public/eagle3/results`. This reconstructs the counterbalanced schedule from the pinned public metadata, checks the runner digest and replays the original analyzer in a temporary directory. The public comparison checks the saved summary and hashes without rewriting the evidence. It cannot independently validate how an input string was encoded or whether a device performed inference.

The fake-engine tests substitute negative integer sentinels for private prompt tokens. The synthetic timing and counter values are test fixtures only.

## Prepare a compatible environment

The observed Python 3.12 environment used PyTorch 2.8.0+cu128, vLLM 0.11.0, Transformers 4.57.6, tokenizers 0.22.2 and huggingface-hub 0.36.0. See the [package inventory](../../artifacts/paired-decoding-v2/environment/vllm-packages.json) for resolved versions. From a CUDA-compatible Linux environment with this PyTorch build installed, create an isolated environment with access to that build.

```sh
python -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install 'vllm==0.11.0' 'torch==2.8.0' 'transformers==4.57.6' 'tokenizers==0.22.2' 'huggingface-hub==0.36.0' 'numpy==2.2.6'
python -m pip check
```

## Rebuild the inputs

Use Python 3.12 with `tokenizers==0.22.2`. Only the recreation step requires the tokenizer and two public dataset files. The script verifies their hashes before use. Keep the regenerated token file private. Token IDs are reversible.

```sh
python freeze_inputs.py
python study.py plan > inputs/rebuilt-protocol.json
python -c "import json, pathlib as p; read=lambda name: json.loads(p.Path(name).read_bytes()); assert read('protocol.json') == read('inputs/rebuilt-protocol.json')"
```

The source is the [Red Hat benchmark dataset](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/tree/9cd06abd805756468855258a30f6bf7bc10afafa), before the April 2026 change from `turns[0]` to `prompt`. Use the first 12 rows of each of summarization and math reasoning, truncated to 6,500 characters. No measured prompt reaches that limit. Hold out row 13 of each file for warmup. All 26 token sequences are distinct. The measured strings give the archived notebook's mean, sample standard deviation, quartiles and range in characters. They contain 8,458 input tokens in total, with 306–1,125 tokens per summarization prompt and 39–107 per math prompt. The 26 input sequences were also compared against `AutoTokenizer` from Transformers 4.57.6. No chat template is applied. Regeneration must produce SHA-256 `9e33c1d05ba2849845143f3bf64beee4d60d7db3ead7a2daedee6acdabc77f79`.

## Run on an already authorized single GPU

The target is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). The head is [Red Hat EAGLE-3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/08610ffa01dd9f16731fe8f627b85905b6aa51c4). Use separate local snapshot directories. The CLI validates every safetensors shard, the target index, both configurations and the target tokenizer files against pinned SHA-256 values before launching any worker. Do not supply a mutable model name. Runtime requirements are Python 3.11+, vLLM 0.11.0 and PyTorch 2.8.0 in a compatible NVIDIA environment. Save the container digest and device telemetry separately. Verify the resolved runtime versions in `runtime.json`.

```sh
python prepare_models.py --cache /models
python prepare_models.py --cache /models --download
python study.py run --target /models/Qwen3-8B --draft /models/Qwen3-8B-speculator.eagle3 \
    --out /results/paired-eagle3 --max-pairs 4 --max-prompts 24
python study.py analyze --out /results/paired-eagle3
```

The output path must be new. Execution uses local files only. The complete design has 192 timed requests and 16 warmups. Smaller CLI limits support feasibility checks only. A failed process preserves partial rows, exits and never switches decoding methods. Original results must remain identifiable after any restart. The original study.py analyzer requires the execution-time program and private input bundle to reproduce the manifest. Copy both next to each other using the same relative filenames before reanalysis.

## Design and interpretation

- A is vanilla and B uses [EAGLE-3](https://docs.vllm.ai/en/v0.11.0/features/spec_decode.html) with three proposals. Launch eight processes in four paired blocks, AB, BA, BA, AB. Shuffle the 24 prompt IDs with a separate deterministic seed per block, 42 through 45. Both arms of a pair receive the same order. Each process starts with two distinct warmups. Fix the vLLM engine and request seeds at 42.
- Use BF16, one sequence, tensor parallelism one, 4,096 context tokens and a 0.55 memory utilization setting. Disable prefix caching and use eager execution. A blocking pretokenized [LLM.generate call](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/llm.py) returns one completed sequence to the host. Time it with a monotonic nanosecond clock. This includes prefill, decoding, scheduling and host submission. Setup, tokenization, hashing, file writes and counter reads are outside the timed call. Engine statistics are enabled in both arms, so in-engine bookkeeping remains inside the timer. The engine's GPU work may run in a different process from the caller.
- The [sampling settings](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/sampling_params.py) enforce greedy decoding and 128 output tokens even when the model would have stopped earlier. Every row must finish at the length limit. This fixes work, including possible post-EOS tokens, and does not estimate normal conversational completion latency or answer quality.
- The primary ratio is the sum of all vanilla wall times divided by the sum of all assisted wall times. A value above one favors EAGLE-3. Convert a ratio R to percent latency reduction with 100 × (1 − 1/R). Report results for every pair, both order groups and each prompt category. Category comparisons are descriptive because prompt lengths differ by category.
- Co-primary agreement is exact SHA-256 equality of compact JSON-encoded token ID lists for matched requests. Also count within-method variation over repeats. No generated text or output token sequences are stored. Keep every mismatch in the timing analysis. A hash mismatch does not quantify semantic disagreement. Matching outputs on this workload do not prove general algorithmic equivalence.
- The first and second vanilla sweeps give a descriptive negative control. Their latency ratio and output-hash agreement include time and order variation. They reuse the study observations.
- Report 2.5th and 97.5th percentiles of 10,000 stratified bootstrap ratios. Sample prompt IDs with replacement within each category using seed 42. Carry all four paired repeats together whenever a prompt is drawn. The interval is conditional on the observed blocks and prompt sample. It cannot characterize GPU-to-GPU uncertainty.
- If available, [vLLM counters](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/spec_decode/metrics.py) are measured by snapshot differences around each request. The reported fraction is total accepted draft tokens divided by total proposed draft tokens. Missing counters remain unreported. The engine does not derive acceptance from agreement between completed answers.

## Files to retain

Keep `protocol.json`, `runtime.json`, `engines.jsonl`, `warmups.jsonl`, `measurements.jsonl`, and `summary.json` together. Retain any `failure.json`. The executable, frozen manifest and checksum inputs identify the protocol. Review runtime metadata before public release. Keep command logs, local paths and host identifiers out of public material.
