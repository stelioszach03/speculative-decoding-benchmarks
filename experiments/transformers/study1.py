"""Fixed, paired Qwen2.5 greedy generation. Dry plan by default, offline execution only."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from unittest.mock import patch

from prepare_study1 import (
    DRAFT_WIDTH, HERE, LOCK, TARGET_WIDTH, VOCAB, check, encoded,
    file_sha, model_dir, sha, token_sha, tokenizers, verify_files,
)

CONDITIONS = ("vanilla", "assisted")
ORDER = ("AB", "BA", "BA", "AB")
K, THRESHOLD, LENGTH = 8, 0.4, 64
PROTOCOL = {
    "schema": "qwen2.5-greedy-paired-v1", "split": "squad-validation-long",
    "items": 12, "warmup_items": 1, "order": list(ORDER), "A": "vanilla", "B": "assisted",
    "new_tokens": LENGTH, "do_sample": False, "eos_stopping": False, "num_beams": 1,
    "seed": 42, "batch_size": 1, "dtype": "bfloat16", "attn_implementation": "sdpa",
    "repetition_penalty": 1.0, "use_cache": True, "assistant_max_tokens": K,
    "assistant_confidence_threshold": THRESHOLD, "assistant_schedule": "constant",
    "target_width": TARGET_WIDTH, "original_draft_width": DRAFT_WIDTH,
    "padded_draft_width": TARGET_WIDTH, "suppressed_ids_half_open": [VOCAB, TARGET_WIDTH],
    "inputs_sha256": LOCK["inputs_sha256"], "token_hash_format": "uint32 little endian",
    "text_hash_format": "UTF-8 with special tokens and without cleanup",
}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def schedule():
    yield "warmup", 0, 12, "AB"
    for repeat, order in enumerate(ORDER, 1):
        for index in range(12):
            yield "measured", repeat, index, order


def inputs(path):
    check(file_sha(path) == LOCK["inputs_sha256"], "Wrong input file")
    items = json.loads(Path(path).read_bytes())
    check(len(items) == len({x["input_sha256"] for x in items}) == 13, "Expected 13 unique fixed inputs")
    for item in items:
        ids = item["input_ids"]
        check(token_sha(ids) == item["input_sha256"] and len(ids) == item["input_tokens"], "Invalid input IDs")
        check(all(0 <= n < VOCAB for n in ids), "Unmapped input token")
    return items


class SuppressPadding:
    """Applied to both arms, including speculative proposals. No tokenizer can emit tail IDs."""

    def __init__(self, size):
        self.size = size

    def __call__(self, input_ids, scores):
        scores[..., self.size:] = -float("inf")
        return scores


def align_draft(target, draft, *, width=TARGET_WIDTH, previous=DRAFT_WIDTH, vocab=VOCAB):
    """Extend only unused rows of the smaller model. Check existing rows bit for bit."""
    import torch

    check(vocab <= previous <= width, "Cannot truncate any vocabulary rows")
    for m, n in ((target, width), (draft, previous)):
        check(m.config.vocab_size == m.get_input_embeddings().weight.shape[0]
              == m.get_output_embeddings().weight.shape[0] == n, "Unexpected projection width")
    check(draft.config.tie_word_embeddings, "Expected tied draft projection")
    old = draft.get_input_embeddings().weight.detach().clone()
    draft.resize_token_embeddings(width, mean_resizing=False)
    with torch.no_grad():
        draft.get_input_embeddings().weight[previous:].zero_()
    check(draft.get_input_embeddings().weight.data_ptr() == draft.get_output_embeddings().weight.data_ptr(),
          "Draft embeddings not tied")
    check(torch.equal(old, draft.get_input_embeddings().weight[:previous]), "Original draft rows changed")
    check(target.config.vocab_size == draft.config.vocab_size == width, "Projection sizes still differ")


def configure(target, draft, pad=151643):
    from transformers import GenerationConfig

    # Explicit configs discard checkpoint sampling and penalty defaults. max_new_tokens
    # is the only stopping rule. No minimum-length logits processor is necessary.
    for model in (target, draft):
        model.generation_config = GenerationConfig(
            do_sample=False, num_beams=1, eos_token_id=None, pad_token_id=pad,
            bos_token_id=pad, use_cache=True, repetition_penalty=1.0,
            num_assistant_tokens=K, num_assistant_tokens_schedule="constant",
            assistant_confidence_threshold=THRESHOLD,
        )


def generate_one(target, draft, tokens, *, gpu=True, vocab=VOCAB, length=LENGTH):
    """Observe existing candidate updates, with no host read of CUDA tensors inside the timer."""
    import torch
    from transformers.generation.candidate_generator import AssistedCandidateGenerator as Direct
    from transformers.generation.logits_process import LogitsProcessorList

    trace = []
    original = Direct.update_candidate_strategy

    def collect(self, ids, scores, matches):
        trace.append((type(self) is Direct, self.num_assistant_tokens, self.assistant_confidence_threshold,
                      int(scores.shape[-2]) - 1, matches))
        return original(self, ids, scores, matches)

    kwargs = dict(
        input_ids=tokens.clone(), attention_mask=torch.ones_like(tokens), max_new_tokens=length,
        use_cache=True, do_sample=False, eos_token_id=None, use_model_defaults=False,
        logits_processor=LogitsProcessorList([SuppressPadding(vocab)]),
    )
    if draft is not None:
        draft.generation_config.num_assistant_tokens = K
        draft.generation_config.num_assistant_tokens_schedule = "constant"
        draft.generation_config.assistant_confidence_threshold = THRESHOLD
        kwargs["assistant_model"] = draft
    # Both CUDA events are initialized outside the measured interval.
    if gpu:
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        stop.record()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (patch.object(Direct, "update_candidate_strategy", collect)
                                  if draft is not None else nullcontext()):
        t0 = time.perf_counter_ns()
        if gpu:
            start.record()
        out = target.generate(**kwargs)
        if gpu:
            stop.record()
            torch.cuda.synchronize()
        elapsed_ns = time.perf_counter_ns() - t0

    check(torch.equal(out[:, :tokens.shape[1]], tokens), "Generation modified the prefix")
    ids = out[0, tokens.shape[1]:].tolist()
    check(len(ids) == length and all(0 <= i < vocab for i in ids), "Length or vocabulary mismatch")
    rounds = [[n, int(accepted)] for direct, k, threshold, n, accepted in trace]
    if draft is not None:
        check(all(direct and k == K and threshold == THRESHOLD
                  for direct, k, threshold, _, _ in trace), "Unexpected generator or assistant settings")
        check(sum(a + 1 for _, a in rounds) == length and all(0 <= a <= n <= K for n, a in rounds),
              "Speculative accounting mismatch")
    return ids, dict(
        latency_s=elapsed_ns / 1e9, wall_ns=elapsed_ns,
        cuda_ms=start.elapsed_time(stop) if gpu else None,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        proposed=sum(n for n, _ in rounds), accepted=sum(a for _, a in rounds),
        rounds=rounds, verification_rounds=len(rounds),
    )


def parity(a, b):
    check(len(a) == len(b), "Fixed generation length changed")
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x != y), None)


def pair(target, draft, tokenizer, item, tokens, phase, repeat, order):
    rows = []
    outputs = {}
    for position, letter in enumerate(order, 1):
        started = stamp()
        ids, metrics = generate_one(target, draft if letter == "B" else None, tokens)
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf8")
        outputs[letter] = ids, decoded
        rows.append({
            **{k:v for k,v in item.items() if k != "input_ids"}, **metrics,
            "started_utc": started, "phase": phase, "repeat": repeat, "order": order, "position": position,
            "condition": "vanilla" if letter == "A" else "assisted", "split": PROTOCOL["split"],
            "output_sha256": token_sha(ids), "text_sha256": sha(decoded),
            "output_bytes": len(decoded), "output_tokens": len(ids),
            "eos_count": ids.count(tokenizer.eos_token_id),
        })
    mismatch = parity(outputs["A"][0], outputs["B"][0])
    for row in rows:
        row.update(first_mismatch=mismatch, token_match=mismatch is None, byte_match=outputs["A"][1]==outputs["B"][1])
    return rows


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    deadline = time.monotonic() + args.wall_seconds
    import torch
    from transformers import AutoModelForCausalLM
    from transformers.utils import is_sklearn_available

    check(version("torch").split("+")[0] == "2.8.0" and version("transformers") == "4.57.6",
          "Expected torch 2.8.0 and transformers 4.57.6")
    check(not is_sklearn_available(), "Use an isolated environment without sklearn to avoid adaptive threshold updates")
    check(torch.cuda.device_count() == 1, "Exactly one visible GPU required")
    device = torch.cuda.get_device_properties(0)
    check("A100" in device.name and (device.major,device.minor)==(8,0) and torch.cuda.is_bf16_supported(),
          "Single BF16-capable A100 required")
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    items = inputs(args.inputs)
    verify_files(args.cache, weights=True)
    tokenizer, other = tokenizers(args.cache)
    for item in items:
        ids = item["input_ids"]
        text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        check(sha(text.encode()) == item["prompt_sha256"] and tokenizer(text)["input_ids"] == other(text)["input_ids"] == ids,
              "Tokenization drift")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(protocol=PROTOCOL, started_utc=stamp(), device=device.name, total_memory=device.total_memory,
                compute_capability=[device.major,device.minor], cuda_version=torch.version.cuda,
                python=platform.python_version(), packages={name:version(name) for name in
                ("torch","transformers","tokenizers","huggingface-hub","safetensors","numpy")},
                lock_sha256=file_sha(HERE/"study1_lock.json"), source_sha256=file_sha(Path(__file__)),
                preparation_sha256=file_sha(HERE/"prepare_study1.py"), assets=LOCK,
                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                               text=True,timeout=10).splitlines()[0],
                deterministic_algorithms=True, cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                sklearn_available=False, max_wall_seconds=args.wall_seconds)
    (args.out/"manifest.json").write_bytes(encoded(meta))
    models = []
    for role in ("target","draft"):
        model = AutoModelForCausalLM.from_pretrained(
            model_dir(args.cache,role), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        ).eval().to("cuda:0")
        check(all(p.device.type == "cuda" and p.dtype == torch.bfloat16 for p in model.parameters()),
              "Unexpected device or precision")
        models.append(model)
    target,draft=models
    align_draft(target,draft)
    configure(target,draft)
    batches = [torch.tensor([x["input_ids"]], dtype=torch.long, device="cuda:0") for x in items]
    evidence=args.out/"rows.jsonl"
    with evidence.open("xb") as log:
        for i,(phase,repeat,index,order) in enumerate(schedule(),1):
            if time.monotonic() >= deadline:
                raise TimeoutError("Time budget exhausted, partial data only")
            rows = pair(target,draft,tokenizer,items[index],batches[index],phase,repeat,order)
            log.write(b"".join(encoded(row) for row in rows))
            log.flush()
            os.fsync(log.fileno())
            print(f"Pair {i}/49 {phase} {order}: {sum(r['latency_s'] for r in rows):.3f}s, token_match={rows[0]['token_match']}",
                  flush=True)
    record = dict(completed_utc=stamp(), rows_sha256=file_sha(evidence), manifest_sha256=file_sha(args.out/"manifest.json"))
    (args.out/"complete.json").write_bytes(encoded(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--inputs",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--wall-seconds",type=int,default=1800)
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(PROTOCOL,indent=2))
        return
    if not all([args.cache,args.inputs,args.out]) or not 1 <= args.wall_seconds <= 3600:
        parser.error("Specify --cache, --inputs, a new --out and a 1-3600 s time budget")
    run(args)


if __name__ == "__main__":
    main()
