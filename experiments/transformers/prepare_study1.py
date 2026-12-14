"""Prepare pinned public inputs separately from inference. Never log prompt text."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "study1_lock.json").read_text(encoding="utf8"))
VOCAB, TARGET_WIDTH, DRAFT_WIDTH = 151665, 152064, 151936


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def token_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def model_dir(cache, role):
    return Path(cache) / LOCK["models"][role]["id"].split("/")[-1]


def dataset_path(cache):
    return Path(cache) / "squad" / Path(LOCK["dataset"]["path"]).name


def verify_files(cache, weights):
    for role, spec in LOCK["models"].items():
        for name, meta in spec["files"].items():
            if not weights and name.endswith(".safetensors"):
                continue
            p = model_dir(cache, role) / name
            check(p.stat().st_size == meta["bytes"] and file_sha(p) == meta["sha256"], f"Bad {role} asset: {name}")


def fetch(cache, *, weights=False, inputs=False):
    from huggingface_hub import hf_hub_download

    for role, spec in LOCK["models"].items():
        for name, meta in spec["files"].items():
            if not weights and name.endswith(".safetensors"):
                continue
            path = model_dir(cache, role) / name
            if not path.is_file() or path.stat().st_size != meta["bytes"]:
                hf_hub_download(repo_id=spec["id"], filename=name, revision=spec["revision"],
                                local_dir=path.parent, token=False)
    if inputs and not dataset_path(cache).exists():
        spec = LOCK["dataset"]
        path = hf_hub_download(repo_id=spec["id"], repo_type="dataset", filename=spec["path"],
                               revision=spec["revision"], local_dir=dataset_path(cache).parent, token=False)
        dataset_path(cache).write_bytes(Path(path).read_bytes())


def tokenizers(cache):
    from transformers import AutoTokenizer

    pair = [AutoTokenizer.from_pretrained(model_dir(cache, role), use_fast=True, local_files_only=True,
                                          trust_remote_code=False) for role in ("target", "draft")]
    a, b = pair
    check(a.is_fast and b.is_fast and a.get_vocab() == b.get_vocab(), "Different token-to-ID mappings")
    check(len(a) == VOCAB and set(a.get_vocab().values()) == set(range(VOCAB)), "Unexpected tokenizer ID range")
    check(a.all_special_ids == b.all_special_ids and a.eos_token_id == b.eos_token_id == 151645
          and a.pad_token_id == b.pad_token_id == 151643, "Different special tokens")
    return pair


def prompt(row):
    return ("Return ONLY the exact answer span from the context. No explanation.\n"
            f"Context:\n{row['context'][:1400]}\n\n"
            f"Question: {row['question'].strip()}\nAnswer:")


def prepare(cache, output):
    import pyarrow.parquet as pq

    check(file_sha(dataset_path(cache)) == LOCK["dataset"]["sha256"], "Dataset digest mismatch")
    rows = pq.read_table(dataset_path(cache), columns=["context", "question", "id"]).slice(0, 24).to_pylist()
    target, draft = tokenizers(cache)
    prepared = []
    for i, row in enumerate(rows):
        p = prompt(row)
        ids = target(p)["input_ids"]
        check(ids == draft(p)["input_ids"], "Different input tokenization")
        check(target.decode(ids, clean_up_tokenization_spaces=False) == p, "Failed input round trip")
        if any(d["input_sha256"] == token_sha(ids) for d in prepared):
            continue
        prepared.append(dict(example_index=i, prompt_id=row["id"], input_ids=ids,
                             context_sha256=sha(row["context"][:1400].encode()), input_bytes=len(p.encode()),
                             prompt_sha256=sha(p.encode()), input_tokens=len(ids), input_sha256=token_sha(ids)))
        if len(prepared) == 13:
            break
    check(len({d["prompt_id"] for d in prepared}) == len({d["input_sha256"] for d in prepared}) == 13,
          "Expected distinct inputs")
    data = encoded(prepared)
    check(sha(data) == LOCK["inputs_sha256"], "Unexpected fixed inputs")
    output = Path(output)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.exists():
        check(output.read_bytes() == data, "Will not overwrite different inputs")
    else:
        with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
    print("Input SHA-256", sha(data), "Measured items", len(prepared)-1, "Warmup items", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="Create private token-ID file, needs pyarrow")
    parser.add_argument("--weights", action="store_true", help="Include pinned model weights")
    parser.add_argument("--download", action="store_true", help="Allow public Hub reads prior to offline verification")
    args = parser.parse_args()
    if args.download:
        fetch(args.cache, weights=args.weights, inputs=bool(args.inputs))
    verify_files(args.cache, weights=args.weights)
    if args.inputs:
        prepare(args.cache, args.inputs)


if __name__ == "__main__":
    main()
