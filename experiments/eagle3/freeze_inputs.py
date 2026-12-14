#!/usr/bin/env python3
"""Recreate the private, token-only benchmark inputs with no model execution."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import statistics
import urllib.request

ROOT = Path(__file__).resolve().parent
TARGET = 'Qwen/Qwen3-8B'
TARGET_REV = 'b968826d9c46dd6066d109eabc6255188de91218'
DRAFT = 'RedHatAI/Qwen3-8B-speculator.eagle3'
DRAFT_REV = '08610ffa01dd9f16731fe8f627b85905b6aa51c4'
DATA = 'datasets/RedHatAI/speculator_benchmarks'
DATA_REV = '9cd06abd805756468855258a30f6bf7bc10afafa'
DATA_SHA = {
    'summarization': '640c3a2d223f4d6a2369548164098c51d656fc9dcc1659d68f3c5a2456273302',
    'math_reasoning': '30c994252af44141d6fbc97f242168a002ca8317e754d988a25cda64d82a2bb3',
}
TOKENIZER_SHA = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'


def get(repo, revision, file, expected):
    url = f'https://huggingface.co/{repo}/resolve/{revision}/{file}'
    with urllib.request.urlopen(url, timeout=90) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError('Pinned source hash does not match: ' + file)
    return content


def encoded(obj):
    return json.dumps(obj, separators=(',', ':'), sort_keys=True).encode('ascii')


def main():
    from tokenizers import Tokenizer
    if metadata.version('tokenizers') != '0.22.2':
        raise RuntimeError('Use tokenizers==0.22.2 for input recreation')
    tokenizer = Tokenizer.from_str(get(TARGET, TARGET_REV, 'tokenizer.json', TOKENIZER_SHA).decode())
    records = []
    lengths = []
    for category, digest in DATA_SHA.items():
        raw = get(DATA, DATA_REV, category + '.jsonl', digest)
        for i, line in enumerate(raw.splitlines()[:13], 1):
            record = json.loads(line)
            text = record['turns'][0][:6500]
            tokens = tokenizer.encode(text, add_special_tokens=True).ids
            if i <= 12:
                lengths.append(len(text))
            records.append({
                'id': f'{category}-{i:02d}', 'category': category,
                'row_1based': i, 'warmup': i == 13, 'chars': len(text),
                'prompt_sha256': hashlib.sha256(text.encode('utf8')).hexdigest(),
                'token_sha256': hashlib.sha256(encoded(tokens)).hexdigest(),
                'token_count': len(tokens), 'token_ids': tokens
            })
    if len(records) != 26 or len({r['token_sha256'] for r in records}) != 26:
        raise ValueError('Expected 26 distinct inputs')
    if (min(lengths), max(lengths), sum(lengths), statistics.quantiles(lengths, method='inclusive')) != (146, 5157, 38309, [196, 880, 2928]):
        raise ValueError('Input statistics differ from notebook cell 16')
    bundle = {
        'dataset': DATA.removeprefix('datasets/'), 'dataset_revision': DATA_REV,
        'source_sha256': DATA_SHA, 'tokenizer_sha256': TOKENIZER_SHA,
        'target': TARGET, 'target_revision': TARGET_REV,
        'draft': DRAFT, 'draft_revision': DRAFT_REV,
        'format': 'turns[0][:6500] as raw text, no chat template',
        'encoding': 'tokenizers 0.22.2, add_special_tokens=True',
        'records': records
    }
    destination = ROOT / 'inputs' / 'frozen.json'
    destination.parent.mkdir(exist_ok=True)
    buffer = encoded(bundle) + b'\n'
    destination.write_bytes(buffer)
    print(hashlib.sha256(buffer).hexdigest(), destination.name)


if __name__ == '__main__':
    main()
