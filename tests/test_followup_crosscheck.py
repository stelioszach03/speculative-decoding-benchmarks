"""Deterministic synthetic checks. No model, benchmark runtime, or private inputs."""
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / 'crosscheck_followup.py').exists() else HERE.parent / 'scripts'))
try:
    import crosscheck_followup as check
finally:
    sys.path.pop(0)


def signature(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def identity(keys):
    values = [(i, signature(i), signature(i), 20) for i in sorted(keys)]
    return signature(json.dumps(values, separators=(',', ':')))


def write(folder, name, value):
    raw = '\n'.join(map(json.dumps, value)) if name.endswith('.jsonl') else json.dumps(value)
    (folder / name).write_text(raw)
    return signature(raw)


def setup_hf(folder):
    inputs = [*range(8), 9, 10, 11, 12, 13]
    manifest = {'protocol': dict(inputs_sha256=check.FILES['transformers'], assistant_max_tokens=8,
                                assistant_schedule="constant", assistant_confidence_threshold=.4,
                                do_sample=False, seed=42, new_tokens=64, dtype="bfloat16")}
    rows = []
    for r, order in enumerate(['AB', 'AB', 'BA', 'BA', 'AB']):
        for x in inputs[:-1] if r else [13]:
            for pos, arm in enumerate(order, 1):
                wall = (1000000 if r else 999999999) * (1 if arm == 'A' else 2)
                rows.append(dict(phase='measured' if r else 'warmup', repeat=r, example_index=x, order=order,
                                 position=pos, condition='vanilla' if arm == 'A' else 'assisted',
                                 input_tokens=20, prompt_sha256=signature(x), input_sha256=signature(x),
                                 context_sha256=signature('corpus'), output_tokens=64, wall_ns=wall,
                                 latency_s=wall/1e9, token_match=True, byte_match=True,
                                 output_sha256=signature(x+1), text_sha256=signature(x+1),
                                 proposed=0 if arm == 'A' else 64, accepted=0 if arm == 'A' else 32,
                                 verification_rounds=0 if arm == 'A' else 32,
                                 rounds=[] if arm=='A' else [[2,1]]*32))
    write(folder, 'complete.json', dict(rows_sha256=write(folder, 'rows.jsonl', rows),
                                        manifest_sha256=write(folder, 'manifest.json', manifest)))
    return identity(inputs)


def setup_vllm(folder):
    inputs = [f'{k}-{i:02}' for i in range(1, 14) for k in check.KINDS]
    write(folder, 'protocol.json', dict(full_design=True, bundle_sha256=check.FILES['vllm'], seed=42,
                                        sampling=dict(temperature=0, ignore_eos=True, max_tokens=128,
                                                      detokenize=False, seed=42), settings=dict(max_num_seqs=1,seed=42)))
    engines, warmup, test = [], [], []
    for r, order in enumerate(check.ORDERS, 1):
        sequence = inputs[:-2]
        random.Random(41+r).shuffle(sequence)
        for period, arm in enumerate(order, 1):
            run = dict(pair=r, period=period, order=order, mode=arm)
            engines.extend([dict(**run, event='ready', eager=True, prefix_cache=False,
                                 dtype='torch.bfloat16', method='vanilla' if arm=='A' else 'eagle3',
                                 k=0 if arm=='A' else 3), dict(**run, event='completed')])
            for records, prompt_list in ((warmup, inputs[-2:]),(test,sequence)):
                for pos, item in enumerate(prompt_list, 1):
                    token = 'other' if (r==1 and pos==1 and arm=='B') else item
                    records.append(dict(**run, id=item, category=item.split('-')[0], position=pos,
                                        prompt_sha256=signature(item), input_token_sha256=signature(item),
                                        prompt_tokens=20, output_tokens=128, finish='length',
                                        output_sha256=signature(token), elapsed_ns=2000000 if arm=='A' else 1000000,
                                        spec_counters=None))
    for file, records in [('measurements.jsonl', test), ('warmups.jsonl',warmup), ('engines.jsonl',engines)]:
        write(folder,file,records)
    return identity(inputs)


class TestFollowup(unittest.TestCase):
    def test_protocol_and_resampling(self):
        for name, fixture, ratio, same in [('transformers',setup_hf,.5,48),('vllm',setup_vllm,2,95)]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with patch.dict(check.IDENTITY, {name: fixture(root)}):
                    report = check.summarize(root,name)
                    self.assertEqual(report['overall']['ratio'],ratio)
                    self.assertEqual(report['overall']['token_matches'],same)
                    self.assertEqual(report['overall']['latency_reduction_pct'],100*(1-1/ratio))
                    self.assertEqual(report['resampling']['p025'],ratio)
                    self.assertEqual(report['resampling']['p975'],ratio)
                    self.assertEqual(report['vanilla_repeat_1_vs_2']['ratio'], 1)
                    self.assertEqual(report['unstable_questions']['candidate'],int(name=='vllm'))
                    write(root,'failure.json',{'failed': True})
                    with self.assertRaises(ValueError):
                        check.summarize(root,name)

    def test_no_partial_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(check.IDENTITY, {'vllm': setup_vllm(root)}):
                raw = check.read(root,'measurements.jsonl')
                write(root,'measurements.jsonl',raw[:-1])
                with self.assertRaises(ValueError):
                    check.summarize(root,'vllm')
                write(root,'measurements.jsonl',raw[:-1]+[raw[0]])
                with self.assertRaises(ValueError):
                    check.summarize(root,'vllm')


if __name__ == '__main__':
    unittest.main()
