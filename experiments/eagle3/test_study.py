"""Synthetic CPU fixtures only. No inference calls or network access."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
if __package__:
    from . import study, verify_public
else:
    import study
    import verify_public


class FakeEngine:
    def __init__(self, model, speculative_config, **engine):
        if engine != study.ENGINE:
            raise AssertionError('Unexpected options')
        self.calls = 0
        self.spec = Obj(**speculative_config) if speculative_config else None
        self.llm_engine = Obj(vllm_config=Obj(
            model_config=Obj(model=model, enforce_eager=True, dtype='torch.bfloat16', max_model_len=4096),
            cache_config=Obj(enable_prefix_caching=False),
            speculative_config=self.spec))

    def generate(self, prompts, sampling_params, use_tqdm):
        if set(prompts[0]) != {'prompt_token_ids'} or not sampling_params.ignore_eos or sampling_params.detokenize:
            raise AssertionError('Token-only mode lost')
        self.calls += 1
        prompt_ids = prompts[0]['prompt_token_ids']
        output = Obj(token_ids=[prompt_ids[0]] * study.OUTPUT, finish_reason='length')
        return [Obj(finished=True,prompt_token_ids=prompt_ids,outputs=[output])]

    def get_metrics(self):
        if not self.spec:
            return []
        return [Obj(name='vllm:spec_decode_'+name,value=amount*self.calls)
                for name,amount in [('num_drafts',20),('num_draft_tokens',60),('num_accepted_tokens',30)]]


class TestStudy(unittest.TestCase):
    def setUp(self):
        # Public metadata only. Negative sentinels exercise the fake engine's
        # shape and position checks, and are never fed to an actual tokenizer.
        _, (source, records) = verify_public.metadata()
        mock = {key: dict(row, token_ids=[-i] * row['token_count'])
                for i, (key, row) in enumerate(records.items(), 1)}
        self.enterContext(patch.object(study, 'read_inputs', return_value=(source, mock)))

    def run_fixture(self, pairs=4, prompts=24):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        out = Path(temp.name).resolve()
        manifest = study.plan(pairs,prompts)
        study.write(out/'protocol.json', manifest)
        study.write(out/'runtime.json', {'test_fixture':True})
        fake = {'torch':Obj(__version__='test',version=Obj(cuda='fixture')),
                'vllm':Obj(LLM=FakeEngine,SamplingParams=Obj)}
        with patch.dict(sys.modules, fake),contextlib.redirect_stdout(io.StringIO()):
            for index,block in enumerate(manifest['runs']):
                duration_ns = 10000 if block['mode']=='A' else 5000
                stamps=iter([x for _ in range(prompts+2) for x in (1,1+duration_ns)])
                with patch.object(study.time,'perf_counter_ns',side_effect=lambda:next(stamps)):
                    study.worker(Obj(target=out,draft=out,out=out,block=index))
            study.analyze(out)
        return out, json.loads((out/'summary.json').read_text())

    def test_crossovers(self):
        plan=study.plan(4,24)
        self.assertEqual(plan, verify_public.public_plan())
        self.assertEqual(''.join(r['mode'] for r in plan['runs']), 'ABBA'+'BAAB')
        self.assertEqual(plan['measured_requests'],192)
        self.assertEqual(plan['warmup_requests'],16)
        self.assertNotIn('"token_ids"',json.dumps(plan))
        for a,b in zip(plan['runs'][::2],plan['runs'][1::2]):
            self.assertEqual(a['prompt_ids'],b['prompt_ids'])
            self.assertTrue(set(plan['warmup_ids']).isdisjoint(a['prompt_ids']))
        for args in [(0,1),(1,0),(5,1),(1,25)]:
            with self.assertRaises(ValueError):
                study.plan(*args)

    def test_fixture_full(self):
        out,result=self.run_fixture()
        self.assertEqual(len((out/'measurements.jsonl').read_text().splitlines()),192)
        self.assertTrue(result['full_design'])
        self.assertEqual(result['overall']['exact_token_matches'],96)
        self.assertAlmostEqual(result['overall']['latency_ratio'],2)
        self.assertAlmostEqual(result['bootstrap95']['lower'],2)
        self.assertAlmostEqual(result['bootstrap95']['upper'],2)
        self.assertEqual(result['overall']['second']['engine_acceptance_fraction'],0.5)
        self.assertEqual(result['overall']['second']['spec_counters']['num_draft_tokens'],96*60)
        self.assertAlmostEqual(result['vanilla_control_1_over_2']['latency_ratio'],1)
        self.assertEqual(result['vanilla_control_1_over_2']['exact_token_matches'],24)
        for f in out.iterdir():
            self.assertNotIn('"token_ids"',f.read_text())

    def test_public_summary_replay_is_read_only(self):
        out,_ = self.run_fixture()
        # No private IDs or engine installation are used in this fixture.
        study.write(out/'runtime.json', dict(environment=study.OFFLINE, files=study.FILES,
                    packages=dict(vllm='0.11.0+fixture',torch='2.8.0+fixture'),visible_devices='default'))
        with contextlib.redirect_stdout(io.StringIO()):
            study.analyze(out)
        original = (out/'summary.json').read_bytes()
        self.assertEqual(verify_public.verify(out)['overall']['latency_ratio'], 2)
        self.assertEqual((out/'summary.json').read_bytes(), original)
        changed=json.loads(original)
        changed['overall']['latency_ratio']=3
        study.write(out/'summary.json', changed)
        with self.assertRaisesRegex(ValueError, 'Published summary'):
            verify_public.verify(out)
        (out/'summary.json').write_bytes(original)
        path=out/'measurements.jsonl'
        row,*rest=path.read_text().splitlines()
        path.write_text('\n'.join([json.dumps(dict(json.loads(row), output_text='forbidden')), *rest])+'\n')
        with self.assertRaisesRegex(ValueError, 'public request fields'):
            verify_public.verify(out)

    def test_feasibility_and_mismatches(self):
        out,result=self.run_fixture(1,2)
        self.assertIsNone(result['bootstrap95'])
        self.assertIsNone(result['vanilla_control_1_over_2'])
        self.assertFalse(result['full_design'])
        path=out/'measurements.jsonl'
        rows=[json.loads(row) for row in path.read_text().splitlines()]
        rows[-1]['output_sha256']='a'*64
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        with contextlib.redirect_stdout(io.StringIO()):
            study.analyze(out)
        changed=json.loads((out/'summary.json').read_text())
        self.assertEqual(changed['overall']['exact_token_matches'],1)
        self.assertAlmostEqual(changed['overall']['latency_ratio'],2)

    def test_failed_runs_must_not_aggregate(self):
        out,_=self.run_fixture(1,1)
        path=out/'measurements.jsonl'
        original=path.read_text()
        for variant in [original.splitlines()[0],original+original,original.replace('"position": 1','"position": 4')]:
            path.write_text(variant)
            with self.assertRaises(ValueError):
                study.analyze(out)
        path.write_text(original)
        study.write(out/'failure.json',{'case':'failed child'})
        with self.assertRaises(ValueError):
            study.analyze(out)

    def test_weight_mismatch_aborts_before_launch(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(ValueError):
                study.validate_weights(Path(empty),Path(empty))


if __name__ == '__main__':
    unittest.main()
