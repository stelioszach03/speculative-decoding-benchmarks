#!/usr/bin/env python3
"""Single-GPU matched K=3 study. Plan/analyze are CPU-only, run is explicit."""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.metadata as versions
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve()
INPUTS = HERE.with_name('inputs') / 'frozen.json'
BUNDLE_SHA = '9e33c1d05ba2849845143f3bf64beee4d60d7db3ead7a2daedee6acdabc77f79'
TARGET = 'Qwen/Qwen3-8B'
DRAFT = 'RedHatAI/Qwen3-8B-speculator.eagle3'
FILES = {
    'target': {
        'config.json': 'f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30',
        'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
        'tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
        'model.safetensors.index.json': 'f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc',
        'model-00001-of-00005.safetensors': '31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f',
        'model-00002-of-00005.safetensors': '5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282',
        'model-00003-of-00005.safetensors': 'c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836',
        'model-00004-of-00005.safetensors': 'b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a',
        'model-00005-of-00005.safetensors': '20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff',
    },
    'draft': {
        'config.json': '84870e0313ac492b78fd0d96de0f1e2958c230a32ca47d0295158f9d3c21981a',
        'model.safetensors': 'ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a',
    },
}
ORDERS = ('AB', 'BA', 'BA', 'AB')
SEED = 42
OUTPUT = 128
CATEGORIES = ('summarization', 'math_reasoning')
ENGINE = dict(dtype='bfloat16', tensor_parallel_size=1, max_model_len=4096,
              gpu_memory_utilization=0.55, enforce_eager=True, seed=SEED,
              max_num_seqs=1, max_num_batched_tokens=4096,
              enable_prefix_caching=False, disable_log_stats=False,
              trust_remote_code=False, generation_config='vllm', load_format='safetensors')
SAMPLING = dict(n=1, max_tokens=OUTPUT, temperature=0.0, top_p=1.0, top_k=-1,
                ignore_eos=True, stop_token_ids=[], detokenize=False, seed=SEED)
OFFLINE = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               VLLM_NO_USAGE_STATS='1', VLLM_USE_V1='1', TOKENIZERS_PARALLELISM='false',
               VLLM_LOGGING_LEVEL='WARNING', PYTHONHASHSEED=str(SEED))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def sha_file(path):
    with path.open('rb') as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            sha.update(chunk)
        return sha.hexdigest()


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def emit(path, obj):
    with path.open('a') as stream:
        stream.write(json.dumps(obj, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def read_inputs():
    require(sha_file(INPUTS) == BUNDLE_SHA, 'Frozen input checksum mismatch')
    bundle = json.loads(INPUTS.read_text())
    records = bundle.pop('records')
    for item in records:
        require(digest(item['token_ids']) == item['token_sha256'], 'Invalid prompt hash')
        require(len(item['token_ids']) == item['token_count'] <= 4096 - OUTPUT - 3, 'Unexpected prompt length')
    return bundle, {r['id']: r for r in records}


def plan(pairs, prompts):
    require(1 <= pairs <= 4 and 1 <= prompts <= 24, 'Bounds are 1..4 pairs and 1..24 prompts')
    source, records = read_inputs()
    ids = [f'{c}-{i:02d}' for i in range(1, 13) for c in CATEGORIES][:prompts]
    runs = []
    for pair, order in enumerate(ORDERS[:pairs], 1):
        sequence = ids.copy()
        random.Random(SEED + pair - 1).shuffle(sequence)
        for period, mode in enumerate(order, 1):
            runs.append(dict(pair=pair, period=period, mode=mode, order=order, prompt_ids=sequence))
    warmups = [r['id'] for r in records.values() if r['warmup']]
    return dict(protocol='paired-eagle3-v1', prepared_inputs=source, bundle_sha256=BUNDLE_SHA,
                program_sha256=sha_file(HERE), seed=SEED, settings=ENGINE, sampling=SAMPLING,
                treatments={'A':'vanilla','B':'eagle3 K=3'}, pairs=pairs, prompts=prompts,
                full_design=pairs == 4 and prompts == 24, warmup_ids=warmups,
                runs=runs, measured_requests=len(runs)*prompts, warmup_requests=len(runs)*len(warmups),
                inputs=[{k:v for k,v in records[i].items() if k != 'token_ids'} for i in ids + warmups])


def validate_weights(target, draft):
    for kind, folder in [('target',target), ('draft',draft)]:
        expected = FILES[kind]
        shards = {f.name for f in folder.glob('*.safetensors')}
        require(shards == {f for f in expected if f.endswith('.safetensors')}, f'{kind} shard set differs from frozen snapshot')
        for name, sha in expected.items():
            path = folder/name
            require(path.is_file() and sha_file(path) == sha, f'Unexpected {kind} asset: {name}')
            print('Verified', kind, name, flush=True)


def counters(llm):
    # Actual cumulative vLLM metrics. Never substitute token-position agreement.
    names = ('num_drafts','num_draft_tokens','num_accepted_tokens')
    try:
        values = llm.get_metrics()
    except (AttributeError, NotImplementedError, AssertionError, RuntimeError):
        return None
    out = {}
    for name in names:
        entries = [m.value for m in values if m.name == 'vllm:spec_decode_' + name]
        if len(entries) != 1:
            return None
        out[name] = int(entries[0])
    return out


def worker(args):
    import torch
    from vllm import LLM, SamplingParams
    out = args.out
    config = json.loads((out/'protocol.json').read_text())
    require(config['program_sha256'] == sha_file(HERE), 'Program changed after launch')
    block = config['runs'][args.block]
    mode = block['mode']
    _, records = read_inputs()
    params = SamplingParams(**SAMPLING)
    spec = dict(method='eagle3',model=str(args.draft),num_speculative_tokens=3) if mode=='B' else None
    start = time.perf_counter()
    llm = LLM(model=str(args.target), speculative_config=spec, **ENGINE)
    cfg = llm.llm_engine.vllm_config
    actual_spec = cfg.speculative_config
    require(cfg.model_config.enforce_eager and str(cfg.model_config.dtype)=='torch.bfloat16', 'Runtime dtype or eager mode changed')
    require(not cfg.cache_config.enable_prefix_caching, 'Prefix caching is enabled')
    require(Path(cfg.model_config.model).resolve()==args.target, 'Wrong target model')
    if mode=='A':
        require(actual_spec is None, 'Control engine unexpectedly uses speculation')
    else:
        require(actual_spec is not None and actual_spec.method=='eagle3' and actual_spec.num_speculative_tokens==3,
                'EAGLE3 K3 is not effective')
        require(Path(actual_spec.model).resolve()==args.draft, 'Wrong draft model')
    meta = {key:block[key] for key in ('pair','period','mode','order')}
    emit(out/'engines.jsonl',dict(**meta, event='ready', time=utc(), pid=os.getpid(),
        torch_version=torch.__version__, torch_cuda=torch.version.cuda, startup_s=time.perf_counter()-start,
        dtype=str(cfg.model_config.dtype), max_model_len=cfg.model_config.max_model_len,
        prefix_cache=cfg.cache_config.enable_prefix_caching, eager=cfg.model_config.enforce_eager,
        method=actual_spec.method if actual_spec else 'vanilla',
        k=actual_spec.num_speculative_tokens if actual_spec else 0))
    for warmup, ids in [(True,config['warmup_ids']), (False,block['prompt_ids'])]:
        for position, prompt_id in enumerate(ids, 1):
            item = records[prompt_id]
            prompts = [{'prompt_token_ids': item['token_ids']}]
            before = counters(llm)
            # Blocking offline call, one request. Input preparation, hashing and disk I/O are excluded.
            t0 = time.perf_counter_ns()
            result = llm.generate(prompts, sampling_params=params, use_tqdm=False)
            elapsed = time.perf_counter_ns()-t0
            after = counters(llm)
            require(len(result)==1 and result[0].finished and len(result[0].outputs)==1, 'Unexpected response cardinality')
            output = result[0].outputs[0]
            ids_out = list(output.token_ids)
            require(len(ids_out)==OUTPUT and output.finish_reason=='length', 'Output violated the fixed-length rule')
            require(list(result[0].prompt_token_ids)==item['token_ids'], 'Engine prompt differs from frozen ID sequence')
            measurement = dict(**meta, id=prompt_id, category=item['category'], position=position,
                prompt_sha256=item['prompt_sha256'], input_token_sha256=item['token_sha256'],
                prompt_tokens=item['token_count'], output_tokens=len(ids_out), output_sha256=digest(ids_out),
                elapsed_ns=elapsed, finish=output.finish_reason, time=utc(),
                spec_counters={k:after[k]-before[k] for k in before} if before and after else None)
            emit(out/('warmups.jsonl' if warmup else 'measurements.jsonl'), measurement)
            if not warmup and (position==1 or position%4==0 or position==len(ids)):
                print(f"pair={block['pair']} mode={mode} request={position}/{len(ids)} seconds={elapsed*1e-9:.4f}",flush=True)
    emit(out/'engines.jsonl',dict(**meta,event='completed',time=utc()))


def launch(args):
    protocol = plan(args.max_pairs,args.max_prompts)
    require(not args.out.exists(), 'Use a new output directory. Previous results are immutable.')
    packages = {name:versions.version(name) for name in ('vllm','torch','transformers','tokenizers','triton')}
    require(packages['vllm'].split('+')[0]=='0.11.0', 'vLLM 0.11.0 required')
    require(packages['torch'].split('+')[0]=='2.8.0', 'torch 2.8.0 required')
    target, draft = args.target.resolve(),args.draft.resolve()
    validate_weights(target,draft)
    args.out.mkdir(parents=True)
    write(args.out/'protocol.json',protocol)
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).splitlines()
    write(args.out/'runtime.json',dict(packages=packages, python=platform.python_version(),
          platform=platform.platform(),gpu_inventory=gpu, files=FILES, started=utc(),
          environment=OFFLINE, visible_devices=os.getenv('CUDA_VISIBLE_DEVICES','default') if not os.getenv('CUDA_VISIBLE_DEVICES','').startswith('GPU-') else 'masked UUID'))
    for i, block in enumerate(protocol['runs']):
        print(f"Starting engine {i+1}/{len(protocol['runs'])} pair={block['pair']} mode={block['mode']}",flush=True)
        command = [sys.executable,str(HERE),'_worker','--target',str(target),'--draft',str(draft),
                   '--out',str(args.out.resolve()),'--block',str(i)]
        try:
            subprocess.run(command,check=True,env={**os.environ,**OFFLINE})
        except subprocess.CalledProcessError as e:
            write(args.out/'failure.json',dict(block=i,time=utc(),returncode=e.returncode))
            raise SystemExit('Worker failed. Preserved partial evidence. No fallback or automatic retries.')
    analyze(args.out)

def percentile(values, p):
    seq = sorted(values)
    index = p * (len(seq)-1)
    fraction = index - int(index)
    return seq[int(index)]*(1-fraction) + seq[math.ceil(index)]*fraction


def summarize(rows):
    seconds = [r['elapsed_ns']/1e9 for r in rows]
    answer = dict(n=len(rows), seconds=sum(seconds), mean_s=statistics.mean(seconds),
                  p50_s=statistics.median(seconds), p95_s=percentile(seconds,0.95),
                  generated_tokens=sum(r['output_tokens'] for r in rows),
                  tokens_per_s=sum(r['output_tokens'] for r in rows)/sum(seconds))
    counters = [r['spec_counters'] for r in rows]
    if all(counters):
        totals = {k:sum(m[k] for m in counters) for k in counters[0]}
        proposed = totals['num_draft_tokens']
        accepted = totals['num_accepted_tokens']
        require(0 <= accepted <= proposed, 'Invalid draft counters')
        answer['spec_counters'] = totals
        answer['engine_acceptance_fraction'] = accepted/proposed if proposed else None
    return answer


def compare(left,right):
    paired = list(zip(left,right,strict=True))
    require(all(a['id']==b['id'] and a['input_token_sha256']==b['input_token_sha256']
                for a,b in paired), 'Unmatched prompts')
    base, test = summarize(left),summarize(right)
    ratios = [a['elapsed_ns']/b['elapsed_ns'] for a,b in paired]
    mismatches = [dict(pair=a['pair'],id=a['id']) for a,b in paired if a['output_sha256']!=b['output_sha256']]
    return dict(first=base,second=test,latency_ratio=base['seconds']/test['seconds'],
                median_request_ratio=statistics.median(ratios),exact_token_matches=len(paired)-len(mismatches),
                exact_token_match_fraction=1-len(mismatches)/len(paired),mismatches=mismatches)


def paired_bootstrap(left,right,draws=10000):
    # Each resampled prompt carries both modes and all its repeat measurements.
    strata = collections.defaultdict(dict)
    for a,b in zip(left,right,strict=True):
        require(a['id']==b['id'], 'Unpaired bootstrap')
        unit = strata[a['category']].setdefault(a['id'],[0,0])
        unit[0] += a['elapsed_ns']
        unit[1] += b['elapsed_ns']
    if any(len(strata[c])<2 for c in CATEGORIES):
        return None
    groups = [list(strata[c].values()) for c in CATEGORIES]
    rng = random.Random(SEED)
    samples = []
    for _ in range(draws):
        values = [rng.choice(group) for group in groups for _ in group]
        samples.append(sum(t[0] for t in values)/sum(t[1] for t in values))
    return dict(method='paired prompt clusters stratified by task category, fixed repeat blocks',
                draws=draws, seed=SEED, lower=percentile(samples,0.025), upper=percentile(samples,0.975))


def analyze(out):
    def lines(name):
        return [json.loads(s) for s in (out/name).read_text().splitlines()]
    protocol = json.loads((out/'protocol.json').read_text())
    require(not (out/'failure.json').exists(), 'Failed run, do not aggregate')
    pairs = protocol['pairs']
    original = json.loads(json.dumps(plan(pairs,protocol['prompts'])))
    require(protocol==original,'Protocol, script, or input mismatch. Use the exact study.py from execution.')
    engines = lines('engines.jsonl')
    runs = protocol['runs']
    require(len(engines)==2*len(runs), 'Incomplete process evidence')
    for i,block in enumerate(runs):
        start,end=engines[2*i:2*i+2]
        require(start['event']=='ready' and end['event']=='completed' and
                all(start[k]==end[k]==block[k] for k in ('pair','period','mode','order')),
                'Process order mismatch')
        expect_spec = block['mode']=='B'
        require(start['k']==(3 if expect_spec else 0) and start['method']==('eagle3' if expect_spec else 'vanilla')
                and start['eager'] and not start['prefix_cache'] and start['dtype']=='torch.bfloat16'
                and start['max_model_len']==4096, 'Engine mismatch')
    prompts = {r['id']:r for r in protocol['inputs']}
    def validate(rows,warmup):
        expected = [(run, i, pid) for run in runs for i,pid in enumerate(
            protocol['warmup_ids'] if warmup else run['prompt_ids'],1)]
        require(len(rows)==len(expected),'Incomplete or duplicate requests')
        for r,(run,i,pid) in zip(rows,expected):
            p = prompts[pid]
            require(all(r[k]==run[k] for k in ('pair','period','order','mode')) and r['position']==i and r['id']==pid,
                    'Request order mismatch')
            require(r['prompt_sha256']==p['prompt_sha256'] and r['input_token_sha256']==p['token_sha256']
                    and r['category']==p['category'] and r['prompt_tokens']==p['token_count'], 'Prompt metadata mismatch')
            require(r['output_tokens']==OUTPUT and r['finish']=='length' and r['elapsed_ns']>0
                    and len(bytes.fromhex(r['output_sha256']))==32, 'Invalid measurement')
    rows = lines('measurements.jsonl')
    validate(rows,False)
    validate(lines('warmups.jsonl'),True)
    modes = {mode: [r for r in rows if r['mode']==mode] for mode in 'AB'}
    left,right = modes['A'],modes['B']
    result = dict(
        full_design=protocol['full_design'], pairs=pairs, prompts=protocol['prompts'],
        measured_requests=len(rows), excluded_warmups=protocol['warmup_requests'],
        ratio_definition='sum(vanilla wall ns) / sum(EAGLE3 wall ns), fixed 128 generated tokens',
        overall=compare(left,right), bootstrap95=paired_bootstrap(left,right),
        by_category={}, by_pair=[], by_order={})
    for category in CATEGORIES:
        a,b=([r for r in data if r['category']==category] for data in (left,right))
        if a:
            result['by_category'][category]=compare(a,b)
    for pair in range(1,pairs+1):
        a,b=([r for r in data if r['pair']==pair] for data in (left,right))
        result['by_pair'].append(dict(pair=pair,order=ORDERS[pair-1],**compare(a,b)))
    for order in ('AB','BA'):
        a,b=([r for r in data if r['order']==order] for data in (left,right))
        if a:
            result['by_order'][order]=compare(a,b)
    result['vanilla_control_1_over_2'] = None
    if pairs>=2:
        a,b=(sorted((r for r in left if r['pair']==p),key=lambda r:r['id']) for p in (1,2))
        result['vanilla_control_1_over_2']=compare(a,b)
    result['per_mode_stability']={}
    for mode in 'AB':
        tokens = collections.defaultdict(set)
        for r in modes[mode]:
            tokens[r['id']].add(r['output_sha256'])
        result['per_mode_stability'][mode] = sorted(key for key,value in tokens.items() if len(value)>1)
    result['limits'] = [
        'Greedy fixed-length offline requests on the observed environment, including prefill and host submission.',
        'Conditional prompt bootstrap only. Repeats are not independent prompts or device replications.',
        'Timing ratios include all requests, even token mismatches. Exact matches do not establish answer quality.',
        'The first and second vanilla blocks are a descriptive noise check, not additional trials.'
    ]
    result['input_evidence_sha256']={f:sha_file(out/f) for f in (
        'protocol.json','engines.jsonl','measurements.jsonl','warmups.jsonl','runtime.json')}
    write(out/'summary.json',result)
    print(json.dumps({key:result[key] for key in ('full_design','measured_requests','overall','bootstrap95')},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for mode in ('plan','run','_worker','analyze'):
        command = sub.add_parser(mode)
        if mode in ('run','plan'):
            command.add_argument('--max-pairs',type=int,default=4)
            command.add_argument('--max-prompts',type=int,default=24)
        if mode in ('run','_worker'):
            command.add_argument('--target',type=Path,required=True)
            command.add_argument('--draft',type=Path,required=True)
        if mode!='plan':
            command.add_argument('--out',type=Path,required=True)
        if mode=='_worker':
            command.add_argument('--block',type=int,required=True)
    args=parser.parse_args()
    if args.action=='plan':
        print(json.dumps(plan(args.max_pairs,args.max_prompts),indent=2))
    elif args.action=='run':
        launch(args)
    elif args.action=='analyze':
        analyze(args.out)
    else:
        worker(args)


if __name__=='__main__':
    main()
