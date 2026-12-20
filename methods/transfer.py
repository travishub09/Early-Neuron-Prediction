"""Transfer evaluation functions for the pinned original decoder. No allocation or CLI."""
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def put(path, data):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def bind(inputs, spec, tok, job, part):
    task, model = job['task'], job['model']
    path = inputs/f'{task}-{part}.jsonl'
    meta = spec['tasks'][task][part]
    if digest(path) != meta['sha256']:
        raise ValueError('prompt file hash')
    rows = list(map(json.loads,path.read_text().splitlines()))
    if len(rows)!=len(meta['questions']) or {r['id']:r['document_sha256'] for r in rows} != meta['questions']:
        raise ValueError('question ID or partition mismatch')
    for r in rows:
        r['prompt_ids'] = (tok.encode(r['prompt'],add_special_tokens=False) if model=='qwen'
                           else tok.encode(r['prompt']))
        # Historical generator also runs GSM8K scoring. No answers are supplied to that scorer.
        r['gold'] = ''
    raw=json.dumps([r['prompt_ids'] for r in rows]).encode()
    if hashlib.sha256(raw).hexdigest()!=meta['tokens'][model]['sha256']:
        raise ValueError('tokenizer or prompt mismatch')
    return rows


def fit_shift(target, measure):
    trials=[]
    lo=hi=None
    shift=0.
    for i in range(12):
        stats=measure(i,shift)
        trials.append(dict(shift=shift,**stats))
        if abs(stats['retention']-target)<=.005:
            break
        if stats['retention']>target:
            lo=shift
        else:
            hi=shift
        if lo is not None and hi is not None:
            shift=(lo+hi)/2
        elif lo is not None:
            shift+=.5*2**min(i,4)
        else:
            shift-=.5*2**min(i,4)
    return min(trials,key=lambda r:abs(r['retention']-target))['shift'],trials


def run(out, job, policies, tok, inputs, spec, weights=None, expected_sha=None):
    """Accept an already verified policy bundle from the original per-family model loader."""
    import torch
    from safetensors.torch import load_file
    from nt50_task_calibration import totals, evaluate
    import teal_gsm8k as teal
    from original_downstream import reasoning
    from teal_gsm8k_policy import MagnitudePolicy
    if any((out/name).exists() for name in ['fit','scores','frozen.json','confirm','confirmation.json']):
        raise ValueError('fresh attempt required, preserve previous evidence')
    if job['batch']!=4 or job['max_tokens']!=512:
        raise ValueError('non-reference execution')
    target=job['target']
    arm=job['arm']
    frozen=out/'frozen.json'
    def sample(part):
        return bind(inputs,spec,tok,job,part)
    with torch.inference_mode():
        dense=policies['dense']
        if arm=='teal':
            policy=MagnitudePolicy(dense)
            fit=sample('fit')
            group=sorted(fit,key=lambda r:(len(r['prompt_ids']),r['id']))[:4]
            device=next(policy.model.parameters()).device
            policy.cutoffs=torch.full((len(policy.projections),),-1.,device=device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a=reasoning.generate(dense,group,tok,8)
                b=reasoning.generate(policy,group,tok,8)
            parity=([r['tokens'] for r in a]==[r['tokens'] for r in b] and
                    all(r['kept_sum']==r['scored_executions'] for r in b))
            put(out/'dense-parity.json',dict(passed=parity,documents=[r['document'] for r in a],
                dense=[r['tokens'] for r in a], all_kept=[r['tokens'] for r in b]))
            if not parity:
                raise ValueError('TEAL all-keep parity failed')
            fitted=teal.fit(out,policy,tok,fit,target)
            put(frozen,fitted)
            teal.set_cutoffs(policy,fitted['cutoffs'])
        elif arm in ('general','math'):
            if not expected_sha or digest(Path(weights))!=expected_sha:
                raise ValueError('adapted weights')
            policy=policies['nt50']
            policy.planner.load_state_dict(load_file(str(weights),device='cuda'),strict=True)
            policy.planner.eval()
            fit=sample('fit')
            base=policy.offsets.clone()
            def measure(i,shift):
                policy.offsets=base+shift
                folder=out/'fit'/f'trial-{i:02}'
                stats=totals(evaluate(policy,tok,fit,folder,'gsm8k'),'gsm8k')
                put(folder/'measurement.json',dict(shift=shift,**stats))
                return stats
            shift,trials=fit_shift(target,measure)
            put(out/'trials.json',trials)
            policy.offsets=base+shift
            put(frozen,dict(target=target,shift=shift,offsets=policy.offsets.tolist(),weights=expected_sha))
        elif arm=='dense':
            policy=dense
            put(frozen,dict(dense=True))
        else:
            raise ValueError(arm)
        lock=digest(frozen)
        if arm!='dense':
            check=totals(evaluate(policy,tok,sample('confirm'),out/'confirm','gsm8k'),'gsm8k')
            put(out/'confirmation.json',dict(**check,frozen_sha256=lock))
            if not .45<=check['retention']<=.55:
                put(out/'decision.json',dict(reason='Confirmation outside 45–55%, test withheld'))
                raise ValueError('confirmation failed')
        if digest(frozen)!=lock:
            raise ValueError('policy changed')
        rows=evaluate(policy,tok,sample('test'),out/'scores','gsm8k')
        if digest(frozen)!=lock:
            raise ValueError('policy changed during test')
        put(out/'generation.json',dict(**totals(rows,'gsm8k'),frozen_sha256=lock,
            protocol=job,ignore_legacy_gsm8k_scoring=True,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
