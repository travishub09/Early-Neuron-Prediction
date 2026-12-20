"""Reference excerpts for fixed-target and depth-specific adaptation. See methods/README.md for inputs."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import gc,hashlib,json,math,os,platform,sys,time
from importlib.metadata import version
import numpy as np
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from scripts import planner_experiment as pe
from scripts.commit_depth_experiment import HybridPolicy
from scripts.sparsity_depth_inputs import load_samples
from pathpred.budget_calibration import calibrate_threshold
from pathpred.planner_route import planner_route
from historical_task import choice,reasoning
from original_downstream import read,put,digest
from nt50_task_calibration import rows,totals
from teal_gsm8k_policy import MagnitudePolicy
import teal_gsm8k as teal
import math_adaptation as ma



ROOT=Path(__file__).resolve().parents[1]
I=ROOT/'four/inputs'
D=ROOT/'results/qwen--commit-depth-v1/inputs'
W={}  # Supply local checkpoint metadata when using these routines.
setattr(ma,'ROOT',I)

def verified(path,h):
    if digest(path)!=h: raise ValueError('Input hash mismatch: '+str(path))
    return path

def weight(key):
    a=W[key]
    return verified(Path(a['remote']) if 'remote' in a else ROOT/'weights'/(key+'.safetensors'),a['sha256'])

def load_planner(key,c):
    rec=W[key]
    settings=dict(c,commit_depth=rec['depth'],previous_path=rec['history'],fixed_suffix=False)
    p=pe.planner('autoregressive',settings)
    p.load_state_dict(load_file(str(weight(key)),device='cuda'),strict=True)
    if 'prefix' in rec:p.prefix_cutoffs.copy_(p.prefix_cutoffs.new_tensor(rec['prefix']))
    return p.eval()

def policy(model,ctrl,q,p,offsets):
    return HybridPolicy(model,ctrl,'planner',planner=p,q=q,keep=.5,offsets=q.new_tensor(offsets))

@torch.no_grad()
def gsm_profile(model,ctrl,ref):
    # Only fit questions. Dense prefill to penultimate prompt token, then fixed
    # reference inputs. Each cutoff is computed after applying earlier cutoffs.
    selected=sorted(ref,key=lambda v:(len(v['prompt_ids']),v['document']))[:4]
    prefix=[v['prompt_ids'][:-1] for v in selected]
    answers=[[v['prompt_ids'][-1]]+v['continuation'][:-1] for v in selected]
    ids=torch.zeros(4,max(map(len,prefix)),dtype=torch.long,device='cuda')
    valid=torch.zeros_like(ids,dtype=torch.bool)
    for j,seq in enumerate(prefix):
        ids[j,-len(seq):]=torch.tensor(seq,device='cuda');valid[j,-len(seq):]=True
    follow=torch.zeros(4,max(map(len,answers)),dtype=torch.long,device='cuda')
    mask=torch.zeros_like(follow,dtype=torch.bool)
    for j,seq in enumerate(answers):
        follow[j,:len(seq)]=torch.tensor(seq,device='cuda');mask[j,:len(seq)]=True
    cuts=[]
    with ctrl.use_gates(),ExitStack() as hooks:
        cache=model.model(ids,attention_mask=valid,position_ids=(valid.long().cumsum(-1)-1).clamp_min(0),use_cache=True).past_key_values
        for layer in range(2,28):
            def fit(module,args,l=layer):
                a=args[0].float().abs();values=a[mask].flatten()
                threshold=values.kthvalue((values.numel()+1)//2).values
                cuts.append(float(threshold))
                ctrl.state.gates[l,'mlp']=a>threshold
            hooks.callback(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(fit).remove)
        v=torch.cat([valid,mask],1)
        model.model(follow,attention_mask=v,position_ids=(v.long().cumsum(-1)-1)[:,-mask.size(1):],past_key_values=cache,use_cache=True)
    assert len(cuts)==26
    return dict(cuts=cuts,documents=[v['document'] for v in selected],positions=int(mask.sum()))

class Track(HybridPolicy):
    def reset(self):
        super().reset()
        self.track=[]
    def masks(self):
        x=super().masks()
        self.track.append(torch.stack([x[:,:14].float().mean((1,2)),x[:,14:].float().mean((1,2))],1))
        return x

@torch.inference_mode()
def generate(pol,tok,items,path,segment=False):
    path.mkdir(parents=True,exist_ok=False)
    data=[]
    ordered=sorted(items,key=lambda r:(len(r['prompt_ids']),r['id']))
    for i in range(0,len(ordered),4):
        group=ordered[i:i+4]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            batch=reasoning.generate(pol,group,tok,512)
        assert [r['document'] for r in batch]==[r['document_sha256'] for r in group]
        if segment:
            x=torch.stack(pol.track).double().cpu()
            for j,r in enumerate(batch):
                n=r['scored_executions']
                a,b=x[:n,j].sum(0).tolist()
                r.update(prefix_sum=a,suffix_sum=b)
                assert abs((a*14+b*12)/26-r['kept_sum'])<.005
        put(path/f'batch-{i:05}.json',batch)
        data.extend(batch)
        if i%80==0:print(str(path.relative_to(ROOT)),i+len(batch),flush=True)
    return data

def summary(data,fixed=False):
    v=totals(data,'gsm8k')
    if fixed:
        for part in ['prefix','suffix']:
            v[part+'_retention']=sum(x[part+'_sum'] for x in data)/v['executions']
    return v

@torch.inference_mode()
def evaluate_gsm(model,ctrl,q,p,offsets,tok,r,c,sets):
    fixed=c.get('fixed_suffix',False)
    pol=Track(model,ctrl,'planner',planner=p,q=q,keep=.5,offsets=q.new_tensor(offsets))
    if fixed:
        profile=read(r.parent/'controls/gsm-profile.json')
        base=q.new_tensor(profile['cuts'][:p.config.dense_prefix-2])
    else:
        base=p.prefix_cutoffs.clone()
    trials=[]
    def apply(shift):
        cuts=base*math.exp(shift)
        if fixed:cuts[:14]=base[:14]
        p.prefix_cutoffs.copy_(cuts)
        pol.offsets=q.new_tensor(offsets)+shift
    def measure(shift):
        apply(shift)
        got=generate(pol,tok,sets['fit'],r/'fit'/f'trial-{len(trials):02}',fixed)
        v=summary(got,fixed)
        trials.append(dict(shift=shift,**v));put(r/'trials.json',trials)
        return v['suffix_retention' if fixed else 'retention']
    fitted=calibrate_threshold(measure,.50,max_evaluations=16,tolerance=.005,strict=False)
    apply(fitted['shift'])
    put(r/'frozen.json',dict(**fitted,offsets=pol.offsets.tolist(),observed_cutoffs=p.prefix_cutoffs.tolist()))
    lock=digest(r/'frozen.json')
    confirm=summary(generate(pol,tok,sets['confirm'],r/'confirmation',fixed),fixed)
    put(r/'confirmation.json',dict(**confirm,frozen_sha256=lock))
    if not .45<=confirm['suffix_retention' if fixed else 'retention']<=.55:
        put(r/'decision.json',dict(reason='Confirmation outside 45–55%, test withheld'))
        raise ValueError('confirmation withheld')
    out=generate(pol,tok,sets['test'],r/'scores',fixed)
    assert digest(r/'frozen.json')==lock and len(out)==1319
    ref={v['document']:v for v in map(json.loads,(D/'dense.jsonl').read_text().splitlines())}
    assert all(ref[x['document']]['gold']==x['gold'] for x in out)
    diff=np.array([x['accuracy']-ref[x['document']]['accuracy'] for x in sorted(out,key=lambda x:x['id'])])
    draws=np.random.default_rng(20261202).integers(0,len(diff),(2000,len(diff)))
    put(r/'gsm8k-summary.json',dict(**summary(out,fixed),correct=sum(v['accuracy'] for v in out),difference_vs_dense=float(diff.mean()),paired_ci95=np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),frozen_sha256=lock))

@torch.inference_mode()
def text_eval(model,ctrl,q,p,offsets,r,c):
    corpus,_,test=pe.selections()
    _,meta=pe.data('data/stage3-corpus-v1')
    valid=pe.select_documents(meta,'validation',8,{'seed':20261111,'minimum_sequence_length':128})
    for label,samples in [('test',test),('validation',valid)]:
        assert [x['document_sha256'] for x in samples]==[x['document_sha256'] for x in read(D/(label+'-documents.json'))]
    new=pe.calibrate(model,ctrl,p,q,offsets,corpus,valid,.5,r/'text-threshold.json',c)
    pe.evaluate(model,ctrl,p,q,new,corpus,test,.5,r/'text-evaluation.json',c)

def final_weight(r):
    r.mkdir(exist_ok=True,parents=True)
    return r/'planner.safetensors'

def tune(pol,r,c,arm):
    spec=dict(architecture_config=c,seed=c['adaptation_seed'],counts=read(I/'adaptation.json')['counts'],model='qwen')
    data=rows(I/'qwen-math.jsonl.gz')
    assert [x['doc'] for x in data]==read(I/'split.json')['train']
    if arm=='general':data=ma.general_inputs(data,c,[len(x['ids']) for x in data],spec['seed'],r)
    ma.train(r,pol,data,spec,final_weight(r/'weights'))
    info=read(r/'training.json')
    assert info['backbone_frozen'] and info['sha256']==digest(r/'weights/planner.safetensors')
    put(r/'speed.json',dict(training_tokens_per_second=info['tokens']/info['seconds_in_final_session']))
    pol.planner.eval();gc.collect();torch.cuda.empty_cache()
