"""Teacher-forced text quality. Paired stratified bootstrap over the original documents."""
import json
from pathlib import Path
import numpy as np
from analysis import interval, summary, SEEDS, DRAWS


def paired(arms,draws=DRAWS):
    domains={}
    ref={r['document']:r for r in arms['nt50']}
    if not ref or len(ref)!=len(arms['nt50']):
        raise ValueError('Invalid parent document set')
    for i,k in enumerate(sorted(ref)):
        domains.setdefault(ref[k]['domain'],[]).append(i)
    mats={}
    for name,rows in arms.items():
        data={r['document']:r for r in rows}
        if set(ref)!=set(data) or len(data)!=len(rows):
            raise ValueError('Incomplete or duplicate documents')
        values=[]
        for k in sorted(ref):
            r=data[k]
            if r['domain']!=ref[k]['domain'] or r['tokens']!=ref[k]['tokens'] or r['tokens']<=0:
                raise ValueError('Mismatched document domain or token window')
            values.append([r['tokens'],r['teacher_nll'],r['student_nll'],r['kl'],
                           r['top1_agreement'],r['tokens']*r['routed_kept']])
        mats[name]=np.asarray(values)
        if not np.isfinite(mats[name]).all():
            raise ValueError('Nonfinite metric')
    rng=np.random.default_rng(20261202)
    groups={d:rng.choice(idx,(draws,len(idx))) for d,idx in sorted(domains.items())}
    groups['overall']=np.concatenate(list(groups.values()),axis=1)
    output={}
    for group,index in groups.items():
        ids=domains.get(group,list(range(len(ref))))
        samples={}
        for name,mat in mats.items():
            t,teacher,student,kl,top1,kept=np.vstack([mat[ids].sum(0),mat[index].sum(1)]).T
            samples[name]=dict(dense_ppl=np.exp(teacher/t),student_ppl=np.exp(student/t),
                relative_increase=np.expm1((student-teacher)/t),kl_nats=kl/t,agreement=top1/t,retention=kept/t)
        results={}
        def reduce(values):
            return {k:dict(value=v[0],ci95=interval(v[1:])) for k,v in values.items()}
        for name,s in samples.items():
            results[name]=reduce(s)
        for name in list(samples):
            if name=='nt50':
                continue
            for other in ['nt50']+([name.replace('math-','general-')] if name.startswith('math-') else []):
                results[name+' minus '+other]=reduce({k:v-samples[other][k] for k,v in samples[name].items()})
        seed_stats={}
        for pattern in ['math-{}','general-{}','math-{0} minus general-{0}']:
            keys=[pattern.format(s) for s in SEEDS]
            if all(k in results for k in keys):
                seed_stats[pattern.format('seed')]={m:summary(np.array([results[k][m]['value'] for k in keys]))
                                                     for m in results[keys[0]]}
        output[group]=dict(documents=len(ids),metrics=results,across_seeds=seed_stats)
    return dict(seed_order=SEEDS,resamples=draws,bootstrap_seed=20261202,groups=output)


def collect(collection,archive,model):
    prior=archive/'results/planner--math-adaptation-v1'
    arms={'nt50':json.loads((prior/(model+'-ppl-baseline.json')).read_text())}
    if len(arms['nt50'])!=63:
        raise ValueError('wrong reference protocol')
    for seed in SEEDS:
        for arm in ['math','general']:
            first=seed==SEEDS[0]
            path=(prior if first else collection)/'runs'/(f'{model}-{arm}'+('' if first else f'-{seed}'))
            if json.loads((path/'completion.json').read_text())['status']!='complete':
                raise ValueError('incomplete run')
            arms[f'{arm}-{seed}']=json.loads((path/'text-evaluation-documents.json').read_text())
    return paired(arms)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('collection',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('model',choices=['qwen','smollm3'])
    print(json.dumps(collect(**vars(p.parse_args())),indent=2,allow_nan=False))
