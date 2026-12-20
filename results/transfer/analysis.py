"""Paired inference within one fixed model, task and evaluation protocol."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np

SEEDS = (20261203, 20261216, 20261217)
DRAWS = 10000


def boot(values, draws=DRAWS):
    # Every column uses the same resampled questions, including the three paired seed gaps.
    rng = np.random.default_rng(20261202)
    n = len(values)
    return np.concatenate([values[rng.integers(n, size=(min(64, draws-i), n))].mean(1)
                           for i in range(0, draws, 64)])


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def summary(vec):
    return dict(individual=vec.tolist(), mean=float(vec.mean()), sample_sd=float(vec.std(ddof=1)))


def report(arms, expected, task, draws=DRAWS):
    names = sorted(arms)
    ids = sorted(expected)
    if not ids or len(set(expected.values())) != len(ids):
        raise ValueError('invalid expected IDs')
    columns = []
    for name in names:
        rows = arms[name]
        by_id = {r['id']:r for r in rows}
        if len(by_id)!=len(rows) or set(by_id)!=set(expected):
            raise ValueError('missing or duplicate question')
        col = []
        for i in ids:
            r = by_id[i]
            n, k = r['scored_executions'], r['kept_sum']
            if (r['document'] != expected[i] or r['task'] != task or r['accuracy'] not in (0,1)
                    or not isinstance(n,int) or not 1<=n<=512 or not 0<=k<=n):
                raise ValueError('mismatched task, document, score or retention')
            col.append([100*r['accuracy'],100*k,n])
        columns.append(col)
    values = np.array(columns,dtype=float).transpose(1,0,2)
    avg = values.mean(0)
    reps = boot(values,draws)
    acc, ret = avg[:,0], avg[:,1]/avg[:,2]
    out = dict(task=task, questions=len(ids), draws=draws, bootstrap_seed=20261202, arms={}, contrasts={})
    for i,name in enumerate(names):
        out['arms'][name] = dict(accuracy_pct=acc[i], accuracy_ci95=interval(reps[:,i,0]),
            retention_pct=ret[i], retention_ci95=interval(reps[:,i,1]/reps[:,i,2]))
    for a,b in itertools.permutations(names,2):
        if a=='dense' or (a=='teal' and b!='dense'):
            continue
        if b not in ('dense','teal','calibrated') and not (a.startswith('math-') and b==a.replace('math-','general-')):
            continue
        i,j = names.index(a),names.index(b)
        gap = values[:,i,0]-values[:,j,0]
        out['contrasts'][a+' minus '+b] = dict(delta_pp=acc[i]-acc[j],
            ci95=interval(reps[:,i,0]-reps[:,j,0]), wins=int(sum(gap>0)), losses=int(sum(gap<0)),
            retention_gap_pp=ret[i]-ret[j], matched=None if b=='dense' else bool(abs(ret[i]-ret[j])<=1+1e-10))
    if all(f'{a}-{s}' in names for a in ('math','general') for s in SEEDS):
        m,g = [[names.index(f'{a}-{s}') for s in SEEDS] for a in ('math','general')]
        delta = (reps[:,m,0]-reps[:,g,0]).mean(1)
        out['seeds'] = dict(order=SEEDS, math_pct=summary(acc[m]), general_pct=summary(acc[g]),
            math_retention_pct=summary(ret[m]), general_retention_pct=summary(ret[g]),
            math_minus_general_pp=summary(acc[m]-acc[g]), paired_question_ci95=interval(delta),
            all_pairs_matched=bool(np.all(np.abs(ret[m]-ret[g])<=1+1e-10)),
            scope='Question sampling conditional on fixed adaptation seeds. SD across three seeds is descriptive.')
    return out


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('collection',type=Path)
    p.add_argument('model',choices=['qwen','smollm3'])
    p.add_argument('task',choices=['svamp','math500'])
    args=p.parse_args()
    spec=json.loads((args.collection/'matrix.json').read_text())
    question_map=json.loads((args.collection/'partitions.json').read_text())['tasks'][args.task]['test']['questions']
    arms={}
    for name,job in spec['transfer'].items():
        if job['model']==args.model and job['task']==args.task:
            f=args.collection/'runs'/name/'graded.jsonl'
            arms[job['label']]=list(map(json.loads,f.read_text().splitlines()))
    print(json.dumps(dict(model=args.model, **report(arms,question_map,args.task)),indent=2))
