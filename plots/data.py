from pathlib import Path
import json, math
root=Path(__file__).resolve().parents[1]
repo=root/'results/base'
a=json.loads((repo/'paper/measurements.json').read_text())
models=['mistral','qwen','smollm3']
names=['Mistral-7B','Qwen3-1.7B','SmolLM3-3B']
data={};meta={}
def num(v):return f'{v:.2f}'
def get(table,arm,metric,idx=0):
 rows=[(i,x) for i,x in enumerate(a) if x['section'].split()[1]==str(table) and x['arm']==arm and x['metric']==metric]
 i,x=rows[idx]
 if '(derived)' not in x['metric']:
  v=json.loads((repo/x['source']).read_text())
  for p in x['pointer'][1:].split('/'):v=v[int(p)] if isinstance(v,list) else v[p]
  assert math.isclose(v*x['multiplier'],x['value'],abs_tol=1e-8)
 return x['value']
for task,n in [('gsm8k',1319),('mmlu',14042)]:
 for m in models:
  ident=m+' '+task
  k=m+'_'+task
  r=data[k]={}
  for typ in ['dense','nt50','calibrated']:
   if task=='mmlu' and m=='qwen' and typ=='calibrated':continue
   rec=ident+' '+typ
   x=get(8,rec,'accuracy')
   y=100.0 if typ=='dense' else get(8,rec,'retention')
   obs=[json.loads(z) for z in (repo/'baseline/reasoning'/m/task/(typ+'.jsonl')).read_text().splitlines()]
   assert len(obs)==len({o['id'] for o in obs})==n
   assert abs(x-100*sum(o['accuracy'] for o in obs)/n)<1e-6
   assert abs(y-100*sum(o['kept_sum'] for o in obs)/sum(o['scored_executions'] for o in obs))<1e-5
   r[typ]=[x,y]
   if typ=='dense':continue
h=data['hellaswag']={}
for label in ['dense','planner-50','planner-40','planner-30','planner-20','griffin-50','griffin-40','neuro-50','neuro-40']:
 h[label]=[get(5,label,k) for k in ['accuracy_normalized','suffix_kept']]
print('Verified calibration inputs')
