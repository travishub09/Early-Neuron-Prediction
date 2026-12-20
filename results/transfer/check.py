"""Recompute reported intervals on saved observations. Python 3 and NumPy only."""
from pathlib import Path
import gzip,json,math
from analysis import report
from text_summary import paired

ROOT=Path(__file__).resolve().parent
def equal(a,b,loc):
    if isinstance(b,dict):
        for k,v in b.items():
            equal(a[k],v,loc+'/'+k)
    elif isinstance(b,(tuple,list)):
        if len(a)!=len(b):raise ValueError(loc)
        for i,v in enumerate(b):equal(a[i],v,loc+'/'+str(i))
    elif isinstance(b,(int,float)) and not isinstance(b,bool):
        if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):raise ValueError((loc,a,b))
    elif a!=b:raise ValueError((loc,a,b))
def read(file):
    return json.loads(file.read_text())
def main():
    manifest=read(ROOT/'data/partitions.json')
    for model in ('qwen','smollm3'):
        for task in ('gsm8k','svamp','math500','text'):
            name=model+'-'+task
            arms=json.loads(gzip.decompress((ROOT/'data'/(name+'.json.gz')).read_bytes()))
            suffix='-paired' if task in ('gsm8k','text') else '-audit'
            saved=read(ROOT/'estimates'/(name+suffix+'.json'))
            if task=='text':
                equal(saved,paired(arms),name)
            else:
                if sorted(arms)!=sorted(saved['arms']):raise ValueError(name)
                if task=='gsm8k':
                    ref={r['id']:r['document'] for r in arms['dense']}
                else:
                    ref=manifest['tasks'][task]['test']['questions']
                for label,rs in arms.items():
                    for r in rs:r['task']=task
                    if task!='gsm8k':
                        equal(saved['arms'][label],dict(correct=sum(x['accuracy'] for x in rs),
                            parse_failures=sum(x['method'] in ('unparsed','symbolic_parse_failed') for x in rs),
                            length_caps=sum(x['stop_reason']=='length' for x in rs)),name+'/'+label)
                result=report(arms,ref,task)
                if ('seeds' in result)!=('seeds' in saved):raise ValueError(name)
                equal(saved,result,name)
            print(name,'verified')
if __name__=='__main__':main()
