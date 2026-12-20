"""Single threshold shift. Confirmation never influences the threshold search."""
def search(measure, max_trials=20):
    shift,lo,hi=0.,None,None
    for i in range(max_trials):
        r=measure(shift)
        if .495<=r<=.505:return shift
        if r>.5:lo=shift
        else:hi=shift
        if lo is None or hi is None:
            shift=(.5 if lo is not None else -.5) if i==0 else shift*2
        else:
            assert lo<hi
            shift=(lo+hi)/2
    return None

def calibrate(nt,tok,C,cfg,read,save,sha,check_time):
    import torch
    import original_downstream as od
    from nt50_task_calibration import encode,totals,interval
    start=nt.offsets.clone()
    parts=read(C/'partitions.json')
    assert parts['disjoint'] and not set(parts['fit'])&set(parts['confirm'])
    assert not set(parts['test'])&(set(parts['fit'])|set(parts['confirm']))
    samples={}
    for k in ('fit','confirm'):
        p=C/(k+'.json')
        assert sha(p)==cfg['study_inputs'][k]
        rows=read(p)
        assert [r['document_sha256'] for r in rows]==parts[k] and len(rows)==cfg['study_inputs']['n_'+k]
        encode(tok,rows,'mmlu')
        assert all(len(r['prompt_ids'])==r['length'] and r['prompt_ids'][-1]==28747 and r['gold']==-1 for r in rows)
        samples[k]=sorted(rows,key=lambda r:(len(r['prompt_ids']),r['id']))
    def measure(k,name):
        rows=samples[k]
        records=[]
        for i in range(0,len(rows),4):
            check_time()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                out,=od.process('mmlu',nt,tok,rows[i:i+4],set(),4)
            assert [r['document'] for r in out]==[r['document_sha256'] for r in rows[i:i+4]]
            records.extend(out)
        save(C/(name+'.json'),[dict(id=r['id'],retention=r['kept_sum']) for r in records])
        return totals(records,'mmlu'),records
    trials=[]
    def fit(shift):
        nt.offsets=start+shift
        stats,_=measure('fit','trial-%02d'%len(trials))
        trials.append(dict(shift=shift,**stats))
        save(C/'trials.json',trials)
        print('Fit',trials[-1],flush=True)
        return stats['retention']
    shift=search(fit,cfg['followup']['max_trials'])
    if shift is None:
        save(C/'decision.json',dict(status='withheld',reason='No acceptable fit'))
        return False
    save(C/'frozen.json',dict(shift=shift,offsets=nt.offsets.tolist(),shipped_offsets=start.tolist(),checkpoint_sha256=cfg['budgets']['50']['sha256']))
    lock=sha(C/'frozen.json')
    stats,rec=measure('confirm','confirm-retentions')
    ok=.48<=stats['retention']<=.52
    save(C/'confirmation.json',dict(**stats,passed=ok,frozen_sha256=lock,ci95=interval([r['kept_sum'] for r in rec],[1]*len(rec))))
    assert sha(C/'frozen.json')==lock and nt.offsets.tolist()==read(C/'frozen.json')['offsets']
    save(C/'decision.json',dict(status='proceed' if ok else 'withheld',reason='Independent confirmation',retention=stats['retention']))
    print('Confirm',stats,flush=True)
    return ok
