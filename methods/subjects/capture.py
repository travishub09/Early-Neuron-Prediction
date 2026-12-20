"""Question-only observation code, extracted from the original measurement routine.
The caller supplies the scorer, model objects, prompt index and output callbacks.
"""
def capture(base, policies, tok, index, names, setup, C, raw, t0, save, check_time):
    import torch, numpy as np, time, hashlib
    import original_downstream as od
    from nt50_task_calibration import encode
    from results.subjects.stats import contrasts
    nt=policies['nt50']
    digest=lambda s:hashlib.sha256(s.encode()).hexdigest()
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    def stamp():
        from datetime import datetime,timezone
        return datetime.now(timezone.utc).isoformat()
    def strip_demos(row):
        a=row['source']
        return a['question']+'\n'+'\n'.join(k+'. '+o for k,o in zip('ABCD',a['choices'],strict=True))+'\nAnswer:'
    @torch.inference_mode()
    def run(mode):
        items=[dict(x) for x in base]
        if mode=='neutral':
            for x in items:
                x['prompt']=strip_demos(x)
                assert digest(x['prompt'])==index[x['id']]['neutral_sha256']
            encode(tok,items,'mmlu')
        items.sort(key=lambda x:(len(x['prompt_ids']),x['id']))
        assert all(index[x['id']][mode]==len(x['prompt_ids']) and x['prompt_ids'][-1]==28747 for x in items)
        n=len(names)
        sums={k:torch.zeros((2,n,30,width),device='cuda',dtype=torch.float32) for k,width in [('mask',14336),('block1',1024),('block2',1024)]}
        counts=np.zeros((2,n),dtype=np.int64)
        flat={k:0 for k in sums}
        chunks=[];meta=[];files=[];records=[];dense_rows=[]
        assert mode=='neutral'
        out=[[],[]]
        def capture_hook(i):
            def hook(module,a,b):out[i].append(b.detach())
            return hook
        hooks=[block.mlp[1].register_forward_hook(capture_hook(i)) for i,block in enumerate(nt.planner.blocks)]
        assert len(hooks)==2
        try:
            for i in range(0,len(items),4):
                batch=items[i:i+4];bs=len(batch);out[0].clear();out[1].clear()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    scores,=od.process('mmlu',nt,tok,batch,set(),4)
                mask=nt.masks()
                assert mask.shape==(bs,30,14336) and len(out[0])==len(out[1])==30
                observed={'mask':mask,'block1':torch.cat(out[0],1),'block2':torch.cat(out[1],1)}
                for k,X in observed.items():
                    X=X.float();assert X.shape[:2]==(bs,30)
                    X=X-X.mean(-1,keepdim=True);norm=X.norm(dim=-1,keepdim=True)
                    flat[k]+=int((norm==0).sum())
                    X=X/norm.clamp_min(1.e-12)
                    for j,x in enumerate(batch):
                        row=index[x['id']]
                        if row['eligible']:
                            ix=(row['half'],names.index(x['domain']))
                            sums[k][ix].add_(X[j])
                            if k=='mask':counts[ix]+=1
                m=mask.cpu().numpy()
                for j,sc in enumerate(scores):
                    assert sc['id']==batch[j]['id'] and sc['document']==index[sc['id']]['document']
                    assert abs(float(m[j].mean())-sc['kept_sum'])<1e-6
                    sc['layer_kept']=m[j].sum(-1).tolist()
                if mode=='neutral':
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        dense,=od.process('mmlu',policies['dense'],tok,batch,set(),4)
                    dense_rows.extend(dense)
                records.extend(scores);chunks.append(np.packbits(m,axis=-1))
                meta.extend(x['id'] for x in batch)
                if len(meta)>=256 or len(records)==len(items):
                    p=raw/f'{mode}-{i+bs-len(meta):05}.npz'
                    np.savez(p,ids=np.asarray(meta),packed=np.concatenate(chunks))
                    files.append(dict(path=str(p.relative_to(C)),sha256=sha(p),count=len(meta)))
                    save(C/(mode+'-manifest.json'),files)
                    save(C/(mode+'-scores.json'),records)
                    if mode=='neutral':save(C/'neutral-dense.json',dense_rows)
                    chunks.clear();meta.clear()
                    print(stamp(),mode,len(records),round(time.monotonic()-t0,2),flush=True)
                    save(C/'progress.json',dict(arm=mode,done=len(records),utc=stamp()))
                    check_time()
        finally:
            for hook in hooks:hook.remove()
        assert counts.min()>0 and counts.sum()==setup['datasets']['overall']['unique']
        stats=dict(subjects=names,counts=counts.tolist(),zero_variance=flat,questions=len(records),eligible=int(counts.sum()))
        for k,S in sums.items():
            S/=torch.as_tensor(counts,device='cuda')[:,:,None,None]
            grid=torch.bmm(S[0].transpose(0,1),S[1].transpose(0,1).transpose(1,2)).double().cpu().numpy()
            stats[k]=contrasts(grid,names)
            np.save(C/(mode+'-'+k+'-cross.npy'),grid)
        dmap={x['id']:x for x in dense_rows}
        assert len(records)==len(dmap)==14042
        assert all((dmap[r['id']]['gold'],dmap[r['id']]['document'])==(r['gold'],r['document']) for r in records)
        stats['accuracy']=float(np.mean([r['accuracy'] for r in records]));stats['dense_accuracy']=float(np.mean([r['accuracy'] for r in dense_rows]))
        stats['retention']=float(np.mean([r['kept_sum'] for r in records]))
        stats['retention_unique']=float(np.mean([r['kept_sum'] for r in records if index[r['id']]['eligible']]))
        save(C/(mode+'-results.json'),stats)
        return stats
    return run('neutral')
