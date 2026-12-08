import argparse,gc,json,time,traceback,os
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from atom_bank import bank,validate,encode,identity,norm,tokenize,STAGE_NAMES,dedupe
STEPS=240; BATCH=16; SEEDS=(42,43); ARMS=('A','B'); TOTAL=len(SEEDS)*len(ARMS)*5
LABEL={'A':'Ortak özet','B':'Soru odaklı'}
def save(path,payload):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**values):print(name+' '+json.dumps(values,ensure_ascii=False,allow_nan=False),flush=True)
def summary(rows):
    unique={ (r['context'],r['question']):r for r in rows};vals=list(unique.values());pairs=defaultdict(list)
    for r in rows:pairs[r['pair']].append(r)
    pairsets=[v for v in pairs.values() if len({(r['context'],r['question']) for r in v})>=2]
    return {'correct':sum(r['correct'] for r in vals),'total':len(vals),'presentations':len(rows),'pair_correct':sum(all(r['correct'] for r in p) for p in pairsets),'pair_total':len(pairsets),'first_clause_baseline':sum(r['first_correct'] for r in vals),'last_clause_baseline':sum(r['last_correct'] for r in vals),'random_expected_correct':sum(r['random_prob'] for r in vals)}
def by(rows,key):return {str(k):summary([r for r in rows if r[key]==k]) for k in sorted({r[key] for r in rows})}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    data=bank();counts=validate(data);start=time.monotonic();report={'state':'running','version':'atom-pilot-1','display_name':'Bağlamın Anatomisi III — Anlamın Atomları','config':{'steps':STEPS,'batch':BATCH,'seeds':list(SEEDS),'planned_runs':TOTAL,'arms':LABEL,'stages':list(STAGE_NAMES),'task':'single word source copy; no answer count/grammar oracle; question boundary only','training':'cumulative phases; 50% current and 50% equal-probability earlier stages after stage 1','diagnostic_only':True,'synthetic_source':'linguist-proposed templates, programmatic substitutions; no Grow ingestion','closed_world_negation':'denying another value does not change asserted value','test_metric':'unique context-question accuracy; pair counts separate'},'bank_validation':counts,'runs':[]};save(a.output,report)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from atom_model import Atom,objective
    from model import signature
    mx.set_default_device(mx.gpu)
    train_arrays={s:encode(data[s][0])[0] for s in data}
    # Identical schedule for matched arms, but not independent trials across successive phases.
    schedules={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for s in data:
            schedule=[]
            for _ in range(STEPS):
                stages=[s]*BATCH if s==1 else [s]*(BATCH//2)+rng.integers(1,s,size=BATCH//2).tolist();rng.shuffle(stages)
                schedule.append([(k,int(rng.integers(len(data[k][0])))) for k in stages])
            schedules[seed,s]=schedule
    def predict(model,rows):
        if not rows:return []
        arrays,words=encode(rows);out=[]
        for offset in range(0,len(rows),32):
            ix=slice(offset,offset+32);x,q,m,y=[mx.array(v[ix]) for v in arrays];logits=model(x,q,m);mx.eval(logits);z=np.asarray(logits);assert np.isfinite(z).all();ids=z.argmax(-1)
            for j,idx in enumerate(ids,offset):
                r=rows[j];assert arrays[2][j,idx];p=words[j][idx];expected=r['answer'];first=tokenize(r['clauses'][0]);last=tokenize(r['clauses'][-1]);f=first[1] if len(first)>1 else '';l=last[1] if len(last)>1 else ''
                out.append({'stage':r['stage'],'domain':r['domain'],'group':r['group'],'kind':r['kind'],'pair':r['pair'],'context':' '.join(r['clauses']),'question':r['question'],'expected':expected,'selected':p,'correct':bool(arrays[3][j,idx]),'first_correct':norm(f)==norm(expected),'last_correct':norm(l)==norm(expected),'random_prob':float(arrays[3][j].sum()/arrays[2][j].sum())})
        return out
    index=0
    for seed in SEEDS:
        for arm in ARMS:
            model=optimizer=grad=None;failure=None
            for s in data:
                index+=1;t0=time.monotonic();label=f'{s}. {STAGE_NAMES[s-1]} · {LABEL[arm]}'
                emit('LAB_RUN',index=index,total=TOTAL,arm=label,seed=seed);emit('LAB_ELI5',text=f'{label}: kısa bağlamdan doğru bilgiyi seçmeyi öğreniyor.')
                try:
                    if failure:raise RuntimeError('Earlier phase failed; cumulative trajectory cannot continue: '+failure)
                    if s==1:
                        mx.random.seed(seed);model=Atom(arm);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(model,objective)
                    n,initial=signature(model);hist=[];schedule=schedules[seed,s];budget=Counter()
                    for step,pairs in enumerate(schedule,1):
                        budget.update(k for k,i in pairs);batch=[mx.array(np.stack([train_arrays[k][j][i] for k,i in pairs])) for j in range(4)]
                        v,g=grad(model,*batch);optimizer.update(model,g);mx.eval(model.parameters(),optimizer.state,v);v=float(v)
                        if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
                        if step in (1,20,60,120,180,240):hist.append({'step':step,'loss':v});emit('LAB_PROGRESS',step=step,steps=STEPS,loss=v)
                    _,final=signature(model);assert final!=initial
                    result={};all_current=[]
                    for k in range(1,s+1):
                        rec=predict(model,data[k][0]);sets={g:predict(model,rr) for g,rr in data[k][1].items() if rr};allrows=sum(sets.values(),[])
                        result[str(k)]={'training_recall':summary(rec),'groups':{g:{**summary(rr),'by_domain':by(rr,'domain'),'by_kind':by(rr,'kind'),'rows':rr} for g,rr in sets.items()},'new_validation':summary(allrows)}
                        if k==s:all_current=allrows
                    sc=summary(all_current);emit('LAB_PROGRESS',step=STEPS,steps=STEPS,loss=v,transfer_correct=sc['correct'],transfer_total=sc['total']);emit('LAB_ELI5',text=f'{label}: yeni kısa sorular {sc["correct"]}/{sc["total"]}.')
                    report['runs'].append({'status':'complete','stage':STAGE_NAMES[s-1],'stage_index':s,'arm':label,'variant':arm,'seed':seed,'parameters':n,'initial_hash':initial,'final_hash':final,'budget':{'examples':STEPS*BATCH,'by_stage':dict(budget)},'history':hist,'tests':{'new_validation':sc,'training_recall':result[str(s)]['training_recall'],'stages':result},'run_seconds':time.monotonic()-t0})
                except Exception as exc:
                    failure=str(exc);report['runs'].append({'status':'failed','stage':STAGE_NAMES[s-1],'stage_index':s,'arm':label,'variant':arm,'seed':seed,'error':failure,'traceback':traceback.format_exc(),'run_seconds':time.monotonic()-t0});print(traceback.format_exc(),flush=True)
                finally:save(a.output,report)
            model=optimizer=grad=None;gc.collect()
            if hasattr(mx,'clear_cache'):mx.clear_cache()
    complete=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete',seconds=time.monotonic()-start,completed_runs=complete,planned_runs=TOTAL,failed_runs=TOTAL-complete,completion_reason='all_runs' if complete==TOTAL else 'technical_failures');save(a.output,report)
if __name__=='__main__':main()
