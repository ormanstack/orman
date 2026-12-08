import argparse,gc,json,time,traceback,os,hashlib
from pathlib import Path
import numpy as np
from transfer_data import natural_data,atom_data,atom_arrays
from atom_bank import bank as atom_bank,validate
from bridge_data import load_bridge
from linguist_data import load_linguist
from domain_data import bank
from goal_data import arrays,training_arrays,decode_focus,predict_row,summary
STEPS=5040; NAT=2400; PRE=480; BATCH=8; SEEDS=(42,43,44)
ARMS={'P':'Döngü kontrolü','F':'Yerel hedef kontrolü','H':'Yerel hedef + doğal zayıf denetim','J':'Bağlamsal hedef + doğal zayıf denetim'}
TOTAL=len(ARMS)*len(SEEDS)
def save(path,o):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    cb=bank();tr,te=natural_data();br=load_bridge();li=load_linguist()
    human=[r for r in tr+[r for r in br if r['id'].startswith('E') and not r['hold']]+[r for r in li if r['id'].startswith('LE') and not r['hold']] if len(r['target'])<=2]
    human=[r for r in human if all(any(r['spans'][j][1]<len(r['words'])-len(__import__('probe_bank').tokens(r['turns'][-1]['text'])) for j in t) for t in r['target'])]
    # Keep all original rows; only source-eligible aliases used for this new source-only task.
    from probe_bank import tokens
    import copy
    human=copy.deepcopy(human)
    for r in human:
        start=len(r['words'])-len(tokens(r['turns'][-1]['text']));r['target']=[[j for j in t if r['spans'][j][1]<start] for t in r['target']]
    syn=[r for c in cb['train'] for r in c['rows'].values()];sx=training_arrays(syn);hx=training_arrays(human)
    ad=atom_data();aa={k:atom_arrays(v) for k,v in ad.items()};held=atom_bank();validate(held);atomic_eval={k:{g:atom_arrays(rs) for g,rs in held[k][1].items() if rs} for k in (2,4,5)}
    tests={'linguist':[r for r in li if r['id'].startswith('LS') and not r['hold']], 'bridge':[r for r in br if r['id'].startswith('S') and not r['hold']], 'old':[r for r in te if r['id']!='D8']}
    from goal_data import bank as prior_bank
    prior_colors=prior_bank()
    report=dict(state='running',version='meaning-domains-1',display_name='Anlamın Alanları',config=dict(steps=STEPS,natural_steps=NAT,pre_steps=PRE,batch=BATCH,seeds=SEEDS,arms=ARMS,planned_runs=TOTAL,task='multi-relation goal transfer and weak answer-supervised monotonic focus',train_arity=[1,2],eval_arity=[1,2,3,5,10],replay_every=2,limitation='Controlled four relation types, one property per entity, 48-word limit. F/H/J use synthetic token goals; H/J also marginalize human answer likelihood over ordered token anchors, not manual human goal labels. P extra heads inactive. H/J weak loss changes supervision/compute not example count. Reused natural exams; no natural goal oracle. Exact ordered source spans; repeated values require distinct provenance. No answer values or gold goal positions supplied at ordinary inference.'),bank_validation=dict(synthetic_contexts={k:len(v) for k,v in cb.items()},synthetic_train=len(syn),human_train=len(human),human_test={k:len(v) for k,v in tests.items()}),runs=[]);save(a.output,report)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from atom_model import Atom,objective
    from domain_model import GoalProbe,objective as loss
    from model import signature,snapshot
    mx.set_default_device(mx.gpu);start=time.monotonic()
    def batch_atom(rng,ss):
        pairs=[(int(k),int(rng.integers(len(ad[int(k)])))) for k in ss];return [mx.array(np.stack([aa[k][j][i] for k,i in pairs])) for j in range(5)]
    def measure_atom(atom):
        out={}
        for k,groups in atomic_eval.items():
            out[str(k)]={}
            for g,(x,q,mask,y,_) in groups.items():
                count=0
                for i in range(0,len(x),32):
                    z,_=atom(*map(mx.array,(x[i:i+32],q[i:i+32],mask[i:i+32])));mx.eval(z);pred=np.asarray(z).argmax(-1);count+=int(y[i:i+32][np.arange(len(pred)),pred].sum())
                out[str(k)][g]=dict(correct=count,total=len(x))
        return out
    def predict(m,rows,steps=11):
        out=[]
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH];x,ij,v,q,*_=arrays(rr,steps=0);aa=list(map(mx.array,(x,ij,v,q)))
            if m.goal_mode=='P':
                z=m(*aa,steps=steps);mx.eval(z);z=np.asarray(z);assert np.isfinite(z).all();out.extend(predict_row(r,p) for r,p in zip(rr,z.argmax(-1)))
            else:
                f,z=m.focused(*aa);mx.eval(f,z);f,z=np.asarray(f),np.asarray(z);assert np.isfinite(f).all() and np.isfinite(z).all()
                for r,ff,zz,qq in zip(rr,f,z,q):
                    ids=decode_focus(ff,zz,qq);p=predict_row(r,ids)
                    if 'focus_positions' in r:
                        gold=r['focus_positions'];picked=np.flatnonzero((ff>0)&qq).tolist()
                        p['focus_exact']=picked==gold;p['oracle_focus_correct']=predict_row(r,[int(zz[j].argmax()) for j in gold]+[0])['correct']
                    out.append(p)
        return out
    idx=0
    for seed in SEEDS:
        shared=None;prehash=None;initial=None;headhash=None
        rng=np.random.default_rng(seed+4000);schedule=[rng.integers(len(human) if i%3==2 else len(syn),size=BATCH) for i in range(NAT)]
        schedule_hash=hashlib.sha256(np.stack(schedule).tobytes()).hexdigest()
        for arm,label in ARMS.items():
            idx+=1;t0=time.monotonic();atom=m=optimizer=grad=ropt=rgrad=None;history=[]
            emit('LAB_RUN',index=idx,total=TOTAL,arm=label,seed=seed)
            try:
                mx.random.seed(seed);atom=Atom('C');_,init=signature(atom)
                if shared is None:
                    initial=init;rng=np.random.default_rng(seed);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(atom,objective);offset=0
                    for stage in (2,4,5):
                        for step in range(1,PRE+1):
                            prior=[k for k in aa if k<stage];ss=[stage]*BATCH if not prior else [stage]*(BATCH//2)+rng.choice(prior,size=BATCH//2).tolist();rng.shuffle(ss)
                            v,g=grad(atom,*batch_atom(rng,ss));optimizer.update(atom,g);mx.eval(atom.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                            if step==1 or step%120==0:emit('LAB_PROGRESS',step=offset+step,steps=STEPS,loss=v)
                        offset+=PRE
                    _,prehash=signature(atom);shared=snapshot(atom)
                else:
                    atom.load_weights([(k,mx.array(v)) for k,v in shared]);assert signature(atom)[1]==prehash
                before=measure_atom(atom);mx.random.seed(seed+10000);m=GoalProbe(atom,{'P':'P','F':'F','H':'F','J':'G'}[arm]);m.weak_human=arm in ('H','J');n,h=signature(m)
                if headhash is None:headhash=h
                assert headhash==h
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss);ropt=opt.AdamW(learning_rate=.0005,weight_decay=.01);rgrad=nn.value_and_grad(atom,objective);rrng=np.random.default_rng(seed+12345)
                for step,ix in enumerate(schedule,1):
                    arr=hx if (step-1)%3==2 else sx;v,g=grad(m,*[mx.array(a[ix]) for a in arr]);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                    if step%2==0:
                        rv,rg=rgrad(atom,*batch_atom(rrng,rrng.choice(list(aa),size=BATCH)));ropt.update(atom,rg);mx.eval(atom.parameters(),ropt.state,rv);assert np.isfinite(float(rv))
                    if step==1 or step%120==0:
                        history.append(dict(step=step,loss=v));emit('LAB_PROGRESS',step=3*PRE+step+step//2,steps=STEPS,loss=v)
                human_eval={k:summary(predict(m,rows,steps=5)) for k,rows in tests.items()};synthetic={}
                for split,cases in [(k,v) for k,v in cb.items() if k!='train']+[('prior_color',prior_colors['fresh'])]:
                    # The oracle has explicit one-request questions. It never supplies a correct value.
                    sp=predict(m,[r for c in cases for r in c['singles']],steps=3)
                    scores={}
                    for k in (1,2,3,5,10):
                        pp=predict(m,[c['rows'][k] for c in cases]);ss=summary(pp)
                        if split!='prior_color':ss['uniform_correct']=sum(p['correct'] for i,p in enumerate(pp) if i%2==0);ss['mixed_context_correct']=sum(p['correct'] for i,p in enumerate(pp) if i%2==1);ss['uniform_total']=(len(pp)+1)//2;ss['mixed_context_total']=len(pp)//2
                        if arm!='P':
                            ss['focus_exact']=sum(r['focus_exact'] for r in pp);ss['oracle_focus_correct']=sum(r['oracle_focus_correct'] for r in pp)
                        ss['oracle_joint_correct']=sum(all(r['correct'] for r in sp[i*10:i*10+k]) for i in range(len(cases)))
                        ss['composed_given_oracle_total']=ss['oracle_joint_correct'];ss['composed_given_oracle_correct']=sum(p['correct'] and all(r['correct'] for r in sp[i*10:i*10+k]) for i,p in enumerate(pp))
                        if k>1:
                            rev=predict(m,[c['reverse'][k] for c in cases]);ss['reverse_correct']=sum(r['correct'] for r in rev);ss['both_orders_correct']=sum(p['correct'] and q['correct'] for p,q in zip(pp,rev))
                        scores[str(k)]=ss
                    synthetic[split]=scores
                final=signature(m)[1];assert final!=h
                emit('LAB_ELI5',text=f"Yeni bağlam 3 bilgi: {synthetic['fresh']['3']['correct']}/64, 5 bilgi: {synthetic['fresh']['5']['correct']}/64.")
                emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',stage='Anlamın Alanları',arm=label,variant=arm,seed=seed,parameters=n,initial_atom_hash=initial,pretrained_atom_hash=prehash,initial_hash=h,final_hash=final,schedule_hash=schedule_hash,history=history,atomic_before=before,atomic_after=measure_atom(atom),synthetic_validation=synthetic,human_validation=human_eval,budget=dict(actual_examples=(NAT+NAT//2+(3*PRE if arm=='P' else 0))*BATCH,synthetic_examples=NAT*2//3*BATCH,human_examples=NAT//3*BATCH,replay_examples=NAT//2*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=label,variant=arm,seed=seed,error=str(e),traceback=traceback.format_exc(),run_seconds=time.monotonic()-t0));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);atom=m=optimizer=grad=ropt=rgrad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete',seconds=time.monotonic()-start,completed_runs=done,failed_runs=TOTAL-done,completion_reason='all_runs' if done==TOTAL else 'technical_failures');save(a.output,report)
if __name__=='__main__':main()
