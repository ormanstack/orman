import argparse,gc,json,time,traceback,os,hashlib
from pathlib import Path
import numpy as np
from transfer_data import natural_data,atom_data,atom_arrays
from atom_bank import bank as atom_bank,validate
from bridge_data import load_bridge
from linguist_data import load_linguist
from night_data import bank
from alternatives_data import bank as scope_bank
from dimensions_data import scope_counts,scope_f1
from linguist_multi import load_multi
from linguist_data import canon
from dimensions_plan import schedule as build_schedule,replay_count
from selection_audit_data import NAT,PRE,BATCH,SEEDS,STEPS,banks,ARMS
from world_data import banks as previous_banks
from world_metrics import detail,summarize
EXAMPLES=len(ARMS)*len(SEEDS)*STEPS*BATCH
from word_data import pools,aux_batch
from goal_data import arrays,training_arrays,decode_focus,predict_row,summary
def save(path,o):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--block',default='01-selection-audit');a=ap.parse_args();assert a.steps==STEPS
    title='Seçim Operasyonu · Smoke';total=len(ARMS)*len(SEEDS);bank_seed=2026120618
    syn,development,held,validation,train_probe=banks(bank_seed);_,old_held,_=previous_banks(2026120609);old_held={k:old_held[k] for k in ('multi_natural','equal_natural','novel_natural','counterfactual_natural','null_natural')};tr,te=natural_data();br=load_bridge();li=load_linguist();multi=load_multi()
    human=[r for r in tr+[r for r in br if r['id'].startswith('E') and not r['hold']]+[r for r in li if r['id'].startswith('LE') and not r['hold']] if len(r['target'])<=2]
    human=[r for r in human if all(any(r['spans'][j][1]<len(r['words'])-len(__import__('probe_bank').tokens(r['turns'][-1]['text'])) for j in t) for t in r['target'])]
    # Keep all original rows; only source-eligible aliases used for this new source-only task.
    from probe_bank import tokens
    import copy
    human=copy.deepcopy(human)
    for r in human:
        start=len(r['words'])-len(tokens(r['turns'][-1]['text']));r['target']=[[j for j in t if r['spans'][j][1]<start] for t in r['target']]
    sx={v:training_arrays(rs,steps=4) for v,rs in syn.items()};hx=training_arrays(human,steps=4)
    ad=atom_data();aa={k:atom_arrays(v) for k,v in ad.items()};atomic_held=atom_bank();validate(atomic_held);atomic_eval={k:{g:atom_arrays(rs) for g,rs in atomic_held[k][1].items() if rs} for k in (2,4,5)}
    tests={'linguist':[r for r in li if r['id'].startswith('LS') and not r['hold']], 'bridge':[r for r in br if r['id'].startswith('S') and not r['hold']], 'old':[r for r in te if r['id']!='D8'],'new_linguist':[r for r in multi if r['id'].startswith('NS') and not r['hold']]}
    report=dict(state='running',version='selection-audit-smoke-1',block=a.block,display_name=title,config=dict(steps=STEPS,natural_steps=NAT,pre_steps=PRE,batch=BATCH,seeds=SEEDS,arms={k:list(v) for k,v in ARMS.items()},planned_runs=total,planned_examples=EXAMPLES,bank_seed=bank_seed,train_arity=[0,1,2,3],eval_arity=[0,1,2,3],limitations='Smoke only, one paired seed, 600 task updates, 480 atom updates per stage. A/B boundary D questions, C/D half prior World D pairs. B/D forward local window offsets 0..4 instead of -2..2; this trades earlier context for following context, not a pure width intervention. Fixed inference without gold targets. Development never used for tuning. Old world replay also changes target cardinality. Not a continuation of saved weights. No causal conclusion until full multi-seed test.'),bank_validation={**validation,'synthetic_train':{k:len(v) for k,v in syn.items()},'synthetic_test':{k:len(v) for k,v in held.items()},'human_train':len(human),'development':{k:len(v) for k,v in development.items()},'retention':{k:len(v) for k,v in old_held.items()}},runs=[]);save(a.output,report);emit('LAB_SAVED')
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from word_model import WordAtom,atom_loss as objective,scope_loss as loss
    from alternatives_model import AlternativesProbe as ScopeProbe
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
    def predict(m,rows):
        out=[]
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH];x,ij,v,q,*_=arrays(rr,steps=0)
            f,z=m.focused(*map(mx.array,(x,ij,v,q)));mx.eval(f,z);f,z=np.asarray(f),np.asarray(z)
            assert np.isfinite(f).all() and np.isfinite(z).all()
            for r,ff,zz,xx in zip(rr,f,z,x):
                mask=np.any(xx!=0,axis=-1);picked=np.flatnonzero((ff>0)&mask).tolist();ids=[int(zz[j].argmax()) for j in picked]
                if 'focus_positions' in r:out.append(detail(r,ids,picked,[int(zz[j].argmax()) for j in r['focus_positions']]))
                else:out.append(predict_row(r,ids+[0]))
        return out
    def live_measure(index,step,groups,phase):
        metric_groups={'combine':['combine'],'exclude':['exclude','exclude_two'],'not':['not']}
        metrics={k:dict(correct=sum(groups[g]['correct'] for g in gs),total=sum(groups[g]['total'] for g in gs)) for k,gs in metric_groups.items()}
        g=groups['combine'];metrics['oracle']=dict(correct=g['oracle_read_hits'],total=g['oracle_read_total']);rs=groups['combine']['rows'];sample=next((r for r in rs if not r['correct']),rs[0]);text=[t['text'] for t in sample['turns']]
        expected=' / '.join(' veya '.join(t) for t in sample['expected']) or 'Hiçbiri';actual=' / '.join(sample['selected']) or 'Hiçbiri'
        why=('Doğru ışıkları seçti.' if sample['correct'] else 'Doğru adlar, yanlış kaynak veya sıra.' if sample['value_exact'] else 'Seçilmeyecek bir ışık eklendi veya gereken bir ışık eksik kaldı.')
        example=dict(context=text[0],question=text[-1],expected=expected,actual=actual,explanation=why)
        emit('LAB_LIVE',run=index,step=step,phase=phase,metrics=metrics,example=example)
    idx=0
    for seed in SEEDS:
        initial_weights=None;pretrained_weights=None;full_initial=None;initial=None;headhash=None
        pool,held_words=pools(seed)
        for arm in ARMS:
            variation=arm;weak=True;human_slots=2;timing="interleaved"
            label=arm
            human_arr=hx
            schedule=build_schedule(seed,len(syn[variation]),len(human_arr[0]),human_slots,nat=NAT)
            schedule_hash=hashlib.sha256(np.stack([np.r_[int(h),ix] for h,ix in schedule]).tobytes()).hexdigest()
            idx+=1;t0=time.monotonic();atom=m=optimizer=grad=ropt=rgrad=None;history=[];live_history=[]
            emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
            try:
                mx.random.seed(seed);atom=WordAtom(False,True);_,init=signature(atom)
                if initial_weights is None:
                    initial_weights=snapshot(atom);initial=init
                else:
                    atom.load_weights([(k,mx.array(v)) for k,v in initial_weights]);assert signature(atom)[1]==initial
                did_pretrain=True
                rng=np.random.default_rng(seed);aux_rng=np.random.default_rng(seed+45100)
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(atom,objective);offset=0
                for stage in (2,4,5):
                    for step in range(1,PRE+1):
                        prior=[k for k in aa if k<stage];ss=[stage]*BATCH if not prior else [stage]*(BATCH//2)+rng.choice(prior,size=BATCH//2).tolist();rng.shuffle(ss)
                        v,g=grad(atom,*batch_atom(rng,ss),mx.array(aux_batch(pool,aux_rng,BATCH)));optimizer.update(atom,g);mx.eval(atom.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                        if step==1 or step%120==0:emit('LAB_PROGRESS',step=offset+step,steps=STEPS,loss=v)
                    offset+=PRE
                if pretrained_weights is None:pretrained_weights=snapshot(atom)
                else:atom.load_weights([(k,mx.array(v)) for k,v in pretrained_weights])
                _,prehash=signature(atom)
                before=measure_atom(atom);mx.random.seed(seed+10000);m=ScopeProbe(atom,'A');m.weak_human=weak;m.source_offsets=(0,1,2,3,4) if ARMS[arm][0] else (-2,-1,0,1,2)
                if full_initial is None:full_initial=snapshot(m)
                else:m.load_weights([(k,mx.array(v)) for k,v in full_initial])
                assert all(np.array_equal(v,dict(full_initial)[k]) for k,v in snapshot(m))
                n,h=signature(m)
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss);ropt=opt.AdamW(learning_rate=.0005,weight_decay=.01);rgrad=nn.value_and_grad(atom,objective);rrng=np.random.default_rng(seed+12345)
                replay_done=0
                for step,(is_human,ix) in enumerate(schedule,1):
                    arr=human_arr if is_human else sx[variation];ba=[a[ix] for a in arr]
                    # Only unroll to the longest training target in this batch.
                    t=int(ba[5].sum(1).max());ba[4]=ba[4][:,:t];ba[5]=ba[5][:,:t]
                    if t<3: # maintain two-answer weak loss shape for ordinary batches
                        ba[4]=arr[4][ix,:3];ba[5]=arr[5][ix,:3]
                    v,g=grad(m,*[mx.array(a) for a in ba],mx.array(aux_batch(pool,aux_rng,BATCH)));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                    for _ in range(replay_count(step,timing)):
                        replay_done+=1
                        rv,rg=rgrad(atom,*batch_atom(rrng,rrng.choice(list(aa),size=BATCH)),mx.array(aux_batch(pool,aux_rng,BATCH)));ropt.update(atom,rg);mx.eval(atom.parameters(),ropt.state,rv);assert np.isfinite(float(rv))
                    if step==1 or step%120==0:
                        history.append(dict(step=step,loss=v));emit('LAB_PROGRESS',step=3*PRE+step+replay_done,steps=STEPS,loss=v)
                    if step in (120,300,600):
                        ds={k:summarize(predict(m,rs)) for k,rs in development.items() if k!='reverse' and k!='only'}
                        live_step=3*PRE+step+replay_done
                        live_measure(idx,live_step,ds,'development');live_history.append(dict(step=live_step,groups={k:{'correct':v['correct'],'total':v['total']} for k,v in ds.items()},train_probe=summarize(predict(m,train_probe))))
                assert replay_done==NAT//2
                synthetic={k:summarize(predict(m,rs)) for k,rs in held.items()}
                rows=synthetic['counterfactual']['rows'];synthetic['counterfactual']['pair_correct']=sum(rows[i]['correct'] and rows[i+1]['correct'] for i in range(0,len(rows),2));synthetic['counterfactual']['pair_total']=len(rows)//2
                retention={k:summarize(predict(m,rs)) for k,rs in old_held.items()}
                human_eval={k:summary(predict(m,rs)) for k,rs in tests.items()}
                final=signature(m)[1];assert final!=h
                # Persist in report directory, not immutable imported package source. Verify actual reload.
                checkpoint=Path(a.output).parent/f'selection-smoke-{arm}-{seed}.npz';tmp=checkpoint.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**dict(snapshot(m)));os.replace(tmp,checkpoint)
                with np.load(checkpoint,allow_pickle=False) as weights:m.load_weights([(k,mx.array(weights[k])) for k in sorted(weights.files)])
                assert signature(m)[1]==final
                primary={k:synthetic[k] for k in ('only','exclude','exclude_two','combine','not','missing','unknown','explicit','reverse','new_order')};pc=sum(v['correct'] for v in primary.values());pt=sum(v['total'] for v in primary.values())
                live_measure(idx,STEPS,synthetic,'final')
                emit('LAB_ELI5',text=f"{arm}: birleşim {synthetic['combine']['correct']}/{synthetic['combine']['total']}; kırmızı olmayan benzeri sorular {synthetic['not']['correct']}/{synthetic['not']['total']}.")
                emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',stage=title,block=a.block,arm=arm,variant=arm,seed=seed,parameters=n,initial_atom_hash=initial,pretrained_atom_hash=prehash,initial_hash=h,final_hash=final,schedule_hash=schedule_hash,history=history,development=live_history,retention=retention,train_probe=summarize(predict(m,train_probe)),atomic_before=before,atomic_after=measure_atom(atom),synthetic_validation=synthetic,human_validation=human_eval,checkpoint=dict(path=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),verified=True),final=dict(groups={'all':dict(exact=pc,total=pt)},macro_pair_accuracy=pc/pt),budget=dict(actual_examples=STEPS*BATCH,synthetic_examples=sum(not h for h,_ in schedule)*BATCH,human_examples=sum(h for h,_ in schedule)*BATCH,replay_examples=replay_done*BATCH,pretrain_examples=3*PRE*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',stage=title,arm=arm,seed=seed,error=str(e),traceback=traceback.format_exc(),run_seconds=time.monotonic()-t0));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');atom=m=optimizer=grad=ropt=rgrad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=sum(r.get('budget',{}).get('actual_examples',0) for r in report['runs']),completion_reason='all_runs' if done==total else 'technical_failures');save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
