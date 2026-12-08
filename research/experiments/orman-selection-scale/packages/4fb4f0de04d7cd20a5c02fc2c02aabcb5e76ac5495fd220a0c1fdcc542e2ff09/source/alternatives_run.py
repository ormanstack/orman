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
from alternatives_plan import BLOCKS,NAT,PRE,BATCH,SEEDS,STEPS,ARMS,EXAMPLES,schedule as build_schedule,replay_count
from word_data import pools,aux_batch
from goal_data import arrays,training_arrays,decode_focus,predict_row,summary
def save(path,o):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--block',default='01-alternatives');a=ap.parse_args();assert a.steps==STEPS
    bi,(_,title,arms)=next((i,b) for i,b in enumerate(BLOCKS) if b[0]==a.block);total=len(arms)*len(SEEDS);bank_seed=2026120803
    kind='groups'
    make_bank=scope_bank
    banks={v:make_bank(bank_seed,v) for v in sorted({cfg[3] for cfg in arms.values()})};cb=banks['base'];tr,te=natural_data();br=load_bridge();li=load_linguist();multi=load_multi()
    eval_keys={key for k,cs in cb.items() if k!='train' for c in cs for key in c['key']};assert all(not eval_keys.intersection(key for c in b['train'] for key in c['key']) for b in banks.values())
    assert all(all(b[k]==cb[k] for k in cb if k!='train') for b in banks.values())
    human=[r for r in tr+[r for r in br if r['id'].startswith('E') and not r['hold']]+[r for r in li if r['id'].startswith('LE') and not r['hold']] if len(r['target'])<=2]
    human=[r for r in human if all(any(r['spans'][j][1]<len(r['words'])-len(__import__('probe_bank').tokens(r['turns'][-1]['text'])) for j in t) for t in r['target'])]
    # Keep all original rows; only source-eligible aliases used for this new source-only task.
    from probe_bank import tokens
    import copy
    human=copy.deepcopy(human)
    for r in human:
        start=len(r['words'])-len(tokens(r['turns'][-1]['text']));r['target']=[[j for j in t if r['spans'][j][1]<start] for t in r['target']]
    syn={v:[r for c in b['train'] for r in c['rows'].values()] for v,b in banks.items()};sx={v:training_arrays(rs) for v,rs in syn.items()};hx=training_arrays(human)
    ad=atom_data();aa={k:atom_arrays(v) for k,v in ad.items()};held=atom_bank();validate(held);atomic_eval={k:{g:atom_arrays(rs) for g,rs in held[k][1].items() if rs} for k in (2,4,5)}
    tests={'linguist':[r for r in li if r['id'].startswith('LS') and not r['hold']], 'bridge':[r for r in br if r['id'].startswith('S') and not r['hold']], 'old':[r for r in te if r['id']!='D8'],'new_linguist':[r for r in multi if r['id'].startswith('NS') and not r['hold']]}
    report=dict(state='running',version='meaning-alternatives-1',block=a.block,display_name=title,config=dict(steps=STEPS,natural_steps=NAT,pre_steps=PRE,batch=BATCH,seeds=SEEDS,arms=arms,planned_runs=total,planned_examples=EXAMPLES,interventions={"A":"single per-source","D":"dual channel","S":"compact world single","DS":"compact world dual"},auxiliary_weight=.2,bank_seed=bank_seed,train_arity=[1,2],eval_arity=[1,2,3,5,9,10],contrast_arity=[1,2,3,4],replay_updates=NAT//2,limitation='48 words; 1–2 target training. Four arms, same semantic example budget, two data banks differ only in removal of unrelated facts from half of synthetic worlds. Single vs multiplicative independent dual logits; no separate polarity labels, channel semantics not assumed. Fixed 10-fact prior tests and new compact tests; same-context minimal questions. No null, property exclusion, or general negation claim. Three seeds; active compute differs. Reused natural exams diagnostic only.'),bank_validation=dict(synthetic_contexts={k:len(v) for k,v in cb.items()},synthetic_train={v:len(rs) for v,rs in syn.items()},human_train=len(human),new_human_train=0,new_human_excluded=[dict(id=r['id'],reason=r['hold']) for r in multi if r['hold']],human_test={k:len(v) for k,v in tests.items()},held_context_hash=hashlib.sha256(repr(sorted(eval_keys)).encode()).hexdigest()),runs=[]);save(a.output,report);emit('LAB_SAVED')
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
    def predict(m,rows,steps=15):
        out=[]
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH];x,ij,v,q,*_=arrays(rr,steps=0);aa=list(map(mx.array,(x,ij,v,q)))
            if m.goal_mode=='P':
                z=m(*aa,steps=steps);mx.eval(z);z=np.asarray(z);assert np.isfinite(z).all();out.extend(predict_row(r,p) for r,p in zip(rr,z.argmax(-1)))
            else:
                f,z=m.focused(*aa);mx.eval(f,z);f,z=np.asarray(f),np.asarray(z);assert np.isfinite(f).all() and np.isfinite(z).all()
                for r,ff,zz,qq,xx in zip(rr,f,z,q,x):
                    qq=np.any(xx!=0,axis=-1) if m.goal_mode=='B' else qq
                    ids=decode_focus(ff,zz,qq);p=predict_row(r,ids)
                    if 'focus_positions' in r:
                        gold=r['focus_positions'];picked=np.flatnonzero((ff>0)&qq).tolist()
                        p['focus_exact']=picked==gold;p['oracle_focus_correct']=predict_row(r,[int(zz[j].argmax()) for j in gold]+[0])['correct'];p['scope_counts']=scope_counts(picked,gold);p['oracle_read_hits']=sum(int(zz[j].argmax()) in t for j,t in zip(gold,r['target']));p['oracle_read_total']=len(gold)
                    out.append(p)
        return out
    idx=0
    for seed in SEEDS:
        initial_weights=None;initial_head=None;initial=None;headhash=None
        pool,held_words=pools(seed)
        for arm,(mode,weak,human_slots,variation,timing) in arms.items():
            label=title+' · '+arm
            human_arr=hx
            schedule=build_schedule(seed,len(syn[variation]),len(human_arr[0]),human_slots)
            schedule_hash=hashlib.sha256(np.stack([np.r_[int(h),ix] for h,ix in schedule]).tobytes()).hexdigest()
            idx+=1;t0=time.monotonic();atom=m=optimizer=grad=ropt=rgrad=None;history=[]
            emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
            try:
                mx.random.seed(seed);atom=WordAtom(*ARMS[arm]);_,init=signature(atom)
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
                _,prehash=signature(atom)
                before=measure_atom(atom);mx.random.seed(seed+10000);m=ScopeProbe(atom,arm);m.weak_human=weak
                # Explicitly match the non-atom initialization, not the independently trained encoder.
                current=snapshot(m);heads=[(k,v) for k,v in current if not k.startswith('atom.')];assert heads
                if initial_head is None:initial_head=heads
                else:m.load_weights([(k,mx.array(v)) for k,v in current if k.startswith('atom.')]+[(k,mx.array(v)) for k,v in initial_head])
                assert all(np.array_equal(v,dict(initial_head)[k]) for k,v in snapshot(m) if not k.startswith('atom.'))
                n,h=signature(m)
                hh=hashlib.sha256()
                for k,v in initial_head:hh.update(k.encode());hh.update(v.tobytes())
                headhash=hh.hexdigest()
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
                human_eval={k:summary(predict(m,rows,steps=max(5,max(len(r['target']) for r in rows)+1))) for k,rows in tests.items()};synthetic={};contrast_joint={}
                new_by={r['id']:r for r in tests['new_linguist']}
                new_metrics=human_eval['new_linguist'];new_metrics['copy_exact']=sum(p['ended'] and list(map(canon,p['selected']))==list(map(canon,new_by[p['id']]['desired'])) for p in new_metrics['rows'])
                new_metrics['by_arity']={str(k):dict(correct=sum(p['correct'] for p in new_metrics['rows'] if p['required']==k),total=sum(p['required']==k for p in new_metrics['rows'])) for k in sorted({len(r['target']) for r in tests['new_linguist']})}
                assert replay_done==NAT//2
                for split,cases in [(k,v) for k,v in cb.items() if k!='train']:
                    # The oracle has explicit one-request questions. It never supplies a correct value.
                    sp=None if kind else predict(m,[r for c in cases for r in c['singles']],steps=3)
                    scores={};joint=None
                    width=None if kind else len(cases[0]['singles'])
                    for k in cases[0]['rows']:
                        pp=predict(m,[c['rows'][k] for c in cases]);ss=summary(pp)
                        from collections import Counter
                        ss["predicted_count_histogram"]=dict(Counter(len(p["selected"]) for p in pp))
                        if split in ("contrast","explicit_contrast","multi_property","selection_pair","minimal_focus"):joint=[p["correct"] for p in pp] if joint is None else [a and p["correct"] for a,p in zip(joint,pp)]
                        if not kind and split!='long':ss['uniform_correct']=sum(p['correct'] for i,p in enumerate(pp) if i%2==0);ss['mixed_context_correct']=sum(p['correct'] for i,p in enumerate(pp) if i%2==1);ss['uniform_total']=(len(pp)+1)//2;ss['mixed_context_total']=len(pp)//2
                        if m.goal_mode!='P':
                            ss['focus_exact']=sum(r['focus_exact'] for r in pp);ss['oracle_focus_correct']=sum(r['oracle_focus_correct'] for r in pp)
                            tp,fp,fn=map(sum,zip(*(r['scope_counts'] for r in pp)));ss.update(scope_tp=tp,scope_fp=fp,scope_fn=fn,scope_f1=scope_f1(tp,fp,fn),oracle_read_hits=sum(r['oracle_read_hits'] for r in pp),oracle_read_total=sum(r['oracle_read_total'] for r in pp))
                        if kind:sp=predict(m,[r for c in cases for r in c['singles_by_arity'][k]],steps=3)
                        arity=len(cases[0]['rows'][k]['target']);ww=arity if kind else width
                        ss['oracle_joint_correct']=sum(all(r['correct'] for r in sp[i*ww:i*ww+arity]) for i in range(len(cases)))
                        ss['composed_given_oracle_total']=ss['oracle_joint_correct'];ss['composed_given_oracle_correct']=sum(p['correct'] and all(r['correct'] for r in sp[i*ww:i*ww+arity]) for i,p in enumerate(pp))
                        if k in cases[0]['reverse']:
                            rev=predict(m,[c['reverse'][k] for c in cases]);ss['reverse_correct']=sum(r['correct'] for r in rev);ss['both_orders_correct']=sum(p['correct'] and q['correct'] for p,q in zip(pp,rev))
                        # Keep all counts plus a small deterministic sample of errors.
                        ss['error_examples']=[r for r in ss.pop('rows') if not r['correct']][:8]
                        scores[str(k)]=ss
                    synthetic[split]=scores
                    if joint is not None:contrast_joint[split]=dict(correct=sum(joint),total=len(joint))
                from diagnosis_metrics import diagnose,summarize
                diagnostics={}
                for split in ('fresh','new_words','new_syntax','both','explicit','explicit_new_words','only','exclude','exclude_new_words','exclude_new_syntax','selection_pair','minimal_focus','compact_exclude','compact_exclude_new_words'):
                    if split not in cb:continue
                    for arity in ((1,2,3) if split=='minimal_focus' else (1,5,9) if split in ('exclude','compact_exclude','compact_exclude_new_words') else (1,)):
                        if arity not in cb[split][0]['rows']:continue
                        rows=[c['rows'][arity] for c in cb[split]]; details=[]
                        for i in range(0,len(rows),BATCH):
                            rr=rows[i:i+BATCH];x,ij,v,q,*_=arrays(rr,steps=0);xx,ii,vv,qq=map(mx.array,(x,ij,v,q))
                            f,z,exc,inh=m.channels(xx,ii,vv,qq); words=mx.any(xx!=0,axis=-1)
                            hctx,_,_,_,local=m.atom.features(xx,qq,words,anchor_mask=words&~qq,return_local=True)
                            ln=mx.sqrt(mx.sum(local*local,axis=-1));cn=mx.sqrt(mx.sum(hctx*hctx,axis=-1));proj=m.atom.match(local);pn=mx.sqrt(mx.sum(proj*proj,axis=-1));mx.eval(f,z,ln,cn,pn,exc,inh)
                            for row,ff,zz,ww,vs,ll,cc,pp,ee,ii in zip(rr,np.asarray(f),np.asarray(z),np.any(x!=0,axis=-1),v,np.asarray(ln),np.asarray(cn),np.asarray(pn),np.asarray(exc),np.asarray(inh)):
                                assert np.isfinite(ff).all() and np.isfinite(zz).all() and np.isfinite(ll).all() and np.isfinite(cc).all() and np.isfinite(pp).all()
                                detail=diagnose(row,ff,zz,ww,vs,ll,cc,pp);detail.update(excitation_scores=ee[ww].tolist(),inhibition_scores=ii[ww].tolist() if arm in ("D","DS") else None);details.append(detail)
                        ds=summarize(details);assert ds['correct']==synthetic[split][str(arity)]['correct'];diagnostics[split+':'+str(arity)]=ds
                final=signature(m)[1];assert final!=h
                reconstruction=None
                if atom.aux:
                    hits=chars=exact=count=0
                    for j in range(0,len(held_words),32):
                        xx=held_words[j:j+32].reshape(-1,4,held_words.shape[-1]);zz=atom.core.reconstruct(mx.array(xx));mx.eval(zz);pred=np.asarray(zz).argmax(-1);mask=xx!=0;hits+=int(((pred==xx)&mask).sum());chars+=int(mask.sum());exact+=int(((pred==xx)|~mask).all(-1).sum());count+=int(np.prod(xx.shape[:2]))
                    reconstruction=dict(char_correct=hits,char_total=chars,word_correct=exact,word_total=count)
                reproduction=dict(matched_atom_initial=True,matched_head_initial=True,right_aligned=ARMS[arm][0],auxiliary=ARMS[arm][1],dual_channel=arm in ("D","DS"),compact_training=variation=="small")
                emit('LAB_ELI5',text=f"Yeni bağlam 3 bilgi: {synthetic['fresh']['3']['correct']}/64, 5 bilgi: {synthetic['fresh']['5']['correct']}/64.")
                emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',stage=title,block=a.block,arm=label,variant=arm,seed=seed,parameters=n,initial_atom_hash=initial,pretrained_atom_hash=prehash,initial_head_hash=headhash,aux_pool_hash=hashlib.sha256(pool.tobytes()).hexdigest(),aux_held_hash=hashlib.sha256(held_words.tobytes()).hexdigest(),initial_hash=h,final_hash=final,schedule_hash=schedule_hash,history=history,atomic_before=before,atomic_after=measure_atom(atom),diagnostics=diagnostics,reconstruction=reconstruction,reproduction=reproduction,synthetic_validation=synthetic,contrast_joint=contrast_joint,human_validation=human_eval,budget=dict(actual_examples=STEPS*BATCH,auxiliary_word_presentations=STEPS*BATCH*4 if atom.aux else 0,synthetic_examples=sum(not h for h,_ in schedule)*BATCH,human_examples=sum(h for h,_ in schedule)*BATCH,replay_examples=replay_done*BATCH,pretrain_examples=(3*PRE*BATCH if did_pretrain else 0)),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',stage=title,block=a.block,arm=label,variant=arm,seed=seed,error=str(e),traceback=traceback.format_exc(),run_seconds=time.monotonic()-t0));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');atom=m=optimizer=grad=ropt=rgrad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=sum(r.get('budget',{}).get('actual_examples',0) for r in report['runs']),completion_reason='all_runs' if done==total else 'technical_failures');save(a.output,report);emit('LAB_SAVED')
if __name__=='__main__':main()
