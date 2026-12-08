import argparse,gc,json,time,traceback,os
from pathlib import Path
import numpy as np
from transfer_data import natural_data,natural_arrays,atom_data,atom_arrays
from probe_bank import evaluate
from atom_bank import bank,validate
STEPS=2520; NAT=720; PRE=480; BATCH=8; SEEDS=(42,43,44)
from bridge_data import load_bridge
from selection_diagnostics import inspect_prediction,diagnostics
import hashlib
REPLAY_EVERY=2
ARMS={'M':'Kontrol · paralel','Q':'Soru odağı','R':'Seçim geri besleme','A':'Odak + geri besleme'}
TOTAL=len(SEEDS)*len(ARMS)

def save(path,o):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def summary(rows):
    stale=[r for r in rows if r['has_stale']];multi=[r for r in rows if r['required']>1]
    return dict(correct=sum(r['correct'] for r in rows),total=len(rows),ghost=sum(r['ghost'] for r in stale),ghost_total=len(stale),missing_multi_values=sum(r['missing'] for r in multi),required_multi_values=sum(r['required'] for r in multi))
def schedules(bridge,old,seed):
    rng=np.random.default_rng(seed)
    blocks=[rng.choice([i for i,r in enumerate(bridge) if r['group']==str(g)],size=(NAT//4,BATCH),replace=True) for g in range(1,5)]
    staged=np.concatenate(blocks,axis=0);mixed=staged.ravel().copy();rng.shuffle(mixed)
    return {'O':np.random.default_rng(seed).integers(len(old),size=(NAT,BATCH)), 'M':mixed.reshape(NAT,BATCH),'G':staged}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    tr,te=natural_data();bridge=load_bridge();bt=[r for r in bridge if r['id'].startswith('E') and not r['hold']];be=[r for r in bridge if r['id'].startswith('S')];old_arrays=natural_arrays(tr);bridge_arrays=natural_arrays(bt);ad=atom_data();aa={k:atom_arrays(v) for k,v in ad.items()};start=time.monotonic()
    held=bank();validate(held);atomic_eval={k:{g:atom_arrays(rs) for g,rs in held[k][1].items() if rs} for k in (2,4,5)}
    report=dict(state='running',version='selection-anatomy-1',display_name='Seçimin Anatomisi',config=dict(steps=STEPS,natural_steps=NAT,pre_steps=PRE,batch=BATCH,seeds=SEEDS,arms=ARMS,planned_runs=TOTAL,task='ordered source-span selection; no tool execution or natural answer generation',pretraining='Shared exact atomic snapshot and common head weights per seed; identical mixed bridge schedule and replay for all four arms. R/A add feedback parameters.',limitation='Reused bridge 60 and old 32 diagnostics; neither independent confirmation; no lexical separation. Ordered value-core selection only. Oracle count is evaluation only. Equal examples, not equal FLOPs; R/A extra parameters.',replay_every=REPLAY_EVERY),bank_validation={'natural_train':len(tr),'natural_test':len(te),'bridge_train':len(bt),'bridge_test':len(be),'bridge_held':[{'id':r['id'],'reason':r['hold']} for r in bridge if r['hold']],'atomic_train':{k:len(v) for k,v in ad.items()}},runs=[]);save(a.output,report)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from atom_model import Atom,objective
    from transfer_model import natural_loss
    from selection_model import SelectionProbe
    from model import signature,snapshot
    mx.set_default_device(mx.gpu)
    def predict(m,rows):
        out=[]
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH];x,ij,v,q,*_=natural_arrays(rr);z=m(*map(mx.array,(x,ij,v,q)));mx.eval(z);z=np.asarray(z);assert np.isfinite(z).all()
            out.extend(inspect_prediction(r,j) for r,j in zip(rr,z))
        return out
    def measure(m):
        r=predict(m,te);t=predict(m,tr)
        return dict(new_validation={**summary(r),'rows':r},training_recall=summary(t),heldout_combinations=summary([x for x in r if x['group']=='Z']),contrastive=summary([x for x in r if x['group']=='K']),lexical_syntax=summary([x for x in r if x['group']=='S']),combination_by_relation={str(k):summary([x for x in r if x['group']=='Z' and x['relation']==k]) for k in range(1,5)},multi_value=summary([x for x in r if x['required']>1]),contrastive_pairs=[{'ids':[f'D{i}',f'D{j}'],'both_correct':all(x['correct'] for x in r if x['id'] in (f'D{i}',f'D{j}'))} for i,j in [(17,18),(21,22),(23,24),(25,26)]])
    def bridge_measure(m):
        r=predict(m,be)
        for x in r:
            x.pop('ghost',None);x.pop('has_stale',None)
        def compact(rr):
            return dict(correct=sum(x['correct'] for x in rr),total=len(rr),missing_values=sum(x['missing'] for x in rr),required_values=sum(x['required'] for x in rr))
        byid={x['id']:x for x in r}
        pairs=[dict(ids=[f'S{i}',f'S{i+1}'],both_correct=byid[f'S{i}']['correct'] and byid[f'S{i+1}']['correct']) for i in range(47,61,2)]
        return {**compact(r),'rows':r,'by_group':{str(g):compact([x for x in r if x['group']==str(g)]) for g in range(1,5)},'single_value':compact([x for x in r if x['required']==1]),'multi_value':compact([x for x in r if x['required']>1]),'contrastive_pairs':pairs,'pair_correct':sum(p['both_correct'] for p in pairs),'pair_total':len(pairs),'non_world_knowledge':compact([x for x in r if not x['world_knowledge']]),'selection_diagnostics':diagnostics(r),'multi_diagnostics':diagnostics([x for x in r if x['required']>1])}
    def atom_measure(atom):
        result={}
        for stage,groups in atomic_eval.items():
            result[str(stage)]={}
            for group,arrays_eval in groups.items():
                x,q,mask,y,_=arrays_eval; correct=0
                for i in range(0,len(x),32):
                    z,_=atom(*map(mx.array,(x[i:i+32],q[i:i+32],mask[i:i+32])));mx.eval(z)
                    z=np.asarray(z);assert np.isfinite(z).all()
                    correct+=int(y[i:i+32][np.arange(len(z)),z.argmax(-1)].sum())
                result[str(stage)][group]=dict(correct=correct,total=len(x))
        return result
    idx=0
    for seed in SEEDS:
        shared=None;shared_hash=None;shared_initial=None;shared_head_hash=None;shared_extra_hash=None
        plan=schedules(bt,tr,seed)
        for arm,label in ARMS.items():
            schedule=plan['M'];arrays=bridge_arrays;idx+=1;t0=time.monotonic();atom=m=optimizer=grad=replay_optimizer=replay_grad=None;hist=[];checks=[]
            emit('LAB_RUN',index=idx,total=TOTAL,arm=label,seed=seed)
            try:
                mx.random.seed(seed);atom=Atom('C');_,initial=signature(atom);pre_hash=initial;offset=0
                run_steps=3*PRE+NAT+(NAT//REPLAY_EVERY)
                if shared is None:
                    optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(atom,objective);rng=np.random.default_rng(seed)
                    for stage in (2,4,5):
                        for step in range(1,PRE+1):
                            prior=[k for k in aa if k<stage];ss=[stage]*BATCH if not prior else [stage]*(BATCH//2)+rng.choice(prior,size=BATCH//2).tolist();rng.shuffle(ss);pairs=[(k,int(rng.integers(len(ad[k])))) for k in ss]
                            batch=[mx.array(np.stack([aa[k][j][i] for k,i in pairs])) for j in range(5)];v,g=grad(atom,*batch);optimizer.update(atom,g);mx.eval(atom.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                            if step in (1,120,240,360,480):hist.append(dict(step=offset+step,phase='atom',loss=v));emit('LAB_PROGRESS',step=offset+step,steps=run_steps,loss=v)
                        offset+=PRE;emit('LAB_ELI5',text=f'Atomik ön eğitim: {stage}. aşama tamamlandı.')
                    _,pre_hash=signature(atom);assert pre_hash!=initial
                    shared=snapshot(atom);shared_hash=pre_hash;shared_initial=initial
                else:
                    atom.load_weights([(k,mx.array(v)) for k,v in shared]);_,pre_hash=signature(atom);assert pre_hash==shared_hash
                    initial=shared_initial;offset=3*PRE
                    emit('LAB_PROGRESS',step=offset,steps=run_steps)
                    emit('LAB_ELI5',text='Aynı ön eğitim ağırlıkları geri yüklendi.')
                before=atom_measure(atom)
                # Same shared natural head initialization and pretrained atom for all arms.
                mx.random.seed(seed+10000);m=SelectionProbe(atom,arm);n,natural_initial=signature(m)
                # Common initialization is verified by name and bytes. Added feedback weights are separately matched.
                weights=snapshot(m); common=hashlib.sha256(); extra=hashlib.sha256()
                for name,value in weights:
                    dest=extra if name.startswith('feedback.') else common
                    dest.update(name.encode());dest.update(value.tobytes())
                common_hash=common.hexdigest();extra_hash=extra.hexdigest() if arm in ('R','A') else None
                if shared_head_hash is None:shared_head_hash=common_hash
                assert common_hash==shared_head_hash
                if arm in ('R','A'):
                    if shared_extra_hash is None:shared_extra_hash=extra_hash
                    assert extra_hash==shared_extra_hash
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,natural_loss)
                # Logical progress includes shared pretraining; actual budget counts it once.
                progress_start=offset;run_steps=offset+NAT+(NAT//REPLAY_EVERY)
                replay_count=0
                if arm in ARMS:
                    replay_rng=np.random.default_rng(seed+12345);replay_optimizer=opt.AdamW(learning_rate=.0005,weight_decay=.01);replay_grad=nn.value_and_grad(atom,objective)
                for step,ix in enumerate(schedule,1):
                    v,g=grad(m,*[mx.array(a[ix]) for a in arrays]);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                    if step%REPLAY_EVERY==0:
                        ss=replay_rng.choice(list(aa),size=BATCH);pairs=[(int(k),int(replay_rng.integers(len(ad[int(k)])))) for k in ss]
                        batch=[mx.array(np.stack([aa[k][j][i] for k,i in pairs])) for j in range(5)]
                        rv,rg=replay_grad(atom,*batch);replay_optimizer.update(atom,rg);mx.eval(atom.parameters(),replay_optimizer.state,rv);rv=float(rv);assert np.isfinite(rv);replay_count+=1
                    if step in (1,60,120,240,480,720,960,1200):hist.append(dict(step=progress_start+step+replay_count,natural_step=step,phase='natural',loss=v));emit('LAB_PROGRESS',step=progress_start+step+replay_count,steps=run_steps,loss=v)
                    if step in (180,360,540,720):
                        tests=measure(m);retained=atom_measure(atom);checks.append(dict(step=step,tests=tests,atomic_retention=retained));z=tests['new_validation'];emit('LAB_PROGRESS',step=progress_start+step+replay_count,steps=run_steps,loss=v);emit('LAB_ELI5',text=f'Eski teşhis sınavı: {z["correct"]}/{z["total"]}.')
                independent=bridge_measure(m); bridge_recall=summary(predict(m,bt));emit('LAB_PROGRESS',step=run_steps,steps=run_steps,transfer_correct=independent['correct'],transfer_total=independent['total']);emit('LAB_ELI5',text=f'Yeni köprü sınavı: {independent["correct"]}/{independent["total"]}.')
                _,final=signature(m);assert final!=natural_initial
                _,atom_final=signature(atom)
                assert pre_hash==shared_hash
                report['runs'].append(dict(status='complete',stage='Seçimin Anatomisi',arm=label,variant=arm,seed=seed,parameters=n,initial_atom_hash=initial,pretrained_atom_hash=pre_hash,initial_hash=natural_initial,common_initial_hash=common_hash,feedback_initial_hash=extra_hash,final_hash=final,final_atom_hash=atom_final,atomic_before_natural=before,budget={'examples':(NAT+offset+replay_count)*BATCH,'natural_examples':NAT*BATCH,'atom_examples':(offset+replay_count)*BATCH,'replay_examples':replay_count*BATCH,'actual_examples':(NAT+replay_count+(offset if arm=='M' else 0))*BATCH},history=hist,checkpoints=checks,tests={'old_diagnostic':checks[-1]['tests'],'new_validation':independent,'multi_value':independent['multi_value'],'contrastive_pairs':independent['contrastive_pairs'],'bridge_training_recall':bridge_recall},bridge_validation=independent,training_group_exposures={str(g):sum(bt[int(i)]['group']==str(g) for i in schedule.ravel()) for g in range(1,5)} ,run_seconds=time.monotonic()-t0))
            except Exception as e:report['runs'].append(dict(status='failed',stage='Seçimin Anatomisi',arm=label,variant=arm,seed=seed,error=str(e),traceback=traceback.format_exc(),run_seconds=time.monotonic()-t0));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);atom=m=optimizer=grad=replay_optimizer=replay_grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete',seconds=time.monotonic()-start,completed_runs=done,planned_runs=TOTAL,failed_runs=TOTAL-done,completion_reason='all_runs' if done==TOTAL else 'technical_failures');save(a.output,report)
if __name__=='__main__':main()
