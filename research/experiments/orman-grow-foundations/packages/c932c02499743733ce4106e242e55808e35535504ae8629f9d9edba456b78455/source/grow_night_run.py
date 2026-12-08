"""Grow precursor: guided vs learned routing, composition, replay, adaptive curriculum."""
import argparse,gc,time,traceback,os,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from grow_night_data import *
from goal_data import arrays
from rooms_data import routes
from scale_metrics import summarize,calibrate
from combine_workshop_run import source_scores,intersection
from foundation_run import save,emit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from rooms_model import RoomProbe,objective
    from model import signature,snapshot
    mx.set_default_device(mx.gpu);data=banks();validate(data);pools,dev,held=data;ba=batches(pools);plan=specs();total=len(plan)*len(SEEDS);start=time.monotonic()
    report=dict(state='running',version='grow-foundations-1',display_name='Grow Temelleri · Gece Vardiyası',config=dict(steps=STEPS,batch=BATCH,seeds=SEEDS,plan=plan,planned_runs=total,planned_examples=total*STEPS*BATCH,bank_seed=2026120684,held_groups={k:len(v) for k,v in held.items()},limitations='Fresh worlds in same synthetic template family. Gold route only separate control; taught router gets axis labels during training only, not inference. Three pair types trained in mixed branch; triple never trained. Supplied subquestions and logical intersection are diagnostic only, not learned decomposition. Replay equal total updates, fewer new lessons as old fraction grows. Old/new pools share training worlds, not held worlds. Adaptive schedule uses dev accuracy only, not self-generated questions or held labels; 2 pair examples per batch in both curricula. All stages reset optimizer, exact parent weights verified. No true autonomous Grow, no real devices, no natural Turkish transfer. Confidence min absolute decision logit is heuristic, not probability; threshold chosen on development only. Fixed zero threshold primary. Technical pilot uses training batch only.'),runs=[])
    save(a.output,report);emit('LAB_SAVED')
    def train_batch(s,seed,step,probs):
        ks,ii=schedule(s['kind'],s['replay'],seed,step,probs)
        return [mx.array(np.stack([ba[k][j][int(i)] for k,i in zip(ks,ii)])) for j in range(len(ba['single']))],ks
    def make(s,seed):
        mx.random.seed(seed);m=RoomProbe(s['mode']);m.route_loss_weight=s['weight'];return m
    # Technical smoke on the actual local MLX device, all three inference paths and auxiliary gradient.
    for s in (plan[0],plan[1],plan[4]):
        m=make(s,42);o=opt.AdamW(learning_rate=.001,weight_decay=.01);g=nn.value_and_grad(m,objective);b,_=train_batch(s,42,0,None)
        h=signature(m)[1];loss,gr=g(m,*b);o.update(m,gr);mx.eval(m.parameters(),o.state,loss);assert np.isfinite(float(loss)) and signature(m)[1]!=h
        m=o=g=gr=None;gc.collect()
    report['technical_pilot']='passed';save(a.output,report);emit('LAB_ELI5',text='Teknik ön kontrol başarılı; eğitim başlıyor.')
    def predict(m,rows):
        ff=[];zz=[];rr=[]
        for i in range(0,len(rows),BATCH):
            rs=rows[i:i+BATCH];x,ij,v,q,*_=arrays(rs,steps=0);route=mx.array(routes(rs)) if m.room_mode=='separate' else None
            f,z,rt=m.focused(*map(mx.array,(x,ij,v,q)),route,return_routes=True);mx.eval(f,z,rt);ff.extend(np.asarray(f));zz.extend(np.asarray(z));rr.extend(np.asarray(rt))
        assert np.isfinite(ff).all() and np.isfinite(zz).all() and np.isfinite(rr).all()
        return [source_scores(r,f) for r,f in zip(rows,ff)],zz,np.asarray(rr)
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def evaluate(m,bank):return {k:summarize(rs,*predict(m,rs)[:2]) for k,rs in bank.items()}
    def live(idx,step,gs,phase='development'):
        metrics={k:dict(correct=gs[k]['correct'],total=gs[k]['total']) for k in ('color','location','status','triple')};r=next((r for r in gs['color']['rows'] if not r['correct']),gs['color']['rows'][0]);ex={k:r[k] for k in ('context','question','expected','actual')};ex['explanation']='Doğru hedef ve kaynak.' if r['correct'] else 'Hedef sayısı yanlış.' if not r['count_correct'] else 'Hedef veya kaynak yanlış.';emit('LAB_LIVE',run=idx,step=step,phase=phase,metrics=metrics,example=ex)
    def decompose(m,rs):
        parts=[[rebuild(r,(a,),f'diagnostic-{a}') for a in r['axes']] for r in rs];ff,zz,_=predict(m,sum(parts,[]));fs=[];zs=[];at=0
        for r,p in zip(rs,parts):
            n=len(p);f,z=intersection(r,p,ff[at:at+n],zz[at:at+n]);fs.append(f);zs.append(z);at+=n
        return summarize(rs,fs,zs)
    def confidence(rows,fs):
        from probe_bank import tokens
        return np.asarray([float(np.min(np.abs(f[1:len(r['words'])-len(tokens(r['turns'][-1]['text']))-1]))) for r,f in zip(rows,fs)])
    def selective(scores,correct,threshold):
        mask=np.asarray(scores)>=threshold;return dict(accepted=int(mask.sum()),total=len(mask),correct=int(np.sum(np.asarray(correct)&mask)),threshold=float(threshold))
    def checkpoint(m,path):
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**dict(snapshot(m)));os.replace(tmp,path)
    def load(m,path):
        with np.load(path,allow_pickle=False) as w:m.load_weights([(k,mx.array(w[k])) for k in sorted(w.files)])
    cpdir=Path(a.output).parent/'grow-foundations-checkpoints';cpdir.mkdir(parents=True,exist_ok=True);parents={};initials={};idx=0
    for s in plan:
        for seed in SEEDS:
            idx+=1;t0=time.monotonic();m=optimizer=grad=None;history=[];done=0;counts=Counter();emit('LAB_RUN',index=idx,total=total,arm=s['label'],seed=seed)
            try:
                m=make(s,seed);n,h=signature(m);assert initials.setdefault(seed,h)==h
                if s['parent']:
                    path,expected=parents[s['parent'],seed];load(m,path);assert signature(m)[1]==expected
                initial=signature(m)[1];optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                ds=evaluate(m,dev);live(idx,0,ds);probs=probabilities(ds);history.append(dict(step=0,development={k:compact(v) for k,v in ds.items()},next_probabilities=probs.tolist()))
                for step in range(1,STEPS+1):
                    b,ks=train_batch(s,seed,step-1,probs);loss,g=grad(m,*b);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss);counts.update(ks);done=step
                    if step==1 or step%50==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step%1500==0:
                        ds=evaluate(m,dev);live(idx,step,ds);probs=probabilities(ds);history.append(dict(step=step,loss=loss,development={k:compact(v) for k,v in ds.items()},next_probabilities=probs.tolist(),presentations=dict(counts)))
                calrows=sum([dev[k] for k in GROUPS],[]);cf,cz,_=predict(m,calrows);threshold,dc=calibrate(calrows,cf);cv=confidence(calrows,cf);cuts=[float(np.quantile(cv,q)) for q in (0,.25,.5,.75,.9)]
                direct={};routing={};cal={};conf={}
                for k,rs in held.items():
                    f,z,rt=predict(m,rs);d=summarize(rs,f,z);direct[k]=d;cal[k]=compact(summarize(rs,f,z,threshold));routing[k]=dict(mean=rt.mean(0).tolist(),argmax_counts=np.bincount(rt.argmax(1),minlength=3).tolist());v=confidence(rs,f);ok=[r['correct'] for r in d['rows']];conf[k]=dict(scores=v.tolist(),curve=[selective(v,ok,c) for c in cuts])
                comp={k:decompose(m,held[k]) for k in ('pair','triple')};final=signature(m)[1];assert final!=initial
                path=cpdir/f'{s["id"]}-{seed}.npz';checkpoint(m,path);load(m,path);assert signature(m)[1]==final;parents[s['id'],seed]=(path,final)
                live(idx,STEPS,direct,'final');emit('LAB_PROGRESS',step=STEPS,steps=STEPS);emit('LAB_ELI5',text=f'{s["label"]}: renk {direct["color"]["correct"]}/72, üç koşul {direct["triple"]["correct"]}/72.')
                report['runs'].append(dict(status='complete',arm=s['label'],method_id=s['id'],seed=seed,stage=s,parameters=n,initial_hash=initial,final_hash=final,history=history,held=direct,diagnostic_intersection=comp,routing=routing,calibration=dict(threshold=threshold,dev_selection_correct=dc,dev_total=len(calrows),held=cal),confidence=conf,checkpoint=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in direct.items()},macro_pair_accuracy=sum(v['correct'] for v in direct.values())/sum(v['total'] for v in direct.values())),budget=dict(actual_examples=done*BATCH,presentations=dict(counts)),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=s['label'],method_id=s['id'],seed=seed,error=str(e),traceback=traceback.format_exc(),history=history,budget=dict(actual_examples=done*BATCH,presentations=dict(counts))));report.update(state='error',seconds=time.monotonic()-start,completed_runs=sum(r['status']=='complete' for r in report['runs']),failed_runs=1,actual_examples_completed=sum(r['budget']['actual_examples'] for r in report['runs']));save(a.output,report);emit('LAB_SAVED');raise
            finally:
                save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    report.update(state='complete',seconds=time.monotonic()-start,completed_runs=total,failed_runs=0,actual_examples_completed=sum(r['budget']['actual_examples'] for r in report['runs']));save(a.output,report);emit('LAB_SAVED')
if __name__=='__main__':main()
