import argparse,gc,json,time,traceback,os
from pathlib import Path
import numpy as np
from transfer_data import natural_data,natural_arrays,atom_data,atom_arrays
from probe_bank import evaluate
STEPS=2640; NAT=1200; PRE=480; BATCH=8; SEEDS=(42,43,44)
ARMS={'B':'Soru odaklı kontrol','C':'Hizalama · sıfırdan','P':'Hizalama · atomik ön eğitim'}
TOTAL=len(SEEDS)*len(ARMS)

def save(path,o):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def summary(rows):
    stale=[r for r in rows if r['has_stale']];multi=[r for r in rows if r['required']>1]
    return dict(correct=sum(r['correct'] for r in rows),total=len(rows),ghost=sum(r['ghost'] for r in stale),ghost_total=len(stale),missing_multi_values=sum(r['missing'] for r in multi),required_multi_values=sum(r['required'] for r in multi))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    tr,te=natural_data();arrays=natural_arrays(tr);ad=atom_data();aa={k:atom_arrays(v) for k,v in ad.items()};start=time.monotonic()
    report=dict(state='running',version='atom-natural-1',display_name='Anlamın Atomları — Türkçeye Dönüş',config=dict(steps=STEPS,natural_steps=NAT,pre_steps=PRE,batch=BATCH,seeds=SEEDS,arms=ARMS,planned_runs=TOTAL,task='ordered source-span selection; no tool execution or natural answer generation',pretraining='P only: synthetic training stages 2,4,5 with 50% replay; no extra natural sentences; fresh natural optimizer and matched head init',limitation='Repeated 32-case diagnostic; unequal total compute, natural training matched; wider positional tables than previous atomic run'),bank_validation={'natural_train':len(tr),'natural_test':len(te),'atomic_train':{k:len(v) for k,v in ad.items()}},runs=[]);save(a.output,report)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from atom_model import Atom,objective
    from transfer_model import TransferProbe,natural_loss
    from model import signature
    mx.set_default_device(mx.gpu)
    def predict(m,rows):
        out=[]
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH];x,ij,v,q,*_=natural_arrays(rr);z=m(*map(mx.array,(x,ij,v,q)));mx.eval(z);z=np.asarray(z);assert np.isfinite(z).all()
            out.extend(evaluate(r,j.tolist()) for r,j in zip(rr,z.argmax(-1)))
        return out
    def measure(m):
        r=predict(m,te);t=predict(m,tr)
        return dict(new_validation={**summary(r),'rows':r},training_recall=summary(t),heldout_combinations=summary([x for x in r if x['group']=='Z']),contrastive=summary([x for x in r if x['group']=='K']),lexical_syntax=summary([x for x in r if x['group']=='S']),combination_by_relation={str(k):summary([x for x in r if x['group']=='Z' and x['relation']==k]) for k in range(1,5)},multi_value=summary([x for x in r if x['required']>1]),contrastive_pairs=[{'ids':[f'D{i}',f'D{j}'],'both_correct':all(x['correct'] for x in r if x['id'] in (f'D{i}',f'D{j}'))} for i,j in [(17,18),(21,22),(23,24),(25,26)]])
    idx=0
    for seed in SEEDS:
        schedule=np.random.default_rng(seed).integers(len(tr),size=(NAT,BATCH))
        for arm,label in ARMS.items():
            idx+=1;t0=time.monotonic();atom=m=optimizer=grad=None;hist=[];checks=[]
            emit('LAB_RUN',index=idx,total=TOTAL,arm=label,seed=seed)
            try:
                mx.random.seed(seed);atom=Atom('B' if arm=='B' else 'C');_,initial=signature(atom);pre_hash=initial;offset=0
                if arm=='P':
                    optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(atom,objective);rng=np.random.default_rng(seed)
                    for stage in (2,4,5):
                        for step in range(1,PRE+1):
                            prior=[k for k in aa if k<stage];ss=[stage]*BATCH if not prior else [stage]*(BATCH//2)+rng.choice(prior,size=BATCH//2).tolist();rng.shuffle(ss);pairs=[(k,int(rng.integers(len(ad[k])))) for k in ss]
                            batch=[mx.array(np.stack([aa[k][j][i] for k,i in pairs])) for j in range(5)];v,g=grad(atom,*batch);optimizer.update(atom,g);mx.eval(atom.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                            if step in (1,120,240,360,480):hist.append(dict(step=offset+step,phase='atom',loss=v));emit('LAB_PROGRESS',step=offset+step,steps=STEPS,loss=v)
                        offset+=PRE;emit('LAB_ELI5',text=f'Atomik ön eğitim: {stage}. aşama tamamlandı.')
                    _,pre_hash=signature(atom);assert pre_hash!=initial
                # Same natural head initialization for all arms, including pretrained model.
                mx.random.seed(seed+10000);m=TransferProbe(atom);n,natural_initial=signature(m);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,natural_loss)
                # Per-arm progress reports actual work, not skipped pretraining steps.
                progress_start=offset;run_steps=offset+NAT
                for step,ix in enumerate(schedule,1):
                    v,g=grad(m,*[mx.array(a[ix]) for a in arrays]);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v);assert np.isfinite(v)
                    if step in (1,60,120,240,480,720,960,1200):hist.append(dict(step=progress_start+step,natural_step=step,phase='natural',loss=v));emit('LAB_PROGRESS',step=progress_start+step,steps=run_steps,loss=v)
                    if step in (240,1200):
                        tests=measure(m);checks.append(dict(step=step,tests=tests));z=tests['new_validation'];emit('LAB_PROGRESS',step=progress_start+step,steps=run_steps,loss=v,transfer_correct=z['correct'],transfer_total=z['total']);emit('LAB_ELI5',text=f'Doğal konuşma: {z["correct"]}/{z["total"]}.')
                _,final=signature(m);assert final!=natural_initial
                report['runs'].append(dict(status='complete',stage='Türkçeye Dönüş',arm=label,variant=arm,seed=seed,parameters=n,initial_atom_hash=initial,pretrained_atom_hash=pre_hash,initial_hash=natural_initial,final_hash=final,budget={'examples':(NAT+offset)*BATCH,'natural_examples':NAT*BATCH,'atom_examples':offset*BATCH},history=hist,checkpoints=checks,tests=checks[-1]['tests'],run_seconds=time.monotonic()-t0))
            except Exception as e:report['runs'].append(dict(status='failed',stage='Türkçeye Dönüş',arm=label,variant=arm,seed=seed,error=str(e),traceback=traceback.format_exc(),run_seconds=time.monotonic()-t0));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);atom=m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete',seconds=time.monotonic()-start,completed_runs=done,planned_runs=TOTAL,failed_runs=TOTAL-done,completion_reason='all_runs' if done==TOTAL else 'technical_failures');save(a.output,report)
if __name__=='__main__':main()
