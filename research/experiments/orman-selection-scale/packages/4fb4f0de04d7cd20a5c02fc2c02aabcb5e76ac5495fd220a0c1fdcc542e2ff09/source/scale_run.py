import argparse,gc,json,time,traceback,os,hashlib
from pathlib import Path
import numpy as np
from scale_data import ARMS,SEEDS,STEPS,BATCH,banks,validate
from scale_metrics import summarize,calibrate
from goal_data import arrays,training_arrays
from foundation_run import save,emit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from scale_model import ScaleProbe
    from model import signature,snapshot
    from foundation_loss import objective
    mx.set_default_device(mx.gpu);data=banks();validate(data);tr,ze,dev,held=data;devrows=sum(dev.values(),[]);start=time.monotonic();total=len(ARMS)*len(SEEDS)
    report=dict(state='running',version='selection-scale-1',display_name='Seçimin Ölçeği',config=dict(steps=STEPS,seeds=SEEDS,arms=ARMS,batch=BATCH,planned_runs=total,planned_examples=total*STEPS*BATCH,train_rows=384,development_rows=len(devrows),held_groups={k:len(v) for k,v in held.items()},limitations='Fresh weights; forward window + hard negatives + no loop retained from I. No learned boundaries or pretraining. Source facts are fixed 4-word clauses; ten-object inputs use previously untrained absolute positions and longer sequences. Cardinality and context length are separately compared at fixed ten objects, but both differ from training for 5/9. Learned threshold is a scalar reparameterization, not independent matching architecture; posthoc calibration uses only small development cases including zero, so calibrated zero results are not zero-shot. All nonpadding tokens are eligible in actual decoder; gold anchors/count only used in evaluation. Live observations are development results, never held-out final tests. New name/color split is lexical, not new syntax. Zero targets mean no matching stated color, not reasoning about unknown properties.'),runs=[]);save(a.output,report);emit('LAB_SAVED')
    def raw(m,rows):
        ff=[];zz=[]
        for i in range(0,len(rows),BATCH):
            x,ij,v,q,*_=arrays(rows[i:i+BATCH],steps=0);f,z=m.focused(*map(mx.array,(x,ij,v,q)));mx.eval(f,z);ff.extend(np.asarray(f));zz.extend(np.asarray(z))
        assert np.isfinite(ff).all() and np.isfinite(zz).all();return ff,zz
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def live(index,step,g,phase='development'):
        empty=g['rows'][:len(dev['0'])];nonempty=g['rows'][len(dev['0']):];metrics={'select':dict(correct=g['selection'],total=g['total']),'count':dict(correct=g['count_correct'],total=g['total']),'empty':dict(correct=sum(r['correct'] for r in empty),total=len(empty)),'read':dict(correct=g['oracle_read'],total=g['oracle_read_total'])}
        s=next((r for r in nonempty if not r['correct']),g['rows'][0]);example={k:s[k] for k in ('context','question','expected','actual')};example['explanation']='Doğru hedefler ve kaynaklar.' if s['correct'] else 'Yanlış hedef sayısı.' if not s['count_correct'] else 'Hedefler karıştı.' if not s['selection'] else 'Hedef doğru, okuma hatalı.'
        emit('LAB_LIVE',run=index,step=step,phase=phase,metrics=metrics,example=example)
    idx=0
    for seed in SEEDS:
        initial=None; rng=np.random.default_rng(seed);schedule=rng.integers(0,len(tr),size=(STEPS,BATCH))
        for arm,(dynamic,empty) in ARMS.items():
            idx+=1;t0=time.monotonic();m=optimizer=grad=None;history=[];emit('LAB_RUN',index=idx,total=total,arm=arm,seed=seed)
            try:
                mx.random.seed(seed);m=ScaleProbe(dynamic);n,h=signature(m)
                if initial is None:initial=h
                assert h==initial
                train=ze if empty else tr;ba=training_arrays(train,steps=3);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                for step,ii in enumerate(schedule,1):
                    batch=[mx.array(x[ii]) for x in ba];loss,g=grad(m,*batch);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss)
                    if step==1 or step%20==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step in (1,120,240,360,STEPS):
                        d=summarize(devrows,*raw(m,devrows));live(idx,step,d);history.append(dict(step=step,loss=loss,development=compact(d)))
                f,z=raw(m,devrows);d=summarize(devrows,f,z);threshold,score=calibrate(devrows,f)
                train_probe=summarize(train[:64],*raw(m,train[:64]));results={};calibrated={}
                for key,rows in held.items():
                    f,z=raw(m,rows);results[key]=summarize(rows,f,z);calibrated[key]=compact(summarize(rows,f,z,threshold))
                final=signature(m)[1];assert h!=final
                cp=Path(a.output).parent/f'scale-{arm}-{seed}.npz';tmp=cp.with_suffix('.tmp.npz');np.savez_compressed(tmp,**dict(snapshot(m)));os.replace(tmp,cp)
                with np.load(cp,allow_pickle=False) as w:m.load_weights([(k,mx.array(w[k])) for k in sorted(w.files)])
                assert signature(m)[1]==final
                emit('LAB_ELI5',text=f'{arm}: 0 hedef {results["known_ten_0"]["correct"]}/20; 5 hedef {results["known_ten_5"]["correct"]}/20; 9 hedef {results["known_ten_9"]["correct"]}/20.');live(idx,STEPS,d,'final');emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',arm=arm,seed=seed,parameters=n,initial_hash=h,final_hash=final,history=history,train_probe=train_probe,development=d,calibration=dict(threshold=threshold,dev_selection=score,dev_total=len(devrows)),held=results,calibrated_held=calibrated,checkpoint=dict(path=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),verified=True),final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in results.items()},macro_pair_accuracy=sum(v['correct'] for v in results.values())/sum(v['total'] for v in results.values())),budget=dict(actual_examples=STEPS*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=arm,seed=seed,error=str(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=done*STEPS*BATCH);save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
