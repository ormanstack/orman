"""Controlled feature-density and training-budget diagnosis, no gold information at inference."""
import argparse,gc,time,traceback
import numpy as np
from meaning_balance_data import ARMS,SEEDS,STEPS,BATCH,banks,validate
from goal_data import arrays,training_arrays
from scale_metrics import summarize,calibrate
from combine_workshop_run import source_scores
from foundation_run import save,emit
COMMON=('color','location','pair','new_names','new_colors')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from relation_chain_model import RelationProbe,objective
    from model import signature
    mx.set_default_device(mx.gpu);data=banks();validate(data);tr,dev,held=data
    ba={k:training_arrays(r,steps=5) for k,r in tr.items()};start=time.monotonic();total=len(SEEDS)*len(ARMS)
    report=dict(state='running',version='meaning-balance-1',display_name='Anlamın Dengesi Operasyonu · Smoke',config=dict(steps=STEPS,batch=BATCH,seeds=SEEDS,arms=ARMS,planned_runs=total,planned_examples=total*STEPS*BATCH,train_rows={k:len(v) for k,v in tr.items()},held_groups={a:{k:len(v) for k,v in g.items()} for a,g in held.items()},limitations='Fresh hybrid weights, identical initialization, schedule and objective. Not an exact reproduction of the previous sequential chain. Same underlying worlds, queries and target cardinalities in first three arms; padding adds constant neutral words, not matched lexical entropy. Active replaces one third of color/location queries with status queries; fewer old exposures at equal budget. No pairs/triples trained. 1000/2000/3000 step dev trajectory, final held only. Fixed zero threshold is primary; dev-calibrated threshold and oracle count/ranking are diagnostics. Different number of held groups; aggregate only common groups. No real devices, unrestricted Turkish or autonomous decomposition.'),runs=[])
    save(a.output,report);emit('LAB_SAVED')
    def predict(m,rows):
        ff=[];zz=[]
        for i in range(0,len(rows),BATCH):
            x,ij,v,q,*_=arrays(rows[i:i+BATCH],steps=0);f,z=m.focused(*map(mx.array,(x,ij,v,q)));mx.eval(f,z);ff.extend(np.asarray(f));zz.extend(np.asarray(z))
        assert np.isfinite(ff).all() and np.isfinite(zz).all();return [source_scores(r,f) for r,f in zip(rows,ff)],zz
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def live(idx,step,gs,phase='development'):
        metrics={k:dict(correct=gs[k]['correct'],total=gs[k]['total']) for k in ('color','location','pair','new_names')}
        rs=gs['color']['rows'];r=next((r for r in rs if not r['correct']),rs[0]);example={k:r[k] for k in ('context','question','expected','actual')};example['explanation']='Doğru hedef ve kaynak.' if r['correct'] else 'Hedef sayısı yanlış.' if not r['count_correct'] else 'Hedef veya kaynak yanlış.'
        emit('LAB_LIVE',run=idx,step=step,phase=phase,metrics=metrics,example=example)
    def evaluate(m,bank):return {k:summarize(r,*predict(m,r)) for k,r in bank.items()}
    idx=0
    for seed in SEEDS:
        schedule=np.random.default_rng(seed).integers(0,len(tr['base']),size=(STEPS,BATCH));initial=None
        for arm,label in ARMS.items():
            idx+=1;t0=time.monotonic();m=optimizer=grad=None;history=[];emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
            try:
                mx.random.seed(seed);m=RelationProbe('hybrid');n,h=signature(m)
                if initial is None:initial=h
                assert initial==h
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                ds=evaluate(m,dev[arm]);live(idx,0,ds);history.append(dict(step=0,development={k:compact(v) for k,v in ds.items()}))
                for step in range(1,STEPS+1):
                    batch=[mx.array(x[schedule[step-1]]) for x in ba[arm]];loss,g=grad(m,*batch);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss)
                    if step==1 or step%25==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step%500==0:
                        ds=evaluate(m,dev[arm]);live(idx,step,ds);history.append(dict(step=step,loss=loss,development={k:compact(v) for k,v in ds.items()}))
                # Calibrate only on common single-condition dev questions; primary decoder remains unchanged.
                calrows=dev[arm]['color']+dev[arm]['location'];cf,_=predict(m,calrows);threshold,dev_correct=calibrate(calrows,cf)
                direct={};calibrated={}
                for k,r in held[arm].items():
                    f,z=predict(m,r);direct[k]=summarize(r,f,z);calibrated[k]=compact(summarize(r,f,z,threshold))
                final=signature(m)[1];assert h!=final
                emit('LAB_ELI5',text=f'{label}: renk {direct["color"]["correct"]}/72, konum {direct["location"]["correct"]}/72, ikili {direct["pair"]["correct"]}/72.');live(idx,STEPS,direct,'final');emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',arm=label,method_id=arm,seed=seed,parameters=n,initial_hash=h,final_hash=final,history=history,held=direct,calibration=dict(threshold=threshold,dev_selection_correct=dev_correct,dev_total=len(calrows),held=calibrated),final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in direct.items()},macro_pair_accuracy=sum(direct[k]['correct'] for k in COMMON)/sum(direct[k]['total'] for k in COMMON)),budget=dict(actual_examples=STEPS*BATCH,status_examples=int(sum(tr[arm][int(i)]['axes']==(2,) for i in schedule.ravel()))),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=label,method_id=arm,seed=seed,error=str(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=done*STEPS*BATCH);save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
