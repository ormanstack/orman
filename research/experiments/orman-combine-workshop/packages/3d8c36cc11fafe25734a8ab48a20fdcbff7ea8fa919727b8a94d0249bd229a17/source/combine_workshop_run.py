"""Compare direct selection after matched teaching; supplied subquestions are diagnostic only."""
import argparse,gc,time,traceback
import numpy as np
from combine_workshop_data import ARMS,SEEDS,STEPS,BATCH,banks,validate,components
from goal_data import arrays,training_arrays
from scale_metrics import summarize
from foundation_run import save,emit

def source_scores(r,f):
    # Same source-only decoding for all methods; question/role/padding cannot become output anchors.
    from probe_bank import tokens
    end=len(r['words'])-len(tokens(r['turns'][-1]['text']))-1
    v=np.array(f,copy=True);v[0]=-1e9;v[end:]=-1e9;return v

def intersection(row,parts,logits,reads):
    # Part questions are supplied by the experiment, NOT produced by the model.
    # Each model must independently select real source positions; no gold anchors/count.
    assert len(parts)==len(logits)==len(reads)>0
    f=np.min(np.stack([source_scores(p,x) for p,x in zip(parts,logits)]),axis=0)
    return source_scores(row,f),reads[0]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from relation_chain_model import RelationProbe,objective
    from model import signature
    mx.set_default_device(mx.gpu);data=banks();validate(data);tr,dev,held=data
    ba={k:training_arrays(r,steps=5) for k,r in tr.items()};start=time.monotonic();total=len(SEEDS)*len(ARMS)
    report=dict(state='running',version='combine-workshop-1',display_name='Bilgileri Birleştirme Çalıştayı · Smoke',config=dict(steps=STEPS,batch=BATCH,seeds=SEEDS,arms=ARMS,planned_runs=total,planned_examples=total*STEPS*BATCH,train_rows={k:len(v) for k,v in tr.items()},held_groups={k:len(v) for k,v in held.items()},limitations='Fresh hybrid weights, not continuation of previous checkpoints. Same 576 worlds and sampled indices, same total updates; mixed arm replaces half of single questions with color+location or color+state, so per-axis target distributions and single exposures differ. Location+state and triples never trained. Source-only output mask in both arms, fixed zero threshold. Guided intersection is an inference-only diagnostic using externally supplied subquestions and hard AND over predicted source positions, first component reader; no gold source anchors, target counts or property values from outside question. Not evidence of autonomous parsing. No adaptive replay or real devices, fixed 4-object controlled Turkish. Dev for monitoring only, held once at end.'),runs=[])
    save(a.output,report);emit('LAB_SAVED')
    def predict(m,rows):
        ff=[];zz=[]
        for i in range(0,len(rows),BATCH):
            x,ij,v,q,*_=arrays(rows[i:i+BATCH],steps=0);f,z=m.focused(*map(mx.array,(x,ij,v,q)));mx.eval(f,z);ff.extend(np.asarray(f));zz.extend(np.asarray(z))
        assert np.isfinite(ff).all() and np.isfinite(zz).all();return ff,zz
    def measure(m,rows,guided=False):
        f,z=predict(m,rows);direct=summarize(rows,[source_scores(r,x) for r,x in zip(rows,f)],z)
        if not guided:return direct
        parts=[components(r) for r in rows];flat=sum(parts,[]);ff,zz=predict(m,flat);offset=0;fs=[];zs=[]
        for r,ps in zip(rows,parts):
            n=len(ps);x,y=intersection(r,ps,ff[offset:offset+n],zz[offset:offset+n]);fs.append(x);zs.append(y);offset+=n
        assert offset==len(flat)
        return dict(direct=direct,guided=summarize(rows,fs,zs))
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def live(idx,step,gs,phase='development'):
        metrics={k:dict(correct=gs[k]['correct'],total=gs[k]['total']) for k in ('single','pair_seen','pair_new','triple')}
        rs=gs['triple']['rows'];r=next((r for r in rs if not r['correct']),rs[0]);example={k:r[k] for k in ('context','question','expected','actual')};example['explanation']='Doğru hedef ve kaynak.' if r['correct'] else 'Hedef sayısı yanlış.' if not r['count_correct'] else 'Hedef veya kaynak yanlış.'
        emit('LAB_LIVE',run=idx,step=step,phase=phase,metrics=metrics,example=example)
    idx=0
    for seed in SEEDS:
        schedule=np.random.default_rng(seed).integers(0,len(tr['single']),size=(STEPS,BATCH));initial=None
        for arm,label in ARMS.items():
            idx+=1;t0=time.monotonic();m=optimizer=grad=None;history=[];emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
            try:
                mx.random.seed(seed);m=RelationProbe('hybrid');n,h=signature(m)
                if initial is None:initial=h
                assert h==initial
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                ds={k:measure(m,r) for k,r in dev.items()};live(idx,0,ds);history.append(dict(step=0,development={k:compact(v) for k,v in ds.items()}))
                for step in range(1,STEPS+1):
                    batch=[mx.array(x[schedule[step-1]]) for x in ba[arm]];loss,g=grad(m,*batch);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss)
                    if step==1 or step%25==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step%250==0:
                        ds={k:measure(m,r) for k,r in dev.items()};live(idx,step,ds);history.append(dict(step=step,loss=loss,development={k:compact(v) for k,v in ds.items()}))
                results={k:measure(m,r,True) for k,r in held.items()};final=signature(m)[1];assert h!=final
                direct={k:v['direct'] for k,v in results.items()};guided={k:v['guided'] for k,v in results.items()}
                emit('LAB_ELI5',text=f'{label}: tekil {direct["single"]["correct"]}/72, bilinen ikili {direct["pair_seen"]["correct"]}/72, yeni ikili {direct["pair_new"]["correct"]}/72, üçlü {direct["triple"]["correct"]}/72. Hazır alt sorularla üçlü {guided["triple"]["correct"]}/72.');emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',arm=label,method_id=arm,seed=seed,parameters=n,initial_hash=h,final_hash=final,history=history,held=direct,guided_held=guided,final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in direct.items()},macro_pair_accuracy=sum(v['correct'] for v in direct.values())/sum(v['total'] for v in direct.values())),budget=dict(actual_examples=STEPS*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=label,method_id=arm,seed=seed,error=str(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=done*STEPS*BATCH);save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
