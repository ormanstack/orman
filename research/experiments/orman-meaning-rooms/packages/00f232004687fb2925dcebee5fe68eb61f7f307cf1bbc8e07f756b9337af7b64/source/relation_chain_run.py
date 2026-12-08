import argparse,gc,json,time,traceback,os,hashlib
from pathlib import Path
import numpy as np
from relation_chain_data import MODES,PHASES,SEEDS,STEPS,BATCH,banks,validate
from goal_data import arrays,training_arrays
from scale_metrics import summarize
from foundation_run import save,emit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from relation_chain_model import RelationProbe,objective
    from model import signature,snapshot
    mx.set_default_device(mx.gpu)
    data=banks();validate(data);tr,dev,held=data;ba={k:training_arrays(r) for k,r in tr.items()};start=time.monotonic();total=len(MODES)*len(SEEDS)*len(PHASES)
    report=dict(state='running',version='relation-chain-1',display_name='Anlam Bağları · Gece Vardiyası',config=dict(steps=STEPS,batch=BATCH,seeds=SEEDS,modes=MODES,phases=PHASES,planned_runs=total,planned_examples=total*STEPS*BATCH,train_rows={k:len(v) for k,v in tr.items()},held_groups={k:len(v) for k,v in held.items()},limitations='Fresh initial weights; phases base -> varied -> two branches (new only, replay) use exact previous checkpoints; optimizer reset each phase. Replay replaces half of new examples with old varied examples, equal total not equal new exposures. Window vs direct vs hybrid use identical parameter shapes but different active paths; direct attention is question-conditioned and learns relative positions. Reader, residual and other question pooling unchanged. All training has 0–2 targets, fixed zero threshold; no gold candidate mask at inference. Combined color/location questions never trained; four witness objects each. Final held sets fixed and reported after each stage, never used for selection, stopping or schedule. Tokenizer strips punctuation; surface changes also vary words/casing and question wording. No real devices or unrestricted Turkish. Branch checkpoints saved locally, not report ZIP.'),runs=[])
    save(a.output,report);emit('LAB_SAVED')
    def measure(m,rows):
        ff=[];zz=[]
        for i in range(0,len(rows),BATCH):
            x,ij,v,q,*_=arrays(rows[i:i+BATCH],steps=0);f,z=m.focused(*map(mx.array,(x,ij,v,q)));mx.eval(f,z);ff.extend(np.asarray(f));zz.extend(np.asarray(z))
        assert np.isfinite(ff).all() and np.isfinite(zz).all();return summarize(rows,ff,zz)
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def live(idx,step,gs,phase='development'):
        metrics={k:dict(correct=gs[k]['correct'],total=gs[k]['total']) for k in ('old','varied','novel','location')}
        rs=gs['varied']['rows'];r=next((r for r in rs if not r['correct']),rs[0]);example={k:r[k] for k in ('context','question','expected','actual')};example['explanation']='Doğru hedefler ve kaynaklar.' if r['correct'] else 'Hedef sayısı yanlış.' if not r['count_correct'] else 'Hedef veya kaynak yanlış.'
        emit('LAB_LIVE',run=idx,step=step,phase=phase,metrics=metrics,example=example)
    def weights(path):
        with np.load(path,allow_pickle=False) as w:return [(k,mx.array(w[k])) for k in sorted(w.files)]
    # Schedules shared by architectures and paired branches. Replay keeps exactly the first four new examples per update.
    def schedules(seed):
        rng=np.random.default_rng(seed);return {k:rng.integers(0,len(tr[k]),size=(STEPS,BATCH)) for k in tr}
    def batch(phase,s,step):
        if phase!='replay':return [mx.array(x[s[phase][step]]) for x in ba[phase]]
        return [mx.array(np.concatenate([x[s['new'][step,:4]],y[s['varied'][step,:4]]],axis=0)) for x,y in zip(ba['new'],ba['varied'])]
    idx=0;parents={};initials={};hashes={}
    cpdir=Path(a.output).parent/'relation-chain-checkpoints';cpdir.mkdir(parents=True,exist_ok=True)
    # All three architectures finish the same phase before the next begins.
    for phase,phase_label in PHASES.items():
        for seed in SEEDS:
            s=schedules(seed)
            for mode,mode_label in MODES.items():
                idx+=1;t0=time.monotonic();label=f'{phase_label} · {mode_label}';m=optimizer=grad=None;history=[];emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
                try:
                    mx.random.seed(seed);m=RelationProbe(mode);n,h=signature(m)
                    if seed not in initials:initials[seed]=h
                    assert initials[seed]==h
                    parent='base' if phase=='varied' else 'varied' if phase in ('new','replay') else None
                    if parent:
                        cp=parents[(parent,seed,mode)];m.load_weights(weights(cp));assert signature(m)[1]==hashes[(parent,seed,mode)]
                    initial=signature(m)[1]
                    optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                    # Independent development measurement before weight updates (real retention baseline).
                    ds={k:measure(m,r) for k,r in dev.items()};live(idx,0,ds);history.append(dict(step=0,development={k:compact(v) for k,v in ds.items()}))
                    for step in range(1,STEPS+1):
                        loss,g=grad(m,*batch(phase,s,step-1));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss)
                        if step==1 or step%25==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                        if step%500==0:
                            ds={k:measure(m,r) for k,r in dev.items()};live(idx,step,ds);history.append(dict(step=step,loss=loss,development={k:compact(v) for k,v in ds.items()}))
                    results={k:measure(m,r) for k,r in held.items()};final=signature(m)[1];assert initial!=final
                    cp=cpdir/f'{phase}-{mode}-{seed}.npz';tmp=cp.with_suffix('.tmp.npz');np.savez_compressed(tmp,**dict(snapshot(m)));os.replace(tmp,cp);m.load_weights(weights(cp));assert signature(m)[1]==final
                    parents[(phase,seed,mode)]=cp;hashes[(phase,seed,mode)]=final
                    emit('LAB_ELI5',text=f'{label}: renk {results["old"]["correct"]}/64, yeni anlatım {results["varied"]["correct"]}/64, konum {results["location"]["correct"]}/64.');live(idx,STEPS,ds,'final');emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                    report['runs'].append(dict(status='complete',arm=label,method_id=mode,stage=phase,seed=seed,parameters=n,initial_hash=initial,final_hash=final,parent_stage=parent,history=history,held=results,checkpoint=dict(path=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),verified=True),final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in results.items()},macro_pair_accuracy=sum(v['correct'] for v in results.values())/sum(v['total'] for v in results.values())),budget=dict(actual_examples=STEPS*BATCH,new_examples=STEPS*(BATCH//2 if phase=='replay' else BATCH) if phase in ('new','replay') else 0),run_seconds=time.monotonic()-t0))
                except Exception as e:
                    report['runs'].append(dict(status='failed',arm=label,method_id=mode,stage=phase,seed=seed,error=str(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
                finally:
                    save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                    if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=done*STEPS*BATCH);save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
