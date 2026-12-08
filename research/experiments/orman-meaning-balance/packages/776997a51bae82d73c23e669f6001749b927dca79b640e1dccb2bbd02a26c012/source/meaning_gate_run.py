import argparse,gc,json,time,traceback,os,hashlib
from pathlib import Path
import numpy as np
from meaning_gate_data import ARMS,SEEDS,STEPS,BATCH,banks,validate,extra,STYLES
from scale_metrics import summarize
from goal_data import arrays,training_arrays
from foundation_run import save,emit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from meaning_gate_model import GateProbe,objective
    from model import signature,snapshot
    mx.set_default_device(mx.gpu);data=banks();validate(data);tr,dev,held=data;start=time.monotonic();total=len(ARMS)*len(SEEDS)
    report=dict(state='running',version='meaning-gates-1',display_name='Anlam Sınırlarını Keşfetmek',config=dict(steps=STEPS,seeds=SEEDS,arms=ARMS,batch=BATCH,planned_runs=total,planned_examples=total*STEPS*BATCH,train_rows=len(tr),development_rows=sum(map(len,dev.values())),held_groups={k:len(v) for k,v in held.items()},limitations='Fresh weights, fixed threshold with 12.5% empty targets; same seven-token forward window, same hard-negative objective and reader in all arms. Gold fact boundaries enter only oracle control, including at inference; not a deployable method. Learned gate receives raw punctuation and neighboring position-free word features; no boundary supervision. Products may attenuate distant evidence; gate statistics diagnostic only. Shared contextual attention and residual can bypass local mask. Punctuation is retained in separate raw features; original tokenization strips it. Cross-sentence case also changes casing. Final groups pair identical worlds across surface forms; no general daily-language claim. All valid tokens eligible for selection, no gold count. Live results are independent development probes.'),runs=[]);save(a.output,report);emit('LAB_SAVED')
    def raw(m,rows):
        ff=[];zz=[];gg=[]
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH];x,ij,v,q,*_=arrays(rr,steps=0);marks,oracle=extra(rr)
            f,z,g=m.focused(*map(mx.array,(x,ij,v,q,marks,oracle)),return_gates=True);mx.eval(f,z,g)
            ff.extend(np.asarray(f));zz.extend(np.asarray(z));gg.extend(np.asarray(g))
        assert np.isfinite(ff).all() and np.isfinite(zz).all() and np.isfinite(gg).all();return ff,zz,gg
    def measure(m,rows):
        f,z,g=raw(m,rows);out=summarize(rows,f,z);inside=[];ends=[];distance=[]
        for r,gate in zip(rows,g):
            for anchor,end in zip(r['anchors'],r['fact_ends']):
                inside.extend(map(float,gate[anchor:end]));distance.append(float(np.prod(gate[anchor:end])))
            ends.extend(float(gate[j]) for j in r['fact_ends'][:-1])
        out['gate_diagnostics']=dict(inside_mean=float(np.mean(inside)),between_mean=float(np.mean(ends)),anchor_to_color_product_mean=float(np.mean(distance))) if m.mode=='learned' else None
        return out
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def live(index,step,groups,phase='development'):
        metrics={s:dict(correct=groups[s]['correct'],total=groups[s]['total']) for s in STYLES}
        rs=groups['cross_sentence']['rows'];r=next((r for r in rs if not r['correct']),rs[0]);example={k:r[k] for k in ('context','question','expected','actual')};example['explanation']='Doğru kaynaklar.' if r['correct'] else 'Seçilen hedef sayısı farklı.' if not r['count_correct'] else 'Doğru hedef veya kaynak bulunamadı.'
        emit('LAB_LIVE',run=index,step=step,phase=phase,metrics=metrics,example=example)
    idx=0;ba=(*training_arrays(tr,steps=3),*extra(tr))
    for seed in SEEDS:
        initial=None;rng=np.random.default_rng(seed);schedule=rng.integers(0,len(tr),size=(STEPS,BATCH))
        for mode,label in ARMS.items():
            idx+=1;t0=time.monotonic();m=optimizer=grad=None;history=[];emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
            try:
                mx.random.seed(seed);m=GateProbe(mode);n,h=signature(m)
                if initial is None:initial=h
                assert h==initial
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                for step,ii in enumerate(schedule,1):
                    loss,g=grad(m,*[mx.array(x[ii]) for x in ba]);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss)
                    if step==1 or step%20==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step in (1,120,240,360,STEPS):
                        ds={k:measure(m,r) for k,r in dev.items()};live(idx,step,ds);history.append(dict(step=step,loss=loss,development={k:compact(v) for k,v in ds.items()}))
                results={k:measure(m,r) for k,r in held.items()};train_probe=measure(m,tr[:64]);final=signature(m)[1];assert h!=final
                cp=Path(a.output).parent/f'meaning-gates-{mode}-{seed}.npz';tmp=cp.with_suffix('.tmp.npz');np.savez_compressed(tmp,**dict(snapshot(m)));os.replace(tmp,cp)
                with np.load(cp,allow_pickle=False) as w:m.load_weights([(k,mx.array(w[k])) for k in sorted(w.files)])
                assert signature(m)[1]==final
                emit('LAB_ELI5',text=f'{label}: noktalamasız {results["known_unpunctuated"]["correct"]}/32, iki cümlede {results["known_cross_sentence"]["correct"]}/32.');live(idx,STEPS,ds,'final');emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',arm=label,method_id=mode,seed=seed,parameters=n,initial_hash=h,final_hash=final,history=history,train_probe=train_probe,held=results,checkpoint=dict(path=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),verified=True),final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in results.items()},macro_pair_accuracy=sum(v['correct'] for v in results.values())/sum(v['total'] for v in results.values())),budget=dict(actual_examples=STEPS*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=label,method_id=mode,seed=seed,error=str(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=done*STEPS*BATCH);save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
