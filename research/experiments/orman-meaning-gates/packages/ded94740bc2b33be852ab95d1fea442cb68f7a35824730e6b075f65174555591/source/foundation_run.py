import argparse,gc,json,time,traceback,os,hashlib
from pathlib import Path
import numpy as np
from foundation_data import ARMS,SEEDS,STEPS,BATCH,banks,validate
from foundation_metrics import summarize
from goal_data import arrays,training_arrays

def save(path,o):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--block',default='selection-foundation');a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from word_model import WordAtom
    from alternatives_model import AlternativesProbe
    from model import signature,snapshot
    from foundation_loss import objective
    mx.set_default_device(mx.gpu);validate();start=time.monotonic();total=len(ARMS)*len(SEEDS)
    report=dict(state='running',version='selection-foundation-1',display_name='Seçimin Temeli',block=a.block,config=dict(steps=STEPS,seeds=SEEDS,arms=ARMS,batch=BATCH,planned_runs=total,planned_examples=total*STEPS*BATCH,limitations='Fresh weights, no atom pretraining, auxiliary reconstruction, human data or replay; diagnostic only, not direct reproduction of Selection Audit. Both losses use identical nonpadding masks to isolate negative mining. Fixed decoder; oracle rank is diagnostic only. J/K label control is balanced but not a random-label generalization benchmark. Held colors and names evaluated only at end; train live metrics not independent.'),runs=[]);save(a.output,report);emit('LAB_SAVED')
    def measure(m,rows):
        ff=[];zz=[]
        for i in range(0,len(rows),8):
            x,ij,v,q,*_=arrays(rows[i:i+8],steps=0);f,z=m.focused(*map(mx.array,(x,ij,v,q)));mx.eval(f,z);ff.extend(np.asarray(f));zz.extend(np.asarray(z))
        assert np.isfinite(ff).all() and np.isfinite(zz).all();return summarize(rows,ff,zz)
    def live(index,step,g,phase='development'):
        metrics={k:dict(correct=g[v],total=g['total']) for k,v in [('train','correct'),('select','selection'),('rank','oracle_count_top1'),('read','oracle_read')]}
        s=next((r for r in g['rows'] if not r['correct']),g['rows'][0]);example={k:s[k] for k in ('context','question','expected','actual')};example['explanation']='Doğru hedef ve kaynak.' if s['correct'] else 'Yanlış hedef seçildi.' if not s['selection'] else 'Hedef doğru, okuma hatalı.'
        emit('LAB_LIVE',run=index,step=step,phase=phase,metrics=metrics,example=example)
    idx=0
    for seed in SEEDS:
        initial=None
        for arm,(distance,window,kind,use_loop,use_margin,shuffle) in ARMS.items():
            idx+=1;t0=time.monotonic();m=optimizer=grad=None;history=[];emit('LAB_RUN',index=idx,total=total,arm=arm,seed=seed)
            try:
                mx.random.seed(seed);m=AlternativesProbe(WordAtom(False,False),'A');m.weak_human=False;m.source_offsets=(-2,-1,0,1,2) if window=='center' else (0,1,2,3,4);m.loss_kind=kind;m.use_loop=use_loop;m.use_margin=use_margin
                n,h=signature(m)
                if initial is None:initial=h
                assert initial==h
                train,held,newcolor=banks(distance,shuffle);ba=list(map(mx.array,training_arrays(train,steps=2)))
                optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                for step in range(1,STEPS+1):
                    loss,g=grad(m,*ba);optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,loss);loss=float(loss);assert np.isfinite(loss)
                    if step==1 or step%20==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step in (1,40,80,120,180,STEPS):
                        tr=measure(m,train);live(idx,step,tr);history.append(dict(step=step,loss=loss,train={k:v for k,v in tr.items() if k!='rows'}))
                tr=measure(m,train);te=measure(m,held);nc=measure(m,newcolor);final=signature(m)[1];assert h!=final
                cp=Path(a.output).parent/f'foundation-{arm}-{seed}.npz';tmp=cp.with_suffix('.tmp.npz');np.savez_compressed(tmp,**dict(snapshot(m)));os.replace(tmp,cp)
                with np.load(cp,allow_pickle=False) as w:m.load_weights([(k,mx.array(w[k])) for k in sorted(w.files)])
                assert signature(m)[1]==final
                emit('LAB_ELI5',text=f'{arm}: eğitim {tr["correct"]}/8; yeni adlar {te["correct"]}/48; yeni renkler {nc["correct"]}/48.');live(idx,STEPS,tr,'final');emit('LAB_PROGRESS',step=STEPS,steps=STEPS)
                report['runs'].append(dict(status='complete',arm=arm,seed=seed,parameters=n,initial_hash=h,final_hash=final,history=history,train_probe=tr,novel_names=te,novel_colors=nc,checkpoint=dict(path=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),verified=True),final=dict(groups={'all':dict(exact=te['correct'],total=te['total'])},macro_pair_accuracy=te['correct']/te['total']),budget=dict(actual_examples=STEPS*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=arm,seed=seed,error=str(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            finally:
                save(a.output,report);emit('LAB_SAVED');m=optimizer=grad=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    done=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete' if done==total else 'error',seconds=time.monotonic()-start,completed_runs=done,failed_runs=total-done,actual_examples_completed=done*STEPS*BATCH);save(a.output,report);emit('LAB_SAVED')
    if done!=total:raise SystemExit(1)
if __name__=='__main__':main()
