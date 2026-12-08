"""Orman Lab API 1. Final tests only after all training; save progress per run."""
import argparse,gc,time,json,traceback,hashlib,os
from pathlib import Path
from collections import Counter
import numpy as np
from composition_smoke_data import *

def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8');os.replace(tmp,p)
def emit(name,**v):print(name+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)

def result(rows,fs,extras=None):
    out=[]
    for i,(r,f) in enumerate(zip(rows,fs)):
        picked=np.flatnonzero(np.asarray(f)>0).tolist();gold=r['gold'];p=set(picked);a=[set(s) for s in r['atomic']];labels=[]
        if p==set(gold):labels.append('exact')
        if not p:labels.append('empty')
        if p==set.union(*a):labels.append('union')
        labels.extend('condition_'+str(j+1) for j,s in enumerate(a) if p==s)
        if not labels:labels=['other']
        d=dict(id=r['id'],context=r['context'],question=r['question'],axes=list(r['axes']),wanted=list(r['wanted']),style=r['style'],expected=' / '.join(r['words'][j] for j in gold) or 'Hiçbiri',actual=' / '.join(r['words'][j] for j in picked) or 'Hiçbiri',correct=picked==gold,selection=picked==gold,count_correct=len(picked)==len(gold),picked=picked,gold=gold,atomic=r['atomic'],matches=labels,fp=len(p-set(gold)),fn=len(set(gold)-p),logits=[float(f[j]) for j in range(r['source_len'])])
        if extras is not None:d.update(extras[i]);out.append(d)
        else:out.append(d)
    return dict(total=len(out),correct=sum(r['correct'] for r in out),count_correct=sum(r['count_correct'] for r in out),fp=sum(r['fp'] for r in out),fn=sum(r['fn'] for r in out),empty_baseline=sum(not r['gold'] for r in out),matches=dict(Counter(m for r in out for m in r['matches'])),rows=out)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from mlx.utils import tree_flatten
    from composition_smoke_model import Compose,objective
    mx.set_default_device(mx.gpu);start=time.monotonic();data=banks();validate(data);tr,dev,held=data;random_bank=encode(tr['random']);contrast_bank=encode(tr['contrast']);bridge_bank=encode(tr['bridge']);total=len(ARMS)*len(SEEDS)
    report=dict(state='running',version='meaning-composition-1',display_name='Anlamın Bileşimi · Smoke',config=dict(steps=STEPS,batch=BATCH,seeds=SEEDS,bank_seed=BANK_SEED,arms=ARMS,planned_runs=total,planned_examples=total*STEPS*BATCH,train_rows_per_arm=720,dev_groups={k:len(v) for k,v in dev.items()},held_groups={k:len(v) for k,v in held.items()},limitations='Fresh matched model tensors; new architecture, not a direct reproduction of Grow night. Only 1/2 conditions in training, held parity pairs and color/status axis pair excluded as query combinations, not source co-occurrence. All arms share token/anchor auxiliary labels during training only. Step arms have extra intermediate supervision, fixed max five iterations (not autonomous halt). Bridge uses explicit scaffold first half then same compact/explicit bank. Text source is synthetic with shuffled properties but regular clauses; natural group is handcrafted template transfer, not human Collect. All source words candidates, surface copied from predicted positions, no separate span reader. Fixed threshold 0; no oracle axes, counts, anchors or subquestions at inference. All outputs scored exact position set, matching error labels overlap. Six objects per world; five conditions held only. No learned OR/NOT. No model selection on held.'),runs=[]);save(a.output,report);emit('LAB_SAVED')
    def signature(m):
        mx.eval(m.parameters());h=hashlib.sha256();n=0
        for k,v in sorted(tree_flatten(m.parameters())):
            arr=np.asarray(v);n+=arr.size;h.update(k.encode());h.update(arr.tobytes())
        return n,h.hexdigest()
    def batch(bank,ii):return [mx.array(v[ii]) for v in bank]
    def bank_for(arm,step):return random_bank if arm=='pooled' else bridge_bank if arm=='bridge' and step<STEPS//2 else contrast_bank
    def predict(m,rows):
        # Inference inputs are ONLY character IDs and question mask; semantic labels never passed.
        fs=[];details=[]
        for i in range(0,len(rows),BATCH):
            rs=rows[i:i+BATCH];x,q,*_=encode(rs);f,n,g,w,e=m(mx.array(x),mx.array(q));mx.eval(f,n,g,w,e);ff=np.asarray(f);gg=np.asarray(g);fs.extend(ff)
            assert np.isfinite(ff).all() and np.isfinite(gg).all()
            for j,r in enumerate(rs):
                d={'cue_scores':[float(gg[j,k]) for k in range(r['source_len'],len(r['words']))]}
                if e:
                    aa=np.asarray(e['att'])[j];act=np.asarray(e['act'])[j];history=np.asarray(e['history'])[j]
                    d.update(step_active_logits=act.tolist(),step_attended=[r['words'][int(k)] for k in aa.argmax(1)],step_candidates=[[r['words'][k] for k in np.flatnonzero(h[:r['source_len']]>-np.log(2))] for h in history])
                details.append(d)
        return result(rows,fs,details)
    def evaluate(m,bank):return {k:predict(m,rs) for k,rs in bank.items()}
    def compact(g):return {k:v for k,v in g.items() if k!='rows'}
    def live(idx,step,gs,phase):
        metrics={k:dict(correct=gs[k]['correct'],total=gs[k]['total']) for k in ('single','pair_new','triple','five','natural')};r=next((r for r in gs['pair_new']['rows'] if not r['correct']),gs['pair_new']['rows'][0]);ex={k:r[k] for k in ('context','question','expected','actual')};ex['explanation']='Tüm hedefler doğru.' if r['correct'] else 'Seçilen nesneler beklenen kümeden farklı.';emit('LAB_LIVE',run=idx,step=step,phase=phase,metrics=metrics,example=ex)
    # Every mode, actual hardware: forward + optimizer step; check finite and changed weights.
    try:
        for arm in ARMS:
            mx.random.seed(SEEDS[0]);m=Compose(arm);o=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective);n,h=signature(m);b=batch(bank_for(arm,0),np.arange(BATCH));loss,g=grad(m,*b);o.update(m,g);mx.eval(m.parameters(),o.state,loss);assert np.isfinite(float(loss)) and signature(m)[1]!=h;predict(m,tr['contrast'][:BATCH]);m=o=grad=g=None;gc.collect()
        report['technical_pilot']='passed';save(a.output,report);emit('LAB_ELI5',text='Teknik ön kontrol başarılı; öğrenme başlıyor.')
    except Exception as e:
        report.update(state='error',technical_pilot='failed',error=str(e),traceback=traceback.format_exc());save(a.output,report);emit('LAB_SAVED');raise
    idx=0
    for seed in SEEDS:
        schedule=np.random.default_rng(seed).integers(0,720,size=(STEPS,BATCH));initial=None
        for arm,label in ARMS.items():
            idx+=1;t0=time.monotonic();m=o=grad=g=None;done=0;hist=[];emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed)
            try:
                mx.random.seed(seed);m=Compose(arm);n,h=signature(m);initial=h if initial is None else initial;assert h==initial
                o=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,objective)
                for step in range(1,STEPS+1):
                    loss,g=grad(m,*batch(bank_for(arm,step-1),schedule[step-1]));o.update(m,g);mx.eval(m.parameters(),o.state,loss);loss=float(loss);assert np.isfinite(loss);done=step
                    if step==1 or step%25==0:emit('LAB_PROGRESS',step=step,steps=STEPS,loss=loss)
                    if step in (1,400,800,STEPS):
                        gs=evaluate(m,dev);live(idx,step,gs,'development');hist.append(dict(step=step,loss=loss,development={k:compact(v) for k,v in gs.items()}))
                final=evaluate(m,held);live(idx,STEPS,final,'final');emit('LAB_ELI5',text=f'{label}: yeni ikili {final["pair_new"]["correct"]}/48, beş koşul {final["five"]["correct"]}/48.')
                # Matched paraphrase and order diagnostics; no new training or model choice.
                base=held['pair_new'];explicit_rows=[row(r['facts'],r['wanted'],r['axes'],'explicit',r['id']) for r in base];reversed_rows=[row(r['facts'],r['wanted'],tuple(reversed(r['axes'])),'explicit',r['id']) for r in base];natural_rows=[row(r['facts'],r['wanted'],r['axes'],'natural',r['id']) for r in base]
                exp=predict(m,explicit_rows);rev=predict(m,reversed_rows);nat=predict(m,natural_rows);orig=exp['rows'];assert all(x['context']==y['context']==z['context'] for x,y,z in zip(orig,rev['rows'],nat['rows']))
                diagnostics=dict(explicit=exp,reverse=rev,natural_matched=nat,reverse_consistent=sum(x['picked']==y['picked'] for x,y in zip(orig,rev['rows'])),natural_consistent=sum(x['picked']==y['picked'] for x,y in zip(orig,nat['rows'])),total=len(orig));_,fh=signature(m);assert fh!=h
                report['runs'].append(dict(status='complete',arm=label,method_id=arm,seed=seed,parameters=n,initial_hash=h,final_hash=fh,history=hist,held=final,diagnostics=diagnostics,final=dict(groups={k:dict(exact=v['correct'],total=v['total']) for k,v in final.items()},macro_pair_accuracy=sum(v['correct'] for v in final.values())/sum(v['total'] for v in final.values())),budget=dict(actual_examples=done*BATCH),run_seconds=time.monotonic()-t0))
            except Exception as e:
                report['runs'].append(dict(status='failed',arm=label,method_id=arm,seed=seed,error=str(e),traceback=traceback.format_exc(),history=hist,budget=dict(actual_examples=done*BATCH)));report.update(state='error',completed_runs=sum(r['status']=='complete' for r in report['runs']),failed_runs=1,seconds=time.monotonic()-start);raise
            finally:
                report['actual_examples_completed']=sum(r['budget']['actual_examples'] for r in report['runs']);save(a.output,report);emit('LAB_SAVED');m=o=grad=g=None;gc.collect()
                if hasattr(mx,'clear_cache'):mx.clear_cache()
    report.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start);save(a.output,report);emit('LAB_SAVED')
if __name__=='__main__':main()
