"""Small on-device integration smoke for new architectures, using existing approved data."""
import argparse, gc, time, traceback
from collections import Counter
import numpy as np
from run import save, emit, judge, summarize, new_exam
from speech_bank import (training, micro, families, transfer, encode, BOS, V, MAX_OUT, CALC, ENDCALC, RESULT, ENDRESULT, number, calculate)
from extra_schedule import annotations
from exam import load
from live import Session

STEPS=60
BATCH=8
SEED=42
WIDTH=160
JOBS=[('Kontrol','Standart model','baseline'),
      ('Anlam Haritası','Araç tokenlarına ağırlık','weighted'),
      ('Anlam Haritası','Yardımcı araç / işlem hedefi','auxiliary'),
      ('Döngüsel Beyin','Dört bağımsız katman','deep_distinct'),
      ('Döngüsel Beyin','İki katman, iki döngü','deep_shared'),
      ('Doğru Sayıyı Bul','Öğrenilen üretim / kopya kapısı','pointer_gate'),
      ('Doğru Sayıyı Bul','Sayısal aday seçimi / kopya kapısı','pointer_numeric')]

# Same 4 old + 2 new chat + 2 new math rows per update in all arms.
def indices(base,fam):
    rng=np.random.default_rng(SEED)
    shared=rng.integers(0,len(base),size=(STEPS,4))
    def draw(kind):
        pool=np.array([i+len(base) for i,r in enumerate(fam) if ('calc' in r['calls'])==(kind=='calc') and (kind=='calc' or not r['calls'])])
        assert len(pool)>0
        return np.concatenate([rng.permutation(pool) for _ in range((STEPS*2+len(pool)-1)//len(pool))])[:STEPS*2].reshape(STEPS,2)
    return np.column_stack([shared,draw('chat'),draw('calc')])

# Reused, small diagnostic slice; not an independent test or new authored examples.
OLD_IDS=['chat-01','chat-05','chat-07','chat-12','calc-01','calc-05','calc-09','calc-17','ocr-02','ocr-06','ocr-07','ocr-18','transcribe-01','transcribe-07','transcribe-14','transcribe-19']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    if a.steps!=STEPS:raise ValueError('Bu teknik smoke 60 adım olarak sabitlendi.')
    base=training()+training(micro);fam=training(families);tr=training(transfer)
    all_rows=base+fam+tr
    assert (len(base),len(fam),len(tr))==(108,168,20)
    x,y,mask=encode(all_rows,True);maxlen=max(len(r['target']) for r in all_rows);y=y[:,:maxlen];mask=mask[:,:maxlen]
    route,op,active,weighted=annotations(all_rows,y,mask)
    schedule=indices(base,fam)
    old_all=load();old_by_id={r['id']:r for r in old_all};old=[old_by_id[k] for k in OLD_IDS];fresh=new_exam()
    assert len(fresh)==20 and all(not r['hold'] for r in old)
    # Check teacher-forced result injection and mask on every real training call.
    result_count=0
    for r in all_rows:
        t=r['target'];m=r['mask']
        if CALC in t:
            p=t.index(CALC);q=t.index(ENDCALC,p);rs=t.index(RESULT,q);re=t.index(ENDRESULT,rs)
            assert rs==q+1 and all(m[j]==0 for j in range(rs,re+1)) and m[p]==m[q]==1
            s=Session(r)
            for token,supervised in zip(t,m):
                if supervised:s.step(token)
            assert s.finish()['ended'] and s.finish()['memory']==r['memory'],r['episode']
            result_count+=1
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from research_models import build,FactorPointer
    from model import signature
    mx.set_default_device(mx.gpu)
    start=time.monotonic()
    report={'state':'running','version':'grow-mimari-smoke','display_name':'Grow — Yeni Mimari / Hızlı Smoke','config':{'steps':STEPS,'batch':BATCH,'seeds':[SEED],'arms':[j[1] for j in JOBS],'width':WIDTH,'planned_runs':len(JOBS),'jobs':JOBS,'aux_route_weight':.25,'aux_operation_weight':.25,'call_token_weight':2.0},'bank_validation':{'training_turns':len(all_rows),'result_mask_checks':result_count,'old_diagnostic':len(old),'new_validation':len(fresh),'training_source':'existing human-authored banks; unchanged'},'primary':'Technical forward/backward/optimizer/greedy decode smoke. Same examples and single seed, unequal parameter/FLOP costs. Scores on reused diagnostics are not architecture selection evidence. Numeric candidate filter is not learned; choice within candidates is learned. No semantic chat score.','runs':[]}
    save(a.output,report)
    for i,(stage,arm,variant) in enumerate(JOBS,1):
        emit('LAB_RUN',index=i,total=len(JOBS),arm=f'{stage} · {arm}',seed=SEED)
        emit('LAB_ELI5',text=f'{arm}: ileri hesap, gradyan, ağırlık güncellemesi ve gerçek üretimi kontrol ediyorum.')
        t0=time.monotonic();m=None;optimizer=None;grad=None
        try:
            mx.random.seed(SEED);m=build(WIDTH,variant);n,initial=signature(m);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
            def loss(model,x,y,mask,route,oplabel,opmask):
                prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1)
                if variant=='auxiliary':
                    logits,rlog,olog=model.auxiliary(x,prev)
                    aux=.25*mx.mean(nn.losses.cross_entropy(rlog,route,reduction='none'))+.25*mx.sum(nn.losses.cross_entropy(olog,oplabel,reduction='none')*opmask)/mx.maximum(mx.sum(opmask),1)
                else:logits=model(x,prev);aux=0.
                return mx.mean(mx.sum(nn.losses.cross_entropy(logits,y,reduction='none')*mask,axis=1)/mx.maximum(mx.sum(mask,axis=1),1))+aux
            grad=nn.value_and_grad(m,loss)
            mm=weighted if variant=='weighted' else mask
            history=[];train_start=time.monotonic()
            for step,ix in enumerate(schedule,1):
                v,g=grad(m,mx.array(x[ix]),mx.array(y[ix]),mx.array(mm[ix]),mx.array(route[ix]),mx.array(op[ix]),mx.array(active[ix]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
                if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
                if step in (1,10,20,30,40,50,60):
                    history.append(dict(step=step,loss=v));emit('LAB_PROGRESS',step=step,steps=STEPS,loss=v)
            train_seconds=time.monotonic()-train_start
            _,final_hash=signature(m)
            if initial==final_hash:raise RuntimeError('No parameter update')
            def generate(rows):
                out=[]
                for k in range(0,len(rows),BATCH):
                    chunk=rows[k:k+BATCH];src=mx.array(encode(chunk)[0]);h,valid=m.encode(src);mx.eval(h,valid);sessions=[Session(r) for r in chunk]
                    candidates=m.candidates(src,valid) if isinstance(m,FactorPointer) else None
                    for _ in range(MAX_OUT):
                        if all(z.done for z in sessions):break
                        ps=[z.prefix if not z.done else [BOS] for z in sessions];prev=np.zeros((len(ps),max(map(len,ps))),np.int32)
                        for j,p in enumerate(ps):prev[j,:len(p)]=p
                        logits=m.decode(h,valid,mx.array(prev),candidates) if isinstance(m,FactorPointer) else m.decode(h,valid,mx.array(prev))
                        mx.eval(logits);arr=np.asarray(logits)
                        if not np.isfinite(arr).all():raise FloatingPointError('nonfinite logits')
                        assert arr.shape==(len(ps),prev.shape[1],V+src.shape[1])
                        nxt=arr[np.arange(len(ps)),np.array(list(map(len,ps)))-1,:].argmax(axis=-1)
                        for z,t in zip(sessions,nxt):z.step(t)
                    out.extend(z.finish() for z in sessions)
                return out
            # Both normal generation and actual calc harness injection are exercised;
            # the latter is checked above even if a barely trained model never calls calc.
            old_result=summarize([judge(r,p) for r,p in zip(old,generate(old))]);fresh_result=summarize([judge(r,p) for r,p in zip(fresh,generate(fresh))])
            probe=base[:4]+[r for r in fam if 'calc' in r['calls']][:4]
            pred=generate(probe)
            recall=sum(p['ended'] and p['memory']==r['memory'] for p,r in zip(pred,probe))
            report['runs'].append({'stage':stage,'arm':arm,'variant':variant,'seed':SEED,'width':WIDTH,'status':'complete','parameters':n,'initial_hash':initial,'final_hash':final_hash,'budget':{'examples':STEPS*BATCH,'supervised_tokens':int(mask[schedule].sum())},'history':history,'training_seconds':train_seconds,'run_seconds':time.monotonic()-t0,'tests':{'independent_exam':old_result,'new_validation':fresh_result,'training_recall':{'correct':recall,'total':len(probe)}},'technical':{'finite_loss':True,'parameter_update':True,'generation_shape':True}})
            emit('LAB_PROGRESS',step=STEPS,steps=STEPS,loss=v,transfer_correct=old_result['correct']+fresh_result['correct'],transfer_total=old_result['total']+fresh_result['total'])
        except Exception as exc:
            report['runs'].append({'stage':stage,'arm':arm,'variant':variant,'seed':SEED,'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'run_seconds':time.monotonic()-t0});print(traceback.format_exc(),flush=True)
        finally:
            save(a.output,report);m=None;optimizer=None;grad=None;gc.collect()
            if hasattr(mx,'clear_cache'):mx.clear_cache()
    completed=sum(r['status']=='complete' for r in report['runs'])
    report.update(state='complete',seconds=time.monotonic()-start,completed_runs=completed,planned_runs=len(JOBS),failed_runs=len(JOBS)-completed,completion_reason='all_runs' if completed==len(JOBS) else 'technical_failures');save(a.output,report)
if __name__=='__main__':main()
