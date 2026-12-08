import argparse,gc,json,time,traceback,os
from pathlib import Path
from collections import Counter
import numpy as np
from probe_bank import load,evaluate,HOLD,S
from link_bank import encode
STEPS=2400;BATCH=8;SEEDS=(42,43,44,45,46);WIDTH=48
CHECKPOINTS=(240,1200,2400)
ARMS=[('A','Doğrudan seçim'),('B','Soruya özel dikkat'),('C','Dört bellek yuvası'),('D','Tur bazlı kapılı bellek')]
JOBS=[(arm,label,seed) for seed in SEEDS for arm,label in ARMS]

def save(path,payload):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def emit(name,**values):print(name+' '+json.dumps(values,ensure_ascii=False,allow_nan=False),flush=True)
def summary(rows):
    stale=[r for r in rows if r['has_stale']];multi=[r for r in rows if r['partial'] and r['required']>1]
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'ghost':sum(r['ghost'] for r in stale),'ghost_total':len(stale),'ghost_on_wrong':sum(r['ghost'] for r in stale if not r['correct']),'wrong_with_stale':sum(not r['correct'] for r in stale),'missing_multi_values':sum(r['missing'] for r in multi),'required_multi_values':sum(r['required'] for r in multi),'active_correct':sum(r.get('active_correct',0) for r in rows),'active_total':sum(r.get('active_total',0) for r in rows),'stale_correct':sum(r.get('stale_correct',0) for r in rows),'stale_total':sum(r.get('stale_total',0) for r in rows)}

def oracle_ids(scores,n,limit):
    # Reference answer count is deliberately supplied ONLY in this diagnostic.
    assert 0<n<S and limit>1
    return (np.argmax(scores[:n,1:limit],axis=-1)+1).tolist()+[0]*(S-n)
def count_summary(rows):
    return {"correct":sum(len(r["selected"])==r["required"] and r["ended"] for r in rows),"total":len(rows),"too_few":sum(len(r["selected"])<r["required"] for r in rows),"too_many":sum(len(r["selected"])>r["required"] for r in rows),"missing_stop":sum(not r["ended"] for r in rows),"by_required":{str(n):{"total":sum(r["required"]==n for r in rows),"correct":sum(r["required"]==n and len(r["selected"])==n and r["ended"] for r in rows)} for n in range(1,S)}}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args()
    assert a.steps==STEPS
    records=load();train=[r for r in records if r['id'].startswith('E') and not r['hold']];test=[r for r in records if r['id'].startswith('D') and not r['hold']]
    assert len(train)==79 and len(test)==32
    cells=Counter((r['relation'],r['domain']) for r in train);assert all((r['relation'],r['domain']) not in cells for r in test if r.get('group')=='Z')
    # All arms get exactly the same rows in the same order. No validation data enters training.
    schedules={seed:np.random.default_rng(seed).integers(len(train),size=(STEPS,BATCH)) for seed in SEEDS};arrays=encode(train)
    start=time.monotonic();report={'state':'running','version':'context-live-links-main-1','display_name':'Bağlamın Anatomisi II — Canlı Bağlar / Ana Araştırma','config':{'steps':STEPS,'batch':BATCH,'seeds':list(SEEDS),'checkpoints':list(CHECKPOINTS),'width':WIDTH,'planned_runs':len(JOBS),'arms':[j[1] for j in ARMS],'aux_weight':0.,'memory_slots':4,'max_turns':8,'memory_write_input':'local word embeddings; no future turn mixing','decoder':'contextual span access retained','task':'ordered source-span selection; no natural answer decoder, no tool execution','diagnostics':['oracle answer count (evaluation only)','zero memory read (C/D, evaluation only)']},'bank_validation':{'source_train':80,'source_validation':40,'training_eligible':len(train),'validation_eligible':len(test),'held':[{ 'id':r['id'],'reason':r['hold']} for r in records if r['hold']],'train_cells':[{ 'relation':i,'domain':d,'count':n} for (i,d),n in sorted(cells.items())],'zero_shot_cells_verified':True,'new_sentences':0},'primary':'Z group is held-out relation-domain combination; five paired seeds, repeated diagnostic bank, not independent confirmation. Arithmetic items test input selection only, not computation. No semantic answer/clarification score.','runs':[]}
    save(a.output,report)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from link_model import LinkProbe,objective
    from model import signature
    mx.set_default_device(mx.gpu)
    def predict(m,rows,arm,zero_memory=False):
        out=[]; oracle=[]
        for j in range(0,len(rows),BATCH):
            batch=rows[j:j+BATCH];x,ij,valid,_,_,_,turn=encode(batch)
            l,s=m(mx.array(x),mx.array(ij),mx.array(valid),mx.array(turn),zero_memory=zero_memory);mx.eval(l,s)
            ll=np.asarray(l);ss=np.asarray(s);assert np.isfinite(ll).all() and np.isfinite(ss).all()
            ids=ll.argmax(axis=-1)
            for r,i,score in zip(batch,ids,ll):
                assert all(0<=int(k)<len(r['spans']) for k in i)
                out.append(evaluate(r,i.tolist(),None))
                oracle.append(evaluate(r,oracle_ids(score,len(r['target']),len(r['spans'])),None))
        return out,oracle
    def measure(model,arm):
        pred,oracle=predict(model,test,arm);recall,oracle_train=predict(model,train,arm)
        diagnostic={"validation_count":count_summary(pred),"training_count":count_summary(recall),"oracle_count_validation":{**summary(oracle),"rows":oracle},"oracle_count_training":summary(oracle_train),"oracle_count_multi_validation":summary([r for r in oracle if r["required"]>1]),"oracle_count_multi_training":summary([r for r in oracle_train if r["required"]>1]),"oracle_count_heldout":summary([r for r in oracle if r["group"]=="Z"])}
        if arm in ("C","D"):
            ablated,_=predict(model,test,arm,zero_memory=True)
            diagnostic["zero_memory_validation"]={**summary(ablated),"rows":ablated}
            diagnostic["zero_memory_heldout"]=summary([r for r in ablated if r["group"]=="Z"])
            diagnostic["memory_paired_changes"]={"normal_only":sum(a["correct"] and not b["correct"] for a,b in zip(pred,ablated)),"zero_only":sum(b["correct"] and not a["correct"] for a,b in zip(pred,ablated)),"changed_output":sum(a["selected"]!=b["selected"] for a,b in zip(pred,ablated))}
        groups={g:summary([r for r in pred if r['group']==g]) for g in ('Z','K','S')}
        combos={str(k):summary([r for r in pred if r['group']=='Z' and r['relation']==k]) for k in range(1,5)}
        pairs=[]
        for a1,a2 in [(17,18),(21,22),(23,24),(25,26)]:
            rr=[r for r in pred if r['id'] in (f'D{a1}',f'D{a2}')];pairs.append({'ids':[r['id'] for r in rr],'both_correct':len(rr)==2 and all(r['correct'] for r in rr)})
        return {'diagnostics':diagnostic,'new_validation':{**summary(pred),'rows':pred},'training_recall':{**summary(recall),'rows':recall},'heldout_combinations':groups['Z'],'contrastive':groups['K'],'lexical_syntax':groups['S'],'combination_by_relation':combos,'operand_selection':summary([r for r in pred if r['operand']]),'world_knowledge':summary([r for r in pred if r['world_knowledge']]),'contrastive_pairs':pairs,'multi_value':summary([r for r in pred if r['required']>1]),'training_by_relation':{str(k):summary([r for r in recall if r['relation']==k]) for k in range(1,5)}}
    for i,(arm,label,seed) in enumerate(JOBS,1):
        schedule=schedules[seed]
        emit('LAB_RUN',index=i,total=len(JOBS),arm=label,seed=seed)
        emit('LAB_ELI5',text=label+': konuşmanın içinden doğru bilgi parçasını seçmeyi öğreniyor.')
        t0=time.monotonic();model=optimizer=grad=None
        try:
            mx.random.seed(seed);model=LinkProbe(WIDTH,arm);n,initial=signature(model);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
            def loss(m,*args):return objective(m,*args,arm=arm)
            grad=nn.value_and_grad(model,loss);hist=[];checkpoints=[];train_start=time.monotonic()
            for step,ix in enumerate(schedule,1):
                v,g=grad(model,*[mx.array(x[ix]) for x in arrays]);optimizer.update(model,g);mx.eval(model.parameters(),optimizer.state,v);v=float(v)
                if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
                if step in (1,20,60,120,180,240) or step%120==0:
                    hist.append({'step':step,'loss':v});emit('LAB_PROGRESS',step=step,steps=STEPS,loss=v)
                if step in CHECKPOINTS:
                    tests=measure(model,arm);groups=tests['heldout_combinations']
                    checkpoints.append({'step':step,'examples':step*BATCH,'elapsed_seconds':time.monotonic()-train_start,'tests':tests})
                    report['active_checkpoint']={'variant':arm,'seed':seed,'step':step,'checkpoints':checkpoints};save(a.output,report)
                    emit('LAB_PROGRESS',step=step,steps=STEPS,loss=v,transfer_correct=groups['correct'],transfer_total=groups['total'])
                    emit('LAB_ELI5',text=f"{step} adım: görülmemiş birleşimler {groups['correct']}/{groups['total']}. Yalnızca doğru bilgi seçimi.")
            ts=time.monotonic()-train_start;_,final=signature(model);assert initial!=final
            run={'stage':'Canlı Bağlar','arm':label,'variant':arm,'seed':seed,'status':'complete','parameters':n,'initial_hash':initial,'final_hash':final,'budget':{'examples':STEPS*BATCH,'supervised_slots':int(arrays[-2][schedule].sum())},'history':hist,'training_seconds_including_checkpoints':ts,'run_seconds':time.monotonic()-t0,'checkpoints':checkpoints,'tests':checkpoints[-1]['tests'],'technical':{'finite_loss':True,'parameter_update':True,'prediction_shape':True,'no_oracle_state_at_inference':True,'structural_turn_ids_only':True}}
            report['runs'].append(run);report.pop('active_checkpoint',None)
        except Exception as exc:
            report['runs'].append({'stage':'Canlı Bağlar','arm':label,'variant':arm,'seed':seed,'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'run_seconds':time.monotonic()-t0,'partial_checkpoint':report.pop('active_checkpoint',None)});print(traceback.format_exc(),flush=True)
        finally:
            save(a.output,report);model=optimizer=grad=None;gc.collect()
            if hasattr(mx,'clear_cache'):mx.clear_cache()
    completed=sum(r['status']=='complete' for r in report['runs']);report.update(state='complete',seconds=time.monotonic()-start,completed_runs=completed,planned_runs=len(JOBS),failed_runs=len(JOBS)-completed,completion_reason='all_runs' if completed==len(JOBS) else 'technical_failures');save(a.output,report)
if __name__=='__main__':main()
