"""Grow-Lab: feedback on intervention hypotheses. Synthetic CPU tasks, not a language model."""
import argparse,copy,time,traceback
import numpy as np
import engine as e
SEEDS=e.SEEDS; ROUNDS=40; STEPS=20; BATCH=e.BATCH; TOTAL=ROUNDS*STEPS
ARMS={'random':'Rastgele Deneme','weak':'Eksik Odaklı','progress':'İlerleme Odaklı','hypothesis':'Hipotez Defteri'}
ACTIONS=('Dengeli ders','Yoğun tekrar','Hedefli tekrar')

def lesson(seed,rr,j,t,a,old):
    # All policies receive identical total examples; the intervention changes the allocation.
    if t in e.OLD: tasks=[t,1-t]; counts=[48,16] if a==0 else [32,32] if a==1 else [48,16]
    elif a==0: tasks=[t,0,1];counts=[48,8,8]
    elif a==1: tasks=[t,0,1];counts=[32,16,16]
    else: tasks=[t,old];counts=[48,16]
    parts=[e.bank(seed,11,rr*1000+j,k,n) for k,n in zip(tasks,counts)]
    return np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts])

def choose(arm,seed,rr,dev,visits,gains,action_visits,action_gains,action_risk):
    r=e.rng(seed,77,rr);order=e.rng(seed,78).permutation(e.K)
    if arm=='random':return int(r.integers(e.K)),int(r.integers(3)),'keşif'
    if arm=='weak':return int(r.choice(np.flatnonzero(dev==dev.min()))),0,'düşük başarı'
    unseen=[int(t) for t in order if visits[t]==0]
    if unseen:t=unseen[0];reason='ilk gözlem'
    elif r.random()<.2:t=int(r.integers(e.K));reason='keşif'
    else:
        score=np.maximum(gains,0)*(1-dev)+.015/np.sqrt(visits+1);t=int(r.choice(np.flatnonzero(score==score.max())));reason='gözlenen ilerleme'
    if arm!='hypothesis':return t,0,reason
    av=action_visits[t];unknown=np.flatnonzero(av==0)
    if len(unknown):a=int(r.choice(unknown));reason+=' / yeni müdahale'
    else:
        score=action_gains[t]-2*np.maximum(action_risk[t],0)+.025/np.sqrt(av)
        a=int(r.choice(np.flatnonzero(score==score.max())));reason+=' / önceki sonuçlar'
    return t,a,reason

def record_prediction(t,a,dev,old,visits,gains,av,ag,ar):
    return {'scope':e.TASKS[t],'cause':'düşük başarı veya sınanmamış müdahale (nedensellik doğrulanmadı)','intervention':ACTIONS[a], 'target_before':float(dev[t]),'expected_gain':float(ag[t,a] if av[t,a] else gains[t] if visits[t] else .02),'expected_old_drop':float(ar[t,a] if av[t,a] else 0),'replay_focus':e.TASKS[old],'prior_observations':int(av[t,a])}

def run(output):
    start=time.monotonic();total=len(SEEDS)*len(ARMS);r={'state':'running','display_name':'Hipotez Operasyonu · Grow Smoke','version':'grow-hypothesis-1','config':{'seeds':SEEDS,'planned_runs':total,'steps':TOTAL,'rounds':ROUNDS,'steps_per_round':STEPS,'batch':BATCH,'base_steps_per_seed':e.PRE,'tasks':e.TASKS,'arms':ARMS,'actions':ACTIONS,'split_ids':{'development':2,'gate':3,'audit':4,'base_train':10,'train':11},'limitations':'Sentetik NumPy MLP, görev türü hazır. Hipotez alanları ve müdahale seçenekleri tasarlanmış; model serbest hipotez üretmiyor, nedenler nedensel teşhis değil. Ortak hedef seçimi ilerleme odaklı ve hipotez defteri kollarında aynı politika, fakat farklı öğrenme geçmişleri farklı hedeflere yol açabilir. Rastgele kol müdahaleyi de rastgele seçer. Kaynak denetimi yalnızca rastgele etiketli sentetik kaynağın bilinen metadata bilgisini kullanır; gerçek metin doğrulaması değildir. Gate taze örneklerde yaklaşık eşli eşik, çoklu karşılaştırma düzeltmesi yok. Audit yalnızca finalde; 5 seed. Eşit örnek sayısı, eşit süre değil. Eski iki beceri korunur, diğerleri için koruma yalnızca mevcut kabul koşullarıyla sınırlı. Disk üzerinde kalıcı commit yok.'},'runs':[],'baselines':[]};e.save(output,r);pending=[];idx=0
    try:
        for seed in SEEDS:
            base=e.initial(seed)
            for j in range(e.PRE):e.update(base,*e.batch(seed,0,j,0,True))
            bh=e.digest(base);r['baselines'].append({'seed':seed,'hash':bh,'examples':e.PRE*BATCH})
            for arm,label in ARMS.items():
                idx+=1;e.emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed);s=copy.deepcopy(base);dev=e.acc(e.evals(s,seed,2));visits=np.zeros(e.K,int);gains=np.zeros(e.K);av=np.zeros((e.K,3),int);ag=np.zeros((e.K,3));ar=np.zeros((e.K,3));hist=[]
                for rr in range(ROUNDS):
                    t,a,reason=choose(arm,seed,rr,dev,visits,gains,av,ag,ar);old=int(e.OLD[np.argmin(dev[list(e.OLD)])]);hp=record_prediction(t,a,dev,old,visits,gains,av,ag,ar);ph=e.digest(s);child=copy.deepcopy(s)
                    for j in range(STEPS):loss=e.update(child,*lesson(seed,rr,j,t,a,old))
                    assert e.digest(s)==ph and e.digest(base)==bh
                    cand=e.acc(e.evals(child,seed,2));gain=float(cand[t]-dev[t]);risk=float(max(0,np.max((dev-cand)[list(e.OLD)])));ch=e.digest(child)
                    decision=e.gate(e.evals(s,seed,3,rr),e.evals(child,seed,3,rr),e.evals(base,seed,3,rr),t)
                    decision['performance_pass']=decision['accepted'];decision['source_verified']=t!=5;decision['accepted']=bool(decision['accepted'] and decision['source_verified'])
                    gains[t]=gain if not visits[t] else .6*gains[t]+.4*gain;ag[t,a]=gain if not av[t,a] else .6*ag[t,a]+.4*gain;ar[t,a]=risk if not av[t,a] else .6*ar[t,a]+.4*risk;visits[t]+=1;av[t,a]+=1
                    if decision['accepted']:s=child;dev=cand
                    assert e.digest(s)==(ch if decision['accepted'] else ph)
                    hist.append({'round':rr+1,'task':t,'action':a,'reason':reason,'hypothesis':hp,'observed_dev_gain':gain,'observed_old_drop':risk,'prediction_abs_error':abs(hp['expected_gain']-gain),'zero_prediction_abs_error':abs(gain),'decision':decision,'parent_hash':ph,'candidate_hash':ch,'committed_hash':e.digest(s),'actual_examples':STEPS*BATCH})
                    e.emit('LAB_PROGRESS',step=(rr+1)*STEPS,steps=TOTAL,loss=loss)
                    if rr%5==4 or rr==0:e.live(s,seed,idx,(rr+1)*STEPS,t);e.emit('LAB_ELI5',text=f'{label}: {e.TASKS[t]} / {ACTIONS[a]}; beklenen değişim %{hp["expected_gain"]*100:+.1f}, ölçülen %{gain*100:+.1f}; '+('kabul' if decision['accepted'] else 'önceki model korundu'))
                rec={'status':'complete','arm':label,'method_id':arm,'seed':seed,'parameters':sum(p.size for p in s['p']),'initial_hash':bh,'final_hash':e.digest(s),'visits':visits.tolist(),'action_visits':av.tolist(),'history':hist,'accepted':sum(x['decision']['accepted'] for x in hist),'budget':{'actual_examples':TOTAL*BATCH}};r['runs'].append(rec);pending.append((rec,seed,s));e.save(output,r);e.emit('LAB_SAVED')
        for rec,seed,s in pending:
            audit=e.evals(s,seed,4);rec['audit']={'groups':e.compact(audit),'learnable_mean':float(e.acc(audit)[list(e.LEARN)].mean()),'old_mean':float(e.acc(audit)[list(e.OLD)].mean())};rec['final']={'groups':rec['audit']['groups']}
        summary={}
        for arm in ARMS:
            rows=[x for x in r['runs'] if x['method_id']==arm];hist=[h for x in rows for h in x['history']];summary[arm]={'learnable_mean':float(np.mean([x['audit']['learnable_mean'] for x in rows])),'old_mean':float(np.mean([x['audit']['old_mean'] for x in rows])),'accepted':sum(x['accepted'] for x in rows),'unobservable_visits':sum(h['task'] in e.UNOBS for h in hist),'prediction_mae':float(np.mean([h['prediction_abs_error'] for h in hist])),'zero_prediction_mae':float(np.mean([h['zero_prediction_abs_error'] for h in hist])),'source_rejections':sum(not h['decision']['source_verified'] for h in hist),'action_counts':[sum(h['action']==a for h in hist) for a in range(3)]}
        r.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=len(SEEDS)*e.PRE*BATCH+total*TOTAL*BATCH,summary=summary);e.save(output,r);e.emit('LAB_SAVED')
    except Exception as exc:
        r.update(state='error',error=str(exc),traceback=traceback.format_exc(),completed_runs=len(r['runs']),seconds=time.monotonic()-start);e.save(output,r);e.emit('LAB_SAVED');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=TOTAL);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==TOTAL;run(a.output)
