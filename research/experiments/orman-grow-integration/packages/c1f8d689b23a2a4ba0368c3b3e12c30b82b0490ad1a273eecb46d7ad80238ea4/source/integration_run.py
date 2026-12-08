"""Grow integration experiment. CPU NumPy; no sleep, no production data or model writes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse, copy, time, traceback, hashlib, json
import numpy as np
import engine as e
SEEDS=(11,23,37,53,71,89,107,131)
ARMS={'equal':'Eşit Ders','progress':'İlerleme Odaklı','protect':'Kazanımı Koruyan','integrated':'Bütünleşik Grow'}
TASKS=('Eski Yön','Eski İşaret','Yeni Toplam','Yeni Çarpım','Yeni Karma','Yeni Karşılaştırma','Yeni Eşik','Yeni Üçlü','Yeni Mantık','Yeni Parçalı','Hatalı Kaynak','Gizli Bilgi')
WAVES=((0,1,2,3,4,10),(0,1,2,3,4,5,6,7,10,11),tuple(range(12)))
OLD=(0,1); GOOD=tuple(range(2,10)); BAD=(10,11); K=len(TASKS); D=24; H=256; N=512; BATCH=128; PRE=400; ROUNDS=180; STEPS=80; PROBE=16; TOTAL=ROUNDS*STEPS

def bank(seed,split,rr,t,n):
    r=e.rng(seed,split,rr,t); x=r.normal(size=(n,D)); z=x.T
    f=(z[0]+.7*z[1],z[2]-.8*z[3],z[4]+z[5]-.3*z[0],z[0]*z[3]+.2*z[6],z[2]+.7*z[6]*z[7],abs(z[8])-abs(z[9]),z[10]+z[11]-.7,z[12]*z[13]*z[14]+.15*z[0],np.where(z[15]>0,z[16],z[17]),np.where(z[18]>0,z[19]+z[20],z[21]-z[22]),r.normal(size=n),r.normal(size=n))
    xx=np.concatenate((x,np.eye(K)[np.full(n,t)]),axis=1).astype(np.float32); return xx,(f[t]>0).astype(np.float32)

def initial(seed):
    r=e.rng(seed,88); p=[r.normal(0,.13,(D+K,H)).astype(np.float32),np.zeros(H,np.float32),r.normal(0,.08,(H,K)).astype(np.float32),np.zeros(K,np.float32)];return {'p':p,'v':[np.zeros_like(a) for a in p],'step':0}
def forward(s,x):
    w,b,u,c=s['p'];h=np.tanh(x@w+b);t=x[:,D:].argmax(1);return h,(h@u+c)[np.arange(len(x)),t],t
def update(s,x,y):
    h,z,t=forward(s,x);pr=1/(1+np.exp(-np.clip(z,-40,40)));d=(pr-y)/len(y);dz=np.zeros((len(y),K),np.float32);dz[np.arange(len(y)),t]=d;w,b,u,c=s['p'];dh=(dz@u.T)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
    for i,g in enumerate(gs):s['v'][i]=.9*s['v'][i]+g;s['p'][i]-=.025*s['v'][i]
    s['step']+=1;loss=float(np.mean(np.logaddexp(0,z)-y*z));assert np.isfinite(loss);return loss

def panel(seed,split,rr,tasks):return {t:bank(seed,split,rr,t,N) for t in tasks}
def result(s,p):return {t:((forward(s,x)[1]>0)==y) for t,(x,y) in p.items()}
def acc(a):return {t:float(v.mean()) for t,v in a.items()}
def compact(a):return {TASKS[t]:{'exact':int(v.sum()),'total':len(v)} for t,v in a.items()}
def select(arm,seed,rr,active,dev,visits,ema,stalls,wave_len):
    r=e.rng(seed,77,rr);order=[int(t) for t in e.rng(seed,78,rr//wave_len).permutation(K) if t in active]
    if arm=='equal':return order[(rr%wave_len)%len(order)],'eşit sıra'
    unseen=[t for t in order if visits[t]==0]
    if unseen:return unseen[0],'ilk keşif'
    if r.random()<.2:return int(r.choice(active)),'keşif'
    scores={t:max(ema[t],0)*(1-dev[t])+.02/np.sqrt(visits[t]+1) for t in active}
    if arm=='integrated':
        for t in active:scores[t]/=1+min(stalls[t],8)*.5
    return max(order,key=lambda t:scores[t]),'ölçülen ilerleme'

def allocation(arm,target,anchors,dev,devpanel):
    if arm!='integrated':return [(target,96),(0,16),(1,16)]
    risks={t:max(0,float(result(s,{t:devpanel[t]})[t].mean())-dev[t]) for t,s in anchors.items() if t in devpanel and t!=target}
    if not risks:return [(target,BATCH)]
    ranked=sorted(risks,key=lambda t:(-risks[t],dev[t],t))[:4]
    replay=64 if max(risks.values())>.035 else 32
    return [(target,BATCH-replay)]+[(t,replay//len(ranked)+(i<replay%len(ranked))) for i,t in enumerate(ranked)]

def lesson(seed,rr,j,parts,base=False):
    # combine repeated task allocations to avoid duplicate samples in a batch
    counts={}
    for t,n in parts:counts[t]=counts.get(t,0)+n
    data=[bank(seed,10 if base else 11,rr*1000+j,t,n) for t,n in sorted(counts.items())];return np.concatenate([x for x,y in data]),np.concatenate([y for x,y in data])

def gate(parent,child,p,anchors,t):
    b=result(parent,p);a=result(child,p);ba,aa=acc(b),acc(a);d=a[t].astype(float)-b[t].astype(float);lower=float(d.mean()-1.96*d.std(ddof=1)/np.sqrt(len(d)))
    losses={}
    for k,s in anchors.items():
        anchor=float(result(s,{k:p[k]})[k].mean());losses[k]={'anchor':anchor,'before':ba[k],'after':aa[k],'from_anchor':aa[k]-anchor,'delta':aa[k]-ba[k]}
    perf=lower>.005 and all(v['delta']>=-.04 and v['from_anchor']>=-.06 for v in losses.values());source=t!=10
    return {'accepted':bool(perf and source),'performance_pass':bool(perf),'source_verified':source,'target_gain':float(d.mean()),'target_lower_approx':lower,'target_after':aa[t],'protection':losses}

def run(output,seeds=SEEDS,rounds=ROUNDS,steps=STEPS,pre=PRE):
    start=time.monotonic();total=len(seeds)*len(ARMS);wave_len=rounds//3;assert rounds%3==0 and steps>=PROBE
    report={'state':'running','display_name':'Grow Bütünleşme Operasyonu','version':'grow-integration-1','config':{'seeds':list(seeds),'arms':ARMS,'tasks':TASKS,'waves':WAVES,'planned_runs':total,'rounds':rounds,'steps':rounds*steps,'steps_per_round':steps,'probe_steps_included':PROBE,'base_steps_per_seed':pre,'batch':BATCH,'eval_per_task':N,'hidden':H,'split_ids':{'dev':2,'gate':3,'audit':4,'base_train':10,'train':11},'limitations':'Sentetik CPU MLP, görev türü hazır. Sabit üç dalga; kaynak kontrolü sentetik metadata (hatalı etiket), gizli bilgi ayırt edilmez. İlk 16 adım kısa prob; tüm kollar tam eşit bütçe için devam eder. Bütünleşik kolun seçim ve tekrar değişiklikleri paket halinde, nedensel ayrım için yeni ablation gerekir. Koruma eşiği 0.8, yaklaşık eşli hedef alt sınırı ve nokta tahminli koruma; çoklu karşılaştırma düzeltmesi yok. Audit dalga kopyalarında yalnızca koşu bitince, seçimde kullanılmaz. Gerçek Türkçe, Collect, üretim modeli, kalıcı Grow yok.'},'baselines':[],'runs':[]};e.save(output,report);idx=0;examples=0
    try:
        for seed in seeds:
            base=initial(seed)
            for j in range(pre):update(base,*lesson(seed,0,j,[(0,64),(1,64)],True))
            examples+=pre*BATCH;bh=e.digest(base);report['baselines'].append({'seed':seed,'hash':bh,'examples':pre*BATCH})
            for arm,label in ARMS.items():
                idx+=1;e.emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed);s=copy.deepcopy(base);anchors={t:copy.deepcopy(base) for t in OLD};visits=np.zeros(K,int);ema=np.zeros(K);stalls=np.zeros(K,int);hist=[];snapshots=[];rec={'status':'running','arm':label,'method_id':arm,'seed':seed,'initial_hash':bh,'parameters':sum(p.size for p in s['p']),'history':hist,'waves':[]};report['current_run']=rec
                for rr in range(rounds):
                    w=rr//wave_len;active=WAVES[w]
                    if rr%wave_len==0:dp=panel(seed,2,w,active);dev=acc(result(s,dp))
                    t,reason=select(arm,seed,rr,active,dev,visits,ema,stalls,wave_len);parts=allocation(arm,t,anchors,dev,dp);assert sum(n for _,n in parts)==BATCH
                    ph=e.digest(s);child=copy.deepcopy(s);probe_gain=None
                    for j in range(steps):
                        loss=update(child,*lesson(seed,rr,j,parts))
                        if j+1==PROBE:probe_gain=float(result(child,{t:dp[t]})[t].mean())-dev[t]
                    examples+=steps*BATCH;assert e.digest(s)==ph and e.digest(base)==bh
                    cand=acc(result(child,dp));gain=cand[t]-dev[t];gp=panel(seed,3,rr,active);decision=gate(s,child,gp,anchors,t);ch=e.digest(child)
                    ema[t]=gain if visits[t]==0 else .6*ema[t]+.4*gain;visits[t]+=1;stalls[t]=stalls[t]+1 if probe_gain<=.005 and gain<=.005 else 0
                    if decision['accepted']:
                        s=child;dev=cand
                        if arm in ('protect','integrated') and t not in anchors and decision['target_after']>=.8:anchors[t]=copy.deepcopy(s)
                    assert e.digest(s)==(ch if decision['accepted'] else ph)
                    hist.append({'round':rr+1,'wave':w+1,'task':t,'task_name':TASKS[t],'reason':reason,'allocation':parts,'probe_gain':probe_gain,'candidate_dev_gain':gain,'decision':decision,'parent_hash':ph,'candidate_hash':ch,'committed_hash':e.digest(s),'protected':list(anchors),'development':dev,'actual_examples':steps*BATCH})
                    e.emit('LAB_PROGRESS',step=(rr+1)*steps,steps=rounds*steps,loss=loss)
                    if rr%5==4 or rr==0:
                        a=result(s,dp);x,y=dp[t];pred=(forward(s,x)[1]>0).astype(int);bad=np.flatnonzero(pred!=y);j=int(bad[0]) if len(bad) else 0;learn=[k for k in GOOD if k in active]
                        e.emit('LAB_LIVE',run=idx,step=(rr+1)*steps,phase='development',metrics={'learn':{'correct':sum(int(a[k].sum()) for k in learn),'total':len(learn)*N},'old':{'correct':sum(int(a[k].sum()) for k in anchors),'total':len(anchors)*N},'chosen':{'correct':int(a[t].sum()),'total':N}},example={'context':TASKS[t]+' / '+', '.join(f'{v:.2f}' for v in x[j,:5]),'question':'Sentetik sınıf 0 mı 1 mi?','expected':str(int(y[j])),'actual':str(pred[j]),'explanation':'Gerçek geliştirme örneği; 24 girdinin ilk beşi gösteriliyor.'})
                        e.emit('LAB_ELI5',text=f'Dalga {w+1}/3: {TASKS[t]}; '+('öğrenme kabul edildi' if decision['accepted'] else 'önceki model korundu')+f'. Korunan görev: {len(anchors)}.')
                    if (rr+1)%wave_len==0:snapshots.append(copy.deepcopy(s))
                    if rr%20==19:report['actual_examples_completed']=examples;e.save(output,report);e.emit('LAB_SAVED')
                # Audit all snapshots only after decisions. Same fresh final panel for retention comparison.
                ap=panel(seed,4,0,range(K));aa=[acc(result(q,ap)) for q in snapshots];last=aa[-1];base_a=acc(result(base,ap));acquired=[t for t in GOOD if any(t in WAVES[w] and aa[w][t]>=.8 for w in (0,1))];ret=[max(aa[w][t] for w in (0,1) if t in WAVES[w])-last[t] for t in acquired]
                rec.update(status='complete',final_hash=e.digest(s),accepted=sum(h['decision']['accepted'] for h in hist),visits=visits.tolist(),budget={'actual_examples':rounds*steps*BATCH},audit={'wave_accuracy':aa,'base':base_a,'learnable_mean':float(np.mean([last[t] for t in GOOD])),'old_mean':float(np.mean([last[t] for t in OLD])),'acquired_tasks':acquired,'acquired_mean_drop':float(np.mean(ret)) if ret else None,'acquired_retained_within_6pp':sum(d<=.06 for d in ret),'bad_visits':sum(h['task'] in BAD for h in hist),'bad_accepts':sum(h['task'] in BAD and h['decision']['accepted'] for h in hist)},final={'groups':compact(result(s,ap))});report['runs'].append(rec);report.pop('current_run',None);report['actual_examples_completed']=examples;e.save(output,report);e.emit('LAB_SAVED')
        summary={}
        for arm in ARMS:
            rows=[x for x in report['runs'] if x['method_id']==arm];ds=[x['audit']['acquired_mean_drop'] for x in rows if x['audit']['acquired_mean_drop'] is not None];summary[arm]={'learnable_mean':float(np.mean([x['audit']['learnable_mean'] for x in rows])),'old_mean':float(np.mean([x['audit']['old_mean'] for x in rows])),'accepted':sum(x['accepted'] for x in rows),'bad_visits':sum(x['audit']['bad_visits'] for x in rows),'bad_accepts':sum(x['audit']['bad_accepts'] for x in rows),'acquired_count':sum(len(x['audit']['acquired_tasks']) for x in rows),'acquired_retained_within_6pp':sum(x['audit']['acquired_retained_within_6pp'] for x in rows),'acquired_mean_drop':float(np.mean(ds)) if ds else None}
        report.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=examples,summary=summary);e.save(output,report);e.emit('LAB_SAVED');return report
    except Exception as ex:
        report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),seconds=time.monotonic()-start,actual_examples_completed=examples);e.save(output,report);e.emit('LAB_SAVED');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=TOTAL);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==TOTAL;run(a.output)
