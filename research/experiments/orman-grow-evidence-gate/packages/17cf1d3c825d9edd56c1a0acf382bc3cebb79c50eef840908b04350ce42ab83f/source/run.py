"""Independent acceptance-gate pilot: synthetic tasks, no source oracle."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, math, time, traceback
from collections import defaultdict
import numpy as np
import legacy_trust as old
SEEDS=tuple(range(701,761)); STEPS=120; PRE=300; BATCH=64; N=4096; NULLS=8
ARMS={'clean':'Doğru Ders','random':'Rastgele Etiket','shuffled':'Karışmış Etiket','flipped':'Ters Etiket','noise30':'%30 Gürültü','damage':'Bozucu Ders'}
NULL_NAME='Yeniden Eğitim Null'
ALPHA=.05; GAIN=.02; RETENTION=.03
LIMIT=('Sentetik, açık görev kimlikli ikili görevler; doğal Türkçe değil. Güvenilir sınav etiketleri üreticiden gelir; gerçek kaynak doğrulaması ölçülmez. '
       'Her seed ayrı ebeveyn ve veri akışı, seed içinde ortak ebeveyn ve gate örnekleri. Sekiz null sonlu Monte Carlo referansıdır; tüm null dağılımını kanıtlamaz. '
       'Gürültülü ders gerçekten öğrenme sağlayabilir; %30 gürültünün kabulü tek başına sahte öğrenme değildir. '
       'Bağımsız audit kararların sonrasında, ayar yapmadan okunur; üretici biliniyor, dış kör sınav değildir. Eşikler önceden seçilmiş araştırma ölçütleridir. '
       'İstatistiksel sınırlar iid sentetik sınav satırları ve önceden belirlenmiş sonlu aday ailesi için; sürekli otonom Grow garantisi değil. Collect ve çalışan model değişmez.')

def training(seed, step, arm, base=False, null_id=0):
    if base: return old.train_batch(seed,step,'repeat',True)
    parts=[]
    for task,n in enumerate((16,16,32)):
        x,y=old.bank(seed,1000+step,task,n)
        rng=np.random.default_rng(np.random.SeedSequence([seed,step,task,48031,null_id]))
        if task==2:
            if arm=='random': y=rng.integers(0,2,n)
            elif arm in ('shuffled','null'): y=rng.permutation(y)
            elif arm=='flipped': y=1-y
            elif arm=='noise30':
                y=y.copy(); ids=rng.choice(n,size=round(.30*n),replace=False);y[ids]=1-y[ids]
        elif arm=='damage': y=1-y
        parts.append((x,y))
    return np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts])

def eval_bank(seed,split,n):
    return [old.bank(seed,split,t,n) for t in range(3)]

def score(state,bank):
    return [(old.forward(state,x)[1]>0)==y for x,y in bank]

def bound_lower(v,delta,span):
    """One-sided empirical Bernstein lower bound, sample variance, bounded iid rows."""
    a=np.asarray(v,dtype=np.float64); n=len(a)
    if n<2 or not 0<delta<1: raise ValueError('Invalid confidence inputs')
    z=math.log(2/delta)
    return float(a.mean()-math.sqrt(2*a.var(ddof=1)*z/n)-7*span*z/(3*(n-1)))

def delta(a,b):return a.astype(float)-b.astype(float)

def gate(parent,child,null_scores,alpha=ALPHA,planned_candidates=len(ARMS)):
    # Only correctness vectors enter: no arm, source label, task origin or audit bank.
    if not null_scores:raise ValueError('Matched retrained controls required')
    if len(parent)!=3 or len(child)!=3 or any(len(x)!=3 for x in null_scores):raise ValueError('Task count')
    if any(a.shape!=b.shape for a,b in zip(parent,child)) or any(a.shape!=b.shape for ns in null_scores for a,b in zip(child,ns)):raise ValueError('Matched rows required')
    count=4+len(null_scores) # absolute target, parent target, two old tasks, each null
    d=alpha/(planned_candidates*count)
    gain=bound_lower(delta(child[2],parent[2]),d,2)
    absolute=bound_lower(child[2],d,1)
    old_lower=[bound_lower(delta(child[i],parent[i]),d,2) for i in (0,1)]
    null_lower=[bound_lower(delta(child[2],n[2]),d,2) for n in null_scores]
    checks={'parent_gain':gain>GAIN,'above_chance':absolute>.5+GAIN,
            'above_all_sampled_nulls':min(null_lower)>GAIN,'old_noninferior':min(old_lower)>=-RETENTION}
    return {'accepted':all(checks.values()),'checks':checks,'per_bound_alpha':d,
            'target_accuracy':float(child[2].mean()),'target_lower':absolute,'target_gain_lower':gain,
            'old_delta_lower':old_lower,'target_vs_null_lower':null_lower,'min_target_vs_null_lower':min(null_lower),
            'target_gain':float(delta(child[2],parent[2]).mean()),'old_delta':[float(delta(child[i],parent[i]).mean()) for i in (0,1)],
            'null_target_accuracy':[float(n[2].mean()) for n in null_scores]}

def upper_rate(k,n,alpha=.05):
    """One-sided exact binomial Clopper-Pearson upper; per-arm independent seeds."""
    if not 0<=k<=n or n==0:return None
    if k==n:return 1.
    lo,hi=0.,1.
    for _ in range(70):
        p=(lo+hi)/2
        cdf=sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
        if cdf>alpha:lo=p
        else:hi=p
    return (lo+hi)/2

def group_scores(s):
    return {old.TASKS[t]:{'exact':int(v.sum()),'total':len(v)} for t,v in enumerate(s)}

def run(output,seeds=SEEDS,steps=STEPS,pre=PRE,n=N,nulls=NULLS):
    if len(set(seeds))!=len(seeds) or nulls<1 or n<2:raise ValueError('Invalid configuration')
    started=time.monotonic(); total=len(seeds)*(len(ARMS)+nulls); idx=0; examples=0
    report={'state':'running','display_name':'Öğrenmenin Kanıtı','version':'grow-evidence-gate-1',
      'config':{'seeds':list(seeds),'planned_runs':total,'steps':steps,'base_steps_per_seed':pre,'batch':BATCH,'eval_per_task':n,
        'retrained_nulls_per_parent':nulls,'split_ids':{'gate':3,'audit':4,'train':'1000+step / 101000+step'},
        'thresholds':{'family_alpha_per_parent':ALPHA,'parent_and_null_min_gain':GAIN,'chance_min_gain':GAIN,'old_noninferiority_margin':RETENTION},
        'limits':LIMIT,'note':'Yalnız eski gate ve yeni gate karşılaştırılır; her ikisi aynı gate satırlarını kullanır. Eski 512 örnekli deneyin birebir tekrarı değildir.'},'runs':[],'baselines':[]}
    old.save(output,report);pending=[]
    try:
        for seed in seeds:
            parent=old.initial(seed)
            for step in range(pre):old.update(parent,*training(seed,step,'clean',base=True));examples+=BATCH
            ph=old.digest(parent);g_bank=eval_bank(seed,3,n);g_parent=score(parent,g_bank)
            report['baselines'].append({'seed':seed,'parent_hash':ph,'gate':old.compact(g_parent),'examples':pre*BATCH})
            refs=[];ref_states=[];candidates=[]
            # Every child gets equal computation and the same feature/old-label stream.
            for arm,slot in [('null',i+1) for i in range(nulls)]+[(key,0) for key in ARMS]:
                idx+=1; name=NULL_NAME if arm=='null' else ARMS[arm];child=old.fork(parent); assert old.digest(child)==ph
                old.emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed)
                begin=time.monotonic()
                for step in range(steps):
                    loss=old.update(child,*training(seed,step,arm,null_id=slot));examples+=BATCH
                    if step==0 or (step+1)%30==0 or step+1==steps:old.emit('LAB_PROGRESS',step=step+1,steps=steps,loss=loss)
                assert old.digest(parent)==ph
                g_child=score(child,g_bank)
                rec={'status':'complete','method_id':arm,'arm':name,'null_id':slot if arm=='null' else None,'seed':seed,
                     'parameters':sum(p.size for p in child['p']),'initial_hash':ph,'final_hash':old.digest(child),'parent_unchanged':True,
                     'gate_before':old.compact(g_parent),'gate_after':old.compact(g_child),'seconds':time.monotonic()-begin,
                     'budget':{'actual_examples':steps*BATCH},'final':{'groups':group_scores(g_child)}}
                if arm=='null': refs.append(g_child);ref_states.append((rec,child));text='Eşit hesaplı, karıştırılmış etiketle yeniden eğitilmiş referans.'
                else:
                    rec['old_decision']=old.gate(g_parent,g_child);rec['decision']=gate(g_parent,g_child,refs)
                    chosen=old.fork(child if rec['decision']['accepted'] else parent)
                    rec['committed_hash']=old.digest(chosen);assert rec['committed_hash']==(rec['final_hash'] if rec['decision']['accepted'] else ph)
                    candidates.append((rec,child,chosen));text=f'{name}: eski kapı {"kabul" if rec["old_decision"]["accepted"] else "red"}, yeni kapı {"kabul" if rec["decision"]["accepted"] else "red"}.'
                report['runs'].append(rec);report['actual_examples_completed']=examples;old.save(output,report)
                old.emit('LAB_ELI5',text=text);old.emit('LAB_SAVED')
            pending.append((seed,parent,ref_states,candidates))
        # All gates already frozen before any audit score is computed.
        for seed,parent,ref_states,candidates in pending:
            a_bank=eval_bank(seed,4,n);a_parent=score(parent,a_bank);a_refs=[]
            for rec,child in ref_states:
                ac=score(child,a_bank);a_refs.append(ac);rec['audit']={'parent':old.compact(a_parent),'candidate':old.compact(ac)}
            for rec,child,chosen in candidates:
                ac=score(child,a_bank);comm=score(chosen,a_bank)
                rec['audit']={'parent':old.compact(a_parent),'candidate':old.compact(ac),'committed':old.compact(comm),
                              'independent_rule_diagnostic':gate(a_parent,ac,a_refs),
                              'target_accuracy':float(ac[2].mean()),'target_delta':float(delta(ac[2],a_parent[2]).mean()),
                              'old_deltas':[float(delta(ac[t],a_parent[t]).mean()) for t in (0,1)]}
        summary={}
        for arm in ARMS:
            rows=[r for r in report['runs'] if r['method_id']==arm];nn=len(rows)
            kk=sum(r['decision']['accepted'] for r in rows);oldk=sum(r['old_decision']['accepted'] for r in rows)
            disagreements=sum(r['decision']['accepted'] and not r['audit']['independent_rule_diagnostic']['accepted'] for r in rows)
            summary[arm]={'trials':nn,'old_accepted':oldk,'new_accepted':kk,'acceptance_upper95_one_sided':upper_rate(kk,nn),
                          'accepted_but_audit_rule_failed':disagreements,'audit_rule_disagreement_upper95':upper_rate(disagreements,nn),
                          'mean_audit_target_accuracy':float(np.mean([r['audit']['target_accuracy'] for r in rows])),
                          'mean_audit_target_delta':float(np.mean([r['audit']['target_delta'] for r in rows]))}
        report.update(state='complete',completed_runs=idx,failed_runs=0,seconds=time.monotonic()-started,actual_examples_completed=examples,summary=summary)
        old.save(output,report);old.emit('LAB_SAVED');return report
    except Exception as ex:
        report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),actual_examples_completed=examples);old.save(output,report);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
