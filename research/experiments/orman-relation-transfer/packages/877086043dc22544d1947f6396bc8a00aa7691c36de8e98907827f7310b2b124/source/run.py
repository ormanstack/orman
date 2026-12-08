"""Test relation generalization to held-out identities; NumPy only, offline."""
import experience as e
import numpy as np
import argparse,hashlib,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEEDS=(9301,9302,9303,9304,9305,9306)
ARMS=('random','uncertainty','diversity','distance','shuffled')
STEPS=e.STEPS; CHECKS=e.CHECKS
LIMIT='Tek gerçek veri kümesi: el yazısı rakamlar. Oracle aynı/farklı sınıf ilişkisini tanımlar, özellikler hazır. Ayrım sınıf ve örnek bazında; yazar kimliği yok. Yeni sınıflar testte vardır, ancak semantik görev ve veri alanı aynıdır. Sınıf keşfi, dil anlama, alanlar arası aktarım veya bağımsız soru üretimi ölçülmez. Seed ve sınıf bölmeleri aynı veri kaynağından, bağımsız veri kümeleri değildir. Test etiketleri split ve puanlama için kullanılır; sorgu ve fit için kullanılmaz. Sorgu adedi eşit, hesaplama adımları eşit değildir.'
def setup(seed):
 p=ROOT/'digits.json'; d=json.loads(p.read_text());x=np.array(d['x'],float);y=np.array(d['y'],np.int64);rng=np.random.default_rng(seed)
 _,groups=np.unique(x,axis=0,return_inverse=True); classes=rng.permutation(np.unique(y));novel=classes[:3]; known=classes[3:];
 # Any duplicate feature across class boundary is excluded from the training side.
 novel_idx=np.flatnonzero(np.isin(y,novel)); eligible=np.flatnonzero(np.isin(y,known)&~np.isin(groups,groups[novel_idx]));kg=rng.permutation(np.unique(groups[eligible])); held=kg[:len(kg)//3];known_test=eligible[np.isin(groups[eligible],held)];pool=eligible[~np.isin(groups[eligible],held)]
 assert not set(groups[pool])&set(groups[np.r_[known_test,novel_idx]]);assert not set(y[pool])&set(y[novel_idx]);assert len(np.unique(y[pool]))==7
 std=x[pool].std(0);std[std<1e-8]=1; xx=(x-x[pool].mean(0))/std
 pp=e.make_pairs(pool,rng); kp=e.make_pairs(known_test,rng);npair=e.make_pairs(novel_idx,rng);tp=np.concatenate([kp,npair]);feat=lambda pairs:np.minimum(np.abs(xx[pairs[:,0]]-xx[pairs[:,1]]),8.)/np.sqrt(x.shape[1]);
 assert not set(pp.ravel())&set(tp.ravel())
 return feat(pp),feat(tp),pp,tp,y,len(kp),dict(source=d['source'],source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),known_classes=known.tolist(),novel_classes=novel.tolist(),pool_indices=pool.tolist(),known_test_indices=known_test.tolist(),novel_test_indices=novel_idx.tolist(),pool_pair_sha256=e.sha(pp),known_pair_sha256=e.sha(kp),novel_pair_sha256=e.sha(npair),pool_pairs=len(pp),known_pairs=len(kp),novel_pairs=len(npair),excluded_cross_class_duplicates=int(np.isin(y,known).sum()-len(eligible)))
def arm_run(arm,seed,px,tx,pp,tp,y,cut):
 r=e.run_arm(arm,seed,px,tx,pp,tp,y); yy=(y[tp[:,0]]==y[tp[:,1]]).astype(np.int64);features=tx.mean(1,keepdims=True) if arm=='distance' else tx
 r['by_split']={name:{k:e.score(e.prob(features[sl],np.array(w)),yy[sl]) for k,w in r['weights'].items()} for name,sl in [('known',slice(None,cut)),('unseen_classes',slice(cut,None))]}; r['tests']={'novel':{'groups':{name:{'exact':v[str(STEPS)]['exact'],'total':v[str(STEPS)]['total']} for name,v in r['by_split'].items()}}};return r
def run(output,seeds=SEEDS):
 start=time.monotonic();total=len(seeds)*len(ARMS);r=dict(state='running',display_name='Öğrenmenin Yolculuğu',version='relation-transfer-smoke-1',config=dict(seeds=list(seeds),arms=list(ARMS),query_budget=STEPS,checkpoints=list(CHECKS),limitations=LIMIT),datasets={},runs=[],failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0,completed_runs=0,actual_queries_completed=0)
 e.save(output,r);e.emit('LAB_ELI5',text='Bazı rakamları tamamen saklıyoruz. Öğrenilen aynı/farklı ilişkisi yeni rakamlara taşınabiliyor mu?')
 for seed in seeds:
  px,tx,pp,tp,y,cut,audit=setup(seed);r['datasets'][str(seed)]=audit
  for arm in ARMS:
   t=time.monotonic();i=len(r['runs'])+1;e.emit('LAB_RUN',index=i,total=total,method=arm,seed=seed,domain='digits',guided=False,label=f'{arm} · {seed}')
   try:row=dict(status='complete',**arm_run(arm,seed,px,tx,pp,tp,y,cut));r['actual_queries_completed']+=len(row['queries'])
   except Exception as ex:row=dict(status='failed',error=f'{type(ex).__name__}: {ex}');r['failed_runs']+=1
   row.update(domain='digits',seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);r['runs'].append(row);r['completed_runs']=i;e.save(output,r);e.emit('LAB_SAVED')
 r['summary']={name:{a:{str(k):{'mean_balanced_accuracy':float(np.mean(vals)),'n':len(vals),'seed_values':vals} for k in CHECKS if (vals:=[v['by_split'][name][str(k)]['balanced_accuracy'] for v in r['runs'] if v['arm']==a and v['status']=='complete'])} for a in ARMS} for name in ('known','unseen_classes')};r.update(state='complete',seconds=time.monotonic()-start);e.save(output,r);e.emit('LAB_SAVED');return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
