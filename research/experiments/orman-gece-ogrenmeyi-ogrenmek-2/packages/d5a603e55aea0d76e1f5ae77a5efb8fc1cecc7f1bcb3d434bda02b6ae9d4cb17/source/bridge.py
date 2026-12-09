"""Authored Turkish usage mini-set, not a natural corpus. No object semantic features.
Each object has literal contextual observations (verb lemmas, case surface forms).
Task: aç/yak equivalence in explicitly specified everyday electrical/combustion contexts.
Other verbs are contextual evidence; labels are researcher judgments, not inferred truth."""
import numpy as np
from native import run
# (object form, contextual verb tokens, same-task judgment for aç/yak in intended literal context)
DATA=[
('ışığı','söndür kapat çalıştır aydınlat',1),('lambayı','söndür kapat tak aydınlat',1),('avizeyi','söndür kapat tak aydınlat',1),('ampulü','söndür kapat değiştir aydınlat',1),('feneri','söndür kapat tut aydınlat',1),('projektörü','söndür kapat çalıştır aydınlat',1),('gece lambasını','söndür kapat tak aydınlat',1),('masa lambasını','söndür kapat taşı aydınlat',1),('led şeridi','söndür kapat tak aydınlat',1),('ışıldağı','söndür kapat taşı aydınlat',1),
('kapıyı','kapat kilitle it kır',0),('pencereyi','kapat kilitle sil kır',0),('çekmeceyi','kapat çek it boşalt',0),('dolabı','kapat kilitle taşı boşalt',0),('şişeyi','kapat doldur kır boşalt',0),('kutuyu','kapat doldur taşı boşalt',0),('paketi','kapat yırt tut taşı',0),('perdeyi','kapat çek yıka as',0),('kitabı','kapat oku tut taşı',0),('zarfı','kapat yırt tut taşı',0),
('kağıdı','yırt söndür katla tutuştur',0),('odunu','kes söndür taşı tutuştur',0),('kömürü','söndür taşı tutuştur kır',0),('mumu','söndür tut taşı tutuştur',0),('kibriti','söndür kır tut tutuştur',0),('ateşi','söndür körükle büyüt tutuştur',0),('sobayı','söndür temizle doldur tutuştur',0),('ocağı','söndür temizle kapat tutuştur',0),('hesabı','kapat incele tut kontrol',0),('konuyu','kapat anlat tartış değiştir',0)]

def bridge(seed,policy,detail=False):
 rng=np.random.default_rng(seed);perm=rng.permutation(len(DATA));tr=perm[:16];pr=perm[16:22];te=perm[22:];verbs=sorted({v for _,s,_ in DATA for v in s.split()});raw=[set(s.split()) for _,s,_ in DATA];wug=int(te[0]);raw[wug]=set(sorted(raw[wug])[:2]);names=[x[0] for x in DATA];names[wug]='zırtayı'
 # Native distributional candidate rules: membership, conjunction, disjunction and negation of observed co-occurring verbs.
 X=np.array([[v in s for v in verbs] for s in raw],bool);bank=[np.zeros(len(DATA)),np.ones(len(DATA))]+[X[:,j].astype(float) for j in range(len(verbs))]+[(~X[:,j]).astype(float) for j in range(len(verbs))]
 for a in range(len(verbs)):
  for b in range(a+1,len(verbs)):
   bank.extend([(X[:,a]&X[:,b]).astype(float),(X[:,a]|X[:,b]).astype(float)])
 H=np.asarray(bank);y=np.array([d[2] for d in DATA]);answers=np.tile(y[tr],(13,1));cal=rng.integers(0,2,24);w=dict(seed=seed,H=H[:,tr],P=H[:,pr],T=H[:,te],truth=y[te],pt=y[pr],yt=y[tr],answers=answers,acc=np.ones(13)*.99,caltruth=cal,calanswers=cal)
 arms={name:run(w,p,'fixed',True) for name,p in [('transfer',policy),('random','random'),('predictive','predictive'),('ensemble','ensemble')]}
 # Nearest-neighbour comparator gets same labels queried by transferred policy.
 trace=arms['transfer']['trace'];curve=[]
 for budget in (0,2,4,8,12):
  obs=[tr[q[0]] for q in trace[:budget]];pred=[]
  for j in te:
   if not obs:pred.append(0);continue
   sims=np.array([len(raw[j]&raw[i])/max(1,len(raw[j]|raw[i])) for i in obs]);chosen=np.asarray(obs)[sims==sims.max()];pred.append(int(y[chosen].mean()>=.5))
  curve.append(float(np.mean(np.array(pred)==y[te])))
 out=dict(seed=seed,scores={**{k:v['area'] for k,v in arms.items()},'knn_same_queries':float(np.mean(curve))},wug={k:int((v['probabilities'][-1][0]>=.5)==y[wug]) for k,v in arms.items()},test_objects=[names[i] for i in te],warning='Repeated resplits of the same 30 hand-authored cases; not independent linguistic samples. Lexical segmentation and human judgments supplied.')
 if detail:out.update(arms=arms,train=[names[i] for i in tr],truth=y[te].tolist(),context={names[i]:sorted(raw[i]) for i in range(len(DATA))})
 return out
