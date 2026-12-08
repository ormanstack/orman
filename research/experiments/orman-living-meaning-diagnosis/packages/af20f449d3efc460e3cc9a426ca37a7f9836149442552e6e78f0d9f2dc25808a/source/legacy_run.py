import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import json,hashlib,re,time,argparse,traceback
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import world as w
SEEDS=(11,23,37,53,71,89,101,113,127,149,167,191); BUDGETS=(16,64,192); WIDTHS=(32,128,256); STEPS=2500; BATCH=24; D=1024; LR=.06
ARMS={'plain':'Düz Bakış','ordered':'Sıralı Bakış','matched':'Eşli Fark','shuffled':'Karışık Fark'}
LIMIT='Hazır üç ilişki etiketi, elle yazılmış kontrollü olaylar; doğal konuşma veya kendiliğinden keşif değil. Yeni olaylar bazı kökleri paylaşabilir. Uzak bağlaçlar kısmen görülmemiş, koşul eki ortaktır. Yazım testi tek kontrollü harf değişimi, çeldirici tek ilgisiz cümle; gerçek kullanıcı yazım hatası değil. Aynı veri, başlangıç, sıra; ek işlem maliyeti eşit değil. Eski sınav tekrar kullanılıyor, yeni sınav bağımsız sahneler içerir fakat aynı araştırmacı tarafından hazırlanmıştır. Collect yok.'
def rng(*x):return np.random.default_rng(np.random.SeedSequence(x))
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
@lru_cache(maxsize=200000)
def slot(s):
 b=hashlib.blake2b(s.encode(),digest_size=8).digest();return int.from_bytes(b[:4],'little')%D,1 if b[4]&1 else -1
@lru_cache(maxsize=50000)
def feature(c,ordered=False):
 x=np.zeros(D,'f')
 def put(s,v=1):
  j,sg=slot(s);x[j]+=sg*v
 tokens=re.findall(r'\w+',c.replace('İ','i').replace('I','ı').lower())
 for z in tokens:
  put('w:'+z)
  for n in (1,2,3):
   for j in range(len(z)-n+1):put('g:'+z[j:j+n],.35)
 if ordered:
  for i,z in enumerate(tokens):
   put(f"pos:{min(i,3)}:{z}",.6);put(f"end:{min(len(tokens)-1-i,3)}:{z}",.6)
   if i:put("pair:"+tokens[i-1]+" "+z,.8)
   if i:put("suffixpair:"+tokens[i-1][-3:]+" "+z[-3:],.35)
 return x/max(float(np.linalg.norm(x)),1.)*4

def pack(rows,ordered=False):return np.stack([feature(r['context'],ordered) for r in rows]),np.array([r['label'] for r in rows]),rows
def initial(seed,h):
 r=rng(seed,h,91);return [r.normal(0,.06,(D,h)).astype('f'),np.zeros(h,'f'),r.normal(0,.08,(h,3)).astype('f'),np.zeros(3,'f')]
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def forward(p,x):
 a,b,u,c=p;h=np.tanh(x@a+b);return h,h@u+c

def pair_penalty(z,arm):
 # Each block: same scene, 3 relations, 2 forms. Matched vs shifted scene.
 q=z.reshape(-1,3,2,3);g=np.zeros_like(q);loss=0.;groups=len(q);ix=np.arange(groups)
 jx=ix if arm=='matched' else np.roll(ix,1)
 for a,b in ((0,1),(0,2),(1,2)):
  # correct-vs-rival margin difference under a changed relation
  m=(q[ix,a,:,a]-q[ix,a,:,b])-(q[jx,b,:,a]-q[jx,b,:,b]);gap=np.maximum(2.-m,0.)
  weight=.3/3;loss+=weight*float(gap.mean());v=weight*(gap>0).astype('f')/gap.size
  g[ix,a,:,a]-=v;g[ix,a,:,b]+=v;g[jx,b,:,a]+=v;g[jx,b,:,b]-=v
 return loss,g.reshape(z.shape)

def update(p,x,y,arm):
 h,z=forward(p,x);z=z-z.max(1,keepdims=True);e=np.exp(z);pr=e/e.sum(1,keepdims=True);loss=-np.log(np.maximum(pr[np.arange(len(y)),y],1e-20)).mean();pr[np.arange(len(y)),y]-=1;pr/=len(y);a,b,u,c=p
 if arm in ('matched','shuffled'):
  extra,g=pair_penalty(z,arm);loss+=extra;pr+=g
 dh=(pr@u.T)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@pr,pr.sum(0)]
 for v,g in zip(p,gs):v-=LR*g
 return float(loss)

def evaluate(p,data):
 x,y,rows=data;h,z=forward(p,x);pred=z.argmax(1);g=pred==y;out={'Tümü':{'exact':int(g.sum()),'total':len(g)}}
 for f,name in enumerate(w.FAMILIES):
  m=y==f;out[name]={'exact':int(g[m].sum()),'total':int(m.sum())}
 out['İki anlatım da doğru']={'exact':int(g.reshape(-1,2).all(1).sum()),'total':len(g)//2}
 out['Altı eşli cümle de doğru']={'exact':int(g.reshape(-1,6).all(1).sum()),'total':len(g)//6}
 q=h.reshape(-1,3,2,h.shape[1]);diag={'positive_distance':float(((q[:,:,0]-q[:,:,1])**2).mean()),'negative_distance':float(np.mean([((q[:,a]-q[:,b])**2).mean() for a,b in ((0,1),(0,2),(1,2))]))}
 return out,g,pred,diag

def live(p,data,index,step):
 a,g,pred,_=evaluate(p,data);j=int(np.flatnonzero(~g)[0]) if (~g).any() else 0;r=data[2][j];m={k:{'correct':a[n]['exact'],'total':a[n]['total']} for k,n in zip(('all','cause','time','condition'),('Tümü',*w.FAMILIES))};emit('LAB_LIVE',run=index,step=step,phase='development',metrics=m,example={'context':r['context'],'question':'Cümlede hangi ilişki açıkça belirtiliyor?','expected':w.LABELS[r['label']],'actual':w.LABELS[int(pred[j])],'explanation':'Geliştirme sorusu; nihai sınav değil.'});emit('LAB_ELI5',text=f'Yeni anlatımlarda {a["Tümü"]["exact"]}/{a["Tümü"]["total"]} doğru.');return a

def schedule(seed,budget,n,steps):
 r=rng(seed,budget,101);q=[];groups=n//6
 while len(q)<steps*(BATCH//6):q.extend(r.permutation(groups).tolist())
 return (np.array(q[:steps*(BATCH//6)])[:,None]*6+np.arange(6)).reshape(steps,BATCH)

def run(output,seeds=SEEDS,budgets=BUDGETS,widths=WIDTHS,steps=STEPS):
 t=time.monotonic();total=len(seeds)*len(budgets)*len(widths)*len(ARMS);idx=examples=0;report={'state':'running','display_name':'Yaşayan Türkçe · Anlamın Dayanıklılığı','version':'living-meaning-robustness-1','config':dict(seeds=seeds,budgets=budgets,widths=widths,arms=ARMS,steps=steps,batch=BATCH,planned_runs=total,limitations=LIMIT),'runs':[]};save(output,report)
 devrows=w.rows('dev','train');panels=w.panels();pending=[]
 try:
  for seed in seeds:
   for budget in budgets:
    rows=w.rows('train','train',budget,seed);ss=schedule(seed,budget,len(rows),steps);sh=hashlib.sha256(ss.tobytes()).hexdigest();trains={o:pack(rows,o) for o in (False,True)}
    for h in widths:
     base=initial(seed,h);bh=digest(base)
     for arm,name in ARMS.items():
      ordered=arm!='plain';train=trains[ordered];x,y,_=train;dev=pack(devrows,ordered)
      idx+=1;emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,budget=budget,width=h);p=[v.copy() for v in base];curve=[dict(step=0,development=live(p,dev,idx,0))]
      for s,ind in enumerate(ss,1):
       loss=update(p,x[ind],y[ind],arm);examples+=len(ind)
       if s%50==0 or s==steps:emit('LAB_PROGRESS',step=s,steps=steps,loss=loss)
       if s%200==0 or s==steps:curve.append(dict(step=s,development=live(p,dev,idx,s)))
      assert digest(base)==bh
      rec=dict(status='complete',arm=name,method_id=arm,seed=seed,budget_per_family=budget,width=h,parameters=sum(v.size for v in p),initial_hash=bh,final_hash=digest(p),schedule_hash=sh,budget=dict(actual_examples=steps*BATCH,unique_available=len(rows),unique_seen=len(set(ss.ravel().tolist()))),train_scenes=sorted({rows[i]['scene'] for i in set(ss.ravel().tolist())}),development=curve,train=evaluate(p,train)[0]);report['runs'].append(rec);pending.append((rec,p,ordered));report['actual_examples_completed']=examples;save(output,report);emit('LAB_SAVED')
  auditpacks={o:{k:pack(v,o) for k,v in panels.items()} for o in (False,True)}
  for rec,p,ordered in pending:
   rec['audit']={}
   for k,data in auditpacks[ordered].items():
    a,g,pr,diag=evaluate(p,data);rec['audit'][k]=a;rec['audit'][k+'_geometry']=diag;rec['audit'][k+'_predictions']=[int(v) for v in pr];rec['audit'][k+'_confusion']=[[int(sum((data[1]==i)&(pr==j))) for j in range(3)] for i in range(3)]
   pool=panels['train_pool_new_form'];poolpred=np.array(rec['audit']['train_pool_new_form_predictions']);poolgold=np.array([v['label'] for v in pool]);seen=np.array([v['scene'] in rec['train_scenes'] for v in pool]);rec['scene_transfer']={k:{'exact':int(sum((poolpred==poolgold)&m)),'total':int(sum(m))} for k,m in [('seen_scene',seen),('unseen_train_pool_scene',~seen)]}
   clean=np.array(rec['audit']['robust_clean_predictions']);gold=np.array([r['label'] for r in panels['robust_clean']]);rec['robustness']={}
   for key in ('robust_typo','robust_distractor'):
    pred=np.array(rec['audit'][key+'_predictions']);rec['robustness'][key]={'both_correct':int(sum((clean==gold)&(pred==gold))),'clean_correct_changed_wrong':int(sum((clean==gold)&(pred!=gold))),'total':len(gold)}
   rec['final']={'groups':{**rec['audit']['far'],'Yeni olay':rec['audit']['new_scene']['Tümü'],'Yeni anlatım':rec['audit']['train_pool_new_form']['Tümü'],'Yeni olay ve anlatım':rec['audit']['new_scene_new_form']['Tümü'],'Asgari fark':rec['audit']['minimal']['Tümü'],'Asgari fark altısı':rec['audit']['minimal']['Altı eşli cümle de doğru'],'Ters anlatım':rec['audit']['reverse']['Tümü'],'Yazım hatası':rec['audit']['robust_typo']['Tümü'],'Çeldirici':rec['audit']['robust_distractor']['Tümü']}}
  summary={}
  for b in budgets:
   for h in widths:
    for a in ARMS:
     rr=[r for r in report['runs'] if (r['budget_per_family'],r['width'],r['method_id'])==(b,h,a)];summary[f'{b}/{h}/{a}']={k:{g:sum(r['audit'][k][g]['exact'] for r in rr)/sum(r['audit'][k][g]['total'] for r in rr) for g in rr[0]['audit'][k]} for k in panels}
  paired={}
  for b in budgets:
   for h in widths:
    rr={(r['seed'],r['method_id']):r for r in report['runs'] if (r['budget_per_family'],r['width'])==(b,h)}
    for a in ('matched','shuffled','ordered'):
     for panel in ('far','reverse','minimal','robust_typo','robust_distractor'):
      base='ordered' if a in ('matched','shuffled') else 'plain';ds=[]
      for seed in seeds:
       x=rr[(seed,a)]['audit'][panel]['Tümü'];y=rr[(seed,base)]['audit'][panel]['Tümü'];ds.append(x['exact']/x['total']-y['exact']/y['total'])
      paired[f'{b}/{h}/{a}/{panel}']={'baseline':base,'mean_delta':float(np.mean(ds)),'seed_deltas':ds,'wins':sum(d>0 for d in ds),'ties':sum(d==0 for d in ds),'losses':sum(d<0 for d in ds)}
  report['paired_comparisons']=paired
  report.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-t,actual_examples_completed=examples,summary=summary,audit_questions=panels);save(output,report);emit('LAB_SAVED');return report
 except Exception as ex:
  report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),seconds=time.monotonic()-t,actual_examples_completed=examples);save(output,report);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
