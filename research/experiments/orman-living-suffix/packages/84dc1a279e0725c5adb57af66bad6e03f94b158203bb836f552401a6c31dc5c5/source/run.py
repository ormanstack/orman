import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import json,hashlib,re,time,argparse,traceback
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import world as w
SEEDS=(11,23,37,53,71,89,101,113); BUDGETS=(8,32,96); WIDTHS=(64,128); STEPS=1600; BATCH=24; D=1024; LR=.06
ARMS={'flat':'Düz Karakter','edge':'Sözcük Uçları','position':'Sıralı Uçlar'}
LIMIT='Kapalı ve kontrollü Türkçe mikro-dünya. Etiketler 8 sınıf: üç mekânsal rol, var/yok, üç eylem biçimi. Hedef sözcük işaretli, görev ailesi/kök/ek/etiket modele verilmez. Uydurma köklerin ekleri deney üreticisi tarafından düzenli oluşturulur; gerçek Türkçenin tüm ek allomorfları, çok işlevlilik, istisnalar ve sözcük anlamı bu deneyin kapsamı dışında. Aynı eğitim sırası ve başlangıç her temsil içinde karşılaştırılır, farklı genişlikler farklı parametre ve maliyet demektir. Girdi özellikleri hash tabanlı, çakışma olabilir. Audit eğitim kararlarına verilmez; yeni kökler ve şablonlar ayrı. Bilinen kök paneli yeni şablon; dev bağımsız kök ve şablon. Sentetik Collect dışı veri, doğal konuşma yeteneğinin kanıtı değildir.'
def rng(*x):return np.random.default_rng(np.random.SeedSequence(x))
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
@lru_cache(maxsize=200000)
def slot(s):
 b=hashlib.blake2b(s.encode(),digest_size=8).digest();return int.from_bytes(b[:4],'little')%D,1 if b[4]&1 else -1
@lru_cache(maxsize=50000)
def feature(arm,c,t):
 x=np.zeros(D,'f')
 def put(s,v=1):
  j,sg=slot(s);x[j]+=sg*v
 for tag,s in [('c',c),('t',t)]:
  toks=re.findall(r'\w+',s.replace('İ','i').replace('I','ı').lower())
  for j,z in enumerate(toks):
   put(tag+':w:'+z,.6)
   for n in (1,2,3):
    for k in range(len(z)-n+1):put(tag+':g:'+z[k:k+n],.45)
   if arm!='flat':
    for n in range(1,min(6,len(z))+1):
     put(tag+':end:'+z[-n:],1.);put(tag+':start:'+z[:n],.25)
   if arm=='position':
    for k in range(1,min(8,len(z))+1):
     put(tag+':rel:'+str(k)+':'+z[-k],.75)
     if k<len(z):put(tag+':rel2:'+str(k)+':'+z[-k-1:len(z)-k+1],.5)
    if tag=='c':put('context:'+str(j-len(toks))+':'+z[-3:],.35)
 return x/max(float(np.linalg.norm(x)),1.)*4

def pack(arm,rows):return np.stack([feature(arm,r['context'],r['target']) for r in rows]),np.array([r['label'] for r in rows]),rows

def initial(seed,h):
 r=rng(seed,h,91);return [r.normal(0,.06,(D,h)).astype('f'),np.zeros(h,'f'),r.normal(0,.08,(h,8)).astype('f'),np.zeros(8,'f')]
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def forward(p,x):
 a,b,u,c=p;h=np.tanh(x@a+b);return h,h@u+c

def update(p,x,y):
 h,z=forward(p,x);z=z-z.max(1,keepdims=True);e=np.exp(z);pr=e/e.sum(1,keepdims=True);loss=-np.log(np.maximum(pr[np.arange(len(y)),y],1e-20)).mean();pr[np.arange(len(y)),y]-=1;pr/=len(y);a,b,u,c=p;dh=(pr@u.T)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@pr,pr.sum(0)]
 for v,g in zip(p,gs):v-=LR*g
 return float(loss)

def evaluate(p,data):
 x,y,rows=data;pred=forward(p,x)[1].argmax(1);g=pred==y;out={'Tümü':{'exact':int(g.sum()),'total':len(g)}};groups=defaultdict(list)
 for i,r in enumerate(rows):groups[r['group']].append(bool(g[i]))
 for f,name in enumerate(w.FAMILIES):
  m=np.array([r['family']==f for r in rows]);out[name]={'exact':int(g[m].sum()),'total':int(m.sum())}
 out['Bütün ek biçimleri doğru']={'exact':sum(all(v) for v in groups.values()),'total':len(groups)}
 return out,g,pred

def live(p,data,index,step):
 a,g,pred=evaluate(p,data);j=int(np.flatnonzero(~g)[0]) if (~g).any() else 0;r=data[2][j];m={k:{'correct':a[n]['exact'],'total':a[n]['total']} for k,n in zip(('all','case','presence','verb'),('Tümü',*w.FAMILIES))};emit('LAB_LIVE',run=index,step=step,phase='development',metrics=m,example={'context':r['context'],'question':r['target']+' hangi anlam işlevini taşıyor?','expected':w.LABELS[r['label']],'actual':w.LABELS[int(pred[j])],'explanation':'Kontrollü geliştirme sorusu; nihai sınav değil.'});emit('LAB_ELI5',text=f'Geliştirme sınavında {a["Tümü"]["exact"]}/{a["Tümü"]["total"]} doğru.');return a

def schedule(seed,budget,n,steps):
 r=rng(seed,budget,101);q=[]
 while len(q)<steps*BATCH:q.extend(r.permutation(n).tolist())
 return np.array(q[:steps*BATCH]).reshape(steps,BATCH)

def run(output,seeds=SEEDS,budgets=BUDGETS,widths=WIDTHS,steps=STEPS):
 t=time.monotonic();total=len(seeds)*len(budgets)*len(widths)*len(ARMS);idx=examples=0;report={'state':'running','display_name':'Yaşayan Türkçe · Eklerin Dünyası','version':'living-suffix-1','config':dict(seeds=seeds,budgets=budgets,widths=widths,arms=ARMS,steps=steps,batch=BATCH,planned_runs=total,limitations=LIMIT),'runs':[]};save(output,report)
 dev=w.rows('dev',w.DEV);panels={'known_new_sentence':w.rows('train',w.AUDIT),'new_real_root':w.rows('novel',w.AUDIT),'wug':w.rows('wug',w.AUDIT)};pending=[];devs={a:pack(a,dev) for a in ARMS}
 try:
  for seed in seeds:
   for budget in budgets:
    rows=w.rows('train',w.TRAIN,budget,seed);ss=schedule(seed,budget,len(rows),steps);sh=hashlib.sha256(ss.tobytes()).hexdigest();packs={a:pack(a,rows) for a in ARMS}
    for h in widths:
     base=initial(seed,h);bh=digest(base)
     for arm,name in ARMS.items():
      idx+=1;emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,budget=budget,width=h);p=[v.copy() for v in base];x,y,_=packs[arm];curve=[dict(step=0,development=live(p,devs[arm],idx,0))]
      for s,ind in enumerate(ss,1):
       loss=update(p,x[ind],y[ind]);examples+=len(ind)
       if s%50==0 or s==steps:emit('LAB_PROGRESS',step=s,steps=steps,loss=loss)
       if s%200==0 or s==steps:curve.append(dict(step=s,development=live(p,devs[arm],idx,s)))
      assert digest(base)==bh
      rec=dict(status='complete',arm=name,method_id=arm,seed=seed,budget_per_family=budget,width=h,parameters=sum(v.size for v in p),initial_hash=bh,final_hash=digest(p),schedule_hash=sh,budget=dict(actual_examples=steps*BATCH,unique_available=len(rows),unique_seen=len(set(ss.ravel().tolist()))),development=curve,train=evaluate(p,packs[arm])[0]);report['runs'].append(rec);pending.append((rec,p));report['actual_examples_completed']=examples;save(output,report);emit('LAB_SAVED')
  auditpacks={(a,k):pack(a,v) for a in ARMS for k,v in panels.items()}
  for rec,p in pending:
   rec['audit']={}
   for k,rows in panels.items():
    a,g,pr=evaluate(p,auditpacks[rec['method_id'],k]);rec['audit'][k]=a;rec['audit'][k+'_predictions']=[int(v) for v in pr]
   rec['final']={'groups':{**rec['audit']['wug'],'Yeni gerçek kök':rec['audit']['new_real_root']['Tümü'],'Yeni cümle':rec['audit']['known_new_sentence']['Tümü']}}
  summary={}
  for b in budgets:
   for h in widths:
    for a in ARMS:
     rr=[r for r in report['runs'] if (r['budget_per_family'],r['width'],r['method_id'])==(b,h,a)];summary[f'{b}/{h}/{a}']={k:{g:sum(r['audit'][k][g]['exact'] for r in rr)/sum(r['audit'][k][g]['total'] for r in rr) for g in rr[0]['audit'][k]} for k in panels}
  report.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-t,actual_examples_completed=examples,summary=summary,audit_questions=panels);save(output,report);emit('LAB_SAVED');return report
 except Exception as ex:
  report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),seconds=time.monotonic()-t,actual_examples_completed=examples);save(output,report);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
