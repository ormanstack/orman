import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import json,hashlib,re,time,argparse,traceback
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import world as w
SEEDS=(11,23,37,53,71,89,101,113); BUDGETS=(8,32,96); WIDTHS=(64,128); STEPS=2000; BATCH=24; D=1024; LR=.06
ARMS={'target':'Tek Sözcük','flat':'Düz Cümle','position':'Sıralı Cümle','marked':'İşaretli Cümle'}
LIMIT='Kontrollü -dAn mikro-dünyası: kaynak, neden, karşılaştırma, miktar. Dört etiket her hedef biçimi için eşit. Tek Sözcük bağlamsız negatif kontrol; Düz ve Sıralı Cümle yalnız ham cümleyi görür; İşaretli Cümle ayrıca hedefi görür. Hedef bulma ayrı ölçülmez; cümlede tek hedef vardır. Kalıplar yapay ve yiyecek odaklı; bazı ifadeler bağlamsal olarak garip olabilir. Yeni kökler, yeni kalıplar ve uzak ipuçları ayrı; yakın panel eğitimdeki bazı sözcükleri kullanır. Gerçek doğal konuşma, çoklu hedef ve tüm -dAn işlevleri sınanmaz. Eşit gösterim, aynı başlangıç ve sıra; farklı özellikler farklı hesaplama maliyetine sahip olabilir. Collect kullanılmaz.'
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
 tags=[('t',t)] if arm=='target' else [('c',c)]+([('t',t)] if arm=='marked' else [])
 for tag,s in tags:
  toks=re.findall(r'\w+',s.replace('İ','i').replace('I','ı').lower())
  for j,z in enumerate(toks):
   put(tag+':w:'+z,1.)
   for n in (1,2,3):
    for k in range(len(z)-n+1):put(tag+':g:'+z[k:k+n],.35)
   if arm in ('position','marked'):
    for n in range(1,min(5,len(z))+1):put(tag+':end:'+z[-n:],.5)
    put(tag+':pos:'+str(j)+':'+z,.6);put(tag+':rev:'+str(j-len(toks))+':'+z,.6)
    if j>0:
     put(tag+':pair:'+toks[j-1]+' '+z,.8)
     put(tag+':pairend:'+toks[j-1][-3:]+' '+z[-3:],.5)
  if arm=='marked' and tag=='c':
   for j,z in enumerate(toks):
    if z==t.replace('İ','i').replace('I','ı').lower():
     for k in range(max(0,j-3),min(len(toks),j+4)):
      if k!=j:put('near:'+str(k-j)+':'+toks[k],.9)

 return x/max(float(np.linalg.norm(x)),1.)*4

def pack(arm,rows):return np.stack([feature(arm,r['context'] if arm!='target' else '',r['target'] if arm in ('target','marked') else '') for r in rows]),np.array([r['label'] for r in rows]),rows

def initial(seed,h):
 r=rng(seed,h,91);return [r.normal(0,.06,(D,h)).astype('f'),np.zeros(h,'f'),r.normal(0,.08,(h,4)).astype('f'),np.zeros(4,'f')]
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
 a,g,pred=evaluate(p,data);j=int(np.flatnonzero(~g)[0]) if (~g).any() else 0;r=data[2][j];m={k:{'correct':a[n]['exact'],'total':a[n]['total']} for k,n in zip(('all','source','cause','compare','part'),('Tümü',*w.FAMILIES))};emit('LAB_LIVE',run=index,step=step,phase='development',metrics=m,example={'context':r['context'],'question':'Bu cümlede -dan/-den hangi işlevde?' ,'expected':w.LABELS[r['label']],'actual':w.LABELS[int(pred[j])],'explanation':'Kontrollü geliştirme sorusu; nihai sınav değil.'});emit('LAB_ELI5',text=f'Geliştirme sınavında {a["Tümü"]["exact"]}/{a["Tümü"]["total"]} doğru.');return a

def schedule(seed,budget,n,steps):
 r=rng(seed,budget,101);q=[]
 while len(q)<steps*BATCH:q.extend(r.permutation(n).tolist())
 return np.array(q[:steps*BATCH]).reshape(steps,BATCH)

def run(output,seeds=SEEDS,budgets=BUDGETS,widths=WIDTHS,steps=STEPS):
 t=time.monotonic();total=len(seeds)*len(budgets)*len(widths)*len(ARMS);idx=examples=0;report={'state':'running','display_name':'Yaşayan Türkçe · Eklerin Sınırları','version':'living-suffix-boundaries-1','config':dict(seeds=seeds,budgets=budgets,widths=widths,arms=ARMS,steps=steps,batch=BATCH,planned_runs=total,limitations=LIMIT),'runs':[]};save(output,report)
 dev=w.rows('dev',w.DEV);panels={'known_new_sentence':w.rows('train',w.AUDIT),'new_real_root':w.rows('novel',w.AUDIT),'wug':w.rows('wug',w.AUDIT),'far_wug':w.rows('wug',w.FAR),'far_real':w.rows('novel',w.FAR)};pending=[];devs={a:pack(a,dev) for a in ARMS}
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
    a,g,pr=evaluate(p,auditpacks[rec['method_id'],k]);rec['audit'][k]=a;rec['audit'][k+'_predictions']=[int(v) for v in pr];rec['audit'][k+'_confusion']=[[int(sum((auditpacks[rec['method_id'],k][1]==i)&(pr==j))) for j in range(4)] for i in range(4)]
   rec['final']={'groups':{**rec['audit']['wug'],'Yeni gerçek kök':rec['audit']['new_real_root']['Tümü'],'Yeni cümle':rec['audit']['known_new_sentence']['Tümü'],'Uzak ipucu':rec['audit']['far_wug']['Tümü']}}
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
