import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import json,hashlib,re,time,argparse,traceback
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import world as w
SEEDS=(11,23,37,53,71,89,101,113); BUDGETS=(8,24,48); WIDTHS=(64,128); STEPS=1500; BATCH=24; D=1024; LR=.06
ARMS={'plain':'Klasik Öğrenme','positive':'Anlam Bağı','contrast':'Karşıtlı Anlam Bağı'}
LIMIT='Üç açık ilişki (neden, zaman sırası, koşul), elle yazılmış kontrollü cümleler. Aynı olay çifti her etikette görülür; koşul kipleri ve ilişki bağlaçları yüzeysel ipucu olabilir. Hedef ilişki açıkça ifade edilen bağdır; örtük nedenler veya gerçek dünya doğruluğu ölçülmez. Bazı cümleler gündelikten daha yazılıdır. Uzak panel yeni şablonlar ve bazı yeni bağlaçlar içerir, bütün sözcükler yeni değildir. Eşit veri, aynı gradyan adımı, aynı sıra ve başlangıç; ek kayıp hesap maliyeti farklıdır. Collect yok. Bağ kaybı etiketli çiftler kullanır; kendiliğinden ilişki keşfi değildir.'
def rng(*x):return np.random.default_rng(np.random.SeedSequence(x))
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
@lru_cache(maxsize=200000)
def slot(s):
 b=hashlib.blake2b(s.encode(),digest_size=8).digest();return int.from_bytes(b[:4],'little')%D,1 if b[4]&1 else -1
@lru_cache(maxsize=50000)
def feature(c):
 x=np.zeros(D,'f')
 def put(s,v=1):
  j,sg=slot(s);x[j]+=sg*v
 for z in re.findall(r'\w+',c.replace('İ','i').replace('I','ı').lower()):
  put('w:'+z)
  for n in (1,2,3):
   for j in range(len(z)-n+1):put('g:'+z[j:j+n],.35)
 return x/max(float(np.linalg.norm(x)),1.)*4

def pack(rows):return np.stack([feature(r['context']) for r in rows]),np.array([r['label'] for r in rows]),rows
def initial(seed,h):
 r=rng(seed,h,91);return [r.normal(0,.06,(D,h)).astype('f'),np.zeros(h,'f'),r.normal(0,.08,(h,3)).astype('f'),np.zeros(3,'f')]
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def forward(p,x):
 a,b,u,c=p;h=np.tanh(x@a+b);return h,h@u+c

def update(p,x,y,arm):
 h,z=forward(p,x);z=z-z.max(1,keepdims=True);e=np.exp(z);pr=e/e.sum(1,keepdims=True);loss=-np.log(np.maximum(pr[np.arange(len(y)),y],1e-20)).mean();pr[np.arange(len(y)),y]-=1;pr/=len(y);a,b,u,c=p;dh=pr@u.T
 if arm!='plain':
  # batch is blocks [class0 form1,form2, class1 form1,form2, class2 form1,form2]
  q=h.reshape(-1,3,2,h.shape[1]); g=np.zeros_like(q);diff=q[:,:,0]-q[:,:,1];scale=.5/diff.size
  loss+=float(scale*np.sum(diff**2));g[:,:,0]+=2*scale*diff;g[:,:,1]-=2*scale*diff
  if arm=='contrast':
   # same events and same form index, different explicit relationship; squared distance margin
   for j,k in ((0,1),(0,2),(1,2)):
    d=q[:,j]-q[:,k];dist=(d*d).mean(axis=-1,keepdims=True);gap=np.maximum(.15-dist,0);weight=.5/3
    loss+=float(weight*gap.mean());grad=-2*weight*d*(gap>0)/d.size;g[:,j]+=grad;g[:,k]-=grad
  dh+=g.reshape(h.shape)
 dh*=1-h*h;gs=[x.T@dh,dh.sum(0),h.T@pr,pr.sum(0)]
 for v,g in zip(p,gs):v-=LR*g
 return float(loss)

def evaluate(p,data):
 x,y,rows=data;h,z=forward(p,x);pred=z.argmax(1);g=pred==y;out={'Tümü':{'exact':int(g.sum()),'total':len(g)}}
 for f,name in enumerate(w.FAMILIES):
  m=y==f;out[name]={'exact':int(g[m].sum()),'total':int(m.sum())}
 out['İki anlatım da doğru']={'exact':int(g.reshape(-1,2).all(1).sum()),'total':len(g)//2}
 q=h.reshape(-1,3,2,h.shape[1]);diag={'positive_distance':float(((q[:,:,0]-q[:,:,1])**2).mean()),'negative_distance':float(np.mean([((q[:,a]-q[:,b])**2).mean() for a,b in ((0,1),(0,2),(1,2))]))}
 return out,g,pred,diag

def live(p,data,index,step):
 a,g,pred,_=evaluate(p,data);j=int(np.flatnonzero(~g)[0]) if (~g).any() else 0;r=data[2][j];m={k:{'correct':a[n]['exact'],'total':a[n]['total']} for k,n in zip(('all','cause','time','condition'),('Tümü',*w.FAMILIES))};emit('LAB_LIVE',run=index,step=step,phase='development',metrics=m,example={'context':r['context'],'question':'Cümlede hangi ilişki açıkça belirtiliyor?','expected':w.LABELS[r['label']],'actual':w.LABELS[int(pred[j])],'explanation':'Geliştirme sorusu; nihai sınav değil.'});emit('LAB_ELI5',text=f'Yeni anlatımlarda {a["Tümü"]["exact"]}/{a["Tümü"]["total"]} doğru.');return a

def schedule(seed,budget,n,steps):
 r=rng(seed,budget,101);q=[];groups=n//6
 while len(q)<steps*(BATCH//6):q.extend(r.permutation(groups).tolist())
 return (np.array(q[:steps*(BATCH//6)])[:,None]*6+np.arange(6)).reshape(steps,BATCH)

def run(output,seeds=SEEDS,budgets=BUDGETS,widths=WIDTHS,steps=STEPS):
 t=time.monotonic();total=len(seeds)*len(budgets)*len(widths)*len(ARMS);idx=examples=0;report={'state':'running','display_name':'Yaşayan Türkçe · Anlamın Özü','version':'living-meaning-essence-1','config':dict(seeds=seeds,budgets=budgets,widths=widths,arms=ARMS,steps=steps,batch=BATCH,planned_runs=total,limitations=LIMIT),'runs':[]};save(output,report)
 dev=pack(w.rows('dev','train'));panels={'known_new_form':w.rows('train','near'),'new_scene':w.rows('audit','train'),'new_scene_new_form':w.rows('audit','near'),'far':w.rows('audit','far')};pending=[]
 try:
  for seed in seeds:
   for budget in budgets:
    rows=w.rows('train','train',budget,seed);ss=schedule(seed,budget,len(rows),steps);sh=hashlib.sha256(ss.tobytes()).hexdigest();train=pack(rows);x,y,_=train
    for h in widths:
     base=initial(seed,h);bh=digest(base)
     for arm,name in ARMS.items():
      idx+=1;emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,budget=budget,width=h);p=[v.copy() for v in base];curve=[dict(step=0,development=live(p,dev,idx,0))]
      for s,ind in enumerate(ss,1):
       loss=update(p,x[ind],y[ind],arm);examples+=len(ind)
       if s%50==0 or s==steps:emit('LAB_PROGRESS',step=s,steps=steps,loss=loss)
       if s%200==0 or s==steps:curve.append(dict(step=s,development=live(p,dev,idx,s)))
      assert digest(base)==bh
      rec=dict(status='complete',arm=name,method_id=arm,seed=seed,budget_per_family=budget,width=h,parameters=sum(v.size for v in p),initial_hash=bh,final_hash=digest(p),schedule_hash=sh,budget=dict(actual_examples=steps*BATCH,unique_available=len(rows),unique_seen=len(set(ss.ravel().tolist()))),development=curve,train=evaluate(p,train)[0]);report['runs'].append(rec);pending.append((rec,p));report['actual_examples_completed']=examples;save(output,report);emit('LAB_SAVED')
  auditpacks={k:pack(v) for k,v in panels.items()}
  for rec,p in pending:
   rec['audit']={}
   for k,data in auditpacks.items():
    a,g,pr,diag=evaluate(p,data);rec['audit'][k]=a;rec['audit'][k+'_geometry']=diag;rec['audit'][k+'_predictions']=[int(v) for v in pr];rec['audit'][k+'_confusion']=[[int(sum((data[1]==i)&(pr==j))) for j in range(3)] for i in range(3)]
   rec['final']={'groups':{**rec['audit']['far'],'Yeni olay':rec['audit']['new_scene']['Tümü'],'Yeni anlatım':rec['audit']['known_new_form']['Tümü'],'Yeni olay ve anlatım':rec['audit']['new_scene_new_form']['Tümü']}}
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
