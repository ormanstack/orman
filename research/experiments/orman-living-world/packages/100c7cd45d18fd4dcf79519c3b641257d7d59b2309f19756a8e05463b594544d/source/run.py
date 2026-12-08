import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time,re,traceback
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import world as w
SEEDS=(11,23,37,53); BUDGETS=(5,10,20,50); ARMS={'mixed':'Serbest Öğrenme','ordered':'Sıralı Öğrenme','paired':'İlişkisel Öğrenme','curious':'Meraklı Öğrenme'}
STEPS=300; BATCH=6; D=768; H=48; LR=.045
LABELS=('Çıkarılamaz','Çıkarılabilir')
LIMIT='Kontrollü, elle yazılmış Türkçe mikro-dünya; iki seçenekli kanıt sorusu (çıkarılabilir/çıkarılamaz), ters ilişki yanlış olmak zorunda değil. Modelin girdisi ham metin; hazır ilişki/rol etiketi yok. Üç aile, sınırlı şablon ve sentetik kelime. 5/10/20/50 senaryo/aile, her senaryoda iki soru. Sabit 1800 gösterim/koşu; farklı veri bütçelerinde tekrar oranı farklı. Sıralı bloklar tekrar sırasını; ilişkisel kol aynı senaryonun iki sorusunu aynı mini-batch içinde; Meraklı kol geliştirme başarısına göre aile seçimini değiştirir, tam Grow kabul/geri alma yok. Eğitimde eşit veri setleri; Meraklı farklı tekrar dağılımı kullanır. Geliştirme ve audit şablonları ayrı, yakın panelde aynı olgular yer alabilir; yeni kök paneli sentetik, sözcüklerin gerçek anlamını keşfetme testi değil. Basit hash özellikli MLP, mimari başarısızlığı öğrenme imkânsızlığı değildir. Gerçek Collect/Brain kullanılmaz.'
def rng(*v):return np.random.default_rng(np.random.SeedSequence(v))
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
@lru_cache(maxsize=100000)
def slot(s):
 b=hashlib.blake2b(s.encode(),digest_size=8).digest();return int.from_bytes(b[:4],'little')%D,1 if b[4]&1 else -1
@lru_cache(maxsize=50000)
def features(c,q):
 x=np.zeros(D,np.float32)
 for tag,s in [('c',c),('q',q)]:
  toks=re.findall(r'\w+',s.replace('İ','i').replace('I','ı').lower())
  for i,t in enumerate(toks):
   keys=[(tag+':w:'+t,1.),(tag+':p:'+str(i)+':'+t,1.)]
   z='^'+t+'$';keys += [(tag+':g:'+z[j:j+n],.5) for n in (2,3) for j in range(len(z)-n+1)]
   keys += [(tag+':pg:'+str(i)+':'+z[j:j+2],.35) for j in range(len(z)-1)]
   for k,v in keys:
    idx,sign=slot(k);x[idx]+=sign*v
 return x/max(float(np.linalg.norm(x)),1.)*4

def pack(rows):return (np.stack([features(r['context'],r['question']) for r in rows]),np.array([r['label'] for r in rows],np.float32),rows)
def initial(seed):
 r=rng(seed,901);return [r.normal(0,.09,(D,H)).astype('f'),np.zeros(H,'f'),r.normal(0,.12,H).astype('f'),np.zeros(1,'f')]
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def forward(p,x):
 a,b,u,c=p;h=np.tanh(x@a+b);return h,h@u+c

def update(p,x,y):
 h,z=forward(p,x);d=(1/(1+np.exp(-np.clip(z,-30,30)))-y)/len(y);a,b,u,c=p;dh=(d[:,None]*u)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@d,np.array([d.sum()],'f')]
 for i,g in enumerate(gs):p[i]-=LR*g
 return float(np.mean(np.logaddexp(0,z)-y*z))
def evaluate(p,data):
 x,y,rows=data;pred=(forward(p,x)[1]>0).astype(int);good=pred==y;out={}
 for f in range(3):
  idx=np.array([r['family']==f for r in rows]);out[w.FAMILIES[f]]={'exact':int(good[idx].sum()),'total':int(idx.sum())}
 out['Tümü']={'exact':int(good.sum()),'total':len(y)};out['Çift birlikte doğru']={'exact':int(good.reshape(-1,2).all(1).sum()),'total':len(y)//2};return out,good,pred

def per_family(p,d):
 a,_,_=evaluate(p,d);return np.array([a[f]['exact']/a[f]['total'] for f in w.FAMILIES])
class Cycle:
 def __init__(self,items,r):self.items=list(items);self.r=r;self.q=[]
 def take(self,n):
  out=[]
  while len(out)<n:
   if not self.q:self.q=[self.items[i] for i in self.r.permutation(len(self.items))]
   k=min(n-len(out),len(self.q));out+=self.q[:k];self.q=self.q[k:]
  return out

def live(p,d,idx,step,budget):
 a,good,pred=evaluate(p,d);row=d[2][int(np.flatnonzero(~good)[0]) if (~good).any() else 0];j=d[2].index(row)
 metrics={k:{'correct':a[v]['exact'],'total':a[v]['total']} for k,v in [('all','Tümü'),('kind',w.FAMILIES[0]),('part',w.FAMILIES[1]),('case',w.FAMILIES[2])]}
 emit('LAB_LIVE',run=idx,step=step,phase='development',metrics=metrics,example={'context':row['context'],'question':row['question'],'expected':LABELS[row['label']],'actual':LABELS[pred[j]],'explanation':'Verilen bilgiden bu sonuç çıkar mı? Geliştirme örneği; nihai sınav değil.'})
 emit('LAB_ELI5',text=f'Aile başına {budget} senaryo: yeni anlatımlarda geliştirme başarısı %{100*a["Tümü"]["exact"]/a["Tümü"]["total"]:.1f}.')

def run(output,seeds=SEEDS,budgets=BUDGETS):
 start=time.monotonic();total=len(seeds)*len(budgets)*len(ARMS);report={'state':'running','display_name':'Yaşayan Türkçe · Varlıkların Dünyası','version':'living-world-1','config':{'seeds':seeds,'budgets':budgets,'arms':ARMS,'planned_runs':total,'steps':STEPS,'batch':BATCH,'families':w.FAMILIES,'parameters':D*H+2*H+1,'limitations':LIMIT},'runs':[]};save(output,report);idx=0;examples=0
 near=pack(w.audit());novel=pack(w.audit(True));reverse=pack([x for f in range(3) for i in range(len(w.NOVEL[f])) for t in (7,8,9) for x in w.rows(f,i,t,True,True)]);pending=[]
 try:
  for seed in seeds:
   full=w.train_pairs(seed);base=initial(seed);bh=digest(base)
   for budget in budgets:
    pairs=[f[:budget] for f in full]; flat=[[x for p in f for x in p] for f in pairs];allrows=sum(flat,[]);dev=pack(w.development(pairs));train=pack(allrows);lookup={r['id']:i for i,r in enumerate(allrows)}
    for arm,name in ARMS.items():
     idx+=1;emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,budget=budget);p=[a.copy() for a in base];r=rng(seed,budget,101);allcycle=Cycle(allrows,r);fc=[Cycle(f,rng(seed,budget,110+i)) for i,f in enumerate(flat)];pc=[Cycle(f,rng(seed,budget,120+i)) for i,f in enumerate(pairs)];counts=Counter();ids=Counter();checkpoints=[];ema=np.zeros(3);visits=np.zeros(3,int);chosen=0;prev=per_family(p,dev);live(p,dev,idx,0,budget)
     for step in range(STEPS):
      if arm=='mixed':rows=allcycle.take(BATCH)
      elif arm=='ordered':rows=fc[step//(STEPS//3)].take(BATCH)
      elif arm=='paired':rows=[x for j in range(3) for pair in pc[j].take(1) for x in pair]
      else:
       if step%10==0:
        cur=per_family(p,dev)
        if step:ema[chosen]=.6*ema[chosen]+.4*(cur[chosen]-prev[chosen]);prev=cur
        if step==0:prev=cur
        if (visits==0).any():chosen=int(r.choice(np.flatnonzero(visits==0)))
        elif r.random()<.2:chosen=int(r.integers(3))
        else:chosen=int(np.argmax(np.maximum(ema,0)*(1-cur)+.03/np.sqrt(visits+1)))
        visits[chosen]+=1
       rows=fc[chosen].take(BATCH)
      assert len(rows)==BATCH;ind=[lookup[x['id']] for x in rows];loss=update(p,train[0][ind],train[1][ind]);examples+=BATCH;counts.update(x['family'] for x in rows);ids.update(x['id'] for x in rows)
      if (step+1)%10==0:emit('LAB_PROGRESS',step=step+1,steps=STEPS,loss=loss)
      if (step+1)%50==0:
       live(p,dev,idx,step+1,budget);checkpoints.append({'step':step+1,'development':evaluate(p,dev)[0],'presentations':dict(counts)})
     assert digest(base)==bh
     rec={'status':'complete','arm':name,'method_id':arm,'seed':seed,'budget_per_family':budget,'parameters':sum(x.size for x in p),'initial_hash':bh,'final_hash':digest(p),'budget':{'actual_examples':STEPS*BATCH,'unique_available':len(allrows),'unique_seen':len(ids),'per_family':dict(counts),'min_repetitions':min(ids.get(x['id'],0) for x in allrows),'max_repetitions':max(ids.values())},'train_ids':sorted(lookup),'seen_ids':sorted(ids),'development':checkpoints,'train':evaluate(p,train)[0]};report['runs'].append(rec);pending.append((rec,p,pairs,ids));report['actual_examples_completed']=examples;save(output,report);emit('LAB_SAVED')
  # Audit only after all decisions. Near panel includes original fact pool; separate seen/unseen facts.
  for rec,p,pairs,ids in pending:
   n,g,pr=evaluate(p,near);v,vg,vp=evaluate(p,novel);rev,rg,rp=evaluate(p,reverse);seen={(x['family'],x['fact']) for f in pairs for pair in f for x in pair if x['id'] in ids};mask=np.array([(x['family'],x['fact']) in seen for x in near[2]]);rec['audit']={'near':n,'novel':v,'reversed_context':rev,'counterfactual_both':{'exact':int((vg & rg.reshape(-1,2)[:,::-1].reshape(-1)).sum()),'total':len(vg)},'near_seen_facts':{'exact':int(g[mask].sum()),'total':int(mask.sum())},'near_unseen_facts':{'exact':int(g[~mask].sum()),'total':int((~mask).sum())},'near_rows':[dict(id=x['id'],expected=int(x['label']),actual=int(y)) for x,y in zip(near[2],pr)],'novel_rows':[dict(id=x['id'],expected=int(x['label']),actual=int(y)) for x,y in zip(novel[2],vp)],'reversed_rows':[dict(id=x['id'],expected=int(x['label']),actual=int(y)) for x,y in zip(reverse[2],rp)]};rec['final']={'groups':{**n,'Yeni kökler':v['Tümü'],'Yeni kök çiftleri':v['Çift birlikte doğru']}}
  summary={}
  for b in budgets:
   summary[str(b)]={}
   for arm in ARMS:
    rr=[x for x in report['runs'] if x['budget_per_family']==b and x['method_id']==arm]; summary[str(b)][arm]={k:sum(x['audit'][k]['Tümü']['exact'] for x in rr)/sum(x['audit'][k]['Tümü']['total'] for x in rr) for k in ('near','novel')};summary[str(b)][arm]['novel_pair']=sum(x['audit']['novel']['Çift birlikte doğru']['exact'] for x in rr)/sum(x['audit']['novel']['Çift birlikte doğru']['total'] for x in rr)
  report.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=examples,summary=summary,audit_questions={'near':near[2],'novel':novel[2],'reversed_context':reverse[2]});save(output,report);emit('LAB_SAVED');return report
 except Exception as ex:
  report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),seconds=time.monotonic()-start,actual_examples_completed=examples);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
