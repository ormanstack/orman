import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse, hashlib,json, time, traceback,re
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import legacy_run as old
import world as w
import probe
SEEDS=(11,23,37); BUDGETS=(16,192); STEPS=2500
ARMS=[('plain','Düz 1024',1024,32,'plain','plain'),('ordered','Sıralı 1024',1024,32,'ordered','ordered'),('matched','Eşli 1024',1024,32,'ordered','matched'),('hash4096','Sıralı 4096',4096,32,'ordered','ordered'),('hash16384','Sıralı 16384',16384,32,'ordered','ordered'),('equal4096','Eşit bütçe 4096',4096,8,'ordered','ordered'),('exact_plain','Tam sözlük düz',0,32,'plain','plain'),('exact_ordered','Tam sözlük sıralı',0,32,'ordered','ordered'),('position','Yalnız konum ekleri',1024,32,'position','ordered'),('adjacent','Yalnız komşuluk ekleri',1024,32,'adjacent','ordered')]
LIMIT='Eski eğitim verisi ve tekrar kullanılan paneller tanı/regresyon içindir, kör test değildir. Yeni kip karşı-probu 12 elle yazılmış olay, tek anlatım ailesi, her ilişkide aynı sonuç kipi (geniş/geçmiş alışkanlık); bütün kipler ve yönler çaprazlanmadı. Yeni veri eğitime katılmıyor. Tam sözlükte OOV özellik atılır; hash ile aynı OOV davranışı yok. Hash genişliği parametre sayısını da değiştirir; eşit bütçe kolu gizli genişliği değiştirir. Sabit tahmin permütasyonu yeniden eğitim null değeri değildir. Dış danışman ölçümleri ayrı kaynak notudur. Collect yok.'
CHECKS=(25,50,100,200,500,2500)
def tokens(s):return re.findall(r'\w+',s.replace('İ','i').replace('I','ı').lower())
def features(s,mode):
 ts=tokens(s);out=[]
 for z in ts:
  out.append(('w:'+z,1))
  for n in (1,2,3):
   out.extend(('g:'+z[j:j+n],.35) for j in range(len(z)-n+1))
 for i,z in enumerate(ts):
  if mode in ('ordered','position'):out.extend([(f'pos:{min(i,3)}:{z}',.6),(f'end:{min(len(ts)-1-i,3)}:{z}',.6)])
  if i and mode in ('ordered','adjacent'):out.extend([('pair:'+ts[i-1]+' '+z,.8),('suffixpair:'+ts[i-1][-3:]+' '+z[-3:],.35)])
 return out
class Encoder:
 def __init__(self,rows,dim,mode):
  self.mode=mode;self.vocab=None if dim else {s:i for i,s in enumerate(sorted({s for r in rows for s,v in features(r['context'],mode)}))};self.dim=dim or len(self.vocab);self.cache={}
 def vector(self,s):
  if s in self.cache:return self.cache[s]
  if self.dim==1024 and self.vocab is None and self.mode in ('plain','ordered'):x=old.feature(s,self.mode=='ordered')
  else:
   x=np.zeros(self.dim,'f')
   for f,v in features(s,self.mode):
    if self.vocab is not None:
     if f in self.vocab:x[self.vocab[f]]+=v
    else:
     b=hashlib.blake2b(f.encode(),digest_size=8).digest();x[int.from_bytes(b[:4],'little')%self.dim]+=(1 if b[4]&1 else -1)*v
   x=x/max(float(np.linalg.norm(x)),1.)*4
  self.cache[s]=x;return x
 def pack(self,rows):return np.stack([self.vector(r['context']) for r in rows]),np.array([r['label'] for r in rows]),rows

def metrics(pred,data):
 _,y,rows=data;g=pred==y;nt=y!=2;groups=defaultdict(list);styles=defaultdict(list)
 for i,r in enumerate(rows):groups[r['scene']].append(bool(g[i]));styles[f'{r["label"]}/{r["style"]}'].append(bool(g[i]))
 return {'all':float(g.mean()),'nt':float(g[nt].mean()),'condition':float(g[y==2].mean()),'nt_count':int(nt.sum()),'scene_all':float(np.mean([all(v) for v in groups.values()])),'by_style':{k:float(np.mean(v)) for k,v in styles.items()},'confusion':[[int(sum((y==i)&(pred==j))) for j in range(3)] for i in range(3)],'predictions':pred.tolist()}
def evaluate(p,data):return metrics(old.forward(p,data[0])[1].argmax(1),data)
def diag(p,x,y,arm):
 h,z=old.forward(p,x);z=z-z.max(1,keepdims=True);pr=np.exp(z);pr/=pr.sum(1,keepdims=True);ce=float(-np.log(np.maximum(pr[np.arange(len(y)),y],1e-20)).mean());pr[np.arange(len(y)),y]-=1;pr/=len(y)
 def norm(g):
  dh=(g@p[2].T)*(1-h*h);return float(np.sqrt(sum(np.sum(v.astype('d')**2) for v in (x.T@dh,dh.sum(0),h.T@g,g.sum(0)))))
 d={'ce':ce,'ce_grad_norm':norm(pr),'tanh_saturated':float((abs(h)>.99).mean()),'mean_tanh_derivative':float((1-h*h).mean())}
 if arm=='matched':
  loss,g=old.pair_penalty(z,arm);q=z.reshape(-1,3,2,3);active=np.concatenate([((q[:,a,:,a]-q[:,a,:,b])-(q[:,b,:,a]-q[:,b,:,b])<2).ravel() for a,b in ((0,1),(0,2),(1,2))]);d.update(margin_loss=loss,margin_active=float(active.mean()),margin_grad_norm=norm(g),margin_ce_ratio=norm(g)/max(d['ce_grad_norm'],1e-20))
 return d

def baseline(train,panels,seed):
 e=Encoder(train,0,'plain');x,y,_=e.pack(train);v=np.zeros((x.shape[1],3),'f');b=np.zeros(3,'f');oh=np.eye(3,dtype='f')[y]
 for _ in range(120):
  z=x@v+b;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);g=(p-oh)/len(y);v-=.3*(x.T@g+.001*v);b-=.3*g.sum(0)
 out={};rr=np.random.default_rng(seed)
 for k,rows in panels.items():
  a=e.pack(rows);z=a[0];pred=(z@v+b).argmax(1);nn=y[(z@x.T).argmax(1)];out[k]={'logistic':metrics(pred,a),'nearest':metrics(nn,a),'majority':metrics(np.full(len(z),np.bincount(y).argmax()),a)}
  # Fixed-prediction conditional null, shuffling labels inside scene, not refitting.
  ix=defaultdict(list)
  for i,r in enumerate(rows):ix[r['group']].append(i)
  scores=[];nt_scores=[]
  for _ in range(200):
   yp=a[1].copy()
   for inds in ix.values():yp[inds]=rr.permutation(yp[inds])
   scores.append(float((pred==yp).mean()));mask=yp!=2;nt_scores.append(float((pred[mask]==yp[mask]).mean()))
  out[k]['fixed_logistic_null']={'all_95':np.quantile(scores,[.025,.975]).tolist(),'nt_95':np.quantile(nt_scores,[.025,.975]).tolist()}
 return out

def run(output,seeds=SEEDS,budgets=BUDGETS,steps=STEPS,arms=ARMS):
 t=time.monotonic();total=len(seeds)*len(budgets)*len(arms);n=examples=0;report={'state':'running','display_name':'Anlamın Teşhisi','version':'living-meaning-diagnosis-1','config':dict(seeds=seeds,budgets=budgets,steps=steps,batch=old.BATCH,planned_runs=total,limitations=LIMIT),'runs':[],'baselines':[]};old.save(output,report)
 panels={k:v for k,v in w.panels().items() if k in ('far','reverse','minimal','legacy_far','robust_clean','robust_typo')};panels['matched_tense_probe']=probe.rows();report['audit_questions']=panels;report['analytic_reference']={'legacy_result_tense_oracle_expected_accuracy':2/3,'matched_tense_only_expected_accuracy':1/3,'note':'Analitik beklenti, metinden öğrenilmiş sınıflandırıcı değil; sınıflar dengeli. Neden/zaman alt kümesinde üç sınıflı tahminin şansı sabit yüzde 50 değildir.'};ref=json.loads(Path(__file__).with_name('reference.json').read_text());ref_ok=[]
 try:
  for seed in seeds:
   for budget in budgets:
    rows=w.rows('train','train',budget,seed);ss=old.schedule(seed,budget,len(rows),steps);report['baselines'].append({'seed':seed,'budget':budget,'panels':baseline(rows,panels,seed)})
    for key,name,dim,h,mode,arm in arms:
     n+=1;enc=Encoder(rows,dim,mode);train=enc.pack(rows);dev=enc.pack(w.rows('dev','train'));packs={k:enc.pack(v) for k,v in panels.items()};x,y,_=train
     if enc.dim==1024:p=old.initial(seed,h)
     else:
      r=old.rng(seed,h,91);p=[r.normal(0,.06,(enc.dim,h)).astype('f'),np.zeros(h,'f'),r.normal(0,.08,(h,3)).astype('f'),np.zeros(3,'f')]
     ih=old.digest(p);sh=hashlib.sha256(ss.tobytes()).hexdigest();old.emit('LAB_RUN',index=n,total=total,arm=name,seed=seed,budget=budget,width=h);curve=[];start=time.monotonic()
     for s,ind in enumerate(ss,1):
      if s in CHECKS or s==1 or s==steps: d=diag(p,x[ind],y[ind],arm)
      loss=old.update(p,x[ind],y[ind],arm);examples+=len(ind)
      if s in CHECKS or s==1 or s==steps:
       curve.append(dict(step=s,pre_update=d,train_accuracy=float((old.forward(p,x)[1].argmax(1)==y).mean()),panels={k:{a:v for a,v in evaluate(p,packs[k]).items() if a in ('all','nt','by_style')} for k in ('far','reverse','minimal','matched_tense_probe')}))
      if s%50==0 or s==steps:old.emit('LAB_PROGRESS',step=s,steps=steps,loss=loss)
     audit={k:evaluate(p,v) for k,v in packs.items()};rec=dict(seed=seed,budget=budget,arm=name,method_id=key,width=h,parameters=sum(v.size for v in p),dimension=enc.dim,initial_hash=ih,schedule_hash=sh,seconds=time.monotonic()-start,curve=curve,audit=audit)
     rid=f'{seed}/{budget}/{key}'
     if rid in ref and steps==STEPS:
      q=ref[rid];match=all(audit[k]['predictions']==q['predictions'][k] for k in ('far','reverse','minimal'));rec['r0_check']={'predictions_equal':match,'initial_equal':ih==q['initial_hash'],'schedule_equal':sh==q['schedule_hash']};ref_ok.append(all(rec['r0_check'].values()))
     rec['final']={'groups':{'Tümü':{'exact':int(round(audit['matched_tense_probe']['all']*len(panels['matched_tense_probe']))),'total':len(panels['matched_tense_probe'])},'Uzak neden/zaman':{'exact':int(round(audit['far']['nt']*audit['far']['nt_count'])),'total':audit['far']['nt_count']}}};report['runs'].append(rec);report['actual_examples_completed']=examples;old.save(output,report);old.emit('LAB_SAVED');old.emit('LAB_ELI5',text=f'{name}: uzak anlatım %{audit["far"]["nt"]*100:.1f} (neden/zaman), kip eşlenmiş sınav %{audit["matched_tense_probe"]["all"]*100:.1f}.')
   
  report['r0_valid']=all(ref_ok) if ref_ok else None;report['r0_checked']=len(ref_ok);report['summary']={key:{k:{metric:float(np.mean([r['audit'][k][metric] for r in report['runs'] if r['method_id']==key])) for metric in ('all','nt','condition')} for k in panels} for key,*_ in arms};report.update(state='complete',completed_runs=n,failed_runs=0,seconds=time.monotonic()-t);old.save(output,report);old.emit('LAB_SAVED');return report
 except Exception as ex:
  report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),actual_examples_completed=examples);old.save(output,report);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
