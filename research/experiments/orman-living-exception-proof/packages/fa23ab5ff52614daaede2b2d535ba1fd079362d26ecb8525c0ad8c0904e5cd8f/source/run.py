"""Exception interference diagnostics: independent synthetic worlds; NumPy only."""
import ladder as l
import argparse, itertools, time, traceback
import numpy as np
SEEDS=tuple(range(2101,2107))+tuple(range(3101,3107)); STEPS=14400; BATCH=l.BATCH
METHODS=('normal','robust','warm_robust'); RULES=l.RULES; COUNTS=(0,2,8,16)
LIMIT='Sentetik ve açık rol ipuçları olan dünya. İstisnalar rastgele hücrelere atanır; yeni rastgele istisnaların tahmini mümkün değildir. Genel kuralın etiketleri eğitimde kullanılmaz. Ek bellek yalnız eğitim hücrelerinin kimliğini hazır bilir (oracle tanı); doğal dil mekanizması değildir. Saklı panel eski 6 dünyada regresyon, yeni 6 dünyada yeni sentetik dünya; bağımsız doğal Türkçe kör sınavı değil. Tüm yöntemler eşit örnek sayısında; robust hedefleri farklı. Grow/Collect değişmez.'
def world(seed,rule,n):
 w=l.world(seed,rule,8); ex=list(w['ex']); r=np.random.default_rng([seed,231]); remain=np.setdiff1d(w['train'],ex); ex=np.array((ex+list(r.permutation(remain)))[:n],dtype=int);w['ex']=ex;w['y']=w['clean'].copy();w['y'][ex]^=1;return w

def gradient(p,b,method,i,steps):
 z,(x,pre,h,att)=l.forward(p,b,'learned');z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True);y=b['y'];pr=np.maximum(q[np.arange(len(y)),y],1e-30)
 active=method=='robust' or (method=='warm_robust' and i>steps//4)
 # generalized cross entropy dL/dlogit = CE gradient times p_correct**0.7
 weight=pr**.7 if active else np.ones_like(pr);loss=float(np.mean((1-pr**.7)/.7 if active else -np.log(pr)))
 q[np.arange(len(y)),y]-=1;q*=weight[:,None]/len(y);g=(q@p[2].T)*(pre>0);gr=[x.T@g,g.sum(0),h.T@q,q.sum(0)]
 gz=(g@p[0].T).reshape(-1,3,l.NVAL);ga=b['val']@gz.transpose(0,2,1);gs=att*(ga-(att*ga).sum(1,keepdims=True));gr.append(b['prev'].reshape(-1,4).T@gs.reshape(-1,3));return loss,gr

def update(p,b,method,st,i,steps):
 loss,gr=gradient(p,b,method,i,steps);m,v=st
 for a,g,mi,vi in zip(p,gr,m,v):
  mi*=.9;mi+=.1*g;vi*=.999;vi+=.001*g*g;a-=.003*(mi/(1-.9**i))/(np.sqrt(vi/(1-.999**i))+1e-8)
 if not np.isfinite(loss):raise RuntimeError('nonfinite')
 return loss

def residual(p,train):
 pred=l.forward(p,train,'learned')[0].argmax(1);table={}
 for i in np.unique(train['ids']):
  mask=train['ids']==i;ys=train['y'][mask];assert np.all(ys==ys[0]);guess=int(pred[mask].mean()>=.5)
  if guess!=int(ys[0]):table[int(i)]=int(ys[0])
 return table

def score(p,b,table=None):
 if len(b['ids'])==0:return None
 pred=l.forward(p,b,'learned')[0].argmax(1)
 if table:pred=np.array([table.get(int(i),int(v)) for i,v in zip(b['ids'],pred)])
 good=pred==b['y'];return {'accuracy':float(good.mean()),'group_all':float(np.mean([good[b['ids']==i].all() for i in np.unique(b['ids'])])),'n':len(good)}

def experiment(seed,rule,n,method,steps=STEPS,progress=lambda *a:None):
 w=world(seed,rule,n);p=l.init(seed,64,'learned');st=l.optstate(p);train=l.bank(w,w['train'],seed,101,12);seen=l.bank(w,np.setdiff1d(w['train'],w['ex']),seed,501,4);held=l.bank(w,w['held'],seed,502,8);ex=l.bank(w,w['ex'],seed,503,8);r=np.random.default_rng([seed,81]);hist=[];start=time.monotonic()
 for i in range(1,steps+1):
  # exact joint schedule from ladder (consume all draws, even unused phase draws)
  u=r.random(BATCH);r.random(BATCH);order=np.random.default_rng([seed,92]).permutation(8) if i==1 else order;stage=min(7,(i-1)*8//steps);r.choice(order[:stage] if stage else [order[stage]],size=BATCH);ix=(u*len(train['y'])).astype(int)
  loss=update(p,l.sub(train,ix),method,st,i,steps)
  if i in {max(1,steps//10),max(1,steps//2),steps}:hist.append({'step':i,'loss':loss,'seen':score(p,seen),'held':score(p,held),'exceptions':score(p,ex)})
  if i%max(1,steps//24)==0 or i==steps:progress(i,loss)
 table=residual(p,train);assert not set(table)&set(w['held'].tolist());return dict(seed=seed,rule=rule,exceptions_n=n,method=method,params=sum(x.size for x in p),examples=steps*BATCH,seconds=time.monotonic()-start,history=hist,seen=score(p,seen),held=score(p,held),exceptions=score(p,ex),residual={'entries':len(table),'exception_entries':len(set(table)&set(w['ex'].tolist())),'regular_entries':len(set(table)-set(w['ex'].tolist())),'seen':score(p,seen,table),'held':score(p,held,table),'exceptions':score(p,ex,table)},held_cells=w['held'].tolist(),exception_cells=w['ex'].tolist())

def run(output,seeds=SEEDS,steps=STEPS):
 tasks=list(itertools.product(RULES,COUNTS,METHODS,seeds));rep=dict(state='running',version='exception-proof-1',display_name='Anlamın İstisnaları',config={'seeds':list(seeds),'steps':steps,'planned_runs':len(tasks),'limitations':LIMIT},runs=[],actual_examples_completed=0,failed_runs=0);t=time.monotonic();l.save(output,rep)
 for i,(rule,n,method,seed) in enumerate(tasks,1):
  l.emit('LAB_RUN',index=i,total=len(tasks),arm=f'{rule} / {n} istisna / {method}',seed=seed)
  try:
   row=experiment(seed,rule,n,method,steps,lambda s,loss:l.emit('LAB_PROGRESS',step=s,steps=steps,loss=loss));row['status']='complete';row['final']={'groups':{k:{'exact':round(row[k]['accuracy']*row[k]['n']),'total':row[k]['n']} for k in ('seen','held','exceptions') if row[k] is not None}};rep['actual_examples_completed']+=row['examples']
  except Exception as e:row=dict(seed=seed,rule=rule,exceptions_n=n,method=method,status='failed',error=str(e),traceback=traceback.format_exc());rep['failed_runs']+=1
  rep['runs'].append(row);rep['completed_runs']=i;l.save(output,rep);l.emit('LAB_SAVED')
 summary={}
 for rule,n,method in itertools.product(RULES,COUNTS,METHODS):
  rs=[r for r in rep['runs'] if r['status']=='complete' and (r['rule'],r['exceptions_n'],r['method'])==(rule,n,method)]
  if not rs:continue
  s={'n':len(rs),'held_by_seed':[r['held']['accuracy'] for r in rs]}
  for k in ('seen','held','exceptions'):
   if rs[0][k] is not None:s[k]=float(np.mean([r[k]['accuracy'] for r in rs]));s['memory_'+k]=float(np.mean([r['residual'][k]['accuracy'] for r in rs]))
  for k in ('entries','exception_entries','regular_entries'):s['memory_'+k]=float(np.mean([r['residual'][k] for r in rs]))
  summary[f'{rule} / {n} istisna / {method}']=s
 rep.update(state='error' if rep['failed_runs'] else 'complete',seconds=time.monotonic()-t,summary=summary);l.save(output,rep);l.emit('LAB_ELI5',text='Genel kural ile istisna öğrenimi ayrı ölçüldü. Ek bellek yalnız görülen hücreleri düzeltir.');l.emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 if run(a.output)['failed_runs']:raise SystemExit(1)
