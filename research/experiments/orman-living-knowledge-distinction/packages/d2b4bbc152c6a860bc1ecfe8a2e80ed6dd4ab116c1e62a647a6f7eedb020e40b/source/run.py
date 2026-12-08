"""Synthetic matched worlds: same claims, different independent evidence. No live Brain writes."""
import ladder as l
import numpy as np
import argparse, itertools, time, traceback, hashlib
SEEDS=tuple(range(4101,4113)); RULES=l.RULES; PATTERNS=('structured','random'); MODELS=('context','invariant'); STEPS=14400; BATCH=32; WIDTH=64
LIMIT='Sentetik, rol işaretleri görünür; bağlam işareti 11. İki olası dünya aynı gözlemlenen etiketleri paylaşır. Güvenilir kanıt sentetik oracle kaynaktan, gerçek kaynak doğrulaması değil. 80 eğitim, 16 karar, 32 audit üçlüsü; dört bağlam. Karar paneli eğitime girmez; audit seçimde kullanılmaz. Karar eşiği önceden sabit, kalibre edilmemiş. Rastgele gürültünün yeni hücrede tahmini beklenmez. Bağlam maskeli kol bağlamdan bağımsız kural için tanısal aday, doğruluğu garanti değil. Gerçek Türkçe, otonom Grow ve Brain kabulü kanıtlanmaz.'

def world(seed,rule,pattern):
 w=l.world(seed,rule);r=np.random.default_rng([seed,482]);held=w['held'];pool=w['train'];t=w['t']
 for _ in range(1000):
  verify=np.sort(r.choice(pool,16,replace=False));train=np.setdiff1d(pool,verify);tt=t[train]
  if all(len(np.unique(tt[:,[i,j]],axis=0))==n for i,j,n in ((0,1,32),(0,2,32),(1,2,16))):break
 else:raise RuntimeError('split')
 c=np.tile(np.arange(4),128);ids=np.repeat(np.arange(128),4);base=w['clean'][ids];chosen=int(r.integers(4));bs=r.choice(4,2,replace=False);structured=(c==chosen)&np.isin(t[ids,2],bs)
 flip=structured.copy()
 if pattern=='random':
  flip[:]=False
  for group in (train,verify,held):
   ix=np.flatnonzero(np.isin(ids,group));flip[r.choice(ix,int(structured[ix].sum()),replace=False)]=True
 observed=base^flip.astype(int)
 return dict(w=w,train=train,verify=verify,audit=held,base=base,observed=observed,flip=flip,context_value=chosen,condition_values=bs.tolist())

def bank(w,part,seed,repeat=4):
 # Generate independent token permutations, with one context cue-value pair per example.
 triples=np.repeat(w[part],4);cell=triples*4+np.tile(np.arange(4),len(w[part]));b=l.bank(w['w'],triples,seed,{'train':811,'verify':812,'audit':813}[part],repeat)
 x=b['x'].copy();ci=np.argmax(x==11,axis=1);cell=np.repeat(cell,repeat);x[np.arange(len(x)),ci+1]=cell%4
 val=l.EYE[x][...,:l.NVAL];prev=np.zeros((len(x),l.L,4),np.float32);prev[:,1:]=l.EYE[x[:,:-1]][...,8:12];mask=x!=12;blind=mask.copy();blind[np.arange(len(x)),ci]=False;blind[np.arange(len(x)),ci+1]=False
 return dict(ids=cell, val=val,prev=prev,mask=mask,blind=blind,y=w['observed'][cell])

def init(seed):
 r=np.random.default_rng([seed,483]);N=lambda sh,s:r.normal(0,s,sh).astype(np.float32)
 return [N((32,WIDTH),.25),np.zeros(WIDTH,np.float32),N((WIDTH,2),np.sqrt(2/WIDTH)),np.zeros(2,np.float32),N((4,4),.15)]

def forward(p,b,mode):
 mask=b['mask'] if mode=='context' else b['blind'];s=np.where(mask[...,None],b['prev']@p[4],-1e9);s-=s.max(1,keepdims=True);att=np.exp(s);att/=att.sum(1,keepdims=True);z=(att.transpose(0,2,1)@b['val']).reshape(-1,32);pre=z@p[0]+p[1];h=np.maximum(pre,0);return h@p[2]+p[3],(att,z,pre,h)

def gradient(p,b,mode):
 log,(att,z,pre,h)=forward(p,b,mode);log-=log.max(1,keepdims=True);q=np.exp(log);q/=q.sum(1,keepdims=True);y=b['y'];loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-30)).mean());q[np.arange(len(y)),y]-=1;q/=len(y);g=(q@p[2].T)*(pre>0);gz=(g@p[0].T).reshape(-1,4,8);ga=b['val']@gz.transpose(0,2,1);gs=att*(ga-(att*ga).sum(1,keepdims=True));return loss,[z.T@g,g.sum(0),h.T@q,q.sum(0),b['prev'].reshape(-1,4).T@gs.reshape(-1,4)]

def score(pred,b,w,truth):
 ids=b['ids'];y=w[truth][ids];good=pred==y;f=w['flip'][ids];return dict(accuracy=float(good.mean()),regular=float(good[~f].mean()) if (~f).any() else None,disputed=float(good[f].mean()) if f.any() else None,group_all=float(np.mean([good[ids==i].all() for i in np.unique(ids)])),n=len(ids))

def train(w,b,seed,mode,steps,progress):
 p=init(seed);m,v=l.optstate(p);r=np.random.default_rng([seed,484]);hist=[];start=time.monotonic()
 for i in range(1,steps+1):
  ix=r.integers(len(b['y']),size=BATCH);loss,gr=gradient(p,l.sub(b,ix),mode)
  if not np.isfinite(loss):raise RuntimeError('nonfinite')
  for a,g,mi,vi in zip(p,gr,m,v):
   mi*=.9;mi+=.1*g;vi*=.999;vi+=.001*g*g;a-=.003*(mi/(1-.9**i))/(np.sqrt(vi/(1-.999**i))+1e-8)
  if i%max(1,steps//24)==0 or i==steps:progress(i,loss)
  if i in {max(1,steps//10),max(1,steps//2),steps}:hist.append({'step':i,'loss':loss})
 return p,hist,time.monotonic()-start

def decide(preds,evidence):
 if evidence is None:return {'choice':'abstain','reason':'no evidence','scores':None}
 scores={k:float(np.mean(v==evidence)) for k,v in preds.items()};best=max(scores,key=scores.get);other=next(k for k in scores if k!=best)
 # Do not use audit scores or truth type to select.
 if scores[best]<.80 or scores[best]-scores[other]<.05:return {'choice':'abstain','reason':'insufficient accuracy or margin','scores':scores}
 return {'choice':best,'reason':'fixed threshold','scores':scores}

def pair_decisions(w,verify,audit,predv,preda,seed):
 # Predictions fixed before evaluating either possible truth. Evidence variants only change labels on separate verify panel.
 rows=[];ids=verify['ids'];r=np.random.default_rng([seed,485]);unique=np.unique(ids);perm=r.permutation(unique)
 for truth in ('observed','base'):
  real=w[truth][ids];shuffled=np.array([w[truth][perm[np.searchsorted(unique,i)]] for i in ids]);
  for source,e in [('trusted',real),('copied',w['observed'][ids]),('shuffled',shuffled),('missing',None)]:
   d=decide(predv,e);chosen=d['choice'];scores={k:score(v,audit,w,truth) for k,v in preda.items()};d.update(truth=truth,source=source,audit_candidates=scores,audit_selected=scores[chosen] if chosen!='abstain' else None);rows.append(d)
 return rows

def run(output,seeds=SEEDS,steps=STEPS):
 tasks=list(itertools.product(RULES,PATTERNS,seeds));total=len(tasks)*2;rep=dict(state='running',version='knowledge-distinction-1',display_name='Bilginin Ayrımı',config={'seeds':list(seeds),'steps':steps,'planned_runs':total,'decision_min_accuracy':.80,'decision_min_margin':.05,'limitations':LIMIT},runs=[],paired_decisions=[],actual_examples_completed=0,failed_runs=0);start=time.monotonic();l.save(output,rep);idx=0
 for rule,pattern,seed in tasks:
  w=world(seed,rule,pattern);banks={k:bank(w,k,seed,8 if k=='audit' else 4) for k in ('train','verify','audit')};assert not set(banks['train']['ids'])&set(banks['verify']['ids']) and not set(banks['train']['ids'])&set(banks['audit']['ids']) and not set(banks['verify']['ids'])&set(banks['audit']['ids']);pv={};pa={}
  for mode in MODELS:
   idx+=1;l.emit('LAB_RUN',index=idx,total=total,arm=f'{rule} / {pattern} / {mode}',seed=seed)
   try:
    p,hist,sec=train(w,banks['train'],seed,mode,steps,lambda i,loss:l.emit('LAB_PROGRESS',step=i,steps=steps,loss=loss));pred={k:forward(p,b,mode)[0].argmax(1) for k,b in banks.items()};pv[mode]=pred['verify'];pa[mode]=pred['audit'];row=dict(seed=seed,rule=rule,pattern=pattern,mode=mode,status='complete',params=sum(a.size for a in p),examples=steps*BATCH,seconds=sec,history=hist,train=score(pred['train'],banks['train'],w,'observed'),audit={truth:score(pred['audit'],banks['audit'],w,truth) for truth in ('observed','base')},split={k:w[k].tolist() for k in ('train','verify','audit')},observed_hash=hashlib.sha256(w['observed'].tobytes()).hexdigest());row['final']={'groups':{'observed':{'exact':round(row['audit']['observed']['accuracy']*row['audit']['observed']['n']),'total':row['audit']['observed']['n']},'base':{'exact':round(row['audit']['base']['accuracy']*row['audit']['base']['n']),'total':row['audit']['base']['n']}}};rep['actual_examples_completed']+=row['examples']
   except Exception as e:row=dict(seed=seed,rule=rule,pattern=pattern,mode=mode,status='failed',error=str(e),traceback=traceback.format_exc());rep['failed_runs']+=1
   rep['runs'].append(row);rep['completed_runs']=idx;l.save(output,rep);l.emit('LAB_SAVED')
  if len(pv)==2:
   rep['paired_decisions'].append(dict(seed=seed,rule=rule,pattern=pattern,decisions=pair_decisions(w,banks['verify'],banks['audit'],pv,pa,seed)));l.save(output,rep)
 summary={}
 for rule,pattern,mode in itertools.product(RULES,PATTERNS,MODELS):
  rs=[x for x in rep['runs'] if x['status']=='complete' and (x['rule'],x['pattern'],x['mode'])==(rule,pattern,mode)]
  if rs:summary[f'{rule} / {pattern} / {mode}']={'n':len(rs),'train':float(np.mean([x['train']['accuracy'] for x in rs])),'audit':{truth:{k:float(np.mean([x['audit'][truth][k] for x in rs if x['audit'][truth][k] is not None])) if any(x['audit'][truth][k] is not None for x in rs) else None for k in ('accuracy','regular','disputed','group_all')} for truth in ('observed','base')}}
 gate={}
 for pattern,truth,source in itertools.product(PATTERNS,('observed','base'),('trusted','copied','shuffled','missing')):
  ds=[d for x in rep['paired_decisions'] if x['pattern']==pattern for d in x['decisions'] if (d['truth'],d['source'])==(truth,source)];selected=[d for d in ds if d['audit_selected'] is not None];gate[f'{pattern} / {truth} / {source}']={'n':len(ds),'choices':{k:sum(d['choice']==k for d in ds) for k in (*MODELS,'abstain')},'selected_audit_accuracy':float(np.mean([d['audit_selected']['accuracy'] for d in selected])) if selected else None,'selected_disputed_accuracy':float(np.mean([d['audit_selected']['disputed'] for d in selected])) if selected else None,'audit_regret':float(np.mean([max(v['accuracy'] for v in d['audit_candidates'].values())-d['audit_selected']['accuracy'] for d in selected])) if selected else None}
 rep.update(state='error' if rep['failed_runs'] else 'complete',seconds=time.monotonic()-start,summary=summary,gate_summary=gate);l.save(output,rep);l.emit('LAB_ELI5',text='Aynı gözlemlerin iki farklı doğru dünyası karşılaştırıldı; bağımsız kanıt, kopya kanıt ve kanıtsız karar ayrı ölçüldü.');l.emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 if run(a.output)['failed_runs']:raise SystemExit(1)
