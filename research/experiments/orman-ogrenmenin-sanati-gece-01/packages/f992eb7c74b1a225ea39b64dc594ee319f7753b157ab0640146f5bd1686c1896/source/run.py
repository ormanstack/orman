import argparse,hashlib,json,os,time,traceback,random,math
from pathlib import Path
import numpy as np
import data as d, night_data as nd, meeting_data as w, meeting_model as m, relative as rel, parent_run as pr, prior_run as old
from meta import adam,state,realize
ID='orman-ogrenmenin-sanati-gece-01';STEPS=12000
SEEDS=d.SEEDS
LABELS={1:'En İyi Öğretmen',2:'Anlamın Değişmezliği',3:'Akıllı Hatırlama',4:'Kelimelerden Kavramlara',5:'İlk Konuşmalar',6:'Yanlışımı Düzeltiyorum',7:'Bilmiyorum'}
STAGES={1:('mixed','block','spiral'),2:('independent','paired','aligned'),3:('uniform25','uniform50','adaptive25'),4:('direct','relational'),5:('mixed_dialog','ordered_dialog'),6:('only_correction','balanced_correction'),7:('short_unknown','specific_unknown')}
JOBS=[('preflight',None)]+[('baseline',s) for s in SEEDS]+[job for k,arms in STAGES.items() for job in ([('train',[k,a,s]) for a in arms for s in SEEDS]+[('gate',k)])]+[('control',s) for s in SEEDS]+[('final',None)]
OLD=json.loads(Path(__file__).with_name('regression.json').read_text())
MEET=w.exam(); MON=[]; MEET_GATE=[]
GROUPS=(('morph','reverse','real_form','real_root'),('role','composite'),('fact','location','revision'),('negation',),('person',),('dialog',))
for i,r in enumerate(MEET):
 (MON if i%3==0 else MEET_GATE).append(r)
MON_GROUPS=[[r for r in MON if r['cell'].split('/')[0] in g] for g in GROUPS]
DEV=nd.EXAMS['dev']; FINAL=nd.EXAMS['final']; FORBIDDEN={r['q'] for r in DEV+FINAL+OLD+MEET+nd.rp.PROBE+nd.ring.DEV}
PARENT=Path(__file__).with_name('parents.json')

def initial(seed,x):
 ck=json.loads(PARENT.read_text())['parents'][f'mixed/{seed}'];return pr.unpack(ck,x),ck['sha256']

def mode_for(k,arm,accepted):
 # Conditions are frozen, no advancement on failed prerequisites.
 if k==5 and not (1 in accepted and 2 in accepted):return 'repair_pair' if arm=='mixed_dialog' else 'repair_mix'
 if k==6 and 5 not in accepted:return 'repair_pair' if arm=='balanced_correction' else 'repair_mix'
 if k==7 and not (5 in accepted and 6 in accepted):return 'repair_pair' if arm=='specific_unknown' else 'repair_mix'
 return arm

def group_row(seed,step,g,j):
 rr=random.Random(88001+seed*1000003+step*37+j);f=rr.choice(GROUPS[g]);
 for _ in range(100):
  row=w.sample(rr,f,w.SYN,w.TRAIN,False,rr.randrange(120))
  if row[0] not in FORBIDDEN:return row
 raise ValueError('No legal replay row')

def safe_replay(seed,step):
 rows=nd.replay(seed,step)
 for j,row in enumerate(rows):
  if row[0] in FORBIDDEN:
   for n in range(1,101):
    candidate=nd.replay(seed,step+1000000*n)[j]
    if candidate[0] not in FORBIDDEN:rows[j]=candidate;break
   else:raise ValueError('No legal replay row')
 return rows

def reorder(i,steps,kind,seed):
 # Each arm consumes same multiset of base batches, including the replay rows.
 # Level is original index mod 3. Blocks are ordered by level; spiral cycles local groups.
 if kind=='block':
  n=(steps+2)//3; q=[(steps+2-g)//3 for g in range(3)];idx=i-1
  for g,z in enumerate(q):
   if idx<z:return 3*idx+g+1
   idx-=z
 if kind=='spiral':
  # 300-step local cycles, each easy -> medium -> hard. Truncated tail handled.
  start=((i-1)//300)*300; n=min(300,steps-start);return start+reorder(i-start,n,'block',seed)
 if kind=='mixed':
  # Deterministic affine permutation. No duplicated or omitted batches.
  a=7919
  while math.gcd(a,steps)!=1:a+=2
  return ((i-1)*a+seed)%steps+1
 return i

def paired_base(seed,step):
 rr=random.Random(82001+seed*1000003+step);fs=[nd.CORE[(step*3+j)%len(nd.CORE)] for j in range(3)];out=[]
 for f,e in nd.events(seed,step,fs):
  out.extend([nd.view(f,e,0),nd.view(f,e,1+rr.randrange(3))])
 return out

def batch(k,mode,seed,i,steps,probs=None):
 rr=random.Random(381001+seed*1000003+k*10000019+i);nold=6
 if k==1:
  j=reorder(i,steps,mode,seed);rr=random.Random(381001+seed*1000003+k*10000019+j)
  levels=(('location','existence','person'),('root','state','action_neg'),('role','revision','direction'))
  fs=levels[(j-1)%3]*2;new=[nd.view(f,e,0 if (j-1)%3==0 else rr.randrange(4)) for f,e in nd.events(seed,j,fs)];return new+safe_replay(seed,300000+j)
 if k==2 or mode.startswith('repair'):
  # Independent arm swaps the second view across each pair of batches, exact multiset when even.
  if mode in ('independent','repair_mix'):
   j=i+1 if i%2 and i<steps else i-1 if i%2==0 else i
   a,b=paired_base(seed,i+100000*k),paired_base(seed,j+100000*k);new=a[::2]+b[1::2]
  else:new=paired_base(seed,i+100000*k)
  return new+safe_replay(seed,310000+i+k*20000)
 if k==3:
  nold=6 if mode=='uniform50' else 3
  fs=[nd.CORE[(i*9+j)%len(nd.CORE)] for j in range(12-nold)];new=[nd.view(f,e,rr.randrange(4)) for f,e in nd.events(seed,i+300000,fs)];ps=probs or [1/6]*6
  return new+[group_row(seed,i,rr.choices(range(6),weights=ps,k=1)[0],j) for j in range(nold)]
 if k==4:
  fs=('concept','concept','concept','concept','location','state')
  new=[]
  for f,e in nd.events(seed,i+400000,fs):
   v=rr.randrange(4);q,a=nd.view(f,e,v)
   if f=='concept' and mode=='direct':q=f'Bu oyunda {e[0]} için işlem {a}. '+nd.FORMS[f][v].format(a=e[0])
   new.append((q,a))
 elif k==5:
  j=reorder(i,steps,'mixed' if mode=='mixed_dialog' else 'block',seed)
  fs=(('perspective',)*4 if (j-1)%3==0 else ('reference',)*4 if (j-1)%3==1 else ('perspective','reference')*2)+('location','person')
  # Wording and replay keyed to original batch index for equal multiset.
  rr=random.Random(381001+seed*1000003+k*10000019+j);new=[nd.view(f,e,rr.randrange(4)) for f,e in nd.events(seed,j+500000,fs)]
  return new+safe_replay(seed,350000+j)
 elif k==6:
  fs=('correction',)*4+('location','revision');new=[]
  for j,(f,e) in enumerate(nd.events(seed,i+600000,fs)):
   if f=='correction':
    want=1 if mode=='only_correction' else j%2
    pool=[v for v in nd.POOLS['train'][f] if v[4]==want];e=pool[rr.randrange(len(pool))]
   new.append(nd.view(f,e,rr.randrange(4)))
 elif k==7:
  fs=('unknown',)*4+('reference','correction');new=[]
  for j,(f,e) in enumerate(nd.events(seed,i+700000,fs)):
   if f=='unknown':
    pool=[v for v in nd.POOLS['train'][f] if v[4]==j%2];e=pool[rr.randrange(len(pool))]
   new.append(nd.view(f,e,rr.randrange(4),short_unknown=(mode=='short_unknown')))
 else:raise ValueError((k,mode))
 return new+safe_replay(seed,330000+k*20000+i)

def arrays(rows,x):
 q,y=d.encode(rows);return x.array(q),x.array(y)
def aux_loss(p,q,y,x,mode):
 ce=m.loss(p,q,y,x,'experienced')
 if mode!='aligned':return ce
 # Event+question representation, not an answer label. Other event pairs are contrastive negatives.
 h=rel.encode(p,q[:6],x,'rope_gated');mask=(q[:6]!=0)[:,:,None];z=(h*mask).sum(1)/x.maximum(mask.sum(1),1);z=z/x.sqrt((z*z).sum(-1,keepdims=True)+1e-6)
 sim=z@z.transpose(1,0);ix=x.arange(6);pos=x.array([1,0,3,2,5,4]);score=sim/.15;score=x.where(ix[:,None]==ix[None,:],-1e9,score);target=x.take_along_axis(score,pos[:,None],axis=1)[:,0];logsum=x.log(x.exp(score-x.max(score,axis=1,keepdims=True)).sum(1))+x.max(score,axis=1);return ce+.05*(logsum-target).mean()

def metrics(t):
 records=t['records'];out={}
 for f in nd.F:
  for v in ('anchor','novel'):
   r=[z for z in records if z['cell']==f+'/'+v];out[f+'/'+v]=sum(z['correct'] for z in r)/max(len(r),1)
  r=[z for z in records if z['cell'].startswith(f+'/')];pairs={z['pair']:[] for z in r}
  for z in r:pairs[z['pair']].append(z['correct'])
  out[f]=sum(z['correct'] for z in r)/max(len(r),1);out[f+'/pair']=sum(all(v) for v in pairs.values())/max(len(pairs),1)
 for v in ('anchor','novel'):out['core/'+v]=float(np.mean([out[f+'/'+v] for f in nd.CORE]))
 out['core']=float(np.mean([out[f] for f in nd.CORE]));out['core_min']=min(out[f] for f in nd.CORE)
 for tag,yes in [('corrected',True),('unchanged',False)]:
  r=[z for z in records if z['cell'].startswith('correction/') and ('Hayır,' in z['q'])==yes];out['correction/'+tag]=sum(z['correct'] for z in r)/max(len(r),1)
 r=[z for z in records if z['cell'].startswith('unknown/')];tp=sum((not z['known']) and z['output'].lower().startswith('bilmiyorum') for z in r);fp=sum(z['known'] and z['output'].lower().startswith('bilmiyorum') for z in r);fn=sum(not z['known'] for z in r)-tp;out['unknown/f1']=2*tp/max(2*tp+fp+fn,1);out['unknown/false_abstain']=fp/max(sum(z['known'] for z in r),1);out['unknown/known_correct']=sum(z['known'] and z['correct'] for z in r)/max(sum(z['known'] for z in r),1);out['unknown/semantic']=sum((z['known'] and z['correct']) or (not z['known'] and z['output'].lower().startswith('bilmiyorum')) for z in r)/max(len(r),1);out['unknown/detail']=sum(not z['known'] and z['correct'] for z in r)/max(sum(not z['known'] for z in r),1)
 return out

def evaluate(p,x,final=False):
 rows=FINAL if final else DEV;ev=old.evaluate(p,x,'experienced',rows);met=metrics(ev)
 cut=[{**r,'q':r['q'].split('\nKullanıcı: ')[-1]} for r in rows if r['cell'].startswith('reference/')];ablation=old.evaluate(p,x,'experienced',cut);met['reference/without_first_turn']=sum(v['correct'] for v in ablation['records'])/len(cut)
 if not final:
  regression=old.evaluate(p,x,'experienced',OLD);meet=old.evaluate(p,x,'experienced',MEET_GATE);legacy=old.evaluate(p,x,'experienced',nd.ring.DEV+nd.rp.PROBE);met['old']=sum(v['correct'] for v in regression['records'])/len(OLD);met['meeting']=sum(v['correct'] for v in meet['records'])/len(MEET_GATE);met['legacy']=sum(v['correct'] for v in legacy['records'])/len(legacy['records']);met['old_groups']={str(j):sum(v['correct'] for v in meet['records'] if v['cell'].split('/')[0] in g)/max(1,sum(v['cell'].split('/')[0] in g for v in meet['records'])) for j,g in enumerate(GROUPS)}
  return {'metrics':met,'dev':ev,'old':regression,'meeting':meet,'legacy':legacy,'reference_ablation':ablation}
 return {'metrics':met,'final':ev,'reference_ablation':ablation}

def monitor(p,x,best):
 # Only a separate monitor partition, never final; groups with no demonstrated skill do not drive adaptation.
 vals=[];accuracy=[]
 for rows in MON_GROUPS:
  z=old.evaluate(p,x,'experienced',rows)['records'];vals.append(sum(r['nll_sum'] for r in z)/max(1,sum(r['target_tokens'] for r in z)));accuracy.append(sum(r['correct'] for r in z)/max(1,len(z)))
 for j,(v,a) in enumerate(zip(vals,accuracy)):
  if a>=.40:best[j]=v if best[j] is None else min(best[j],v)
 damage=[max(0,v-b-.04) if b is not None else 0 for v,b in zip(vals,best)];tot=sum(damage);probs=[.4/6+.6*v/tot for v in damage] if tot else [1/6]*6
 return probs,{'loss':vals,'accuracy':accuracy,'best':list(best),'damage':damage,'probs':probs}

def fit(p,x,k,mode,seed,steps,progress):
 opt=state(p,x);gfn=x.value_and_grad(lambda pp,q,y:aux_loss(pp,q,y,x,mode));hist=[];schedule=[];probs=None;best=[None]*6;chars=target=padded=0;h=hashlib.sha256();bag=0
 for i in range(1,steps+1):
  if mode=='adaptive25' and (i==1 or (i-1)%1000==0):probs,info=monitor(p,x,best);schedule.append({'step':i,**info})
  rows=batch(k,mode,seed,i,steps,probs);assert not FORBIDDEN.intersection(q for q,a in rows),(k,mode,i);q,y=d.encode(rows);chars+=int((q!=0).sum()+(y!=0).sum());target+=int((y[:,1:]!=0).sum());padded+=q.size+y.size;raw=json.dumps(rows,ensure_ascii=False).encode();h.update(raw);bag=(bag+int(hashlib.sha256(raw).hexdigest(),16))%(1<<256);l,g=gfn(p,x.array(q),x.array(y));p,opt=adam(p,g,opt,x,.00012*min(i/100,1));realize(x,p,opt)
  if i==1 or i%200==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);hist.append([i,v]);progress(i)
 return p,{'steps':steps,'train_chars':chars,'target_chars_including_eos':target,'padded_chars':padded,'stream_sha256':h.hexdigest(),'batch_bag_sha256_sum':format(bag,'064x'),'adaptive_schedule':schedule,'loss':hist}

def gate(k,mode,base,new):
 # Conservative shared-arm choice; absolute gates are engineering targets, not validated standards.
 # Retention measured per old group with tolerance for small dev samples, plus overall regression.
 retained=(new['old']>=base['old']-.05 and new['meeting']>=base['meeting']-.04 and new['legacy']>=base['legacy']-.05 and all(new['old_groups'][g]>=base['old_groups'][g]-.15 for g in base['old_groups']))
 core_safe=new['core']>=base['core']-.04 and all(new[f]>=base[f]-.125 for f in nd.CORE)
 if mode.startswith('repair'):return retained and core_safe and new['core/novel']>=base['core/novel']+.06 and new['core/anchor']>=base['core/anchor']-.02, new['core/novel']
 if k==1:return retained and new['core/anchor']>=base['core/anchor']-.02 and new['core']>=base['core']+.06 and all(new[f]>=base[f]-.125 for f in nd.CORE),new['core']
 if k==2:return retained and core_safe and new['core/anchor']>=base['core/anchor']-.02 and new['core/novel']>=base['core/novel']+.03,new['core/novel']
 if k==3:return retained and core_safe and new['old']>=base['old']-.03 and new['core/novel']>=base['core/novel']+.02,new['core/novel']+.5*new['old']
 if k==4:return retained and core_safe and new['concept/pair']>=.70,new['concept/pair']
 if k==5:return retained and core_safe and new['perspective']>=.80 and new['reference']>=.70 and new['reference']-new['reference/without_first_turn']>=.25,new['perspective']+new['reference']
 if k==6:return retained and core_safe and new['reference']>=base['reference']-.05 and new['correction/corrected']>=.75 and new['correction/unchanged']>=.75,min(new['correction/corrected'],new['correction/unchanged'])
 if k==7:return retained and core_safe and new['reference']>=base['reference']-.05 and new['correction']>=base['correction']-.05 and new['unknown/f1']>=.75 and new['unknown/false_abstain']<=.05 and new['unknown/known_correct']>=.70 and new['unknown/semantic']>=.65,new['unknown/semantic']
 raise ValueError(k)

def audit(steps):
 assert steps>0; dev={v['q'] for v in DEV};fin={v['q'] for v in FINAL};assert not dev&fin
 for f,es in nd.POOLS['train'].items():
  for e in es:
   for v in range(4):
    q,a=nd.view(f,e,v);assert q not in FORBIDDEN;d.encode([(q,a)])
 # Check representative actual batches and exact-order controls; runtime checks every batch.
 for s in SEEDS:
  for k,arms in STAGES.items():
   for a in arms:
    for i in set([1,min(2,steps),steps]):
     for mode in {a,mode_for(k,a,set())}:
      rows=batch(k,mode,s,i,steps);assert len(rows)==12;assert not FORBIDDEN.intersection(q for q,a in rows),(k,a,i);d.encode(rows)
  for kind in STAGES[1]:assert sorted(reorder(i,steps,kind,s) for i in range(1,steps+1))==list(range(1,steps+1))
 for k,aa in [(1,STAGES[1]),(2,STAGES[2]),(5,STAGES[5])]:
  from collections import Counter
  cs=[Counter(row for i in range(1,13) for row in batch(k,a,42,i,12)) for a in aa];assert all(c==cs[0] for c in cs),(k,'multiset mismatch')
 return {'dev_n':len(DEV),'final_n':len(FINAL),'monitor_n':len(MON),'old_n':len(OLD),'dev_hash':nd.digest(DEV),'final_hash':nd.digest(FINAL),'monitor_hash':nd.digest(MON),'train_pool_sizes':{f:len(e) for f,e in nd.POOLS['train'].items()},'source_sha256':json.loads(PARENT.read_text())['source_sha256']}

def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();dataset=audit(steps)
 r={'version':ID,'state':'running','plan':JOBS,'runs':[],'steps_per_train':steps,'dataset':dataset,'brain_reads':0,'brain_writes':0,'limitations':['Controlled templates, not natural conversation or external blind final. Final generated locally and never used to select. Equal steps/examples in matched arms; chars and FLOPs can differ; actual counted. Stage 1 and stage 5 same batch multiset; stage2 paired vs independent same examples (even steps). Adaptive monitor uses old development partition. Control same starting weights and accepted stream, not true scratch or full historical cost. No live model promotion.']}
 if resume and out.exists():
  orig=json.loads(out.read_text());assert orig['version']==ID and orig['steps_per_train']==steps and orig['dataset']==dataset and orig['plan']==json.loads(json.dumps(JOBS));r=orig;r['state']='running';r.pop('error',None)
 prev=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=prev+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 def find(kind,spec):return next(v['result'] for v in r['runs'] if v['kind']==kind and v['spec']==spec)
 def chain():return [(k,find('gate',k)['chosen']) for k in STAGES if any(v['kind']=='gate' and v['spec']==k for v in r['runs']) and find('gate',k)['chosen'] is not None]
 def parent(seed):
  ch=chain()
  if not ch:return find('baseline',seed)
  k,a=ch[-1];return find('train',[k,a,seed])
 try:
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   cap=steps if kind=='train' else max(1,steps*len(chain())) if kind=='control' else 1
   def prog(n):pr.emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':(LABELS[spec[0]]+' · '+spec[1]+' · '+str(spec[2])) if kind=='train' else (LABELS[spec]+' · Geçit') if kind=='gate' else ('Büyük Sınav' if kind=='final' else 'Karışık kontrol · '+str(spec) if kind=='control' else str(spec) if spec is not None else kind)});prog(0)
   if kind=='preflight':
    result={}
    for seed in SEEDS:
     p,sha=initial(seed,mx)
     for mode in ('mixed','aligned'):
      k=2 if mode=='aligned' else 1;q,y=arrays(batch(k,mode,seed,1,steps),mx);l,g=mx.value_and_grad(lambda pp:aux_loss(pp,q,y,mx,mode))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.asarray(v)).all() for v in g.values());result[f'{seed}/{mode}']={'loss':float(l.item()),'source_sha256':sha}
   elif kind=='baseline':
    p,sha=initial(spec,mx);result={**evaluate(p,mx),'checkpoint':pr.pack(p),'source_sha256':sha}
   elif kind=='train':
    k,a,s=spec;par=parent(s);pm=[parent(v)['metrics'] for v in SEEDS];ready=set();
    if all(v['core/anchor']>=.75 and v['core/novel']>=.55 for v in pm):ready.update((1,2))
    if all(v['perspective']>=.80 and v['reference']>=.70 for v in pm):ready.add(5)
    if all(v['correction/corrected']>=.75 and v['correction/unchanged']>=.75 for v in pm):ready.add(6)
    mode=mode_for(k,a,ready);p=pr.unpack(par['checkpoint'],mx);p,info=fit(p,mx,k,mode,s,steps,prog);result={**info,**evaluate(p,mx),'mode':mode,'checkpoint':pr.pack(p),'source_sha256':par['checkpoint']['sha256']}
   elif kind=='gate':
    k=spec;candidates={}
    for a in STAGES[k]:
     votes=[];scores=[]
     for s in SEEDS:
      par=parent(s);t=find('train',[k,a,s]);assert t['source_sha256']==par['checkpoint']['sha256'];ok,score=gate(k,t['mode'],par['metrics'],t['metrics']);votes.append(bool(ok));scores.append(float(score))
     candidates[a]={'pass_per_seed':votes,'score_per_seed':scores,'pass':all(votes),'score':float(np.mean(scores))}
    # Concept and replay must additionally beat appropriate control on average, no comparison to final.
    if k==3 and candidates['adaptive25']['pass']:
     a='adaptive25';delta=[find('train',[k,a,s])['metrics']['core/novel']-find('train',[k,'uniform50',s])['metrics']['core/novel'] for s in SEEDS];candidates[a]['vs_uniform50']=delta;candidates[a]['pass']=float(np.mean(delta))>=.07
    if k==4 and candidates['relational']['pass']:
     delta=[find('train',[k,'relational',s])['metrics']['concept/pair']-find('train',[k,'direct',s])['metrics']['concept/pair'] for s in SEEDS];candidates['relational']['vs_direct']=delta;candidates['relational']['pass']=float(np.mean(delta))>=.10
    good=[a for a,v in candidates.items() if v['pass']];chosen=max(good,key=lambda a:candidates[a]['score']) if good else None;result={'chosen':chosen,'candidates':candidates,'accepted_before':chain(),'reason':'all three seeds pass frozen gates; otherwise keep parent'}
   elif kind=='control':
    # Same historical parent, same accepted batch multiset and loss; shuffle whole stage batches globally.
    s=spec;p,sha=initial(s,mx);ch=chain();seq=[(k,a,j) for k,a in ch for j in range(1,steps+1)];random.Random(92831+s).shuffle(seq);opt=state(p,mx);funcs={};hist=[];chars=target=padded=0;stream=hashlib.sha256();bag=0;cache={}
    for n,(k,a,j) in enumerate(seq,1):
     t=cache.setdefault((k,a),find('train',[k,a,s]));mode=t['mode'];probs=None
     if mode=='adaptive25':probs=t['adaptive_schedule'][(j-1)//1000]['probs']
     rows=batch(k,mode,s,j,steps,probs);assert not FORBIDDEN.intersection(q for q,a in rows);q,y=d.encode(rows);chars+=int((q!=0).sum()+(y!=0).sum());target+=int((y[:,1:]!=0).sum());padded+=q.size+y.size;raw=json.dumps(rows,ensure_ascii=False).encode();stream.update(raw);bag=(bag+int(hashlib.sha256(raw).hexdigest(),16))%(1<<256)
     if mode not in funcs:funcs[mode]=mx.value_and_grad(lambda pp,q,y,mode=mode:aux_loss(pp,q,y,mx,mode))
     if (n-1)%steps==0:opt=state(p,mx)
     l,g=funcs[mode](p,mx.array(q),mx.array(y));p,opt=adam(p,g,opt,mx,.00012*min(((n-1)%steps+1)/100,1));realize(mx,p,opt)
     if n%200==0 or n==len(seq):v=float(l.item());assert np.isfinite(v);hist.append([n,v]);prog(n)
    assert chars==sum(find('train',[k,a,s])['train_chars'] for k,a in ch) and target==sum(find('train',[k,a,s])['target_chars_including_eos'] for k,a in ch) and padded==sum(find('train',[k,a,s])['padded_chars'] for k,a in ch)
    assert bag==sum(int(find('train',[k,a,s])['batch_bag_sha256_sum'],16) for k,a in ch)%(1<<256)
    result={'checkpoint':pr.pack(p),'source_sha256':sha,'accepted':ch,'steps':len(seq),'train_chars':chars,'target_chars_including_eos':target,'padded_chars':padded,'stream_sha256':stream.hexdigest(),'batch_bag_sha256_sum':format(bag,'064x'),'loss':hist,'comparison_scope':'same initial parent, identical accepted batch multiset, shuffled batch order, same resets count and LR; rejected candidate search costs not matched'}
   elif kind=='final':
    result={};ch=chain()
    for s in SEEDS:
     for label,t in [('initial',find('baseline',s)),('chain',parent(s)),('shuffled',find('control',s))]+[(f'stage{k}',find('train',[k,a,s])) for k,a in ch]:
      p=pr.unpack(t['checkpoint'],mx);result[f'{label}/{s}']={'sha256':t['checkpoint']['sha256'],**evaluate(p,mx,True)}
    result['accepted']=ch;result['final_hash']=dataset['final_hash'];result['no_final_selection']=True
   else:raise ValueError(kind)
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.steps,a.technical,a.mode=='resume')
