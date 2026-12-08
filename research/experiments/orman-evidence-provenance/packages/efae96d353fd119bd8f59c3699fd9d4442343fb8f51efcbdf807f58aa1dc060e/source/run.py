"""Synthetic provenance/qualification gate. No model, network or live Brain writes."""
import argparse, collections, itertools, json, os, random, time
from pathlib import Path
SEEDS=tuple(range(5101,5113)); STEPS=100
SCENARIOS=('independent','copy_flood','disguised_copy','unverified','conflict','shared_error','drift','missing')
METHODS=('raw_votes','declared_roots','verified_roots','qualified_roots')
LIMIT='Sentetik kaynak kimliği, köken doğrulaması ve geçmişte bilinen etiketler hazır varsayılır. Gerçek kaynak kimliği, sahtecilik tespiti veya bağımsızlık keşfi yapılmaz. Eşikler pilot ve sabit; aynı dünyadaki yöntemler eşleştirilmiş; 100 karar bağımsız kaynak dünyası anlamına gelmez. Gerçek Türkçe, Brain entegrasyonu, model eğitimi yok.'

def emit(k,**v): print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)

def evidence(seed,scenario,case,truth):
 # Same case RNG across truth worlds; copies always support the claim (=1).
 r=random.Random(f'{seed}:{scenario}:{case}'); rows=[]
 def source(root,vote,n=1,verified=True,disguise=False,prior=.95):
  # Qualification panel has known labels, separate from current claim. One result per root.
  correct=sum(r.random()<prior for _ in range(40))
  for j in range(n):
   rows.append(dict(vote=vote,declared=f'{root}-{j}' if disguise else root,verified=root if verified else None,prior_correct=correct if verified else None))
 def independent(n=5,p=.92,prior=.95):
  for j in range(n):source(f'i{j}',truth if r.random()<p else 1-truth,prior=prior)
 if scenario=='independent':independent()
 elif scenario=='copy_flood':
  independent();source('origin',1,30,prior=.5)
 elif scenario=='disguised_copy':
  independent(3);source('origin',1,30,disguise=True,prior=.5)
 elif scenario=='unverified':
  source('origin',1,30,verified=False,disguise=True,prior=.5)
 elif scenario=='conflict':
  for j,v in enumerate([0,0,1,1]):source(f'i{j}',v)
 elif scenario=='shared_error':
  # Distinct genuine roots but common erroneous upstream influence not observed by gate.
  for j in range(5):source(f'i{j}',1)
 elif scenario=='drift':
  independent(2); 
  for j in range(5):source(f'd{j}',1,prior=.98)
 elif scenario=='missing':pass
 else:raise ValueError(scenario)
 r.shuffle(rows);return rows

def decide(rows,method):
 if method not in METHODS:raise ValueError(method)
 buckets=collections.defaultdict(list)
 for i,row in enumerate(rows):
  if method=='raw_votes':key=i
  elif method=='declared_roots':key=row['declared']
  else:
   key=row['verified']
   if key is None:continue
  buckets[key].append(row)
 votes=[]; ambiguous=0
 for group in buckets.values():
  if method=='qualified_roots' and (min(x['prior_correct'] for x in group)<34):continue
  s={x['vote'] for x in group}
  if len(s)!=1:ambiguous+=1;continue
  votes.append(s.pop())
 n=len(votes);ones=sum(votes);decision=None
 if n>=3 and not ambiguous:
  if 5*ones>=4*n:decision=1
  elif 5*(n-ones)>=4*n:decision=0
 return dict(decision=decision,eligible=n,ambiguous=ambiguous)

def summary(rows):
 n=len(rows);out={}
 for method in METHODS:
  sub=[(x['truth'],x['decisions'][method]['decision']) for x in rows];accept=sum(d==1 for t,d in sub);reject=sum(d==0 for t,d in sub);wrong_accept=sum(t==0 and d==1 for t,d in sub);wrong_reject=sum(t==1 and d==0 for t,d in sub);false_n=sum(t==0 for t,d in sub);true_n=n-false_n;correct=sum(d==t for t,d in sub)
  out[method]=dict(n=n,accept=accept,reject=reject,abstain=n-accept-reject,correct=correct,wrong_accept=wrong_accept,wrong_reject=wrong_reject,false_claims=false_n,true_claims=true_n,false_claim_accept_rate=wrong_accept/false_n if false_n else None,true_claim_accept_rate=sum(t==1 and d==1 for t,d in sub)/true_n if true_n else None,decision_accuracy=correct/(accept+reject) if accept+reject else None,coverage=(accept+reject)/n)
 return out

def run(output,seeds=SEEDS,steps=STEPS):
 start=time.monotonic();tasks=list(itertools.product(SCENARIOS,seeds));rep=dict(state='running',display_name='Kanıtın Kökeni',version='evidence-provenance-1',config=dict(seeds=list(seeds),scenarios=SCENARIOS,methods=METHODS,steps=steps,planned_runs=len(tasks),minimum_roots=3,agreement=.8,qualification='34/40 prior correct',limitations=LIMIT),runs=[],failed_runs=0,actual_examples_completed=0);save(output,rep);allrows=collections.defaultdict(list)
 for idx,(scenario,seed) in enumerate(tasks,1):
  emit('LAB_RUN',index=idx,total=len(tasks),arm=scenario,seed=seed);rs=[];t0=time.monotonic()
  try:
   for case in range(steps):
    for truth in (0,1):
     ev=evidence(seed,scenario,case,truth);ds={m:decide(ev,m) for m in METHODS};rs.append(dict(case=case,truth=truth,decisions=ds))
    if (case+1)%max(1,steps//5)==0 or case+1==steps:emit('LAB_PROGRESS',step=case+1,steps=steps,loss=None)
   s=summary(rs);allrows[scenario].extend(rs);row=dict(seed=seed,scenario=scenario,status='complete',seconds=time.monotonic()-t0,examples=0,cases=len(rs),summary=s,final={'groups':{m:{'exact':v['correct'],'total':v['n']} for m,v in s.items()}})
  except Exception as e:row=dict(seed=seed,scenario=scenario,status='failed',error=repr(e));rep['failed_runs']+=1
  rep['runs'].append(row);rep['completed_runs']=idx;save(output,rep);emit('LAB_SAVED')
 rep.update(state='error' if rep['failed_runs'] else 'complete',seconds=time.monotonic()-start,summary={k:summary(v) for k,v in allrows.items()},total_cases=sum(map(len,allrows.values())),training_examples=0);save(output,rep);emit('LAB_ELI5',text='Aynı kökenin tekrarları, doğrulanmamış köken, ortak hata ve güven kayması ayrı ölçüldü. Gerçek kaynak doğrulaması yapılmadı.');emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 if run(a.output)['failed_runs']:raise SystemExit(1)
