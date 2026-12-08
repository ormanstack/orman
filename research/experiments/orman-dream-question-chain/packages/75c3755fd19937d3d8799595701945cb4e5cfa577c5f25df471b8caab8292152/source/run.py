"""Dream question selection: synthetic finite hypotheses, no language model or live Brain."""
from functools import lru_cache
import argparse, collections, itertools, json, math, os, random, time
from pathlib import Path
SEEDS=tuple(range(5401,5407))+tuple(range(5501,5507)); STEPS=40; MAX_QUESTIONS=3; BUDGET=5; THRESHOLD=.95
SCENARIOS=('direct','indirect','cost_tradeoff','missing_answers','copies','unverified','unidentifiable','shared_error')
METHODS=('world_entropy','target_entropy','fixed_plan','adaptive_plan')
PENALTY=.01
WORLDS=tuple(itertools.product((0,1),repeat=3))
LIMIT='Sentetik sekiz hipotez, hazır soru havuzu, cevap-hipotez eşlemesi, maliyet, beyan edilmiş güven ve doğrulanmış köken. Soru üretimi, doğal Türkçe, gerçek kaynak kimliği veya gerçek kullanıcı güvenilirliği sınanmaz. Yanıt yokluğu bilgilendirici değil varsayılır. Ortak hata model varsayımını ihlal eder; eşik gerçek güven garantisi değildir. Gizli dünya yalnız yanıt üretimi ve puanlamada kullanılır. Aynı vaka yöntemler arasında eşleştirilir. Altı eski ve altı yeni seed; senaryo aileleri aynı, kör panel değildir. Planlama model varsayımlarıyla yapılır; ortak yanılgı çözümü değildir. Amaç beklenen hedef entropisi + 0.01 × maliyet; güven eşiği model içidir.'
def emit(k,**v): print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def entropy(p):return -sum(x*math.log2(x) for x in p if x>0)
def target(p):return sum(x for w,x in zip(WORLDS,p) if w[0])
def htarget(p):v=target(p);return entropy((v,1-v))
def question(qid,mask,root,cost=1,reliability=.98,availability=1.,verified=True):
 return dict(id=qid,mask=tuple(mask),root=root,cost=cost,r=reliability,a=availability,verified=verified)
def mask(f):return tuple(f(*w) for w in WORLDS)
X=mask(lambda x,y,z:x);Y=mask(lambda x,y,z:y);Z=mask(lambda x,y,z:z);XY=mask(lambda x,y,z:x^y)
def design(s):
 # Separate observable specifications and simulation-only failure overrides.
 q=[question('nuisance_y',Y,'y'),question('nuisance_z',Z,'z'),question('nuisance_y2',Y,'y2')];over={}
 if s=='direct':q += [question('direct',X,'x'),question('indirect',XY,'xy')]
 elif s=='indirect':q += [question('bridge',XY,'xy',2),question('direct_weak',X,'weak',1,.65)]
 elif s=='cost_tradeoff':q += [question('expensive',X,'expensive',5,.995),question('cheap_a',X,'a',1,.85),question('cheap_b',X,'b',1,.85),question('cheap_c',X,'c',1,.85)]
 elif s=='missing_answers':q += [question('rare_direct',X,'rare',2,.995,.2),question('often_direct',X,'often',2,.98,.85)]
 elif s=='copies':q += [question('copy_a',X,'shared',1,.90),question('copy_b',X,'shared',1,.90),question('copy_c',X,'shared',1,.90),question('independent',X,'ind',2,.90)]
 elif s=='unverified':q += [question('unknown_a',X,'unknown1',1,.999,verified=False),question('unknown_b',X,'unknown2',1,.999,verified=False),question('verified',X,'verified',2,.98)];over={'unknown1':0.,'unknown2':0.}
 elif s=='unidentifiable':q += [question('unknown',X,'unknown',1,.999,verified=False)]
 elif s=='shared_error':q += [question('wrong_a',X,'a',1,.98),question('wrong_b',X,'b',1,.98),question('independent',X,'ind',2,.98)];over={'a':0.,'b':0.}
 else:raise ValueError(s)
 return q,over

def posterior(p,q,answer):
 if answer is None:return p[:]
 v=[x*(q['r'] if expected==answer else 1-q['r']) for x,expected in zip(p,q['mask'])];n=sum(v);return [x/n for x in v]
def gain(p,q,objective):
 h=objective(p);v=0.
 for a in (0,1):
  pr=sum(x*(q['r'] if a==m else 1-q['r']) for x,m in zip(p,q['mask']));v+=pr*objective(posterior(p,q,a))
 return max(0.,q['a']*(h-v))
def answers(qs,over,truth,seed,case,s):
 rng=random.Random(f'answers:{seed}:{case}:{s}');draws={};out={}
 for q in qs:
  root=q['root'];spec=(q['mask'],q['r'],q['a'])
  if root not in draws:
   a=None if rng.random()>=q['a'] else q['mask'][truth]^int(rng.random()>=over.get(root,q['r']));draws[root]=(spec,a)
  assert draws[root][0]==spec,'copy must have same answer channel'
  out[q['id']]=draws[root][1]
 return out

def choose(qs,p,method,rng):
 if method=='random':return rng.choice(qs)
 obj=entropy if method=='world_entropy' else htarget
 def score(q):return gain(p,q,obj)/(q['cost'] if method=='target_per_cost' else 1)
 # Pure target gain can be zero for useful bridge questions; use world gain as tie-break, not stop.
 return max(qs,key=lambda q:(round(score(q),12),round(gain(p,q,entropy)/q['cost'],12),-q['cost'],q['id']))

def spec_key(qs):
 return tuple((q['id'],q['mask'],q['root'],q['cost'],q['r'],q['a'],q['verified']) for q in qs)
def from_key(k):return question(k[0],k[1],k[2],k[3],k[4],k[5],k[6])
def branches(p,q):
 if q['a']<1:yield 1-q['a'],tuple(p)
 for a in (0,1):
  prob=q['a']*sum(x*(q['r'] if a==m else 1-q['r']) for x,m in zip(p,q['mask']))
  if prob>0:yield prob,tuple(posterior(p,q,a))
def remaining(ks,k):return tuple(v for v in ks if v[2]!=k[2])
def certain(p):return max(target(p),1-target(p))>=THRESHOLD
@lru_cache(maxsize=100000)
def adapt(p,ks,budget,depth):
 best=(htarget(p),None)
 if depth==0 or certain(p):return best
 for k in ks:
  q=from_key(k)
  if not q['verified'] or q['cost']>budget:continue
  value=PENALTY*q['cost']+sum(pr*adapt(v,remaining(ks,k),budget-q['cost'],depth-1)[0] for pr,v in branches(p,q))
  if value<best[0]-1e-10:best=(value,k)
 return best
@lru_cache(maxsize=100000)
def fixed_value(p,plan):
 if not plan or certain(p):return htarget(p)
 q=from_key(plan[0]);return PENALTY*q['cost']+sum(pr*fixed_value(v,plan[1:]) for pr,v in branches(p,q))
@lru_cache(maxsize=256)
def fixed_plan(ks):
 p=(.125,)*8;best=(htarget(p),())
 for n in range(1,MAX_QUESTIONS+1):
  for plan in itertools.permutations(ks,n):
   if len({k[2] for k in plan})!=n or sum(k[3] for k in plan)>BUDGET or not all(k[6] for k in plan):continue
   value=fixed_value(p,plan)
   if value<best[0]-1e-10:best=(value,plan)
 return best[1]

def policy(qs,observations,method,seed,case,s):
 p=[1/len(WORLDS)]*len(WORLDS);roots=set();asked=set();queried_roots=set();spent=0;trace=[];rng=random.Random(f'policy:{seed}:{case}:{s}:{method}')
 plan=fixed_plan(spec_key(qs)) if method=='fixed_plan' else ()
 for i in range(MAX_QUESTIONS):
  if max(target(p),1-target(p))>=THRESHOLD and roots:break
  options=[q for q in qs if q['verified'] and q['id'] not in asked and q['root'] not in queried_roots and q['cost']<=BUDGET-spent]
  if not options:break
  if method=='fixed_plan':
   if i>=len(plan):break
   q=from_key(plan[i])
  elif method=='adaptive_plan':
   _,k=adapt(tuple(p),spec_key(options),BUDGET-spent,MAX_QUESTIONS-i)
   if k is None:break
   q=from_key(k)
  else:q=choose(options,p,method,rng)
  asked.add(q['id']);queried_roots.add(q['root']);spent+=q['cost'];a=observations[q['id']]
  before=target(p)
  if a is not None:p=posterior(p,q,a);roots.add(q['root'])
  trace.append(dict(question=q['id'],root=q['root'],answer=a,cost=q['cost'],before=before,after=target(p)))
 t=target(p);pred=int(t>=.5) if max(t,1-t)>=THRESHOLD and roots else None
 return dict(pred=pred,prob=t,questions=len(trace),cost=spent,trace=trace,roots=len(roots),target_entropy=htarget(p))
def episode(seed,case,s):
 qs,over=design(s);truth=random.Random(f'truth:{seed}:{case}:{s}').randrange(len(WORLDS));obs=answers(qs,over,truth,seed,case,s);rows={}
 for m in METHODS:
  v=policy(qs,obs,m,seed,case,s);v['truth']=WORLDS[truth][0];rows[m]=v
 return rows

def summarize(rows):
 out={}
 for m in METHODS:
  a=[r[m] for r in rows];n=len(a);correct=sum(r['pred']==r['truth'] for r in a);abstain=sum(r['pred'] is None for r in a);wrong=n-correct-abstain
  out[m]=dict(total=n,correct=correct,wrong=wrong,abstain=abstain,coverage=(correct+wrong)/n,wrong_rate=wrong/n,wrong_among_decisions=wrong/(correct+wrong) if correct+wrong else None,mean_questions=sum(r['questions'] for r in a)/n,mean_cost=sum(r['cost'] for r in a)/n,mean_target_entropy=sum(r['target_entropy'] for r in a)/n,brier=sum((r['prob']-r['truth'])**2 for r in a)/n,first_questions=dict(collections.Counter(r['trace'][0]['question'] if r['trace'] else 'none' for r in a)),missing_answers=sum(t['answer'] is None for r in a for t in r['trace']))
 return out

def run(output,seeds=SEEDS,steps=STEPS):
 start=time.monotonic();tasks=list(itertools.product(SCENARIOS,seeds));rep=dict(state='running',display_name='Merakın Zinciri',version='dream-question-chain-1',config=dict(seeds=list(seeds),scenarios=SCENARIOS,methods=METHODS,steps=steps,planned_runs=len(tasks),budget=BUDGET,max_questions=MAX_QUESTIONS,threshold=THRESHOLD,planning_cost_penalty=PENALTY,limitations=LIMIT),runs=[],failed_runs=0,actual_examples_completed=0);save(output,rep);by=collections.defaultdict(list)
 for idx,(s,seed) in enumerate(tasks,1):
  emit('LAB_RUN',index=idx,total=len(tasks),arm=s,seed=seed);t0=time.monotonic();rows=[]
  try:
   for case in range(steps):
    rows.append(episode(seed,case,s))
    if (case+1)%max(1,steps//5)==0 or case+1==steps:emit('LAB_PROGRESS',step=case+1,steps=steps,loss=None)
   by[s].extend(rows);v=summarize(rows);row=dict(seed=seed,scenario=s,status='complete',seconds=time.monotonic()-t0,examples=0,cases=steps,summary=v,trace_examples=rows[:2],final={'groups':{m:{'exact':a['correct'],'total':steps} for m,a in v.items()}})
  except Exception as e:row=dict(seed=seed,scenario=s,status='failed',error=repr(e));rep['failed_runs']+=1
  rep['runs'].append(row);rep['completed_runs']=idx;save(output,rep);emit('LAB_SAVED')
 allrows=[r for v in by.values() for r in v];rep.update(state='error' if rep['failed_runs'] else 'complete',seconds=time.monotonic()-start,summary={k:summarize(v) for k,v in by.items()},overall=summarize(allrows) if allrows else {},total_cases=len(allrows),total_decisions=len(allrows)*len(METHODS),training_examples=0);save(output,rep);emit('LAB_ELI5',text='Dream için tek adım, sabit zincir ve uyarlanan zincir karşılaştırıldı. Gerçek Brain ve Dream değişmedi.');emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 if run(a.output)['failed_runs']:raise SystemExit(1)
