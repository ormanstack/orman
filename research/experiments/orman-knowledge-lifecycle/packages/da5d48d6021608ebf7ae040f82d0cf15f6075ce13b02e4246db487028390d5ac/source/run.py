"""Synthetic Brain lifecycle: no model training, network or production Brain access."""
import argparse, collections, itertools, json, os, random, time
from pathlib import Path
SEEDS=tuple(range(5201,5213)); STEPS=30
SCENARIOS=('withdrawal','alternative','diamond','unknown_cause','restoration','false_alarm','version_change','shared_error')
METHODS=('direct_only','cascade_latch','support_aware')
LIMIT='Sentetik, başlangıçta geçerli destek grafiği ve doğrulanmış bildirimler hazır. Gerçek köken çıkarımı, güvenilirlik keşfi, anlamsal doğrulama, ağırlıklardan bilgi silme, disk çökmesi ve üretim Brain yok. Gizli gerçeklik yalnız sonradan puanlamada kullanılır. Bağımsızlık varsayımı grafiğe kodlanmıştır; aynı dünyadaki kararlar bağımsız örnekler değildir.'
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)

def evaluate(graph,roots):
 # Graph is topologically ordered; alternative support sets are OR, members AND.
 active=set(roots)
 for k,alternatives in graph.items():
  if any(all(x in active for x in a) for a in alternatives):active.add(k)
 return active

def truth_oracle(graph,roots):
 # Independent recursive evaluator for scoring only.
 from functools import lru_cache
 @lru_cache(None)
 def valid(k):
  if k not in graph:return k in roots
  return any(all(valid(x) for x in support) for support in graph[k])
 return set(roots)|{k for k in graph if valid(k)}

def descendants(graph,blocked):
 out=set(blocked)
 for k,alts in graph.items():
  if any(x in out for a in alts for x in a):out.add(k)
 return out

def world(seed,case,scenario):
 r=random.Random(f'{seed}:{case}:{scenario}');roots={'a','b','c','d','new'};g={}
 # Fixed motifs plus random branches; all generated from older nodes only.
 g['ab']=[('a','b')];g['ac']=[('a','c')];g['diamond']=[('ab','ac')];g['alt']=[('a',),('b',)];g['deep']=[('diamond',),('alt','d')];g['old_version']=[('a',)];g['new_version']=[('new',)]
 for i in range(24):
  pool=sorted((roots-{'new'})|set(g));pool=[x for x in pool if x!='new_version'];g[f'n{i}']=[tuple(r.sample(pool,r.randint(1,3))) for _ in range(1+(r.random()<.35))]
 if scenario=='alternative':g['ab']=[('a','b'),('c','d')];g['ac']=[('a',),('d',)]
 initial=roots-{'new'}
 # (observed root withdrawals, observed certifications, hidden validity changes)
 events={
 'withdrawal':[( {'a'},set(),{'a':False})],
 'alternative':[( {'a'},set(),{'a':False})],
 'diamond':[( {'a','b'},set(),{'a':False,'b':False})],
 'unknown_cause':[( {'a','b','c'},set(),{'a':False}), (set(),{'b','c'}, {})],
 'restoration':[( {'a'},set(),{'a':False}), (set(),{'a'},{'a':True})],
 'false_alarm':[( {'a'},set(),{}),(set(),{'a'}, {})],
 'version_change':[( {'a'}, {'new'},{'a':False,'new':True})],
 'shared_error':[(set(),set(),{'a':False,'b':False}),({'a','b'},set(),{})]
 }[scenario]
 return g,initial,events

def episode(seed,case,scenario):
 g,initial,events=world(seed,case,scenario);truth=set(initial);known=set(initial);baseline=evaluate(g,initial);latched=set();out=[]
 for i,(withdraw,certify,truth_changes) in enumerate(events):
  known.difference_update(withdraw);known.update(certify);latched.update(descendants(g,withdraw))
  for k,v in truth_changes.items():
   if v:truth.add(k)
   else:truth.discard(k)
  pred={'direct_only': (baseline-set(initial))|known, 'cascade_latch':evaluate(g,known)-latched, 'support_aware':evaluate(g,known)}
  correct=truth_oracle(g,truth);universe=set(g)|initial|{'new'}
  out.append(dict(event=i+1,metrics={m:dict(invalid_active=len(p-correct),valid_inactive=len(correct-p),valid_active=len(p&correct),valid_total=len(correct),invalid_total=len(universe-correct),active=len(p),exact=int(p==correct)) for m,p in pred.items()}))
 return out

def summarize(rows):
 out={}
 for m in METHODS:
  vals=[r['metrics'][m] for r in rows];s={k:sum(v[k] for v in vals) for k in vals[0]};s.update(events=len(vals),invalid_active_rate=s['invalid_active']/s['invalid_total'] if s['invalid_total'] else None,valid_inactive_rate=s['valid_inactive']/s['valid_total'] if s['valid_total'] else None);out[m]=s
 return out

def run(output,seeds=SEEDS,steps=STEPS):
 start=time.monotonic();tasks=list(itertools.product(SCENARIOS,seeds));rep=dict(state='running',display_name='Bilginin Ömrü',version='knowledge-lifecycle-1',config=dict(seeds=list(seeds),scenarios=SCENARIOS,methods=METHODS,steps=steps,planned_runs=len(tasks),limitations=LIMIT),runs=[],failed_runs=0,actual_examples_completed=0);save(output,rep);by=collections.defaultdict(list)
 for idx,(scenario,seed) in enumerate(tasks,1):
  emit('LAB_RUN',index=idx,total=len(tasks),arm=scenario,seed=seed);t0=time.monotonic();rows=[]
  try:
   for case in range(steps):
    rows.extend(episode(seed,case,scenario))
    if (case+1)%max(1,steps//5)==0 or case+1==steps:emit('LAB_PROGRESS',step=case+1,steps=steps,loss=None)
   by[scenario].extend(rows);s=summarize(rows);row=dict(seed=seed,scenario=scenario,status='complete',seconds=time.monotonic()-t0,examples=0,cases=steps,events=len(rows),summary=s,final={'groups':{m:{'exact':v['exact'],'total':len(rows)} for m,v in s.items()}})
  except Exception as e:row=dict(seed=seed,scenario=scenario,status='failed',error=repr(e));rep['failed_runs']+=1
  rep['runs'].append(row);rep['completed_runs']=idx;save(output,rep);emit('LAB_SAVED')
 rep.update(state='error' if rep['failed_runs'] else 'complete',seconds=time.monotonic()-start,summary={k:summarize(v) for k,v in by.items()},by_event={k:{str(i):summarize([r for r in v if r['event']==i]) for i in sorted({r['event'] for r in v})} for k,v in by.items()},total_cases=sum(r.get('cases',0) for r in rep['runs']),total_events=sum(map(len,by.values())),training_examples=0);save(output,rep);emit('LAB_ELI5',text='Bilgi geri çekme, alternatif destek, yeniden onay ve görünmeyen ortak hata ayrı ölçüldü. Gerçek Brain veya model ağırlıkları değişmedi.');emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 if run(a.output)['failed_runs']:raise SystemExit(1)
