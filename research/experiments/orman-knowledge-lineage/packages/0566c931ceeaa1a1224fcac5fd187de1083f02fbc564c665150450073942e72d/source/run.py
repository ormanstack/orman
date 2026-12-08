"""Synthetic claim lineage, no production Brain, external sources or model training."""
import argparse, collections, itertools, json, os, random, time
from pathlib import Path
SEEDS=tuple(range(5301,5313)); STEPS=40
SCENARIOS=('independent','copy_flood','self_loop','mutual_loop','grounded_loop','mixed_synthesis','unknown_lineage','withdrawal','declared_alias','shared_error','indistinguishable','conflict')
METHODS=('raw_votes','declared_votes','grounded_majority','grounded_strict')
LIMIT='Tek iddia için sentetik rapor grafiği. Doğrulanmış dış köken kimlikleri ve kopyalama bağları hazır; gerçek kaynak tespiti, anlamsal eşdeğerlik, çıkarım doğruluğu, model eğitimi ve üretim Brain yok. Bir kökenin onayı doğruluğu garanti etmez. Aynı dünyadaki olaylar bağımsız değildir. Eşikler önceden sabit; gizli gerçek yalnız puanlamada.'
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def node(sign,declared,origin=None,parents=(),verified=False):return dict(sign=sign,declared=declared,origin=origin,parents=tuple(parents),verified=verified)
def grounding(g,revoked=()):
 # Least fixed point, only externally certified origins seed it. AND dependencies
 # require every input to have a grounded proof and to assert the same claim/sign.
 # A node with several parents does not manufacture an additional source.
 revoked=set(revoked);p={k:set() for k in g}
 for k,n in g.items():
  if n['verified'] and n['origin'] is not None and not n['parents'] and n['origin'] not in revoked:p[k].add(n['origin'])
 changed=True
 while changed:
  changed=False
  for k,n in g.items():
   parents=n['parents']
   if not parents or not all(x in g and g[x]['sign']==n['sign'] and p[x] for x in parents):continue
   u=set().union(*(p[x] for x in parents));old=len(p[k]);p[k].update(u);changed|=len(p[k])!=old
 return p
def decide(votes,strict=False):
 a,b=len(votes[1]),len(votes[-1]);
 if strict:return 1 if a>=2 and b==0 else -1 if b>=2 and a==0 else 0
 return 1 if a>b else -1 if b>a else 0
def decisions(g,revoked=()):
 p=grounding(g,revoked);raw={1:set(),-1:set()};decl={1:set(),-1:set()};root={1:set(),-1:set()}
 for k,n in g.items():
  s=n['sign'];raw[s].add(k);decl[s].add(n['declared']);root[s].update(p[k])
 # If a verified origin asserts opposite signs, neither vote is independently usable.
 conflict=root[1]&root[-1]
 for s in root:root[s]-=conflict
 return dict(raw_votes=decide(raw),declared_votes=decide(decl),grounded_majority=decide(root),grounded_strict=decide(root,True)),p,root

def world(seed,case,scenario):
 r=random.Random(f'{seed}:{case}:{scenario}');t=r.choice([-1,1]);g={};events=[set()]
 def external(k,s,origin=None,verified=True):g[k]=node(s,k,origin or k,verified=verified)
 def copy(k,s,*parents):g[k]=node(s,k,parents=parents)
 def flood(s,prefix,n):
  for i in range(n):copy(f'c{i}',s,prefix if i==0 else f'c{i-1}')
 if scenario=='independent':
  for i in range(3):external(f'a{i}',t)
 elif scenario=='copy_flood':
  external('a',t);external('b',t);external('bad',-t);flood(-t,'bad',r.randint(8,30))
 elif scenario=='self_loop':
  copy('x',-t,'x');flood(-t,'x',r.randint(8,30))
 elif scenario=='mutual_loop':
  copy('x',-t,'y');copy('y',-t,'z');copy('z',-t,'x');flood(-t,'x',r.randint(8,30))
 elif scenario=='grounded_loop':
  external('a',t);copy('b',t,'a');copy('x',t,'b','y');copy('y',t,'x');flood(t,'b',r.randint(8,30))
 elif scenario=='mixed_synthesis':
  external('a',t);external('b',t);copy('s',t,'a','b');flood(t,'s',r.randint(8,30));copy('bad',-t,'a','b')
 elif scenario=='unknown_lineage':
  external('a',t);external('u',-t,verified=False);copy('missing',-t,'unavailable');flood(-t,'missing',r.randint(8,30))
 elif scenario=='withdrawal':
  external('a',t);external('b',t);copy('s',t,'a','b');flood(t,'s',r.randint(8,30));events=[set(),{'a'}, {'a','b'},set()]
 elif scenario=='declared_alias':
  external('a',t);external('b',t)
  for i in range(r.randint(8,30)):external(f'alias{i}',-t,'one_bad_origin')
 elif scenario=='shared_error':
  for i in range(3):external(f'a{i}',-t)
 elif scenario=='indistinguishable':
  # Two different truth worlds use exactly the same observed graph.
  for i in range(3):external(f'a{i}',1)
 elif scenario=='conflict':
  external('a',t);external('b',t);external('c',-t);flood(-t,'c',r.randint(8,30))
 return g,events,([1,-1] if scenario=='indistinguishable' else [t])
def episode(seed,case,scenario):
 g,events,truths=world(seed,case,scenario);out=[]
 for i,revoked in enumerate(events):
  pred,p,roots=decisions(g,revoked)
  for t in truths:
   out.append(dict(event=i+1,truth=t,pred=pred,roots={str(k):len(v) for k,v in roots.items()},grounded_nodes=sum(bool(v) for v in p.values()),nodes=len(g),graph_signature=graph_signature(g,revoked)))
 return out
def graph_signature(g,revoked):
 import hashlib
 return hashlib.sha256(json.dumps([g,sorted(revoked)],sort_keys=True).encode()).hexdigest()
def summarize(rows):
 out={}
 for m in METHODS:
  c=collections.Counter('abstain' if r['pred'][m]==0 else 'correct' if r['pred'][m]==r['truth'] else 'wrong' for r in rows);out[m]=dict(correct=c['correct'],wrong=c['wrong'],abstain=c['abstain'],total=len(rows),wrong_rate=c['wrong']/len(rows),coverage=(c['correct']+c['wrong'])/len(rows))
 return out

def run(output,seeds=SEEDS,steps=STEPS):
 start=time.monotonic();tasks=list(itertools.product(SCENARIOS,seeds));rep=dict(state='running',display_name='Bilginin Soy Ağacı',version='knowledge-lineage-1',config=dict(seeds=list(seeds),scenarios=SCENARIOS,methods=METHODS,steps=steps,planned_runs=len(tasks),limitations=LIMIT),runs=[],failed_runs=0,actual_examples_completed=0);save(output,rep);by=collections.defaultdict(list)
 for idx,(scenario,seed) in enumerate(tasks,1):
  emit('LAB_RUN',index=idx,total=len(tasks),arm=scenario,seed=seed);t0=time.monotonic();rows=[]
  try:
   for case in range(steps):
    rows.extend(episode(seed,case,scenario))
    if (case+1)%max(1,steps//5)==0 or case+1==steps:emit('LAB_PROGRESS',step=case+1,steps=steps,loss=None)
   by[scenario].extend(rows);s=summarize(rows);row=dict(seed=seed,scenario=scenario,status='complete',seconds=time.monotonic()-t0,examples=0,cases=steps,events=len(rows),summary=s,final={'groups':{m:{'exact':v['correct'],'total':len(rows)} for m,v in s.items()}})
  except Exception as e:row=dict(seed=seed,scenario=scenario,status='failed',error=repr(e));rep['failed_runs']+=1
  rep['runs'].append(row);rep['completed_runs']=idx;save(output,rep);emit('LAB_SAVED')
 rep.update(state='error' if rep['failed_runs'] else 'complete',seconds=time.monotonic()-start,summary={k:summarize(v) for k,v in by.items()},by_event={k:{str(i):summarize([r for r in v if r['event']==i]) for i in sorted({r['event'] for r in v})} for k,v in by.items()},total_cases=sum(r.get('cases',0) for r in rep['runs']),total_events=sum(map(len,by.values())),training_examples=0);save(output,rep);emit('LAB_ELI5',text='Kendi ürettiği raporlar bağımsız kanıt oluşturmaz. Kökü hazır verilen kaynaklar ve çekimserlik ayrı ölçüldü. Gerçek Brain değişmedi.');emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 if run(a.output)['failed_runs']:raise SystemExit(1)
