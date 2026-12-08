import itertools,collections,hashlib,json
# Main-clause overt subject, not inferred real-world actor. Target and candidates supplied.
N=[['ali','ece','deniz','mert','selin','cem'],['okan','irem','seda','barış']]
# Main predicates are fixed within groups; lexical variants are held out.
V=[['bardağı kırdı','kapıyı açtı','kutuyu taşıdı','kitabı aldı'],['lambayı kapattı','çantayı kaldırdı']]
T=[('az önce','odada uyurken','bahçede oynarken'),('dün sabah','mutfakta otururken','salonda beklerken'),('biraz önce','dışarıda yürürken','içeride dinlenirken'),('sabah erkenden','bahçede koşarken','odada çalışırken')]
D=[('öğleden sonra','bahçede yürürken','mutfakta beklerken'),('daha demin','salonda dinlenirken','odada oynarken')]
def row(s,target,names,y,g,f):
 return dict(text=s,target=target,start=s.rindex(target),end=s.rindex(target)+len(target),candidates=names,candidate_starts=[s.index(n+' ') for n in names],label=y,group=g,axis='structural',family=f)
def build_target():
 out={}
 for split,ns,vs,ts in [('train',N[0],V[0],T),('dev',N[1],V[1],D)]:
  rows=[]
  for a,b in itertools.permutations(ns,2):
   for v in vs:
    for i,(open_,closed,closed2) in enumerate(ts):
     g=f'{split}:{a}:{b}:{v}:{i}';target=v.split()[-1]
     # A/B switch timing and subordinate-clause roles without changing candidate positions.
     # C has two explicitly subordinate subjects, no overt matrix subject.
     for y,(l,r) in enumerate([(open_,closed),(closed,open_),(closed2,closed)]):
      s=f'{a} {l}, {b} {r} {v}.' if y==2 else (f'{a} {l} {b} {r} {v}.' if y==0 else f'{a} {l} {b} {r} {v}.')
      # Same punctuation across classes: no inserted comma solely for C.
      s=s.replace(',', '')
      rows.append(row(s,target,[a,b],y,g,'zarf-fiil'))
  out[split]=rows
 return out
def swap(r):
 y=r['label'];return dict(r,candidates=r['candidates'][::-1],candidate_starts=r['candidate_starts'][::-1],label=1-y if y<2 else 2)
def balanced(rows):
 # Both candidate orders for each text; not counted as distinct linguistic examples.
 return [dict(rr,group=r['group']+suffix) for r in rows for rr,suffix in [(r,':forward'),(swap(r),':reverse')]]
def validate(b):
 seen=set();result={}
 for k,rs in b.items():
  ss={r['text'] for r in rs};assert len(ss)==len(rs) and not ss&seen;seen|=ss
  gs=collections.defaultdict(list)
  for r in rs:
   gs[r['group']].append(r);assert r['text'][r['start']:r['end']]==r['target'];assert all(r['text'][p:p+len(c)]==c for c,p in zip(r['candidates'],r['candidate_starts']));assert swap(swap(r))==r
  assert all(len(g)==3 and {r['label'] for r in g}=={0,1,2} for g in gs.values())
  result[k]={'rows':len(rs),'groups':len(gs),'sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return result
