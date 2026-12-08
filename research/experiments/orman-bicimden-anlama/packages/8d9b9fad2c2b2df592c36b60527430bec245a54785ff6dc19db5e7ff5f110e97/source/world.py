"""Synthetic language worlds. Only evaluator uses gold segmentation and hidden events."""
import itertools
import numpy as np
SCENARIOS=['clean','allomorph','sparse','noise','irregular','combined']
SIZES=(16,3,3)
COMBOS=list(itertools.product(range(3),repeat=2))
ALPHABET=list('abcdefghijklmnpqrstuvxyz')

def make(seed,scenario):
 r=np.random.default_rng(seed); layout=list(r.permutation(3)); alt=scenario in ('allomorph','combined'); irr=scenario in ('irregular','combined'); noisy=scenario in ('noise','combined'); sparse=scenario in ('sparse','combined')
 used=set()
 def unique(n):
  while True:
   w=''.join(r.choice(ALPHABET,n).tolist())
   if w not in used:used.add(w);return w
 roots=[unique(int(r.integers(4,7))) for _ in range(52)]
 # Random symbols and order vary by world; each state value has a separate marker.
 markers=[[[unique(2) for _ in range(2 if alt else 1)] for _ in range(3)] for _ in range(2)]
 partition=set(r.choice(ALPHABET,len(ALPHABET)//2,replace=False).tolist())
 forms={}; gold={}; exceptions=[]
 for i,root in enumerate(roots):
  for a,b in COMBOS:
   v=int(root[-1] in partition) if alt else 0
   chunks=[root,markers[0][a][v],markers[1][b][v]]; seg=tuple(chunks[k] for k in layout); word=''.join(seg)
   if irr and r.random()<.09:
    # Unproductive whole-word exception, not a regular morpheme rule.
    word=unique(len(word)+3);seg=(word,);exceptions.append((i,a,b))
   forms[i,a,b]=word;gold[word]=seg
 assert len(set(forms.values()))==len(forms)
 # Known objects: six support combinations, three held. New objects: two support, seven held.
 support=[];tests=[];groups={'known':[],'novel':[],'all':[],'regular':[],'exception':[]}
 for i in range(16):
  order=r.permutation(len(COMBOS)).tolist(); n=6 if i<12 else 2
  for j in order[:n]:support.append((i,*COMBOS[j]))
  for j in order[n:]:
   k=(i,*COMBOS[j]);idx=len(tests);tests.append(k);groups['known' if i<12 else 'novel'].append(idx);groups['all'].append(idx);groups['exception' if k in exceptions else 'regular'].append(idx)
 groups={k:v for k,v in groups.items() if v}
 # No test surfaces or novel-object words in the unlabeled corpus. No pair/group or operation IDs provided.
 corpus=[forms[k] for k in support if k[0]<12]+[forms[i,a,b] for i in range(16,52) for a,b in COMBOS]
 r.shuffle(corpus)
 def scene(k):
  t=tuple(k); candidates={t}
  while len(candidates)<4:
   d=list(t);n=int(r.choice([1,1,2,3]));
   for ax in r.choice(3,n,replace=False):d[ax]=int(r.choice([v for v in range(SIZES[ax]) if v!=d[ax]]))
   candidates.add(tuple(d))
  # Some observations omit the actual event; fixed noise mechanism never supplied to learner.
  if noisy and r.random()<.12:
   candidates.remove(t)
   while len(candidates)<4:
    d=tuple(int(r.integers(s)) for s in SIZES)
    if d!=t:candidates.add(d)
  cs=sorted(candidates);return [cs[j] for j in r.permutation(4)]
 # Training observation contains only the surface and candidate state set; true state is never passed in.
 base=[(forms[k],scene(k)) for k in support for _ in range(1 if sparse else 2)]
 # Same surfaces and same record budget in both additional-data arms, but information types differ.
 extra_keys=[support[j] for j in r.permutation(len(support))[:48]]
 extra=[(forms[k],scene(k)) for k in extra_keys];structured=[]
 for k in extra_keys:
  ax=int(r.integers(3));value=k[ax]
  if noisy and r.random()<.12:value=int(r.choice([v for v in range(SIZES[ax]) if v!=value]))
  structured.append((forms[k],ax,int(value)))
 perm=r.permutation(len(base));null=[(row[0],base[int(j)][1]) for row,j in zip(base,perm)]
 return dict(corpus=corpus,base=base,extra=extra,structured=structured,null=null,words=[forms[k] for k in tests],truth=[list(k) for k in tests],groups=groups,gold=gold,layout=[int(x) for x in layout],support_words=[forms[k] for k in support],exceptions=len(exceptions))
