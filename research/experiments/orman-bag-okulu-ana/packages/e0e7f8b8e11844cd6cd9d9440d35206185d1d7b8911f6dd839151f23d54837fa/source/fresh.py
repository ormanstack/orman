"""New held-out templates; generated, not independently annotated. External examples separate."""
import itertools,collections,hashlib,json
N=['okan\'ın','irem\'in','seda\'nın','barış\'ın','naz\'ın','onur\'un']
W=['şapkasını','saatini','çantacığını','gözlüğünü']
# Each A/B swaps names in an identical structure. C has no overt target genitive.
# Candidate list is stable within each triplet, not sorted by text position.
F=[
 ('zarf-fiil',"{a} {w} {b} evinden çıkarken düşürdüm.","{a} evinden çıkarken {b} sesini duyunca {w} düşürdüm."),
 ('fiilimsi-öznesi',"{a}, {b} dün aradığı {w} buldum.","{a} dün aradığı, {b} çekmecesinde duran {w} buldum."),
 ('niteleyici',"{b} masasında {a} çok sevdiğim {w} gördüm.","{a} masasında {b} odasına götürdüğüm {w} gördüm."),
 ('devrik-yüklem',"{b} çantasında aradım dün {a} çok sevdiğim {w}.","{a} çantasında aradım dün {b} yanında gördüğüm {w}."),
 ('bağlaçlı-öbek',"{a}, {b} yanında otururken bulduğum {w} getirdim.","{a} ve {b} ortak masasında duran {w} getirdim."),
]
# Family 3 C uses an explicit target relative clause and two closed adjuncts.
# Replace one odd location combination with causal adjunct, and avoid redundant possessives.
F[2]=('niteleyici',"{b} masasında {a} çok sevdiğim {w} gördüm.","{a} isteği üzerine {b} masasında duran {w} aldım.")
# Use common objects rather than a diminutive with unusual pragmatic meaning.
W[2]='atkısını'
def row(s,w,names,y,g,f,axis):
 return dict(text=s,target=w,start=s.rindex(w),end=s.rindex(w)+len(w),candidates=names,candidate_starts=[s.index(n) for n in names],label=y,group=g,axis=axis,family=f,template=f)
def build_fresh():
 out=[]
 for a,b in itertools.permutations(N,2):
  for w in W:
   for f,ab,c in F:
    g=f'{a}:{b}:{w}:{f}';names=[a,b]
    for y,pattern,aa,bb in [(0,ab,a,b),(1,ab,b,a),(2,c,a,b)]:
     out.append(row(pattern.format(a=aa,b=bb,w=w),w,names,y,g,f,'structural'))
 # Ordered pairs duplicate A/B texts. Retain each unordered pair instead.
 return [r for r in out if r['candidates'][0]<r['candidates'][1]]
def external():
 a,b="ali'nin","ece'nin";w='kalemini';cases=[
 (2,"ali'nin, ece'nin kardeşinin dün masada unuttuğu kalemini aldım.",0),
 (3,"ali'nin evinden çıkarken ece'nin çantaya koyduğum kalemini düşürdüm.",1),
 (4,"ali'nin ve ece'nin ortak masasında duran kalemini aldım.",2),
 (6,"ali'nin masasında, ece'nin kırmızı kapaklı dolma kalemini buldum.",1),
 (7,"ali'nin çantasında aradım dün ece'nin çok sevdiğim kalemini.",1),
 (8,"ali'nin dün aradığı, ece'nin çekmecesinde duran kalemini buldum.",2),
 (9,"ali'nin sizin dün ece'nin odasında bulduğunuz kalemini getirdim.",0)]
 return [row(s,w,[a,b],y,f'external:{i}',f'external:{i}','external') for i,s,y in cases]
def validate_fresh(rows,old):
 texts={r['text'] for r in rows};assert len(texts)==len(rows) and not texts&{r['text'] for r in old}
 groups=collections.defaultdict(list)
 for r in rows:
  assert r['text'][r['start']:r['end']]==r['target'];assert all(r['text'][p:p+len(c)]==c for c,p in zip(r['candidates'],r['candidate_starts']));groups[r['group']].append(r)
 assert all(len(g)==3 and {r['label'] for r in g}=={0,1,2} for g in groups.values())
 return {'rows':len(rows),'groups':len(groups),'sha256':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}

def text_order(rows):
 out=[]
 for r in rows:
  ix=sorted(range(2),key=lambda i:r['candidate_starts'][i]);y=r['label'];out.append(dict(r,candidates=[r['candidates'][i] for i in ix],candidate_starts=[r['candidate_starts'][i] for i in ix],label=ix.index(y) if y<2 else 2))
 return out
