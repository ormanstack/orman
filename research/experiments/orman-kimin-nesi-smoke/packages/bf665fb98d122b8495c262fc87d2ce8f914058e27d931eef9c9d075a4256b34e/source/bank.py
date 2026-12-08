import hashlib,json,collections,itertools
# Only explicit grammatical possessors; not real-world property ownership.
NAMES=[['ali\'nin','ece\'nin','deniz\'in','mert\'in','selin\'in','cem\'in'],['ayşe\'nin','kerem\'in','elif\'in','can\'ın'],['zeynep\'in','burak\'ın','emre\'nin','aslı\'nın']]
OBJECTS=[['kalemini','defterini','çantasını','telefonunu'],['montunu','bardağını'],['kitabını','anahtarını']]
# Name order never changes within a pair, the explicit possessor changes.
T=[
 ('{a} {w} {b} yanında gördüm.','{a} yanında {b} {w} gördüm.'),
 ('{a} {b} odasında duran {w} aldım.','{a} odasında duran {b} {w} aldım.'),
 ('{a} {w} {b} evinde buldum.','{a} evinde {b} {w} buldum.'),
 ('{a} {b} masasında duran {w} getirdim.','{a} masasında duran {b} {w} getirdim.'),
 ('{a} {w} {b} ofisinde unutmuşum.','{a} ofisinde {b} {w} unutmuşum.'),
 ('{a} {b} dolabında duran {w} arıyorum.','{a} dolabında duran {b} {w} arıyorum.'),
 ('{a} {w} {b} evinin önünde gördük.','{a} evinin önünde {b} {w} gördük.'),
 ('{a} {b} bahçesinde duran {w} sana getirdim.','{a} bahçesinde duran {b} {w} sana getirdim.'),
 ('{a} {w} {b} arabasının içinde bulmuşlar.','{a} arabasının içinde {b} {w} bulmuşlar.'),
 ('{a} {b} masasının üstünde duran {w} bana gösterdiler.','{a} masasının üstünde duran {b} {w} bana gösterdiler.'),
]
AXES=('lexicon','wording','joint');LABELS=('ilk kişi','ikinci kişi')
def build():
 b={k:[] for k in ('train','dev','test')}
 for split,ri,ti,axis in [('train',0,range(6),'train'),('dev',1,range(6),'lexicon'),('dev',0,range(6,8),'wording'),('dev',1,range(6,8),'joint'),('test',2,range(6),'lexicon'),('test',0,range(8,10),'wording'),('test',2,range(8,10),'joint')]:
  for a,c in itertools.combinations(NAMES[ri],2):
   for w in OBJECTS[ri]:
    for i in ti:
     for j,t in enumerate(T[i]):
      s=t.format(a=a,b=c,w=w); b[split].append(dict(text=s,target=w,start=s.index(w),end=s.index(w)+len(w),candidates=[a,c],candidate_starts=[s.index(a),s.index(c)],label=j,group=f'{a}:{c}:{w}:{i}',axis=axis,family='intervening' if i%2 else 'separated',template=i))
 return b
def validate(b):
 seen=set();meta={}
 for split,rows in b.items():
  texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts;seen|=texts;g=collections.defaultdict(list)
  for r in rows:
   assert r['text'][r['start']:r['end']]==r['target'];assert all(r['text'][p:p+len(c)]==c for p,c in zip(r['candidate_starts'],r['candidates']));g[r['group']].append(r)
  for rs in g.values():
   assert len(rs)==2 and {r['label'] for r in rs}=={0,1};assert len({r['target'] for r in rs})==1;assert rs[0]['candidates']==rs[1]['candidates']
  meta[split]={'rows':len(rows),'groups':len(g),'hash':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return meta
