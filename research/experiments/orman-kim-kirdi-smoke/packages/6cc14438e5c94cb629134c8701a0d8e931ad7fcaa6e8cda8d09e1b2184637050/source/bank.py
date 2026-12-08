import hashlib,json,collections,itertools,re
NAMES=[["ali'nin","ece'nin","deniz'in","mert'in","selin'in","cem'in"],["ayşe'nin","kerem'in","elif'in","can'ın"],["zeynep'in","burak'ın","emre'nin","aslı'nın"]]
OBJECTS=[['kalemini','defterini','çantasını','telefonunu'],['montunu','bardağını'],['kitabını','anahtarını']]
# Each pair A/B exchanges identical two/three-word blocks, keeping names, target,
# punctuation and word indices fixed. C closes both genitives with complementary
# circumstances (time/cause + place). The grammatical task is overt genitive attachment.
# These are authored templates, NOT independently audited Turkish.
# (open temporal adjunct, closed genitive-dependent adjunct, second closed adjunct, ending)
T=[
 ('tam o dakikada','tam da yanında','kısa konuşması sırasında','gördüğüm {w} aldım'),
 ('daha geçen hafta','daha eski evinde','öğle tatili sırasında','gördüğüm {w} getirdim'),
 ('geçen pazartesi günü','geçen yılki ofisinde','sabah toplantısı sırasında','unuttuğum {w} buldum'),
 ('geçen pazar sabahı','geçen yılki evinde','uzun molası sırasında','gördüğüm {w} istiyorum'),
 ('bir dakika sonra','bir sözü üzerine','eski çalışma odasında','gördüğüm {w} aldım'),
 ('bir dakika geçmeden','bir çağrısı üzerine','eski çalışma odasında','bulduğum {w} getirdim'),
 ('bir saat sonrasında','bir önerisi üzerine','yeni çalışma odasında','bulduğum {w} aldım'),
 ('bir gün gecikmeyle','bir ricası üzerine','eski çalışma odasında','bulduğum {w} getirdim'),
 # Held-out recombinations of learned blocks and predicates.
 ('tam o dakikada','tam da yanında','sabah toplantısı sırasında','unuttuğum {w} buldum'),
 ('bir dakika sonra','bir sözü üzerine','yeni çalışma odasında','gördüğüm {w} getirdim'),
 ('daha geçen hafta','daha eski evinde','kısa konuşması sırasında','gördüğüm {w} istiyorum'),
 ('bir dakika geçmeden','bir çağrısı üzerine','yeni çalışma odasında','bulduğum {w} aldım'),
]
AXES=('lexicon','wording','joint');LABELS=('ilk kişi','ikinci kişi','açık tamlayan yok')
def build():
 b={k:[] for k in ('train','dev','test')}
 for split,ri,ti,axis in [('train',0,range(8),'train'),('dev',1,range(8),'lexicon'),('dev',0,range(8,10),'wording'),('dev',1,range(8,10),'joint'),('test',2,range(8),'lexicon'),('test',0,range(10,12),'wording'),('test',2,range(10,12),'joint')]:
  for aa,bb in itertools.combinations(NAMES[ri],2):
   for a,c in [(aa,bb),(bb,aa)]:
    for w in OBJECTS[ri]:
     for i in ti:
      op,cl,cl2,end=T[i];tail=end.format(w=w)
      # C: if cl is locative, first closed block is temporal, else causal + place.
      blocks=[(op,cl),(cl,op),(cl2,cl) if cl.endswith(('yanında','ilerisinde','yakınında','önünde','evinde','ofisinde')) else (cl,cl2)]
      for j,(l,r) in enumerate(blocks):
       s=f'{a} {l} {c} {r} {tail}.';b[split].append(dict(text=s,target=w,start=s.index(w),end=s.index(w)+len(w),candidates=[a,c],candidate_starts=[0,s.index(c)],label=j,group=f'{a}:{c}:{w}:{i}',axis=axis,family='location' if cl.endswith(('yanında','evinde','ofisinde')) else 'cause',template=i))
 return b

def validate(b):
 seen=set();meta={}
 for split,rows in b.items():
  texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts,(split,len(texts),len(rows));seen|=texts;g=collections.defaultdict(list)
  for r in rows:
   assert r['text'][r['start']:r['end']]==r['target'];assert all(r['text'][p:p+len(c)]==c for p,c in zip(r['candidate_starts'],r['candidates']));g[r['group']].append(r)
  for rs in g.values():
   assert len(rs)==3 and {r['label'] for r in rs}=={0,1,2};assert len({r['target'] for r in rs})==1;assert all(r['candidates']==rs[0]['candidates'] for r in rs)
   def layout(r):
    s=r['text'];return (len(s.split()),tuple(len(s[:p].split()) for p in r['candidate_starts']),len(s[:r['start']].split()),tuple((i, re.sub(r'[^.,?!]','',w)) for i,w in enumerate(s.split()) if re.search(r'[.,?!]',w)))
   assert len({layout(r) for r in rs})==1
   assert collections.Counter(rs[0]['text'].split())==collections.Counter(rs[1]['text'].split())
   def neighbors(r):return tuple(r['text'][p+len(c):].split()[0] for p,c in zip(r['candidate_starts'],r['candidates']))
   assert neighbors(rs[0])==neighbors(rs[1])
   assert (rs[0]['candidate_starts'],rs[0]['start'],len(rs[0]['text']))==(rs[1]['candidate_starts'],rs[1]['start'],len(rs[1]['text']))
   assert all(max(r['candidate_starts'])<r['start'] for r in rs)
  meta[split]={'rows':len(rows),'groups':len(g),'hash':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return meta
