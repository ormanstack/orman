import hashlib,json,collections,itertools
# Task: direct overt grammatical possessor, NOT actual owner or coreference.
NAMES=[["ali'nin","ece'nin","deniz'in","mert'in","selin'in","cem'in"],["ayşe'nin","kerem'in","elif'in","can'ın"],["zeynep'in","burak'ın","emre'nin","aslı'nın"]]
OBJECTS=[['kalemini','defterini','çantasını','telefonunu'],['montunu','bardağını'],['kitabını','anahtarını']]
# Each triple uses the same two candidates in the same occurrence order, same target.
# In all three the target follows both names. Label 2 = no overt possessor.
# All target-adjacent words are identical within a triple; location nouns close the distractor.
# Avoid relative clauses with ambiguous genitive subjects by using first-person relative verbs.
T=[
 ('{a}, {b} odasındaki kırmızı {w} aldım.','{a} odasında, {b} kırmızı {w} aldım.','{a} odasında, {b} masasındaki kırmızı {w} aldım.'),
 ('{a}, {b} evinde gördüğüm eski {w} getirdim.','{a} evinde, {b} gördüğüm eski {w} getirdim.','{a} evinde, {b} odasında gördüğüm eski {w} getirdim.'),
 ('{a}, {b} masasındaki yeni {w} arıyorum.','{a} masasında, {b} yeni {w} arıyorum.','{a} masasında, {b} dolabındaki yeni {w} arıyorum.'),
 ('{a}, {b} ofisinde unuttuğum küçük {w} buldum.','{a} ofisinde, {b} unuttuğum küçük {w} buldum.','{a} ofisinde, {b} çekmecesinde unuttuğum küçük {w} buldum.'),
 ('{a}, {b} yanında gördüğüm mavi {w} istiyorum.','{a} yanında, {b} gördüğüm mavi {w} istiyorum.','{a} yanında, {b} masasında gördüğüm mavi {w} istiyorum.'),
 ('{a}, {b} dolabındaki büyük {w} sana verdim.','{a} dolabında, {b} büyük {w} sana verdim.','{a} dolabında, {b} çantasındaki büyük {w} sana verdim.'),
 ('{a}, {b} bahçesinde bulduğum sarı {w} bıraktım.','{a} bahçesinde, {b} bulduğum sarı {w} bıraktım.','{a} bahçesinde, {b} kapısında bulduğum sarı {w} bıraktım.'),
 ('{a}, {b} arabasındaki temiz {w} gördük.','{a} arabasında, {b} temiz {w} gördük.','{a} arabasında, {b} çantasındaki temiz {w} gördük.'),
 ('{a}, {b} evinin önünde bulduğum yeşil {w} aldım.','{a} evinin önünde, {b} bulduğum yeşil {w} aldım.','{a} evinin önünde, {b} kapısında bulduğum yeşil {w} aldım.'),
 ('{a}, {b} masasının üstündeki beyaz {w} getirdim.','{a} masasının üstünde, {b} beyaz {w} getirdim.','{a} masasının üstünde, {b} kutusundaki beyaz {w} getirdim.'),
]
# Extra families reverse location of target and challenge position-only rules.
# Label 2 is explicit-possessor absence, not a claim of equal semantic probabilities.
U=[
 ('{a} eski {w} {b} evinde gördüm.','{a} evinde {b} eski {w} gördüm.','{a} evinde eski {w} gördüm, {b} masasına bıraktım.'),
 ('{a} küçük {w} {b} odasında buldum.','{a} odasında {b} küçük {w} buldum.','{a} odasında küçük {w} buldum, {b} dolabına koydum.'),
 ('{a} mavi {w} {b} masasında unutmuşum.','{a} masasında {b} mavi {w} unutmuşum.','{a} masasında mavi {w} unutmuşum, {b} yanında fark ettim.'),
 ('{a} yeni {w} {b} ofisinde arıyorum.','{a} ofisinde {b} yeni {w} arıyorum.','{a} ofisinde yeni {w} arıyorum, {b} yanında değil.'),
 ('{a} büyük {w} {b} dolabında buldum.','{a} dolabında {b} büyük {w} buldum.','{a} dolabında büyük {w} buldum, {b} masasına koydum.'),
 ('{a} kırmızı {w} {b} yanında gördüm.','{a} yanında {b} kırmızı {w} gördüm.','{a} yanında kırmızı {w} gördüm, {b} odasına götürdüm.'),
 ('{a} sarı {w} {b} bahçesinde buldum.','{a} bahçesinde {b} sarı {w} buldum.','{a} bahçesinde sarı {w} buldum, {b} evine götürdüm.'),
 ('{a} temiz {w} {b} arabasında gördüm.','{a} arabasında {b} temiz {w} gördüm.','{a} arabasında temiz {w} gördüm, {b} çantasına koydum.'),
 ('{a} yeşil {w} {b} evinin önünde gördüm.','{a} evinin önünde {b} yeşil {w} gördüm.','{a} evinin önünde yeşil {w} gördüm, {b} odasına bıraktım.'),
 ('{a} beyaz {w} {b} masasının üstünde buldum.','{a} masasının üstünde {b} beyaz {w} buldum.','{a} masasının üstünde beyaz {w} buldum, {b} kutusuna koydum.'),
]
AXES=('lexicon','wording','joint');LABELS=('ilk kişi','ikinci kişi','açık tamlayan yok')
def build():
 b={k:[] for k in ('train','dev','test')}
 for split,ri,ti,axis in [('train',0,range(6),'train'),('dev',1,range(6),'lexicon'),('dev',0,range(6,8),'wording'),('dev',1,range(6,8),'joint'),('test',2,range(6),'lexicon'),('test',0,range(8,10),'wording'),('test',2,range(8,10),'joint')]:
  for a,c in itertools.combinations(NAMES[ri],2):
   for w in OBJECTS[ri]:
    for i in ti:
     for family,templates in [('same_target_side',T),('moving_target',U)]:
      for j,t in enumerate(templates[i]):
       s=t.format(a=a,b=c,w=w); b[split].append(dict(text=s,target=w,start=s.index(w),end=s.index(w)+len(w),candidates=[a,c],candidate_starts=[s.index(a),s.index(c)],label=j,group=f'{a}:{c}:{w}:{i}:{family}',axis=axis,family=family,template=i))
 return b
def validate(b):
 seen=set();meta={}
 for split,rows in b.items():
  texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts;seen|=texts;g=collections.defaultdict(list)
  for r in rows:
   assert r['text'][r['start']:r['end']]==r['target'];assert all(r['text'][p:p+len(c)]==c for p,c in zip(r['candidate_starts'],r['candidates']));g[r['group']].append(r)
  for rs in g.values():
   assert len(rs)==3 and {r['label'] for r in rs}=={0,1,2};assert len({r['target'] for r in rs})==1;assert all(r['candidates']==rs[0]['candidates'] for r in rs)
   assert len({r['text'][:r['start']].split()[-1] for r in rs})==1
   if rs[0]['family']=='same_target_side':assert all(max(r['candidate_starts'])<r['start'] for r in rs)
  meta[split]={'rows':len(rows),'groups':len(g),'hash':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return meta
