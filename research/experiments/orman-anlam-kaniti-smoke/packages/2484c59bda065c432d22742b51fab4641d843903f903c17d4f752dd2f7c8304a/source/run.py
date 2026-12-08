"""Orman: controlled diagnostic benchmark, no neural training or data migration."""
import argparse, collections, hashlib, json, math, os, random, re, time, unicodedata
from pathlib import Path

WORLDS=[('role','Kim yaptı?'),('time','Olay sırası'),('scope','Olumsuzluk kapsamı'),('plural','Yeni kökte çoğul')]
METHODS=['Rastgele karar','Kelime torbası','Ham karakter','Konumlu karakter','Hazır kural kontrolü']
SEEDS=list(range(26001,26007)); N=32; STEPS=4; TOTAL=len(METHODS)*len(SEEDS)
PEOPLE=['Aras','Eren','Mert','Okan','Deniz','Cem','Berk','Umut','Selim','Onur','Kerem','Kaan','Baran','Erkin','Orhan','Taylan','Yaman','Hakan','Sinan','Ömer','Yusuf','Tolga','Sarp','Miran']
THINGS=['kalem','defter','kitap','bardak','tabak','çanta','kutu','telefon','anahtar','makas','kaşık','fırça','çatal','saat','şişe','balon','boncuk','bilezik','yastık','perde','ceket','şapka','çorap','havlu']
# Scope uses invariant quoted labels rather than an unvalidated Turkish inflection generator.
DEV_PLACES=['raf','masa','sepet','çekmece']; SUPPORT_PLACES=['dolap','kutu','çanta','tezgâh']
VOWELS='aeıioöuü'; BACK='aıou'
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans({'I':'ı','İ':'i'})).lower().split())
def lastv(s):return next(x for x in reversed(norm(s)) if x in VOWELS)
def acc(s):return ('y' if norm(s)[-1] in VOWELS else '')+dict(a='ı',ı='ı',e='i',i='i',o='u',u='u',ö='ü',ü='ü')[lastv(s)]
def plural(s):return 'lar' if lastv(s) in BACK else 'ler'
def make_pairs(world,split,seed,n=N):
 rng=random.Random(seed+{'role':11,'time':23,'scope':37,'plural':41}[world]+(0 if split=='support' else 100000));start=0 if split=='support' else 12
 names=PEOPLE[start:start+12];things=THINGS[start:start+12];places=SUPPORT_PLACES if split=='support' else DEV_PLACES
 out=[]; seen=set()
 while len(out)<n:
  if world=='role':
   a,b=rng.sample(names,2); verb=rng.choice(['aradı','uyardı','gördü','bekledi']); style=rng.randrange(2)
   yes=f"{a} {b}'{acc(b)} {verb}." if style==0 else f"{b}'{acc(b)} {a} {verb}."
   no=f"{b} {a}'{acc(a)} {verb}." if style==0 else f"{a}'{acc(a)} {b} {verb}."
   q=f' Eylemi yapanın {a} olduğu doğru mu?'; yes+=q;no+=q
  elif world=='time':
   a=rng.choice(things);b,c=rng.sample(places,2)
   # Both statements are explicit completed placements. Last placement determines location.
   first=f'Kayıt: {a} için yer {b} oldu.';second=f'Kayıt: {a} için yer {c} oldu.'
   q=f' Son kayda göre {a} için yer {c} olarak mı görünüyor?'; yes=first+' '+second+q;no=second+' '+first+q
  elif world=='scope':
   a,b=rng.sample(things,2); style=rng.randrange(2);q=f' Son durumda "{a}" açık mı?'
   first=f'"{a}" adlı düğmeyi aç.';second=f'"{b}" adlı düğmeyi açma.'; third=f'"{a}" adlı düğmeyi açma.';fourth=f'"{b}" adlı düğmeyi aç.'
   prefix='İki düğme de başlangıçta kapalı. ';yes=prefix+(first+' '+second if style==0 else second+' '+first)+q;no=prefix+(third+' '+fourth if style==0 else fourth+' '+third)+q
  else:
   # Artificial roots with a disjoint initial consonant set. Regular harmony only; no loanword exceptions.
   # Last vowel is balanced via index; roots are sampled independently of suffix choice.
   v=VOWELS[len(out)%8]; initials='bcdgk' if split=='support' else 'fhlmn';a=rng.choice(initials)+rng.choice(VOWELS)+rng.choice('rştz')+v+rng.choice('knps')
   s=plural(a);other='ler' if s=='lar' else 'lar';yes=f'Kurmaca sözcük: {a}. Düzenli çoğulu {a+s}. Doğru mu?';no=f'Kurmaca sözcük: {a}. Düzenli çoğulu {a+other}. Doğru mu?'
  key=(norm(yes),norm(no))
  if key in seen or key[::-1] in seen:continue
  seen.add(key);rows=[{'text':yes,'truth':1},{'text':no,'truth':0}];rng.shuffle(rows);out.append(rows)
 return out

def oracle(world,text):
 # Deliberately guided parsing of this generator, not a Turkish language learner.
 if world=='role':
  body,q=text.split('. Eylemi yapanın '); target=q.split(' olduğu doğru mu?')[0];words=body.split()[:-1];actor=next(w for w in words if "'" not in w);return int(actor==target)
 if world=='time':
  body,q=text.split(' Son kayda göre ');places=re.findall(r'için yer (\S+) oldu\.',body);target=re.search(r'için yer (\S+) olarak mı görünüyor\?',q).group(1);return int(places[-1]==target)
 if world=='scope':
  target=re.search(r'Son durumda "([^"]+)" açık mı\?',text).group(1);action=re.search(r'"'+re.escape(target)+r'" adlı düğmeyi (aç|açma)\.',text).group(1);return int(action=='aç')
 root,form=re.fullmatch(r'Kurmaca sözcük: (\S+)\. Düzenli çoğulu (\S+)\. Doğru mu\?',text).groups();return int(form==root+plural(root))

def features(text,method):
 s=norm(text);w=re.findall(r'\w+',s)
 if method=='Kelime torbası':items=['w:'+x for x in w]
 elif method=='Ham karakter':
  s='^'+s+'$';items=['c:'+s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1)]
 else:
  items=['w:'+x for x in w]+[f'p:{i}:{x}' for i,x in enumerate(w)]
  for i,x in enumerate(w):
   x='^'+x+'$';items.extend(f'pc:{i}:{x[j:j+n]}' for n in (2,3,4,5) for j in range(len(x)-n+1))
 c=collections.Counter()
 for item in items:
  h=int.from_bytes(hashlib.blake2b(item.encode(),digest_size=8).digest(),'little');c[h%512]+=1 if h>>63==0 else -1
 c={k:v for k,v in c.items() if v};l=math.sqrt(sum(v*v for v in c.values()));return {k:v/l for k,v in c.items()} if l else {}

def cosine(x,y):return sum(v*y.get(k,0.0) for k,v in x.items())
def proto(rows,method):
 out=[]
 for label in (0,1):
  c=collections.Counter()
  for r in rows:
   if r['truth']==label:c.update(features(r['text'],method))
  l=math.sqrt(sum(v*v for v in c.values()));out.append({k:v/l for k,v in c.items()} if l else {})
 return out

def digest(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def evaluate(world,seed,method,n=N):
 sup=make_pairs(world,'support',seed,n);dev=make_pairs(world,'dev',seed,n);train=[r for p in sup for r in p];test=[r for p in dev for r in p]
 assert not {norm(r['text']) for r in train}&{norm(r['text']) for r in test}
 assert all(oracle(world,r['text'])==r['truth'] for r in train+test)
 assert all(sum(r['truth'] for r in p)==1 for p in sup+dev)
 rng=random.Random(seed+501);preds=[];groups=collections.defaultdict(collections.Counter);collisions=0
 p=proto(train,method) if method in METHODS[1:4] else None
 for pair in dev:
  vecs=[]
  for r in pair:
   if p is not None:
    v=features(r['text'],method);key=tuple(sorted(v.items()));vecs.append(key);groups[key][r['truth']]+=1
    pred=int(cosine(v,p[1])>cosine(v,p[0]))
   elif method==METHODS[0]:pred=rng.randrange(2)
   else:pred=oracle(world,r['text'])
   preds.append(dict(r,prediction=pred,correct=pred==r['truth']))
  if len(vecs)==2 and vecs[0]==vecs[1]:collisions+=1
 correct=sum(r['correct'] for r in preds);pairs=sum(all(r['correct'] for r in preds[i:i+2]) for i in range(0,len(preds),2))
 return dict(correct=correct,total=len(preds),pair_correct=pairs,pair_total=n,exact_pair_collisions=collisions if p else None,representation_ceiling=sum(max(v.values()) for v in groups.values())/len(test) if p else None,support_hash=digest(sup),dev_hash=digest(dev),predictions=preds)

def emit(kind,obj):print(kind+' '+json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(path,report):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8');os.replace(tmp,path)
def run(output):
 report={'version':'anlam-kaniti-smoke-1','experiment':'Anlamın Kanıtı · Smoke','state':'running','config':{'seeds':SEEDS,'methods':METHODS,'worlds':WORLDS,'pairs_per_world_per_split':N,'final_used':False,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limitations':['Synthetic diagnostic development sets; no independent final and no neural training.','Word/char/prototype feature comparisons are controls, not proof of comprehension.','Rule control sees generator structure; artificial plural roots only regular harmony.','All metrics describe each run and world; pair random baseline expectation 25%.']},'runs':[]};started=time.monotonic()
 try:
  for seed in SEEDS:
   for method in METHODS:
    t=time.monotonic();idx=len(report['runs'])+1;emit('LAB_RUN',{'index':idx,'total':TOTAL,'arm':method,'seed':seed});emit('LAB_ELI5',{'text':'Aynı sorular üzerinde '+method+' yönteminin kontrolü.'});metrics={};worlds={}
    for step,(world,label) in enumerate(WORLDS,1):
     r=evaluate(world,seed,method);worlds[world]=r;metrics[world]={'correct':r['pair_correct'],'total':r['pair_total']};sample=next((x for x in r['predictions'] if not x['correct']),r['predictions'][0]);emit('LAB_PROGRESS',{'step':step,'steps':STEPS,'diagnostic':True});emit('LAB_LIVE',{'run':idx,'step':step,'phase':'development','metrics':metrics,'example':{'context':sample['text'],'question':'İkili karar','expected':'Evet' if sample['truth'] else 'Hayır','actual':'Evet' if sample['prediction'] else 'Hayır','explanation':'Doğru karar.' if sample['correct'] else 'Karşıt örnekte hata.'}})
    allr={'exact':sum(r['correct'] for r in worlds.values()),'total':sum(r['total'] for r in worlds.values()),'pair_correct':sum(r['pair_correct'] for r in worlds.values()),'pair_total':sum(r['pair_total'] for r in worlds.values())};report['runs'].append({'status':'complete','arm':method,'seed':seed,'representation':'canonical' if method==METHODS[-1] else 'raw','run_seconds':time.monotonic()-t,'worlds':worlds,'tests':{'validation':{'groups':{'all':allr},'macro_pair_accuracy':allr['pair_correct']/allr['pair_total']}}});save(output,report)
  report['state']='complete'
 except KeyboardInterrupt:report['state']='stopped';raise
 finally:report['elapsed_seconds']=time.monotonic()-started;save(output,report)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');args=a.parse_args()
 if args.self_test:
  for world,_ in WORLDS:
   for m in METHODS:
    x=evaluate(world,SEEDS[0],m,8);assert x['total']==16 and x['pair_total']==8
    if m==METHODS[-1]:assert x['pair_correct']==8
  print('Schema and miniature fixture passed (not full experiment).')
 else:
  if args.steps!=STEPS or not args.output:raise SystemExit('Expected --steps 4 and --output.')
  run(args.output)
