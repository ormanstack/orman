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
FINAL_PEOPLE=['Alp','Ege','Emir','Bora','Can','Ozan','İlker','Fırat','Koral','Kuzey','Rüzgar','Tarık']
FINAL_THINGS=['cetvel','cüzdan','mandal','elbise','çerçeve','toka','kolye','mendil','sürahi','saksı','kavanoz','tepsi']
FINAL_PLACES=['vitrin','balkon','mutfak','koridor']
VOWELS='aeıioöuü'; BACK='aıou'
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans({'I':'ı','İ':'i'})).lower().split())
def lastv(s):return next(x for x in reversed(norm(s)) if x in VOWELS)
def acc(s):return ('y' if norm(s)[-1] in VOWELS else '')+dict(a='ı',ı='ı',e='i',i='i',o='u',u='u',ö='ü',ü='ü')[lastv(s)]
def plural(s):return 'lar' if lastv(s) in BACK else 'ler'
def make_pairs(world,split,seed,n=N):
 rng=random.Random(seed+{'role':11,'time':23,'scope':37,'plural':41}[world]+(0 if split=='support' else 200000 if split=='final' else 100000));start=0 if split=='support' else 12
 names=FINAL_PEOPLE if split=='final' else PEOPLE[start:start+12];things=FINAL_THINGS if split=='final' else THINGS[start:start+12];places=FINAL_PLACES if split=='final' else SUPPORT_PLACES if split=='support' else DEV_PLACES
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
   v=VOWELS[len(out)%8]; initials='prsvy' if split=='final' else 'bcdgk' if split=='support' else 'fhlmn';a=rng.choice(initials)+rng.choice(VOWELS)+rng.choice('rştz')+v+rng.choice('knps')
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


def digest(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
