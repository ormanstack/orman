"""Human-authored real Turkish micro-world; no rules at inference."""
import random, hashlib, json, itertools
import data as d, meeting_data as w, edit_data as ed
from pathlib import Path
ARMS=('varied25','anchor25','varied50','anchor50')
F=('location','existence','state','revision','person','root')
PL=('masada','rafta','çantada','odada','mutfakta','bahçede','kutuda','dolapta')
# Explicit natural case forms for root diagnostic only.
LEX={'known':[x for x in w.TRAIN if x[0] not in ('sanat','ağaç','çocuk','masa','kapı','süt','kedi','köpek','su','çay')],'new':[x for x in w.HELD if x[0] in ('sepet','armut','yastık','kutu','gazete','havlu')]}
ROOT_LEX={'known':[x for x in w.TRAIN if x[0] not in ('sanat','ağaç','çocuk','kedi','köpek')],'new':[x for x in w.HELD if x[0] not in ('bulut','duvar','kelebek','kanat')]}
VERBS={'known':[('geldim','geldin','geldi'),('gittim','gittin','gitti'),('içtim','içtin','içti'),('okudum','okudun','okudu'),('uyudum','uyudun','uyudu'),('oturdum','oturdun','oturdu'),('yürüdüm','yürüdün','yürüdü'),('çalıştım','çalıştın','çalıştı')], 'new':[('koştum','koştun','koştu'),('yazdım','yazdın','yazdı'),('bekledim','bekledin','bekledi'),('güldüm','güldün','güldü')]}
TIMES=('Dün','Bugün','Az önce','Sabah','Akşam','Biraz önce','Öğlen','Dün akşam')

def event(r,f,scope):
 pool=(ROOT_LEX if f=='root' else LEX)[scope];(a,acc),(b,_)=r.sample(pool,2);p,t=r.sample([x for x in PL if not x.startswith(a) and not x.startswith(b)],2);yes=r.randrange(2);k=r.randrange(3)
 if f=='location':return (a,b,p,t,r.randrange(2))
 if f=='existence':return (a,b,yes,r.randrange(2))
 if f=='state':return (a,b,yes,r.randrange(2))
 if f=='revision':return (a,b,p,t,r.randrange(2),r.randrange(2))
 if f=='person':return (r.choice(VERBS[scope])[k],('ben','sen','o')[k],r.choice(TIMES))
 if f=='root':return (a,acc,r.choice(TIMES))
 raise ValueError(f)

def join(a,b,order):return (b+' '+a) if order else (a+' '+b)
def view(f,e,v):
 if f=='location':
  a,b,p,t,o=e;pre=join(f'{a.capitalize()} {p}.',f'{b.capitalize()} {t}.',o);qs=(f'{a} nerede?',f'{a} hangi yerde?',f'{a} nerede duruyor?',f'{a} nerede bulunuyor?',f'{a} için hangi konum söylendi?',f'Yerini söyle: {a}.');ans=p
 elif f=='existence':
  a,b,yes,o=e;pre=join(f'Evde {a} '+('var' if yes else 'yok')+'.',f'Evde {b} '+('yok' if yes else 'var')+'.',o);qs=(f'Evde {a} var mı?',f'Evde {a} bulunuyor mu?',f'Evde {a} mevcut mu?',f'{a} evde var mı?',f'{a} evde bulunur durumda mı?',f'Söylenene göre evde {a} var mı? Evet ya da hayır de.');ans='evet' if yes else 'hayır'
 elif f=='state':
  a,b,yes,o=e;pre=join(f'{a.capitalize()} '+('temiz' if yes else 'temiz değil')+'.',f'{b.capitalize()} '+('temiz değil' if yes else 'temiz')+'.',o);qs=(f'{a} temiz mi?',f'{a} temiz durumda mı?',f'Temiz olan {a} mı?',f'{a} için temiz denebilir mi?',f'{a} temiz olarak mı tarif edildi?',f'Söylenene göre {a} temiz mi?');ans='evet' if yes else 'hayır'
  # Third form requires the unique clean item; both items have opposite state.
 elif f=='revision':
  a,b,p,t,o,u=e;pre=join(f'{a.capitalize()} {p}.',f'{b.capitalize()} {t}.',o)+' '+join(f'Hayır, {a} {t}.',f'Hayır, {b} {p}.',u);qs=(f'Şimdi {a} nerede?',f'Son bilgiye göre {a} nerede?',f'{a} artık nerede?',f'Düzeltmeden sonra {a} hangi yerde?',f'{a} için son söylenen yer ne?',f'İlk bilgiyi değil son bilgiyi kullan: {a} nerede?');ans=t
 elif f=='person':
  verb,ans,tm=e;pre=f'{tm} {verb}.';qs=('Eylemi yapan kişi ben, sen, o seçeneklerinden hangisi?','Bu fiilde kişi ben mi, sen mi, o mu?','Fiilin kişisini yaz: ben, sen veya o.','İşi yapanı ben, sen, o ile belirt.','Bu cümledeki kişi ekine göre ben, sen, o seçeneklerinden hangisi doğru?','Cümlede işi yapan hangi kişi? Ben, sen veya o.');
 elif f=='root':
  ans,acc,tm=e;pre=f'{tm} {acc} aldım.';qs=('Aldığım şeyin yalın adı ne?','Neyi aldım? Yalın adını yaz.','Aldığım nesnenin adını eksiz söyle.','Nesneyi yalın biçimde adlandır.','Alınan şeyin ek almamış adını yaz.','Bu cümlede alınan nesnenin sözlük biçimi ne?')
 else:raise ValueError(f)
 return pre+' '+qs[v][0].upper()+qs[v][1:],ans

def make():
 train={};dev=[];used=set();reserved={f:set() for f in F}
 for f in F:
  for scope in ('known','new'):
   r=random.Random(198381+F.index(f)*37+(scope=='new'));n=0
   for _ in range(10000):
    e=event(r,f,scope);pairs=[view(f,e,v) for v in (0,4+n%2)]
    if e in reserved[f] or any(q in used for q,a in pairs):continue
    assert pairs[0][1]==pairs[1][1];reserved[f].add(e);used.update(q for q,a in pairs)
    for j,(q,a) in enumerate(pairs):dev.append({'cell':f+'/'+scope+'/'+('familiar' if j==0 else 'new_wording'),'pair':f+'/'+scope+'/'+str(n),'q':q,'a':a})
    n+=1
    if n==12:break
   assert n==12
  r=random.Random(418227+F.index(f));pool=set();ev=[]
  # exclude events if ANY possible training wording overlaps current dev
  for _ in range(8000):
   e=event(r,f,'known');vs=[view(f,e,v) for v in range(4)]
   if e in reserved[f] or e in pool or any(q in used for q,a in vs):continue
   pool.add(e);ev.append(e)
   if len(ev)==512:break
  assert len(ev)>=50,(f,len(ev));train[f]=ev
 return train,dev
TRAIN,DEV=make()
def exam():return DEV

def batch(seed,step,arm):
 r=random.Random(761931+seed*1000003+step);mix=random.Random(920831+seed*1000003+step);new=[]
 for i in range(9):
  f=F[(9*(step-1)+i)%len(F)];e=r.choice(TRAIN[f]);v=r.randrange(4);keep=mix.random()
  if arm.startswith('anchor') and v!=0 and keep<1/3:v=0
  new.append(view(f,e,v))
 old,_=ed.train(seed,100000+step,'balanced');nold=6 if arm.endswith('50') else 3
 return new[:12-nold]+[old[(3*(step-1)+j)%12] for j in range(nold)]

def audit(steps):
 ev={v['q'] for v in DEV};stats={}
 for seed in d.SEEDS:
  hashes={a:hashlib.sha256() for a in ARMS};chars={a:0 for a in ARMS};padded=chars.copy()
  for step in range(1,steps+1):
   bs={a:batch(seed,step,a) for a in ARMS}
   for left,right,n in [('varied25','anchor25',9),('varied50','anchor50',6)]:
    assert [a for q,a in bs[left][:n]]==[a for q,a in bs[right][:n]] and bs[left][n:]==bs[right][n:]
   for left,right in [('varied25','varied50'),('anchor25','anchor50')]:
    assert bs[left][:6]==bs[right][:6] and bs[left][9:]==bs[right][6:9]
   for arm,b in bs.items():
    assert not ev&{q for q,a in b};q,y=d.encode(b);chars[arm]+=int((q!=0).sum()+(y!=0).sum());padded[arm]+=q.size+y.size;hashes[arm].update(json.dumps(b,ensure_ascii=False).encode())
  for a in ARMS:stats[f'{a}/{seed}']={'chars':chars[a],'padded':padded[a],'sha256':hashes[a].hexdigest(),'examples':steps*12,'old_examples':steps*(6 if a.endswith('50') else 3)}
 d.encode([(x['q'],x['a']) for x in DEV]);return {'streams':stats,'dev_sha256':w.digest(DEV),'dev_n':len(DEV),'training_event_counts':{k:len(v) for k,v in TRAIN.items()},'scope':'2x2: expected canonical wording 25% vs 50%, old replay 25% vs 50%. Same original parents, nested new/old batches. Prior development reused, not sealed.'}
