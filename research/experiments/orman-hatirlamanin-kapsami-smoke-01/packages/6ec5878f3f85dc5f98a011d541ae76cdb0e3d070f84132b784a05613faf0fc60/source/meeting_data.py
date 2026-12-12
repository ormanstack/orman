"""Controlled synthetic + real Turkish micro-world. Gold rules used only in dataset generator."""
import random, hashlib, json
import data as d, dual_data as dd, address_data as ad, reverse_data as rv, edit_data as ed, gate_data as gd, case_data as ca
# Explicit human-authored surface forms, not a morphological runtime.
TRAIN=[('kitap','kitabı'),('bardak','bardağı'),('ağaç','ağacı'),('çocuk','çocuğu'),('masa','masayı'),('kalem','kalemi'),('kapı','kapıyı'),('süt','sütü'),('sanat','sanatı'),('top','topu'),('çanta','çantayı'),('anahtar','anahtarı'),('elma','elmayı'),('ekmek','ekmeği'),('kedi','kediyi'),('köpek','köpeği'),('tabak','tabağı'),('telefon','telefonu'),('defter','defteri'),('kaşık','kaşığı'),('çiçek','çiçeği'),('su','suyu'),('çay','çayı'),('saat','saati')]
HELD=[('balık','balığı'),('kanat','kanadı'),('kelebek','kelebeği'),('dolap','dolabı'),('sepet','sepeti'),('armut','armudu'),('yastık','yastığı'),('kutu','kutuyu'),('gazete','gazeteyi'),('havlu','havluyu'),('duvar','duvarı'),('bulut','bulutu')]
PLACES=('masada','dolapta','çantada','odada','mutfakta','bahçede','rafta','kutuda')
NAMES=('Ali','Ayşe','Ece','Can','Deniz','Seda','Bora','Mert')
NAME_ACC=dict(zip(NAMES,('Ali\'yi','Ayşe\'yi','Ece\'yi','Can\'ı','Deniz\'i','Seda\'yı','Bora\'yı','Mert\'i')))
# Exclude explicit historical pools, including the recently generated development roots.
EX=set(dd.EX)|set(ad.EX)|set(rv.EX)|set(ed.EX)|set(gd.EX)|set(sum(gd.w.POOLS.values(),[]))|set(sum(ed.POOLS.values(),[]))
SYN=dd.roots('bcdglmnr fhtv'.replace(' ',''),120001,144,EX)
NEAR=dd.roots('bcdglmnr fhtv'.replace(' ',''),120002,48,EX)
FAR=dd.roots('zşçy',120003,48,EX)
FAMILIES=('morph','reverse','role','fact','composite','dialog','real_form','real_root','location','negation','person','revision')

def sample(r, family, pool, real, test=False, variant=0):
 t=(6+variant%2 if test else variant%6); order=variant%2
 if family=='morph':
  root=r.choice(pool);op=r.choice(d.OPS[:-1]);q,a=d.view(('morph',root,op),t,order);return q,a
 if family=='reverse':
  root=r.choice(pool);soft=bool(variant%2);s=d.form(root,'belirtme',soft=soft);return rv.TEMPLATES[2+variant%2 if test else variant%2].format(r=s),root
 if family=='role':
  s,o=r.sample(pool,2);role=(variant//2)%2;style=('phrase','hard','soft')[variant%3];q,a,_=ca.role_view(s,o,role,t,order,style);return q,a
 if family=='fact':
  root,other=r.sample(pool,2);c,e=r.sample(d.COLORS,2);q=(f'{other} nesnesi {e}. {root} nesnesi {c}. ' if order else f'{root} nesnesi {c}. {other} nesnesi {e}. ');return q+(f'{root} hangi renkte?' if test else f'{root} ne renk?'),c
 if family=='composite':
  s,o=r.sample(pool,2);role=(variant//2)%2;q,root,_=ca.role_view(s,o,role,t,order,'soft' if variant%3 else 'phrase');op=r.choice(('çoğul','yönelme','belirtme'));return q+(f' Yanıtı {op} biçiminde ver.' if test else f' Cevabı {op} biçiminde yaz.'),d.form(root,op)
 if family=='dialog':
  train=[('Selam!','Merhaba.'),('Merhaba!','Merhaba.'),('Sağ ol.','Rica ederim.'),('Teşekkür ederim.','Rica ederim.'),('Hoşça kal.','Görüşürüz.'),('Sonra görüşürüz.','Görüşürüz.')];dev=[('Selam, merhaba!','Merhaba.'),('Çok sağ ol.','Rica ederim.'),('Yardımın için teşekkürler.','Rica ederim.'),('Daha sonra görüşürüz.','Görüşürüz.')];return (dev if test else train)[variant%len(dev if test else train)]
 root,acc=r.choice(real);place,otherplace=r.sample(PLACES,2)
 if family=='real_form':return (f'{root} sözcüğünü belirtme hâlinde yaz.' if test else f'{root} kelimesinin belirtme biçimi ne?'),acc
 if family=='real_root':return (f'{acc} sözcüğünün yalın hâli nedir?' if test else f'{acc} kelimesinin yalın biçimini yaz.'),root
 if family=='location':
  other=r.choice([v[0] for v in real if v[0]!=root]);q=f'{root} {place}. {other} {otherplace}.' if order else f'{other} {otherplace}. {root} {place}.';return q+(f' {root} hangi yerde?' if test else f' {root} nerede?'),place
 if family=='negation':
  mode=variant%3;yes=bool((variant//3)%2);q,a=( (f'{root} var.' if yes else f'{root} yok.')+(f' {root} mevcut mu?' if test else f' {root} var mı?'), 'evet' if yes else 'hayır') if mode==0 else (('Hazırım.' if yes else 'Hazır değilim.')+(' Hazır mısın?' if not test else ' Hazır olduğunu söylüyor musun?'),'evet' if yes else 'hayır') if mode==1 else (('Geldim.' if yes else 'Gelmedim.')+(' Geldin mi?' if not test else ' Gelmiş olduğunu söylüyor musun?'),'evet' if yes else 'hayır');return q,a
 if family=='person':
  # Explicit role reading, not a dialogue engine; fixed verbs and explicit held wording.
  v=r.choice(('geldi','gitti','içti','okudu','uyudu'));stems={'geldi':('geldim','geldin','geldi'),'gitti':('gittim','gittin','gitti'),'içti':('içtim','içtin','içti'),'okudu':('okudum','okudun','okudu'),'uyudu':('uyudum','uyudun','uyudu')};k=variant%3;return stems[v][k]+('. Fiilin kişisi hangisi?' if test else '. Bu fiil hangi kişide?'),('ben','sen','o')[k]
 if family=='revision':
  # Within-context correction, explicitly not learning in weights.
  q=f'{root} {place}. Hayır, {root} {otherplace}.';return q+(f' Son bilgiye göre {root} nerede?' if test else f' Şimdi {root} nerede?'),otherplace
 raise ValueError(family)

def batch(seed,step):
 r=random.Random(145007+seed*1000003+step);return [sample(r,f,SYN,TRAIN,False,r.randrange(120)) for f in FAMILIES]
def exam():
 out=[];seen=set()
 for family in FAMILIES:
  scopes=[('near',NEAR,TRAIN),('held_onset',FAR,TRAIN)] if family in FAMILIES[:5] else [('known_lexeme',NEAR,TRAIN),('new_lexeme',FAR,HELD)] if family in ('real_form','real_root','location','negation','revision') else [('new_wording',NEAR,TRAIN)]
  for scope,pool,real in scopes:
   r=random.Random(310007+FAMILIES.index(family)*100+len(out)); n=0
   if family=='dialog':count=4
   elif family in ('real_form','real_root'):count=12
   elif family=='person':count=15
   elif family=='negation':count=18
   else:count=24
   for i in range(5000):
    q,a=sample(r,family,pool,real,True,i if family=='dialog' else r.randrange(120))
    if q in seen:continue
    seen.add(q);out.append({'cell':family+'/'+scope,'q':q,'a':a});n+=1
    if n==count:break
   assert n==count,(family,scope,n,count)
 return out

def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def audit(steps):
 rows=exam(); dev={v['q'] for v in rows};seen=set();chars={};counts={f:0 for f in FAMILIES}
 for seed in d.SEEDS:
  total=0
  for step in range(1,steps+1):
   b=batch(seed,step);q,y=d.encode(b);total+=int((q!=0).sum()+(y!=0).sum());assert not ({a for a,b in b}&dev)
   for f in FAMILIES:counts[f]+=1
  chars[str(seed)]=total
 d.encode([(v['q'],v['a']) for v in rows]);return {'dev_hash':digest(rows),'n':len(rows),'train_chars':chars,'families':counts,'synthetic_roots':{'train':SYN,'near':NEAR,'held_onset':FAR},'real_lexemes':{'train':TRAIN,'held':HELD},'scope':'Joint controlled development, no sealed final; exact question nonoverlap checked for this new training stream; historical parent may know real lexemes. Held real forms are new in this stream, not unknown to Turkish generally.'}
