"""Controlled human-written Turkish micro-world. Rules generate labels only."""
import random,json,hashlib
from pathlib import Path
import data as d, ring_data as ring, meeting_data as w,replay_data as rp,edit_data as ed
F=('location','existence','state','revision','person','root','role','action_neg','direction','concept','perspective','reference','correction','unknown')
NAMES=w.NAMES
OBJECTS=[('kitap','kitabı'),('bardak','bardağı'),('kalem','kalemi'),('çanta','çantayı'),('anahtar','anahtarı'),('defter','defteri'),('tabak','tabağı'),('kaşık','kaşığı'),('telefon','telefonu'),('ekmek','ekmeği'),('elma','elmayı'),('kapak','kapağı'),('şapka','şapkayı'),('ceket','ceketi'),('saat','saati'),('fincan','fincanı'),('kutu','kutuyu'),('sepet','sepeti'),('havlu','havluyu'),('yastık','yastığı'),('gazete','gazeteyi'),('armut','armudu'),('çatal','çatalı'),('resim','resmi')]
PL=ring.PL
CATS={'içecek':('su','çay','süt','ayran','ıhlamur','limonata'),'meyve':('elma','armut','muz','kiraz','erik','şeftali'),'eşya':('kalem','defter','kitap','çanta','sepet','kutu')}
# World-local stipulated class codes, no real-world universal physical claims.
PROPS={'içecek':'içilir','meyve':'yenir','eşya':'taşınır'}
CORE=F[:9]; LATER=F[9:]
FORMS={
'location':('{a} nerede?','{a} hangi yerde?','{a} nerede duruyor?','{a} nerede bulunuyor?','{a} için söylenen konum ne?','{a} için yer bilgisi nedir?'),
'existence':('Evde {a} var mı?','Evde {a} mevcut mu?','{a} evde bulunuyor mu?','{a} evde var mı?','Evde {a} bulunur mu?','{a} evde mevcut olarak mı bildirildi?'),
'state':('{a} temiz mi?','{a} temiz durumda mı?','Temiz olan {a} mı?','{a} için temiz denebilir mi?','{a} temiz olarak mı tarif edildi?','Söylenenlere göre {a} temiz mi?'),
'revision':('Şimdi {a} nerede?','Son bilgiye göre {a} nerede?','{a} artık nerede?','Düzeltmeden sonra {a} hangi yerde?','{a} için son söylenen yer ne?','{a} için güncel konum nedir?'),
'root':('Aldığım şeyin yalın adı ne?','Neyi aldım? Yalın adını yaz.','Aldığım nesnenin adını eksiz söyle.','Nesneyi yalın biçimde adlandır.','Alınan şeyin ek almamış adını yaz.','Alınan nesnenin sözlük biçimi ne?'),
'person':('İşi yapan kişi ben, sen, o seçeneklerinden hangisi?','Fiildeki kişi ben mi, sen mi, o mu?','Fiilin kişisini yaz: ben, sen veya o.','İşi yapanı ben, sen, o ile belirt.','Kişi ekine göre ben, sen, o seçeneklerinden hangisi doğru?','Fiildeki kişiyi ben, sen veya o olarak yaz.'),
'role':('Kim aradı?','Arayan kim?','Aramayı yapan kim?','Arayan kişinin adı ne?','Arama eylemini kim yaptı?','Aramayı gerçekleştiren kişi kim?'),
'role_obj':('Kimi aradı?','Aranan kim?','Aramayı alan kim?','Aranan kişinin adı ne?','Arama kime yapıldı?','Aranan kişinin ismini yaz.'),
'action_neg':('Buluştun mu?','Buluştuğunu söylüyor musun?','Buluştuğunu mu söyledin?','Buluşma gerçekleşti mi?','Buluştuğun söyleniyor mu?','Söylediğine göre buluştun mu?'),
'direction':('Nereye gittin?','Gittiğin yer neresi?','Hangi yere gittin?','Yöneldiğin yer neresi?','Gittiğin konum ne?','Varış yerini söyle.'),
'concept':('Kurala göre {a} için işlem ne?','{a} için hangi işlem geçerli?','{a} ile ne yapılır?','Bu oyunda {a} için ne yapılır?','Oyunun kuralına göre {a} için hangi eylem uygun?','{a} için geçerli işlemi yaz.'),
'perspective':('Orman olarak cevapla: Çanta kimin?','Orman, çantanın sahibi kim?','Çanta kime ait? Orman olarak söyle.','Orman, çantaya kim sahip?','Orman açısından çantanın sahibi kim?','Orman olarak çantanın sahibini belirt.'),
'reference':('Ne düştü?','Düşen ne?','Yere düşen şey ne?','Düşen nesne hangisi?','Yere düşen nesnenin adı ne?','Düşen şeyi adlandır.'),
'correction':('Şimdi {a} nerede?','Son bilgiye göre {a} nerede?','{a} artık nerede?','{a} için geçerli yer neresi?','{a} için güncel yer nedir?','{a} en son hangi yerde bildirildi?'),
'unknown':('{a} ne renk?','{a} hangi renkte?','{a} için renk ne?','{a} rengini söyle.','{a} için bildirilen renk nedir?','{a} rengi olarak ne söylendi?')}
# Explicit split of lexical items for newer families. Core existing held questions retained separately.
def event(r,f,split,i):
 # event identifiers are disjoint; query generation additionally audited for collisions.
 a,acc=r.choice(OBJECTS);b,_=r.choice([x for x in OBJECTS if x[0]!=a]);p,t=r.sample(PL,2);yes=i%2;order=(i//2)%2
 name,other=r.sample(NAMES,2);tm=ring.TIMES[(i//4)%len(ring.TIMES)];tag=(a,b,p,t,yes,order,name,other,tm)
 if f=='concept':
  cat=list(CATS)[i%3];pool=CATS[cat];a=pool[(i//3)%4] if split=='train' else pool[4+(split=='final')]; perm=list(PROPS.values());r.shuffle(perm);return (a,cat,tuple(perm),order,tm)
 return tag

def view(f,e,v,short_unknown=False):
 if f=='concept':
  a,c,perm,o,tm=e; rules=list(zip(CATS,perm));ans=dict(rules)[c]; rules=rules[::-1] if o else rules; pre=f'Bu oyunda {a} bir {c}. '+ ' '.join(f'{k.capitalize()} için işlem {z}.' for k,z in rules);return pre+' '+FORMS[f][v].format(a=a),ans
 a,b,p,t,yes,o,name,other,tm=e;acc=dict(OBJECTS)[a];ff=f
 if f=='location':pre=ring.join(f'{a.capitalize()} {p}.',f'{b.capitalize()} {t}.',o);ans=p
 elif f=='existence':pre=ring.join(f'Evde {a} '+('var.' if yes else 'yok.'),f'Evde {b} '+('yok.' if yes else 'var.'),o);ans='evet' if yes else 'hayır'
 elif f=='state':pre=ring.join(f'{a.capitalize()} '+('temiz.' if yes else 'temiz değil.'),f'{b.capitalize()} '+('temiz değil.' if yes else 'temiz.'),o);ans='evet' if yes else 'hayır'
 elif f=='revision':pre=f'{a.capitalize()} {p}. {b.capitalize()} {t}. Hayır, {a} {t}.';ans=t
 elif f=='root':pre=f'{tm} {acc} aldım.';ans=a
 elif f=='person':
  vs=ring.VERBS['known']+ring.VERBS['new'];k=(yes+o)%3;pre=f'{tm} {vs[(NAMES.index(name)+NAMES.index(other))%len(vs)][k]}.';ans=('ben','sen','o')[k]
 elif f=='role':
  pre=(f'{name} {w.NAME_ACC[other]} aradı.' if not o else f'{w.NAME_ACC[other]} {name} aradı.');ff='role' if yes else 'role_obj';ans=name if yes else other
 elif f=='action_neg':pre=f'{tm} {p} {other} ile '+('buluştum.' if yes else 'buluşmadım.');ans='evet' if yes else 'hayır'
 elif f=='direction':
  places=('eve','okula','bahçeye','mutfağa','odaya','parka','markete','sokağa');dest=places[PL.index(p)];src=('evden','okuldan','bahçeden','mutfaktan','odadan','parktan','marketten','sokaktan')[PL.index(t)];pre=f'{tm} {src} {dest} gittim.';ans=dest
 elif f=='perspective':pre=f'Kullanıcı: {tm} '+('çantamı' if yes else 'çantanı')+f' {p} gördüm.\nOrman: Anladım.';ans='senin' if yes else 'benim'
 elif f=='reference':
  a1=f'{a.capitalize()} {p}.';a2=f'{b.capitalize()} {t}.';pre='Kullanıcı: '+ring.join(a1,a2,o)+'\nOrman: Anladım.\nKullanıcı: '+(p if yes else t).capitalize()+' duran şey yere düştü.';ans=a if yes else b
 elif f=='correction':pre=f'Kullanıcı: {a.capitalize()} {p}.\nOrman: Anladım.\nKullanıcı: '+(f'Hayır, {a} {t}.' if yes else f'{b.capitalize()} {t}.');ans=t if yes else p
 elif f=='unknown':
  col=d.COLORS[NAMES.index(name)];adj=('küçük','büyük','eski','yeni')[NAMES.index(other)%4];pre=f'{a.capitalize()} {adj}'+(f' ve {col} renkli.' if yes else '.')+f' {b.capitalize()} {d.COLORS[(NAMES.index(name)+1)%8]} renkli.';ans=col if yes else ('bilmiyorum' if short_unknown else 'bilmiyorum, rengi söylenmedi')
 else:raise ValueError(f)
 return pre+' '+FORMS[ff][v].format(a=a),ans

def make():
 # Existing dev/probe questions not used in new training; hold out entire generated event (all six forms).
 used={v['q'] for v in rp.PROBE+ring.DEV+w.exam()+json.loads(Path(__file__).with_name('regression.json').read_text())}; pools={}; exams={}
 for split,ss,n in [('final',849301,16),('dev',747301,24),('train',646301,320)]:
  pools[split]={};exams[split]=[]
  for fi,f in enumerate(F):
   rr=random.Random(ss+fi*97);ev=[];attempt=0
   while len(ev)<n and attempt<40000:
    attempt+=1;e=event(rr,f,split,attempt);forms=[view(f,e,v) for v in range(6)];qs={q for q,a in forms}
    # low entropy families have finite supports; use all available disjoint events.
    if qs&used:continue
    if any(len(d.TOK.encode(q))>d.Q or len(d.TOK.encode(a))+2>d.A for q,a in forms):continue
    used.update(qs);ev.append(e)
   assert len(ev)>= (2 if f in ('concept','action_neg','perspective') else 8),(split,f,len(ev))
   pools[split][f]=ev
   if split!='train':
    for j,e in enumerate(ev):
     for v,kind in ((0,'anchor'),(4+j%2,'novel')):
      q,a=view(f,e,v);exams[split].append({'cell':f+'/'+kind,'q':q,'a':a,'pair':f+'/'+str(j),'known':not(f=='unknown' and not e[4])})
 return pools,exams
POOLS,EXAMS=make()
# separate category replay pools (old supervised training only)
def replay(seed,step,policy='mixed'):
 return rp.batch(seed,step,policy)[6:]
def events(seed,step,fs):
 r=random.Random(719002+seed*1000003+step);return [(f,r.choice(POOLS['train'][f])) for f in fs]
def digest(obj):return w.digest(obj)
