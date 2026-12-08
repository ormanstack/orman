"""Controlled Turkish relation worlds. Facts are authored, not production data."""
import numpy as np
from itertools import product
FAMILIES=('Alt-üst kavram','Parça-bütün','Ekler ve roller')
# Each pair is a world fact, not an inferred rule. The reverse is unsupported, not necessarily false.
H=[('serçe','kuş'),('mandalina','meyve'),('sütlaç','tatlı'),('lale','çiçek'),('masa','mobilya'),('ayran','içecek'),('kombi','cihaz'),('otobüs','taşıt'),('gömlek','giysi'),('çekiç','alet')]
P=[('düğme','gömlek'),('tekerlek','bisiklet'),('ekran','telefon'),('kapak','tencere'),('kol','kapı'),('fan','bilgisayar'),('kordon','saat'),('kulp','fincan'),('zincir','kolye'),('fermuar','ceket')]
# base, ablative, dative, locative
R=[(('ev','evden','eve','evde'),('okul','okuldan','okula','okulda')),(('market','marketten','markete','markette'),('park','parktan','parka','parkta')),(('mutfak','mutfaktan','mutfağa','mutfakta'),('salon','salondan','salona','salonda')),(('bahçe','bahçeden','bahçeye','bahçede'),('balkon','balkondan','balkona','balkonda')),(('ofis','ofisten','ofise','ofiste'),('depo','depodan','depoya','depoda')),(('garaj','garajdan','garaja','garajda'),('durak','duraktan','durağa','durakta')),(('otel','otelden','otele','otelde'),('istasyon','istasyondan','istasyona','istasyonda')),(('köy','köyden','köye','köyde'),('şehir','şehirden','şehre','şehirde')),(('sahil','sahilden','sahile','sahilde'),('iskele','iskeleden','iskeleye','iskelede')),(('oda','odadan','odaya','odada'),('koridor','koridordan','koridora','koridorda'))]
# Unfamiliar strings in a stipulated fictional world; no known dictionary meanings required.
NH=[('pömek','zürük'),('tavun','mırak'),('nöpel','kefin'),('bırel','dövün'),('sülak','tevir'),('göşek','pılaz')]
NP=[('vöşek','süral'),('mopel','zavan'),('lırak','nüvün'),('tömek','güzelik'),('pirel','zofun'),('börekim','tavık')]
NR=[(('zömek','zömekten','zömeğe','zömekte'),('pavun','pavundan','pavuna','pavunda')),(('törel','törelden','törele','törelde'),('mırık','mırıktan','mırığa','mırıkta')),(('bölenik','bölenikten','böleniğe','bölenikte'),('nuvak','nuvaktan','nuvağa','nuvakta')),(('zefin','zefinden','zefine','zefinde'),('pölak','pölaktan','pölağa','pölakta')),(('küral','küraldan','kürala','küralda'),('vöpel','vöpelden','vöpele','vöpelde')),(('sovun','sovundan','sovuna','sovunda'),('mürek','mürekten','müreğe','mürekte'))]
BANK=(H,P,R); NOVEL=(NH,NP,NR)
# template IDs 0..4 train, 5..6 dev, 7..9 audit. Every context has two opposite-direction queries.
HC=['{a} bir {b} türü.','{a}, {b} çeşitlerinden biri.','{a} da bir {b}.','{a} dediğimiz şey bir {b} türü.','{b} çeşitlerinden biri de {a}.','{a} aslında bir {b}.','{b} grubuna {a} da giriyor.','{a} bir çeşit {b}.','{b} grubunda {a} da var.','{a} için bir {b} diyebiliriz.']
HQ=['{a} bir {b} türü mü?','{a}, {b} çeşitlerinden biri mi?','{a} bir {b} sayılır mı?','{a} için {b} diyebilir miyiz?','{a} bir çeşit {b} mi?','{a}, {b} grubuna girer mi?','{a} bir {b} olarak geçiyor mu?','{a} için {b} demek doğru mu?','{a}, {b} grubunda mı?','{a} bir tür {b} olabilir mi?']
PC=['{a} bir {b} parçası.','{b} üzerinde {a} diye bir parça var.','{a}, {b} parçalarından biri.','{b} dediğimiz bütünün bir parçası {a}.','{b} parçalarından biri de {a}.','{a}, {b} bütününe ait bir parça.','{b} üzerinde bulunan bir parça: {a}.','{a} aslında bir {b} parçası.','{b} bütününde {a} adlı parça var.','{a} için bir {b} parçası diyebiliriz.']
PQ=['{a} bir {b} parçası mı?','{a}, {b} parçalarından biri mi?','{a} bir {b} parçası sayılır mı?','{a} için {b} parçası diyebilir miyiz?','{a}, {b} bütününün parçası mı?','{a} bir {b} parçası olarak geçiyor mu?','{a}, {b} üzerinde bulunan bir parça mı?','{a} için {b} parçası demek doğru mu?','{a}, {b} bütününde bir parça mı?','{a} bir {b} parçası olabilir mi?']
RC=['{aa} {bd} gittim, şimdi {bl}yim.','{aa} çıktım, {bd} vardım; şu an {bl}yim.','Bugün {aa} {bd} geçtim ve oradayım.','Önce {al}ydım, sonra {bd} gittim; şu an oradayım.','{bd} geldim; yola {aa} çıkmıştım. Şu an buradayım.','{aa} ayrıldım, {bd} vardım; şimdi {bl}yim.','{bd} vardım, yola {aa} çıkmıştım. Hâlâ oradayım.','{aa} yola çıkıp {bd} geldim. Şimdi oradayım.','Şu an {bl}yim; buraya {aa} yola çıkarak geldim.','{ad} değil, {bd} gittim; {aa} ayrıldım. Şimdi oradayım.']
# Avoid concatenated copula errors: replace forms with natural separate ending via context correction below.
RQ=[['Çıkış noktası {x} mı?','Yola başladığım yer {x} mı?','Başlangıç yeri {x} mı?','Yolculuğun başladığı yer {x} mı?','İlk ayrıldığım yer {x} mı?','Yola çıktığım yer {x} mı?','Hareket noktası {x} mı?','Çıktığım yer {x} mı?','İlk bulunduğum yer {x} mı?','Ayrıldığım yer {x} mı?'],['Varış noktası {x} mı?','Gittiğim yer {x} mı?','Hedef {x} mı?','Ulaştığım yer {x} mı?','Son durak {x} mı?','Vardığım yer {x} mı?','Yolculuğun hedefi {x} mı?','Varış yerim {x} mı?','Yolculuğun bittiği yer {x} mı?','En son gittiğim yer {x} mı?'],['Şu an bulunduğum yer {x} mı?','Şimdiki konum {x} mı?','Şu anki konum {x} mı?','Şu anda olduğum yer {x} mı?','Şu an bulunduğum nokta {x} mı?','Şimdi olduğum yer {x} mı?','Şu anki yerim {x} mı?','Şu anda kaldığım yer {x} mı?','Şu anda bulunduğum yer {x} mı?','Şimdi bulunduğum nokta {x} mı?']]
def particle(s):
    v=next((c for c in s[::-1] if c in 'aeıioöuü'),'a');return {'a':'mı','ı':'mı','e':'mi','i':'mi','o':'mu','u':'mu','ö':'mü','ü':'mü'}[v]
def predloc(s, past=False):
    # generation-only suffix harmony; not accessible to model
    v=next(c for c in s[::-1] if c in 'aeıioöuü'); return s+('ydım' if v in 'aı' else 'ydim' if v in 'ei' else 'ydum' if v in 'ou' else 'ydüm') if past else s+('yım' if v in 'aı' else 'yim' if v in 'ei' else 'yum' if v in 'ou' else 'yüm')
def rows(f,i,t,novel=False,reverse=False):
    a,b=(NOVEL if novel else BANK)[f][i]; role=None
    if reverse or (f==2 and not novel and (i+t)%2):a,b=b,a
    if f<2:
        c=(HC if f==0 else PC)[t].format(a=a,b=b); c=c.replace(a+' da',a+(' de' if particle(a) in ('mi','mü') else ' da')); q=(HQ if f==0 else PQ)[t]; yes=q.format(a=a,b=b);no=q.format(a=b,b=a)
        if f==0:
            yes=yes.replace(f'{b} mi?',f'{b} {particle(b)}?'); no=no.replace(f'{a} mi?',f'{a} {particle(a)}?')
    else:
        av,aa,ad,al=a;bv,ba,bd,bl=b
        c=RC[t].replace('{bl}yim','{blp}').replace('{al}ydım','{alp}').format(aa=aa,ad=ad,al=al,bd=bd,bl=bl,blp=predloc(bl),alp=predloc(al,True));role=(i+t)%3
        good,bad=(av,bv) if role==0 else (bv,av)
        q=RQ[role][t];yes=q.format(x=good);no=q.format(x=bad)
        if q.endswith('{x} mı?'):
            yes=yes[:-3]+particle(good)+'?';no=no[:-3]+particle(bad)+'?'
    sid=f'{"n" if novel else "r"}-{f}-{i}-{t}'+('-rev' if reverse else '')
    c=c[0].replace("i","İ").upper()+c[1:];yes=yes[0].replace("i","İ").upper()+yes[1:];no=no[0].replace("i","İ").upper()+no[1:]
    return [dict(id=sid+'-y',pair=sid,family=f,fact=i,template=t,novel=novel,context=c,question=yes,label=1,role=role),dict(id=sid+'-n',pair=sid,family=f,fact=i,template=t,novel=novel,context=c,question=no,label=0,role=role)]
def train_pairs(seed):
    r=np.random.default_rng(seed+1000);out=[]
    for f in range(3):
        # Round-robin over shuffled facts gives nested budgets and broad initial coverage.
        fs=r.permutation(10);ts=r.permutation(5);out.append([rows(f,int(i),int(t)) for t in ts for i in fs])
    return out
def development(pairs):
    return [x for f in range(3) for i in sorted({p[0]['fact'] for p in pairs[f]}) for t in (5,6) for x in rows(f,i,t)]
def audit(novel=False):
    return [x for f in range(3) for i in range(len((NOVEL if novel else BANK)[f])) for t in (7,8,9) for x in rows(f,i,t,novel)]
# New audit vocabulary and templates, not used in development or training.
NH.extend([('növak','pürsel'),('tazem','vürük'),('görelik','bavun'),('şöpin','daref'),('kırbel','mözün'),('yülek','sovak')])
NP.extend([('böşel','ravuk'),('nöfel','pırgan'),('mavuş','zörel'),('kavün','sürpel'),('löpün','temak'),('vörik','bünel')])
NR.extend([(('zavun','zavundan','zavuna','zavunda'),('pörel','pörelden','pörele','pörelde')),(('müsel','müselden','müsele','müselde'),('tavırak','tavıraktan','tavırağa','tavırakta')),(('göşün','göşünden','göşüne','göşünde'),('narel','narelden','narele','narelde')),(('püven','püvenden','püvene','püvende'),('şorak','şoraktan','şorağa','şorakta')),(('börel','börelden','börele','börelde'),('vırun','vırundan','vıruna','vırunda')),(('döpel','döpelden','döpele','döpelde'),('sümek','sümekten','sümeğe','sümekte'))])
HC.extend(['{b} diye bir sınıf var; {a} bu sınıfa giriyor.','{a} da {b} kategorisinde yer alıyor.','{b} grubunun üyelerinden biri {a}.'])
HQ.extend(['{a}, {b} grubunun üyesi mi?','{a} bir tür {b} olarak düşünülebilir mi?','{a}, {b} kategorisinde yer alıyor mu?'])
PC.extend(['{b} birkaç parçadan oluşuyor, bunlardan biri {a}.','{a}, {b} denen bütünün içinde bir parça.','{b} üzerinde {a} adlı bir bölüm bulunuyor.'])
PQ.extend(['{a}, {b} adlı bütünün bir bölümü mü?','{a}, {b} bütününe dahil bir parça mı?','{a}, {b} parçalarından biri mi?'])
RC.extend(['Yola {aa} çıktım. Sonunda {bd} ulaştım, şimdi oradayım.','{bd} varınca haber verdim; {aa} gelmiştim. Hâlâ buradayım.','İlk başta {al}ydım. Ardından {bd} geçtim; şu an {bl}yim.'])
RQ[0].extend(['Yola koyulduğum yer {x} mı?','Yolculuğun başındaki yer {x} mı?','Başta ayrıldığım yer {x} mı?'])
RQ[1].extend(['Ulaşmak istediğim ve vardığım yer {x} mı?','Seyahatin sonlandığı yer {x} mı?','Sonradan gittiğim yer {x} mı?'])
RQ[2].extend(['Şu an olduğum yer {x} mı?','Hâlâ bulunduğum yer {x} mı?','Şimdiki yerim {x} mı?'])
def fresh_audit(reverse=False):
    return [x for f in range(3) for i in range(6,12) for t in (10,11,12) for x in rows(f,i,t,True,reverse)]
def regression_audit(novel=False,reverse=False):
    return [x for f in range(3) for i in range(6 if novel else 10) for t in (7,8,9) for x in rows(f,i,t,novel,reverse)]
