"""Additional train-only paraphrases. No target-role metadata enters the model."""
from fixtures import build,validate,digest,words
from collections import Counter,defaultdict
import numpy as np
# In each slot, active quote is first/second just as in original bank.
EXTRA={
 'correction':[
 ('{a} demek istemiştim; {b} yanlış oldu.', '{b} yanlış oldu; {a} demek istemiştim.'),
 ('{a} demek istiyorum, yanlış anlama, {b} değil.', 'Yanlış anlama, {b} değil, {a} demek istiyorum.'),
 ('{a} demem gerekiyordu ama ağzımdan {b} çıktı.', 'Ağzımdan {b} çıktı ama {a} demem gerekiyordu.'),
 ('{a} demekti niyetim; {b} demek değildi.', '{b} demek değildi niyetim; {a} demekti.')],
 'time':[
 ('Şu anda {a} diyorum; önceden {b} diyordum.', 'Önceden {b} diyordum ama şu anda {a} diyorum.'),
 ('Bugünkü kararım {a}; dünkü kararım {b} idi.', 'Dünkü kararım {b} idi ama bugünkü kararım {a}.'),
 ('En son {a} dedim; ilk söylediğim {b} idi.', 'İlk söylediğim {b} idi ama en son {a} dedim.'),
 ('Fikrim değişti, {a} diyorum; öncesinde {b} diyordum.', 'Öncesinde {b} diyordum ama fikrim değişti, {a} diyorum.')],
 'speaker':[
 ('Sana benim talimatım {a}; diğerlerinin talimatı {b}. Beni dinle.', 'Diğerlerinin talimatı {b} ama sana benim talimatım {a}. Beni dinle.'),
 ('Benden duyduğun {a}, onlardan duyduğun {b}. Benim söylediğimi yap.', 'Onlardan duyduğun {b}, benden duyduğun {a}. Benim söylediğimi yap.'),
 ('Senden {a} diye isteyen benim; onlar {b} diyor. Benim istediğimi yap.', 'Onlar {b} diyor ama senden {a} diye isteyen benim. Benim istediğimi yap.'),
 ('Benim sözüm {a}; onların sözü {b}. Benim sözüm geçerli.', 'Onların sözü {b} ama benim sözüm {a}. Benim sözüm geçerli.')],
 'acceptance':[
 ('{a} diyenlere katıldım ama {b} diyenlere katılmadım. Katıldığımı yap.', '{b} diyenlere katılmadım ama {a} diyenlere katıldım. Katıldığımı yap.'),
 ('{a} diyenlerin tarafındayım, {b} diyenlerin tarafında değilim. Buna göre hareket et.', '{b} diyenlerin tarafında değilim, {a} diyenlerin tarafındayım. Buna göre hareket et.'),
 ('{a} diyenlere hak verdim, {b} diyenlere vermedim. Hak verdiğimi yap.', '{b} diyenlere hak vermedim ama {a} diyenlere verdim. Hak verdiğimi yap.'),
 ('{a} diyenleri doğru buluyorum, {b} diyenleri yanlış buluyorum. Doğru bulduğumu yap.', '{b} diyenleri yanlış buluyorum, {a} diyenleri doğru buluyorum. Doğru bulduğumu yap.')]
}

def banks():
    b=build(); base=b['train']; expanded=list(base); mapping=np.tile(np.arange(len(base)),(3,1))
    for i,r in enumerate(base):
        if r['family']=='anchor':continue
        slot=int(r['wrapper']=='train_form_b')
        for j in (1,2):
            w=f'extra_{slot+2*(j-1)}'; form=EXTRA[r['family']][slot+2*(j-1)][r['order']]
            p=r['pair']+':'+w; text=form.format(a='“'+r['active']+'”',b='“'+r['inactive']+'”')
            mapping[j,i]=len(expanded);expanded.append(dict(r,id=p+':'+str(r['label']),pair=p,wrapper=w,text=text))
    assert len(expanded)==1872
    texts=[r['text'] for r in expanded];assert len(set(texts))==len(texts)
    assert not set(texts)&{r['text'] for k in ('dev','test') for r in b[k]}
    pp=defaultdict(list)
    for r in expanded:pp[r['pair']].append(r)
    for rows in pp.values():
        assert len(rows)==2 and {r['label'] for r in rows}=={0,1}
        if rows[0]['family']!='anchor':assert Counter(words(rows[0]['text']))==Counter(words(rows[1]['text']))
    return b,expanded,mapping

def exposure(schedule,mapping,diverse):
    if not diverse:return schedule.copy()
    # Each original row cycles independently through 3 variants. Same row IDs,
    # semantic order, labels and batch size in both arms. First visit unchanged.
    n=np.zeros(mapping.shape[1],dtype=np.int32);out=np.empty_like(schedule)
    for i,row in enumerate(schedule):
        for j,k in enumerate(row):
            out[i,j]=mapping[n[k]%3,k];n[k]+=1
    return out
