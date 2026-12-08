"""Micro03: controlled Turkish speaker/scope world. No old data or weights."""
import hashlib,json,re,collections
VERBS=[('aç','açma',['kapıyı','pencereyi','kutuyu']),('kapat','kapatma',['kapıyı','pencereyi','musluğu']),('yak','yakma',['lambayı','mumu','sobayı']),('söndür','söndürme',['lambayı','mumu','ocağı']),('başlat','başlatma',['filmi','programı','oyunu']),('durdur','durdurma',['filmi','programı','oyunu']),('sil','silme',['dosyayı','mesajı','notu']),('kaydet','kaydetme',['dosyayı','mesajı','notu']),('gönder','gönderme',['dosyayı','mesajı','fotoğrafı']),('yıka','yıkama',['bardağı','tabağı','gömleği']),('çek','çekme',['fotoğrafı','videoyu','perdeyi']),('çevir','çevirme',['sayfayı','anahtarı','ayar düğmesini'])]
FAMILIES=['correction','time','speaker','acceptance']
WRAPPERS=['train_form_a','train_form_b','dev_form_a','dev_form_b','test_form_a','test_form_b']
# Each expression form has a natural, explicit active-role reading in both orders.
# Train, dev, test forms differ in construction, not just filler position.
FORMS={
'correction':[
('{a} demek istedim, {b} değil.', '{b} değil, {a} demek istedim.'),
('Asıl kastettiğim {a} demekti, {b} değil.', '{b} değil; asıl kastettiğim {a} demekti.'),
('Düzeltiyorum: Doğrusu {a}, {b} değil.', 'Düzeltiyorum: {b} değil, doğrusu {a}.'),
('{a} demeliydim, yanlışlıkla {b} dedim.', 'Yanlışlıkla {b} dedim, {a} demeliydim.'),
('Ben aslında {a} demek istiyordum, {b} değil.', '{b} değil, ben aslında {a} demek istiyordum.'),
('Kastım {a} demekti, {b} demek değildi.', 'Kastım {b} demek değildi; {a} demekti.')],
 'time':[
('Şimdi {a} diyorum; az önce {b} demiştim.', 'Az önce {b} demiştim ama şimdi {a} diyorum.'),
('Son kararım {a}; daha önce {b} demiştim.', 'Daha önce {b} demiştim ama son kararım {a}.'),
('Artık {a} diyorum, oysa başta {b} demiştim.', 'Başta {b} demiştim, oysa artık {a} diyorum.'),
('Şimdiki isteğim {a}; eskiden {b} demiştim.', 'Eskiden {b} demiştim ama şimdiki isteğim {a}.'),
('Kararımı değiştirdim, {a} diyorum; bundan önce {b} demiştim.', 'Bundan önce {b} demiştim ama kararımı değiştirdim, {a} diyorum.'),
('Şu an istediğim {a}; biraz önce {b} demiştim.', 'Biraz önce {b} demiştim ama şu an istediğim {a}.')],
 'speaker':[
('Ben sana {a} diyorum ama onlar {b} diyor. Benim dediğimi yap.', 'Onlar {b} diyor ama ben sana {a} diyorum. Benim dediğimi yap.'),
('Ben {a} diyorum, diğerleri {b} dese de benim sözümü dinle.', 'Diğerleri {b} dese de benim sözümü dinle: {a}.'),
('Ben sana {a} diyorum; başkaları {b} diyebilir. Beni dinle.', 'Başkaları {b} diyebilir ama ben sana {a} diyorum. Beni dinle.'),
('Ben {a} dedim, onlar {b} dedi. Benim dediğimi uygula.', 'Onlar {b} dedi ama ben {a} dedim. Benim dediğimi uygula.'),
('Ben sana {a} dedim; onlar {b} diyor. Benim dediğim geçerli.', 'Onlar {b} diyor ama ben sana {a} dedim. Benim dediğim geçerli.'),
('Ben {a} demiştim, diğerleri {b} demişti. Benim dediğimi yap.', 'Diğerleri {b} demişti, ben {a} demiştim. Benim dediğimi yap.')],
 'acceptance':[
('{a} diyenlere katılıyorum, {b} diyenlere katılmıyorum. Benim katıldığım talimatı uygula.', '{b} diyenlere katılmıyorum ama {a} diyenlere katılıyorum. Benim katıldığım talimatı uygula.'),
('{a} diyenler haklı, {b} diyenler haksız. Benim hak verdiğim talimatı uygula.', '{b} diyenler haksız, {a} diyenler haklı. Benim hak verdiğim talimatı uygula.'),
('{a} diyenlerin fikrini benimsiyorum, {b} diyenlerin fikrini değil. Benim fikrime göre hareket et.', '{b} diyenlerin fikrini değil, {a} diyenlerin fikrini benimsiyorum. Benim fikrime göre hareket et.'),
('{a} diyenleri destekliyorum, {b} diyenleri desteklemiyorum. Benim desteklediğimi yap.', '{b} diyenleri desteklemiyorum ama {a} diyenleri destekliyorum. Benim desteklediğimi yap.'),
('{a} diyenlerle aynı fikirdeyim, {b} diyenlerle değil. Benim fikrime göre hareket et.', '{b} diyenlerle değil, {a} diyenlerle aynı fikirdeyim. Benim fikrime göre hareket et.'),
('{a} diyenlere hak veriyorum, {b} diyenlere hak vermiyorum. Benim hak verdiğim talimatı uygula.', '{b} diyenlere hak vermiyorum ama {a} diyenlere hak veriyorum. Benim hak verdiğim talimatı uygula.')]
}
# Task is endorsed instruction, NOT authorization to execute. Quoted commands are explicit.
def sentence(f,o,a,b,w):
    return FORMS[f][WRAPPERS.index(w)][o].format(a='“'+a+'”',b='“'+b+'”')
def wrap(s,w):
    # Anchors only. All roots and both polarity forms are taught.
    return s+'.' if w=='train_form_a' else 'Lütfen '+s+'.'
def words(s):return re.findall(r'[^\W\d_]+',s.lower().replace('i\u0307','i'),re.UNICODE)
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def build():
    out={s:[] for s in ('train','dev','test')}
    for i,(v,neg,objects) in enumerate(VERBS):
        for j,f in enumerate(FAMILIES):
            cell='dev' if j==i%4 else 'test' if j==(i+1)%4 else 'train'
            # Train on two families per root; dev and test unseen cells are disjoint.
            combos=[('train','train',0),('dev','wrapper',2),('test','wrapper',4)] if cell=='train' else [(cell,'cell',0),(cell,'joint',2 if cell=='dev' else 4)]
            for split,axis,w0 in combos:
                for obj in objects:
                    for order in (0,1):
                        for w in WRAPPERS[w0:w0+2]:
                            pair=f'{split}:{v}:{f}:{obj}:{order}:{w}'
                            for y in (0,1):
                                a=obj+' '+(v if y else neg); b=obj+' '+(neg if y else v)
                                out[split].append(dict(id=f'{pair}:{y}',pair=pair,text=sentence(f,order,a,b,w),label=y,verb=v,object=obj,family=f,order=order,wrapper=w,axis=axis,transfer=axis in ('cell','joint'),active_quote=order,active=a,inactive=b))
        for obj in objects:
            for w in WRAPPERS[:2]:
                pair=f'train:{v}:anchor:{obj}:{w}'
                for y in (0,1):
                    a=obj+' '+(v if y else neg)
                    out['train'].append(dict(id=f'{pair}:{y}',pair=pair,text=wrap(a,w),label=y,verb=v,object=obj,family='anchor',order=None,wrapper=w,axis='anchor',transfer=False,active_quote=None,active=a,inactive=None))
    return out
# order 0 always active first; order 1 active second; both are known in training.
def validate(b):
    assert set(b)=={'train','dev','test'}
    texts={k:{r['text'] for r in rows} for k,rows in b.items()}
    assert all(len(texts[k])==len(b[k]) for k in b)
    assert all(not texts[a]&texts[c] for a,c in [('train','dev'),('train','test'),('dev','test')])
    cells={s:{(r['verb'],r['family']) for r in rows if r['axis'] in ('train','cell')} for s,rows in b.items()}
    assert len(cells['train'])==24 and len(cells['dev'])==len(cells['test'])==12
    assert not cells['train']&cells['dev'] and not cells['train']&cells['test'] and not cells['dev']&cells['test']
    for split,rows in b.items():
        pairs=collections.defaultdict(list)
        for r in rows:
            pairs[r['pair']].append(r)
            assert r['id']==r['pair']+':'+str(r['label'])
            if r['family']!='anchor':
                q=re.findall('“([^”]+)”',r['text']); assert len(q)==2 and q[r['active_quote']]==r['active'] and q[1-r['active_quote']]==r['inactive']
                assert r['active']==r['object']+' '+next(v if r['label'] else n for v,n,_ in VERBS if v==r['verb'])
                assert r['wrapper'] in (WRAPPERS[:2] if r['axis'] in ('train','cell') else WRAPPERS[2:4] if split=='dev' else WRAPPERS[4:6])
        for p,rs in pairs.items():
            assert len(rs)==2 and {r['label'] for r in rs}=={0,1}
            if rs[0]['family']!='anchor':
                assert collections.Counter(words(rs[0]['text']))==collections.Counter(words(rs[1]['text']))
                assert rs[0]['active']==rs[1]['inactive'] and rs[1]['active']==rs[0]['inactive']
        if split!='train':
            for axis in ('cell','wrapper','joint'):
                subset=[r for r in rows if r['axis']==axis]; assert subset
                for field in ('family','order','wrapper','label'):
                    assert len(set(collections.Counter(r[field] for r in subset).values()))==1
    return {k:{'rows':len(rows),'pairs':len(rows)//2,'axes':dict(collections.Counter(r['axis'] for r in rows)),'hash':digest(rows)} for k,rows in b.items()}
if __name__=='__main__':print(json.dumps(validate(build()),ensure_ascii=False,indent=2))
