"""Controlled worlds. All facts are experiment-local, not Brain records."""
import hashlib, itertools, random

def bucket(s,n=10):return int(hashlib.sha256(s.encode()).hexdigest(),16)%n

def split(rows):
    out={k:[] for k in ('train','diag','val','final')}
    for group,q,a,task in rows:
        b=bucket(group);out['train' if b<5 else 'diag' if b==5 else 'val' if b<8 else 'final'].append((q,a,task))
    assert all(out.values());return out

NAMES=['Ali','Veli','Ece','Mert','Selin','Deniz','Bora','Can','Elif','Ayşe','Ozan','Ekin']
# Turkish names with explicitly verified case forms; apostrophe retained.
ACC=['Ali’yi','Veli’yi','Ece’yi','Mert’i','Selin’i','Deniz’i','Bora’yı','Can’ı','Elif’i','Ayşe’yi','Ozan’ı','Ekin’i']
# ASCII apostrophe instead of typographic normalization for this controlled world.
ACC=[x.replace('’',"'") for x in ACC]

def role_world():
    rows=[]
    for i,j in itertools.permutations(range(len(NAMES)),2):
        # Hold unordered entity pair out, so inverse/template variants do not cross splits.
        g='role:'+':'.join(map(str,sorted((i,j))))
        for v in ('itti','gördü','aradı','bekledi'):
            for s in (f'{NAMES[i]} {ACC[j]} {v}.',f'{ACC[j]} {NAMES[i]} {v}.'):
                rows += [(g,s+' Eylemi yapan kim?',NAMES[i],'role'),(g,s+' Eylem kime yönelik?',NAMES[j],'role')]
    return split(rows)

# Regular nouns, deliberately no consonant-softening cases. Test only explicitly defined forms.
ROOTS=['masa','oda','araba','lamba','bahçe','pencere','kutu','soru','kapı','çanta','kalem','defter','orman','deniz','duvar','cam','yol','ev','göl','köy','gün','kol','el','bal']
def harmony(s):
    v=next(c for c in reversed(s) if c in 'aeıioöuü');return ('a' if v in 'aıou' else 'e'),dict(a='ı',ı='ı',e='i',i='i',o='u',u='u',ö='ü',ü='ü')[v]
def form(r,n,k):
    s=r
    if n=='çoğul':s+='l'+harmony(s)[0]+'r'
    elif n=='benim':s+=('' if s[-1] in 'aeıioöuü' else harmony(s)[1])+'m'
    a,i=harmony(s);v=s[-1] in 'aeıioöuü';d='t' if s[-1] in 'çfhkpsşt' else 'd'
    return s+{'yalın':'','belirtme':('y' if v else '')+i,'yönelme':('y' if v else '')+a,'bulunma':d+a,'ayrılma':d+a+'n'}[k]
def morph_world():
    rows=[]
    for r,n,k in itertools.product(ROOTS,('tekil','çoğul','benim'),('yalın','belirtme','yönelme','bulunma','ayrılma')):
        g=f'morph:{r}:{n}:{k}';a=form(r,n,k)
        rows.extend([(g,f'{r} / {n} / {k}: doğru biçim?',a,'morph'),(g,f'Kök: {r}. Biçim: {n}. Hal: {k}. Sözcüğü yaz.',a,'morph')])
    return split(rows)

# Explicit closed-world fictional catalog. Multiple membership is separate from identity.
CATS={'meyve':['elma','armut','muz','kiraz','erik','üzüm','ayva','şeftali','çilek','incir','nar','dut'], 'alet':['çekiç','pense','testere','matkap','tornavida','makas','anahtar','cetvel','törpü','keser','kürek','balta'], 'içecek':['çay','kahve','ayran','su','süt','limonata','şerbet','kefir','ıhlamur','salep','soda','kakao']}
ATTRS=list(CATS)+['yuvarlak','etiketli','mavi']
def concept_world():
    # Group by word; held-out words have no category labels in training.
    o={k:[] for k in ('train','diag','val','final')};labels={};train_words=[]
    for cat,words in CATS.items():
        for i,w in enumerate(words):
            splitname='train' if i<7 else 'diag' if i==7 else 'val' if i<10 else 'final'
            # Artificial additional attributes are explicitly supplied in the question, not real-world claims.
            attr=[int(cat==c) for c in CATS]+[int(i%2==0),int(i%3==0),int(i%4==0)]
            labels[w]=attr
            if splitname=='train':train_words.append(w)
            # Context states category, allowing held-out word transfer rather than impossible unseen identity lookup.
            q=f'Katalogda {w}, {cat} grubundadır.'
            o[splitname]+=[(q+' Grubu nedir?',cat,'kavram'),(f'{w} bir {cat}. Eksik sözcük: {w} bir ...',cat,'cumle'),(q+f' Nesnenin adı ne?',w,'sohbet')]
            # Distinct additional attribute labels from explicit context.
            s=q+' '+('Yuvarlak.' if attr[3] else 'Yuvarlak değil.')+' '+('Etiketli.' if attr[4] else 'Etiketli değil.')+' '+('Mavi.' if attr[5] else 'Mavi değil.')
            o[splitname].append((s+' Katalog grubu?',cat,'kavram'))
    # Separate compositional relation tasks, with known premises always provided.
    return o,labels

def compose_world():
    rows=[]
    for cat,words in CATS.items():
        for w in words:
            for c2 in CATS:
                for tag in ('A','B','C','D'):
                    # Hold word/tag conjunction out; both premises explicit. No real-world implications.
                    g=f'comp:{w}:{tag}'
                    s=f'Deney kuralı: {w} bir {cat}. Yalnız {c2} grubunun kodu {tag}.'
                    rows.append((g,s+f' {w} için kod {tag} mı?', 'Evet' if cat==c2 else 'Hayır','compose'))
    return split(rows)

# Newly authored exploratory dialogue set, not a human-reviewed benchmark.
FRESH=[
('Bugün çiçeklere su verdim.','Ne güzel, çiçekler suyla canlanır.'),
('Dün akşam komşumla tanıştım.','Tanışmanız nasıl geçti?'),
('Yarın yeni bir defter alacağım.','Ne için kullanacaksın?'),
('Çantamı otobüste unuttum.','Umarım çantanı bulabilirsin.'),
('Bu şarkının sözlerini çok beğendim.','En çok hangi kısmını beğendin?'),
('Kahvemi yanlışlıkla döktüm.','Üzüldüm, umarım üstüne dökülmemiştir.'),
('Bugün güneş doğmadan kalktım.','Oldukça erken kalkmışsın.'),
('Yeni komşum çok sessiz biri.','Henüz pek konuşmadınız mı?'),
('Bu hafta resim yapmaya başladım.','Ne tür resimler yapıyorsun?'),
('Akşam yemeğine misafir gelecek.','Yemek için hazırlık yaptın mı?'),
('Kardeşim bana bir atkı örmüş.','Ne güzel bir hediye!'),
('Dün fırında ekmek yaptık.','Ekmek nasıl oldu?'),
('Bugün hiç dışarı çıkmadım.','Evde nasıl vakit geçirdin?'),
('Penceremi açık unutmuşum.','İçerisi soğumuş olabilir.'),
('Kedim yeni oyuncağını sevmedi.','Başka bir oyuncak denemek ister misin?'),
('Telefonumu şarja takmayı unuttum.','Fırsatın varsa şimdi şarja takabilirsin.'),
('İlk kez bir sergiye katılacağım.','Heyecanlı mısın?'),
('Balkonda küçük bir bahçem var.','Bahçende neler yetiştiriyorsun?'),
('Bu sabah çorba içtim.','Afiyet olsun.'),
('Bugün toplantım iptal edildi.','Şimdi boş vaktin oldu.'),
('Ayakkabılarım yağmurda ıslandı.','Kuruması için havadar bir yere koyabilirsin.'),
('Bir arkadaşım ziyaretime geliyor.','Ne güzel, iyi vakit geçirmenizi dilerim.'),
('Yeni bir dil öğrenmek istiyorum.','Hangi dili öğrenmek istiyorsun?'),
('Bu gece erkenden uyumayı düşünüyorum.','İyi dinlenmeni dilerim.')]

def bridge_world():
    """Membership facts and rule facts supplied separately. Held-out word/rule combination must be composed."""
    out={k:[] for k in ('train','diag','val','final')}
    for c,words in CATS.items():
        for w in words:
            out['train'].append((f'Katalog kaydı: {w} hangi gruba ait?',c,'kavram'))
            out['train'].append((f'Katalog cümlesini tamamla: {w} bir ...',c,'cumle'))
            for rule, mapping in enumerate(itertools.permutations(('A','B','C'))):
                # Rotate group->label mapping independently of word. Entire word/rule conjunction held out.
                cs=list(CATS);rule_text=', '.join(f'{cat}={mapping[i]}' for i,cat in enumerate(cs));a=mapping[cs.index(c)]
                q=f'Deney {rule}: {rule_text}. {w} hangi kutuya girer?'
                b=bucket(f'bridge:{w}:{rule}');k='train' if b<5 else 'diag' if b==5 else 'val' if b<8 else 'final';out[k].append((q,a,'bridge'))
    assert all(out.values());return out
