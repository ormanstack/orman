import itertools,random
from oldworlds import form,ROOTS,CATS
from tokenizer import CharacterTokenizer,BPETokenizer
from collections import Counter
NAMES=['Barış','Derya','Aslı','Cem','İrem','Burak','Seda','Onur','Ece','Mert','Bora','Can']
GEN=["Barış'ın","Derya'nın","Aslı'nın","Cem'in","İrem'in","Burak'ın","Seda'nın","Onur'un","Ece'nin","Mert'in","Bora'nın","Can'ın"]
ACC=["Barış'ı","Derya'yı","Aslı'yı","Cem'i","İrem'i","Burak'ı","Seda'yı","Onur'u","Ece'yi","Mert'i","Bora'yı","Can'ı"]
def bridge():
    pairs=list(itertools.combinations(range(len(NAMES)),2));random.Random(20261211).shuffle(pairs)
    out={s:[[] for _ in range(4)] for s in ('train','val','final')}
    for k,g in enumerate(pairs):
        s='train' if k<42 else 'val' if k<54 else 'final'
        for i,j in (g,g[::-1]):
            a,b=NAMES[i],NAMES[j];aa,bb=ACC[i],ACC[j]
            verbs={'train':('aradı','bekledi'),'val':('çağırdı','selamladı'),'final':('ziyaret etti','gördü')}[s]
            for v in verbs:
                statements=[f'{bb} {a} {v}.',f'Dün okulun önünde {a} sessizce {bb} {v}.',f'{GEN[i]} kardeşi {GEN[j]} kardeşini {v}.',f'Sen: Dün {bb} {a} {v}. Ahraz: Anladım. Sen:']
                qs=[('Yapan kim?','Eylem kime yönelik?'),('Bunu kim yaptı?','Kime yönelikti?'),('Eylemi yapan kimin kardeşi?','Eylem kimin kardeşine yönelik?'),('Peki bunu yapan kimdi?','Peki eylem kime yönelikti?')]
                if s=='final':qs=[('Eylemin öznesi kim?','Eylemin nesnesi kim?'),('Bu işi yapan kimdi?','Bu iş kime yönelikti?'),('Kimin kardeşi eylemin öznesiydi?','Kimin kardeşi eylemin nesnesiydi?'),('Kim yapmıştı?','Kime yönelikmiş?')]
                alternate=[f'{a} {bb} {v}.',f'Dün okulun önünde {bb} sessizce {a} {v}.',f'{GEN[j]} kardeşini {GEN[i]} kardeşi {v}.',f'Sen: Dün {a} {bb} {v}. Ahraz: Anladım. Sen:']
                for w,(st,(q1,q2)) in enumerate(zip(statements,qs)):
                    for st in (st,alternate[w]):
                        out[s][w].extend([(st+' '+q1,a,b,st+' '+q2),(st+' '+q2,b,a,st+' '+q1)])
    return out

def morphology():
    # All roots regular under the explicitly constrained surface generator; exceptions reserved for future human validation.
    roots=ROOTS+['sahil','nehir'] # nehir has vowel deletion in some forms: exclude it below
    roots=[r for r in roots if r not in ('nehir','sahil')]+['limon','fidan','salon','tavan','kavanoz','bilezik']
    roots.remove('bilezik') # softening not modeled
    out={k:[] for k in ('train','val','final_combo','final_root')}
    for i,r in enumerate(roots):
        for j,(n,k) in enumerate(itertools.product(('tekil','çoğul','benim'),('yalın','belirtme','yönelme','bulunma','ayrılma'))):
            # hold whole roots separately and rotate held combinations among seen roots
            split='final_root' if i>=24 else ('val' if (i+j)%5==0 else 'final_combo' if (i+j)%5==1 else 'train')
            a=form(r,n,k);q=f'{r} / {n} / {k}: doğru biçim?'
            opts=list(dict.fromkeys(form(r,nn,kk) for nn,kk in itertools.product(('tekil','çoğul','benim'),('yalın','belirtme','yönelme','bulunma','ayrılma')) if form(r,nn,kk)!=a))
            random.Random(i*100+j).shuffle(opts);out[split].append((q,a,opts[:5]))
    return out

def short_fit(rows,cap=895):
    import re
    base=CharacterTokenizer();words=Counter(w for r in rows for s in r[:2] for w in re.findall(r'\S+',s));seq=[(list(w),n) for w,n in sorted(words.items())];seen=set(base.tokens);merges=[]
    for _ in range(cap-base.vocab_size()):
        counts=Counter()
        for s,n in seq:
            for a,b in zip(s,s[1:]):
                if len(a+b)<=3 and a+b not in seen:counts[a,b]+=n
        if not counts:break
        a,b=min(counts,key=lambda x:(-counts[x],x))
        if counts[a,b]<2:break
        merges.append((a,b));seen.add(a+b);seq=[(BPETokenizer.apply(s,a,b),n) for s,n in seq]
    return BPETokenizer(merges)

def facts(structured=False):
    # Fictional facts; labels randomly assigned, no inference without teaching.
    rng=random.Random(4421);labels=['mavi','sarı','yeşil','kırmızı'];out=[];group_labels=(labels*5)[:18];rng.shuffle(group_labels)
    for i in range(144):
        name=f'Zer{i:03d}';a=labels[rng.randrange(4)] if not structured else group_labels[i%18];name=name if not structured else f'G{i%18:02d}-{name}';out.append(dict(id=i,a=a,train=f'{name} nesnesinin deney rengi nedir?',diag=f'Deney kaydında {name} hangi renkte?',val=f'{name} için kayıtlı renk ne?',final=f'Hayali katalogda {name} nesnesine hangi renk atanmış?'))
    return out

def composition():
    # Separate skill examples; joint held-out triples use explicit premises and answer choice.
    train={'role':[],'category':[],'rule':[]};out={'val':[],'final':[]}
    words=[(w,c) for c,ws in CATS.items() for w in ws]
    for i,(w,c) in enumerate(words):
        train['category'].append((f'{w} hangi gruba ait?',c))
    for c in CATS:
        code=str(list(CATS).index(c)+1)
        train['rule'] += [(f'Deneyde {c} grubunun kodu ne?',code),(f'{c} grubu hangi sayıyla gösterilir?',code)]
    for i,(w,c) in enumerate(words):
        j=(i+1)%len(words);w2,c2=words[j]
        if c==c2:j=(i+12)%len(words);w2,c2=words[j]
        for a,b in [('Ece','Mert'),('Bora','Can')]:
            for x in (0,1):
                q=f'{a} {w} taşıdı, {b} {w2} taşıdı. {a if x==0 else b} hangi grubun koduna sahip nesneyi taşıdı? Kodu yaz.';r=(q,str(list(CATS).index(c if x==0 else c2)+1),str(list(CATS).index(c2 if x==0 else c)+1))
                out['val' if i%3==0 else 'final'].append(r)
    return train,out


def leverage():
    # One verified original fact per fictional object. Derived training formats contain no additional fact.
    rows=[];rng=random.Random(79021)
    for i in range(24):
        n=f'Pera{i:02d}';a=rng.choice(['mavi','sarı','yeşil','kırmızı'])
        original=(f'{n} nesnesinin rengi nedir?',a)
        derived=[(f'Katalog kaydı: {n} nesnesi {a}. Eksik renk: {n} ...',a),(f'{n} nesnesi hangi renkle etiketlendi?',a),(f'{n} nesnesinin rengini tamamla:',a)]
        templates=['{n} hangi renkte?', 'Kayıtlarda {n} için hangi renk var?', '{n} nesnesi ne renk?', 'Renk kaydı: {n} = ?', 'Renk sorusu: {n}.', 'Hayali nesne {n} hangi renge sahip?', 'Kataloğa göre {n} ne renk?', 'Peki {n} için kayıtlı renk hangisi?', 'Sen: {n} nesnesini soruyorum. Ahraz: Anladım. Sen: Rengi ne?', '{n} nesnesine hangi renk atanmış?', 'Bana {n} nesnesinin rengini söyle.', '{n} için renk bilgisini yaz.']
        tests=[dict(id=i*12+j,a=a,final=q.format(n=n)) for j,q in enumerate(templates)]
        rows.append(dict(id=i,original=original,derived=derived,tests=tests))
    return rows
