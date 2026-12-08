"""Controlled synthetic lab only. Templates based on linguist's proposal; not Grow data."""
import itertools as it, random, re, hashlib
import numpy as np
from bank import W,C,VOC
LEX={
 'renk':(('Kutu Top Kalem Çanta Gömlek Bardak','mavi sarı yeşil kırmızı beyaz siyah'),('Zarf Dosya Vazo Balon Perde Halı','mor gri pembe turuncu lila bordo')),
 'sayı':(('Kalem Kitap Defter Ekmek Süt Top','5 8 10 12 15 20'),('Silgi Dergi Cetvel Kupa Yastık Kemer','7 9 13 17 23 29')),
 'yer':(('Ali Veli Ece Can Seda Mert',"Ankara'da İzmir'de Bursa'da Konya'da Sivas'ta Rize'de"),('Berk Duru Ozan Ela Arda Cem',"Edirne'de Aydın'da Ordu'da Van'da Sinop'ta Muğla'da")),
 'simgesel':(('Taka Bira Foma Neka Pira Ruka','luma sora neva tima pova rina'),('Daka Vira Goma Seka Mipa Tura','kuma zora leva bima tova sina'))}
DOMAINS=('renk','sayı','yer'); STAGE_NAMES=('Bağlama','Ayırma','Tanıma','Güncelleme','Koruma')

def lex(d,novel=False):return tuple(s.split() for s in LEX[d][int(novel)])
def statement(d,o,v,update=False):
    if d=='sayı':return f'{o} {v} lira'+(' oldu.' if update else '.')
    if d=='yer':
        # Use a locative state assertion, no inference about surface inflection.
        return f'{o} {v}'+(' artık.' if update else '.')
    return f'{o} {v}'+(' oldu.' if update else '.')
def question(d,o):return f'{o} '+{'renk':'ne renk?','sayı':'kaç lira?','yer':'nerede?','simgesel':'ne?'}[d]
def row(s,d,group,pair,clauses,q,answer,kind):
    return dict(stage=s,domain=d,group=group,pair=pair,clauses=clauses,question=q,answer=answer,kind=kind)
def variants(s,d,group,key):
    a,b,x,y,z=key; p=f'{s}/{d}/{group}/'+','.join(key); f=lambda o,v,u=False:statement(d,o,v,u); q=lambda o:question(d,o)
    def r(cs,query,ans,kind):return row(s,d,group,p+'/'+kind,cs,query,ans,kind)
    if s==1:return [r([f(a,x)],q(a),x,'single')]
    if s==2:return [r([f(a,x),f(b,y)],q(a),x,'swap'),r([f(a,y),f(b,x)],q(a),y,'swap'),r([f(b,y),f(a,x)],q(a),x,'order'),r([f(a,x),f(b,y)],q(a),x,'order'),r([f(a,x),f(b,y)],q(b),y,'other')]
    if s==3:
        out=[r([f(a,x),f(b,y)],q('İlki'),x,'ordinal'),r([f(b,y),f(a,x)],q('İlki'),y,'ordinal')]
        if d=='renk':
            out += [r([f(a,x),f(b,y)],f'{y.capitalize()} olan ne?',b,'reverse'),r([f(a,y),f(b,x)],f'{y.capitalize()} olan ne?',a,'reverse')]
            # Two properties, same entity. Numeric value from corresponding lexical bank.
            n=lex('sayı',group=='new_words')[1][sum(ord(c) for c in z)%6]
            cs=[f(a,x),statement('sayı',a,n)]
            out += [r(cs,q(a),x,'property'),r(cs,question('sayı',a),n,'property')]
        return out
    if s==4:
        out=[r([f(a,x),f(a,y,True)],q(a),y,'update'),r([f(a,y),f(a,x,True)],q(a),x,'update')]
        if d in ('renk','sayı'):
            second=f'Hayır, {y}'+(' lira.' if d=='sayı' else '.')
            out += [r([f(a,x),second],q(a),y,'implicit')]
        if d=='renk':
            # Closed micro-world: denying a different color leaves the asserted color unchanged.
            out += [r([f(a,x),f(a,y,True)],q(a),y,'operator'),r([f(a,x),f'{a} {y} değil.'],q(a),x,'operator')]
        return out
    if s==5:
        cs=[f(a,x),f(b,y)]
        out=[r(cs+[f(b,z,True)],q(a),x,'target'),r(cs+[f(a,z,True)],q(a),z,'target'),r(cs+[f(b,z,True)],q(b),z,'changed'),r(cs+[f(a,z,True)],q(b),y,'changed'),r(cs+[f(b,z,True)],q(a),x,'order'),r(cs[::-1]+[f(b,z,True)],q(a),x,'order')]
        if d=='renk':out += [r(cs+[f(b,z,True)],q(a),x,'scope'),r(cs+[f'İkisi de {z} oldu.'],q(a),z,'scope')]
        return out
    raise ValueError(s)

def keys(s,d,novel):
    os,vs=lex(d,novel)
    if s==1:return [(a,'',x,'','') for a in os for x in vs]
    if s==4:return [(a,'',x,y,'') for a in os for x,y in it.combinations(vs,2)]
    return [(a,b,x,y,z) for a,b in it.combinations(os,2) for x,y,z in it.permutations(vs,3) if (s==5 or vs.index(z)==next(i for i,v in enumerate(vs) if v not in (x,y))) and vs.index(x)<vs.index(y)]

def dedupe(rows):
    seen={};out=[]
    for r in rows:
        k=identity(r)
        if k in seen:
            assert seen[k]==r['answer'],(r,seen[k]);continue
        seen[k]=r['answer'];out.append(r)
    return out

def identity(r):return (' '.join(r['clauses']),r['question'])
def make_bank():
    # Group splits BEFORE expansion; avoid overlap across splits even when variants coincide.
    rng=random.Random(1907); result={}
    for s in range(1,6):
        tr=[];tests={k:[] for k in ('new_combinations','new_words','domain_transfer','nonce')}
        for d in DOMAINS:
            ks=keys(s,d,False);rng.shuffle(ks)
            # Stage 5 never trains price; familiar price seen in stages 1–4.
            held=s==5 and d=='sayı'
            testgroup='domain_transfer' if held else 'new_combinations'
            validation=[];blocked=set(); all_train=[]; target_groups=12 if s==1 else 16
            for key in ks:
                vr=variants(s,d,testgroup,key);ids={identity(r) for r in vr}
                if ids&blocked:continue
                validation.extend(vr);blocked.update(ids)
                if len({r['pair'].rsplit('/',1)[0] for r in validation})>=target_groups:break
            tests[testgroup]+=validation
            if not held:
                for key in ks:
                    vr=variants(s,d,'train',key)
                    if {identity(r) for r in vr}&blocked:continue
                    all_train.extend(vr)
                    if len(dedupe(all_train))>=(24 if s==1 else 160):break
                tr+=dedupe(all_train)
            novel=keys(s,d,True);rng.shuffle(novel)
            vv=[];seen=set()
            for key in novel:
                vr=variants(s,d,'new_words',key); ids={identity(r) for r in vr}
                if ids&seen:continue
                vv+=vr;seen.update(ids)
                if len({r['pair'].rsplit('/',1)[0] for r in vv})>= (8 if s==1 else 10):break
            tests['new_words']+=vv
        if s in (2,5):
            ks=keys(s,'simgesel',True);rng.shuffle(ks);seen=set()
            for key in ks:
                vr=variants(s,'simgesel','nonce',key);ids={identity(r) for r in vr}
                if ids&seen:continue
                tests['nonce']+=vr;seen.update(ids)
                if len({r['pair'].rsplit('/',1)[0] for r in tests['nonce']})>=8:break
        # Pair lists retain repeated same question across different contrast types, deliberately;
        # row counts therefore include duplicate diagnostic presentations (report unique counts too).
        result[s]=(dedupe(tr),tests)
    return result

TOKEN=re.compile(r"\d+|[^\W\d_]+(?:['’][^\W\d_]+)?|[^\s]",re.UNICODE)
def tokenize(t):return TOKEN.findall(t)
def norm(w):return w.replace('İ','i').replace('I','ı').lower()
def encode(rows):
    n=len(rows);x=np.zeros((n,W,C),np.int32);qm=np.zeros((n,W),bool);mask=np.zeros((n,W),bool);y=np.zeros((n,W),bool);words=[]
    for i,r in enumerate(rows):
        history=tokenize(' '.join(r['clauses'])); q=tokenize(r['question']); ww=history+q;words.append(ww)
        assert len(ww)<=W and max(map(len,ww))<=C,(r,ww)
        qm[i,len(history):len(ww)]=True
        for j,w in enumerate(ww):
            for k,c in enumerate(w):
                assert c in VOC,c
                x[i,j,k]=VOC[c]
            mask[i,j]=j<len(history) and w not in '.?!,'
            y[i,j]=mask[i,j] and norm(w)==norm(r['answer'])
        assert y[i].any(),r
    return (x,qm,mask,y),words

def validate(bank):
    counts={};all_train=[];all_test=[]
    for s,(tr,tests) in bank.items():
        assert tr and tests['new_combinations'] and tests['new_words'];assert len(tr)==len({identity(r) for r in tr})
        all_train+=tr; all_test+=sum(tests.values(),[])
        if s==5:assert all(r['domain']!='sayı' for r in tr) and all(r['domain']=='sayı' for r in tests['domain_transfer'])
        encode(tr+sum(tests.values(),[]))
        counts[s]={'train':len(tr),'test':{g:len(rs) for g,rs in tests.items()},'unique_test':len({identity(r) for r in sum(tests.values(),[])})}
    # Cross-stage overlap in question/context forbidden for test; remove from training all stages.
    assert not ({identity(r) for r in all_train}&{identity(r) for r in all_test})
    return counts

def bank():
    data=make_bank(); blocked={identity(r) for _,tests in data.values() for rs in tests.values() for r in rs}
    return {s:([r for r in tr if identity(r) not in blocked],tests) for s,(tr,tests) in data.items()}
if __name__=='__main__':print(validate(bank()))
