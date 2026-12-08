"""Controlled Turkish composition: no semantic fields are supplied to inference."""
import random,re,unicodedata,string
import numpy as np
from collections import Counter
W=80; C=24; BATCH=8; STEPS=1200; SEEDS=(42,43,44); BANK_SEED=2026120719
ARMS={'pooled':'Tek Bakış','contrast':'Karşıtsal Öğrenme','word':'Sözcük Sözcük','step':'Adım Adım','bridge':'İskele'}
NAMES='Abajur Lambader Avize Fener Lale Sedef Güneş Ayaz Deniz Çınar Atlas Yıldız Kumsal Nil Poyraz Bulut'.split()
NEW_NAMES='Bürgü Naver Tırel Zümek Kavel Yosun Misket Lodos Ilgın Pera Çakıl Yonca Kıvılcım Tanel Rüzgar Ekin'.split()
VALUES=(('salonda','mutfakta','odada','balkonda'),('kırmızı','mavi','yeşil','sarı'),('açık','kapalı'),('büyük','küçük'),('yeni','eski'))
QUERY=(('salondaki','mutfaktaki','odadaki','balkondaki'),VALUES[1],('yanan','sönük'),VALUES[3],VALUES[4])
SOURCE=(VALUES[0],VALUES[1],('yanıyor','sönük'),VALUES[3],VALUES[4])
VOC={c:i+2 for i,c in enumerate(dict.fromkeys(string.ascii_letters+string.digits+'çğıöşüÇĞİÖŞÜâîûÂÎÛ'))}
TOKEN=re.compile(r'[^\W\d_]+',re.UNICODE)
AXES=tuple(range(5)); PAIRS=tuple((a,b) for a in AXES for b in AXES if a<b); UNSEEN_AXIS=(1,2); TRAIN_PAIRS=tuple(p for p in PAIRS if p!=UNSEEN_AXIS)
GROUPS=('single','pair_seen','pair_new','pair_axis','triple','four','five','natural','new_names')
def words(s):return TOKEN.findall(unicodedata.normalize('NFC',s))
def seen_pair(axes,wanted):return tuple(sorted(axes)) in TRAIN_PAIRS and sum(wanted[a] for a in axes)%2==0

def phrase(a,v):
    return (lambda:f'{VALUES[0][v]} bulunan',lambda:f'rengi {VALUES[1][v]} olan',lambda:'yanan' if v==0 else 'sönük olan',lambda:f'boyu {VALUES[3][v]} olan',lambda:f'{VALUES[4][v]} olan')[a]()
def cue(a,v,style):return (VALUES[0][v] if style in ('bridge','explicit','natural') else QUERY[0][v]) if a==0 else QUERY[a][v]
def query(axes,wanted,style):
    # In Turkish 'kırmızı salondaki ışıklar' changes attachment.
    # Compact order therefore keeps the locative modifier first; reversed orders use explicit coordination.
    if style=='compact' and 0 in axes and axes[0]!=0:style='explicit'
    compact=[QUERY[a][wanted[a]] for a in axes]
    ps=[phrase(a,wanted[a]) for a in axes]
    if style=='bridge' and len(axes)==2:q=f'{ps[0]} ışıklardan {ps[1]}ları söyle.' # corrected forms below
    elif style=='natural':q='bizim '+ ' ve '.join(ps)+' ışıklar hangileri acaba?'
    elif style=='explicit':q=' ve '.join(ps)+' ışıkları söyle.'
    else:q=' '.join(compact)+' ışıkları söyle.'
    if style=='bridge' and len(axes)==2:
        # "olanları" / "yananları" is a single word; preserve the cue token for auxiliary labels.
        b=axes[1];v=wanted[b];tail=(lambda:f'{VALUES[0][v]} bulunanları',lambda:f'rengi {VALUES[1][v]} olanları',lambda:'yananları' if v==0 else 'sönük olanları',lambda:f'boyu {VALUES[3][v]} olanları',lambda:f'{VALUES[4][v]} olanları')[b]()
        q=f'{ps[0]} ışıklardan {tail} söyle.'
    cues=[];qw=words(q)
    for j,a in enumerate(axes):
        v=wanted[a];c=cue(a,v,style if style!='bridge' or len(axes)==2 else 'compact')
        if style=='bridge' and len(axes)==2 and j==1 and a==2 and v==0:c='yananları'
        assert qw.count(c)==1,(q,c,qw);cues.append(qw.index(c))
    return q,cues

def row(facts,wanted,axes,style,ident):
    chunks=[]; anchors=[]; at=0
    for j,(name,vals) in enumerate(facts):
        parts=[SOURCE[0][vals[0]],'rengi '+SOURCE[1][vals[1]],SOURCE[2][vals[2]],'boyu '+SOURCE[3][vals[3]],SOURCE[4][vals[4]]]
        random.Random(f'{ident}:{j}').shuffle(parts)
        chunk=name+' '+', '.join(parts)+'.';chunks.append(chunk);anchors.append(at);at+=len(words(chunk))
    if style=='compact' and 0 in axes and axes[0]!=0:style='explicit'
    context=' '.join(chunks);q,cues=query(axes,wanted,style);sw=words(context);qw=words(q);tokens=sw+qw
    assert len(tokens)<=W and all(len(w)<=C for w in tokens)
    gold=[j for j,(_,vs) in zip(anchors,facts) if all(vs[a]==wanted[a] for a in axes)]
    atom=[[j for j,(_,vs) in zip(anchors,facts) if vs[a]==wanted[a]] for a in axes]
    return dict(id=ident,context=context,question=q,words=tokens,source_len=len(sw),anchors=anchors,gold=gold,atomic=atom,cues=[len(sw)+i for i in cues],facts=facts,wanted=wanted,axes=axes,style=style)

def world(rng,axes,wanted,count,names,contrast,base=None):
    if base is None:ns=rng.sample(names,6);targets=set(rng.sample(range(6),count));raw=[[rng.randrange(len(p)) for p in VALUES] for _ in ns]
    else:ns,targets,raw=base
    vals=[v.copy() for v in raw];others=[i for i in range(6) if i not in targets];rng.shuffle(others)
    for i in targets:
        for a in axes:vals[i][a]=wanted[a]
    patterns=[]
    if contrast and len(axes)>1:
        # one-missing witnesses + all-wrong (where room permits); count matched with random arm.
        patterns=[tuple(a!=b for a in axes) for b in axes]+[tuple(False for a in axes)]
    for k,i in enumerate(others):
        bits=patterns[k] if k<len(patterns) else tuple(rng.randrange(2)==1 for a in axes)
        if all(bits):bits=tuple(j!=k%len(axes) for j in range(len(axes)))
        for a,b in zip(axes,bits):vals[i][a]=wanted[a] if b else rng.choice([v for v in range(len(VALUES[a])) if v!=wanted[a]])
    return [(n,tuple(v)) for n,v in zip(ns,vals)],(ns,targets,raw)

def banks():
    rng=random.Random(BANK_SEED);train={'random':[],'contrast':[],'bridge':[]};dev={};held={};worlds=set()
    def key(f):return tuple(sorted(f))
    def choose(axes,kind):
        while True:
            w=tuple(rng.randrange(len(p)) for p in VALUES)
            if kind=='seen' and not seen_pair(axes,w):continue
            if kind=='new' and seen_pair(axes,w):continue
            return w
    for i in range(720):
        axes=(i%5,) if i%2==0 else TRAIN_PAIRS[(i//2)%len(TRAIN_PAIRS)]
        w=choose(axes,'seen' if len(axes)==2 else None);count=(i//(2*5))%3
        while True:
            fr,base=world(rng,axes,w,count,NAMES,False);fc=fr if len(axes)==1 else world(rng,axes,w,count,NAMES,True,base)[0]
            if key(fr) not in worlds and key(fc) not in worlds:break
        worlds.update([key(fr),key(fc)]);axes=tuple(rng.sample(axes,len(axes)))
        style='compact' if (i//2)%2==0 else 'explicit'
        train['random'].append(row(fr,w,axes,style,f'train-{i}'))
        train['contrast'].append(row(fc,w,axes,style,f'train-{i}'))
        train['bridge'].append(row(fc,w,axes,'bridge' if len(axes)==2 else style,f'train-{i}'))
    for split,n,out in [('dev',24,dev),('held',48,held)]:
        for group in GROUPS:
            out[group]=[]
            for i in range(n):
                if group=='single':axes=(i%5,)
                elif group=='pair_axis':axes=UNSEEN_AXIS
                elif group in ('triple','four','five'):axes=tuple(rng.sample(AXES,{'triple':3,'four':4,'five':5}[group]))
                else:axes=TRAIN_PAIRS[i%len(TRAIN_PAIRS)]
                w=choose(axes,'seen' if group=='pair_seen' else 'new' if group in ('pair_new','natural','new_names') else None)
                # Five-condition witness worlds reserve one non-target per condition when possible.
                count=i%3 if len(axes)<5 else i%2
                while True:
                    f,_=world(rng,axes,w,count,NEW_NAMES if group=='new_names' else NAMES,True)
                    if key(f) not in worlds:break
                worlds.add(key(f));axes=tuple(rng.sample(axes,len(axes)));style='natural' if group=='natural' else 'compact' if i%2==0 else 'explicit'
                out[group].append(row(f,w,axes,style,f'{split}-{group}-{i}'))
    return train,dev,held

def validate(data):
    tr,dev,held=data
    assert len(tr['random'])==len(tr['contrast'])==len(tr['bridge'])==720
    for x,y,z in zip(tr['random'],tr['contrast'],tr['bridge']):
        assert x['gold']==y['gold']==z['gold'] and x['axes']==y['axes']==z['axes'] and x['wanted']==y['wanted']==z['wanted'] and y['facts']==z['facts']
        assert len(x['axes'])<=2 and (len(x['axes'])!=2 or seen_pair(x['axes'],x['wanted']))
        if len(y['axes'])==2:
            cells={tuple(v[a]==y['wanted'][a] for a in y['axes']) for _,v in y['facts']};assert {(True,False),(False,True),(False,False)}<=cells
    trainkeys={tuple(sorted(r['facts'])) for rs in tr.values() for r in rs};devkeys={tuple(sorted(r['facts'])) for rs in dev.values() for r in rs};heldkeys={tuple(sorted(r['facts'])) for rs in held.values() for r in rs};assert not trainkeys&devkeys and not trainkeys&heldkeys and not devkeys&heldkeys
    for out in (dev,held):
        assert set(out)==set(GROUPS)
        for g in ('pair_new','natural','new_names','pair_axis'):assert all(not seen_pair(r['axes'],r['wanted']) for r in out[g])
        assert all(len(r['axes'])==k for g,k in [('triple',3),('four',4),('five',5)] for r in out[g])
    for rs in [*tr.values(),*dev.values(),*held.values()]:
        for r in rs:
            assert len(r['cues'])==len(r['axes']) and sorted(r['cues'])==r['cues'];assert all(j>=r['source_len'] for j in r['cues'])
            assert r['gold']==sorted(set.intersection(*(set(a) for a in r['atomic'])))
    return True

def encode(rows):
    n=len(rows);x=np.zeros((n,W,C),np.int32);q=np.zeros((n,W),bool);gold=np.zeros((n,W),np.float32);anchor=gold.copy();cue=gold.copy();atom=np.zeros((n,W,W),np.float32);stepcue=np.zeros((n,5,W),np.float32);stepatom=np.zeros((n,W,5),np.float32);active=np.zeros((n,5),np.float32)
    for i,r in enumerate(rows):
        for j,w in enumerate(r['words']):
            for k,c in enumerate(w):x[i,j,k]=VOC.get(c,1)
        q[i,r['source_len']:len(r['words'])]=True;gold[i,r['gold']]=1;anchor[i,r['anchors']]=1
        for j,(c,aa) in enumerate(zip(r['cues'],r['atomic'])):cue[i,c]=1;atom[i,aa,c]=1;stepcue[i,j,c]=1;stepatom[i,aa,j]=1;active[i,j]=1
    return x,q,gold,anchor,cue,atom,stepcue,stepatom,active

def training_bank(tr,arm):
    if arm=='pooled':return encode(tr['random'])
    if arm=='bridge':return encode(tr['contrast']),encode(tr['bridge'])
    return encode(tr['contrast'])
