"""Train-only lexical baselines; evaluate on dev, never score final.
NumPy only; full batch logistic with L2, deterministic sparse TF-IDF.
"""
import collections,math,re
import numpy as np
from fixtures import VERBS, words, FORMS
NEG={n for _,n,_ in VERBS}

def features(s,kind):
    w=words(s); t=' '.join(w)
    if kind=='word':return w
    if kind=='word_bigram':return w+[' '.join(w[i:i+2]) for i in range(len(w)-1)]
    if kind in ('char','char_position'):
        def grams(x):return [x[i:i+n] for n in range(2,6) for i in range(len(x)-n+1)]
        g=grams(t)
        if kind=='char_position':
            g+=['first:'+x for x in grams(t[:len(t)//2])]+['last:'+x for x in grams(t[len(t)//2:])]
        return g
    raise ValueError(kind)

def matrix(rows,kind,vocab,idf):
    rr=[];cc=[];vv=[]
    for i,r in enumerate(rows):
        counts=collections.Counter(vocab[x] for x in features(r['text'],kind) if x in vocab)
        vals={k:(1+math.log(v))*idf[k] for k,v in counts.items()}; norm=math.sqrt(sum(v*v for v in vals.values())) or 1
        for k,v in vals.items():rr.append(i);cc.append(k);vv.append(v/norm)
    return np.array(rr,dtype=np.int32),np.array(cc,dtype=np.int32),np.array(vv,dtype=np.float64),len(rows)

def logistic(train,dev,kind):
    df=collections.Counter(x for r in train for x in set(features(r['text'],kind)))
    vocab={x:i for i,x in enumerate(sorted(x for x,c in df.items() if c>=2))}
    idf=np.array([math.log((1+len(train))/(1+df[x]))+1 for x in vocab]); n=len(vocab)
    a,b,v,m=matrix(train,kind,vocab,idf); ad,bd,vd,md=matrix(dev,kind,vocab,idf)
    y=np.array([r['label'] for r in train]); w=np.zeros(n); bias=0.
    # Objective mean binary CE + .001/2 ||w||². Fixed 300 steps, lr=5; no dev tuning.
    for _ in range(300):
        z=np.bincount(a,weights=v*w[b],minlength=m)+bias
        e=1/(1+np.exp(-np.clip(z,-40,40)))-y
        w-=5*(np.bincount(b,weights=v*e[a],minlength=n)/m+.001*w); bias-=5*e.mean()
    z=np.bincount(ad,weights=vd*w[bd],minlength=md)+bias
    return (z>=0).astype(int).tolist(),{'vocabulary':n,'iterations':300,'lr':5,'l2':.001}

def rule(text,kind):
    q=re.findall('“([^”]+)”',text)
    if kind=='constant':return 1
    if kind=='any_negative':return int(not any(w in NEG for w in words(text)))
    if kind in ('first_quote','last_quote'):
        return int(q[0 if kind=='first_quote' else -1].split()[-1] not in NEG)
    if kind=='template_rule':
        # Generator-aware grammar oracle, deliberately NOT learned.
        for forms in FORMS.values():
            for pair in forms:
                for form in pair:
                    pattern=re.escape(form).replace(re.escape('{a}'),'“(?P<active>[^”]+)”').replace(re.escape('{b}'),'“[^”]+”')
                    m=re.fullmatch(pattern,text)
                    if m:return int(m.group('active').split()[-1] not in NEG)
        raise ValueError('Unknown template')
    raise ValueError(kind)

def score(rows,pred):
    groups={}
    masks={'all':lambda r:True,'transfer':lambda r:r['axis'] in ('cell','joint')}
    for field in ('axis','family','wrapper','order','verb'):
        for value in sorted({r[field] for r in rows},key=str):masks[f'{field}:{value}']=lambda r,f=field,v=value:r[f]==v
    for axis in sorted({r['axis'] for r in rows}):
        for family in sorted({r['family'] for r in rows if r['axis']==axis}):
            masks[f'axis_family:{axis}:{family}']=lambda r,a=axis,f=family:r['axis']==a and r['family']==f
    for name,fn in masks.items():
        p=collections.defaultdict(list); total=exact=tp=tn=pos=neg=0
        for r,y in zip(rows,pred):
            if not fn(r):continue
            ok=int(r['label']==y); total+=1; exact+=ok; p[r['pair']].append(ok)
            if r['label']:pos+=1;tp+=ok
            else:neg+=1;tn+=ok
        groups[name]={'exact':exact,'total':total,'pair_correct':sum(len(v)==2 and all(v) for v in p.values()),'pair_total':len(p),'positive_correct':tp,'positive_total':pos,'negative_correct':tn,'negative_total':neg,'positive_precision':tp/(tp+neg-tn) if tp+neg-tn else None,'negative_precision':tn/(tn+pos-tp) if tn+pos-tp else None,'positive_recall':tp/pos if pos else None,'negative_recall':tn/neg if neg else None}
    return groups
METHODS=['constant','any_negative','first_quote','last_quote','word','word_bigram','char','char_position','template_rule']
def evaluate(train,dev,method):
    if method in ('word','word_bigram','char','char_position'):pred,meta=logistic(train,dev,method)
    else:pred=[rule(r['text'],method) for r in dev];meta={'kind':'generator_aware_diagnostic' if method=='template_rule' else 'fixed_rule'}
    return {'arm':method,'method':meta,'tests':{'validation':{'groups':score(dev,pred)}},'predictions':[{ 'id':r['id'],'prediction':y} for r,y in zip(dev,pred)]}
