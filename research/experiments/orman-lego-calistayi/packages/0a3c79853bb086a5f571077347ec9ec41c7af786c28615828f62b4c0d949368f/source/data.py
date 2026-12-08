import hashlib,unicodedata
import numpy as np
PAD,BOS,EOS,UNK=0,1,2,3

def normalize(s):return unicodedata.normalize('NFC',s.translate(str.maketrans({'I':'ı','İ':'i'})).lower())
class Codec:
    def __init__(self,train,context=160):
        self.context=context; self.tokens={c:i+4 for i,c in enumerate(sorted(set(''.join(normalize(r['text']) for r in train))))}
    def encode(self,rows):
        x=np.zeros((len(rows),self.context),dtype=np.int32);l=np.empty(len(rows),dtype=np.int32);y=np.array([r['label'] for r in rows],dtype=np.int32);unknown=0;chars=0
        for i,r in enumerate(rows):
            t=[self.tokens.get(c,UNK) for c in normalize(r['text'])];unknown+=t.count(UNK);chars+=len(t);t=[BOS]+t+[EOS]
            if len(t)>self.context:raise ValueError('Context overflow; no truncation permitted')
            x[i,:len(t)]=t;l[i]=len(t)
        return (x,l,y),{'unknown':unknown,'characters':chars,'max_length':int(l.max())}
    @property
    def size(self):return len(self.tokens)+4

def order(n,steps,batch,seed):
    rng=np.random.default_rng(seed);v=[]
    while len(v)<steps*batch:v.extend(rng.permutation(n).tolist())
    return np.array(v[:steps*batch],dtype=np.int32).reshape(steps,batch)

def order_hash(x):return hashlib.sha256(x.astype('<i4').tobytes()).hexdigest()

def summary(history,threshold=.9):
    a=[(h['step'],h['macro_pair_accuracy']) for h in history]; area=sum((b[0]-c[0])*(b[1]+c[1])/2 for c,b in zip(a,a[1:]));duration=a[-1][0]-a[0][0]
    stable=None
    # At least three measured points at or above threshold, through final step.
    for i,(s,v) in enumerate(a):
        if len(a)-i>=3 and all(p>=threshold for _,p in a[i:]):stable=s;break
    return {'normalized_auc':area/duration if duration else None,'stable_threshold':threshold,'stable_step':stable,'last_macro_pair_accuracy':a[-1][1]}
