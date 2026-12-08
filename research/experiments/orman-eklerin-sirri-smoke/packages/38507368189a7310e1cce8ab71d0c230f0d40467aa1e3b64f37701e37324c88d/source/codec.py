import collections,re,hashlib
import numpy as np
PAD,BOS,EOS,UNK=0,1,2,3
# BPE merges only within words, never across spaces; counts from training text only.
def learn_bpe(rows,limit=96):
    c=collections.Counter(w for r in rows for w in r['text'].split());w={tuple(k):v for k,v in c.items()};merges=[]
    for _ in range(limit):
        f=collections.Counter()
        for t,n in w.items():
            for p in zip(t,t[1:]):f[p]+=n
        if not f:break
        p=min(f,key=lambda p:(-f[p],p));merges.append(p);nw=collections.Counter()
        for t,n in w.items():nw[tuple(merge(t,p))]+=n
        w=nw
    return merges
def merge(tokens,p):
    out=[];i=0
    while i<len(tokens):
        if i+1<len(tokens) and (tokens[i],tokens[i+1])==p:out.append(''.join(p));i+=2
        else:out.append(tokens[i]);i+=1
    return out
class Codec:
    def __init__(self,train):
        self.merges=learn_bpe(train);base=set(''.join(r['text'] for r in train));base.update('abcçdefgğhıijklmnoöprsştuüvyz');base.update(['<B>','<NOM>','<ACC>','<DAT>']);base.update(''.join(p) for p in self.merges);self.tokens={v:i+4 for i,v in enumerate(sorted(base))};self.context=56
    @property
    def size(self):return len(self.tokens)+4
    def tokenize(self,r,kind):
        if kind=='character':return list(r['text'])
        if kind=='bpe':
            out=[]
            for w in r['text'].split():
                if out:out.append(' ')
                t=list(w)
                for p in self.merges:t=merge(t,p)
                out+=t
            return out
        out=[]
        for (stem,end),(root,case) in zip(r['parts'],r['canonical']):
            out+=(list(stem)+['<B>']+list(end)) if kind=='boundary' else list(root)+[('<NOM>','<ACC>','<DAT>')[case]]
            out.append(' ')
        return out+list(r['verb']+'.')
    def encode(self,rows,kind):
        x=np.zeros((len(rows),self.context),np.int32);l=np.zeros(len(rows),np.int32);y=np.asarray([r['roles'] for r in rows],np.int32);unknown=0
        for i,r in enumerate(rows):
            t=[BOS]+[self.tokens.get(c,UNK) for c in self.tokenize(r,kind)]+[EOS];unknown+=t.count(UNK);assert len(t)<=self.context;x[i,:len(t)]=t;l[i]=len(t)
        return (x,l,y),{'unknown':unknown,'mean_tokens':float(l.mean()),'max_tokens':int(l.max())}
def schedule(rows,steps,batch,seed,curriculum):
    rng=np.random.default_rng(seed);seq=[]
    while len(seq)<steps*batch:seq.extend(rng.permutation(len(rows)).tolist())
    seq=np.array(seq[:steps*batch],np.int32)
    if curriculum:
        # Same exact examples, same final third; first two thirds sorted easy -> hard.
        n=(steps*2//3)*batch;d=np.array([r['difficulty'] for r in rows]);seq[:n]=seq[:n][np.argsort(d[seq[:n]],kind='stable')]
    return seq.reshape(steps,batch)
def hash_order(a):return hashlib.sha256(a.astype('<i4').tobytes()).hexdigest()
