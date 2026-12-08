"""Auxiliary character reconstruction only. No new semantic labels or morphology rules."""
import numpy as np
from bank import C,VOC
ALPHABET=np.array([VOC[c] for c in 'abcçdefgğhıijklmnoöprsştuüvyz'],dtype=np.int32)
def pools(seed,train_n=4096,test_n=128):
    rng=np.random.default_rng(seed+981732);seen=set();rows=[]
    while len(rows)<train_n+test_n:
        word=tuple(rng.choice(ALPHABET,size=int(rng.integers(4,13))).tolist())
        if word in seen:continue
        seen.add(word);x=np.zeros(C,np.int32);x[:len(word)]=word;rows.append(x)
    arr=np.stack(rows);return arr[:train_n],arr[train_n:]

def aux_batch(pool,rng,batch=8):
    return pool[rng.integers(len(pool),size=(batch,4))]

def right_positions(x):
    """NumPy reference for right-aligned positions; masked padding positions are zero."""
    return np.maximum(np.sum(x!=0,axis=-1,keepdims=True)-1-np.arange(x.shape[-1]),0).astype(np.int32)
