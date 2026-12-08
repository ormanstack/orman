"""A preregistered 2×2 experiment, same paired batches for all arms."""
import numpy as np
from night_plan import replay_count
NAT=2700;PRE=480;BATCH=8;SEEDS=(42,43,44);STEPS=3*PRE+NAT+NAT//2
BLOCKS=(('01-dimensions','Anlamın Boyutları',{m:(m,True,2,'base','interleaved') for m in ('Q','L','QC','LC')}),)
TOTAL=sum(len(a)*len(SEEDS) for _,_,a in BLOCKS)
def schedule(seed,ns,nh,human_slots,nat=NAT):
    assert ns%2==0 and BATCH%2==0 and human_slots==2
    sr=np.random.default_rng(seed+4000);hr=np.random.default_rng(seed+5000);out=[]
    for i in range(nat):
        human=i%6 in (2,5)
        if human:ix=hr.integers(nh,size=BATCH)
        else:
            p=sr.integers(ns//2,size=BATCH//2);ix=np.stack([2*p,2*p+1],axis=1).reshape(-1)
        out.append((human,ix))
    return out
