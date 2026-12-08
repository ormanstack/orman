"""Only structural turn boundaries are new. No inferred roles, slots or validity labels enter the network."""
import numpy as np
from probe_bank import encode as original_encode, tokens
from bank import W
TURNS=8

def turn_ids(rows):
    out=np.full((len(rows),W),-1,np.int32)
    for i,r in enumerate(rows):
        pos=0
        for j,t in enumerate(r['turns']):
            end=pos+1+len(tokens(t['text']))
            if j>=TURNS or end>W:raise ValueError('turn overflow')
            out[i,pos:end]=j;pos=end
        assert pos==len(r['words'])
    return out

def encode(rows):
    return (*original_encode(rows),turn_ids(rows))
