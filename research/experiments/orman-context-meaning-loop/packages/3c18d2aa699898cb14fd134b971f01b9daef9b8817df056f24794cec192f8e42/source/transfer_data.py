import numpy as np
from probe_bank import load,encode,tokens
from atom_bank import bank,validate,encode as atom_encode,identity

def natural_data():
    rs=load();tr=[r for r in rs if r['id'].startswith('E') and not r['hold']];te=[r for r in rs if r['id'].startswith('D') and not r['hold']]
    assert len(tr)==79 and len(te)==32
    return tr,te

def natural_arrays(rows):
    x,ij,v,y,_,slots=encode(rows);q=np.zeros(x.shape[:2],bool)
    for i,r in enumerate(rows):
        t=r['turns'][-1];assert t['role']=='user',r['id'];n=len(tokens(t['text']));assert n>0
        q[i,len(r['words'])-n:len(r['words'])]=True
    return x,ij,v,q,y,slots

def atom_data():
    data=bank();validate(data)
    # Only prior synthetic training partitions, never their held-out questions.
    return {k:data[k][0] for k in (2,4,5)}

def atom_arrays(rows):
    (x,q,m,y),_=atom_encode(rows)
    assert not x[:,24:,:].any() and not x[:,:,16:].any()
    return x[:,:24,:16].copy(),q[:,:24].copy(),m[:,:24].copy(),y[:,:24].copy(),m[:,:24].copy()
