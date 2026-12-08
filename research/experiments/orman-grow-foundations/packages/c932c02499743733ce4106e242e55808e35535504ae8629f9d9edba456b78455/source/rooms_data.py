"""Same three-feature worlds, all three arms use the active bank unchanged."""
import numpy as np
from meaning_balance_data import banks as balance_banks, validate as validate_balance
from goal_data import training_arrays
ARMS={'shared':'Ortak Oda','separate':'Ayrı Odalar','learned':'Akıllı Odalar'}
SEEDS=(42,43,44);STEPS=3000;BATCH=8

def routes(rows):
    # Oracle axis mask only consumed by the explicit guided control.
    out=np.zeros((len(rows),3),np.float32)
    for i,r in enumerate(rows):out[i,list(r['axes'])]=1./len(r['axes'])
    return out

def banks():
    data=balance_banks();validate_balance(data)
    tr,dev,held=data
    return tr['active'],dev['active'],held['active']

def validate(data):
    tr,dev,held=data
    assert len(tr)==576 and all(len(r['axes'])==1 for r in tr)
    assert all(len(v)==72 for v in held.values())
    assert all(len(v)==36 for v in dev.values())
    assert set(held)==set(dev)=={'color','location','status','pair','triple','new_names','new_colors'}
    for rows in (tr,*dev.values(),*held.values()):
        r=routes(rows);assert np.allclose(r.sum(axis=1),1)
    return True
