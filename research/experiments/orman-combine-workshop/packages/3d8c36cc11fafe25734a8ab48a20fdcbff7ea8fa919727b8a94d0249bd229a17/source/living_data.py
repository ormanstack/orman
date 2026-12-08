"""2x2: old human lessons mixed into bridge training, split synthetic context.
Only approved training partitions; matched per-position answer count.
"""
import numpy as np
from conversation_data import bank,training as conv_training,triple_training as conv_triple,schedule
ARMS={'HF':'Kontrol · köprü dersleri','T':'Dağıtılmış sentetik konuşma','H':'İki insan ders bankası','HT':'İki banka + dağıtılmış konuşma'}
RATIO={a:2 for a in ARMS}
def is_triple(arm,j):return j%4 in (1,3)
def training(cases,arm):return conv_training(cases,'T' if 'T' in arm else 'HF')
def triple_training(cases,arm):return conv_triple(cases,'T' if 'T' in arm else 'HF')
def human_schedule(bridge,old,base,seed,arm):
    plan=base.copy()
    if arm not in ('H','HT'):return plan
    rng=np.random.default_rng(seed+27839)
    by_count={k:np.array([i for i,r in enumerate(old) if len(r['target'])==k]) for k in (1,2)}
    for row in plan:
        eligible=[j for j,i in enumerate(row) if len(bridge[i]['target']) in by_count]
        for j in rng.choice(eligible,size=min(4,len(eligible)),replace=False):
            row[j]=len(bridge)+rng.choice(by_count[len(bridge[row[j]]['target'])])
    return plan
