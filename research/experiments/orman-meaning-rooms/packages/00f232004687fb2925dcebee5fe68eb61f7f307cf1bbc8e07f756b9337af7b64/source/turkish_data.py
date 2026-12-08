"""Matched three-bank replacement schedule. Same human/synthetic/atomic example and answer-slot budget."""
import numpy as np
from living_data import human_schedule as previous_human_schedule,bank,training as previous_training,triple_training as previous_triple,schedule,is_triple as previous_is_triple
ARMS={'H':'Kontrol · iki eski insan bankası','N25':'Yeni insan dersleri · %25','N50':'Yeni insan dersleri · %50','NS50':'Yeni dersler %50 + eski değer cezası'}
RATIO={a:2 for a in ARMS}
def is_triple(arm,j):return previous_is_triple('H',j)
def training(cases,arm):return previous_training(cases,'H')
def triple_training(cases,arm):return previous_triple(cases,'H')
def human_schedule(bridge,old,new,base,seed,arm):
 base=previous_human_schedule(bridge,old,base,seed,'H');plan=base.copy(); prior=bridge+old
 if arm=='H':return plan
 rng=np.random.default_rng(seed+99173)
 by_count={k:np.array([i+len(prior) for i,r in enumerate(new) if len(r['target'])==k]) for k in (1,2,3)}
 count=2 if arm=='N25' else 4
 for row in plan:
  positions=rng.permutation(len(row))[:4]
  replacements=[rng.choice(by_count[len(prior[row[j]]['target'])]) for j in positions]
  for j,v in zip(positions[:count],replacements[:count]):row[j]=v
 return plan
