"""Factorial source restriction and boundary supervision, fixed N25 lessons."""
import numpy as np
from turkish_data import bank,training as prior_training,triple_training as prior_triple,schedule,is_triple as prior_is_triple,human_schedule as prior_human
ARMS={'N':'N25 kontrol','M':'Kaynak alanı sınırı','B':'Başlangıç/bitiş öğrenimi','MB':'Kaynak alanı + sınır öğrenimi'}
RATIO={a:2 for a in ARMS}
def training(cases,arm):return prior_training(cases,'N25')
def triple_training(cases,arm):return prior_triple(cases,'N25')
def is_triple(arm,j):return prior_is_triple('N25',j)
def human_schedule(bridge,old,new,base,seed,arm):return prior_human(bridge,old,new,base,seed,'N25')
def source_mask(ij,valid,qmask):
    v=valid & ~np.take_along_axis(qmask,ij[:,:,0],axis=1) & ~np.take_along_axis(qmask,ij[:,:,1],axis=1)
    v[:,0]=True
    return v
