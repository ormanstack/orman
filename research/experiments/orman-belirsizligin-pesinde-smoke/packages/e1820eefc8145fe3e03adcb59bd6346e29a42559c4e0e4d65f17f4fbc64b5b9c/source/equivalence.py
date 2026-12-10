"""Equivalence over the complete declared hypothesis domain, never environment truth."""
import numpy as np
import hashlib
from class_inference import infer as member_infer, CMAT

def partition(matrix):
 groups={}
 for i,row in enumerate(matrix): groups.setdefault(tuple(row.tolist()),[]).append(i)
 return list(groups.values())
GROUPS=partition(CMAT); REPS=np.array([g[0] for g in GROUPS]); REP={i:g[0] for g in GROUPS for i in g}; MEMBERS={g[0]:g for g in GROUPS}
DOMAIN_HASH=hashlib.sha256(CMAT.astype('<i8').tobytes()).hexdigest()

def full_prior(prior,mode):
 old=np.tile(prior.ravel(),4)/4
 if mode=='sum':return old
 # sim prior = .65*(.8*raw+.2*uniform)+.35*uniform when transfer accepted.
 # Rejected (or exactly uniform) transfer uses class-uniform, not multiplicity-weighted.
 u=np.ones(48)/48
 if np.allclose(old,u,rtol=0,atol=1e-12): transfer=None
 else:
  transfer=np.maximum((old-.48*u)/.52,0);transfer/=transfer.sum()
 out=np.zeros(48)
 for g in GROUPS:
  mass=1/len(GROUPS) if transfer is None else .52*transfer[g].sum()+.48/len(GROUPS)
  # Keep transfer-relative member weights, distribute corrected uniform within class.
  if transfer is None:out[g]=mass/len(g)
  else:out[g]=.52*transfer[g]+.48/(len(GROUPS)*len(g))
 assert np.isclose(out.sum(),1) and np.all(out>0)
 return out

def infer(rows,prior,kind='two',teacher=(),teacher_eta=.05):
 a=member_infer(rows,prior,kind,teacher,teacher_eta=teacher_eta);raw=a['root'].copy();p=np.zeros_like(raw)
 for g in GROUPS:p[g[0]]=raw[g].sum()
 assert np.isclose(p.sum(),1)
 a['root']=p;a['member_posterior']=raw
 return a

def metadata(root,prior):
 g=MEMBERS[REP[int(root)]];w=prior[g];w=w/w.sum()
 # Within an exact equivalence class all likelihoods are equal, hence conditional posterior = conditional prior.
 return dict(members=g,weights=w.tolist(),domain_sha256=DOMAIN_HASH,domain_cells=int(CMAT.shape[1]),scope='declared finite hypothesis domain')

def migrate(state,prior):
 # Preserve the old state/answers; canonical index is only an execution key.
 if state['root'] is not None:
  state['root']=REP[state['root']];state['root_class']=metadata(state['root'],prior)
 for field in ('patches','pending'):
  for c in state[field]:c['root']=REP[c['root']]
 return state

def check():
 assert len(GROUPS)==34 and sum(map(len,GROUPS))==48
 u=full_prior(np.ones((4,3))/12,'balanced');assert all(np.isclose(u[g].sum(),1/34) for g in GROUPS)
 # artificial new distinguishing column, not a learned new language context
 g=next(g for g in GROUPS if len(g)>1); m=np.column_stack((CMAT,np.arange(len(CMAT))));assert len(partition(m))==48
 weights=metadata(g[0],u)['weights'];assert np.isclose(sum(weights),1)
 a=member_infer([],u); b=infer([],u); assert np.allclose(a['prob'],b['prob'])
 assert np.allclose(b['root'][REPS],1/34)
 print('34 classes; prior and marginal invariants passed')
if __name__=='__main__':check()
