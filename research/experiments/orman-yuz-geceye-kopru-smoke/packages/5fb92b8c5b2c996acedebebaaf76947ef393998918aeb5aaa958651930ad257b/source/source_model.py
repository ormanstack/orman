"""Exact shared-source categorical likelihood on a finite noise grid.
Source id and copy id are distinct. No regime or truth labels enter inference.
"""
from sparse_previous import R,W
from durability import *
GRID=np.array([.06,.12,.30]); GW=np.array([.20,.65,.15]); NS=3
ETAS=np.array(list(itertools.product(GRID,repeat=NS)))
EW=np.prod(np.array(list(itertools.product(GW,repeat=NS))),axis=1)
RG=np.r_[0.,R]; RW=np.r_[.9,.1*W]
IX=[np.flatnonzero(F==f) for f in range(4)]

def clean_rows(rows):
 out={}
 for i,y,s,e in rows:
  key=(s,e)
  if key in out and out[key]!=(i,y,s,e):raise ValueError('conflicting copy ID')
  out[key]=(i,y,s,e)
 return list(out.values())

def observed_counts(rows):
 c=np.zeros((NS,96,8),int)
 for i,y,s,e in clean_rows(rows):c[s,i,y]+=1
 return c

def old_rows(rows):return [(i,y,s*100000+e) for i,y,s,e in rows]

def infer_sources(rows,prior,learn,alt_only):
 c=observed_counts(rows); n=c.sum(2)
 etas=ETAS if learn else np.full((1,NS),.12); ew=EW if learn else np.ones(1)
 # Keep per-configuration normalizers: dropping these would bias source inference.
 logL=np.einsum('ks,scv->kcv',np.log(1-etas+etas/8),c)+np.einsum('ks,scv->kcv',np.log(etas/8),n[:,:,None]-c)
 shifts=logL.max(2); L=np.exp(logL-shifts[:,:,None]); base=L[:,np.arange(96)[None,:],CMAT]; allL=L.sum(2)
 alt=(allL[:,None,:]-base)/7 if alt_only else np.broadcast_to(allL[:,None,:]/8,base.shape)
 alt=np.maximum(alt,1e-300); logm=[]; cond=[]
 for ix in IX:
  b=base[:,:,None,ix]; a=alt[:,:,None,ix]; g=RG[None,None,:,None]; v=(1-g)*b+g*a
  l=np.log(v).sum(3)+np.log(RW)[None,None,:]; mx=l.max(2); m=mx+np.log(np.exp(l-mx[:,:,None]).sum(2));logm.append(m);cond.append(np.exp(l-m[:,:,None]))
 joint=np.log(ew)[:,None]+shifts.sum(1)[:,None]+np.log(np.tile(prior.ravel(),4)/4)[None,:]+np.sum(logm,axis=0); post=normalize(joint); p=post.sum(0); eta_post=post.sum(1); pred=np.zeros((96,8)); cell=np.zeros(96); dirty=[];rho=[]
 for f,ix in enumerate(IX):
  hp=post[:,:,None]*cond[f];dirty.append(float(hp[:,:,1:].sum()));rho.append(float((hp*RG[None,None,:]).sum())); b=base[:,:,None,ix];a=alt[:,:,None,ix];g=RG[None,None,:,None];v=(1-g)*b+g*a
  # Separate mixture weights from true outcome. Uniform slab permits the baseline outcome; alternate slab excludes it.
  wb=hp[:,:,:,None]*(1-g)/v; wa=hp[:,:,:,None]*g/v/(7 if alt_only else 8)
  bm=wb.sum(2)*base[:,:,ix]; am=wa.sum(2)
  for y in range(8):
   eq=CMAT[:,ix]==y
   pred[ix,y]=np.einsum('khc,hc->c',bm,eq)+np.einsum('khc,kc->c',am*(~eq)[None,:,:] if alt_only else am,L[:,ix,y])
  cell[ix]=np.einsum('khc,khc->c',am,(allL[:,None,ix]-base[:,:,ix]))
 assert np.allclose(pred.sum(1),1,atol=1e-8) and np.all((cell>=-1e-8)&(cell<=1+1e-8))
 return p,np.array(dirty),np.array(rho),cell,pred,eta_post@etas

# New experiment: real shared source classes inside the simulator, randomized identity.
# The schedule is fixed before drawing reports, same budget per arm.
def shared_trace(seed,pool,truth,reg):
 r=np.random.default_rng(seed); order=r.permutation(pool).tolist(); rates=np.full(NS,.22 if reg=='noisy' else .04)
 if reg in ('echo','echo_offgrid','echo_rare'):
  rates[int(r.integers(NS))]=.30 if reg=='echo' else .34 if reg=='echo_offgrid' else .24
 # Balanced source allocation on each form; random order avoids identity hints.
 assigned={}
 for f in range(4):
  ids=[i for i in order if F[i]==f]; ss=r.permutation(np.tile(np.arange(NS),len(ids)//NS))
  assigned.update(zip(ids,ss.tolist()))
 rows=[]; first={}
 def observe(i,s):
  y=int(r.integers(8)) if r.random()<rates[s] else int(truth[i]);return (i,y,int(s),len(rows))
 for i in order:
  row=observe(i,assigned[i]);rows.append(row);first[i]=row
 # 12 repeats: 3 per form, one copy in Echo-like worlds, two cross-source confirmations.
 repeats=[]
 for f in range(4):repeats.extend(r.choice([i for i in order if F[i]==f],3,replace=False).tolist())
 for j,i in enumerate(repeats):
  if reg.startswith('echo') and j%3==0:rows.append(first[i])
  else:rows.append(observe(i,int(r.choice([s for s in range(NS) if s!=assigned[i]]))))
 assert len(rows)==60 and all(i in pool for i,y,s,e in rows)
 return rows,rates
