"""Independent fast-weight test. Fixed feature map, no meta-training.
Predict held-out mixtures of primitive keys in two tasks; compare local update, ridge and retrieval.
"""
import numpy as np
ARMS=['delta-shared','delta-separate','outer-shared','ridge-shared','ridge-separate','nearest-shared']
CHECK=[2,4,8,16,32]
K=12;Y=8

def make(seed,dim,corr,noise,relation):
 rng=np.random.default_rng(seed);base=rng.normal(size=(K,dim));base/=np.linalg.norm(base,axis=1,keepdims=True);common=rng.normal(size=dim);common/=np.linalg.norm(common);base=np.sqrt(1-corr)*base+np.sqrt(corr)*common;base/=np.linalg.norm(base,axis=1,keepdims=True)
 A=rng.normal(size=(K,Y));B=A.copy() if relation=='same' else rng.normal(size=(K,Y));
 # Training mixtures and test mixtures disjoint by pair, all possible primitives covered only eventually.
 pairs=np.array([(i,j) for i in range(K) for j in range(i+1,K)]);pairs=pairs[rng.permutation(len(pairs))];p_train,p_test=pairs[:34],pairs[34:];
 def vectors(p,one=False):
  x=np.zeros((len(p),K));x[np.arange(len(p)),p[:,0]]=1/np.sqrt(2);x[np.arange(len(p)),p[:,1]]=1/np.sqrt(2);return x
 coeff=vectors(p_train);coeff_test=vectors(p_test);train=[];target=[];test=[];truth=[]
 for a in (A,B):
  order=rng.permutation(len(coeff))[:32];c=coeff[order];k=c@base;v=c@a;train.append(k);target.append(v+rng.normal(scale=noise,size=v.shape));test.append(coeff_test@base);truth.append(coeff_test@a)
 return dict(train=train,target=target,test=test,truth=truth,train_pairs=p_train.tolist(),test_pairs=p_test.tolist())

def measure(p,y):
 return dict(correct=int(((p>=0)==(y>=0)).sum()),total=y.size,nmse=float(np.sum((p-y)**2)/max(np.sum(y*y),1e-12)),predictions=p.tolist())
def fit(x,arm):
 separate='separate' in arm;d=x['train'][0].shape[1];W=[np.zeros((d,Y)),np.zeros((d,Y))];X=[[],[]];V=[[],[]];rows=[];sizes=[]
 def predict(k,t):
  slot=t if separate else 0
  if arm.startswith('ridge'):
   return k@W[slot]
  if arm.startswith('nearest'):
   if not X[slot]:return np.zeros((len(k),Y))
   a=np.asarray(X[slot]);z=(k@a.T)/(np.linalg.norm(k,axis=1,keepdims=True)*np.maximum(np.linalg.norm(a,axis=1),1e-12));return np.asarray(V[slot])[z.argmax(1)]
  return k@W[slot]
 for t in range(2):
  slot=t if separate else 0
  for i,(k,v) in enumerate(zip(x['train'][t],x['target'][t]),1):
   if arm.startswith('delta'):W[slot]+=.8*np.outer(k,v-k@W[slot])/max(k@k,1e-12)
   elif arm.startswith('outer'):W[slot]+=np.outer(k,v)/max(k@k,1e-12)
   else:X[slot].append(k);V[slot].append(v)
   if i in CHECK:
    if arm.startswith('ridge'):
     a=np.array(X[slot]);b=np.array(V[slot]);W[slot]=a.T@np.linalg.solve(a@a.T+.1*np.eye(len(a)),b)
    row=dict(task=t,budget=i,old=measure(predict(x['test'][0],0),x['truth'][0]),new=measure(predict(x['test'][1],1),x['truth'][1]));rows.append(row)
 # Remove support: ridge weights already fitted; delta/outer have no stored examples.
 before=[predict(x['test'][t],t) for t in range(2)];train_bytes=sum(np.array(a).nbytes+np.array(b).nbytes for a,b in zip(X,V));param_bytes=sum(w.nbytes for w in W[:2 if separate else 1]) if not arm.startswith('nearest') else 0
 X=[[],[]];V=[[],[]];after=[predict(x['test'][t],t) for t in range(2)];return dict(rows=rows,retained_identical=[bool(np.array_equal(a,b)) for a,b in zip(before,after)],param_bytes=param_bytes,support_bytes_before_removal=train_bytes,after_removal=[measure(a,y) for a,y in zip(after,x['truth'])])
def world(seed,scenario,progress=lambda x:None):
 dim,corr,noise,rel=scenario;x=make(seed,dim,corr,noise,rel);r=dict(data=dict(truth=[y.tolist() for y in x['truth']],train_pairs=x['train_pairs'],test_pairs=x['test_pairs']),arms={})
 for i,a in enumerate(ARMS,1):r['arms'][a]=fit(x,a);progress(i)
 return r
def validate(r):
 x=r['data'];assert not set(map(tuple,x['train_pairs']))&set(map(tuple,x['test_pairs']))
 for a,v in r['arms'].items():
  assert len(v['rows'])==10
  for row in v['rows']:
   for k,t in [('old',0),('new',1)]:
    p=np.array(row[k]['predictions']);y=np.array(x['truth'][t]);assert row[k]['correct']==int(((p>=0)==(y>=0)).sum()) and row[k]['total']==y.size and np.isclose(row[k]['nmse'],np.sum((p-y)**2)/np.sum(y*y))
  if not a.startswith('nearest'):assert all(v['retained_identical'])
