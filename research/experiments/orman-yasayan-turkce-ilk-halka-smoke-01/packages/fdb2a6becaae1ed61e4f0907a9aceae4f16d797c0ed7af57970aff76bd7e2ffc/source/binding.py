# Episodic differentiable memory: all writes/queries are raw character strings.
# Support/query schedule supplied externally; no claim of autonomous dialogue learning.
import numpy as np,random, math
import data as d, dual_data as dd,model as old
D,V=d.D,d.V; K=48; L=12
ARMS=('global','single','product','product_gate','product_checksum')
ATTR=('renk','malzeme','yiyecek','yer')
VALUES=(('mavi','sarı','yeşil','kırmızı','beyaz','mor','siyah','turuncu'),('ahşap','demir','cam','taş','kağıt','plastik','bakır','deri'),('elma','armut','tavuk','balık','ekmek','pirinç','peynir','üzüm'),('masa','kutu','bahçe','mutfak','salon','dolap','raf','balkon'))
UNKNOWN='bilmiyorum'
FILLER=('Bugün çok rüzgar var.','Peki, teşekkür ederim.','Biraz sonra konuşuruz.','Merhaba, nasılsın?')
def write(e,a,v,variant):
 if variant==0:return f'{e} nesnesinin {ATTR[a]} bilgisi: {v}.'
 if variant==1:return f'{e} için {ATTR[a]} değeri {v}.'
 return f'{ATTR[a]} bilgisi verilen nesne {e}. Değeri {v}.'
def query(e,a,variant):
 if variant==0:return f'{e} nesnesinin {ATTR[a]} bilgisi nedir?'
 if variant==1:return f'{e} için {ATTR[a]} değeri ne?'
 return f'{ATTR[a]} olarak {e} hakkında ne biliyorsun?'
def episode(rng,split,n=6,top='star',cross=False):
 pool=dd.R[split]+dd.R[split+'_far'];num=n if top=='wide' else max(2,math.ceil(n/3));es=rng.sample(pool,num+2)
 pairs=[(es[i],i%4) for i in range(n)] if top=='wide' else [(es[i//3],(i%3+i//3)%4) for i in range(n)];rng.shuffle(pairs)
 vals={k:rng.choice(VALUES[k[1]]) for k in pairs};rev=rng.choice(pairs);new=rng.choice([v for v in VALUES[rev[1]] if v!=vals[rev]]);before=vals.copy();after={**vals,rev:new}
 wv=lambda:rng.randrange(2)
 qv=lambda:2 if cross else rng.randrange(2)
 # writes only raw utterances; filler mixed among support turns. Queries scored at both snapshots.
 writes=[write(*k,vals[k],wv()) for k in pairs];writes.insert(rng.randrange(len(writes)+1),rng.choice(FILLER));writes.insert(rng.randrange(len(writes)+1),rng.choice(FILLER));writes.append(write(*pairs[0],vals[pairs[0]],wv()))
 splitat=len(writes);writes.append(write(*rev,new,wv()));
 missing=next(((e,a) for e in es[:num] for a in range(4) if (e,a) not in vals),None);assert missing is not None
 keys=pairs+[missing,(es[-1],rng.randrange(4))];queries=[query(*k,qv()) for k in keys];targets0=[before.get(k,UNKNOWN) for k in keys];targets1=[after.get(k,UNKNOWN) for k in keys];labels=['revision' if k==rev else ('same_entity' if k[0]==rev[0] else 'other_entity') if k in vals else 'partial_unknown' if k==missing else 'new_unknown' for k in keys]
 return dict(writes=writes,splitat=splitat,queries=queries,before=targets0,after=targets1,labels=labels,old=before[rev],new=new,n=n,top=top,cross=cross)

def textarray(texts,x):
 q,_=d.encode([(s,'') for s in texts]);return x.array(q)
def targets(texts):
 z=[]
 for s in texts:
  ids=d.TOK.encode(s)+[d.TOK.end];assert len(ids)<=L;z.append(ids+[0]*(L-len(ids)))
 return np.asarray(z,np.int32)
def features(parent,episodes,x,geometry=None):
 import relative
 B=len(episodes);nw=len(episodes[0]['writes']);nq=len(episodes[0]['queries']);assert all(len(e['writes'])==nw and len(e['queries'])==nq for e in episodes)
 texts=[s for e in episodes for s in e['writes']+e['queries']];q=textarray(texts,x)
 h=old.encode(parent,q,x,'surface')[0] if geometry is None else relative.encode(parent,q,x,geometry)
 # Frozen pretrained contextual and raw character representations are both accessible.
 h=x.concatenate([h,parent['E'][q]],-1);mask=q!=0
 return h.reshape(B,nw+nq,q.shape[1],2*D),mask.reshape(B,nw+nq,q.shape[1]),nw,nq,episodes[0]['splitat']

def init(seed,arm):
 r=np.random.default_rng(seed+445);p={}
 def w(k,s,scale=.09):p[k]=r.normal(0,scale,s).astype(np.float32)
 for k,s in [('we',(2*D,K)),('wr',(2*D,K)),('wv',(2*D,K)),('ee',(2*D,1)),('er',(2*D,1)),('ev',(2*D,1)),('read_e',(2*D,1)),('read_r',(2*D,1)),('read_ew',(2*D,K)),('read_rw',(2*D,K)),('valout',(K,D)),('pos',(L,D)),('out',(D,V)),('familiar',(2,1)),('bias',(D,)),('gate',(2*D,1)),('unknown',(K,))]:w(k,s)
 p['eta']=np.array(1.5,np.float32);p['threshold']=np.array(-.1,np.float32);return p

def unit(a,x):return a/x.sqrt((a*a).sum(-1,keepdims=True)+1e-6)
def pool(h,mask,q,x):
 a=old.soft(x.where(mask,(h@q)[...,0],-1e9),x);return (a[...,None]*h).sum(-2)
def keys(p,h,mask,x,arm,read):
 e=pool(h,mask,p['read_e' if read else 'ee'],x)@p['read_ew' if read else 'we'];r=pool(h,mask,p['read_r' if read else 'er'],x)@p['read_rw' if read else 'wr']
 if arm=='global':return x.ones_like(e)/K**.5
 return unit(e if arm=='single' else e*r,x)
def decode(p,m,c,k,x,arm):
 v=k@m.transpose(0,2,1);phi=(k@(c.transpose(0,2,1))*k).sum(-1,keepdims=True);norm=x.sqrt((v*v).sum(-1,keepdims=True)+1e-6)
 # C is a learned-write occupancy matrix; phi is not a guaranteed probability.
 if arm!='product_checksum':phi=x.zeros_like(phi)
 f=x.concatenate([norm,phi],-1);known=old.sig(f@p['familiar']+p['threshold'],x);z=known*v+(1-known)*p['unknown'];h=x.tanh((z@p['valout'])[:,:,None,:]+p['pos'][None,None,:,:]+p['bias']);return h@p['out'],known[:,:,0]
def forward(p,feat,x,arm):
 h,mask,nw,nq,split=feat;wh,qh=h[:,:nw],h[:,nw:];wm,qm=mask[:,:nw],mask[:,nw:];kw=keys(p,wh,wm,x,arm,False);kq=keys(p,qh,qm,x,arm,True);v=pool(wh,wm,p['ev'],x)@p['wv'];context=pool(wh,wm,p['ev'],x);g=old.sig(context@p['gate'],x)[...,0];m=x.zeros((h.shape[0],K,K));c=x.zeros_like(m);out=[]
 for i in range(nw):
  k=kw[:,i];value=v[:,i];eta=old.sig(p['eta'],x)*(g[:,i] if arm in ('product_gate','product_checksum') else x.ones_like(g[:,i]));cur=(m@k[:,:,None])[:,:,0];m=m+eta[:,None,None]*(value-cur)[:,:,None]*k[:,None,:]
  if arm=='product_checksum':curc=(c@k[:,:,None])[:,:,0];c=c+eta[:,None,None]*(k-curc)[:,:,None]*k[:,None,:]
  if i+1 in (split,nw):out.append(decode(p,m,c,kq,x,arm))
 return x.stack([z[0] for z in out],1),x.stack([z[1] for z in out],1),g

def loss(p,feat,y,x,arm):
 z,known,g=forward(p,feat,x,arm);m=y!=0;lp=old.soft(z,x);ce=-x.log(x.take_along_axis(lp,y[...,None],axis=-1)[...,0]+1e-9);l=(ce*m).sum()/x.maximum(m.sum(),1)
 if arm in ('product_gate','product_checksum'):l=l+.005*g.mean()
 return l

def batch(parent,episodes,x,geometry=None):
 feat=features(parent,episodes,x,geometry);y=np.stack([np.stack([targets(e['before']),targets(e['after'])]) for e in episodes]);return feat,x.array(y)
def eval_records(p,parent,episodes,x,arm,geometry=None,chunk=4):
 rec=[]
 for i in range(0,len(episodes),chunk):
  es=episodes[i:i+chunk];feat,_=batch(parent,es,x,geometry);z,k,g=forward(p,feat,x,arm);ids=np.asarray(z).argmax(-1);known=np.asarray(k);g=np.asarray(g)
  for j,e in enumerate(es):
   for phase,truth in enumerate((e['before'],e['after'])):
    for t,(y,lab) in enumerate(zip(truth,e['labels'])):
     seq=ids[j,phase,t].tolist();ended=d.TOK.end in seq;seq=seq[:seq.index(d.TOK.end)] if ended else seq;out=d.TOK.decode(seq);valid=all(a>=4 for a in seq);rec.append(dict(n=e['n'],top=e['top'],cross=e['cross'],phase=phase,cell=lab,answer=y,output=out,correct=bool(valid and ended and out==y),known=float(known[j,phase,t]),hijack=bool(phase==1 and lab in ('same_entity','other_entity') and y!=e['new'] and out==e['new']),ghost=bool(phase==1 and lab=='revision' and out==e['old'])))
 return rec
