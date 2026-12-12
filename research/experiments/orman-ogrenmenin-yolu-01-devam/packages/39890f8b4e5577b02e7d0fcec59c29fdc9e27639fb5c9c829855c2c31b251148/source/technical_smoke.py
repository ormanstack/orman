"""Independent technical smoke: no Brain access or persistent memory writes."""
import argparse, json, math, os, time, traceback, hashlib
from pathlib import Path
import numpy as np
from ahraz_transformer import initialize, forward
ID='orman-iki-hizli-zihin-smoke-01'
JOBS=[('reference',1),('analytic_hessian',1),('transformer_meta',1),('temporary_isolation',200),('mask_and_generation',1),('final',1)]
C=dict(vocab=24,context=40,dim=16,heads=2,layers=2,seed=42)
MASK,BLK,EOS,PAD=0,1,2,3

def emit(tag,obj):print(tag+' '+json.dumps(obj,ensure_ascii=False,allow_nan=False),flush=True)
def digest(p):
 h=hashlib.sha256()
 for k,v in sorted(p.items()):h.update(k.encode());h.update(np.asarray(v).tobytes())
 return h.hexdigest()
def softmax(x):
 a=x-x.max(-1,keepdims=True);a=np.exp(a);return a/a.sum(-1,keepdims=True)
def collapse(a,mode):
 a=list(map(int,a));assert MASK not in a
 if mode=='blk':return [t for t in a if t not in (BLK,PAD,EOS)]
 if EOS in a:a=a[:a.index(EOS)]
 return [t for t in a if t not in (PAD,BLK)]
def generate(logits_fn,prompt,L=12,steps=6,mode='blk'):
 """Only prompt and public canvas budget; no target input. No gold length."""
 assert 1<=steps and 1<=L and mode in ('blk','tail')
 canvas=np.full(L,MASK,np.int32); trace=[]
 for s in range(1,steps+1):
  z=np.array(logits_fn(np.array([list(prompt)+canvas.tolist()],np.int32)))[0,-L:,:].copy()
  z[:,MASK]=-np.inf
  if mode=='blk':z[:,[EOS,PAD]]=-np.inf
  else:z[:,BLK]=-np.inf
  prob=softmax(z); pred=prob.argmax(-1);conf=prob.max(-1);left=np.flatnonzero(canvas==MASK)
  remaining=0 if s==steps else int(L*math.cos(math.pi*s/(2*steps)))
  n=max(0,len(left)-remaining);chosen=left[np.argsort(-conf[left],kind='stable')[:n]];canvas[chosen]=pred[chosen];trace.append({'step':s,'committed':len(chosen),'remaining':int((canvas==MASK).sum())})
 assert not (canvas==MASK).any()
 return collapse(canvas,mode),trace

def mock_logits(x):
 # Deterministic fixture tests decoder only, not learned generation.
 z=np.zeros((*x.shape,C['vocab']),np.float32);n=2+int(x[0,0])%4;z[:,-12:,:]=-2
 for j in range(12):z[0,-12+j,5+j%3 if j<n else BLK]=6
 return z

def reference():
 a,tr=generate(mock_logits,[4,7]);b,_=generate(mock_logits,[5,7]);assert len(a)==2 and len(b)==3 and tr[-1]['remaining']==0
 assert collapse([5,BLK,6,BLK],'blk')==[5,6] and collapse([5,6,EOS,PAD],'tail')==[5,6]
 p=initialize(C);x=np.array([[4,5,6,7,8,9]],np.int32);xx=x.copy();xx[0,-1]=10
 ca=forward(p,x,C,np);cb=forward(p,xx,C,np);bi=forward(p,x,C,np,prefix=np.array([6]));bj=forward(p,xx,C,np,prefix=np.array([6]));d1=float(np.max(np.abs(ca[0,2]-cb[0,2])));d2=float(np.max(np.abs(bi[0,2]-bj[0,2])));assert d1<1e-6 and d2>1e-4
 return {'fixture_lengths':[len(a),len(b)],'causal_diff':d1,'bidirectional_diff':d2,'trace':tr,'note':'Untrained NumPy transformer and deterministic decoder fixture; not learned language.'}

def main(output,technical=False):
 out=Path(output);start=time.monotonic();r={'version':ID,'state':'running','runs':[],'brain_writes':0,'brain_reads':0,'scientific_claim':False,'plan':[{'name':k,'cap':v} for k,v in JOBS]}
 def save():
  r['elapsed_seconds']=time.monotonic()-start;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,out)
 def done(i,res):
  r['runs'].append({'job':JOBS[i][0],**res});assert len(r['runs'])==i+1;save();emit('LAB_PROGRESS',{'step':JOBS[i][1],'steps':JOBS[i][1],'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
 def begin(i):
  emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':JOBS[i][0]});emit('LAB_PROGRESS',{'step':0,'steps':JOBS[i][1],'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
 try:
  begin(0);done(0,reference())
  if technical:r['state']='technical_only';save();return
  import mlx.core as mx
  if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
  mx.set_default_device(mx.gpu)
  def scalar(w,alpha,fo):
   g=mx.grad(lambda x:1.5*x*x)(w)
   if fo:g=mx.stop_gradient(g)
   return .5*(w-alpha*g-1)**2
  begin(1);w=mx.array(2.);a=mx.array(.1);gf=mx.grad(lambda x:scalar(x,a,False))(w);go=mx.grad(lambda x:scalar(x,a,True))(w);ga=mx.grad(lambda z:scalar(w,z,False))(a);mx.eval(gf,go,ga);vals=[float(x.item()) for x in (gf,go,ga)];assert np.allclose(vals,[.28,.4,-2.4],atol=1e-5);done(1,{'full':vals[0],'first_order':vals[1],'alpha_grad':vals[2]})
  p={k:mx.array(v) for k,v in initialize(C).items()};mx.eval(p);base=digest(p);alpha={k:mx.full(v.shape,.005) for k,v in p.items()}
  sx=mx.array([[4,5,6,7,8,9],[5,6,7,8,9,10]]);sy=mx.array([[5,6,7,8,9,10],[6,7,8,9,10,11]]);qx=mx.array([[4,7,6,10,8,9],[5,8,7,9,10,6]]);qy=mx.array([[7,6,10,8,9,12],[8,7,9,10,6,13]])
  def loss(th,x,y,m=None,bidi=False):
   prefix=mx.full((x.shape[0],),x.shape[1]) if bidi else None
   z=forward(th,x,C,mx,prefix=prefix);ce=mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,y[...,None],axis=-1)[...,0]
   return mx.mean(ce) if m is None else mx.sum(ce*m)/mx.maximum(mx.sum(m),1.)
  def adapt(th,al,steps,fo):
   t=th
   for _ in range(steps):
    g=mx.grad(lambda v:loss(v,sx,sy))(t)
    t={k:t[k]-al[k]*(mx.stop_gradient(g[k]) if fo else g[k]) for k in t}
   return t
  def outer(th,al,fo):return loss(adapt(th,al,2,fo),qx,qy)
  begin(2);t0=time.monotonic();lf,gf=mx.value_and_grad(lambda th,al:outer(th,al,False),argnums=(0,1))(p,alpha);mx.eval(lf,gf);fullms=(time.monotonic()-t0)*1000;t0=time.monotonic();lo,go=mx.value_and_grad(lambda th,al:outer(th,al,True),argnums=(0,1))(p,alpha);mx.eval(lo,go);foms=(time.monotonic()-t0)*1000
  def norm(arr):return float(np.sqrt(sum(float(np.sum(np.asarray(x,dtype=np.float64)**2)) for x in arr)))
  assert all(np.isfinite(np.asarray(v)).all() for g in [*gf,*go] for v in g.values());diff=norm([gf[0][k]-go[0][k] for k in p]);an=norm(list(gf[1].values()));assert diff>1e-6 and an>1e-6 and digest(p)==base
  done(2,{'full_vs_fo_grad_norm':diff,'alpha_grad_norm':an,'full_ms':fullms,'first_order_ms':foms,'parameter_count':sum(v.size for v in p.values()),'base_unchanged':True})
  begin(3);mem=getattr(mx,'get_active_memory',None) or getattr(mx.metal,'get_active_memory',None);samples={};last=None
  # Explicit functional Adam state sentinel: no optimizer update is permitted here.
  opt={'m':{k:mx.zeros_like(v) for k,v in p.items()},'v':{k:mx.zeros_like(v) for k,v in p.items()}};mx.eval(opt);opt_hash={k:digest(v) for k,v in opt.items()}
  for i in range(1,201):
   t=adapt(p,alpha,10,True);last=loss(t,qx,qy);mx.eval(last);assert math.isfinite(float(last.item()));del t,last
   if i in (10,50,100,150,200):
    if mem:samples[str(i)]=int(mem())
    emit('LAB_PROGRESS',{'step':i,'steps':200,'overall_completed':3,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
  assert digest(p)==base and all(digest(v)==opt_hash[k] for k,v in opt.items());growth=(samples['200']-samples['10']) if samples else None
  # 1MB diagnostic threshold; absence of a leak cannot be proved by two measurements.
  assert growth is not None and growth<1_000_000, f'Active memory growth {growth}'
  done(3,{'episodes':200,'temporary_updates':2000,'base_bitwise_unchanged':True,'optimizer_sentinel_unchanged':True,'active_memory_bytes':samples,'growth_bytes':growth})
  begin(4);x=mx.array([[4,5,6,7,8,9]]);xx=mx.array([[4,5,6,7,8,10]]);d=[]
  for bi in (False,True):
   pre=mx.array([6]) if bi else None;z=forward(p,x,C,mx,prefix=pre);zz=forward(p,xx,C,mx,prefix=pre);mx.eval(z,zz);d.append(float(np.max(np.abs(np.array(z[0,2])-np.array(zz[0,2])))))
  assert d[0]<1e-6 and d[1]>1e-4
  m=mx.array([[0.,0.,1.,0.,1.,0.]]);y=mx.array([[4,5,6,7,8,9]]);yy=mx.array([[11,12,6,13,8,14]])
  l1,g1=mx.value_and_grad(lambda v:loss(v,x,y,m,True))(p);l2,g2=mx.value_and_grad(lambda v:loss(v,x,yy,m,True))(p);mx.eval(l1,l2,g1,g2);ld=abs(float(l1.item())-float(l2.item()));gd=norm([g1[k]-g2[k] for k in p]);assert ld<1e-6 and gd<1e-6
  def real(x):return np.array(forward(p,mx.array(x),C,mx,prefix=mx.full((x.shape[0],),x.shape[1])))
  pred,tr=generate(real,[4,5,7]);pred2,_=generate(real,[4,5,7]);assert pred==pred2 and tr[-1]['remaining']==0
  done(4,{'causal_diff':d[0],'bidi_diff':d[1],'masked_loss_diff':ld,'masked_grad_diff':gd,'real_untrained_output_length':len(pred),'repeat_identical':True,'trace':tr,'note':'Variable-length collapse verified using fixture; untrained model need not output distinct lengths.'})
  begin(5);assert digest(p)==base;r['state']='complete';done(5,{'base_hash':base,'all_technical_pass':True,'not_a_scientific_result':True})
 except BaseException:
  r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=200);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==200;main(a.output,a.technical)
