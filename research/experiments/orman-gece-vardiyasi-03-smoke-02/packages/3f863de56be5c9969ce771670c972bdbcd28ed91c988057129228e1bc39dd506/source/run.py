import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json,time,math,traceback,platform,hashlib,base64
from pathlib import Path
import numpy as np
from ahraz_transformer import initialize,forward,TransformerLM
from tokenizer import BPETokenizer,restore_tokenizer
from protocol import transfer,choose
from mechanisms import encode_pairs,logprob,conditional,make_memory,mix_probs,guard_schedule
ID='orman-gece-vardiyasi-03-smoke-02';ROOT=Path(__file__).parent
JOBS=('Metal ve eski ağırlıklar','Soru duyarlılığı','Prefix maskesi','Paylaşımlı derinlik','Karşıt kayıp','kNN bellek','Gerçek sözlük büyümesi','Çatışan gradyan','Müfredat ve kabul kapısı','AdamW gölge eşliği','Son rapor')
STEPS=12
TRAIN=[('Elma hangi grupta?','meyve'),('Çekiç hangi grupta?','alet'),('Armut hangi grupta?','meyve'),('Testere hangi grupta?','alet'),('Ali itti. İten kim?','Ali'),('Ece itti. İten kim?','Ece')]
DIAG=[('Muz hangi grupta?','meyve'),('Pense hangi grupta?','alet')]
FINAL=[('Erik hangi grupta?','meyve'),('Matkap hangi grupta?','alet')]
def hashparams(p):
 h=hashlib.sha256()
 for k,v in sorted(p.items()):h.update(k.encode());h.update(np.asarray(v).tobytes())
 return h.hexdigest()
def emit(k,v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def main(output,technical):
 out=Path(output);start=time.monotonic();r={'version':ID,'state':'running','checks':[],'runs':[],'models':[],'brain_writes':0,'eligible_for_gate_decision':False,'limitations':'Synthetic technical tests, not scientific results. Previous exposed exam is retrospective only; weights local only. No Brain read/write; no network. Technical mode uses NumPy, does not check MLX gradients or optimizer.'}
 def save():
  r['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 def begin(i):
  emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':JOBS[i]});emit('LAB_PROGRESS',{'step':0,'steps':STEPS,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
 def done(i,d):
  r['checks'].append({'name':JOBS[i],'status':'pass','detail':d});r['runs'].append({'id':str(i+1),'stage':JOBS[i],'status':'complete'});save();emit('LAB_PROGRESS',{'step':STEPS,'steps':STEPS,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
 try:
  xp=np
  if not technical:
   import mlx.core as mx
   import mlx.optimizers as optim
   assert platform.system()=='Darwin' and platform.machine()=='arm64' and mx.metal.is_available();mx.set_default_device(mx.gpu);xp=mx
  tok=BPETokenizer.fit([t for row in TRAIN for t in row],limit=32,min_count=2);c=dict(vocab=tok.vocab_size(),dim=48,context=192,heads=4,layers=2,seed=42);p0=initialize(c);p={k:xp.array(v) for k,v in p0.items()}
  def data(rows,t=tok):return tuple(xp.array(z) for z in encode_pairs(rows,t))
  def loss(pp,rows,prefix=False,loops=1,hinge=False):
   x,y,a,u,n=data(rows);lp=logprob(forward(pp,x,c,xp,prefix=n if prefix else None,loops=loops),y,xp);l=-(lp*a).sum()/a.sum()
   if hinge:
    wrong=[(rows[(i+1)%len(rows)][0],v[1]) for i,v in enumerate(rows)];xx,yy,aa,_,nn=data(wrong);w=logprob(forward(pp,xx,c,xp,prefix=nn if prefix else None,loops=loops),yy,xp);gap=(lp*a).sum(-1)/a.sum(-1)-(w*aa).sum(-1)/aa.sum(-1);l=l+.5*xp.maximum(0,.25-gap).mean()
   return l
  begin(0);prior=json.loads((ROOT/'prior_candidates.json').read_text());assert len(prior)==3
  for m in prior:
   assert hashlib.sha256(base64.b64decode(m['checkpoint']['weights'],validate=True)).hexdigest()==m['checkpoint']['sha256'];t=restore_tokenizer(m['tokenizer']);model=TransformerLM.restore(m['model_config'],m['checkpoint']['weights']);assert t.vocab_size()==m['model_config']['vocab'];assert model.p['E'].shape[0]==895
  done(0,{'device':'NumPy local reference' if technical else 'Metal','restored_seeds':[m['seed'] for m in prior]})
  begin(1);audit=[]
  for m in prior:
   t=restore_tokenizer(m['tokenizer']);model=TransformerLM.restore(m['model_config'],m['checkpoint']['weights']);pp={k:xp.array(v) for k,v in model.p.items()};cc=m['model_config'];rs=m['retrospective_pairs'];real=conditional(pp,cc,t,rs,xp);empty=conditional(pp,cc,t,[('',a) for q,a in rs],xp);sh=[conditional(pp,cc,t,[(rs[(i+j)%len(rs)][0],a) for i,(q,a) in enumerate(rs)],xp) for j in (1,5,11)];audit.append({'seed':m['seed'],'real_bpc':real,'empty_bpc':empty,'shuffle_bpc':sh,'delta_ctx':float(np.mean(sh)-real),'pairs':len(rs)})
  done(1,{'retrospective_only':True,'eos_excluded':True,'character_denominator':True,'empty_keeps_role_markers':True,'records':audit})
  begin(2);x,y,a,u,n=data(TRAIN[:2]);z=np.asarray(forward(p,x,c,xp,prefix=n));xa=np.array(x);na=np.array(n);xb=xa.copy();xb[0,na[0]]=tok.ids['z'];zb=np.asarray(forward(p,xp.array(xb),c,xp,prefix=n));assert np.max(np.abs(z[0,:na[0]]-zb[0,:na[0]]))<1e-6,'answer leaked into prefix';assert np.max(np.abs(z[0,na[0]]-zb[0,na[0]]))>1e-6;xb=xa.copy();xb[0,na[0]-2]=tok.ids['z'];zz=np.asarray(forward(p,xp.array(xb),c,xp,prefix=n));assert np.max(np.abs(z[0,0]-zz[0,0]))>1e-6,'prefix not bidirectional';assert not np.any(np.array(a)*np.array(u));done(2,{'future_answer_invariance':True,'bidirectional_prefix':True,'answer_only':True})
  begin(3);q={**p,'loop_embed':xp.array(np.zeros((3,c['dim']),np.float32))};v1=np.asarray(forward(q,x,c,xp,loops=1));v3=np.asarray(forward(q,x,c,xp,loops=3));assert np.allclose(v1,np.asarray(forward(p,x,c,xp)),atol=1e-6);assert not np.allclose(v1,v3);assert sum(v.size for v in q.values())-sum(v.size for v in p.values())==144
  if not technical:
   l,g=mx.value_and_grad(lambda pp:loss(pp,TRAIN[:2],loops=3))(q);mx.eval(l,g);assert np.isfinite(np.asarray(g['loop_embed'])).all() and np.linalg.norm(np.asarray(g['loop_embed'][2]))>0
  done(3,{'extra_parameters':144,'effective_depth':6,'gradient_checked':not technical})
  begin(4);pair=[TRAIN[0],TRAIN[1]];base=float(loss(p,pair).item());hh=float(loss(p,pair,hinge=True).item());assert hh>=base and hh-base>0
  if not technical:
   l,g=mx.value_and_grad(lambda pp:loss(pp,pair,hinge=True))(p);mx.eval(l,g);assert all(np.isfinite(np.array(v)).all() for v in g.values());opt=optim.AdamW(learning_rate=.001);q=opt.apply_gradients(g,p);mx.eval(q,opt.state);assert hashparams(q)!=hashparams(p)
  done(4,{'base_loss':base,'hinge_loss':hh,'incompatible_synthetic_pairs':True,'gradient_checked':not technical})
  begin(5);keys,targets=make_memory(p,c,tok,TRAIN,xp);xx,yy,aa,uu,nn=data(DIAG);logits,h=forward(p,xx,c,xp,hidden=True);logits,h=np.array(logits),np.array(h);mask=np.array(aa).astype(bool);ys=np.array(yy)[mask];zz=logits[mask];hs=h[mask];a0=hashparams(p);scores={}
  for lam in (0.,.15,.3,.5):
   probs=np.array([mix_probs(z,hv,keys,targets,lam) for z,hv in zip(zz,hs)]);assert np.allclose(probs.sum(-1),1,atol=1e-6);scores[str(lam)]=float(-np.log(np.maximum(probs[np.arange(len(ys)),ys],1e-30)).mean())
  assert hashparams(p)==a0;done(5,{'train_vectors':len(keys),'diag_nll_per_token':scores,'weights_unchanged':True,'no_final_vectors':True})
  begin(6);new=BPETokenizer(tok.merges+[['z','z'],['zz','z']]) if 'zz' not in tok.ids else BPETokenizer(tok.merges+[['q','q'],['qq','q']]);added=set(new.tokens)-set(tok.tokens);assert len(added)==2;q,cc=transfer(p0,c,tok,new,initialize)
  for t in tok.tokens:
   i,j=tok.ids[t],new.ids[t];assert np.array_equal(q['E'][j],p0['E'][i]) and np.array_equal(q['O'][:,j],p0['O'][:,i]) and q['ob'][j]==p0['ob'][i]
  for t in added:
   assert np.allclose(q['E'][new.ids[t]],p0['E'][tok.encode(t)].mean(0))
  assert np.isfinite(np.array(forward({k:xp.array(v) for k,v in q.items()},xp.array([[1,new.ids[max(added,key=len)],3]]),cc,xp))).all();done(6,{'old_vocab':tok.vocab_size(),'new_vocab':new.vocab_size(),'added_tokens':sorted(added),'common_rows_and_output_exact':True})
  begin(7);a=xp.array([1.,0.,1.]);b=xp.array([-2.,3.,-1.]);d=(a*b).sum();fix=b-xp.minimum(d/(a*a).sum(),0)*a;d2=(a*fix).sum();assert float(d.item())<0 and float(d2.item())>=-1e-6 and float((fix*fix).sum().item())>0;done(7,{'forced_negative_dot':float(d.item()),'projected_dot':float(d2.item()),'scope':'vector algebra, not shared-trunk training'})
  begin(8);age=[0]*3;vis=[]
  for j in range(18):
   i,reason=guard_schedule(3,age,[2.,2.,2.],[2.,2.,2.],[0]*3,[0]*3,[1.,0.,0.]);vis.append(i);age=[0 if k==i else a+1 for k,a in enumerate(age)]
  assert set(vis)=={0,1,2};assert guard_schedule(3,[0]*3,[2.2,2.,2.],[2.]*3,[2,0,0],[0]*3,[0.]*3)==(0,'guard');assert guard_schedule(3,[0]*3,[2.2,2.,2.],[2.]*3,[2,0,0],[4,0,0],[0.,1.,0.])==(1,'progress');assert choose([dict(step=0,old=2,new=3),dict(step=1,old=2.01,new=2.9)],2)[1]=='ACCEPTED';assert choose([dict(step=0,old=2,new=3),dict(step=1,old=2.2,new=2.9)],2)[1]=='FAIL_STABILITY';assert choose([dict(step=0,old=2,new=3),dict(step=1,old=2,new=3)],2)[1]=='FAIL_PLASTICITY';done(8,{'visits':[vis.count(i) for i in range(3)],'guard_and_cooldown_forced':True,'accept_and_both_rejections':True,'scope':'forced state inputs, not trained dynamic scheduler'})
  begin(9)
  if technical:done(9,{'skipped':'MLX optimizer parity requires Mac'})
  else:
   def op():return optim.AdamW(learning_rate=.0003,weight_decay=.1,bias_correction=True)
   def step(pp,oo,rs):
    l,g=mx.value_and_grad(lambda z:loss(z,rs))(pp);qq=oo.apply_gradients(g,pp);mx.eval(qq,oo.state,l);return qq
   orig=op();shadow=op();real=step(p,orig,TRAIN[:2]);copy=step(p,shadow,TRAIN[:2]);assert hashparams(real)==hashparams(copy);anchor=hashparams(real);from mlx.utils import tree_flatten
   def statehash(o):return hashparams({k:v for k,v in tree_flatten(o.state) if hasattr(v,'shape')})
   state=statehash(orig);candidate=step(copy,shadow,TRAIN[2:4]);assert hashparams(real)==anchor and statehash(orig)==state;actual=step(real,orig,TRAIN[2:4]);diff=max(float(np.max(np.abs(np.array(candidate[k])-np.array(actual[k])))) for k in actual);assert diff<1e-6;done(9,{'replayed_optimizer_history':True,'main_state_unchanged_during_shadow':True,'max_parameter_difference':diff,'scope':'one candidate, not general state cloning'})
  begin(10);r['selection_lock']=hashparams(p);r['final_synthetic_nll']=float(loss(p,FINAL).item());r['state']='technical_only' if technical else 'complete';assert len(r['runs'])==len(JOBS)-1;done(10,{'locked_before_final':True,'report_saved_before_100':True})
 except BaseException:
  r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
