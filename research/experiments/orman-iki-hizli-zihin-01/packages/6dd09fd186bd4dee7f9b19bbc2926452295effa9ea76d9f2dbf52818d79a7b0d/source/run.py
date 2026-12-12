"""Orman independent research package: actual MLX training, atomic report, no Brain access."""
import argparse,base64,hashlib,io,json,math,os,time,traceback,signal
from pathlib import Path
import numpy as np
import worlds,meta,generation as gen,memory,critic
from technical_smoke import reference,digest
from ahraz_transformer import initialize,forward
from tokenizer import restore_tokenizer
ID='orman-iki-hizli-zihin-01';ROOT=Path(__file__).resolve().parent
META=('std_train','std_layer','std_param','fo_init','full_init','fo_layer','fo_param','full_param')
GENK=('short_transfer','short_scratch','char_scratch');GENM=('ar','tail','blk');MEMM=('kv','delta','hebb');ADDR=('oracle','learned')
STEPS=6000

def plan():
 jobs=[dict(kind='preflight',seed=0,arm='technical',cap=1)]
 for s in worlds.SEEDS:
  jobs += [dict(kind='meta',seed=s,arm=a,cap=2500) for a in META]
  jobs += [dict(kind='generation',seed=s,arm=k+'__'+a,cap=STEPS) for k in GENK for a in GENM]
  jobs += [dict(kind='memory',seed=s,arm=a+'__'+b,cap=2000) for a in MEMM for b in ADDR]
  jobs += [dict(kind='critic',seed=s,arm='independent',cap=3000)]
 jobs.append(dict(kind='lock',seed=0,arm='validation_lock',cap=1))
 # Every candidate is evaluated on the final once, after validation decisions are locked.
 jobs += [dict(kind='final_'+j['kind'],seed=j['seed'],arm=j['arm'],cap=1) for j in jobs.copy() if j['kind'] in ('meta','generation','memory','critic')]
 jobs += [dict(kind='combined',seed=s,arm='speaker_listener',cap=1) for s in worlds.SEEDS]
 jobs += [dict(kind='finish',seed=0,arm='report',cap=1)]
 return jobs

def ident(k,s,a):return f'{k}_{s}_{a}'
def pack(p):
 b=io.BytesIO();np.savez_compressed(b,**{k:np.asarray(v) for k,v in p.items()});raw=b.getvalue();return {'sha256':hashlib.sha256(raw).hexdigest(),'weights':base64.b64encode(raw).decode()}
def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def check_data(parents):
 tr=worlds.rows('train');va=worlds.rows('val');assert not ({q for q,_,_ in tr}&{q for q,_,_ in va});assert len(set(worlds.ROOTS['train'])&set(worlds.ROOTS['val']))==0
 assert len(parents)==3
 for seed,m in parents.items():
  for k in GENK:
   p,c,t,l=gen.parent_model(m,seed,k);ar=gen.encode(tr,t);L=max(len(a)+1 for _,a,_ in ar);assert L<=32 and max(len(q)+L for q,_,_ in ar)<=c['context']
   rng=np.random.default_rng(991)
   for mode in GENM:
    x,y,mask=gen.batch(ar,gen.sampler(ar,rng),t,mode,L,rng);assert x.shape==y.shape==mask.shape and mask.sum()>0
    if mode!='ar':assert np.all(x[mask>0]==t.mask)
 return {'train_rows':len(tr),'val_rows':len(va),'parents':{str(k):v['checkpoint']['sha256'] for k,v in parents.items()},'reference':reference()}

def preflight(mx,parents):
 r=check_data(parents)
 # Analytic higher derivative plus actual meta functional graph.
 w=mx.array(2.);a=mx.array(.1);f=lambda w:.5*(w-a*mx.grad(lambda x:1.5*x*x)(w)-1)**2;gf=mx.grad(f)(w);mx.eval(gf);assert abs(float(gf.item())-.28)<1e-5
 pp,aa,rr=meta.fit(mx,42,'full_param',1,lambda _:None);assert np.isfinite(rr['history'][-1][-1]);r['meta_full_step']=True
 # Check full training gradient and bidirectional loss on inherited real weights, one update discarded.
 p,c,t,l=gen.parent_model(parents[42],42,'short_transfer');pp={k:mx.array(v) for k,v in p.items()};rng=np.random.default_rng(33);ar=gen.encode(worlds.rows('train'),t);L=max(len(a)+1 for _,a,_ in ar)
 for mode in GENM:
  b=tuple(mx.array(v) for v in gen.batch(ar,gen.sampler(ar,rng,2),t,mode,L,rng));v,g=mx.value_and_grad(lambda q:gen.loss(q,b,c,mx,mode,l))(pp);mx.eval(v,g);assert np.isfinite(float(v.item())) and all(np.isfinite(np.array(x)).all() for x in g.values())
 assert digest(pp)==digest(p);r['generation_gradient']=True
 for m in MEMM:
  for addr in ADDR:memory.fit(mx,42,m,addr,1,lambda _:None)
 r['memory_gradients']=True
 critic.fit(mx,42,1,lambda _:None);r['critic_gradient']=True
 return r

def main(output,technical=False):
 jobs=plan();out=Path(output);start=time.monotonic();parents={m['model_config']['seed']:m for m in json.loads((ROOT/'parents.json').read_text())};models={};details={};val={};selected={};rep={'version':ID,'state':'running','plan':jobs,'runs':[],'models':[],'final':{},'brain_reads':0,'brain_writes':0,'eligible_for_gate_decision':False,'scope':'Controlled vector and invented Turkish worlds; no approved real Brain conversations or new external data. Not a live Ahraz candidate.','limitations':['Meta and memory use small vector models, not same language trunk; comparison within each module only.','Independent char-ngram critic, no shared-trunk listener or abstention training.','Mask denoising, not a verified NELBO diffusion implementation; no BPC comparison.','No automatic resume; checkpoint report preserves finished runs.','Final data generated only after lock, not encrypted; old parent models may know some words.','No full joint integration or equal FLOP training; actual timing and attention estimates recorded.','No real dialogue quality evaluation; exact reference on small authored dialogues is a proxy.','No guaranteed duration or memory ceiling.']}
 total=len(jobs);i=0
 def save():
  rep['elapsed_seconds']=time.monotonic()-start;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,out)
 def progress(s):emit('LAB_PROGRESS',{'step':int(s),'steps':jobs[i]['cap'],'overall_completed':i,'overall_planned':total,'overall_unit':'Araştırma'})
 def done(result):
  rep['runs'].append({**jobs[i],**result});assert len(rep['runs'])==i+1;save();emit('LAB_PROGRESS',{'step':jobs[i]['cap'],'steps':jobs[i]['cap'],'overall_completed':i+1,'overall_planned':total,'overall_unit':'Araştırma'})
 def preserve(key,p,info,alpha=None):
  rep['models']=[m for m in rep['models'] if m['name']!=key];obj={'name':key,'checkpoint':pack(p),'metadata':info,'eligible_for_gate_decision':False};
  if alpha is not None:obj['alpha']=pack(alpha)
  rep['models'].append(obj);save()
 def mempeak(mx):
  fn=getattr(mx,'get_peak_memory',None) or getattr(mx.metal,'get_peak_memory',None);return int(fn()) if fn else None
 def evalmeta(p,a,s,arm,split):
  z=meta.evaluate(mx,p,a,s,split,'sgd');extra={}
  if arm=='std_train' or arm in ('fo_init','full_init','fo_param','full_param'):
   extra['fresh_adam']=meta.evaluate(mx,p,a,s,split,'adam')
  if arm in ('fo_param','full_param'):
   mean=float(np.concatenate([v.ravel() for v in a.values()]).mean());extra['mean_scalar']=meta.evaluate(mx,p,{k:np.array(mean,np.float32) for k in p},s,split);extra['layer_mean']=meta.evaluate(mx,p,{k:np.array(v.mean(),np.float32) for k,v in a.items()},s,split)
  return {'learned_or_fixed_sgd':z,'controls':extra}
 try:
  if technical:rep['technical']=check_data(parents);rep['state']='technical_only';save();return
  import mlx.core as mx
  if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
  mx.set_default_device(mx.gpu)
  for i,j in enumerate(jobs):
   k,s,a,cap=j['kind'],j['seed'],j['arm'],j['cap'];key=ident(k,s,a);emit('LAB_RUN',{'index':i+1,'total':total,'arm':k+' / '+a,'seed':s});progress(0);ts=time.monotonic();reset=getattr(mx,'reset_peak_memory',None) or getattr(mx.metal,'reset_peak_memory',None)
   if reset:reset()
   if k=='preflight':r=preflight(mx,parents)
   elif k=='meta':
    parent=models[ident(k,s,'std_train')][0] if a.startswith('std_') and a!='std_train' else None
    p,al,r=meta.fit(mx,s,a,cap,progress,parent);models[key]=(p,al);v=evalmeta(p,al,s,a,'val');r['val']=v;val[key]=v;preserve(key,p,{'kind':k,'arm':a,'seed':s},al)
   elif k=='generation':
    kind,mode=a.split('__');
    def keep(p,info):rep['active_checkpoint']={'name':key,'checkpoint':pack(p),'metadata':info};save()
    p,r=gen.train(mx,parents[s],s,kind,mode,cap,progress,keep);models[key]=p;details[key]=r;val[key]=r['val_correct'];preserve(key,p,{x:r[x] for x in ('config','tokenizer','loops','L','beststep')});rep.pop('active_checkpoint',None)
   elif k=='memory':
    mode,addr=a.split('__');p,r=memory.fit(mx,s,mode,addr,cap,progress);models[key]=p;v=memory.evaluate(mx,p,s,mode,addr,'val');r['val']=v;val[key]=v;preserve(key,p,{'kind':k,'arm':a,'seed':s})
   elif k=='critic':
    p,r=critic.fit(mx,s,cap,progress);models[key]=p;v=critic.evaluate(mx,p,worlds.rows('val'));r['val']=v;val[key]=v;preserve(key,p,{'kind':k,'seed':s})
   elif k=='lock':
    # Lock model + mode by validation only. The final combined critic compares identical AR candidate pools.
    for ss in worlds.SEEDS:
     keys=[ident('generation',ss,kk+'__ar') for kk in GENK];selected[str(ss)]=max(keys,key=lambda x:(val[x],x))
    rep['selection_lock']={'combined_ar':selected,'hashes':{m['name']:m['checkpoint']['sha256'] for m in rep['models']},'selection_rule':'validation exact only; selected AR for shared candidate comparison'};save();r={'locked':True,'selected':selected}
   elif k.startswith('final_'):
    assert rep.get('selection_lock');base=k[6:];key=ident(base,s,a)
    if base=='meta':p,al=models[key];r=evalmeta(p,al,s,a,'final')
    elif base=='memory':mode,addr=a.split('__');r=memory.evaluate(mx,models[key],s,mode,addr,'final')
    elif base=='critic':r=critic.evaluate(mx,models[key],worlds.rows('final'))
    else:
     kind,mode=a.split('__');d=details[key];p={kk:mx.array(v) for kk,v in models[key].items()};t=gen.Text(restore_tokenizer(d['tokenizer']));c=d['config'];l=d['loops'];L=d['L'];rs=worlds.balanced(worlds.rows('final'),64);assert max(len(t.q(q))+L for q,_,_ in rs)<=c['context'];
     # Physical latency and compute sweep. No target length to decode. Warmups discarded.
     for _ in range(3):gen.decode(mx,p,c,t,rs[0][0],mode,L,l)
     r={'sweep':{}}
     for n in ((1,2,4,8) if mode=='ar' else (2,4,6,8,12)):
      r['sweep'][str(n)]=gen.evaluation(mx,p,c,t,mode,l,rs,L,steps=n if mode!='ar' else 6,bestk=n if mode=='ar' else 1,records=(n==1 if mode=='ar' else n==6))
    rep['final'][key]=r
   elif k=='combined':
    key=selected[str(s)];d=details[key];t=gen.Text(restore_tokenizer(d['tokenizer']));p={kk:mx.array(v) for kk,v in models[key].items()};r=critic.select(mx,models[ident('critic',s,'independent')],p,d['config'],t,'ar',d['loops'],worlds.balanced(worlds.rows('final'),64),d['L']);rep['final'][ident(k,s,a)]=r
   else:
    assert len(rep['runs'])==total-1 and len(rep['final'])==sum(x['kind'].startswith('final_') or x['kind']=='combined' for x in jobs);rep['state']='complete';r={'report_committed':True,'trained_outer_updates':sum(x['cap'] for x in jobs if x['kind'] in ('meta','generation','memory','critic'))}
   r['job_seconds']=time.monotonic()-ts;r['peak_memory_bytes']=mempeak(mx);done(r)
   if hasattr(mx,'clear_cache'):mx.clear_cache()
 except BaseException:
  rep['state']='interrupted' if isinstance(__import__('sys').exc_info()[1],KeyboardInterrupt) else 'error';rep['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
