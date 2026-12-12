"""Learning road: actual char-LM training and first-order language meta-learning; no data writes."""
import argparse,base64,hashlib,io,json,os,time,traceback,math
from pathlib import Path
import numpy as np
import new_world as w,generation as gen,critic
from ahraz_transformer import forward,initialize,shapes
from meta import adam,state,realize
from tokenizer import restore_tokenizer
from technical_smoke import reference
ROOT=Path(__file__).resolve().parent;ID='orman-ogrenmenin-yolu-01';STEPS=12000;SEEDS=(42,83,121)
ARMS=('plain','copy','reverse','analogy','combined','brain_mix');ORDERS=('lang_only','lang_first','meta_first','interleaved','inherited_fixed','inherited_learned','inherited_split')
# 18*12000 + 12*10000 + 9*4000 + 3*4000 = 384000 outer updates. Not FLOP equal.
def plan():
 j=[dict(kind='preflight',seed=0,arm='technical',cap=1),dict(kind='audit',seed=0,arm='retrospective',cap=1)]
 for s in SEEDS:
  j += [dict(kind='parent',seed=s,arm='baseline',cap=1)]
  j += [dict(kind='language',seed=s,arm=a,cap=STEPS) for a in ARMS]
  j += [dict(kind='order',seed=s,arm=a,cap=4000 if a.startswith('inherited') else 10000) for a in ORDERS]
  j += [dict(kind='ranker',seed=s,arm='on_policy',cap=4000)]
 j += [dict(kind='lock',seed=0,arm='selection',cap=1)]
 for s in SEEDS:
  j += [dict(kind='final_parent',seed=s,arm='baseline',cap=1)]
  j += [dict(kind='final_language',seed=s,arm=a,cap=1) for a in ARMS]
  j += [dict(kind='final_order',seed=s,arm=a,cap=1) for a in ORDERS]
  j += [dict(kind='final_ranker',seed=s,arm='on_policy',cap=1)]
 return j+[dict(kind='finish',seed=0,arm='commit',cap=1)]
def key(k,s,a):return f'{k}_{s}_{a}'
def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def digest(p):return hashlib.sha256(b''.join(np.asarray(p[k]).tobytes() for k in sorted(p))).hexdigest()
def freeze(p):return {k:np.array(v) for k,v in p.items()}
def pack(p):
 b=io.BytesIO();np.savez_compressed(b,**freeze(p));raw=b.getvalue();return {'sha256':hashlib.sha256(raw).hexdigest(),'weights':base64.b64encode(raw).decode()}
def parent(m):
 d=m['metadata'];raw=base64.b64decode(m['checkpoint']['weights']);assert hashlib.sha256(raw).hexdigest()==m['checkpoint']['sha256'];c=d['config'];t=gen.Text(restore_tokenizer(d['tokenizer']));l=d['loops']
 with np.load(io.BytesIO(raw),allow_pickle=False) as z:p={k:z[k] for k in z.files}
 assert set(p)==set(shapes(c)) and all(p[k].shape==shapes(c)[k] and np.isfinite(p[k]).all() for k in p);assert c['vocab']==t.vocab
 return p,c,t,l
PARENTS={m['metadata']['config']['seed']:m for m in json.loads((ROOT/'parents.json').read_text())}
def ba(rs,t,mx):
 a=gen.encode(rs,t);x=gen.batch(a,np.arange(len(a)),t,'ar',64,np.random.default_rng(0));assert x[0].shape[1]<=192;return tuple(mx.array(v) for v in x)
def sample(rs,rng,n=8):return [rs[int(i)] for i in rng.choice(len(rs),n,replace=True)]
def loss(p,b,c,l,mx):return gen.loss(p,b,c,mx,'ar',l)
def bpc(p,rs,c,t,l,mx):
 if not rs:return None
 total=0.;chars=0
 for i in range(0,len(rs),8):
  rr=rs[i:i+8];bb=ba(rr,t,mx);v=loss(p,bb,c,l,mx);total+=float(v.item())*int(np.array(bb[2]).sum());chars+=sum(len(a) for _,a,_ in rr)
 return total/max(1,chars)/math.log(2)
def evaluate(p,c,t,l,mx,sp,anchored=False,records=False):
 rs=w.base_rows(sp);rs=([(w.anchors(r,k)+w.morph_q(r,k,sp),w.form(r,k),'morph') for r in w.ROOTS[sp][:12] for k in w.CASES]+[x for x in rs if x[2]!='morph']) if anchored else rs
 return gen.evaluation(mx,p,c,t,'ar',l,rs,64,records=records)
def train(mx,s,a,cap,progress,keep,braintr,brainva):
 p0,c,t,l=parent(PARENTS[s]);p={k:mx.array(v) for k,v in p0.items()};st=state(p,mx);rng=np.random.default_rng(s+2345);core=w.base_rows('train');extras={'plain':core,'copy':w.copy_rows(),'reverse':w.reverse_rows(),'analogy':w.morph_rows('train',True),'combined':w.copy_rows()+w.reverse_rows()+w.morph_rows('train',True),'brain_mix':braintr or core}[a]
 grad=mx.value_and_grad(lambda q,x,y,m:loss(q,(x,y,m),c,l,mx));hist=[];best=None;bestscore=(-1,-1e9);beststep=0;tokens=0;ts=time.monotonic()
 for i in range(1,cap+1):
  rr=sample(extras if i%3==0 else core,rng);bb=ba(rr,t,mx);v,g=grad(p,*bb);p,st=adam(p,g,st,mx,.0004);realize(mx,p,st);tokens+=sum(len(t.q(q))+len(t.a(z)) for q,z,_ in rr)
  if i%100==0 or i==cap:assert np.isfinite(float(v.item()));progress(i)
  if i%2000==0 or i==cap:
   ev=evaluate(p,c,t,l,mx,'val',a in ('analogy','combined'));bp=bpc(p,brainva,c,t,l,mx);rank=(ev['correct'],-ev['mean_char_length_error']);hist.append({'step':i,'val':ev,'brain_val_bpc':bp,'loss':float(v.item())})
   if rank>bestscore:bestscore=rank;beststep=i;best=freeze(p);keep(best,{'step':i,'val':ev})
 return best,{'history':hist,'beststep':beststep,'val_correct':bestscore[0],'tokens_processed':tokens,'seconds':time.monotonic()-ts,'parent_sha256':PARENTS[s]['checkpoint']['sha256'],'brain_mix_active':a=='brain_mix' and bool(braintr)}
def adapt(p,alpha,bb,c,l,mx,steps=3,adam_mode=False):
 tr=[p];st=state(p,mx);grad=mx.grad(lambda z:loss(z,bb,c,l,mx))
 for _ in range(steps):
  g=grad(p)
  if adam_mode:p,st=adam(p,g,st,mx,.0004)
  else:p={k:p[k]-alpha[k]*mx.stop_gradient(g[k]) for k in p}
  tr.append(p)
 return tr

def ep_batches(ep,t,mx,variant=True):
 rr=ep['support'] if variant else ep['support'][:1]*3
 return ba(rr+ep['other_support'],t,mx),ba(ep['query']+ep['other_query'],t,mx)
def meta_curve(p,alpha,c,t,l,mx,sp,s,adam_mode=False,n=12):
 # exact choice among 8 color strings; free generation separately at step 3; query not seen in inner loop.
 out={};
 def rank(pp,rr):
  got=0
  for q,a,_ in rr:
   vals=[]
   for v in w.COLORS:
    bb=ba([(q,v,'meta')],t,mx);vals.append(float(loss(pp,bb,c,l,mx).item()))
   got+=int(w.COLORS[int(np.argmin(vals))]==a)
  return got
 for variant in (False,True):
  curve={str(k):0 for k in (0,1,3,5,10)};corr=old=old_before=ghost=free=0;den=0
  for ep in w.episodes(sp,s,n):
   sb,qb=ep_batches(ep,t,mx,variant);tr=adapt(p,alpha,sb,c,l,mx,10,adam_mode)
   for k in (0,1,3,5,10):curve[str(k)]+=rank(tr[k],ep['query'])
   free+=sum(gen.decode(mx,tr[3],c,t,q,'ar',64,l)['text']==a for q,a,_ in ep['query']);old_before+=rank(tr[3],ep['other_query']);rev=adapt(tr[3],alpha,ba(ep['correction'],t,mx),c,l,mx,3,adam_mode)[3];corr+=rank(rev,ep['revised']);ghost+=rank(rev,ep['query']);old+=rank(rev,ep['other_query']);den+=len(ep['query'])
  out['varied' if variant else 'repeated']={'n':den,'choice_correct':curve,'free_at3':int(free),'corrected':corr,'ghost':ghost,'unrelated_before':old_before,'unrelated_after':old}
 return out

def order_train(mx,s,a,cap,progress,keep,braintr,brainva):
 # Order schedules start from identical random weights; inherited plasticity arms share the previous trained parent.
 prior,c,t,l=parent(PARENTS[s]);inherited=a.startswith('inherited');p={k:mx.array(v) for k,v in (prior if inherited else initialize(c)).items()};al={k:mx.array(.00005 if a=='inherited_split' and (k in ('E','P') or k.startswith('0_')) else .0005) for k in p};st=state(p,mx);sa=state(al,mx);rng=np.random.default_rng(s+9123);core=w.base_rows('train')+braintr;eps=iter(w.episodes('train',s,cap));hist=[];best=None;best_a=None;bestscore=(-1,-1);count={'lang':0,'meta':0,'inner':0};ts=time.monotonic();gfun=mx.value_and_grad(lambda q,x,y,m:loss(q,(x,y,m),c,l,mx))
 for i in range(1,cap+1):
  ismeta=inherited or (a=='lang_first' and i>cap*.6) or (a=='meta_first' and i<=cap*.4) or (a=='interleaved' and (i-1)%20>=12)
  if ismeta:
   ep=next(eps);sb,qb=ep_batches(ep,t,mx,True);old=ba(sample(core,rng,4),t,mx)
   def outer(q,aa):
    tr=adapt(q,aa,sb,c,l,mx,3);return (loss(tr[1],qb,c,l,mx)+loss(tr[3],qb,c,l,mx))/2+.25*loss(tr[3],old,c,l,mx)
   if a=='inherited_fixed':
    v,g=mx.value_and_grad(lambda q:outer(q,al))(p);p,st=adam(p,g,st,mx,.00025)
   else:
    v,g=mx.value_and_grad(outer,argnums=(0,1))(p,al);p,st=adam(p,g[0],st,mx,.00025);al,sa=adam(al,g[1],sa,mx,.00003);al={k:mx.clip(z,0.,.005) for k,z in al.items()}
    if a=='inherited_split':al={k:mx.minimum(v,.00005) if k in ('E','P') or k.startswith('0_') else v for k,v in al.items()}
   realize(mx,p,st);realize(mx,al,sa);count['meta']+=1;count['inner']+=3
  else:
   bb=ba(sample(core,rng),t,mx);v,g=gfun(p,*bb);p,st=adam(p,g,st,mx,.0004);realize(mx,p,st);count['lang']+=1
  if i%100==0 or i==cap:assert np.isfinite(float(v.item()));progress(i)
  if i%2000==0 or i==cap:
   ev=evaluate(p,c,t,l,mx,'val');hist.append({'step':i,'val':ev,'loss':float(v.item()),'brain_val_bpc':bpc(p,brainva,c,t,l,mx),'counts':dict(count),'alpha':{k:float(v.item()) for k,v in al.items()}})
   # endpoint only, so order experiment cannot select before last phase.
   keep(freeze(p),{'step':i,'val':ev,'alpha':{k:float(v.item()) for k,v in al.items()}})
 return freeze(p),freeze(al),{'history':hist,'counts':count,'val_correct':hist[-1]['val']['correct'],'seconds':time.monotonic()-ts,'initialization':PARENTS[s]['checkpoint']['sha256'] if inherited else 'same random char weights per seed'}

def pool(mx,p,c,t,l,rs,K=8):
 rng=np.random.default_rng(445);out=[]
 for q,a,k in rs:
  opts=[gen.decode(mx,p,c,t,q,'ar',64,l,rng=rng if j else None) for j in range(K)];out.append((q,a,k,opts))
 return out

def ranker_fit(mx,p,c,t,l,s,cap,progress):
 rs=[row for row in w.base_rows('train') if row[2]!='dialog'];rng=np.random.default_rng(s+333);rs=sample(rs,rng,96);pp=pool(mx,p,c,t,l,rs,4);xs=[];ys=[]
 for q,a,k,opts in pp:
  for z in opts:
   if z['text']!=a:xs.append(critic.vec(q,a));ys.append(critic.vec(q,z['text']))
 if not xs:return None,{'pairs':0,'updates':0,'status':'skipped_no_on_policy_negatives','train_questions_sampled':len(rs),'train_candidates':sum(len(opts) for _,_,_,opts in pp)}
 x=np.array(xs);y=np.array(ys);d=critic.D;rp={'w':mx.array(rng.normal(0,.04,(d,64)).astype('float32')),'b':mx.zeros(64),'v':mx.array(rng.normal(0,.05,(64,2)).astype('float32')),'c':mx.zeros(2)};st=state(rp,mx)
 def sc(z,xx):a=critic.score(z,xx,mx);return a[:,1]-a[:,0]
 for i in range(1,cap+1):
  ix=rng.choice(len(x),32);a,b=mx.array(x[ix]),mx.array(y[ix]);v,g=mx.value_and_grad(lambda z:mx.logsumexp(mx.stack([mx.zeros((a.shape[0],)),.2-sc(z,a)+sc(z,b)],axis=-1),axis=-1).mean())(rp);rp,st=adam(rp,g,st,mx,.001);realize(mx,rp,st)
  if i%100==0 or i==cap:assert np.isfinite(float(v.item()));progress(i)
 return freeze(rp),{'pairs':len(x),'updates':cap}
def rerank(mx,rp,pp,lam):
 out=[];rp=None if rp is None else {k:mx.array(v) for k,v in rp.items()}
 if rp is None and lam!=0:raise ValueError('Cannot rank without trained ranker')
 for q,a,k,opts in pp:
  scores=np.array([o['score'] for o in opts]);base=int(scores.argmax());sel=base
  if rp is not None and lam!=0:
   z=np.array(critic.score(rp,mx.array(np.array([critic.vec(q,o['text']) for o in opts])),mx));m=z[:,1]-z[:,0];sel=int((scores+lam*m).argmax())
  out.append({'kind':k,'greedy':opts[0]['text']==a,'base':opts[base]['text']==a,'selected':opts[sel]['text']==a,'oracle':any(o['text']==a for o in opts),'ms':sum(o['ms'] for o in opts)})
 return {'n':len(out),**{k:sum(x[k] for x in out) for k in ('greedy','base','selected','oracle')},'median_candidate_ms':float(np.median([x['ms'] for x in out])),'lambda':lam}

def audit():
 old=json.loads((ROOT/'old_audit.json').read_text());out={}
 for s,rs in old.items():
  counts={'n':0,'exact':0,'stem_body':0,'suffix_match':0,'unclassified':0}
  for x in rs:
   if x['kind']!='morph':continue
   q=x['q'];root=next((r for r in __import__('worlds').ROOTS['final'] if ' '+r+' ' in ' '+q+' '),None);counts['n']+=1;counts['exact']+=int(x['correct'])
   if root is None or not x['reference'].startswith(root):counts['unclassified']+=1;continue
   ans=x['text'];counts['stem_body']+=int(ans.startswith(root[:-1]));counts['suffix_match']+=int(ans.endswith(x['reference'][len(root):]))
  out[s]=counts
 return {'retrospective_only':out,'note':'nonexclusive string proxies, not a causal phonology diagnosis'}

def checks():
 assert len(PARENTS)==3
 assert not set(w.ROOTS['train'])&set(w.ROOTS['val']);assert not set(w.ROOTS['train'])&set(w.ROOTS['final'])
 for s,m in PARENTS.items():
  p,c,t,l=parent(m);assert digest(p);assert max(len(t.q(q))+len(t.a(a)) for q,a,_ in w.base_rows('train')+w.morph_rows('train',True))<c['context'];
  q=t.q(w.base_rows('train')[0][0]);z=forward(p,np.array([q]),c,np,loops=l);assert np.isfinite(z).all()
 return {'parents':{str(s):m['checkpoint']['sha256'] for s,m in PARENTS.items()},'reference':reference(),'root_counts':{k:len(v) for k,v in w.ROOTS.items()},'audit':audit()}

RECOVERY_SHA='c16283ce55f90f593cd6acd73b55742185ba7f7bccec0e464485466a4281f39e'
RECOVERY_ZIP_SHA='01e246afdd2c1273d40e0a58158e8b7d704fbf531be98f2dbee17f9adb32a9b2'
def unpack_checked(obj):
 raw=base64.b64decode(obj['weights'],validate=True)
 if hashlib.sha256(raw).hexdigest()!=obj['sha256']:raise ValueError('Checkpoint hash mismatch')
 with np.load(io.BytesIO(raw),allow_pickle=False) as z:p={k:z[k] for k in z.files}
 if not all(np.isfinite(v).all() for v in p.values()):raise ValueError('Nonfinite checkpoint')
 return p

def restore_partial():
 raw=(ROOT/'recovery_source.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=RECOVERY_SHA:raise ValueError('Original report hash mismatch')
 rep=json.loads(raw);jobs=plan();runs=rep['runs']
 assert rep['version']==ID and rep['state']=='error' and rep['plan']==jobs and len(runs)==46 and not rep['final'] and 'selection_lock' not in rep
 assert rep['error'].rstrip().endswith('RuntimeError: no on-policy negatives') and not rep.get('active_checkpoint')
 assert all(all(r[k]==v for k,v in job.items()) for r,job in zip(runs,jobs))
 assert rep['brain_writes']==0 and rep['eligible_for_gate_decision'] is False
 models={};alphas={};scores={};selected={};rankers={}
 expected={key(r['kind'],r['seed'],r['arm']):r for r in runs if r['kind'] in ('language','order','ranker')}
 assert len(rep['models'])==len(expected)==41 and len({m['name'] for m in rep['models']})==41
 for m in rep['models']:
  name=m['name'];r=expected[name];s=r['seed'];k=r['kind'];a=r['arm'];p=unpack_checked(m['checkpoint']);md=m['metadata']
  if k=='ranker':
   assert set(p)=={'w','b','v','c'} and all(p[x].shape==v for x,v in {'w':(critic.D,64),'b':(64,),'v':(64,2),'c':(2,)}.items());rankers[s]=p
   choice=max([key('language',s,z) for z in ('plain','copy','reverse','brain_mix')],key=lambda z:scores[z]);assert md['model']==choice
   sel=max(r['val'],key=lambda z:(z['selected'],-z['lambda']));selected[str(s)]={'model':choice,'lambda':sel['lambda']}
  else:
   _,c,t,l=parent(PARENTS[s]);assert md['config']==c and md['tokenizer']==t.t.config() and md['loops']==l
   assert set(p)==set(shapes(c)) and all(p[x].shape==v for x,v in shapes(c).items());models[name]=p
   if k=='language':
    assert md['parent']==r['parent_sha256']==PARENTS[s]['checkpoint']['sha256'] and md['beststep']==r['beststep'];scores[name]=r['val_correct']
   else:
    al=unpack_checked(m['alpha']);assert set(al)==set(p) and all(v.shape==() and 0<=float(v)<=.005001 for v in al.values());alphas[name]=al
 assert len(models)==39 and len(alphas)==21 and set(rankers)=={42,83}
 return rep,models,alphas,scores,selected,rankers

def main(output,technical=False):
 jobs=plan();out=Path(output);ts=time.monotonic();rep={'version':ID,'state':'running','plan':jobs,'runs':[],'models':[],'final':{},'brain_writes':0,'eligible_for_gate_decision':False,'scope':'controlled Turkish character generation and approved frozen adjacent turns; not a live assistant','limitations':['Root rules simplified invented regular roots, not full Turkish.','First-order layer/tensor scalar meta-SGD on actual char LM, no full MAML/Fast-LoRA or causal rank diagnosis.','Order budgets equal outer steps, not FLOPs; actual inner updates and timings reported.','Analogy retrieval hand-featured from training examples; no learned pointer or memory integration.','No editor, hybrid Delta/KV, Dream self-variation, or Pioneer overhaul in this package.','Exact dialogue reference is a proxy, alternative valid responses need human assessment.','No automatic resume; report and latest selected checkpoints preserved; no external dataset.','No fresh human Brain test: frozen val is development, authored final is controlled.','Meta test holds out roots and assigned facts, not entire operator families.','Meta split restriction is on inner update rates, not outer-weight gradients.','Critic trained on controlled uniquely labeled outputs; natural dialogue exact match is not proof of invalidity.']};models={};alphas={};scores={};selected={};rankers={};braintr=[];brainva=[];i=0
 def save():
  rep['elapsed_seconds']=time.monotonic()-ts+rep.get('recovery',{}).get('prior_elapsed_seconds',0);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 def progress(n):emit('LAB_PROGRESS',{'step':n,'steps':jobs[i]['cap'],'overall_completed':i,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
 def keep(p,info):rep['active_checkpoint']={'name':key(jobs[i]['kind'],jobs[i]['seed'],jobs[i]['arm']),'checkpoint':pack(p),'metadata':info};save()
 def preserve(k,p,info,alpha=None):
  obj={'name':k,'checkpoint':pack(p),'metadata':info};
  if alpha is not None:obj['alpha']=pack(alpha)
  rep['models'].append(obj);rep.pop('active_checkpoint',None);save()
 try:
  rep,models,alphas,scores,selected,rankers=restore_partial()
  prior_elapsed=rep['elapsed_seconds'];rep['recovery']={'source_report_sha256':RECOVERY_SHA,'source_zip_sha256':RECOVERY_ZIP_SHA,'restored_runs':len(rep['runs']),'restored_models':len(rep['models']),'prior_elapsed_seconds':prior_elapsed,'original_error':rep.pop('error'),'protocol_change':'If no on-policy negatives, skip ranker and measure only base/oracle on same final pool; no new synthetic negatives.'};rep['state']='running';rep['limitations'].append('Recovery uses original 46 runs and exact checkpoints; missing ranker is not imputed. Brain val omitted if frozen snapshot differs.')
  if technical:rep['technical']=checks();rep['state']='technical_only';save();return
  import mlx.core as mx
  if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
  mx.set_default_device(mx.gpu)
  i=len(rep['runs']);progress(0);save()
  _,_,t,_=parent(PARENTS[42]);braintr,brainva,meta=w.brain_data(t);rep['recovery']['brain_snapshot_start']=meta;rep['recovery']['brain_snapshot_matches']=meta==rep['brain_snapshot']
  if meta!=rep['brain_snapshot']:brainva=[]
  for i in range(len(rep['runs']),len(jobs)):
   j=jobs[i]
   k,s,a,cap=j['kind'],j['seed'],j['arm'],j['cap'];kk=key(k,s,a);tt=time.monotonic();emit('LAB_RUN',{'index':i+1,'total':len(jobs),'arm':k+' / '+a,'seed':s});progress(0)
   if s:_,c,t,l=parent(PARENTS[s])
   if k=='preflight':
    r=checks();p,c,t,l=parent(PARENTS[42]);braintr,brainva,meta=w.brain_data(t);rep['brain_snapshot']=meta;pp={k:mx.array(v) for k,v in p.items()};al={k:mx.array(.0005) for k in pp};ep=next(w.episodes('train',42,1));sb,qb=ep_batches(ep,t,mx);orig=digest(pp)
    def f(q,aa):return loss(adapt(q,aa,sb,c,l,mx,2)[2],qb,c,l,mx)
    v,g=mx.value_and_grad(f,argnums=(0,1))(pp,al);mx.eval(v,g);assert digest(pp)==orig and np.isfinite(float(v.item())) and all(np.isfinite(np.array(x)).all() for gg in g for x in gg.values());assert sum(float(np.abs(np.array(x)).sum()) for x in g[1].values())>0;r['actual_char_meta_gradient']=True;r['brain_snapshot']=meta
   elif k=='audit':r=audit()
   elif k=='parent':
    p,c,t,l=parent(PARENTS[s]);p={k:mx.array(v) for k,v in p.items()};r={'val':evaluate(p,c,t,l,mx,'val'),'val_anchored':evaluate(p,c,t,l,mx,'val',True),'brain_val_bpc':bpc(p,brainva,c,t,l,mx)}
   elif k=='language':
    p,r=train(mx,s,a,cap,progress,keep,braintr,brainva);models[kk]=p;scores[kk]=r['val_correct'];preserve(kk,p,{'config':c,'tokenizer':t.t.config(),'loops':l,'parent':r['parent_sha256'],'beststep':r['beststep']})
   elif k=='order':
    p,al,r=order_train(mx,s,a,cap,progress,keep,braintr,brainva);models[kk]=p;alphas[kk]=al;preserve(kk,p,{'config':c,'tokenizer':t.t.config(),'loops':l,'order':a},al)
   elif k=='ranker':
    # choose using validation only, compare rankers on identical candidate pools. Avoid anchored arms for shared prompt.
    choices=[key('language',s,z) for z in ('plain','copy','reverse','brain_mix')];chosen=max(choices,key=lambda z:scores[z]);p={k:mx.array(v) for k,v in models[chosen].items()};rp,r=ranker_fit(mx,p,c,t,l,s,cap,progress);rankers[s]=rp;pp=pool(mx,p,c,t,l,w.base_rows('val'),8);vals=[rerank(mx,rp,pp,x) for x in ((0.,) if rp is None else (0.,.05,.1,.25,.5,1.))];sel=max(vals,key=lambda z:(z['selected'],-z['lambda']));selected[str(s)]={'model':chosen,'lambda':sel['lambda'],'ranker_trained':rp is not None};r['val']=vals
    if rp is not None:preserve(kk,rp,{'kind':'pairwise','model':chosen})
    else:r['note']='No ranker trained; baseline and oracle only, selected equals base.'
   elif k=='lock':rep['selection_lock']={'selected_ranker':selected,'hashes':{m['name']:m['checkpoint']['sha256'] for m in rep['models']}};r={'locked':True}
   elif k=='final_parent':
    assert rep.get('selection_lock');p,c,t,l=parent(PARENTS[s]);p={k:mx.array(v) for k,v in p.items()};r={'unanchored':evaluate(p,c,t,l,mx,'final',False,True),'anchored':evaluate(p,c,t,l,mx,'final',True,True),'brain_val_bpc':bpc(p,brainva,c,t,l,mx)};rep['final'][kk]=r
   elif k=='final_language':
    assert rep.get('selection_lock');p={k:mx.array(v) for k,v in models[key('language',s,a)].items()};r={'unanchored':evaluate(p,c,t,l,mx,'final',False,True),'anchored':evaluate(p,c,t,l,mx,'final',True,True),'brain_val_bpc':bpc(p,brainva,c,t,l,mx)};rep['final'][kk]=r
   elif k=='final_order':
    assert rep.get('selection_lock');old=key('order',s,a);p={k:mx.array(v) for k,v in models[old].items()};al={k:mx.array(v) for k,v in alphas[old].items()};r={'language':evaluate(p,c,t,l,mx,'final',False,True),'adaptation':meta_curve(p,al,c,t,l,mx,'final',s,a=='lang_only'),'fixed_sgd_same_weights':meta_curve(p,{k:mx.array(.0005) for k in p},c,t,l,mx,'final',s,False,n=12) if a not in ('lang_only','inherited_fixed') else None,'brain_val_bpc':bpc(p,brainva,c,t,l,mx)};rep['final'][kk]=r
   elif k=='final_ranker':
    assert rep.get('selection_lock');sel=selected[str(s)];p={k:mx.array(v) for k,v in models[sel['model']].items()};pp=pool(mx,p,c,t,l,w.base_rows('final'),8);r=rerank(mx,rankers[s],pp,sel['lambda']);r['ranker_trained']=rankers[s] is not None;r['status']='evaluated' if rankers[s] is not None else 'baseline_only_ranker_skipped';rep['final'][kk]=r
   else:
    assert len(rep['runs'])==len(jobs)-1;assert len(rep['final'])==sum(x['kind'].startswith('final_') for x in jobs);rep['brain_snapshot_end']=w.brain_data(t)[2];rep['brain_snapshot_matches']=rep['brain_snapshot_end']==rep['brain_snapshot'];rep['state']='complete';r={'report_committed':True,'outer_updates':sum(x.get('updates',x['cap']) for x in rep['runs'] if x['kind'] in ('language','order','ranker')),'planned_outer_updates':384000,'skipped_ranker_seeds':[x['seed'] for x in rep['runs'] if x['kind']=='ranker' and x.get('status')=='skipped_no_on_policy_negatives'],'inner_updates':sum(x.get('counts',{}).get('inner',0) for x in rep['runs'])}
   r['seconds_total']=time.monotonic()-tt;rep['runs'].append({**j,**r});save();emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(jobs),'overall_unit':'Araştırma'});getattr(mx,'clear_cache',lambda:None)()
 except BaseException:
  rep['state']='error';rep['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
