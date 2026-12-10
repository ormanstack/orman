from baseline import *
ID='orman-istisnanin-siniri-smoke'; N=128
REG=('related','shifted','noisy','outside_parity','outside_context','outside_rare','echo','outside_unseen')
ARMS=('shield48','patch48','guard48','shield60','patch60','guard60','active60','teacher60','random_teacher60')
# Candidate conditions: observable bit, object, relative bit; up to 3 conjuncts.
# No hidden regime labels or gold boundaries enter the learner.
X=np.array([[o,(s>>0)&1,(s>>1)&1,(s>>2)&1,(s>>o)&1,(s>>((o+1)%3))&1] for o,s,n,v in CELLS]); BEFORE=np.array([s for o,s,n,v in CELLS]); OBJ=np.array([o for o,s,n,v in CELLS]);
MASKS={}
for f in range(4):
 ix=np.flatnonzero(F==f);x=X[ix]; atoms=[(j,v) for j in range(x.shape[1]) for v in np.unique(x[:,j])]; seen={}
 for k in (1,2,3):
  for pred in itertools.combinations(atoms,k):
   if len({j for j,v in pred})!=k:continue
   mask=np.logical_and.reduce([x[:,j]==v for j,v in pred]);key=mask.tobytes()
   if mask.any() and not mask.all() and key not in seen:seen[key]=(mask,k)
 MASKS[f]=(ix,list(seen.values()))

from functools import lru_cache
@lru_cache(maxsize=256)
def candidates(f,btuple):
 ix,masks=MASKS[f];b=np.array(btuple)
 effects=[BEFORE[ix]^k for k in range(1,8)]+[BEFORE[ix]^(1<<OBJ[ix]),BEFORE[ix]^(1<<((OBJ[ix]+1)%3)),BEFORE[ix]^(7^(1<<OBJ[ix]))]
 preds=[b];weights=[.85];complexity=[];seen={b.tobytes()}
 for mask,k in masks:
  for e in effects:
   pred=np.where(mask,e,b);key=pred.tobytes()
   if key in seen:continue
   seen.add(key);preds.append(pred);complexity.append(2.**(-k))
 weights.extend((.15*np.array(complexity)/sum(complexity)).tolist());return np.array(preds),np.log(weights)

def patch(data,prior,guard=True):
 clean=dedup(data);p=posterior(clean,prior);pr=forecast(p);good,bad,stable,_=evidence(clean,p);allow=mask_near(good,bad);base=pr.argmax(1);conf=pr.max(1);out=base.copy();accept=allow&(conf>=.85);unc=1-conf; details=[]
 c=counts(clean);rank=np.sort(c,axis=1);stable_all=(rank[:,-1]>=2)&(rank[:,-1]>rank[:,-2]);ys=c.argmax(1);incompatible=bool(stable_all.any() and np.min((CMAT[:,stable_all]!=ys[None,stable_all]).sum(1))>0)
 for f,(ix,masks) in MASKS.items():
  # Fit a base hypothesis on other forms, keeping the form under investigation out of this base fit.
  other=[v for v in clean if F[v[0]]!=f]; q=posterior(other,prior);b=CMAT[int(q.argmax()),ix];local={int(v):j for j,v in enumerate(ix)};rows=[(local[i],y,s) for i,y,s in clean if i in local]
  if not rows:continue
  # Generic edit family, rather than gold per-regime rules: XOR a fixed mask, target bit, next bit, all-but-target.
  preds,logweights=candidates(f,tuple(b.tolist()));ri,ry,rs=np.array(rows).T
  ll=np.log(np.where(preds[:,ri]==ry,1-EPS+EPS/8,EPS/8)).sum(1);pp=normalize(ll+logweights);predprob=np.stack([np.einsum("hc,h->c",preds==y,pp) for y in range(8)],axis=1);pred=predprob.argmax(1);cf=predprob.max(1);unc[ix]=np.maximum(unc[ix],1-cf)
  winner=int(pp.argmax());support_cells=set(int(j) for j,y in zip(ri,ry) if preds[winner,j]==y and b[j]!=y);support_n=sum(preds[winner,j]==y and b[j]!=y for j,y in zip(ri,ry));independent=(support_n>=2 and len(support_cells)>=2)
  # Patch acceptance is conservative, based only on observed distinct-cell counterevidence.
  active=(winner!=0 and independent and pp[1:].sum()>=.90)
  if guard and active:
   stable_ix=np.flatnonzero(stable_all[ix]);local_ok=bool(len(stable_ix) and np.all(preds[winner,stable_ix]==ys[ix[stable_ix]]));loo_ok=True
   for j in stable_ix:
    keep=ri!=j
    lp=np.log(np.where(preds[:,ri[keep]]==ry[keep],1-EPS+EPS/8,EPS/8)).sum(1);lpost=normalize(lp+logweights)
    if float(lpost[preds[:,j]==ys[ix[j]]].sum())<.5:loo_ok=False;break
   active=bool(incompatible and local_ok and loo_ok)
  if active:
   # Only replace if posterior predictions agree; abstain in remaining ambiguous cells.
   eligible=(cf>=.85)&((pred==preds[winner]) | (pred==b));out[ix[eligible]]=pred[eligible];accept[ix]=eligible
  details.append({'form':f,'patch_mass':float(pp[1:].sum()),'support_cells':len(support_cells),'accepted':bool(active)})
 return out,accept,unc,details

def scores(pred,accept,exam,truth):
 e=np.array(exam);ok=pred==truth
 return [[int((accept[s]&ok[s]).sum()),int((accept[s]&~ok[s]).sum()),len(s)] for s in (e,e[F[e]==3],e[F[e]!=3])]

def shield(data,prior):
 p=posterior(dedup(data),prior);pr=forecast(p);good,bad,_,_=evidence(dedup(data),p);return pr.argmax(1),mask_near(good,bad)&(pr.max(1)>=.85)

def target(seed,reg,prior,t,u):
 r=np.random.default_rng(seed);base=int(r.integers(4));tt=(t+1)%4 if reg=='shifted' else t;truth=CMAT[base*12+tt*3+u].copy();noise=.22 if reg=='noisy' else .04
 for i,(obj,s,nm,vm) in enumerate(CELLS):
  if nm and vm:
   if reg=='outside_parity':truth[i]=s^(7 if s.bit_count()%2 else 1<<obj)
   if reg=='outside_context':truth[i]=s^(1<<((obj+1)%3)) if s&(1<<obj) else truth[i]
   if reg=='outside_rare' and s==7:truth[i]=s^7
   # Unseen outcome operation: rotate bit positions, not in the patch family.
   if reg=='outside_unseen':truth[i]=((s<<1)&7)|(s>>2)
 pool=[];exam=[];initial=[]
 for f in range(4):
  a=r.permutation(np.flatnonzero(F==f));pool+=a[:12].tolist();exam+=a[12:].tolist();initial+=a[:2].tolist()
 outcomes={};teacher={}
 for i in pool:
  seq=[];teach=[]
  for j in range(60):
   if reg=='echo' and 0<j<3:seq.append(seq[0])
   else:
    y=int(r.integers(8)) if r.random()<(.30 if reg=='echo' and j==0 else noise) else int(truth[i]);seq.append((i,y,i*100+j))
   # Teacher is a simulated separate channel, not a gold rule or exam label. 20% unavailable, 5% random error conditional on response.
   teach.append(None if r.random()<.20 else (i,int(r.integers(8)) if r.random()<.05 else int(truth[i]),100000+i*100+j))
  outcomes[i]=seq;teacher[i]=teach
 def obs(i,data):return outcomes[i][sum(j==i and s<100000 for j,y,s in data)]
 data=[obs(i,[]) for i in initial];rr=np.random.default_rng(seed+1)
 while len(data)<48:
  i=choose('sweep_neighbor',data,prior,pool,rr,48);data.append(obs(i,data))
 result={};traces={};metadata={}
 def save(name,d,patching,asked=0,answered=0,queries=None):
  if patching:pred,acc,_,det=patch(d,prior,guard=not name.startswith("patch"))
  else:pred,acc=shield(d,prior);det=[]
  result[name]=scores(pred,acc,exam,truth);traces[name]=d;metadata[name]={'teacher_asked':asked,'teacher_answered':answered,'patches':det,'queries':queries or []}
 save('shield48',data,False);save('patch48',data,True);save('guard48',data,True)
 ordinary=data.copy();rr=np.random.default_rng(seed+2)
 for _ in range(12):
  i=choose('sweep_neighbor',ordinary,prior,pool,rr,60);ordinary.append(obs(i,ordinary))
 save('shield60',ordinary,False);save('patch60',ordinary,True);save('guard60',ordinary,True)
 for name in ('active60','teacher60','random_teacher60'):
  d=data.copy();rr=np.random.default_rng(seed+3);asked=answered=0;queries=[]
  for j in range(12):
   pred,acc,unc,det=patch(d,prior);c=counts(dedup(d)).sum(1);p=posterior(dedup(d),prior);good,bad,_,_=evidence(dedup(d),p);near=np.min(np.where(SAME&bad[None,:],DIST,99),axis=1)
   # Prefer unconfirmed or nearby counterevidence in unresolved cells, then broad coverage.
   utility=np.array([1.5*(not acc[i])+unc[i]+.5*(near[i]<=1)+.25*(c[i]==0)-.20*c[i] for i in pool]);i=int(rr.choice(np.array(pool)[np.flatnonzero(utility==utility.max())]))
   if name=='random_teacher60':i=int(rr.choice(pool))
   ask=name=='random_teacher60' or (name=='teacher60' and not acc[i]);queries.append({'cell':i,'teacher':bool(ask)})
   if ask:
    asked+=1;y=teacher[i][j]
    if y is not None:d.append(y);answered+=1
   else:d.append(obs(i,d))
  save(name,d,True,asked,answered,queries)
 return {'pool':pool,'exam':exam,'truth':truth.tolist(),'scores':result,'traces':traces,'metadata':metadata}

PAIRS=(('patch48','shield48'),('guard48','shield48'),('guard48','patch48'),('patch60','shield60'),('guard60','shield60'),('guard60','patch60'),('active60','guard60'),('teacher60','active60'),('teacher60','random_teacher60'),('teacher60','shield60'))
def summarize(d):
 n=len(d['worlds']);tests=len(REG)*len(PAIRS)*4;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests));d['primary_tests']=tests;d['summary']={};d['paired']={}
 for g in REG:
  vals={a:np.array([w['targets'][g]['scores'][a] for w in d['worlds']]) for a in ARMS};vals={a:v[:,:,:2]/v[:,:,2:3] for a,v in vals.items()};d['summary'][g]={a:{'all':v.mean(0)[0].tolist(),'joint_form':v.mean(0)[1].tolist(),'other_forms':v.mean(0)[2].tolist(),'teacher_asked':float(np.mean([w['targets'][g]['metadata'][a]['teacher_asked'] for w in d['worlds']])),'teacher_answered':float(np.mean([w['targets'][g]['metadata'][a]['teacher_answered'] for w in d['worlds']]))} for a,v in vals.items()}
  for a,b in PAIRS:
   v=vals[a]-vals[b];m=v.mean(0);se=v.std(0,ddof=1)/math.sqrt(n) if n>1 else np.zeros_like(m)
   for s,sn in enumerate(('all','joint_form')):
    for j,jm in enumerate(('correct','wrong')):d['paired'][f'{g}_{a}_vs_{b}_{sn}_{jm}']={'mean':float(m[s,j]),'lower':float((m-z*se)[s,j]),'upper':float((m+z*se)[s,j]),'n':n}
 d['screening']={a:{'related_correct_gt97':d['summary']['related'][a]['all'][0]>.97,'outside_all_wrong_lt1_5':all(d['summary'][g][a]['all'][1]<.015 for g in REG if g.startswith('outside')),'rare_joint_correct_gt80':d['summary']['outside_rare'][a]['joint_form'][0]>.8,'rare_joint_wrong_lt5':d['summary']['outside_rare'][a]['joint_form'][1]<.05} for a in ARMS}

def main(out,n,quick):
 st=time.monotonic();d={'version':ID,'state':'running','runs':[],'worlds':[],'config':{'lineages':n,'regimes':REG,'arms':ARMS,'initial_budget':48,'extension_attempts':12,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'İstisna ve öğretmen sınavı'});emit('LAB_ELI5',{'text':'Orman yanlış çıkan bölgede yeni bir kural arıyor; çözemediğinde öğretmenden örnek istiyor.'})
  for j in range(n):
   seed=(5100000000 if quick else 5200000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':{g:target(seed+100+i,g,prior,t,u) for i,g in enumerate(REG)}});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'İstisna ve öğretmen sınavı','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='Synthetic known forms and observable bit features. Patch grammar supplied, not discovered from raw language. Source identities supplied; teacher simulated, possibly unavailable or wrong, answers only queried pool cells, no test data. Equal 60-attempt arms, not equal observed labels or compute; 48 arms have smaller budget. Guard uses observed stable source-distinct labels and leave-cell-out screening, not independent holdout validation or a formal guarantee. Patch family contains several generator rules but unseen rotation is not a supplied operation. Descriptive screening; approximate paired intervals.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,4 if a.quick else a.steps,a.quick)
