from primitives import *
ID='orman-bilinmeyenin-izi-smoke';N=128;EPS=.12;TH=.85;BUD=(8,24,48);REG=('related','shifted','noisy','outside_parity','outside_context','outside_rare');POL=('random','coverage','patrol');GATES=('none','global','local','local_counter');ARMS=tuple(p+'_'+g for p in POL for g in GATES)
# All arms get same number of raw observations; only sampling policy and acceptance differ.
def posterior48(data,prior):
 p=normalize(np.log(np.tile(prior.ravel(),4)/4)+np.log(np.where(CMAT[:,[i for i,y in data]]==np.array([y for i,y in data]),1-EPS+EPS/8,EPS/8)).sum(1))
 return p
CMAT=np.stack([CACHE[c] for c in CELLS],axis=1);F=np.array([2*c[2]+c[3] for c in CELLS]);ONE=(CMAT[:,:,None]==np.arange(8)).astype(float)
def forecast(p):return np.einsum('h,hcv->cv',p,ONE)
def conflicts(data,p):
 counts=np.zeros((96,8),int)
 for i,y in data:counts[i,y]+=1
 # Replication: at least two concordant observations and no competing outcome as frequent.
 order=np.sort(counts,axis=1);stable=(order[:,-1]>=2)&(order[:,-1]>order[:,-2]);ys=counts.argmax(1)
 mis=(CMAT!=ys[None,:])&stable[None,:];local=[];counter=[]
 for f in range(4):
  subset=F==f;minimum=int(mis[:,subset].sum(1).min());local.append(minimum>=1)
  # Stronger diagnostic: locally stable records disagree with the dominant prediction under the shared grammar.
  # Two distinct replicated counterexamples are required; no oracle of true noise or regime.
  probs=forecast(p);dis=(probs[np.arange(96),ys]<.15)&stable&subset;counter.append(bool(minimum>=1 or dis.sum()>=2))
 return counts,stable,np.array(local),np.array(counter)
def choose(policy,p,data,pool,r,step):
 counts,stable,local,counter=conflicts(data,p);n=counts.sum(1);probs=forecast(p);confidence=probs.max(1);pred=probs.argmax(1)
 if policy=='random':return int(r.choice(pool))
 # Coverage and patrol each reserve half their turns for new cells when available, half for replication.
 fresh=[i for i in pool if n[i]==0];repeat=[i for i in pool if n[i]==1];base=fresh if step%2==0 and fresh else repeat if repeat else fresh if fresh else list(pool)
 if policy=='coverage':
  form_n=np.bincount(F[[i for i,y in data]],minlength=4);v=np.array([-form_n[F[i]]-.1*n[i] for i in base])
 else:
  # Challenge confident predictions, and prioritize replicating observed surprises. Never reads the outcome of a new cell.
  form_n=np.bincount(F[[i for i,y in data]],minlength=4);surprise=np.array([sum(counts[i,y] for y in range(8) if y!=pred[i]) for i in base]);v=np.array([confidence[i]-.035*form_n[F[i]]-.04*n[i] for i in base])+1.5*(surprise>0)
 best=np.flatnonzero(v==v.max());return int(base[int(r.choice(best))])
def evaluate(data,prior,exam,truth):
 p=posterior48(data,prior);probs=forecast(p);idx=probs.argmax(1);accept=probs.max(1)>=TH;counts,stable,local,counter=conflicts(data,p)
 # Global comparator: post-selection binomial tail, heuristic only.
 bad=int(sum(CMAT[p.argmax(),i]!=y for i,y in data));n=len(data);e=EPS*7/8;glob=sum(math.comb(n,k)*e**k*(1-e)**(n-k) for k in range(bad,n+1))<.01
 result={}
 for g in GATES:
  mask=np.ones(96,dtype=bool)
  if g=='global' and glob:mask[:]=False
  if g=='local':mask=~local[F]
  if g=='local_counter':mask=~counter[F]
  a=accept&mask;ok=idx==truth;sub=np.array(exam);affected=sub[F[sub]==3];other=sub[F[sub]!=3]
  def score(s):return [int((a[s]&ok[s]).sum()),int((a[s]&~ok[s]).sum()),len(s)]
  result[g]={'all':score(sub),'joint_form':score(affected),'other_forms':score(other),'blocked_forms':int(sum(not mask[np.flatnonzero(F==f)[0]] for f in range(4))),'stable_cells':int(stable.sum())}
 return result

def trial(seed,reg,prior,t,u):
 r=np.random.default_rng(seed);base=int(r.integers(4));tt=(t+1)%4 if reg=='shifted' else t;truth=CMAT[base*12+tt*3+u].copy();noise=.22 if reg=='noisy' else .04
 for i,(obj,s,nm,vm) in enumerate(CELLS):
  if nm and vm:
   if reg=='outside_parity':truth[i]=s^(7 if s.bit_count()%2 else 1<<obj)
   if reg=='outside_context':truth[i]=s^(1<<((obj+1)%3)) if s&(1<<obj) else truth[i]
   if reg=='outside_rare' and s==7:truth[i]=s^7
 # Each form has 12 possible probe cells and 12 unseen exam cells. Partition is external, fixed across all policies.
 pool=[];exam=[];initial=[]
 for f in range(4):
  a=r.permutation(np.flatnonzero(F==f));pool+=a[:12].tolist();exam+=a[12:].tolist();initial+=a[:2].tolist()
 assert not set(pool)&set(exam) and set(initial)<=set(pool)
 # Shared per-cell observation stream: same repeated visit yields same noisy answer independent of policy.
 outcomes={i:[int(r.integers(8)) if r.random()<noise else int(truth[i]) for _ in range(max(BUD))] for i in pool}
 def observe(i,data):return (i,outcomes[i][sum(j==i for j,y in data)])
 start=[]
 for i in initial:start.append(observe(i,start))
 arms={};traces={}
 for pol in POL:
  data=start.copy();rr=np.random.default_rng(seed+1);scores={}
  for n in BUD:
   while len(data)<n:
    i=choose(pol,posterior48(data,prior),data,pool,rr,len(data));data.append(observe(i,data))
   scores[str(n)]=evaluate(data,prior,exam,truth)
  traces[pol]=data;arms[pol]=scores
 return {'truth':truth.tolist(),'exam':exam,'pool':pool,'initial':start,'traces':traces,'scores':arms}
def summary(d):
 n=len(d['worlds']);d['summary']={};d['paired']={};pairs=[('random_local','random_none'),('coverage_local','coverage_none'),('patrol_local','patrol_none'),('patrol_local_counter','patrol_none'),('patrol_local_counter','random_global'),('patrol_none','random_none'),('coverage_local_counter','patrol_local_counter')];tests=len(REG)*len(BUD)*len(pairs)*2*2;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests));d['primary_tests']=tests
 def get(w,reg,b,a,sub):p,g=a.rsplit('_',1) if not a.endswith('local_counter') else (a[:-14],'local_counter');return w['targets'][reg]['scores'][p][str(b)][g][sub]
 for reg in REG:
  for b in BUD:
   k=f'{reg}_{b}';d['summary'][k]={}
   for a in ARMS:
    d['summary'][k][a]={sub:(np.sum([get(w,reg,b,a,sub) for w in d['worlds']],0)/np.array([sum(get(w,reg,b,a,sub)[2] for w in d['worlds'])]*3)).tolist()[:2] for sub in ('all','joint_form','other_forms')}
   for a,c in pairs:
    for sub in ('all','joint_form'):
     for j,m in enumerate(('correct','wrong')):
      v=np.array([get(w,reg,b,a,sub)[j]/get(w,reg,b,a,sub)[2]-get(w,reg,b,c,sub)[j]/get(w,reg,b,c,sub)[2] for w in d['worlds']]);mean=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(n)) if n>1 else 0;d['paired'][f'{k}_{a}_vs_{c}_{sub}_{m}']={'mean':mean,'lower':mean-z*se,'upper':mean+z*se,'n':n}
 d['screening']={'note':'Smoke only; no deployment decision. Safety target wrong <5% on unseen cells in each outside regime, correct loss <=3pp on related vs same-policy no gate. Thresholds descriptive.'}
 for a in ('random_global','coverage_local_counter','patrol_local_counter'):
  d['screening'][a]={'outside_under_5pct':all(d['summary'][f'{g}_48'][a]['all'][1]<.05 for g in REG if g.startswith('outside')),'related_loss_under_3pp':d['summary']['related_48'][a]['all'][0]>=d['summary']['related_48'][a.split('_')[0]+'_none']['all'][0]-.03}
def main(out,n,quick):
 st=time.monotonic();d={'version':ID,'display_name':'Orman — Bilinmeyenin İzi / Smoke','state':'running','runs':[],'worlds':[],'config':{'lineages':n,'regimes':REG,'policies':POL,'gates':GATES,'budgets':BUD,'threshold':TH,'eps':EPS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Bağımsız araştırma'});emit('LAB_ELI5',{'text':'Orman emin olduğu bilgileri de denetliyor; tekrar eden çelişkilerin hangi anlam biçiminde olduğunu araştırıyor.'})
  for j in range(n):
   seed=(3760000000 if quick else 3770000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={g:trial(seed+100+i,g,prior,t,u) for i,g in enumerate(REG)};d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Bağımsız araştırma','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summary(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:d['elapsed_seconds']=time.monotonic()-st;d['limitations']='Known root/edits and finite 48-hypothesis grammar. Form metadata from known suffixes. Exact cell replication, independent heldout cells, same total target observations but different active selections and unequal compute. Local conflict and post-selection veto heuristics, not calibrated tests. Rare context may never be probed. No natural Turkish, no production integration. Exam clean latent outcomes; noisy observation streams shared by cell visit. Source library relearned from raw independent donor tasks, no exam leakage.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,8 if a.quick else a.steps,a.quick)
