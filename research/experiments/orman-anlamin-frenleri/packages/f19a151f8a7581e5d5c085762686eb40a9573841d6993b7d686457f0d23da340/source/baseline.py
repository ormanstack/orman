from primitives import *
ID='orman-bilinmeyenin-izi';N=1024;CAL=256;EPS=.12;BUD=(24,48,96);REG=('related','shifted','noisy','outside_parity','outside_context','outside_rare','echo');POL=('coverage','sweep','sweep_neighbor');GATES=('none','form','hamming','hamming_strict','hamming_raw');ARMS=tuple(p+'_'+g for p in POL for g in GATES);GRID=(.85,.90,.95,.97,.99,.995,.999,1.01)
CMAT=np.stack([CACHE[c] for c in CELLS],axis=1);F=np.array([2*c[2]+c[3] for c in CELLS]);ONE=(CMAT[:,:,None]==np.arange(8)).astype(float)
# Object identity is categorical; each state bit is an observable binary coordinate. Never use hidden regime/exception labels.
DIST=np.array([[int(a[0]!=b[0])+(a[1]^b[1]).bit_count() for b in CELLS] for a in CELLS]);SAME=F[:,None]==F[None,:]
def dedup(data):return list({(i,s):(i,y,s) for i,y,s in data}.values())
def counts(data):
 a=np.zeros((96,8),int)
 for i,y,s in data:a[i,y]+=1
 return a
def posterior(data,prior):
 if not data:return np.tile(prior.ravel(),4)/4
 i,y,_=np.array(data).T;return normalize(np.log(np.tile(prior.ravel(),4)/4)+np.log(np.where(CMAT[:,i]==y,1-EPS+EPS/8,EPS/8)).sum(1))
def forecast(p):return np.einsum('h,hcv->cv',p,ONE)
def evidence(data,p):
 c=counts(data);n=c.sum(1);ys=c.argmax(1);sort=np.sort(c,axis=1);stable=(sort[:,-1]>=2)&(sort[:,-1]>sort[:,-2]);pr=forecast(p);idx=pr.argmax(1);good=(ys==idx)&(n>0)&(sort[:,-1]>sort[:,-2]);bad=stable&(pr[np.arange(96),ys]<.15)
 # Also retain a local contradiction that no shared grammar hypothesis can explain in the same form.
 mis=(CMAT!=ys[None,:])&stable[None,:];form=np.array([mis[:,F==f].sum(1).min()>=1 or (bad&(F==f)).sum()>=2 for f in range(4)])
 return good,bad,stable,form

def mask_near(good,bad):
 dp=np.min(np.where(SAME&good[None,:],DIST,99),axis=1);dm=np.min(np.where(SAME&bad[None,:],DIST,99),axis=1);return ~((dm<99)&(dm<=dp))
def evaluate(data,prior,exam,truth):
 clean=dedup(data);p=posterior(clean,prior);pr=forecast(p);idx=pr.argmax(1);conf=pr.max(1);good,bad,stable,form=evidence(clean,p);rawp=posterior(data,prior);rg,rb,rs,rf=evidence(data,rawp);masks={'none':np.ones(96,bool),'form':~form[F],'hamming':mask_near(good,bad),'hamming_strict':mask_near(good&stable,bad),'hamming_raw':mask_near(rg,rb)}
 exam=np.array(exam);subs=(exam,exam[F[exam]==3],exam[F[exam]!=3]);result={}
 for g,mask in masks.items():
  pi=rawp if g=='hamming_raw' else p;prob=forecast(pi) if g=='hamming_raw' else pr;pred=prob.argmax(1);cf=prob.max(1);ok=pred==truth
  def score(th):
   a=mask&(cf>=th);return [[int((a[s]&ok[s]).sum()),int((a[s]&~ok[s]).sum()),len(s)] for s in subs]
  result[g]=[score(th) for th in GRID] if g=='hamming' else [score(GRID[0])]
 return result

def choose(pol,data,prior,pool,r,budget):
 c=counts(data);n=c.sum(1);fresh=[i for i in pool if n[i]==0];repeat=[i for i in pool if n[i]==1];p=posterior(dedup(data),prior);pr=forecast(p);idx=pr.argmax(1);form_n=np.bincount(F[[i for i,y,s in data]],minlength=4)
 def pick(base,v):
  a=np.array(v);return int(base[int(r.choice(np.flatnonzero(a==a.max())))])
 if pol=='coverage':
  base=fresh if len(data)%2==0 and fresh else repeat if repeat else fresh if fresh else list(pool);return pick(base,[-form_n[F[i]]-.1*n[i] for i in base])
 # Fixed 36-of-48 first sweep (24-budget prefix gets 18 fresh); at 96 expand all cells then use repeats.
 # Schedule is a single trajectory: 18 fresh by 24, 36 by 48, then full coverage if possible.
 target=18 if len(data)<24 else 36 if len(data)<48 else 48
 seen=len(pool)-len(fresh)
 if fresh and seen<target:return pick(fresh,[-form_n[F[i]] for i in fresh])
 # current model plus leave-cell-out predictive disagreement to avoid explaining away observed surprises
 suspects=[];sv=[]
 dc=counts(dedup(data));loglik=(dc[np.arange(96)[None,:],CMAT]*math.log((1-EPS+EPS/8)/(EPS/8)));total=np.log(np.tile(prior.ravel(),4)/4)+loglik.sum(1)
 for i in pool:
  if n[i] and n[i]<5 and dc[i].sum()<3:
   pp=normalize(total-loglik[:,i]);y=c[i].argmax();surp=1-float(pp[CMAT[:,i]==y].sum())
   if surp>.5:suspects.append(i);sv.append(surp-.1*n[i])
 if suspects:return pick(suspects,sv)
 if fresh:
  _,bad,_,_=evidence(dedup(data),p)
  if pol=='sweep_neighbor' and bad.any():
   near=np.min(np.where(SAME&bad[None,:],DIST,99),axis=1);return pick(fresh,[-near[i]-.01*form_n[F[i]] for i in fresh])
  return pick(fresh,[-form_n[F[i]] for i in fresh])
 return pick(list(pool),[-n[i] for i in pool])
def trial(seed,reg,prior,t,u):
 r=np.random.default_rng(seed);base=int(r.integers(4));tt=(t+1)%4 if reg=='shifted' else t;truth=CMAT[base*12+tt*3+u].copy();noise=.22 if reg=='noisy' else .04
 for i,(obj,s,nm,vm) in enumerate(CELLS):
  if nm and vm:
   if reg=='outside_parity':truth[i]=s^(7 if s.bit_count()%2 else 1<<obj)
   if reg=='outside_context':truth[i]=s^(1<<((obj+1)%3)) if s&(1<<obj) else truth[i]
   if reg=='outside_rare' and s==7:truth[i]=s^7
 pool=[];exam=[];initial=[]
 for f in range(4):
  a=r.permutation(np.flatnonzero(F==f));pool+=a[:12].tolist();exam+=a[12:].tolist();initial+=a[:2].tolist()
 outcomes={}
 for i in pool:
  seq=[]
  for j in range(max(BUD)):
   # Echo: first three reports from a single source; later each independent. 30% of first sources corrupted persistently.
   if reg=='echo' and 0<j<3:seq.append(seq[0]);continue
   y=int(r.integers(8)) if r.random() < (.30 if reg=='echo' and j==0 else noise) else int(truth[i]);seq.append((i,y,i*100+j))
  outcomes[i]=seq
 def obs(i,data):return outcomes[i][sum(j==i for j,y,s in data)]
 start=[obs(i,[]) for i in initial];scores={};traces={}
 for pol in POL:
  data=start.copy();rr=np.random.default_rng(seed+1);scores[pol]={}
  for b in BUD:
   while len(data)<b:
    i=choose(pol,data,prior,pool,rr,b);data.append(obs(i,data))
   scores[pol][str(b)]=evaluate(data,prior,exam,truth)
  traces[pol]=data
 return {'truth':truth.tolist(),'pool':pool,'exam':exam,'traces':traces,'scores':scores}
def get(w,r,b,a,sub,th=0):
 p,g=a.split('_',1) if a.startswith('coverage_') else (('sweep_neighbor',a[len('sweep_neighbor_'):]) if a.startswith('sweep_neighbor_') else ('sweep',a[len('sweep_'):]))
 return w['targets'][r]['scores'][p][str(b)][g][th][sub]
def calibrate(d):
 cal=d['calibration_worlds'];d['calibration']={}
 # Fixed base policy/gate and monotone confidence grid. CRC correction per outside regime, take most conservative shared threshold. No exam data from test used.
 for b in BUD:
  rs=[r for r in REG if r.startswith('outside')];curves={r:[(sum(get(w,r,b,'sweep_neighbor_hamming',1,k)[1]/12 for w in cal)+1)/(len(cal)+1) for k in range(len(GRID))] for r in rs};eligible=[k for k in range(len(GRID)) if all(curves[r][k]<=.05 for r in rs)];d['calibration'][str(b)]={'index':min(eligible) if eligible else len(GRID)-1,'curves':curves,'target':.05,'n':len(cal),'fallback':not bool(eligible)}
def summary(d):
 test=d['worlds'];d['summary']={};d['paired']={};n=len(test)
 arms=ARMS+('calibrated',);pairs=[('coverage_form','coverage_none'),('sweep_form','coverage_form'),('sweep_neighbor_form','sweep_form'),('sweep_neighbor_hamming','sweep_neighbor_form'),('sweep_neighbor_hamming_strict','sweep_neighbor_hamming'),('sweep_neighbor_hamming','sweep_neighbor_hamming_raw'),('calibrated','sweep_neighbor_hamming'),('sweep_neighbor_hamming','coverage_form')];tests=len(REG)*len(BUD)*len(pairs)*2*2;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests));d['primary_tests']=tests
 def score(w,r,b,a,s):return get(w,r,b,'sweep_neighbor_hamming' if a=='calibrated' else a,s,d['calibration'][str(b)]['index'] if a=='calibrated' else 0)
 for r in REG:
  for b in BUD:
   key=f'{r}_{b}';d['summary'][key]={}
   for a in arms:d['summary'][key][a]={name:(np.mean([np.array(score(w,r,b,a,s)[:2])/score(w,r,b,a,s)[2] for w in test],axis=0)).tolist() for s,name in enumerate(('all','joint_form','other_forms'))}
   for a,c in pairs:
    for s,name in enumerate(('all','joint_form')):
     for j,m in enumerate(('correct','wrong')):
      v=np.array([score(w,r,b,a,s)[j]/score(w,r,b,a,s)[2]-score(w,r,b,c,s)[j]/score(w,r,b,c,s)[2] for w in test]);mean=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(n)) if n>1 else 0;d['paired'][f'{key}_{a}_vs_{c}_{name}_{m}']={'mean':mean,'lower':mean-z*se,'upper':mean+z*se,'n':n}
 d['screening']={}
 for a in arms:
  d['screening'][a]={'related_correct_gt97':d['summary']['related_48'][a]['all'][0]>.97,'outside_all_wrong_lt1_5':all(d['summary'][f'{r}_48'][a]['all'][1]<.015 for r in REG if r.startswith('outside')),'rare_joint_correct_gt80':d['summary']['outside_rare_48'][a]['joint_form'][0]>.80,'rare_joint_wrong_lt5':d['summary']['outside_rare_48'][a]['joint_form'][1]<.05}
def main(out,n,quick):
 st=time.monotonic();nc=8 if quick else CAL;d={'version':ID,'state':'running','runs':[],'worlds':[],'calibration_worlds':[],'config':{'test_lineages':n,'calibration_lineages':nc,'regimes':REG,'policies':POL,'gates':GATES,'budgets':BUD,'grid':GRID,'eps':EPS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
 try:
  for k,(name,total,key) in enumerate((('Kalibrasyon',nc,'calibration_worlds'),('Bağımsız sınav',n,'worlds'))):
   emit('LAB_RUN',{'index':k+1,'total':3,'arm':name});emit('LAB_ELI5',{'text':'Orman genişçe araştırıyor, şaşırtan bilgileri bağımsız kaynaktan denetliyor ve yalnız sorunlu bölgede çekimser kalmayı deniyor.'})
   for j in range(total):
    seed=(3810000000 if quick else 3820000000)+k*100000000+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={g:trial(seed+100+i,g,prior,t,u) for i,g in enumerate(REG)};d[key].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':total,'overall_completed':j+1+(nc if k else 0),'overall_planned':n+nc,'overall_unit':'bağımsız zincir'})
   d['runs'].append({'arm':name,'status':'complete','exact':0,'total':0})
   if k==0:calibrate(d)
  emit('LAB_RUN',{'index':3,'total':3,'arm':'Rapor'});summary(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='Synthetic known forms, finite grammar, clean heldout cells. Source IDs supplied; distinct sources simulated independent, not inferred. Hamming features are known object and state bits, not learned. Broad sweep prefix schedule, no teacher in this experiment. Equal raw target observation budget, unequal compute. Calibration fixed monotone threshold on independent chains from same generator, not guarantee on shifted distributions or conditional individual risk. Calibration max across named regimes, not regime labels at prediction. Screening descriptive, paired intervals approximate.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,8 if a.quick else a.steps,a.quick)
