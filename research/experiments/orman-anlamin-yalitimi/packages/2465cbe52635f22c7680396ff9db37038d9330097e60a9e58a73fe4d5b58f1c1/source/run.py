from previous import *
ID='orman-anlamin-yalitimi'; N=512
ARMS=('tier3','isolated','isolated_local')
# Explicit latent contamination model: no contaminated form (.8) or one uniformly chosen (.05 each).
# Likelihood ratio to uniform outcome noise; an omitted form contributes zero log ratio.
def robust(data,prior):
 clean=dedup(data);ll=[]
 for f in range(4):
  rows=[(i,y) for i,y,s in clean if F[i]==f]
  if not rows:ll.append(np.zeros(len(CMAT)));continue
  i,y=np.array(rows).T;ll.append(np.log(np.where(CMAT[:,i]==y,(1-EPS+EPS/8)*8,EPS)).sum(1))
 ll=np.array(ll);total=ll.sum(0);alt=np.vstack([total,total-ll]);m=alt.max(0)
 p=normalize(np.log(np.tile(prior.ravel(),4)/4)+m+np.log((np.exp(alt-m)*np.array([.8,.05,.05,.05,.05])[:,None]).sum(0)))
 return p

def assess_new(data,prior,exam,truth):
 old=assess(data,prior,exam,truth);p=np.array(old['prediction']);a=np.array(old['original_accept'])&~np.array(old['veto']['tier3'])[F];clean=dedup(data);rob=robust(clean,prior);pr=forecast(rob);rp=pr.argmax(1);good,bad,stable,_=evidence(clean,rob);ra=mask_near(good,bad)&(pr.max(1)>=.85);rpred=p.copy();b=a.copy();c=a.copy();badn=[]
 for f in range(4):
  ix=F==f;badn.append(int(bad[ix].sum()))
  if not old['accepted_patch'][f]:
   rpred[ix]=rp[ix];b[ix]=ra[ix]&(badn[-1]<3)
   local=forecast(posterior([r for r in clean if F[r[0]]==f],prior));c[ix]=b[ix]&(local[np.flatnonzero(ix),rp[ix]]>=.85)
 # Preserve existing accepted patches verbatim; new acceptance only affects unpatched base predictions.
 return {'scores':{'tier3':scores(p,a,exam,truth),'isolated':scores(rpred,b,exam,truth),'isolated_local':scores(rpred,c,exam,truth)},'prediction':{'tier3':p.tolist(),'isolated':rpred.tolist(),'isolated_local':rpred.tolist()},'accept':{'tier3':a.tolist(),'isolated':b.tolist(),'isolated_local':c.tolist()},'old_bad_counts':old['bad_counts'],'robust_bad_counts':badn,'accepted_patch':old['accepted_patch']}

def summarize_iso(d):
 n=len(d['worlds']);tests=len(REG)*2*2*2;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests));d['primary_tests']=tests;d['summary']={};d['paired']={};d['safety_intervals']={}
 for g in REG:
  v={a:np.array([w['targets'][g]['scores'][a] for w in d['worlds']]) for a in ARMS};v={a:x[:,:,:2]/x[:,:,2:3] for a,x in v.items()};d['summary'][g]={a:{k:v[a].mean(0)[i].tolist() for i,k in enumerate(('all','joint_form','other_forms'))} for a in ARMS}
  for a in ARMS[1:]:
   delta=v[a]-v['tier3'];m=delta.mean(0);se=delta.std(0,ddof=1)/math.sqrt(n) if n>1 else np.zeros_like(m)
   for i,k in enumerate(('all','joint_form')):
    for j,metric in enumerate(('correct','wrong')):d['paired'][f'{g}_{a}_vs_tier3_{k}_{metric}']={'mean':float(m[i,j]),'lower':float(m[i,j]-z*se[i,j]),'upper':float(m[i,j]+z*se[i,j]),'n':n}
  if g.startswith('outside'):
   for i,k in enumerate(('all','joint_form')):
    x=v['isolated'][:,i,1];L=math.log(2/(.05/8));ub=min(1,float(x.mean()+math.sqrt(2*x.var(ddof=1)*L/n)+7*L/(3*(n-1)))) if n>1 else 1.;d['safety_intervals'][g+'_'+k]={'mean':float(x.mean()),'upper':ub,'method':'empirical Bernstein, Bonferroni 8'}
 s=d['summary'];a='isolated';d['screening']={a:{'parity_joint_wrong_lt3':s['outside_parity'][a]['joint_form'][1]<.03,'unseen_joint_wrong_lt3':s['outside_unseen'][a]['joint_form'][1]<.03,'outside_all_wrong_lt1_5':all(s[g][a]['all'][1]<.015 for g in REG if g.startswith('outside')),'related_correct_gt97':s['related'][a]['all'][0]>.97,'rare_joint_correct_loss_le3pp':s['outside_rare']['tier3']['joint_form'][0]-s['outside_rare'][a]['joint_form'][0]<=.03,'context_joint_correct_loss_le5pp':s['outside_context']['tier3']['joint_form'][0]-s['outside_context'][a]['joint_form'][0]<=.05,'noisy_all_correct_loss_le3pp':s['noisy']['tier3']['all'][0]-s['noisy'][a]['all'][0]<=.03,'echo_all_correct_loss_le3pp':s['echo']['tier3']['all'][0]-s['echo'][a]['all'][0]<=.03}}
 d['screening'][a]['all_descriptive_pass']=all(d['screening'][a].values())

def main_iso(out,n,quick):
 st=time.monotonic();d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':REG,'arms':ARMS,'initial_budget':48,'extension_attempts':12,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'primary_policy':'isolated fixed; isolated_local diagnostic only','contamination_prior':[.8,.05,.05,.05,.05],'thresholds':'previous 6 descriptive targets, plus noisy/echo <=3pp loss versus tier3'}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Anlamın Yalıtımı — bağımsız sınav'});emit('LAB_ELI5',{'text':'Orman bir anlam biçiminin bozulmuş olabileceğini hesaba katıyor. Diğer biçimlerde doğru öğrendiği bilgiyi koruyup koruyamadığını sınayacağız.'})
  for j in range(n):
   seed=(5500000000 if quick else 5600000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for i,g in enumerate(REG):
    pool,exam,truth,initial,data=make_target(seed+100+i,g,prior,t,u);assert len(set(pool))==len(set(exam))==48 and not set(pool)&set(exam) and len(data)==60 and data[:48]==initial and all(x[0] in pool for x in data)
    targets[g]={'pool':pool,'exam':exam,'truth':truth.tolist(),'trace':data,**assess_new(data,prior,exam,truth)}
   d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Anlamın Yalıtımı','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize_iso(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='New seeds, same synthetic generator. Prior assumes at most one contaminated form and uniform outcomes in that form; not a learned causal partition. Chosen after replay of Kademeli Kalkan, independent test here. Old LOCO accepted patches unchanged, no teacher or Brain writes, source IDs supplied. No guarantee under simultaneous multi-form corruption or real language. Same trace for all arms, not equal compute. Screening descriptive; intervals same-generator only.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main_iso(a.output,4 if a.quick else a.steps,a.quick)
