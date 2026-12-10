from durability import *
ID='orman-anlamin-ince-sinirlari-smoke'; N=48
ARMS=('multi','multi_quarantine','persistent_whole','sparse','sparse_local')
# Quadrature exactly integrates a polynomial of degree <= 24+2 for this world.
q,w=np.polynomial.legendre.leggauss(16); R=(q+1)/2; W=w/2*3*(1-R)**2; W/=W.sum()

def mixture(data,prior,sparse=True):
 c=counts(dedup(data)); n=c.sum(1); # Conditional noise model shared by the arms.
 logL=c*math.log(1-EPS+EPS/8)+(n[:,None]-c)*math.log(EPS/8)
 shift=logL.max(1); L=np.exp(logL-shift[:,None]); alt=L.mean(1)
 base=L[np.arange(96)[None,:],CMAT]; grid=np.r_[0,R] if sparse else np.array([0.,1.]); weights=np.r_[.9,.1*W] if sparse else np.array([.9,.1])
 logjoint=[]; conditional=[]
 for f in range(4):
  ix=np.flatnonzero(F==f); v=(1-grid[None,:,None])*base[:,None,ix]+grid[None,:,None]*alt[None,None,ix]
  l=np.log(v).sum(2)+np.log(weights)[None,:]; mx=l.max(1); norm=mx+np.log(np.exp(l-mx[:,None]).sum(1)); logjoint.append(norm);conditional.append(np.exp(l-norm[:,None]))
 p=normalize(np.log(np.tile(prior.ravel(),4)/4)+np.sum(logjoint,axis=0)); dirty=[]; rho=[]; cell=np.zeros(96); predprob=np.zeros((96,8))
 for f in range(4):
  ix=np.flatnonzero(F==f); hp=p[:,None]*conditional[f]; dirty.append(hp[:,1:].sum()); rho.append((hp*grid[None,:]).sum()); b=base[:,None,ix]; g=grid[None,:,None]; v=(1-g)*b+g*alt[None,None,ix]
  # Persistent latent clean outcome, not one independent uniform draw per repetition.
  for y in range(8):
   z=((1-g)*b*(CMAT[:,None,ix]==y)+g*L[None,None,ix,y]/8)/v
   predprob[ix,y]=np.einsum('hr,hrc->c',hp,z)
  cell[ix]=np.einsum('hr,hrc->c',hp,g*(alt[None,None,ix]-b/8)/v)
 assert np.allclose(predprob.sum(1),1) and np.all((cell>=-1e-9)&(cell<=1+1e-9))
 return p,np.array(dirty),np.array(rho),cell,predprob

def evaluate_new(data,prior,exam,truth,dirty,base_truth):
 old=trial_new(data,prior,exam,truth,dirty); c=counts(dedup(data)); n=c.sum(1); stable=(np.sort(c,axis=1)[:,-1]>=2)&(np.sort(c,axis=1)[:,-1]>np.sort(c,axis=1)[:,-2]); scores0={k:old['scores'][k] for k in ARMS[:2]}; result={'scores':scores0,'dirty_truth':dirty,'dirty_probability':{'multi':old['dirty_probability']},'cells':{},'prediction':{},'accept':{},'observed':np.flatnonzero(n).tolist(),'stable':np.flatnonzero(stable).tolist(),'actual_exception':np.flatnonzero(truth!=base_truth).tolist()}
 for mode in ('persistent_whole','sparse'):
  p,d,rho,cell,prob=mixture(data,prior,mode=='sparse');result['dirty_probability'][mode]=d.tolist();result['cells'][mode]={'rho':rho.tolist(),'exception_probability':cell.tolist()}
  pred=prob.argmax(1);a=(prob.max(1)>=.85)
  # Hold old accepted patches fixed in all policy comparisons; no new patch admission.
  good,bad,_,_=evidence(dedup(data),p); a &= mask_near(good,bad)
  for f in range(4):
   if old['old_patch'][f]:
    ix=F==f;pred[ix]=np.array(old['prediction']['multi'])[ix];a[ix]=np.array(old['accept']['multi'])[ix]
  result['scores'][mode]=measure(pred,a,exam,truth,dirty);result['prediction'][mode]=pred.tolist();result['accept'][mode]=a.tolist()
  if mode=='sparse':
   # Diagnostic local gate: only a confirmed mismatch can block its nearest unsupported neighbourhood.
   confirmed=stable&(cell>=.8); normal=(n>0)&(cell<=.2); aa=a&mask_near(normal,confirmed)
   result['scores']['sparse_local']=measure(pred,aa,exam,truth,dirty);result['prediction']['sparse_local']=pred.tolist();result['accept']['sparse_local']=aa.tolist()
 return result

def summarize(d):
 d['summary']={};d['localization']={};d['opportunity']={};d['screening']={}
 for g in REGIMES:
  rows=[w['targets'][g] for w in d['worlds']];d['summary'][g]={};d['localization'][g]={};gold=np.array([[f in r['dirty_truth'] for f in range(4)] for r in rows]);seen=np.array([[any(F[i]==f for i in set(r['actual_exception'])&set(r['observed'])) for f in range(4)] for r in rows]);d['opportunity'][g]={'intended_dirty':int(gold.sum()),'dirty_with_observed_actual_exception':int((gold&seen).sum()),'dirty_with_no_observed_actual_exception':int((gold&~seen).sum())}
  for a in ARMS:
   d['summary'][g][a]={}
   for s in ('all','affected','other'):
    cc,ww,nn=np.array([r['scores'][a][s] for r in rows]).sum(0);d['summary'][g][a][s]={'correct':float(cc/nn) if nn else None,'wrong':float(ww/nn) if nn else None,'abstain':float((nn-cc-ww)/nn) if nn else None,'n':int(nn)}
  for a in ('multi','persistent_whole','sparse'):
   q=np.array([r['dirty_probability'][a] for r in rows]);p=q>=.5; m={'tp':int((p&gold).sum()),'fp':int((p&~gold).sum()),'fn':int((~p&gold).sum()),'tn':int((~p&~gold).sum()),'exact_subset':float((p==gold).all(1).mean()),'brier':float(((q-gold)**2).mean()),'tp_with_observed_exception':int((p&gold&seen).sum())}
   if a!='multi':
    cp=np.array([r['cells'][a]['exception_probability'] for r in rows]);actual=np.array([[i in r['actual_exception'] for i in range(96)] for r in rows]);obs=np.array([[i in r['observed'] for i in range(96)] for r in rows]); m['observed_cell_tp']=int(((cp>=.8)&actual&obs).sum());m['observed_cell_fp']=int(((cp>=.8)&~actual&obs).sum());m['observed_cell_actual']=int((actual&obs).sum())
   d['localization'][g][a]=m
 s=d['summary'];l=d['localization'];d['screening']={'rare_detection_improved':l['outside_rare']['sparse']['tp']>l['outside_rare']['multi']['tp'],'mixed_detection_improved':l['mixed_double']['sparse']['tp']>l['mixed_double']['multi']['tp'],'rare_vs_matched_whole_improved':l['outside_rare']['sparse']['tp']>l['outside_rare']['persistent_whole']['tp'],'clean_false_positive_increase_le5pp':all(l[g]['sparse']['fp']<=l[g]['multi']['fp']+.05*4*len(d['worlds']) for g in ('related','shifted','noisy','echo')),'clean_correct_loss_le3pp':all(s[g]['sparse']['all']['correct']>=s[g]['multi']['all']['correct']-.03 for g in ('related','shifted','noisy','echo')),'context_correct_loss_le3pp':s['outside_context']['sparse']['all']['correct']>=s['outside_context']['multi']['all']['correct']-.03,'broad_tp_loss_le10pp':all(l[g]['sparse']['tp']>=l[g]['multi']['tp']-.1*l[g]['multi']['tp'] for g in ('random_single','random_double','random_triple')),'wrong_increase_le1pp':all(s[g]['sparse']['all']['wrong']<=s[g]['multi']['all']['wrong']+.01 for g in REGIMES)}

def main(out,n,quick):
 st=time.monotonic(); d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':REGIMES,'arms':ARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'budget':60,'primary':'sparse; sparse_local diagnostic','prior_dirty_per_form':.1,'slab':'Beta(1,3), 16 node exact quadrature','cell_threshold':.8,'form_threshold':.5,'scope':'smoke only'}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Seyrek anlam sapmaları'});emit('LAB_ELI5',{'text':'Bir anlamın sadece bir küçük parçası yanlışsa, geri kalan doğru bilgiyi koruyarak o parçayı fark edebiliyor muyuz?'})
  for j in range(n):
   seed=(5900000000 if quick else 6000000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for k,g in enumerate(REGIMES):
    sd=seed+100+k;pool,exam,truth,data,dirty=target_multi(sd,g,prior,t,u);assert len(set(pool))==len(set(exam))==48 and not set(pool)&set(exam) and len(data)==60 and all(x[0] in pool for x in data)
    # Reconstruct generator's clean world for evaluation ONLY. Never fed to inference.
    base=int(np.random.default_rng(sd).integers(4));tt=(t+1)%4 if g=='shifted' else t;bt=CMAT[base*12+tt*3+u];targets[g]={'pool':pool,'exam':exam,'truth':truth.tolist(),'trace':data,**evaluate_new(data,prior,exam,truth,dirty,bt)}
   d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Seyrek anlam sapmaları','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='Synthetic world, known feature decomposition and supplied source IDs. Fixed observation trace, not active learning. Persistent categorical latent cell truth with assumed observation noise; Beta prior not learned. Whole persistent matched control distinguishes repeated-outcome likelihood from sparsity. Old patches retained; no learned new masks, teacher, or Brain writes. Dirty intent != actual changed outcome; opportunity counts only evaluation. No safety certificate.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,2 if a.quick else a.steps,a.quick)
