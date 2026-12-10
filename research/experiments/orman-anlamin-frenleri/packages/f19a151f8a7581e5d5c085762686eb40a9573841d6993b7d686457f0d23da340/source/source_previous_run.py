from source_model import *
import sparse_previous as prev
ID='orman-kaynagin-guvenilirligi-smoke';N=48
REGIMES=tuple(prev.REGIMES)+('echo_offgrid','echo_rare')
MODELS={'fixed_uniform':(False,False),'fixed_alt':(False,True),'shared_uniform':(True,False),'shared_alt':(True,True)}
ARMS=('multi',)+tuple(MODELS)+('shared_alt_raw',)

def evaluate(rows,prior,exam,truth,dirty,bt):
 data=old_rows(rows);old=trial_new(data,prior,exam,truth,dirty);c=counts(dedup(data));n=c.sum(1)
 result={'scores':{'multi':old['scores']['multi']},'dirty_truth':dirty,'dirty_probability':{'multi':old['dirty_probability']},'cells':{},'prediction':{'multi':old['prediction']['multi']},'accept':{'multi':old['accept']['multi']},'observed':np.flatnonzero(n).tolist(),'actual_exception':np.flatnonzero(truth!=bt).tolist(),'source_posterior_mean':{}}
 for name,(learn,alt) in MODELS.items():
  p,d,rho,cell,prob,eta=infer_sources(rows,prior,learn,alt);result['dirty_probability'][name]=d.tolist();result['cells'][name]={'rho':rho.tolist(),'exception_probability':cell.tolist()};result['source_posterior_mean'][name]=eta.tolist()
  pred=prob.argmax(1);a=prob.max(1)>=.85
  if name=='shared_alt':
   result['scores']['shared_alt_raw']=measure(pred,a,exam,truth,dirty);result['prediction']['shared_alt_raw']=pred.tolist();result['accept']['shared_alt_raw']=a.tolist()
  good,bad,_,_=evidence(dedup(data),p);a &= mask_near(good,bad)
  for f in range(4):
   if old['old_patch'][f]:
    ix=F==f;pred[ix]=np.array(old['prediction']['multi'])[ix];a[ix]=np.array(old['accept']['multi'])[ix]
  result['scores'][name]=measure(pred,a,exam,truth,dirty);result['prediction'][name]=pred.tolist();result['accept'][name]=a.tolist()
 return result

def summarize(d):
 d['summary']={};d['localization']={};d['source_estimation']={};d['paired']={};d['screening']={}
 for g in REGIMES:
  rows=[w['targets'][g] for w in d['worlds']];d['summary'][g]={};d['localization'][g]={};d['source_estimation'][g]={}
  gold=np.array([[f in r['dirty_truth'] for f in range(4)] for r in rows]);actual=np.array([[i in r['actual_exception'] for i in range(96)] for r in rows]);obs=np.array([[i in r['observed'] for i in range(96)] for r in rows]);seen=np.array([[bool((a&o&(F==f)).any()) for f in range(4)] for a,o in zip(actual,obs)])
  for arm in ARMS:
   d['summary'][g][arm]={}
   for scope in ('all','affected','other'):
    c,w,n=np.array([r['scores'][arm][scope] for r in rows]).sum(0);d['summary'][g][arm][scope]={'correct':float(c/n) if n else None,'wrong':float(w/n) if n else None,'abstain':float((n-c-w)/n) if n else None,'n':int(n)}
  for arm in ('multi',*MODELS):
   q=np.array([r['dirty_probability'][arm] for r in rows]);p=q>=.5
   m={'tp':int((p&gold).sum()),'fp':int((p&~gold).sum()),'fn':int((~p&gold).sum()),'exact_subset':float((p==gold).all(1).mean()),'observed_opportunity':int((gold&seen).sum()),'tp_with_opportunity':int((p&gold&seen).sum()),'brier':float(((q-gold)**2).mean())}
   if arm!='multi':
    cp=np.array([r['cells'][arm]['exception_probability'] for r in rows]);m.update(cell_tp=int(((cp>=.8)&actual&obs).sum()),cell_fp=int(((cp>=.8)&~actual&obs).sum()),cell_actual=int((actual&obs).sum()))
    pred=np.array([r['source_posterior_mean'][arm] for r in rows]);truth=np.array([r['source_rates'] for r in rows]);d['source_estimation'][g][arm]={'mae':float(np.abs(pred-truth).mean()),'highest_source_accuracy':float((pred.argmax(1)==truth.argmax(1)).mean()) if g.startswith('echo') else None,'mean_eta':float(pred.mean())}
   d['localization'][g][arm]=m
  for a,b in [('shared_uniform','fixed_uniform'),('shared_alt','fixed_alt'),('fixed_alt','fixed_uniform'),('shared_alt_raw','shared_alt')]:
   v=np.array([np.array(r['scores'][a]['all'][:2])/48-np.array(r['scores'][b]['all'][:2])/48 for r in rows]);d['paired'][g+'_'+a+'_vs_'+b]={'correct_delta':float(v[:,0].mean()),'wrong_delta':float(v[:,1].mean()),'worlds':len(rows)}
 s=d['summary'];l=d['localization'];a='shared_alt';b='fixed_uniform';clean=('related','shifted','noisy','echo','echo_offgrid');rare=('outside_rare','echo_rare');broad=('random_single','random_double','random_triple','mixed_double')
 d['screening']={'echo_correct_ge97':s['echo'][a]['all']['correct']>=.97,'echo_false_alarm_reduced':l['echo'][a]['fp']<l['echo'][b]['fp'],'echo_offgrid_correct_loss_le3pp_vs_multi':s['echo_offgrid'][a]['all']['correct']>=s['echo_offgrid']['multi']['all']['correct']-.03,'clean_correct_loss_le3pp_vs_multi':all(s[g][a]['all']['correct']>=s[g]['multi']['all']['correct']-.03 for g in clean),'rare_observed_tp_retained_ge90pct':all(l[g][a]['tp_with_opportunity']>=.9*l[g][b]['tp_with_opportunity'] for g in rare),'rare_observed_recall_ge75pct':all(l[g][a]['tp_with_opportunity']>=.75*l[g][a]['observed_opportunity'] and l[g][a]['observed_opportunity']>0 for g in rare),'broad_tp_retained_ge90pct':all(l[g][a]['tp']>=.9*l[g][b]['tp'] for g in broad),'wrong_increase_le1pp':all(s[g][a]['all']['wrong']<=s[g][b]['all']['wrong']+.01 for g in REGIMES),'context_loss_le3pp':s['outside_context'][a]['all']['correct']>=s['outside_context'][b]['all']['correct']-.03}

def main(out,n,quick):
 st=time.monotonic();d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':REGIMES,'arms':ARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'budget':60,'primary':'shared_alt with retained guards/patches','noise_grid':GRID.tolist(),'noise_prior_weights':GW.tolist(),'source_count':NS,'threshold':.85,'form_threshold':.5,'cell_threshold':.8}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Kaynak güvenilirliği'});emit('LAB_ELI5',{'text':'Bir bilginin kendisi mi yanlış, yoksa onu anlatan kaynak mı yanılıyor?'} )
  for j in range(n):
   seed=(6100000000 if quick else 6200000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for k,g in enumerate(REGIMES):
    sd=seed+100+k;actual_reg={'echo_offgrid':'echo','echo_rare':'outside_rare'}.get(g,g);pool,exam,truth,_,dirty=target_multi(sd,actual_reg,prior,t,u);base=int(np.random.default_rng(sd).integers(4));tt=(t+1)%4 if g=='shifted' else t;bt=CMAT[base*12+tt*3+u];rows,rates=shared_trace(sd+100000000,pool,truth,g)
    assert len(pool)==len(exam)==48 and not set(pool)&set(exam) and all(x[0] in pool for x in rows)
    targets[g]={'pool':pool,'exam':exam,'truth':truth.tolist(),'trace':rows,'source_rates':rates.tolist(),**evaluate(rows,prior,exam,truth,dirty,bt)}
   d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Kaynak güvenilirliği','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='New seeds and new fixed passive observation schedule, not an exact replay of previous results. Synthetic shared source IDs supplied, source corruption independent conditional on latent cell truth except exact copies. Exact inference for discrete eta grid and polynomial rho quadrature, not continuous eta. Fixed priors/thresholds, legacy patches and guards retained in primary; raw arm diagnostic. No active selector, teacher or Brain writes. Intent labels may differ from actual exceptions. Smoke descriptive only.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,2 if a.quick else a.steps,a.quick)
