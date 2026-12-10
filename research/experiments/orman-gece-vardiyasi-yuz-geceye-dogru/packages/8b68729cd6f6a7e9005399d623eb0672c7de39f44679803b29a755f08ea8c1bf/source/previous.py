from generator import *
ID='orman-kademeli-kalkan'; N=512
REG=('related','shifted','noisy','outside_parity','outside_context','outside_rare','echo','outside_unseen')
ARMS=('guard','tier3','tier2_diagnostic')

def assess(data,prior,exam,truth):
 pred,acc,_,details=patch(data,prior,guard=True)
 clean=dedup(data);p=posterior(clean,prior);_,bad,stable,_=evidence(clean,p)
 badn=[int((bad&(F==f)).sum()) for f in range(4)]
 accepted=[any(x['form']==f and x['accepted'] for x in details) for f in range(4)]
 results={};veto={}
 for name,threshold in (('guard',99),('tier3',3),('tier2_diagnostic',2)):
  v=np.array([n>=threshold and not a for n,a in zip(badn,accepted)])
  aa=acc&~v[F];assert not np.any(aa&~acc)
  results[name]=scores(pred,aa,exam,truth);veto[name]=v.tolist()
 return {'scores':results,'bad_counts':badn,'accepted_patch':accepted,'veto':veto,'prediction':pred.tolist(),'original_accept':acc.tolist(),'patches':details}

def summarize_new(d):
 n=len(d['worlds']);d['summary']={};d['paired']={};d['count_histograms']={};d['safety_intervals']={}
 # Predeclared paired comparisons; normal intervals are approximate at small risk.
 tests=len(REG)*2*2*2;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests));d['primary_tests']=tests
 for g in REG:
  rows=[w['targets'][g] for w in d['worlds']];v={a:np.array([r['scores'][a] for r in rows]) for a in ARMS};v={a:x[:,:,:2]/x[:,:,2:3] for a,x in v.items()}
  d['summary'][g]={a:{k:v[a].mean(0)[i].tolist() for i,k in enumerate(('all','joint_form','other_forms'))} for a in ARMS}
  d['count_histograms'][g]={'joint_form':np.bincount([r['bad_counts'][3] for r in rows],minlength=13).tolist(),'veto_counts':{a:np.sum([r['veto'][a] for r in rows],axis=0).tolist() for a in ARMS}}
  for a in ARMS[1:]:
   delta=v[a]-v['guard'];m=delta.mean(0);se=delta.std(0,ddof=1)/math.sqrt(n) if n>1 else np.zeros_like(m)
   for i,k in enumerate(('all','joint_form')):
    for j,metric in enumerate(('correct','wrong')):d['paired'][f'{g}_{a}_vs_guard_{k}_{metric}']={'mean':float(m[i,j]),'lower':float(m[i,j]-z*se[i,j]),'upper':float(m[i,j]+z*se[i,j]),'n':n}
  # One-sided distribution-free upper bound for mean chain loss, empirical Bernstein (independent bounded chains), simultaneous 4 outside x 2 scopes.
  if g.startswith('outside'):
   for i,k in enumerate(('all','joint_form')):
    x=v['tier3'][:,i,1];delta=.05/8;L=math.log(2/delta);ub=min(1,float(x.mean()+math.sqrt(2*x.var(ddof=1)*L/n)+7*L/(3*(n-1)))) if n>1 else 1.
    d['safety_intervals'][g+'_'+k]={'mean':float(x.mean()),'upper':ub,'method':'empirical Bernstein, Bonferroni 8'}
 s=d['summary'];d['screening']={'tier3':{'parity_joint_wrong_lt3':s['outside_parity']['tier3']['joint_form'][1]<.03,'unseen_joint_wrong_lt3':s['outside_unseen']['tier3']['joint_form'][1]<.03,'outside_all_wrong_lt1_5':all(s[g]['tier3']['all'][1]<.015 for g in REG if g.startswith('outside')),'related_correct_gt97':s['related']['tier3']['all'][0]>.97,'rare_joint_correct_loss_le3pp':s['outside_rare']['guard']['joint_form'][0]-s['outside_rare']['tier3']['joint_form'][0]<=.03,'context_joint_correct_loss_le5pp':s['outside_context']['guard']['joint_form'][0]-s['outside_context']['tier3']['joint_form'][0]<=.05}}
 d['screening']['tier3']['all_descriptive_pass']=all(d['screening']['tier3'].values())

def main_new(out,n,quick):
 st=time.monotonic();d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':REG,'arms':ARMS,'initial_budget':48,'extension_attempts':12,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'primary_policy':'tier3 fixed; tier2 diagnostic only, never selected on test','thresholds':'parity and unseen joint wrong <3%; all outside all wrong <1.5%; related all correct >97%; rare loss <=3pp; context loss <=5pp; descriptive only'}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Kademeli Kalkan — bağımsız sınav'});emit('LAB_ELI5',{'text':'Orman bir kuralı doğrulayamazsa çok sayıda çelişki gördüğü anlam biçiminde tahminde bulunmuyor. Yeni dünyalarda doğru bilgileri ne kadar koruduğuna bakıyoruz.'})
  for j in range(n):
   seed=(5300000000 if quick else 5400000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for i,g in enumerate(REG):
    pool,exam,truth,initial,data=make_target(seed+100+i,g,prior,t,u);assert set(pool).isdisjoint(exam) and len(pool)==len(exam)==48 and len(data)==60 and data[:48]==initial and all(x[0] in pool for x in data)
    targets[g]={'pool':pool,'exam':exam,'truth':truth.tolist(),'trace':data,**assess(data,prior,exam,truth)}
   d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Kademeli Kalkan','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize_new(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='New random chains, same synthetic generator and fixed old LOCO patch admission. New threshold chosen from preceding smoke; fixed before this independent test. Tier2 is diagnostic only. No teacher or prequential rule acceptance tested here. Source IDs supplied; same observation traces in all arms. Only prediction masking, not persistent Brain writes. Descriptive thresholds are not risk certificates; empirical Bernstein upper bounds conservative and same generator only. No guarantee under distribution shift.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main_new(a.output,4 if a.quick else a.steps,a.quick)
