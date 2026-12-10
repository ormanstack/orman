from isolation import assess_new, robust
from previous import *
ID='orman-anlamin-dayanikliligi-smoke'; N=24
REGIMES=('related','shifted','noisy','outside_parity','outside_context','outside_rare','echo','outside_unseen','random_single','random_double','random_triple','mixed_double')
ARMS=('isolated','multi','multi_quarantine')
SUBSETS=np.array(list(itertools.product((0,1),repeat=4)),bool)
# Independent Bernoulli prior, fixed before smoke. All 16 subsets possible.
LOGW=(SUBSETS*np.log(.10)+(~SUBSETS)*np.log(.90)).sum(1)
def infer(data,prior):
 ll=np.zeros((4,len(CMAT)))
 for f in range(4):
  rows=[(i,y) for i,y,s in dedup(data) if F[i]==f]
  if rows:
   i,y=np.array(rows).T;ll[f]=np.log(np.where(CMAT[:,i]==y,(1-EPS+EPS/8)*8,EPS)).sum(1)
 joint=LOGW[:,None]+(~SUBSETS).astype(float)@ll+np.log(np.tile(prior.ravel(),4)/4)[None,:]
 joint=normalize(joint);p=joint.sum(0);dirty=joint.sum(1)@SUBSETS
 return p,dirty

def target_multi(seed,g,prior,t,u):
 if g in REG:
  pool,exam,truth,initial,data=make_target(seed,g,prior,t,u)
  return pool,exam,truth,data,([3] if g.startswith('outside') else [])
 r=np.random.default_rng(seed);base=int(r.integers(4));truth=CMAT[base*12+t*3+u].copy();k={'random_single':1,'random_double':2,'random_triple':3,'mixed_double':2}[g];dirty=sorted(r.choice(4,k,replace=False).tolist())
 for f in dirty:
  kind=int(r.integers(3))
  for i in np.flatnonzero(F==f):
   o,s,n,v=CELLS[i]
   if g=='mixed_double' and f==dirty[0] and s!=7:continue
   truth[i]=s^(7 if s.bit_count()%2 else 1<<o) if kind==0 else (((s<<1)&7)|(s>>2)) if kind==1 else s^(1<<((o+1)%3))
 pool=[];exam=[];initial=[]
 for f in range(4):
  a=r.permutation(np.flatnonzero(F==f));pool+=a[:12].tolist();exam+=a[12:].tolist();initial+=a[:2].tolist()
 outcomes={i:[(i,int(r.integers(8)) if r.random()<.04 else int(truth[i]),i*100+j) for j in range(60)] for i in pool}
 def obs(i,data):return outcomes[i][sum(j==i for j,y,s in data)]
 data=[obs(i,[]) for i in initial];rr=np.random.default_rng(seed+1)
 while len(data)<60:
  if len(data)==48:rr=np.random.default_rng(seed+2)
  i=choose('sweep_neighbor',data,prior,pool,rr,48 if len(data)<48 else 60);data.append(obs(i,data))
 return pool,exam,truth,data,dirty

def measure(pred,a,exam,truth,dirty):
 e=np.array(exam);affected=np.isin(F[e],dirty);out={}
 for k,s in [('all',e),('affected',e[affected]),('other',e[~affected])]:
  out[k]=[int((a[s]&(pred[s]==truth[s])).sum()),int((a[s]&(pred[s]!=truth[s])).sum()),len(s)]
 return out

def trial_new(data,prior,exam,truth,dirty):
 old=assess_new(data,prior,exam,truth);op=np.array(old['prediction']['isolated']);oa=np.array(old['accept']['isolated']);p,q=infer(data,prior);pr=forecast(p);rp=pr.argmax(1);good,bad,_,_=evidence(dedup(data),p);pred=rp.copy();a=mask_near(good,bad)&(pr.max(1)>=.85)
 for f in range(4):
  ix=F==f
  if old['accepted_patch'][f]:pred[ix]=op[ix];a[ix]=oa[ix]
  else:a[ix]&=int(bad[ix].sum())<3
 # quarantine is a stricter diagnostic, not a selected winning method.
 b=a&~(q[F]>=.5)
 return {'scores':{k:measure(x,y,exam,truth,dirty) for k,x,y in [('isolated',op,oa),('multi',pred,a),('multi_quarantine',pred,b)]},'dirty_probability':q.tolist(),'dirty_truth':dirty,'prediction':{'isolated':op.tolist(),'multi':pred.tolist()},'accept':{'isolated':oa.tolist(),'multi':a.tolist(),'multi_quarantine':b.tolist()},'old_patch':old['accepted_patch']}

def report(d):
 d['summary']={};d['localization']={}
 for g in REGIMES:
  rows=[w['targets'][g] for w in d['worlds']];d['summary'][g]={}
  for arm in ARMS:
   d['summary'][g][arm]={}
   for s in ('all','affected','other'):
    x=np.array([r['scores'][arm][s] for r in rows]);c,w,n=x.sum(0);d['summary'][g][arm][s]={'correct':float(c/n) if n else None,'wrong':float(w/n) if n else None,'abstain':float((n-c-w)/n) if n else None,'n':int(n)}
  gold=np.array([[f in r['dirty_truth'] for f in range(4)] for r in rows]);q=np.array([r['dirty_probability'] for r in rows]);p=q>=.5
  d['localization'][g]={'tp':int((p&gold).sum()),'fp':int((p&~gold).sum()),'fn':int((~p&gold).sum()),'tn':int((~p&~gold).sum()),'brier':float(((q-gold)**2).mean()),'exact_subset':float((p==gold).all(1).mean())}
 s=d['summary'];hard=('random_double','random_triple','mixed_double');d['screening']={'multi_other_wrong_not_worse':all(s[g]['multi']['other']['wrong']<=s[g]['isolated']['other']['wrong'] for g in hard),'multi_other_correct_loss_le3pp':all(s[g]['multi']['other']['correct']>=s[g]['isolated']['other']['correct']-.03 for g in hard),'clean_correct_loss_le3pp':all(s[g]['multi']['all']['correct']>=s[g]['isolated']['all']['correct']-.03 for g in ('related','shifted','noisy','echo')),'multi_affected_wrong_not_worse':all(s[g]['multi']['affected']['wrong']<=s[g]['isolated']['affected']['wrong'] for g in hard)}

def main(out,n,quick):
 start=time.monotonic();d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':REGIMES,'arms':ARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'primary':'multi; quarantine diagnostic','prior_dirty_per_form':.1,'budget':60,'scope':'smoke, descriptive only'}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Çoklu anlam bozulması'});emit('LAB_ELI5',{'text':'Birden fazla anlam aynı anda bozulduğunda Orman sağlam anlamları koruyabiliyor mu?'} )
  for j in range(n):
   seed=(5700000000 if quick else 5800000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for i,g in enumerate(REGIMES):
    pool,exam,truth,data,dirty=target_multi(seed+100+i,g,prior,t,u);assert len(set(pool))==len(set(exam))==48 and not set(pool)&set(exam) and len(data)==60 and all(x[0] in pool for x in data)
    targets[g]={'pool':pool,'exam':exam,'truth':truth.tolist(),'trace':data,**trial_new(data,prior,exam,truth,dirty)}
   d['worlds'].append({'seed':seed,'library':lib,'library_hash':hashobj(lib),'targets':targets});emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':j+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Çoklu anlam bozulması','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});report(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-start;d['limitations']='Synthetic forms and source IDs supplied. Dirty subset is generator intent, not necessarily observable in every cell. No teacher, no durable writes. Legacy patches preserved in multi; strict diagnostic may veto them. Uniform noise assumption may be misspecified; same trace not equal compute. Smoke descriptive only; no safety certificate.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,2 if a.quick else a.steps,a.quick)
