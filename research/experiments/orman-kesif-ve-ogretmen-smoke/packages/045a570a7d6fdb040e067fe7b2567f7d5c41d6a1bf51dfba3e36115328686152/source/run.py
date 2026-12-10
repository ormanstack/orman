from two_scale import *
import collections
ID='orman-kesif-ve-ogretmen-smoke';N=24
REGIMES=('related','noisy','echo','outside_rare','echo_rare','outside_context','outside_parity','random_triple','mixed_double','outside_unseen','teacher_gap')
ARMS=('old_passive','two_passive','old_active','two_active','two_boundary','extra_ordinary','dream_gate','dream_forced')
FEATURE=np.array([[o,(s>>0)&1,(s>>1)&1,(s>>2)&1] for o,s,n,v in CELLS]);MASKS=list(itertools.product((-1,0,1,2),(-1,0,1),(-1,0,1),(-1,0,1)))
MATCH=np.array([np.all((np.array(m)==-1)|(FEATURE==m),axis=1) for m in MASKS])
def env(seed,pool,truth,g):
 r=np.random.default_rng(seed);rates=np.full(NS,.22 if g=='noisy' else .04)
 if g.startswith('echo'):rates[int(r.integers(NS))]=.30 if g=='echo' else .24
 reports={(i,s):(i,int(r.integers(8)) if r.random()<rates[s] else int(truth[i]),s,i*NS+s) for i in pool for s in range(NS)}
 teacher={i:None if r.random()<.20 else int(r.integers(8)) if r.random()<(.15 if g=='noisy' else .05) else int(truth[i]) for i in pool}
 order=r.permutation(pool).tolist();first={}
 for f in range(4):
  ids=[i for i in order if F[i]==f];first.update(zip(ids,r.permutation(np.tile(np.arange(NS),4)).tolist()))
 passive=[reports[i,first[i]] for i in order]
 for f in range(4):
  for i in r.choice([i for i in order if F[i]==f],3,replace=False):passive.append(reports[i,int(r.choice([s for s in range(NS) if s!=first[i]]))])
 initial=[row for f in range(4) for row in [x for x in passive[:48] if F[x[0]]==f][:3]]
 return rates,reports,teacher,passive,initial

def pick(a,rows,pool):
 scores=a['acq'].copy();allowed=np.zeros_like(scores,dtype=bool);allowed[pool,:]=True
 for i,y,s,e in rows:allowed[i,s]=False
 scores*=np.maximum(.20,1-a['dirty'][F,None]);scores[~allowed]=-np.inf
 return tuple(map(int,np.unravel_index(scores.argmax(),scores.shape))) if allowed.any() else None

def active(initial,prior,pool,reports,kind):
 rows=list(initial)
 while len(rows)<60:rows.append(reports[pick(infer(rows,prior,kind),rows,pool)])
 return rows

def score(a,exam,truth,dirty,rows):
 pred=a['prob'].argmax(1);ok=a['prob'].max(1)>=.85
 return {'scores':measure(pred,ok,exam,truth,dirty),'prediction':pred.tolist(),'accept':ok.tolist(),'dirty':a['dirty'].tolist(),'rho':a['rho'].tolist(),'cell':a['cell'].tolist(),'source_eta':a['eta'].tolist(),'observed':sorted(set(x[0] for x in rows)),'multi_source':sorted(i for i in set(x[0] for x in rows) if len({s for j,y,s,e in rows if j==i})>=2)}

def boundaries(rows,prior,pool,a,exam,truth,dirty,seed):
 r=np.random.default_rng(seed);val=set(i for f in range(4) for i in r.choice([x for x in pool if F[x]==f],4,replace=False));train=[v for v in rows if v[0] not in val];va=[v for v in rows if v[0] in val];p=infer(train,prior);root=p['root'];base=CMAT[root.argmax()];result=score(a,exam,truth,dirty,rows);pred=np.array(result['prediction']);ok=np.array(result['accept']);notes=[]
 def trusted(rr):
  out={}
  for i in set(x[0] for x in rr):
   votes=collections.Counter(y for j,y,s,e in rr if i==j);y,n=votes.most_common(1)[0]
   if n>=2 and len(votes)==1:out[i]=y
  return out
 tr=trusted(train);vt=trusted(va)
 for f in range(4):
  candidates=[]
  if root.max()<.85:continue
  for mi,m in enumerate(MASKS):
   support=[i for i in tr if F[i]==f and MATCH[mi,i]]
   if len(support)<2:continue
   ds={int(tr[i]^base[i]) for i in support}
   if len(ds)!=1 or 0 in ds:continue
   if any(not any(FEATURE[i,d]!=FEATURE[j,d] and np.array_equal(np.delete(FEATURE[i],d),np.delete(FEATURE[j],d)) for i in support for j in support) for d,v in enumerate(m) if v==-1):continue
   candidates.append((len(support)*3-sum(v!=-1 for v in m),mi,next(iter(ds)),support))
  if not candidates:continue
  _,mi,delta,support=max(candidates,key=lambda c:(c[0],-c[1]));valid=[i for i in vt if F[i]==f and MATCH[mi,i]];contrad=[i for i in valid if vt[i]!=(base[i]^delta)];admit=bool(valid and not contrad);notes.append({'form':f,'mask':MASKS[mi],'delta':delta,'training':support,'validation':valid,'contradictions':contrad,'admitted':admit})
  if admit:
   ix=(F==f)&MATCH[mi];pred[ix]=base[ix]^delta;ok[ix]=True
 result.update(scores=measure(pred,ok,exam,truth,dirty),prediction=pred.tolist(),accept=ok.tolist(),patches=notes,validation_cells=sorted(map(int,val)));return result

def value(p,eta):
 channel=np.eye(8)*(1-eta)+eta/8;joint=p[:,None]*channel;py=joint.sum(0);after=joint/np.maximum(py,1e-300);return float(min(1.,5*(1-p.max()))-(py*np.minimum(1.,5*(1-after.max(0)))).sum())
def extra(rows,prior,pool,reports,teacher,gate,restricted=False):
 rows=list(rows);answers=[];asked=set();log=[]
 for _ in range(6):
  a=infer(rows,prior,'two',answers);used={(i,s) for i,y,s,e in rows};options=[(value(a['prob'][i],a['eta'][s]),i,s) for i,s in reports if (i,s) not in used and (not restricted or (i+2*s)%7==0)];ordinary,i0,s0=max(options,default=(0.,None,None));q=(i0,s0) if i0 is not None else None
  cand=[(.8*value(a['prob'][i],.05),i) for i in pool if i not in asked and any(x[0]==i for x in rows)]
  tv,i=max(cand,default=(0.,None));use=i is not None and (gate=='forced' or (gate=='gate' and tv>ordinary+.03 and tv>.05))
  if use:
   asked.add(i);y=teacher[i];log.append({'type':'teacher','cell':i,'answer':y,'estimated_value':tv,'ordinary_value':ordinary})
   if y is not None:answers.append((i,y))
  elif q is not None:rows.append(reports[q]);log.append({'type':'ordinary','cell':q[0],'source':q[1]})
  else:break
 return rows,answers,log,infer(rows,prior,'two',answers)

def summarize(d):
 d['summary']={}
 for g in d['config']['regimes']:
  targets=[w['targets'][g] for w in d['worlds']];m={}
  for arm in ARMS:
   rr=[t['arms'][arm] for t in targets];c,w,n=np.array([x['scores']['all'] for x in rr]).sum(0);tp=fp=observed=multi=actual=patches=teacher_calls=teacher_unknown=0
   for t,x in zip(targets,rr):
    gold=set(t['actual_exception']);obs=set(x['observed']);positive=set(np.flatnonzero(np.array(x['cell'])>=.8));tp+=len(positive&gold&obs);fp+=len((positive-gold)&obs);observed+=len(gold&obs);actual+=len(gold&set(t['pool']));multi+=len(gold&set(x['multi_source']));patches+=sum(p['admitted'] for p in x.get('patches',[]));teacher_calls+=sum(q['type']=='teacher' for q in x.get('queries',[]));teacher_unknown+=sum(q['type']=='teacher' and q['answer'] is None for q in x.get('queries',[]))
   m[arm]={'correct':float(c/n),'wrong':float(w/n),'abstain':float((n-c-w)/n),'cell_tp':tp,'cell_fp':fp,'observed_exception':observed,'pool_exception':actual,'independent_repeat_exception':multi,'patches_admitted':patches,'teacher_calls':teacher_calls,'teacher_unknown':teacher_unknown,'unique_cells_mean':float(np.mean([len(x['observed']) for x in rr]))}
  d['summary'][g]=m
 s=d['summary'];gs=list(s);rare=[g for g in gs if g in ('outside_rare','echo_rare')];clean=[g for g in gs if g in ('related','noisy','echo')];d['screening']={'sleep_active_repeat_gain':all(s[g]['two_active']['independent_repeat_exception']>=s[g]['two_passive']['independent_repeat_exception'] for g in rare),'sleep_rare_tp_gain':all(s[g]['two_active']['cell_tp']>s[g]['old_passive']['cell_tp'] for g in rare),'sleep_clean_loss_le3pp':all(s[g]['two_active']['correct']>=s[g]['old_passive']['correct']-.03 for g in clean),'sleep_wrong_increase_le1pp':all(s[g]['two_active']['wrong']<=s[g]['old_passive']['wrong']+.01 for g in gs),'boundary_no_wrong_increase':all(s[g]['two_boundary']['wrong']<=s[g]['two_active']['wrong'] for g in gs),'boundary_nonvacuous':sum(s[g]['two_boundary']['patches_admitted'] for g in gs)>0,'dream_nonvacuous':sum(s[g]['dream_gate']['teacher_calls'] for g in gs)>0,'dream_teacher_calls_le_forced':sum(s[g]['dream_gate']['teacher_calls'] for g in gs)<=sum(s[g]['dream_forced']['teacher_calls'] for g in gs),'dream_wrong_increase_le1pp':all(s[g]['dream_gate']['wrong']<=s[g]['extra_ordinary']['wrong']+.01 for g in gs)}

def main(out,n,quick):
 st=time.monotonic();regimes=('echo','outside_rare','outside_context','teacher_gap') if quick else REGIMES;d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':regimes,'arms':ARMS,'dev_only':quick,'budget':60,'extra_budget':6,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'priors':{'systematic':.1,'rare_cell':.025,'systematic_beta':[2,2]},'teacher_assumed_noise':.05,'teacher_availability':.8}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Sleep ve Dream'});emit('LAB_ELI5',{'text':'Orman hangi bilgiyi araştıracağını seçiyor, sınırlarını öğreniyor ve gerekirse öğretmene soruyor.'})
  for j in range(n):
   seed=(6300000000 if quick else 6400000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for k,g in enumerate(regimes):
    sd=seed+100+k;actual_reg='outside_rare' if g in ('echo_rare','teacher_gap') else g;pool,exam,truth,_,dirty=target_multi(sd,actual_reg,prior,t,u);base=int(np.random.default_rng(sd).integers(4));bt=CMAT[base*12+t*3+u];rates,reports,teacher,passive,initial=env(sd+100000000,pool,truth,g);assert not set(pool)&set(exam);arms={};traces={}
    for kind in ('old','two'):
     ar=active(initial,prior,pool,reports,kind)
     for tag,rows in [('passive',passive),('active',ar)]:
      assert len(rows)==60 and len(set((i,s) for i,y,s,e in rows))==60 and all(i in pool for i,y,s,e in rows)
      a=infer(rows,prior,kind);name=kind+'_'+tag;arms[name]=score(a,exam,truth,dirty,rows);traces[name]=rows
      if name=='two_active':
       arms['two_boundary']=boundaries(rows,prior,pool,a,exam,truth,dirty,sd+2)
      if name=='two_passive':
       for name2,gate in [('extra_ordinary','none'),('dream_gate','gate'),('dream_forced','forced')]:
        rr,ans,log,ap=extra(rows,prior,pool,reports,teacher,gate,g=='teacher_gap');assert all(i in pool for i,y in ans);arms[name2]=score(ap,exam,truth,dirty,rr);arms[name2]['queries']=log;traces[name2]=rr
    targets[g]={'pool':pool,'exam':exam,'truth':truth.tolist(),'actual_exception':np.flatnonzero(truth!=bt).tolist(),'dirty_truth':dirty,'source_rates':rates.tolist(),'arms':arms,'traces':traces};emit('LAB_PROGRESS',{'step':j*len(regimes)+k+1,'steps':n*len(regimes),'overall_completed':j*len(regimes)+k+1,'overall_planned':n*len(regimes),'overall_unit':'dünya/koşul'})
   d['worlds'].append({'seed':seed,'library_hash':hashobj(lib),'targets':targets})
  d['runs'].append({'arm':'Sleep ve Dream','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='Synthetic features and source IDs given. New seeds/schedule; old raw posterior comparator, not prior full guarded policy. Acquisition is joint cell/eta mutual information with heuristic form downweight, not exact advisor root-BALD; separate teacher risk is local, not whole-world EVSI. Dream starts independently from two_passive. Six extra slots with risk-ranked ordinary, gated teacher and forced teacher controls. Teacher simulated, 20% unknown, fixed assumed reliability. Teacher_gap restricts extra ordinary reports by fixed index mask, not truth. Mask candidates use XOR residual family and matched witnesses; heldout validation from pool, no exam access. No persistent writes, no safety certificate.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,1 if a.quick else a.steps,a.quick)
