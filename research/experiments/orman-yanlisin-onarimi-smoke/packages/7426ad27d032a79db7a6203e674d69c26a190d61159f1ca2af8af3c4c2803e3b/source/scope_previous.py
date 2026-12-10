"""Paired acquisition diagnostic and independent boundary/teacher experiment.
No exam labels or coordinates enter acquisition, rule selection or admission.
"""
from prior_run import *
ID='orman-anlamin-kapsami-smoke'; N=24
REGIMES=('clean','structured','structured_noisy','sparse','unseen','teacher_gap')
ARMS=('sleep_base','sleep_patch','dream_base','dream_ordinary','dream_teacher','dream_ordinary_validated','dream_teacher_validated','dream_ordinary_patch','dream_teacher_patch')

def world(seed,t,u,g):
 r=np.random.default_rng(seed); base=int(r.integers(4)); truth=CMAT[base*12+t*3+u].copy(); bt=truth.copy(); f=int(r.integers(4)); m=(-1,)*4; delta=int(r.integers(1,8))
 if g in ('structured','structured_noisy','teacher_gap'):
  # Hidden mask, varied form, direction and bit. Not passed to learner.
  bit=int(r.integers(1,4)); m=list(m);m[bit]=int(r.integers(2));m=tuple(m);idx=(F==f)&MATCH[MASKS.index(m)];truth[idx]^=delta
 elif g=='sparse':truth[int(r.choice(np.flatnonzero(F==f)))]^=delta
 elif g=='unseen':
  for i in np.flatnonzero(F==f):
   o,s,_,_=CELLS[i];truth[i]=((s<<1)&7)|(s>>2)
 pool=[];train=[];val=[];exam=[]
 for k in range(4):
  a=r.permutation(np.flatnonzero(F==k)).tolist();train+=a[:9];val+=a[9:14];exam+=a[14:];pool+=a[:14]
 rates=np.full(NS,.22 if g=='structured_noisy' else .04);rates[int(r.integers(NS))]=.30
 reports={(i,s):(i,int(r.integers(8)) if r.random()<rates[s] else int(truth[i]),s,i*NS+s) for i in pool for s in range(NS)}
 teacher={i:None if r.random()<.20 else int(r.integers(8)) if r.random()<.10 else int(truth[i]) for i in train}
 initial=[reports[i,int(r.integers(NS))] for k in range(4) for i in [j for j in train if F[j]==k][:3]]
 passive=[reports[i,int(r.integers(NS))] for i in train];used={(i,s) for i,y,s,e in passive};remaining=[q for q in reports if q[0] in train and q not in used];r.shuffle(remaining);passive+= [reports[q] for q in remaining[:12]]
 return dict(truth=truth,bt=bt,train=train,val=val,exam=exam,pool=pool,rates=rates,reports=reports,teacher=teacher,initial=initial,passive=passive,dirty=[] if g=='clean' else [f],goldmask=m,delta=delta)

def trusted(rows,teacher=()):
 # teacher only affects candidate generation; ordinary corroboration required at the same cell.
 d={}; td=dict(teacher)
 for i in set(x[0] for x in rows):
  vs=[y for j,y,s,e in rows if j==i]; votes=collections.Counter(vs);y,n=votes.most_common(1)[0]
  if len(votes)==1 and (n>=2 or (n==1 and td.get(i)==y)):d[i]=y
 return d

def candidate(rows,prior,teacher=()):
 a=infer(rows,prior,'two',teacher);root=a['root'];base=CMAT[root.argmax()];tr=trusted(rows,teacher);out=[]
 if root.max()<.85:return a,base,out
 for f in range(4):
  opts=[]
  for mi,m in enumerate(MASKS):
   support=[i for i in tr if F[i]==f and MATCH[mi,i]]
   if len(support)<2:continue
   ds={int(tr[i]^base[i]) for i in support}
   if len(ds)!=1 or 0 in ds:continue
   if any(len({int(FEATURE[i,d]) for i in support})<2 for d,v in enumerate(m) if v==-1):continue
   delta=next(iter(ds));opts.append({'form':f,'mi':mi,'mask':m,'delta':delta,'support':support,'complexity':sum(v!=-1 for v in m)})
  out+=sorted(opts,key=lambda q:(-len(q['support']),q['complexity'],q['mi']))[:8]
 return a,base,out

def validation(rows,prior,teacher,val,reports,budget=12):
 a,base,opts=candidate(rows,prior,teacher);vr=[];used=set();selected=[]
 # freeze hypotheses before requesting validation. One candidate/form; independent source agreement on two held-out cells.
 for f in range(4):
  c=next((c for c in opts if c['form']==f),None)
  if c is None:continue
  ix=[i for i in val if F[i]==f and MATCH[c['mi'],i]]
  # coverage and veto: all queried matching cells must agree, not cherry-pick valid answers.
  ix=sorted(ix,key=lambda i:(-min(sum(FEATURE[i]!=FEATURE[j]) for j in c['support']),i))
  need=min(len(ix),2);available=(budget-len(vr))//2
  ix=ix[:min(need,available)]
  for i in ix:
   ss=np.argsort(a['eta'])[:2]
   for s in ss:vr.append(reports[i,int(s)]);used.add((i,int(s)))
  checks=[{'cell':i,'answers':[y for j,y,s,e in vr if j==i],'expected':int(base[i]^c['delta'])} for i in ix]
  selected.append(dict(c))
 # Equal validation budget across all arms; remaining cells fixed by heldout order.
 for i in val:
  if len(vr)>=budget:break
  if any(j==i for j,y,s,e in vr):continue
  for s in np.argsort(a['eta'])[:2]:vr.append(reports[i,int(s)])
 for c in selected:
  ix=sorted({i for i,y,s,e in vr if F[i]==c['form'] and MATCH[c['mi'],i]})
  checks=[{'cell':i,'answers':[y for j,y,s,e in vr if j==i],'expected':int(base[i]^c['delta'])} for i in ix]
  c.update(checks=checks,admitted=len(checks)>=2 and all(len(q['answers'])==2 and all(y==q['expected'] for y in q['answers']) for q in checks))
 # matched baseline receives exactly same validation observations; no additional fit of candidate.
 aa=infer(rows+vr,prior,'two');pred=aa['prob'].argmax(1);ok=aa['prob'].max(1)>=.85
 basepred=pred.copy();baseok=ok.copy()
 for c in selected:
  if c['admitted']:
   ix=(F==c['form'])&MATCH[c['mi']];pred[ix]=base[ix]^c['delta'];ok[ix]=True
 return aa,basepred,baseok,pred,ok,selected,vr

def teacher_extra(rows,prior,train,reports,teacher,gate,restricted):
 rows=list(rows);ans=[];log=[];asked=set()
 for _ in range(6):
  a,base,opts=candidate(rows,prior,ans);used={(i,s) for i,y,s,e in rows};tr=trusted(rows,ans);seen=set(x[0] for x in rows)
  # candidate disagreement across plausible boundary hypotheses plus local predictive uncertainty.
  def utility(i):
   ys={int(base[i])}; ys.update(int(base[i]^c['delta']) for c in opts if c['form']==F[i] and MATCH[c['mi'],i]);return .035*(len(ys)>1)+.12*(i in seen and i not in tr and any(y!=base[i] for j,y,s,e in rows if j==i))
  ordinary=max(((value(a['prob'][i],a['eta'][s])+utility(i),i,s) for i in train for s in range(NS) if (i,s) not in used and (not restricted or (i+2*s)%7==0)),default=(0,None,None));tv,i=max(((.8*(value(a['prob'][i],.10)+utility(i)),i) for i in train if i in seen and i not in asked),default=(0,None))
  if gate and i is not None and tv>ordinary[0]+.015 and tv>.04:
   asked.add(i);y=teacher[i];log.append({'type':'teacher','cell':i,'answer':y,'value':tv,'ordinary_value':ordinary[0]});
   if y is not None:ans.append((i,y))
  elif ordinary[1] is not None:
   _,i,s=ordinary;rows.append(reports[i,s]);log.append({'type':'ordinary','cell':i,'source':s})
  else:break
 return rows,ans,log

def snap(a,pred,ok,w,rows):
 exam=np.array(w['exam']);gold=w['truth'];exc=gold!=w['bt'];return {'scores':measure(pred,ok,w['exam'],gold,w['dirty']),'exception_exam':[int((ok[exam]&exc[exam]&(pred[exam]==gold[exam])).sum()),int((ok[exam]&exc[exam]&(pred[exam]!=gold[exam])).sum()),int(exc[exam].sum())],'normal_exam':[int((ok[exam]&~exc[exam]&(pred[exam]==gold[exam])).sum()),int((ok[exam]&~exc[exam]&(pred[exam]!=gold[exam])).sum()),int((~exc[exam]).sum())],'prediction':pred.tolist(),'accept':ok.tolist(),'cell':a['cell'].tolist(),'observed':sorted(set(x[0] for x in rows))}

def evaluate_patch(rows,prior,ans,w):
 a,b,bo,p,o,patches,vr=validation(rows,prior,ans,w['val'],w['reports']);s=snap(a,b,bo,w,rows+vr);v=snap(a,p,o,w,rows+vr);v['patches']=patches;v['validation_trace']=vr
 # exam-only audit after prediction frozen
 covered=set(i for i in w['exam'] for c in patches if c['admitted'] and F[i]==c['form'] and MATCH[c['mi'],i]);v['coverage']={'exam':len(covered),'exception':sum(w['truth'][i]!=w['bt'][i] for i in covered),'wrong':sum(o[i] and p[i]!=w['truth'][i] for i in covered),'new_correct':sum(o[i] and p[i]==w['truth'][i] and not(bo[i] and b[i]==w['truth'][i]) for i in covered)};return s,v

def summarize(d):
 d['summary']={}
 for g in d['config']['regimes']:
  r=[x['targets'][g] for x in d['worlds']];out={}
  for arm in ARMS:
   xs=[x['arms'][arm] for x in r];c,w,n=np.sum([x['scores']['all'] for x in xs],axis=0);out[arm]={'correct':float(c/n),'wrong':float(w/n),'abstain':float((n-c-w)/n),'exception_exam':np.sum([x['exception_exam'] for x in xs],axis=0).tolist(),'normal_exam':np.sum([x['normal_exam'] for x in xs],axis=0).tolist(),'patches_admitted':sum(c['admitted'] for x in xs for c in x.get('patches',[])),'coverage':{k:sum(x.get('coverage',{}).get(k,0) for x in xs) for k in ('exam','exception','wrong','new_correct')},'teacher_calls':sum(q['type']=='teacher' for x in xs for q in x.get('queries',[])),'teacher_unknown':sum(q['type']=='teacher' and q['answer'] is None for x in xs for q in x.get('queries',[]))}
  for kind in ('old','two'):
   out[kind+'_acquisition']={str(b):{key:sum(x['acquisition'][kind][str(b)][key] for x in r) for key in ('tp','fp','seen_exception','repeat_exception','normal_repeats','exam_correct','exam_wrong','exam_total')} for b in (42,48,60)}
  d['summary'][g]=out
 s=d['summary'];gs=list(s);struct=[g for g in gs if g in ('structured','structured_noisy','teacher_gap')];d['screening']={'sleep_nonvacuous_coverage':sum(s[g]['sleep_patch']['coverage']['exception'] for g in struct)>0,'sleep_new_correct':sum(s[g]['sleep_patch']['coverage']['new_correct'] for g in struct)>0,'sleep_no_wrong_increase':all(s[g]['sleep_patch']['wrong']<=s[g]['sleep_base']['wrong']+.005 for g in gs),'dream_nonvacuous':sum(s[g]['dream_teacher']['teacher_calls'] for g in gs)>0,'dream_patch_coverage':sum(s[g]['dream_teacher_patch']['coverage']['exception'] for g in struct)>0,'dream_no_wrong_increase':all(s[g]['dream_teacher_patch']['wrong']<=s[g]['dream_ordinary_patch']['wrong']+.005 for g in gs),'dream_exception_gain':sum(s[g]['dream_teacher_patch']['exception_exam'][0] for g in struct)>sum(s[g]['dream_ordinary_patch']['exception_exam'][0] for g in struct)}

def main(out,n,quick):
 st=time.monotonic();regs=('structured','teacher_gap') if quick else REGIMES;d={'version':ID,'state':'running','worlds':[],'runs':[],'config':{'lineages':n,'regimes':regs,'arms':ARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')},'budgets':[42,48,60],'boundary_validation_max':12,'dream_extra':6}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Sleep ve Dream'});emit('LAB_ELI5',{'text':'Orman öğrendiği istisnanın yeni durumlarda işe yarayıp yaramadığını sınamadan kabul etmiyor.'})
  for j in range(n):
   seed=(6500000000 if quick else 6600000000)+j*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM;targets={}
   for k,g in enumerate(regs):
    w=world(seed+100+k,t,u,g);assert not(set(w['train'])&set(w['val']) or set(w['pool'])&set(w['exam']));acq={};traces={};arms={}
    for kind in ('old','two'):
     rows=list(w['initial']);stats={}
     while len(rows)<=60:
      a=infer(rows,prior,kind)
      if len(rows) in (42,48,60):
       gold=set(np.flatnonzero(w['truth']!=w['bt']));seen=set(x[0] for x in rows);rep={i for i in seen if sum(j==i for j,y,s,e in rows)>=2};pos=set(np.flatnonzero(a['cell']>=.8));sc=snap(a,a['prob'].argmax(1),a['prob'].max(1)>=.85,w,rows)['scores']['all'];stats[str(len(rows))]={'tp':len(gold&seen&pos),'fp':len((seen&pos)-gold),'seen_exception':len(gold&seen),'repeat_exception':len(gold&rep),'normal_repeats':sum(i not in gold for i,y,s,e in rows)-len(seen-gold),'exam_correct':sc[0],'exam_wrong':sc[1],'exam_total':sc[2]}
      if len(rows)==60:break
      rows.append(w['reports'][pick(a,rows,w['train'])])
     acq[kind]=stats;traces[kind]=rows
    arms['sleep_base'],arms['sleep_patch']=evaluate_patch(traces['two'],prior,[],w)
    a=infer(w['passive'],prior,'two');arms['dream_base']=snap(a,a['prob'].argmax(1),a['prob'].max(1)>=.85,w,w['passive'])
    for gate,name in ((False,'dream_ordinary'),(True,'dream_teacher')):
     rows,ans,log=teacher_extra(w['passive'],prior,w['train'],w['reports'],w['teacher'],gate,g=='teacher_gap');a=infer(rows,prior,'two',ans);arms[name]=snap(a,a['prob'].argmax(1),a['prob'].max(1)>=.85,w,rows);arms[name]['queries']=log;arms[name+'_validated'],arms[name+'_patch']=evaluate_patch(rows,prior,ans,w);traces[name]=rows
    targets[g]={'train':w['train'],'validation':w['val'],'exam':w['exam'],'truth':w['truth'].tolist(),'base_truth':w['bt'].tolist(),'arms':arms,'acquisition':acq,'traces':traces};step=j*len(regs)+k+1;emit('LAB_PROGRESS',{'step':step,'steps':n*len(regs),'overall_completed':step,'overall_planned':n*len(regs),'overall_unit':'dünya/koşul'})
   d['worlds'].append({'seed':seed,'library_hash':hashobj(lib),'targets':targets})
  d['runs'].append({'arm':'Sleep ve Dream','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-st;d['limitations']='Synthetic 96-cell world. 36 train, 20 validation, 40 exam; held-out validation selected by frozen candidate, never exam; 12 extra ordinary validation observations per arm, matched baseline gets same data. Dream starts independently with 48 passive ordinary observations plus six attempts; final validated baseline does not use raw teacher answers. Dedicated validation access is not subject to teacher_gap restriction. Teacher simulated, can be wrong/unknown, answers require ordinary agreement to support candidates. XOR masks only, heuristic utility and bounded risk, no permanent Brain writes. Smoke descriptive, not safety certification.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,1 if a.quick else a.steps,a.quick)
