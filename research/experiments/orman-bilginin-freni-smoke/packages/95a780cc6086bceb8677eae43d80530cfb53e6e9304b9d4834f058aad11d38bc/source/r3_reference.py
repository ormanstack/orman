"""20-night synthetic bridge. Learner never receives truth/exam; actual runtime Brain untouched."""
from prior_run import *
import tempfile, copy, os
import r2_reference as r2
ID='orman-yuz-geceye-kopru-r3'; N=24; NIGHTS=20
REGS=('delayed','stack','noisy','retention','drift'); ARMS=('sleep','dream','combined','sleep_extra','r2_combined')
# all thresholds frozen before full run. Development uses distinct seeds.

def native(x):
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,np.ndarray):return x.tolist()
 raise TypeError(type(x))
def jwrite(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,default=native,sort_keys=True,separators=(',',':')));os.replace(tmp,p)
def snapshot(s):return json.loads(json.dumps(s,default=native))
def new_state():return dict(root=None,base_forms=[],guards=[False]*96,patches=[],pending=[],journal=[],history=[],teacher=[],anchors={},version=0,guard_since=[0]*96,contested=[False]*96,base_checks=[],counter=[],root_since=0,root_archive=[],root_status="UNVERIFIED")
def key(c):return (int(c['form']),int(c['mi']),int(c['delta']),int(c['root']))
def region(c):return np.flatnonzero((F==c['form'])&MATCH[c['mi']])
def predict_brain(s):
 p=np.full(96,-1,int);ok=np.zeros(96,bool)
 if s['root'] is not None:
  p=CMAT[s['root']].copy();ok=np.array(s['guards'],bool)&~np.array(s['contested'],bool)&np.isin(F,s['base_forms'])
  for c in s['patches']:
   ix=region(c);p[ix]=CMAT[c['root'],ix]^c['delta'];ok[ix]=True
 return p,ok

def sim(seed,g):
 r=np.random.default_rng(seed);t=int(r.integers(4));u=int(r.integers(3));ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();_,p=source(r,ns,vs,t,u);prior=.65*p+.35*UNIFORM
 root=int(r.integers(4))*12+t*3+u;base=CMAT[root].copy();forms=r.permutation(4).tolist();patch=[]
 # disjoint masks on same form in stack, separate groups in other worlds.
 bit=int(r.integers(1,4));m=[-1]*4;m[bit]=int(r.integers(2));m2=m.copy();m2[bit]=1-m[bit]
 for f,mask,start in [(forms[0],m,4 if g=='delayed' else 6),(forms[0] if g=='stack' else forms[1],m2,11)]:
  patch.append((f,MASKS.index(tuple(mask)),int(r.integers(1,8)),start))
 if g=='noisy':patch=patch[:1]
 if g=='drift':patch=[]
 if g=='retention':patch[0]=(patch[0][0],patch[0][1],patch[0][2],3);patch[1]=(patch[1][0],patch[1][1],patch[1][2],7)
 train=[];val=[];exam=[]
 for f in range(4):
  ix=r.permutation(np.flatnonzero(F==f)).tolist();train+=ix[:10];val+=ix[10:18];exam+=ix[18:]
 assert len(set(train+val+exam))==96
 return prior,base,patch,forms,train,val,exam

def drift_target(base):
 # Same hypothesis family; change only in environment, not in learner.
 candidates=[x for x in CMAT if sum(np.any(x[F==f]!=base[F==f]) for f in range(4))>=3]
 return max(candidates,key=lambda x:int(np.sum(x!=base)))

def environment(seed,g,night,base,patch,forms,train,val):
 r=np.random.default_rng(seed+night*1000003);truth=base.copy()
 for f,mi,delta,start in patch:
  if night>=start:truth[(F==f)&MATCH[mi]]^=delta
 if g=='drift' and night>=11:truth=drift_target(base).copy()
 rates=np.full(NS,.04);rates[int(r.integers(NS))]=.30
 if g=='noisy' and night>=6:rates[:]=[.18,.30,.38]
 gap=g=='delayed' and 4<=night<=8
 quiet=g=='retention' and 7<=night<=18
 # All ordinary acquisition and validation share this environment's access policy.
 # During gap only one ordinary source per train cell; no validation. No labels enter policy.
 available={}
 for i in train+val:
  if quiet and F[i]==forms[0]:continue
  for s in range(NS):
   if gap and (i in val or s!=i%NS):continue
   # Noisy stress: some cells have only one accessible source, in both train and validation.
   # Same access for all arms, no privileged verification.
   if g=='noisy' and night>=6 and i%3==0 and s!=i%NS:continue
   y=int(r.integers(8)) if r.random()<rates[s] else int(truth[i]);available[i,s]=(i,y,s,night*1000+i*NS+s)
 teacher={}
 for i in train:
  if quiet and F[i]==forms[0]:continue
  teacher[i]=None if r.random()<.2 else int(r.integers(8)) if r.random()<(.35 if g=='noisy' and night>=6 else .10) else int(truth[i])
 return truth,available,teacher

def unique_latest(rows):
 # A repeated source never counts as a second independent witness.
 return list({(int(i),int(s)):(int(i),int(y),int(s),int(e)) for i,y,s,e in rows}.values())
def consensus(rows,teach=()):
 tr={};td=dict(teach)
 for i in {z[0] for z in rows}:
  ys=[y for j,y,s,e in unique_latest(rows) if j==i];c=collections.Counter(ys);y,n=c.most_common(1)[0]
  if len(c)==1 and (n>=2 or (n==1 and td.get(i)==y)):tr[i]=y
 return tr

def generate(rows,teach,root):
 base=CMAT[root];tr=consensus(rows,teach);opts=[]
 for f in range(4):
  for mi,m in enumerate(MASKS):
   support=[i for i in tr if F[i]==f and MATCH[mi,i]]
   if len(support)<2:continue
   ds={int(tr[i]^base[i]) for i in support}
   if len(ds)!=1 or 0 in ds:continue
   if any(len({int(FEATURE[i,d]) for i in support})<2 for d,v in enumerate(m) if v==-1):continue
   opts.append(dict(root=int(root),form=f,mi=mi,mask=list(m),delta=next(iter(ds)),support=sorted(support),complexity=sum(v!=-1 for v in m)))
 return sorted(opts,key=lambda c:(-len(c['support']),c['complexity'],c['mi'],c['form']))

def night_step(state,prior,available,teacher,train,val,arm,night):
 # API boundary: available reports accessible only after chosen query; never gold or exam.
 s=snapshot(state);events=[];newrows=[];answers=[];asked=set();used=set();trainset=set(train);valset=set(val)
 # bounded recent memory (no regime/change labels). Per source newest observation only.
 hist=[r for r in s['history'] if night-r[3]//1000<=2]
 teachhist=[(i,y) for n,i,y in s['teacher'] if night-n<=2 and y is not None]
 def rows():return unique_latest(hist+newrows)
 def observe(q):
  assert q in available and q not in used;used.add(q);newrows.append(available[q]);events.append(dict(type='ordinary',cell=q[0],source=q[1],answer=available[q][1]))
 # Common warm-up: all arms see balanced, independently corroborated cells in nights 1–2.
 # Source ordering is fixed by observable identifiers, not outcomes.
 warm=0
 if night<=2:
  for f in range(4):
   ff=[i for i in train if F[i]==f]
   for i in ff[(night-1)*2:night*2]:
    for z in (night%NS,(night+1)%NS):
     if (i,z) in available:observe((i,z));warm+=1
 def pair(i):
  return [z for z in [(i+night+k)%NS for k in range(NS)] if (i,z) in available and (i,z) not in used][:2]
 # Protected 24 ordinary opportunities; extra-cost comparator gets 30 ordinary.
 budget=30 if arm=='sleep_extra' else 24
 for start in range(warm,budget,3):
  a=infer(rows(),prior,'two')
  opts=sorted((q for q in available if q[0] in trainset and q not in used),key=lambda q:(q[0],q[1]))
  scores={q:float(a['acq'][q])*max(.2,1-float(a['dirty'][F[q[0]]]))+(.05 if q not in {(i,z) for i,y,z,e in rows()} else 0.) for q in opts}
  for k in range(min(3,budget-start)):
   left=[q for q in opts if q not in used];q=(max(left,key=lambda q:(scores[q],-q[0],-q[1])) if arm!='dream' else min(left,key=lambda q:((q[0]+night*7)%96,q[1]))) if left else None
   if q is not None:observe(q)
 # Dream only for observed unresolved cells with insufficient independent access now.
 # Additional cap 6; no teacher observations enter the base posterior.
 if arm in ('dream','combined'):
  a=infer(rows(),prior,'two');seen={i for i,y,z,e in rows()};tr=consensus(rows())
  known={i for i,y in teachhist}
  cands=[i for i in teacher if i in seen and i not in tr and i not in known and sum((i,z) in available for z in range(NS))<2]
  ranked=sorted(((.8*value(a['prob'][i],.10),i) for i in cands),reverse=True)
  for tv,i in ranked[:6]:
   if tv<=.04:continue
   asked.add(i);y=teacher[i];events.append(dict(type='teacher',cell=i,answer=y));s['teacher'].append([night,i,y])
   if y is not None:answers.append((i,y))
 # frozen candidate generation before validation; existing pending candidates retained.
 a=infer(rows(),prior,'two');root=s['root'] if s['root'] is not None else int(a['root'].argmax());base=CMAT[root];tr=consensus(rows())
 # Two-stage root/form admission. Validation is disjoint from training/exam.
 # For drift, only evidence since root admission is eligible; no old votes.
 training=unique_latest([r for r in hist+newrows if r[0] in trainset]);tr=consensus(training)
 teacher_evidence=teachhist+answers
 def validate_form(f,candidate):
  cells=[i for i in val if F[i]==f]
  cells=cells[(night-1)%len(cells):]+cells[:(night-1)%len(cells)]
  for i in cells:
   ss=pair(i)
   if len(ss)==2 and sum(q[0] in valset for q in used)+2<=16:
    for z in ss:observe((i,z))
    yy=[available[i,z][1] for z in ss]
    return dict(cell=i,sources=ss,answers=yy,expected=int(CMAT[candidate,i]),passed=all(y==CMAT[candidate,i] for y in yy))
  return None
 def support_forms(candidate,rr,post):
  votes=consensus(rr);return [f for f in range(4) if sum(F[i]==f and y==CMAT[candidate,i] for i,y in votes.items())>=2 and post['dirty'][f]<=.15]
 if s['root'] is not None:
  recent=[r for r in training if r[3]//1000>s['root_since']]
  # A root change needs corroborated alternative evidence distributed across forms.
  # Confirmed existing patch scopes are excluded from root-change evidence.
  excluded={i for c in s['patches'] for i in region(c)}
  recent=[r for r in recent if r[0] not in excluded]
  if recent:
   ap=infer(recent,prior,'two');alt=int(ap['root'].argmax());vv=consensus(recent)
   forms_alt=support_forms(alt,recent,ap)
   conflicts=[i for i,y in vv.items() if y==CMAT[alt,i] and y!=CMAT[s['root'],i] and F[i] in forms_alt]
   if alt!=s['root'] and ap['root'][alt]>=.90 and len(conflicts)>=4 and len({int(F[i]) for i in conflicts})>=2:
    checks=[validate_form(f,alt) for f in forms_alt];passed=[f for f,q in zip(forms_alt,checks) if q and q['passed']]
    if len(passed)>=2:
     old=s['root'];s['root_archive'].append(dict(night=night,root=old,patches=s['patches'],anchors=s['anchors'],base_forms=s['base_forms']))
     s['journal'].append(dict(night=night,op='root_contested',root=old,alternative=alt,conflicts=conflicts,checks=checks));s['root_status']='CONTESTED'
     # Atomic retirement/re-admission after independent checks; old knowledge archived, not overwritten.
     for k in ('patches','pending','counter','base_forms'):s[k]=[]
     s['anchors']={};s['guards']=[False]*96;s['contested']=[False]*96;s['guard_since']=[0]*96
     s['root']=alt;s['root_since']=night;s['root_status']='VERIFIED_ROOT';s['base_forms']=passed;s['version']+=1
     s['journal'].append(dict(night=night,op='root_reverified',root=alt,forms=passed,checks=checks))
     training=unique_latest([r for r in newrows if r[0] in trainset]);teacher_evidence=answers
 if s['root'] is None:
  candidate=int(a['root'].argmax());ff=support_forms(candidate,training,a)
  if a['root'][candidate]>=.90 and len(ff)>=2:
   checks=[validate_form(f,candidate) for f in ff];passed=[f for f,q in zip(ff,checks) if q and q['passed']]
   if len(passed)>=2:
    s['root']=candidate;s['root_since']=night;s['root_status']='VERIFIED_ROOT';s['base_forms']=passed;s['version']+=1
    s['journal'].append(dict(night=night,op='root',root=candidate,forms=passed,checks=checks))
 # Permit other forms separately; failed or inaccessible checks never unlock.
 if s['root'] is not None:
  root=s['root'];base=CMAT[root];tr=consensus(training)
  for f in support_forms(root,training,a):
   if f in s['base_forms']:continue
   q=validate_form(f,root)
   if q and q['passed']:
    s['base_forms'].append(f);s['version']+=1;s['journal'].append(dict(night=night,op='base_form',form=f,check=q))
 vused=sum(q[0] in valset for q in used)
 if s['root'] is not None:
  root=s['root'];base=CMAT[root];tr=consensus(training)
  oldkeys={key(c) for c in s['patches']};pending={key(c):c for c in s['pending'] if c['root']==root}
  # Don't admit mere teacher statements. Independent observations are mandatory at validation.
  for c in generate(training,teacher_evidence,root):
   if key(c) not in oldkeys and key(c) not in pending:
    c=dict(c,created=night,teacher_supported=any(i not in tr for i in c['support']));pending[key(c)]=c;s['journal'].append(dict(night=night,op='candidate',candidate=c))
  remain=[]
  for c in sorted(pending.values(),key=lambda c:(c['created'],-len(c['support']),c['complexity'],c['mi'])):
   if key(c) in oldkeys:continue
   ix=set(region(c));clash=any(ix&set(region(p)) and c['delta']!=p['delta'] for p in s['patches'])
   if clash:
    s['journal'].append(dict(night=night,op='conflict_hold',candidate=c));remain.append(c);continue
   # Avoid promoting candidates that add no new scope.
   if ix and ix<=set(i for p in s['patches'] if p['delta']==c['delta'] for i in region(p)):continue
   eligible=[]
   for i in val:
    if i not in ix:continue
    ss=pair(i)
    if len(ss)>=2:eligible.append((i,ss[:2]))
   eligible.sort(key=lambda q:(-min(sum(FEATURE[q[0]]!=FEATURE[j]) for j in c['support']),q[0]))
   if len(eligible)<2 or vused+4>16:
    remain.append(c);continue
   checks=[]
   for i,ss in eligible[:2]:
    for z in ss:observe((i,z));vused+=1
    checks.append(dict(cell=i,answers=[available[i,z][1] for z in ss],sources=ss,expected=int(base[i]^c['delta'])))
   if not all(all(y==q['expected'] for y in q['answers']) for q in checks):
    s['journal'].append(dict(night=night,op='reject',candidate=c,checks=checks));continue
   # Append only. Check earlier validated patch anchors before commit; never use exam to admit.
   trial=snapshot(s);trial['patches'].append(dict(c,admitted=night,checks=checks));pp,oo=predict_brain(trial)
   if any(not oo[int(i)] or pp[int(i)]!=y for i,y in s['anchors'].items()):
    s['journal'].append(dict(night=night,op='anchor_rollback',candidate=c));remain.append(c);continue
   s=trial;s['version']+=1;s['journal'].append(dict(night=night,op='admit',candidate=c,checks=checks));oldkeys.add(key(c))
   for q in checks:s['anchors'][str(q['cell'])]=q['expected']
  s['pending']=remain[:96]
 # Persistent per-cell permissions. Absence of evidence never revokes.
 # Root and form evidence are ordinary-only. Contradiction requires the same alternative
 # from distinct sources AFTER grant; scope proposals must have multiple distinct witnesses.
 rr=rows();post=infer(rr,prior,'two');trusted=consensus(rr)
 if s['root'] is not None:
  base=CMAT[s['root']];gu=np.array(s['guards'],bool);co=np.array(s['contested'],bool)
  previous_gu=gu.copy();previous_co=co.copy()
  # Persist counterevidence by (cell, source), replace only by a NEW independent report.
  # For ungranted cells use form's earliest grant night as reference; no gold labels.
  counter={(i,z):(i,y,z,e) for i,y,z,e in s['counter']}
  for i,y,z,e in newrows:
   starts=[s['guard_since'][j] for j in np.flatnonzero(F==F[i]) if s['guard_since'][j]>0]
   if starts and e//1000>min(starts):counter[i,z]=(i,y,z,e)
  s['counter']=list(counter.values());confirmed={}
  for i in {q[0] for q in counter.values()}:
   cc=collections.Counter(y for j,y,z,e in counter.values() if j==i and y!=base[i] and e//1000>s['guard_since'][i])
   if cc and cc.most_common(1)[0][1]>=2:confirmed[i]=cc.most_common(1)[0][0]
  patchcells={i for c in s['patches'] for i in region(c)}
  for f in range(4):
   ix=np.flatnonzero(F==f);support=sum(F[i]==f and y==base[i] for i,y in trusted.items())
   conflicts=[i for i in confirmed if F[i]==f and i not in patchcells]
   # Local suspension and tentative scope learned from independent post-grant reports.
   for i in conflicts:co[i]=True
   for candidate in generate(list(counter.values()),(),s['root']):
    if candidate['form']!=f or not set(candidate['support'])<=set(conflicts):continue
    # All support must be corroborated post-permission. Do not suspend known patch scope.
    for i in region(candidate):
     if i not in patchcells:co[i]=True
   if f not in s['base_forms'] or support<2:continue
   # Grant only on posterior evidence, not a teacher report; never overwrite old permission.
   eligible=ix[(post['prob'][ix,base[ix]]>=.85)&~co[ix]&~gu[ix]]
   for i in eligible:
    gu[i]=True;s['guard_since'][i]=night
  s['guards']=gu.tolist();s['contested']=co.tolist()
  if np.any(gu!=previous_gu) or np.any(co!=previous_co):
   s['version']+=1;s['journal'].append(dict(night=night,op='base_permissions',granted=np.flatnonzero(gu&~previous_gu).tolist(),contested=np.flatnonzero(co&~previous_co).tolist(),confirmed=[int(i) for i in confirmed]))
 s['history']=unique_latest(hist+newrows);s['teacher']=[q for q in s['teacher'] if night-q[0]<=2]
 s['journal'].append(dict(night=night,op='snapshot',version=s['version'],guards=s['guards'],base_forms=s['base_forms']))
 assert sum(e['type']=='ordinary' and e['cell'] in trainset for e in events)<=budget
 assert sum(e['type']=='teacher' for e in events)<=6
 assert sum(e['type']=='ordinary' and e['cell'] in valset for e in events)<=16
 return s,events

def score(s,truth,base,exam,previous):
 p,o=predict_brain(s);ix=np.array(exam);correct=o&(p==truth);wrong=o&(p!=truth);ex=truth!=base
 covered=set(i for c in s['patches'] for i in region(c))&set(exam);oldloss=0;oldn=0
 if previous:
  oldp,oldo,oldtruth=previous;stable=oldo&(oldp==oldtruth)&(oldtruth==truth);oldn=int(stable[ix].sum());oldloss=int((stable&~correct)[ix].sum())
 return dict(correct=int(correct[ix].sum()),wrong=int(wrong[ix].sum()),total=len(ix),exception_correct=int((correct&ex)[ix].sum()),exception_total=int(ex[ix].sum()),normal_correct=int((correct&~ex)[ix].sum()),normal_total=int((~ex)[ix].sum()),patch_wrong=sum(bool(wrong[i]) for i in covered),patch_coverage=len(covered),old_loss=oldloss,old_total=oldn,prediction=p.tolist(),accept=o.tolist()),(p,o,truth.copy())

def main(out,n,quick,dev_full=False):
 st=time.monotonic();d=dict(version=ID,state='running',config=dict(lineages=n,nights=NIGHTS,regimes=REGS,arms=ARMS,dev_only=quick or dev_full,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}),worlds=[],runs=[]);step=0;regs=('delayed',) if quick else REGS; nights=3 if quick else NIGHTS;planned=n*len(regs)*nights
 try:
  emit('LAB_RUN',dict(index=1,total=2,arm='Yirmi gece'));emit('LAB_ELI5',dict(text='Orman öğrendiği bilgiyi gece gece saklıyor, doğruluyor ve eski bilgiyi koruyor.'))
  with tempfile.TemporaryDirectory(prefix='orman-bridge-') as td:
   for j in range(n):
    for k,g in enumerate(regs):
     seed=(6930000000 if quick or dev_full else 6920000000)+j*10000+k*100;prior,base,patch,forms,train,val,exam=sim(seed,g);states={a:(r2.new_state() if a=='r2_combined' else new_state()) for a in ARMS};prev={a:None for a in ARMS};nw=[];paths={a:Path(td)/f'{j}-{g}-{a}.json' for a in ARMS};last6={}
     for night in range(1,nights+1):
      truth,avail,teacher=environment(seed,g,night,base,patch,forms,train,val);records={}
      for arm in ARMS:
       before=json.loads(paths[arm].read_text()) if paths[arm].exists() else states[arm];s,ev=(r2.night_step(before,prior,avail,teacher,train,val,'combined',night) if arm=='r2_combined' else night_step(before,prior,avail,teacher,train,val,arm,night));p0,o0=predict_brain(s);jwrite(paths[arm],s);s=json.loads(paths[arm].read_text());p1,o1=predict_brain(s);replay=bool(np.array_equal(p0,p1) and np.array_equal(o0,o1));assert replay
       m,prev[arm]=score(s,truth,base,exam,prev[arm]);m.update(replay=replay,pending=len(s['pending']),admitted=len(s['patches']),version=s['version'],events=ev,journal=s['journal'][len(states[arm]['journal']):],root=s['root'],granted_cells=sum(s['guards']),contested_cells=sum(s['contested']),verified_forms=list(s['base_forms']),root_status=s.get('root_status','R2'),root_revisions=len(s.get('root_archive',[])));states[arm]=s
       if night==6:last6[arm]=(p1.copy(),o1.copy(),truth.copy())
       if night==20 and g=='retention' and arm in last6:
        pp,oo,tt=last6[arm];ix=np.array([i for i in exam if F[i]==forms[0]]);mask=oo&(pp==tt)&(tt==truth);m['retention_total']=int(mask[ix].sum());m['retention_loss']=int((mask&~(o1&(p1==truth)))[ix].sum())
       records[arm]=m
      nw.append(dict(night=night,truth=truth.tolist(),arms=records,available_count=len(avail)));step+=1;emit('LAB_PROGRESS',dict(step=step,steps=planned,overall_completed=step,overall_planned=planned,overall_unit='dünya/gece'))
     d['worlds'].append(dict(seed=seed,regime=g,train=train,validation=val,exam=exam,base=base.tolist(),night_records=nw,final_brain=states));jwrite(Path(out),d)
  emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));summary(d);d['state']='complete';d['runs']=[dict(arm='Yirmi gece',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:d['elapsed_seconds']=time.monotonic()-st;jwrite(Path(out),d)

def summary(d):
 out={};allm=[]
 for g in sorted({w['regime'] for w in d['worlds']}):
  worlds=[w for w in d['worlds'] if w['regime']==g];out[g]={}
  for arm in ARMS:
   m=[n['arms'][arm] for w in worlds for n in w['night_records']];last=[w['night_records'][-1]['arms'][arm] for w in worlds];allm+=m
   out[g][arm]={k:sum(x.get(k,0) for x in m) for k in ('correct','wrong','total','exception_correct','exception_total','normal_correct','normal_total','patch_wrong','patch_coverage','old_loss','old_total','retention_loss','retention_total')};out[g][arm].update(final_exception_correct=sum(x['exception_correct'] for x in last),early_exception_auc=sum(n['arms'][arm]['exception_correct'] for w in worlds for n in w['night_records'] if 9<=n['night']<=11),postgap_exception_auc=sum(n['arms'][arm]['exception_correct'] for w in worlds for n in w['night_records'] if 9<=n['night']<=20),ordinary_train=sum(e['type']=='ordinary' and e['cell'] in w['train'] for w in worlds for n in w['night_records'] for e in n['arms'][arm]['events']),final_admitted=sum(x['admitted'] for x in last),teacher_calls=sum(e['type']=='teacher' for x in m for e in x['events']),all_replay=all(x['replay'] for x in m),wrong_teacher=sum(e['type']=='teacher' and e['answer'] is not None and e['answer']!=n['truth'][e['cell']] for w in worlds for n in w['night_records'] for e in n['arms'][arm]['events']))
  if g=='delayed':
   for a in ARMS:out[g][a]['gap_admissions']=sum(e['op']=='admit' for w in worlds for n in w['night_records'] if 4<=n['night']<=8 for e in n['arms'][a]['journal'])
 d['summary']=out
 # paired lineage-level diagnostic; never count individual cells as independent samples.
 comparisons={}
 for g in out:
  ww=[w for w in d['worlds'] if w['regime']==g];comparisons[g]={}
  for arm in ('sleep','dream','sleep_extra','r2_combined'):
   diff=[sum(n['arms']['combined']['exception_correct']-n['arms'][arm]['exception_correct'] for n in w['night_records'] if 9<=n['night']<=11) for w in ww];pos=sum(x>0 for x in diff);neg=sum(x<0 for x in diff);nn=pos+neg;pval=sum(math.comb(nn,i) for i in range(pos,nn+1))/2**nn if nn else 1.
   comparisons[g][arm]=dict(differences=diff,positive=pos,negative=neg,one_sided_sign_p=pval)
 d['paired_comparisons']=comparisons
 if d['config']['dev_only']:d['screening']={'dev_only':True};return
 stable_regs=[g for g in out if g!='drift'];c=[out[g]['combined'] for g in stable_regs];noisy=out['noisy'];delayed=out['delayed'];ret=out['retention']['combined'];gates={'old_nonregression':all(x['old_loss']==0 for x in c) and sum(x['old_total'] for x in c)>0,'patch_safe_nonvacuous':sum(x['patch_coverage'] for x in c)>0 and sum(x['patch_wrong'] for x in c)==0,'noisy_noninferior':noisy['combined']['correct']>=noisy['sleep']['correct'] and noisy['combined']['wrong']<=noisy['sleep']['wrong'],'synergy_descriptive':delayed['combined']['early_exception_auc']>max(delayed['sleep']['early_exception_auc'],delayed['dream']['early_exception_auc']),'synergy_paired_sign_screen':all(comparisons['delayed'][a]['one_sided_sign_p']<=.05 for a in ('sleep','dream','sleep_extra')),'synergy_vs_extra_ordinary':delayed['combined']['early_exception_auc']>delayed['sleep_extra']['early_exception_auc'],'normal_coverage_ge95_after_warmup':all(sum(n['arms']['combined']['normal_correct'] for w in d['worlds'] if w['regime']==g for n in w['night_records'] if n['night']>=5)>=.95*sum(n['arms']['combined']['normal_total'] for w in d['worlds'] if w['regime']==g for n in w['night_records'] if n['night']>=5) for g in stable_regs),'base_wrong_no_increase':sum(x['wrong'] for x in c)<=sum(out[g]['sleep']['wrong'] for g in stable_regs),'serialization':all(x['replay'] for x in allm),'gap_no_promotion':all(delayed[a]['gap_admissions']==0 for a in ARMS),'delayed_promotion_nonvacuous':any(e['op']=='admit' and 4<=e['candidate']['created']<=8 and n['night']>=9 for w in d['worlds'] if w['regime']=='delayed' for n in w['night_records'] for e in n['arms']['combined']['journal']),'retention_nonvacuous':ret['retention_total']>0 and ret['retention_loss']==0};# Drift: evaluate actual changed cells and root transitions independently of stable gates.
 dw=[w for w in d['worlds'] if w['regime']=='drift'];recovered=0;wrong_after=0;eligible=0;revisions=0;drift_lags=[];transition_wrong=0
 for w in dw:
  first=w['night_records'][9]['arms']['combined'];last=w['night_records'][-1]['arms']['combined'];ix=np.array(w['exam']);before=np.array(w['night_records'][9]['truth']);after=np.array(w['night_records'][-1]['truth']);changed=ix[before[ix]!=after[ix]]
  if first['root'] is not None and len(changed):
   eligible+=1;revisions+=int(last['root_revisions']>0);drift_lags.append(next((n['night']-11 for n in w['night_records'][10:] if any(e['op']=='root_reverified' for e in n['arms']['combined']['journal'])),None));transition_wrong+=sum(n['arms']['combined']['wrong'] for n in w['night_records'][10:]);pred=np.array(last['prediction']);ok=np.array(last['accept']);recovered+=int(last['root_revisions']>0 and np.all(ok[changed]&(pred[changed]==after[changed])));wrong_after+=int(np.sum(ok[changed]&(pred[changed]!=after[changed])))
 d['drift_diagnostic']=dict(eligible=eligible,revisions=revisions,fully_recovered=recovered,final_wrong_changed_cells=wrong_after,revision_lags=drift_lags,wrong_during_nights_11_20=transition_wrong)
 gates['drift_revision_nonvacuous']=eligible>=.9*len(dw) and revisions>=.9*eligible and recovered>=.9*eligible;gates['drift_final_no_wrong']=eligible>0 and wrong_after==0
 stable_false_revisions=sum(np.array_equal(CMAT[e['root']],np.array(w['base'])) for w in d['worlds'] if w['regime']!='drift' for n in w['night_records'] for e in n['arms']['combined']['journal'] if e['op']=='root_contested')
 d['stable_false_root_retirements']=stable_false_revisions;gates['stable_root_no_false_retirement']=stable_false_revisions==0
 # Report R2 matched control separately, including unchanged world comparisons.
 d['matched_r2']={g:{'r3':out[g]['combined'],'r2':out[g]['r2_combined']} for g in out}
 gates['noisy_teacher_stress_nonvacuous']=noisy['combined']['wrong_teacher']>0
 d['screening']=gates
 d['limitations']='R3: staged root/form locks; root revision archives old root and its patches after corroborated multi-form evidence and independent validation. No isolated patch revision or automatic local permission reinstatement. Noisy teacher stress may remain vacuous; gate records this. Matched R2 control uses identical world seeds and reports. Synthetic fixed 96-cell feature world, XOR masks, 20 nights, small smoke. Root locked until corroborated alternative; append-only patches, conflict hold (no isolated revision of genuinely changed old patches). Independent source means distinct simulator source, teacher simulated; candidate selection heuristic, source reports may recur across nights but same source never two witnesses. Base permissions persist, observed local conflicts and independently supported tentative scopes suspend permissions; unseen true changes can still cause wrong base predictions. R2 control does not retract old root or verified patches; R3 can retire root and dependent patches only on multi-form root-change evidence. No automatic reinstatement of contested cells. Teacher budget additional, extra ordinary comparator controls maximum cost but not actual cost. Early AUC nights 9–11, cumulative 9–20; final retained. Anchor protection only committed patch anchors. No production Brain write. Descriptive synergy only; no statistical readiness conclusion. Fixed train/validation/exam splits; validation cells are reused across nights, so later validation is not a fresh holdout of earlier nights. Try uses serialized state only; source pairs fixed by cell/night for fairness. Root/base-form support is limited; drift scenario is a controlled global root change. Thresholds are proposed, not user-approved safety certification.'
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--dev-full',action='store_true');a=p.parse_args();main(a.output,1 if a.quick or a.dev_full else a.steps,a.quick,a.dev_full)
