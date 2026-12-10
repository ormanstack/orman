"""20-night synthetic bridge. Learner never receives truth/exam; actual runtime Brain untouched."""
from prior_run import *
from equivalence import infer, metadata, REPS
import tempfile, copy, os
import exception_policy as ep
import queue_policy as qp
import anchor_policy as apol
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

def night_step(state,prior,available,teacher,train,val,arm,night,accumulate=False,root_focus=False,soft_freeze=False,coverage=False,exception_focus=False,queue_focus=False,anchor_mode=None,ordinary_budget=None,passive=False,allow_patches=True,ungated=False,evidence_memory=False,gate_focus=False,total_budget=None,arbiter=None,arbiter_seed=0):
 # API boundary: available reports accessible only after chosen query; never gold or exam.
 s=snapshot(state);events=[];newrows=[];answers=[];asked=set();used=set();trainset=set(train);valset=set(val)
 # bounded recent memory (no regime/change labels). Per source newest observation only.
 hist=list(s['history']) if accumulate and s['root'] is None else [r for r in s['history'] if night-r[3]//1000<=2]
 if evidence_memory:
  # One latest observation per cell/source; bounded by domain, not calendar.
  cutoff=int(s['root_since']) if s.get('root_archive') else 0
  hist=unique_latest([r for r in s['history'] if r[3]//1000>=cutoff])
 # Separate root evidence: latest report per independent source/cell, never repeated votes.
 root_hist=list(s.get('root_evidence',[])) if accumulate else []
 if soft_freeze and s.get('freeze_since') is not None:
  hist=[r for r in s.get('freeze_evidence',[])+hist if r[3]//1000>=s['freeze_since']]
  hist=unique_latest(hist)
 diagnostics=[]
 known_anchors=apol.anchors(s,trainset) if anchor_mode else {}
 probe_plan=[]
 arbiter_started=False; arbiter_plan=[]; arbiter_teacher=[]; arbiter_asked=set()
 if arbiter is not None:import uncertainty_policy as up
 teachhist=[(i,y) for n,i,y in s['teacher'] if (evidence_memory or night-n<=2) and y is not None]
 if evidence_memory:
  tcut=max(int(s['root_since']) if s.get('root_archive') else 0,int(s.get('freeze_since') or 0))
  teachhist=list({i:y for n,i,y in s['teacher'] if n>=tcut and y is not None}.items())
 def rows():return unique_latest(hist+newrows)
 def observe(q):
  assert q in available and q not in used;used.add(q);newrows.append(available[q]);events.append(dict(type='ordinary',cell=q[0],source=q[1],answer=available[q][1]))
 # Common warm-up: all arms see balanced, independently corroborated cells in nights 1–2.
 # Source ordering is fixed by observable identifiers, not outcomes.
 budget=(30 if arm=='sleep_extra' else 24) if ordinary_budget is None else int(ordinary_budget)
 warm=0
 if night<=2:
  for f,j in ([(f,j) for f in range(4) for j in range(2)] if budget>=16 else [(f,j) for j in range(2) for f in range(4)]):
   ff=[i for i in train if F[i]==f];i=ff[(night-1)*2+j]
   for z in (night%NS,(night+1)%NS):
    if warm<budget and (i,z) in available:observe((i,z));warm+=1
 def pair(i):
  return [z for z in [(i+night+k)%NS for k in range(NS)] if (i,z) in available and (i,z) not in used][:2]
 # Protected 24 ordinary opportunities; extra-cost comparator gets 30 ordinary.
 budget=(30 if arm=='sleep_extra' else 24) if ordinary_budget is None else int(ordinary_budget)
 # Fixed outcome-blind interleaving, different order each night.
 passive_order={}
 for f in range(4):
  cells=[i for i in train if F[i]==f]; cells=cells[(night-1)%len(cells):]+cells[:(night-1)%len(cells)]
  for j,i in enumerate(cells):
   for z in range(NS):passive_order[i,z]=(j,(f+night)%4,(z+night+i)%NS)
 for start in range(warm,budget,3):
  a=infer(rows(),prior,'two')
  opts=sorted((q for q in available if q[0] in trainset and q not in used),key=lambda q:(q[0],q[1]))
  scores={q:float(a['acq'][q])*max(.2,1-float(a['dirty'][F[q[0]]]))+(.05 if q not in {(i,z) for i,y,z,e in rows()} else 0.) for q in opts}
  patchcells={i for c in s['patches'] for i in region(c)}
  focus_rows=unique_latest(root_hist+hist+newrows) if accumulate else rows()
  focus_rows=[r for r in focus_rows if r[0] in trainset and r[0] not in patchcells and (s['root'] is None or r[3]//1000>s['root_since'])]
  votes=consensus(focus_rows); conflicts=[i for i,y in votes.items() if s['root'] is not None and y!=CMAT[s['root'],i]]
  focus=root_focus and (s['root'] is None or (len(conflicts)>=2 and len({int(F[i]) for i in conflicts})>=2))
  if focus:
   af=infer(focus_rows,prior,'two')
   order=REPS[np.argsort(-af['root'][REPS])];h1=int(order[0]) if s['root'] is None else int(s['root']);h2=next(int(h) for h in order if int(h)!=h1)
   distinguish=CMAT[h1]!=CMAT[h2]
   diagnostics.append(dict(batch=start,focus=True,top=[h1,h2],posterior=float(af['root'][h1]),confirmed_conflicts=len(conflicts)))
  for k in range(min(3,budget-start)):
   left=[q for q in opts if q not in used]
   watch=qp.cross_check(s,newrows,left,a) if queue_focus else None
   if arbiter in ('tri_random','tri_top','tri_all','tri_teacher') and not arbiter_started and budget-len(used)==2:
    arbiter_started=True
    arbiter_plan,ti,detail=up.plan(s,newrows,left,tuple(teacher),arbiter,arbiter_seed)
    diagnostics.append(dict(stage='arbiter_plan',**detail))
    if ti is not None:
     y=teacher[ti];arbiter_asked.add(ti);events.append(dict(type='teacher',cell=ti,answer=y,purpose='anchor_arbiter'))
     if y is not None:arbiter_teacher.append((ti,y))
     # One reserved ordinary opportunity exchanged for one human question.
     # Teacher is deliberately not appended to patch/root learning histories.
     continue
   if arbiter_plan:
    q=arbiter_plan.pop(0);observe(q);diagnostics.append(dict(stage='arbiter_observe',cell=q[0],source=q[1]));continue
   if anchor_mode and not passive and not probe_plan:
    probe_plan=apol.probe(s,known_anchors,newrows,left,budget-len(used)) or []
   if passive:
    q=min(left,key=lambda q:passive_order[q]) if left else None
   elif probe_plan:
    q=probe_plan.pop(0);diagnostics.append(dict(stage='anchor_probe',cell=q[0],source=q[1]))
   elif watch is not None:
    q=watch;diagnostics.append(dict(stage='cross_watch',cell=q[0],source=q[1]))
   elif exception_focus and s['root'] is not None:
    rr=[r for r in rows() if r[0] in trainset]
    persistent=unique_latest([r for r in s.get('coverage_evidence',[])+rr if r[0] in trainset])
    q=ep.priority(s,rr,persistent,left,a,night)
    if q is None:q=max(left,key=lambda q:(scores[q],-q[0],-q[1])) if left else None
   elif gate_focus and (s['root'] is None or s.get('freeze_since') is not None or len(s['base_forms'])<4):
    from gate_policy import select
    q,reason=select(s,rows(),newrows,left,a,scores,trainset)
    if q is not None:diagnostics.append(dict(stage='gate_choice',cell=q[0],source=q[1],reason=reason))
   elif focus:
    # Recompute independent witness state after each query; no outcome access before selection.
    fr=unique_latest(focus_rows+[r for r in newrows if r[0] in trainset and r[0] not in patchcells]);vv=consensus(fr)
    ss={i:{z for j,y,z,e in fr if j==i} for i in train};counts=[sum(F[i]==f for i in vv) for f in range(4)]
    def priority(q):
     i,z=q;seen=ss.get(i,set());fresh=z not in seen;need=max(0,2-counts[int(F[i])]); unresolved=i not in vv
     # No form-dirtiness veto in root mode. Prefer corroboration, distinct predictions and underserved forms.
     return (float(af['acq'][q])*.35+.40*bool(distinguish[i])+.65*(fresh and len(seen)==1 and unresolved)+.40*(fresh and len(seen)==2 and unresolved)+.15*fresh+.20*need+.15*(1-float(af['eta'][z]))-.65*(i in vv and not distinguish[i])-.40*(not fresh and unresolved and len(seen)<NS),-i,-z)
    q=max(left,key=priority) if left else None
   else:q=(max(left,key=lambda q:(scores[q],-q[0],-q[1])) if arm!='dream' else min(left,key=lambda q:((q[0]+night*7)%96,q[1]))) if left else None
   if q is not None:observe(q)
 # Dream only for observed unresolved cells with insufficient independent access now.
 # Additional cap 6; no teacher observations enter the base posterior.
 if arm in ('dream','combined'):
  a=infer(rows(),prior,'two');seen={i for i,y,z,e in rows()};tr=consensus(rows())
  known={i for i,y in teachhist}
  cands=[i for i in teacher if i in seen and i not in tr and i not in known and i not in arbiter_asked and sum((i,z) in available for z in range(NS))<2]
  ranked=sorted(((.8*value(a['prob'][i],.10),i) for i in cands),reverse=True)
  for tv,i in ranked[:6-len(arbiter_asked)]:
   if tv<=.04:continue
   asked.add(i);y=teacher[i];events.append(dict(type='teacher',cell=i,answer=y));s['teacher'].append([night,i,y])
   if y is not None:answers.append((i,y))
 # frozen candidate generation before validation; existing pending candidates retained.
 a=infer(rows(),prior,'two');root=s['root'] if s['root'] is not None else int(a['root'].argmax());base=CMAT[root];tr=consensus(rows())
 # Two-stage root/form admission. Validation is disjoint from training/exam.
 # For drift, only evidence since root admission is eligible; no old votes.
 training=unique_latest([r for r in hist+newrows if r[0] in trainset]);tr=consensus(training)
 teacher_evidence=teachhist+answers
 # Early suspension from current-night independent, cross-form conflicts only.
 # Never use environment labels, exam cells or teacher answers.
 if soft_freeze and s['root'] is not None:
  expected,_=predict_brain(s); fresh=consensus([r for r in newrows if r[0] in trainset]);bad=[i for i,y in fresh.items() if y!=expected[i]]
  assessment=None
  if anchor_mode and (s.get('freeze_since') is not None or len({int(F[i]) for i in bad})>=2):
   assessment=apol.assess(s,known_anchors,[r for r in newrows if r[0] in trainset],anchor_mode) if arbiter is None else up.assess(s,known_anchors,[r for r in newrows if r[0] in trainset],arbiter,arbiter_teacher)
   diagnostics.append(dict(stage='anchor_assessment',**assessment))
  if s.get('freeze_since') is None and len({int(F[i]) for i in bad})>=2 and not (assessment and assessment['safe']):
   s['freeze_since']=night;s['freeze_cells']=bad;s['freeze_evidence']=[]
   s['journal'].append(dict(night=night,op='soft_freeze',cells=bad))
  if s.get('freeze_since') is not None:
   s['freeze_evidence']=unique_latest([r for r in s.get('freeze_evidence',[])+hist+newrows if r[0] in trainset and r[3]//1000>=s['freeze_since']])
   # Resolve false alarm only with independent new agreement at two original conflict forms.
   resolved=[i for i in s['freeze_cells'] if i in fresh and fresh[i]==expected[i]]
   if (not bad and len({int(F[i]) for i in resolved})>=2) or (assessment and assessment['safe']):
    s['journal'].append(dict(night=night,op='soft_release',cells=resolved));s['freeze_since']=None;s['freeze_cells']=[];s['freeze_evidence']=[]
 def validate_form(f,candidate):
  cells=[i for i in val if F[i]==f]
  cells=cells[(night-1)%len(cells):]+cells[:(night-1)%len(cells)]
  for i in cells:
   ss=pair(i)
   if len(ss)==2 and sum(q[0] in valset for q in used)+2<=16 and (total_budget is None or len(events)+2<=total_budget):
    for z in ss:observe((i,z))
    yy=[available[i,z][1] for z in ss]
    return dict(cell=i,sources=ss,answers=yy,expected=int(CMAT[candidate,i]),passed=all(y==CMAT[candidate,i] for y in yy))
  return None
 def support_forms(candidate,rr,post):
  votes=consensus(rr);return [f for f in range(4) if sum(F[i]==f and y==CMAT[candidate,i] for i,y in votes.items())>=2 and post['dirty'][f]<=.15]
 if s['root'] is not None:
  recent=unique_latest([r for r in (root_hist+hist+newrows if accumulate else training) if r[0] in trainset and r[3]//1000>s['root_since']])
  if evidence_memory and s.get('freeze_since') is None:
   # Do not use old pre-change evidence for the verified-root retirement test.
   recent=[r for r in recent if night-r[3]//1000<=2]
  if soft_freeze and s.get('freeze_since') is not None:
   recent=unique_latest(s['freeze_evidence'])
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
     old=s['root'];s['root_archive'].append(dict(night=night,root=old,patches=s['patches'],anchors=s['anchors'],base_forms=s['base_forms'],root_class=s.get('root_class')))
     s['journal'].append(dict(night=night,op='root_contested',root=old,alternative=alt,conflicts=conflicts,checks=checks));s['root_status']='CONTESTED'
     # Atomic retirement/re-admission after independent checks; old knowledge archived, not overwritten.
     for k in ('patches','pending','counter','base_forms'):s[k]=[]
     s['anchors']={};s['guards']=[False]*96;s['contested']=[False]*96;s['guard_since']=[0]*96
     s['root']=alt;s['root_class']=metadata(alt,prior);s['root_since']=night;s['root_status']='VERIFIED_ROOT';s['base_forms']=passed;s['version']+=1
     s['journal'].append(dict(night=night,op='root_reverified',root=alt,forms=passed,checks=checks))
     training=unique_latest([r for r in newrows if r[0] in trainset]);teacher_evidence=answers
     if soft_freeze:
      cutoff=s.get('freeze_since') or night
      hist=[r for r in hist if r[3]//1000>=cutoff];s['freeze_since']=None;s['freeze_cells']=[];s['freeze_evidence']=[]
     if evidence_memory:
      # Start a new epoch. Pre-change teacher reports and validation evidence cannot cross it.
      hist=[r for r in hist if r[3]//1000>=night];s['teacher']=[r for r in s['teacher'] if r[0]>=night]
     if coverage or exception_focus:s['coverage_evidence']=[]
 if s['root'] is None:
  candidate=int(a['root'].argmax());ff=support_forms(candidate,training,a)
  diagnostics.append(dict(stage='root_gate',candidate=candidate,posterior=float(a['root'][candidate]),forms=ff,consensus=len(tr),training_sources=len(training),dirty=a['dirty'].tolist()))
  if a['root'][candidate]>=.90 and len(ff)>=2:
   checks=[validate_form(f,candidate) for f in ff];passed=[f for f,q in zip(ff,checks) if q and q['passed']]
   diagnostics.append(dict(stage='validation',forms=ff,passed=passed,checks=checks))
   if len(passed)>=2:
    s['root']=candidate;s['root_class']=metadata(candidate,prior);s['root_since']=night;s['root_status']='VERIFIED_ROOT';s['base_forms']=passed;s['version']+=1
    s['journal'].append(dict(night=night,op='root',root=candidate,forms=passed,checks=checks))
 # Permit other forms separately; failed or inaccessible checks never unlock.
 if s['root'] is not None and not (soft_freeze and s.get('freeze_since') is not None):
  root=s['root'];base=CMAT[root];tr=consensus(training)
  for f in support_forms(root,training,a):
   if f in s['base_forms']:continue
   q=validate_form(f,root)
   if q and q['passed']:
    s['base_forms'].append(f);s['version']+=1;s['journal'].append(dict(night=night,op='base_form',form=f,check=q))
 vused=sum(q[0] in valset for q in used)
 if s['root'] is not None and not (soft_freeze and s.get('freeze_since') is not None):
  root=s['root'];base=CMAT[root];tr=consensus(training)
  oldkeys={key(c) for c in s['patches']};pending={key(c):c for c in s['pending'] if c['root']==root}
  # Don't admit mere teacher statements. Independent observations are mandatory at validation.
  generated=generate(training,teacher_evidence,root) if allow_patches else []
  if ungated and allow_patches:
   # Unsafe comparison: single source or teacher can supply an unverified candidate.
   # Keep root inference identical; only patch write guard is removed.
   weak={i:y for i,y,z,e in training};weak.update(teacher_evidence)
   fake=[(i,y,0,night*1000+i*NS) for i,y in weak.items()]
   generated=generate(fake,list(weak.items()),root)
   for i,y in weak.items():
    if y==base[i]:continue
    m=tuple(map(int,FEATURE[i]));generated.append(dict(root=int(root),form=int(F[i]),mi=MASKS.index(m),mask=list(m),delta=int(y^base[i]),support=[i],complexity=4))
   generated=generated[:16]
  if queue_focus:
   generated=qp.select_candidates(list(pending.values()),generated,val,pair)
  for c in generated:
   if key(c) not in oldkeys and key(c) not in pending:
    c=dict(c,created=night,teacher_supported=any(i not in tr for i in c['support']));pending[key(c)]=c;s['journal'].append(dict(night=night,op='candidate',candidate=c))
  remain=[]
  rejected=set()
  for c in sorted(pending.values(),key=qp.order if queue_focus else lambda c:(c['created'],-len(c['support']),c['complexity'],c['mi'])):
   if key(c) in oldkeys:continue
   ix=set(region(c));clash=any(ix&set(region(p)) and c['delta']!=p['delta'] for p in s['patches'])
   if clash:
    s['journal'].append(dict(night=night,op='conflict_hold',candidate=c));remain.append(c);continue
   # Avoid promoting candidates that add no new scope.
   if ix and ix<=set(i for p in s['patches'] if p['delta']==c['delta'] for i in region(p)):continue
   if queue_focus and not ungated and any(qp.broader(b,c) and key(b) not in rejected and key(b) not in oldkeys for b in pending.values()):
    remain.append(c);diagnostics.append(dict(stage='broader_pending',candidate=key(c)));continue
   if ungated:
    if sum(q.get('op')=='unsafe_admit' and q.get('night')==night for q in s['journal'])>=4:remain.append(c);continue
    s['patches'].append(dict(c,admitted=night,checks=[],unsafe=True));s['version']+=1;s['journal'].append(dict(night=night,op='unsafe_admit',candidate=c));oldkeys.add(key(c));continue
   eligible=[]
   for i in val:
    if i not in ix:continue
    ss=pair(i)
    if len(ss)>=2:eligible.append((i,ss[:2]))
   eligible.sort(key=lambda q:(-min(sum(FEATURE[q[0]]!=FEATURE[j]) for j in c['support']),q[0]))
   if queue_focus:
    eligible=qp.distinct_cells(eligible,c,list(pending.values()))
   if len(eligible)<2 or vused+4>16 or (total_budget is not None and len(events)+4>total_budget):
    if queue_focus:diagnostics.append(dict(stage='blocked_access' if len(eligible)<2 else 'blocked_budget',candidate=key(c)))
    remain.append(c);continue
   checks=[]
   for i,ss in eligible[:2]:
    for z in ss:observe((i,z));vused+=1
    checks.append(dict(cell=i,answers=[available[i,z][1] for z in ss],sources=ss,expected=int(base[i]^c['delta'])))
   if not all(all(y==q['expected'] for y in q['answers']) for q in checks):
    if queue_focus and not any(len(set(q['answers']))==1 and q['answers'][0]!=q['expected'] for q in checks):
     diagnostics.append(dict(stage='inconclusive',candidate=key(c),checks=checks));remain.append(c);continue
    rejected.add(key(c));s['journal'].append(dict(night=night,op='reject',candidate=c,checks=checks));continue
   # Append only. Check earlier validated patch anchors before commit; never use exam to admit.
   trial=snapshot(s);trial['patches'].append(dict(c,admitted=night,checks=checks));pp,oo=predict_brain(trial)
   if any(not oo[int(i)] or pp[int(i)]!=y for i,y in s['anchors'].items()):
    s['journal'].append(dict(night=night,op='anchor_rollback',candidate=c));remain.append(c);continue
   s=trial;s['version']+=1;s['journal'].append(dict(night=night,op='admit',candidate=c,checks=checks));oldkeys.add(key(c))
   for q in checks:s['anchors'][str(q['cell'])]=q['expected']
  diagnostics.append(dict(stage='queue_limit',overflow=max(0,len(remain)-96),before_limit=len(remain)))
  s['pending']=remain[:96]
 # Matched environment-only controls: any unused entitlement is spent on legal training queries.
 # No outcomes are accessed to set the entitlement. Extra observations may support permissions now,
 # and root/patch admission on a later visit; do not rerun the gate on the same night.
 if total_budget is not None:
  assert arm=='sleep' and len(events)<=total_budget
  before_fill=len(events)
  while len(events)<total_budget:
   left=sorted(q for q in available if q[0] in trainset and q not in used)
   if not left:break
   if passive:q=min(left,key=lambda q:passive_order[q])
   else:
    ap=infer(rows(),prior,'two');seen={(i,z) for i,y,z,e in rows()}
    scores={q:float(ap['acq'][q])*max(.2,1-float(ap['dirty'][F[q[0]]]))+(.05 if q not in seen else 0.) for q in left}
    if gate_focus and (s['root'] is None or s.get('freeze_since') is not None or len(s['base_forms'])<4):
     from gate_policy import select
     q,_=select(s,rows(),newrows,left,ap,scores,trainset)
    else:q=max(left,key=lambda q:(scores[q],-q[0],-q[1]))
   observe(q)
  diagnostics.append(dict(stage='budget_fill',count=len(events)-before_fill,unspent=total_budget-len(events)))
 # Persistent per-cell permissions. Absence of evidence never revokes.
 # Root and form evidence are ordinary-only. Contradiction requires the same alternative
 # from distinct sources AFTER grant; scope proposals must have multiple distinct witnesses.
 rr=rows();post=infer(rr,prior,'two');trusted=consensus(rr)
 if s['root'] is not None and not (soft_freeze and s.get('freeze_since') is not None):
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
 if accumulate:
  # Keep initial evidence until root is admitted. For revision retain only current root epoch evidence.
  s['root_evidence']=unique_latest([r for r in root_hist+hist+newrows if r[0] in trainset and (s['root'] is None or r[3]//1000>s['root_since'])])
 if (coverage or exception_focus) and s['root'] is not None:
  # Persist latest report per cell/source. New root uses only new epoch reports.
  cutoff=s['root_since'] if s.get('root_archive') else 0
  if soft_freeze and s.get('freeze_since') is not None:cutoff=max(cutoff,s['freeze_since'])
  s['coverage_evidence']=unique_latest([r for r in s.get('coverage_evidence',[])+hist+newrows if r[3]//1000>=cutoff])
 s['history']=unique_latest(hist+newrows);s['teacher']=[q for q in s['teacher'] if night-q[0]<=2] if not evidence_memory else list({q[1]:q for q in s['teacher'] if q[2] is not None}.values())
 s['journal'].append(dict(night=night,op='snapshot',version=s['version'],guards=s['guards'],base_forms=s['base_forms'],root_class=s.get('root_class')))
 assert sum(e['type']=='ordinary' and e['cell'] in trainset for e in events)<= (budget if total_budget is None else total_budget)
 assert total_budget is None or len(events)<=total_budget
 assert sum(e['type']=='teacher' for e in events)<=6
 assert sum(e['type']=='ordinary' and e['cell'] in valset for e in events)<=16
 if anchor_mode:
  # Keep prior verified anchors by root epoch; new corroboration becomes historical next night.
  if s['root']!=state['root']:known_anchors={}
  if s['root'] is not None:
   pp,_=predict_brain(s)
   for i,y in consensus([r for r in newrows if r[0] in trainset]).items():
    if y==pp[i] and i not in apol.patched(s) and int(F[i]) in s['base_forms']:known_anchors[i]=y
   s['anchor_memory']={str(i):int(y) for i,y in known_anchors.items()};s['anchor_root']=s['root']
 s['diagnostic']=diagnostics
 return s,events
