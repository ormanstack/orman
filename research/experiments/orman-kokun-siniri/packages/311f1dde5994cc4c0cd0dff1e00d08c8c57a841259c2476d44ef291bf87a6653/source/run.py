"""Equal target evidence; separate seen/unseen cells and conditional kinship test."""
from primitives import *
ID='orman-kokun-siniri'; N=1024; EPS=.12; OPEN=.05; PI=.65; TH=.85; ALPHA=.5
REG=('paired','derived_only','lexical_trap','double_suffix','shifted','outside','root_shift','noisy')
ARMS=('cold_uniform','mixture_uniform','cold_table','mixture_table','structural_table','structural_veto')
BUD=(4,12,24,48); UBASE=np.ones(4)/4; SOURCE_BASE=np.array([.34,.27,.05,.34]); GROUP=('shared_invertible','shared_noninjective','false_distinct','false_equivalent')
FIELDS=('unseen_correct','unseen_wrong','unseen_total','seen_correct','seen_wrong','seen_total','stem_correct','stem_wrong','stem_abstain')
def lse(x):
 m=np.max(x);return float(m+np.log(np.exp(x-m).sum()))
def candidates(rows,vs):
 ss=[]
 for row in rows:
  v=row['text'].split()[1];s={v}
  if v.endswith(vs) and len(v)>len(vs):s.add(v[:-len(vs)])
  ss.append(s)
 return sorted(set.intersection(*ss))
def predictions(rows,root,ns,vs):
 vals=[]
 for row in rows:
  noun,verb=row['text'].split();found=[(i,x) for i,x in enumerate(NOUNS) if noun in (x,x+ns)]
  if len(found)!=1 or verb not in (root,root+vs):vals.append(np.full(48,-1));continue
  i,x=found[0];vals.append(CACHE[i,row['before'],int(noun!=x),int(verb!=root)])
 return np.asarray(vals).T

def learned(r,ns,vs,t,u):
 trace=[]
 for i in range(8):
  a=VERBS[i];base=int(r.choice(4,p=SOURCE_BASE));cells=[]
  for nm,vm in ((0,0),(1,0),(0,1),(1,1)):
   sub=[x for x in CELLS if x[2:]==(nm,vm)];cells.extend(sub[j] for j in r.choice(len(sub),4,replace=False))
  trace.append({'anchor':a,'records':[record(x,a,ns,vs,base,t,u,r,.04)[0] for x in cells],'role':'fit' if i<6 else 'source_validation'})
 lib,p=fit_source(trace)
 # Estimate base support from raw source likelihoods, never source truth labels.
 # Dirichlet pseudo-counts, only fit donors. Validation assesses transform library as before.
 b=np.ones(4)
 for task in trace[:6]:
  l=ll(task['records'],task['anchor'],ns,vs).reshape(4,12)
  b+=normalize(lse_per_base(l,p))
 b/=b.sum();lib['base_prior']=b.tolist();return lib,p,b

def lse_per_base(l,p):return np.array([lse(v+np.log(p.ravel())) for v in l])
def tab(rows,queries):
 counts={};logz=0.
 for x in rows:
  k=(x['text'],x['before']);c=counts.setdefault(k,np.zeros(8));y=x['after'];logz+=math.log((c[y]+ALPHA)/(c.sum()+8*ALPHA));c[y]+=1
 qs=np.array([(counts.get((x['text'],x['before']),np.zeros(8))+ALPHA)/(counts.get((x['text'],x['before']),np.zeros(8)).sum()+8*ALPHA) for x in queries]);return logz,qs

def infer(rows,queries,roots,ns,vs,p,b,table,veto):
 y=np.array([x['after'] for x in rows]);pri=np.outer(b,p.ravel()).ravel();logs=[];outs=[];mismatch=[]
 logz,oq=tab(rows,queries) if table else (-len(rows)*math.log(8),np.full((len(queries),8),1/8))
 for root in roots:
  pred=predictions(rows,root,ns,vs);assert np.all(pred>=0);bad=(pred!=y).sum(1);mismatch.extend(bad.tolist())
  l=np.log(np.where(pred==y,1-EPS+EPS/8,EPS/8)).sum(1)
  logs.extend((l+np.log(pri*(1-OPEN)/len(roots))).tolist())
  q=predictions(queries,root,ns,vs);outs.append(np.where(q[:,:,None]<0,1/8,(q[:,:,None]==np.arange(8)).astype(float)))
 logs.append(logz+math.log(OPEN));post=normalize(np.array(logs));q=np.concatenate(outs+[oq[None]])
 probs=np.einsum('h,hqv->qv',post,q);assert np.allclose(probs.sum(1),1)
 om=float(post[-1]);mass=post[:-1].reshape(len(roots),48).sum(1)+om/len(roots)
 k=mismatch[int(np.argmax(post[:-1]))];n=len(rows);e=EPS*7/8
 tail=sum(math.comb(n,j)*e**j*(1-e)**(n-j) for j in range(k,n+1));blocked=bool(veto and tail<.01)
 return probs,mass,om,blocked

def target(r,reg,lib,p,b,t,u):
 ns,vs=lib['noun_edit'],lib['verb_edit'];root='bam'+(vs if reg in ('lexical_trap','double_suffix') else '')
 base=2 if reg=='root_shift' else int(r.choice(4,p=SOURCE_BASE));tt=(t+1)%4 if reg=='shifted' else t
 only=1 if reg=='derived_only' else 0 if reg=='lexical_trap' else None
 pool=[x for x in CELLS if only is None or x[3]==only];first=[]
 if only is None:
  for flag in (0,1):
   sub=[x for x in pool if x[3]==flag];first.append(sub[int(r.integers(len(sub)))])
 rest=[x for x in pool if x not in first];train=first+[rest[i] for i in r.choice(len(rest),16-len(first),replace=False)]
 # First 16 are distinct; subsequent observations revisit these cells. No heldout cell enters fit.
 seq=train+[train[i] for i in r.integers(16,size=32)];exam=[x for x in CELLS if x not in train];assert not set(exam)&set(train)
 noise=.22 if reg=='noisy' else .04
 def rec(x,noise):return record(x,root,ns,vs,base,tt,u,r,noise=noise,outside=reg=='outside')[0]
 rows=[rec(x,noise) for x in seq];queries=[rec(x,0) for x in exam+train];truth=np.array([x['after'] for x in queries]);query=[{k:v for k,v in x.items() if k!='after'} for x in queries];scores={}
 for n in BUD:
  data=rows[:n];roots=candidates(data,vs);assert root in roots;result={}
  seenkeys={(x['text'],x['before']) for x in data};seen=np.array([(x['text'],x['before']) in seenkeys for x in query]);unseen=~seen;fixed=np.arange(len(query))<len(exam)
  for arm in ARMS:
   prior=UNIFORM if arm.startswith('cold') else PI*p+(1-PI)*UNIFORM
   bp=.75*b+.25*UBASE if arm.startswith('structural') else UBASE
   probs,mass,om,blocked=infer(data,query,roots,ns,vs,prior,bp,arm.endswith('table') or arm=='structural_veto',arm=='structural_veto')
   idx=probs.argmax(1);accept=(probs.max(1)>=TH)&(not blocked);ok=idx==truth;c=accept&ok;w=accept&~ok
   stem=roots[int(mass.argmax())] if mass.max()>=TH and not blocked and om<.5 else None
   result[arm]={'counts':[int((c&fixed).sum()),int((w&fixed).sum()),int(fixed.sum()),int((c&seen).sum()),int((w&seen).sum()),int(seen.sum()),int(stem==root),int(stem is not None and stem!=root),int(stem is None)],'open_mass':om,'veto':blocked,'root_mass':mass.tolist()}
  scores[str(n)]=result
 return {'root_gold':root,'records':rows,'exam_queries':query,'exam_truth':truth.tolist(),'train_cells':train,'scores':scores}

def group_trial(r,kind,libs):
 # No gold grouping provided: two surface strings with an overlapping stripped prefix plus two unrelated controls.
 # Separate conditional kinship evidence from evidence for the proposed segmentation.
 lib1,p1,b1=libs[0];lib2,p2,b2=libs[1];ns=lib1['noun_edit'];vs1=lib1['verb_edit'];vs2=lib2['verb_edit'];bp=.75*(b1+b2)/2+.25*UBASE
 base=int(r.integers(4));other=base if kind in ('shared_invertible','shared_noninjective','false_equivalent') else (base+int(r.integers(1,4)))%4
 t1,t2=(2,3) if kind=='shared_noninjective' else (0,1)
 # Two unrelated controls do not share the candidate prefix; the hard negative is the colliding prefix.
 specs=[('vaz',vs1,base,t1),('vaz',vs2,other,t2),('tek',vs1,int(r.integers(4)),t1),('sor',vs2,int(r.integers(4)),t2)]
 records=[]
 for a,v,op,t in specs:
  cells=[x for x in CELLS if x[3]==1];cells=[cells[i] for i in r.choice(len(cells),12,replace=False)]
  # False pairs are observationally independent root lexemes with identical surface-prefix collision.
  records.extend(record(x,a,ns,v,op,t,0,r,.04)[0] for x in cells)
 r.shuffle(records);by={}
 for row in records:by.setdefault(row['text'].split()[1],[]).append(row)
 edits={vs1:p1,vs2:p2};scores={}
 for n in (4,8,12):
  pairs=[]
  for w1,w2 in itertools.combinations(sorted(by),2):
   for e1,e2 in itertools.product(edits,repeat=2):
    if not(w1.endswith(e1) and w2.endswith(e2) and w1[:-len(e1)]==w2[:-len(e2)] and e1!=e2):continue
    stem=w1[:-len(e1)];a=by[w1][:n];c=by[w2][:n]
    def terms(data,w,e):
     pp=PI*edits[e]+(1-PI)*UNIFORM
     def L(root):
      pred=predictions(data,root,ns,e);y=np.array([x['after'] for x in data]);return np.log(np.where(pred==y,1-EPS+EPS/8,EPS/8)).sum(1).reshape(4,12)
     v=lse_per_base(L(stem),pp);bare=lse(np.log(bp)+lse_per_base(L(w),pp));derived=lse(np.log(bp)+v)
     return v, lse(np.array([bare,derived]))-math.log(2), derived
    v1,z1,d1=terms(a,w1,e1);v2,z2,d2=terms(c,w2,e2);joint=np.log(bp)+v1+v2;bf=lse(joint)-d1-d2;combined_bf=lse(joint)-z1-z2;post=normalize(joint)
    pairs.append({'words':[w1,w2],'candidate_root':stem,'log_bf':bf,'combined_log_bf':combined_bf,'conditional_base_mass':post.tolist(),'accept':bool(bf>=math.log(3) and combined_bf>=math.log(3)),'base_correct':bool(post.max()>=TH and post.argmax()==base),'base_wrong':bool(post.max()>=TH and post.argmax()!=base)})
  assert len(pairs)==1;scores[str(n)]=pairs[0]
 return {'records':records,'gold_shared':kind.startswith('shared'),'gold_base_if_shared':base if kind.startswith('shared') else None,'scores':scores}

def interval(v,z):
 v=np.asarray(v);m=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(len(v))) if len(v)>1 else 0.;return {'n':len(v),'mean_gain':m,'lower':m-z*se,'upper':m+z*se}
def summarize(d):
 n=len(d['worlds']);d['summary']={};d['paired']={};pairs=(('mixture_uniform','cold_uniform'),('mixture_table','mixture_uniform'),('mixture_table','cold_table'),('structural_table','mixture_table'),('structural_veto','structural_table'),('structural_veto','mixture_uniform'));metrics=(('unseen_correct',0,2),('unseen_wrong',1,2),('seen_correct',3,5),('seen_wrong',4,5),('stem_correct',6,None),('stem_wrong',7,None));tests=len(REG)*len(BUD)*len(pairs)*len(metrics);z=statistics.NormalDist().inv_cdf(1-.05/(2*tests));d['primary_tests']=tests
 for reg in REG:
  for b in BUD:
   k=f'{reg}_{b}';rs=[w['targets'][reg]['scores'][str(b)] for w in d['worlds']];d['summary'][k]={}
   for a in ARMS:
    counts=np.array([x[a]['counts'] for x in rs]).sum(0);m=dict(zip(FIELDS,map(int,counts)));m.update({label:float(counts[j]/(counts[den] if den is not None else n)) for label,j,den in metrics});m['open_mean']=float(np.mean([x[a]['open_mass'] for x in rs]));m['veto_rate']=float(np.mean([x[a]['veto'] for x in rs]));d['summary'][k][a]=m
   for a,c in pairs:
    for label,j,den in metrics:
     v=[x[a]['counts'][j]/(x[a]['counts'][den] if den is not None else 1)-x[c]['counts'][j]/(x[c]['counts'][den] if den is not None else 1) for x in rs];d['paired'][f'{k}_{a}_vs_{c}_{label}']=interval(v,z)
 d['group_summary']={}
 for g in GROUP:
  for b in (4,8,12):
   rs=[w['groups'][g]['scores'][str(b)] for w in d['worlds']];d['group_summary'][f'{g}_{b}']={'n':n,'accept':sum(x['accept'] for x in rs),'mean_log_bf':float(np.mean([x['log_bf'] for x in rs])),'accepted_base_correct':sum(x['accept'] and x['base_correct'] for x in rs) if g.startswith('shared') else None,'accepted_base_wrong':sum(x['accept'] and x['base_wrong'] for x in rs) if g.startswith('shared') else None,'spelling_only_accept':n,'conditional_bf_threshold_counts':{str(t):sum(x['log_bf']>=math.log(t) for x in rs) for t in (1.01,2,3,9)}}
 # Predeclared screening gates, not a proof of universal reliability.
 def low(k):return d['paired'][k]['lower']
 def high(k):return d['paired'][k]['upper']
 d['gates']={'transfer_retained':low('paired_4_mixture_table_vs_cold_table_unseen_correct')>.03,'outside_wrong_reduced':high('outside_48_mixture_table_vs_mixture_uniform_unseen_wrong')<-.03,'outside_wrong_absolute_under_5pct':d['summary']['outside_48']['structural_veto']['unseen_wrong']<.05,'related_cost_of_veto_under_3pp':low('paired_12_structural_veto_vs_mixture_uniform_unseen_correct')>-.03,'group_true_accept_over_70pct':d['group_summary']['shared_invertible_12']['accept']/n>.7,'group_distinct_false_under_5pct':d['group_summary']['false_distinct_12']['accept']/n<.05,'group_equivalent_false_under_5pct':d['group_summary']['false_equivalent_12']['accept']/n<.05};d['gate_note']='group gates are descriptive screening thresholds, not simultaneous inferential statements; equivalent false may be unidentifiable. Main conclusions require n>=128.'

def main(out,n,quick):
 start=time.monotonic();d={'version':ID,'display_name':'Orman — Kökün Sınırı / Ana Lab','state':'running','runs':[],'worlds':[],'config':{'lineages':n,'regimes':REG,'arms':ARMS,'budgets':BUD,'group_conditions':GROUP,'threshold':TH,'eps':EPS,'alpha':ALPHA,'counts_fields':FIELDS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Anlam, açık dünya ve ortak kök'});emit('LAB_ELI5',{'text':'Orman eski anlamlarını yeni kanıtlarla sınarken bilinmeyen davranışları ve sözcük akrabalığını araştırıyor.'})
  for i in range(n):
   seed=(3640000000 if quick else 3650000000)+i*10000;r=np.random.default_rng(seed);ns,v1,v2=r.choice(SUFFIXES,3,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p,b=learned(r,ns,v1,t,u)
   libs_inv=[learned(np.random.default_rng(seed+10+j),ns,v,j,0) for j,v in enumerate((v1,v2))];libs_no=[learned(np.random.default_rng(seed+20+j),ns,v,j+2,0) for j,v in enumerate((v1,v2))]
   targets={g:target(np.random.default_rng(seed+100+j),g,lib,p,b,t,u) for j,g in enumerate(REG)}
   groups={g:group_trial(np.random.default_rng(seed+200+j),g,libs_no if g=='shared_noninjective' else libs_inv) for j,g in enumerate(GROUP)}
   libraries=[lib]+[x[0] for x in libs_inv+libs_no];d['worlds'].append({'seed':seed,'libraries':libraries,'library_hashes':[hashobj(x) for x in libraries],'targets':targets,'groups':groups});emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':i+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Anlam ve kök','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-start;d['limitations']='Synthetic finite grammar, known suffix spelling, source stems and object names, structural source bias deliberately generated. Target grouping retained for main task; separate ungrouped pair screen conditional on candidate suffixes, conditional BF excludes bare-root alternatives to isolate sharing, combined BF compares shared derived with independent bare/derived; observationally equivalent false pairs cannot be identified from the supplied evidence; acceptance is a research candidate, never a merge. Same spelling collision is not proof of kinship. Table uses exact surface+state cells; unseen cells uniform; seen exam clean but not independent cells. Fixed noise mismatch; binomial veto is heuristic after model selection, not a calibrated p-value. Equal target evidence, not equal CPU/source information. No natural Turkish or production integration. Approximate simultaneous paired intervals; group rates descriptive.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,8 if a.quick else a.steps,a.quick)
