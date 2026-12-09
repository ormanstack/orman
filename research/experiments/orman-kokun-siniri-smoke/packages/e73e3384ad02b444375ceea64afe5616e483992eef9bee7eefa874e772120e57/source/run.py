"""Hidden target stem boundary, equal target observations, no real language/tools."""
from primitives import *
ID='orman-kokun-siniri-smoke'; N=128
REG=('paired','derived_only','lexical_trap','double_suffix','shifted','outside')
ARMS=('cold','transfer','mixture','strip_heuristic','anchor_reference')
BUD=(2,4,8,12); TH=.85; EPS=.12; OPEN=.05; PI=.65
FIELDS=('correct','wrong','total','stem_correct','stem_wrong','stem_abstain','base_correct','base_wrong','base_total','derived_correct','derived_wrong','derived_total')
def logsum(v):
 m=np.max(v);return float(m+np.log(np.exp(v-m).sum()))
def candidates(rows,vs):
 sets=[]
 for row in rows:
  v=row['text'].split()[1];s={v}
  if v.endswith(vs) and len(v)>len(vs):s.add(v[:-len(vs)])
  sets.append(s)
 return sorted(set.intersection(*sets))
def predictions(rows,root,ns,vs):
 vals=[]
 for row in rows:
  noun,verb=row['text'].split();found=[(i,x) for i,x in enumerate(NOUNS) if noun in (x,x+ns)]
  if len(found)!=1 or verb not in (root,root+vs):vals.append(np.full(48,-1));continue
  i,x=found[0];vals.append(CACHE[i,row['before'],int(noun!=x),int(verb!=root)])
 return np.asarray(vals).T

def infer(rows,queries,roots,ns,vs,p):
 # Joint stem and semantic posterior plus an explicit uniform outcome channel.
 ll=[];pr=[];out=[]
 for root in roots:
  pred=predictions(rows,root,ns,vs);y=np.array([x['after'] for x in rows]);assert np.all(pred>=0)
  l=np.log(np.where(pred==y,1-EPS+EPS/8,EPS/8)).sum(1)
  ll.extend(l.tolist()+[-len(rows)*math.log(8)])
  pr.extend((np.r_[np.tile(p.ravel(),4)/4*(1-OPEN),OPEN]/len(roots)).tolist())
  q=predictions(queries,root,ns,vs)
  op=np.where(q[:,:,None]<0,1/8,(q[:,:,None]==np.arange(8)[None,None,:]).astype(float))
  out.append(np.concatenate([op,np.full((1,len(queries),8),1/8)]))
 post=normalize(np.array(ll)+np.log(pr)); probs=np.einsum('h,hqv->qv',post,np.concatenate(out));assert np.allclose(probs.sum(1),1)
 rootmass=post.reshape(len(roots),49).sum(1);return probs,rootmass,float(post.reshape(len(roots),49)[:,48].sum())

def target(r,reg,lib,p,t,u):
 ns,vs=lib['noun_edit'],lib['verb_edit'];root='bam'+(vs if reg in ('lexical_trap','double_suffix') else '')
 base=int(r.integers(4));tt=(t+1)%4 if reg=='shifted' else t
 if reg=='derived_only':tt=2
 only=1 if reg=='derived_only' else 0 if reg=='lexical_trap' else None
 pool=[x for x in CELLS if only is None or x[3]==only]
 if only is None:
  first=[x for x in pool if x[3]==0];second=[x for x in pool if x[3]==1];a=first[int(r.integers(len(first)))];b=second[int(r.integers(len(second)))];rest=[x for x in pool if x not in (a,b)];obs=[a,b]+[rest[i] for i in r.choice(len(rest),10,replace=False)]
 else:obs=[pool[i] for i in r.choice(len(pool),12,replace=False)]
 exam=[x for x in CELLS if x not in obs];assert len(exam)==84
 def rec(x,noise):return record(x,root,ns,vs,base,tt,u,r,noise=noise,outside=reg=='outside')[0]
 rows=[rec(x,.04) for x in obs];queries=[rec(x,0) for x in exam];truth=np.array([x['after'] for x in queries]);mask=np.array([x[3]==0 for x in exam]);query=[{k:v for k,v in x.items() if k!='after'} for x in queries];scores={}
 for n in BUD:
  data=rows[:n];roots=candidates(data,vs);assert root in roots
  result={}
  for arm in ARMS:
   rs=[root] if arm=='anchor_reference' else [min(roots,key=len)] if arm=='strip_heuristic' else roots
   prior=UNIFORM if arm=='cold' else p if arm=='transfer' else PI*p+(1-PI)*UNIFORM
   probs,mass,om=infer(data,query,rs,ns,vs,prior);idx=probs.argmax(1);accept=probs.max(1)>=TH;ok=idx==truth;c=accept&ok;w=accept&~ok;stem=rs[int(mass.argmax())] if mass.max()>=TH else None
   result[arm]={'counts':[int(c.sum()),int(w.sum()),len(truth),int(stem==root),int(stem is not None and stem!=root),int(stem is None),int((c&mask).sum()),int((w&mask).sum()),int(mask.sum()),int((c&~mask).sum()),int((w&~mask).sum()),int((~mask).sum())],'root_candidates':rs,'root_mass':mass.tolist(),'open_mass':om}
  scores[str(n)]=result
 return {'root_gold':root,'records':rows,'exam_queries':query,'exam_truth':truth.tolist(),'scores':scores}

def summarize(d):
 d['summary']={};d['paired']={};n=len(d['worlds']);pairs=(('transfer','cold'),('mixture','cold'),('mixture','strip_heuristic'),('mixture','anchor_reference'));tests=len(REG)*len(BUD)*len(pairs)*4;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests))
 for reg in REG:
  for b in BUD:
   k=f'{reg}_{b}';rows=[w['targets'][reg]['scores'][str(b)] for w in d['worlds']];d['summary'][k]={}
   for a in ARMS:
    raw=np.array([x[a]['counts'] for x in rows]);m=dict(zip(FIELDS,map(int,raw.sum(0))));m.update(accuracy=m['correct']/m['total'],wrong_rate=m['wrong']/m['total'],coverage=(m['correct']+m['wrong'])/m['total'],stem_accuracy=m['stem_correct']/n,stem_wrong_rate=m['stem_wrong']/n);d['summary'][k][a]=m
   for a,c in pairs:
    for label,j,den in [('correct',0,2),('wrong',1,2),('stem_correct',3,None),('stem_wrong',4,None)]:
     v=np.array([x[a]['counts'][j]/(x[a]['counts'][den] if den is not None else 1)-x[c]['counts'][j]/(x[c]['counts'][den] if den is not None else 1) for x in rows]);mu=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(n)) if n>1 else 0;d['paired'][f'{k}_{a}_vs_{c}_{label}']={'n':n,'mean_gain':mu,'lower':mu-z*se,'upper':mu+z*se}
 d['primary_tests']=tests

def main(out,n,quick):
 start=time.monotonic();d={'version':ID,'display_name':'Orman — Kökün Sınırı / Smoke','state':'running','runs':[],'worlds':[],'config':{'lineages':n,'regimes':REG,'arms':ARMS,'budgets':BUD,'threshold':TH,'counts_fields':FIELDS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Gizli kök ve anlam aktarımı'});emit('LAB_ELI5',{'text':'Orman hedef sözcüğün kökünü bilmiyor. Öğrendiği ek anlamlarıyla olası kökleri karşılaştırıyor.'})
  for i in range(n):
   seed=(3620000000 if quick else 3630000000)+i*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,p=source(r,ns,vs,t,u);lib2,p2=source(np.random.default_rng(seed+11),ns,vs,2,u)
   targets={reg:target(np.random.default_rng(seed+100+j*37),reg,lib2 if reg=='derived_only' else lib,p2 if reg=='derived_only' else p,2 if reg=='derived_only' else t,u) for j,reg in enumerate(REG)}
   d['worlds'].append({'seed':seed,'library':lib,'library_sha256':hashobj(lib),'identity_library':lib2,'identity_library_sha256':hashobj(lib2),'targets':targets});emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':i+1,'overall_planned':n,'overall_unit':'bağımsız zincir'})
  d['runs'].append({'arm':'Gizli kök','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Rapor'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-start;d['limitations']='Known noun anchors, token boundaries, known suffix spelling shared by all arms, one suffix, target records pregrouped by latent concept, suffix-only candidate grammar; source tasks still have gold stem anchors. No real Turkish. No claim of unique segmentation from single surface form. Oracle anchor reference gets extra information, not fair competitor. Uniform open channel not a deterministic outside-law learner. Equal target evidence, not equal source/CPU. Separate quick seeds. Approximate simultaneous intervals; zero variance not zero risk.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,8 if a.quick else a.steps,a.quick)
