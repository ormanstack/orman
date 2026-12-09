"""Synthetic, offline contextual substitution and repair. No real tools or user data."""
import argparse, collections as C, hashlib, json, os, platform, random, sys, tempfile, time, traceback, math, statistics
from pathlib import Path
ID='orman-anlamin-akrabaligi'; LABEL="Orman — Anlamın Akrabalığı"
ROOT=Path(__file__).resolve().parent
N=4096
REGIMES=[('Temiz bağlam',0,0,False,6,False),('Eksik örnek',0,0,False,3,False),('Hatalı öğretim',.12,0,False,6,False),('Yanlış tekrar',0,3,False,6,False),('Anlam değişimi',0,0,True,6,False),('Değişim ve gürültü',.12,3,True,6,False),('Yanıltıcı eşdeğerlik',0,0,False,6,True),('Zor bağlam ve onarım',.12,3,True,3,True)]
ARMS=('context_repair','global','frozen','fresh','pooled','no_lineage','shuffled','exact','filtered_repair','filtered_pooled')
PAIRS=(('context_repair','global','before'),('context_repair','no_lineage','before'),('context_repair','shuffled','before'),('context_repair','frozen','after'),('context_repair','fresh','after'),('context_repair','pooled','after'))
ASK=('ask',())

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.akra-')
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def emit(tag,data): print(tag+' '+json.dumps(data,ensure_ascii=False,allow_nan=False),flush=True)

def contrast(row):
    sid,a,b,ya,yb=row
    if len(a)!=len(b):return None
    diff=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    if len(diff)!=1:return None
    i=diff[0];edge=tuple(sorted((a[i],b[i])));ctx=a[:i]+a[i+1:]
    return sid,edge,ctx,int(ya==yb)

class Evidence:
    def __init__(self,rows,dedup=True,shuffle_seed=None):
        self.stats=C.defaultdict(list);self.seen=set();rng=random.Random(shuffle_seed);random_labels={}
        for row in rows:
            rec=contrast(row)
            if rec is None:continue
            sid,edge,ctx,equal=rec
            if dedup and sid in self.seen:continue
            self.seen.add(sid)
            if shuffle_seed is not None:
                if sid not in random_labels:random_labels[sid]=rng.randrange(2)
                equal=random_labels[sid]
            for k in ('*',*sorted(set(ctx))):self.stats[edge,k].append((ctx,equal))
        self.rules={k:self.rule(v) for k,v in self.stats.items()}
    @staticmethod
    def rule(values):
        # Distinct utterance surroundings, not just repeated observations.
        if len({c for c,_ in values})<3:return None
        p=sum(x for _,x in values)/len(values)
        return True if p>=.75 else False if p<=.25 else None

def informative(rows):
    # Use only observed second-side demonstrations. A surrounding is informative
    # only if two distinct alternative words have different observed outcomes.
    # No truth map, frame identity, or test data used. Dedup exact source lineage.
    unique={}
    for row in rows:
        unique.setdefault(row[0],row)
    groups=C.defaultdict(lambda:C.defaultdict(set)); keys={}
    for sid,a,b,ya,yb in unique.values():
        rec=contrast((sid,a,b,ya,yb))
        if rec is None:continue
        i=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
        key=(i,b[:i]+b[i+1:]);keys[sid]=key;groups[key][b[i]].add(yb)
    good=set()
    for key,byword in groups.items():
        # Conflicting observed outputs of the same alternative are not used as proof.
        values=[next(iter(v)) for v in byword.values() if len(v)==1]
        if len(set(values))>=2:good.add(key)
    return [row for sid,row in unique.items() if keys.get(sid) in good]

class FilteredEvidence(Evidence):
    def __init__(self,rows):
        self.kept=informative(rows)
        super().__init__(self.kept)
    @staticmethod
    def rule(values):
        if len({c for c,_ in values})<2:return None
        p=sum(x for _,x in values)/len(values)
        return True if p>=.8 else False if p<=.2 else None

def filtered_repair(old,new):
    out=dict(old.rules)
    for key,rows in new.stats.items():
        if len({ctx for ctx,_ in rows})>=2:out[key]=new.rules[key]
    return out

def repaired(old,new):
    # Revision of actual learned relations only. Ambiguous new evidence suspends a relation.
    out=dict(old.rules)
    for key,rows in new.stats.items():
        if len({ctx for ctx,_ in rows})>=3:out[key]=new.rules[key]
    return out

def predict(text,anchors,rules,global_mode=False):
    if text in anchors:return anchors[text]
    options=set()
    for i,w in enumerate(text):
        ctx=set(text[:i]+text[i+1:])
        # No supplied word classes, position labels or domain markers.
        for candidate in anchors_by_slot(text,i,anchors):
            edge=tuple(sorted((w,candidate)))
            if global_mode:ok=rules.get((edge,'*')) is True
            else:
                decisions={rules[edge,c] for c in ctx if (edge,c) in rules}
                ok=True in decisions and False not in decisions and None not in decisions
            if ok:options.add(anchors[text[:i]+(candidate,)+text[i+1:]])
    return next(iter(options)) if len(options)==1 else ASK

def anchors_by_slot(text,i,anchors):
    # Anchors supplied as supervised examples. Only one-token substitutions allowed.
    return anchors.index.get((i,text[:i]+text[i+1:]),())
class Anchors(dict):
    def __init__(self,rows):
        super().__init__(rows);self.index=C.defaultdict(set)
        for t in self:
            for i,w in enumerate(t):self.index[i,t[:i]+t[i+1:]].add(w)

# Generator only; learner receives raw strings and observed outcomes, not these maps.
ACT=('on','off','query')
def gold(action,item,frame,scope):
    if scope=='block':return ('none',())
    if scope=='except':return (action,tuple(sorted(set(range(7))-{item})))
    return (action,(item,))
def phrase(domain,item,frame,verb,layout):
    vals=(domain,item,frame,verb);return tuple(vals[i] for i in layout)

def world(seed,reg,trace=False):
    label,noise,repeats,drift,support,confound=REGIMES[reg];r=random.Random(seed)
    # Random vocabulary, random word order per world, randomized contextual synonym assignments.
    words=[f'w{v:04x}' for v in r.sample(range(65536),40)];domains=words[:4];objects=words[4:11];frames=words[11:20];base=words[20:23];aliases=words[23:27];unknown=words[27];new_domain=words[28]
    layout=list(range(4));r.shuffle(layout)
    domain_actions={d:r.sample(list(ACT),3) for d in domains}
    meaning={}
    # One invariant alias, three context-dependent aliases (some coincidences allowed).
    constant=r.randrange(3)
    for d in domains:
        meaning[d,aliases[0]]=constant
        for a in aliases[1:]:meaning[d,a]=r.randrange(3)
    newmeaning=dict(meaning);changed_d=r.choice(domains);changed_a=r.choice(aliases)
    if drift:newmeaning[changed_d,changed_a]=(meaning[changed_d,changed_a]+r.randrange(1,3))%3
    def y(d,v,item,fr,mp):
        slot=base.index(v) if v in base else mp[d,v]
        sc='block' if confound and fr in (frames[0],frames[1]) else 'except' if fr in (frames[2],frames[6]) else 'select'
        return gold(domain_actions[d][slot],objects.index(item),fr,sc)
    def evidence(ds,mp,n,phase):
        rows=[];true_ids=set();corrupt_ids=set();rr=random.Random(seed^(0x5f365 if phase=='s' else 0x8a789))
        for d in ds:
          for a in aliases:
            for b in base:
              # Exact same pairs and source IDs for every arm.
              pool=[(it,fr) for it in objects[:4] for fr in (frames[:4] if phase=='s' else frames[3:6])];rr.shuffle(pool)
              for k,(it,fr) in enumerate(pool[:n]):
                sid=f'{phase}:{len(true_ids)}';true_ids.add(sid);x=phrase(d,it,fr,a,layout);z=phrase(d,it,fr,b,layout);ya=y(d,a,it,fr,mp);yb=y(d,b,it,fr,mp)
                # Corrupt one observation; duplicate same erroneous source ID (not independent evidence).
                bad=rr.random()<noise or bool(repeats and k==0)
                if bad:
                    ya=('corrupt',()) if ya==yb else yb;corrupt_ids.add(sid)
                row=(sid,x,z,ya,yb);rows.append(row)
                if bad and repeats:rows.extend([row]*repeats)
        rr.shuffle(rows);return rows,len(true_ids),len(corrupt_ids)
    src,ns,bs=evidence(domains,meaning,support,'s');update,nu,bu=evidence([changed_d],newmeaning,max(3,support),'u')
    old=Evidence(src);new=Evidence(update);nd=Evidence(src,False);ndnew=Evidence(update,False)
    source_rules=old.rules
    shuffled=Evidence(src,shuffle_seed=seed^0x32f);shuffled_new=Evidence(update,shuffle_seed=seed^0x32e)
    pool=Evidence(src+update)
    fo=FilteredEvidence(src);fn=FilteredEvidence(update);fp=FilteredEvidence(src+update)
    pre={'context_repair':source_rules,'global':source_rules,'frozen':source_rules,'fresh':source_rules,'pooled':source_rules,'no_lineage':nd.rules,'shuffled':shuffled.rules,'exact':{},'filtered_repair':fo.rules,'filtered_pooled':fo.rules}
    post={'context_repair':repaired(old,new),'global':pool.rules,'frozen':source_rules,'fresh':new.rules,'pooled':pool.rules,'no_lineage':repaired(nd,ndnew),'shuffled':repaired(shuffled,shuffled_new),'exact':{},'filtered_repair':filtered_repair(fo,fn),'filtered_pooled':fp.rules}
    seen={t for _,a,b,_,_ in src+update for t in (a,b)}
    def test(mp,rules,phase):
      # Frames and object names held out across all relation observations; only context token overlaps.
      anchor_rows=[];probes=[]
      for d in domains:
        for it in objects[4:]:
          for fr in frames[6:]:
            for b in base:anchor_rows.append((phrase(d,it,fr,b,layout),y(d,b,it,fr,mp)))
            for a in aliases:
                t=phrase(d,it,fr,a,layout);g=y(d,a,it,fr,mp)
                kind='changed' if drift and (d,a)==(changed_d,changed_a) else 'stable';probes.append((kind,t,g))
      for it in objects[4:]:
          fr=frames[6]
          for b in base:anchor_rows.append((phrase(new_domain,it,fr,b,layout),('on',(objects.index(it),))))
          probes.append(('unknown',phrase(new_domain,it,fr,aliases[0],layout),ASK))
          probes.append(('unknown',phrase(domains[0],it,fr,unknown,layout),ASK))
      anchors=Anchors(anchor_rows);assert not seen.intersection(anchors);assert not seen.intersection(t for _,t,_ in probes);assert not set(anchors).intersection(t for _,t,_ in probes)
      counts={a:{k:[0,0,0,0] for k in ('changed','stable','unknown')} for a in ARMS};samples=[]
      for k,t,g in probes:
        for a in ARMS:
          p=predict(t,anchors,rules[a],a=='global');h=counts[a][k];h[0]+=p==g;h[1]+=1;h[2]+=p!=ASK;h[3]+=p!=ASK and p!=g
          if trace and len(samples)<8 and a=='context_repair':samples.append({'phase':phase,'kind':k,'text':' '.join(t),'expected':g,'predicted':p})
      scores={a:sum(counts[a][k][0] for k in ('stable','changed'))/sum(counts[a][k][1] for k in ('stable','changed')) for a in ARMS}
      return {'scores':scores,'counts':counts,'anchor_examples':len(anchors),'samples':samples}
    before=test(meaning,pre,'before');after=test(newmeaning,post,'after')
    art=sorted((list(edge),k,v) for (edge,k),v in old.rules.items() if v is not None)
    digest=hashlib.sha256(json.dumps(art,separators=(',',':')).encode()).hexdigest()
    return {'seed':seed,'source_unique':ns,'source_total':len(src),'source_corrupt':bs,'update_unique':nu,'update_total':len(update),'update_corrupt':bu,'before':before,'after':after,'artifact_hash':digest,'artifact_rules':len(art),'filtered_source_unique':len(fo.kept),'filtered_update_unique':len(fn.kept),'changed_rules':sum(old.rules.get(k)!=v for k,v in post['context_repair'].items()),**({'artifact':art} if trace else {})}

def validate(w):
    for phase in ('before','after'):
        v=w[phase];assert set(v['scores'])==set(ARMS)
        for a,c in v['counts'].items():
            assert sum(h[1] for h in c.values())==150
            for h in c.values():assert 0<=h[0]<=h[1] and 0<=h[3]<=h[2]<=h[1]
            assert abs(v['scores'][a]-(c['stable'][0]+c['changed'][0])/144)<1e-12
    assert w['source_unique']<=w['source_total'] and w['update_unique']<=w['update_total']

def checks():
    # Independent hand-written minimal pairs; same verb pair in two contexts has opposite truth.
    rows=[]
    for i in range(3):
        rows.append((f'a{i}',('light',str(i),'yak'),('light',str(i),'ac'),('on',(i,)),('on',(i,))))
        rows.append((f'b{i}',('music',str(i),'yak'),('music',str(i),'ac'),('off',(i,)),('on',(i,))))
    e=Evidence(rows);anc=Anchors([(('light','new','ac'),('on',(6,))),(('music','new','ac'),('on',(6,))),(('unknown','new','ac'),('on',(6,)))])
    assert predict(('light','new','yak'),anc,e.rules)==('on',(6,))
    assert predict(('music','new','yak'),anc,e.rules)==ASK
    assert predict(('unknown','new','yak'),anc,e.rules)==ASK
    assert predict(('light','new','absent'),anc,e.rules)==ASK
    assert Evidence(rows+rows*5).rules==e.rules
    rev=[(f'c{i}',('light','new'+str(i),'yak'),('light','new'+str(i),'ac'),('off',(i,)),('on',(i,))) for i in range(3)]
    assert predict(('light','new','yak'),anc,repaired(e,Evidence(rev)))==ASK
    assert gold('on',2,'whatever','except')==('on',(0,1,3,4,5,6))
    assert gold('off',4,'whatever','block')==('none',())
    # Independent hand-authored discriminator: same outcome for two alternatives is
    # not evidence that a third word means either action. Change one observed output.
    blocked=[('x',('d','x','v'),('d','x','a'),('none',()),('none',())),('y',('d','x','v'),('d','x','b'),('none',()),('none',()))]
    assert informative(blocked)==[]
    informative_rows=[blocked[0],('y',('d','x','v'),('d','x','b'),('none',()),('on',(1,)))]
    assert len(informative(informative_rows))==2
    assert len(informative(informative_rows*5))==2
    assert FilteredEvidence(blocked).rules=={}
    return {'manual_checks':12,'heldout_objects_and_frames':True,'no_real_tools':True}

def summary(rows):
    return {p:{'means':{a:sum(w[p]['scores'][a] for w in rows)/len(rows) for a in ARMS},'counts':{a:{k:[sum(w[p]['counts'][a][k][i] for w in rows) for i in range(4)] for k in ('stable','changed','unknown')} for a in ARMS}} for p in ('before','after')}
# Each tuple: candidate, baseline, phase, metric, subset.
# All comparisons fixed before the main run. For error, positive = fewer wrong actions.
EXTRA=(('filtered_repair','context_repair','before','accuracy','known'),
       ('filtered_repair','context_repair','after','accuracy','known'),
       ('filtered_repair','context_repair','after','wrong_reduction','known'),
       ('filtered_repair','filtered_pooled','after','accuracy','known'),
       ('context_repair','frozen','after','accuracy','changed'),
       ('context_repair','frozen','after','wrong_reduction','changed'),
       ('filtered_repair','context_repair','after','accuracy','changed'))

def planned(reg):
    return [(a,b,p,'accuracy','known') for a,b,p in PAIRS]+[x for x in EXTRA if x[-1]!='changed' or REGIMES[reg][3]]
FAMILY=sum(len(planned(i)) for i in range(len(REGIMES)))

# Empirical Bernstein (bounded independent world-level paired differences),
# union bound over both tails and the entire prespecified comparison family.
# Conservative simultaneous intervals; no Monte Carlo or post-hoc p-value selection.
def interval(ds,family=FAMILY):
    n=len(ds);m=statistics.mean(ds)
    if n<2:return m,-1.,1.
    v=statistics.variance(ds);q=math.log(4*family/.05)
    rad=math.sqrt(2*v*q/n)+14*q/(3*(n-1))
    return m,max(-1.,m-rad),min(1.,m+rad)

def diff(w,a,b,phase,metric,subset):
    c=w[phase]['counts'];ks=('stable','changed') if subset=='known' else (subset,)
    aa=[sum(c[a][k][i] for k in ks) for i in range(4)];bb=[sum(c[b][k][i] for k in ks) for i in range(4)]
    if aa[1]!=bb[1] or aa[1]==0:raise ValueError('missing or unmatched paired denominator')
    return (aa[0]-bb[0])/aa[1] if metric=='accuracy' else (bb[3]-aa[3])/aa[1]

def compare(rows,reg,quick):
    result=[]
    for a,b,phase,metric,subset in planned(reg):
        ds=[diff(w,a,b,phase,metric,subset) for w in rows];m,lo,hi=interval(ds)
        decision='DESCRIPTIVE' if quick else 'SUPERIOR' if lo>=.03 else 'BELOW_MARGIN' if hi<.03 else 'INCONCLUSIVE'
        result.append(dict(stage=reg,a=a,b=b,phase=phase,metric=metric,subset=subset,n=len(ds),difference=m,ci_low=lo,ci_high=hi,decision=decision))
    return result

def run(path,n=N,quick=False):
    start=time.monotonic();out={'version':ID,'display_name':LABEL,'state':'running','config':{'smoke':quick,'worlds_per_regime':n,'regimes':REGIMES,'arms':ARMS,'deadline_seconds':None,'python':sys.version,'platform':platform.platform(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},'smoke_report_sha256':'abc7c12a70b2f047d4fe3063612a822bc76159120e59da4ea47123165f82ab04','prior_report_sha256':'9532fd396e186231ef0a28d9eea4cb6cfc20bd603c56d791ac55b049946fc5f8','comparison_family':FAMILY,'inference':'Two-sided simultaneous empirical Bernstein bounds for independent generator draws; practical margin .03; error reductions separate from accuracy; no claim of real Turkish or real device safety.','limits':'Synthetic single-token substitution with supplied clean anchors and contrast curriculum. Generator corrupts first side only; filtered arms exploit observed second-side variation. New arms combine filtering and a two-context threshold; cannot attribute differences to filtering alone. No real tools or user data.'},'preflight':{},'runs':[],'stages':[],'comparisons':[]}
    def checkpoint():out['elapsed_seconds']=time.monotonic()-start;save(path,out)
    try:
      emit('LAB_ELI5',{'text':'Yerel kısa denetim: bağlam, kanıt tekrarı ve ayırt edici olmayan örnekler sınanıyor.'});t=time.monotonic();out['preflight']=checks()
      for reg in range(len(REGIMES)):
        w=world(628001+reg,reg);validate(w);assert w==world(628001+reg,reg)
        assert all(-1<=x['difference']<=1 for x in compare([w],reg,True))
      m,lo,hi=interval([.1]*4096);assert lo<=m<=hi and lo>.03
      m,lo,hi=interval([0.]*4096);assert lo<=0<=hi and hi<.03
      out['preflight'].update(status='pass',seconds=time.monotonic()-t);checkpoint()
      offset=481000000 if quick else 591000000
      for reg,(label,*_) in enumerate(REGIMES):
        t=time.monotonic();s={'stage':reg,'label':label,'status':'running','worlds':[]};out['stages'].append(s)
        emit('LAB_RUN',{'index':reg+1,'total':len(REGIMES),'arm':label,'seed':offset+reg*100000});emit('LAB_ELI5',{'text':label+': aynı sözcük çiftini farklı bağlamlarda sınayıp yanlış kanıtların etkisini ölçüyor.'})
        for i in range(n):
          w=world(offset+reg*100000+i,reg,i==0);validate(w);s['worlds'].append(w)
          if (i+1)%16==0 or i==0 or i+1==n:emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':reg*n+i+1,'overall_planned':n*len(REGIMES),'worlds_completed':i+1,'worlds_planned':n,'overall_unit':'worlds'})
          if (i+1)%512==0:checkpoint()
        s['summary']=summary(s['worlds']);s['status']='complete';s['elapsed_seconds']=time.monotonic()-t
        cs=compare(s['worlds'],reg,quick);out['comparisons'].extend(cs)
        out['runs'].append({'arm':label,'status':'complete','worlds':n,'accepted_hypotheses':sum(c['decision']=='SUPERIOR' for c in cs),'exact':sum(c['decision']=='SUPERIOR' for c in cs),'total':len(cs),'summary':s['summary']});checkpoint()
      assert len(out['comparisons'])==FAMILY
      out['state']='complete'
    except KeyboardInterrupt:out['state']='interrupted';raise
    except BaseException:out['state']='error';out['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.quick or a.steps==N;run(a.output,8 if a.quick else N,a.quick)
