"""Synthetic, offline contextual substitution and repair. No real tools or user data."""
import argparse, collections as C, hashlib, json, os, platform, random, sys, tempfile, time, traceback
from pathlib import Path
ID='orman-anlamin-akrabaligi-smoke'; LABEL="Orman — Anlamın Akrabalığı (Smoke)"
ROOT=Path(__file__).resolve().parent
N=16
REGIMES=[('Temiz bağlam',0,0,False,6,False),('Eksik örnek',0,0,False,3,False),('Hatalı öğretim',.12,0,False,6,False),('Yanlış tekrar',0,3,False,6,False),('Anlam değişimi',0,0,True,6,False),('Değişim ve gürültü',.12,3,True,6,False),('Yanıltıcı eşdeğerlik',0,0,False,6,True),('Zor bağlam ve onarım',.12,3,True,3,True)]
ARMS=('context_repair','global','frozen','fresh','pooled','no_lineage','shuffled','exact')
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
    pre={'context_repair':source_rules,'global':source_rules,'frozen':source_rules,'fresh':source_rules,'pooled':source_rules,'no_lineage':nd.rules,'shuffled':shuffled.rules,'exact':{}}
    post={'context_repair':repaired(old,new),'global':pool.rules,'frozen':source_rules,'fresh':new.rules,'pooled':pool.rules,'no_lineage':repaired(nd,ndnew),'shuffled':repaired(shuffled,shuffled_new),'exact':{}}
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
    return {'seed':seed,'source_unique':ns,'source_total':len(src),'source_corrupt':bs,'update_unique':nu,'update_total':len(update),'update_corrupt':bu,'before':before,'after':after,'artifact_hash':digest,'artifact_rules':len(art),'changed_rules':sum(old.rules.get(k)!=v for k,v in post['context_repair'].items()),**({'artifact':art} if trace else {})}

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
    return {'manual_checks':8,'heldout_objects_and_frames':True,'no_real_tools':True}

def summary(rows):
    return {p:{'means':{a:sum(w[p]['scores'][a] for w in rows)/len(rows) for a in ARMS},'counts':{a:{k:[sum(w[p]['counts'][a][k][i] for w in rows) for i in range(4)] for k in ('stable','changed','unknown')} for a in ARMS}} for p in ('before','after')}
def run(path):
    start=time.monotonic();out={'version':ID,'display_name':LABEL,'state':'running','config':{'smoke':True,'worlds_per_regime':N,'regimes':REGIMES,'arms':ARMS,'deadline_seconds':None,'python':sys.version,'platform':platform.platform(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},'prior_report_sha256':'9532fd396e186231ef0a28d9eea4cb6cfc20bd603c56d791ac55b049946fc5f8','limits':'Paired demonstration curriculum, clean anchor examples in evaluation context shared by all arms. Learner performs single token substitution, not arbitrary natural language or independent tool synthesis. Context tokens intentionally present. Same output in a single example is not semantic equivalence. Synthetic randomized worlds. No inference claims from smoke; no physical actions.'},'preflight':{},'runs':[],'stages':[],'comparisons':[]}
    def checkpoint():out['elapsed_seconds']=time.monotonic()-start;save(path,out)
    try:
      emit('LAB_ELI5',{'text':'Yerel kısa denetim: elle hazırlanmış örneklerle bağlam, yanlış tekrar ve onarım sınanıyor.'});t=time.monotonic();out['preflight']=checks()
      for reg in range(len(REGIMES)):
        w=world(928001+reg,reg);validate(w);assert w==world(928001+reg,reg)
      out['preflight'].update(status='pass',seconds=time.monotonic()-t);checkpoint()
      for reg,(label,*_) in enumerate(REGIMES):
        t=time.monotonic();s={'stage':reg,'label':label,'status':'running','worlds':[]};out['stages'].append(s)
        emit('LAB_RUN',{'index':reg+1,'total':len(REGIMES),'arm':label,'seed':19370000+reg*10000});emit('LAB_ELI5',{'text':label+': benzer sözlerin hangi bağlamda aynı işi anlattığını öğreniyor ve yeni örneklerle eski bilgisini sınayıp güncelliyor.'})
        for i in range(N):
          w=world(19370000+reg*10000+i,reg,i==0);validate(w);s['worlds'].append(w)
          emit('LAB_PROGRESS',{'step':i+1,'steps':N,'overall_completed':reg*N+i+1,'overall_planned':N*len(REGIMES),'worlds_completed':i+1,'worlds_planned':N})
          if (i+1)%4==0:checkpoint()
        s['summary']=summary(s['worlds']);s['status']='complete';s['elapsed_seconds']=time.monotonic()-t
        for a,b,p in PAIRS:
            ds=[w[p]['scores'][a]-w[p]['scores'][b] for w in s['worlds']]
            out['comparisons'].append({'stage':reg,'a':a,'b':b,'phase':p,'n':len(ds),'difference':sum(ds)/len(ds),'decision':'SMOKE_DESCRIPTIVE'})
        out['runs'].append({'arm':label,'status':'complete','worlds':N,'summary':s['summary']});checkpoint()
      out['state']='complete'
    except KeyboardInterrupt:out['state']='interrupted';raise
    except BaseException:out['state']='error';out['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==N;run(a.output)
