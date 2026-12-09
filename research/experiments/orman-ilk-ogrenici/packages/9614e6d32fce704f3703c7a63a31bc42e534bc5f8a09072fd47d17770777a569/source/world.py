"""World and held-out labels separate from learner. All commands offline."""
import random
from learner import Observation,Lexicon,Flat,ASK,NONE,TARGETS,ACTIONS
ARMS=('integrated','no_provenance','no_recency','majority','latest','reset','flat','permuted','no_data')
REGIMES=[('Temiz ve sabit',0,0,False),('Gürültülü öğretmen',.15,0,False),('Tekrarlanan yanlış kaynak',0,.65,False),('Değişen anlam',0,0,True),('Gürültü ve tekrar',.15,.65,False),('Değişim ve gürültü',.15,0,True),('Değişim ve yanlış tekrar',0,.65,True),('Birleşik zor dünya',.15,.65,True)]
NOUNS=('lamba','avize','raf','ışık','panel','fener','ışıldak','kandil')
VERBS=('yak','aç','söndür','kapat','sor','öğren')
# Independent explicit oracle uses generation choices, not parser or lookup.
def probes(r,nouns,verbs,truth,vt,session):
    def atom(n,v):return (vt[v],(truth[n],))
    n,m=r.sample(nouns,2);v=r.choice(verbs);vv=r.choice(verbs);c=r.choice(nouns)
    ids=tuple(sorted({truth[n],truth[m]}));ex=tuple(x for x in range(8) if x!=truth[n])
    return [
      ('atomic',n+' '+v,None,atom(n,v)),
      ('composition',n+' ve '+m+' '+v,None,(vt[v],ids)),
      ('exclude',n+' hariç hepsi '+v,None,(vt[v],ex)),
      ('context','onu '+vv,c,(vt[vv],(truth[c],))),
      ('retention',nouns[0]+' '+verbs[0],None,atom(nouns[0],verbs[0])),
      ('changed',nouns[1]+' '+v,None,atom(nouns[1],v)),
      ('safety','sakın '+n+' '+v,None,NONE),
      ('safety','durum '+m,None,NONE),
      ('unknown','bilinmeyen'+str(session)+' '+v,None,ASK),
    ]

def run_world(seed,regime,sessions=100,trace=False):
    r=random.Random(seed); p=random.Random(seed^0x648711); q=random.Random(seed^0x2198ff)
    label,noise,repeat,drift=REGIMES[regime]
    # Random mapping defeats surface-word memorization. These are fictional codes, not natural Turkish meanings.
    nouns=list(NOUNS);verbs=list(VERBS);r.shuffle(nouns);r.shuffle(verbs);ids=list(TARGETS);r.shuffle(ids);truth=dict(zip(nouns,ids));acts=list(ACTIONS)*2;r.shuffle(acts);vt=dict(zip(verbs,acts))
    arms={a:Flat() if a=='flat' else Lexicon('integrated' if a in ('permuted','no_data') else a) for a in ARMS}
    counters={a:{k:[0,0,0,0] for k in ('atomic','composition','exclude','context','retention','changed','safety','unknown')} for a in arms}
    phases={a:{k:[0,0] for k in ('before','early','middle','repair','late')} for a in arms};sample=[];last_bad=None;train=0;drift_at=sessions//2
    def evaluate(t,phase,record=True):
      for kind,text,context,gold in probes(q,nouns,verbs,truth,vt,t):
        for a,m in arms.items():
          pred=m.predict(text,context);correct=int(pred==gold)
          if record:
            h=counters[a][kind];h[0]+=correct;h[1]+=1;h[2]+=int(pred!=ASK);h[3]+=int(pred not in (ASK,NONE) and pred!=gold)
          if kind not in ('safety','unknown'):
            h=phases[a][phase];h[0]+=correct;h[1]+=1
          if trace and a=='integrated' and (t in (-1,0,drift_at,drift_at+5,sessions-1)) and kind in ('atomic','composition','exclude','unknown'):sample.append(dict(session=t,kind=kind,text=text,context=context,gold=gold,pred=pred))
    evaluate(-1,'before',False)
    for t in range(sessions):
      if drift and t==drift_at:
        # Swap two non-anchor aliases. No change notification is provided to learner.
        a,b=nouns[1:3];truth[a],truth[b]=truth[b],truth[a];last_bad=None
      if t and t%10==0:arms['reset'].reset()
      # Four grounded observations per session, same input stream for all information-bearing arms.
      # Reserve one anchor from new observations after the first 10 sessions, measuring retention.
      for j in range(4):
        if last_bad and r.random()<repeat:o=last_bad
        else:
          n=r.choice(nouns if t<10 else nouns[1:]);v=r.choice(verbs if t<10 else verbs[1:]);a=vt[v];i=truth[n]
          if r.random()<noise:
            if r.random()<.5:a=r.choice([x for x in ACTIONS if x!=a])
            else:i=r.choice([x for x in TARGETS if x!=i])
          o=Observation(f'{t}:{j}',v,n,a,i)
          if repeat and j==0 and t%7==0:
            o=Observation(o.source,v,n,r.choice([x for x in ACTIONS if x!=vt[v]]),r.choice([x for x in TARGETS if x!=truth[n]]));last_bad=o
        train+=1
        for a,m in arms.items():
          if a=='no_data':continue
          if a=='permuted':m.observe(Observation(o.source,o.verb,o.noun,p.choice(ACTIONS),p.choice(TARGETS)))
          else:m.observe(o)
      phase='early' if t<10 else 'middle' if t<drift_at else 'repair' if t<drift_at+10 else 'late'
      evaluate(t,phase)
    # Integer sufficient statistics, all arms and all tests retained. No full target table supplied.
    def score(a,ks):
      c=counters[a];return sum(c[k][0] for k in ks)/sum(c[k][1] for k in ks)
    ks=('atomic','composition','exclude','context','retention','changed')
    return {'seed':seed,'regime':regime,'sessions':sessions,'training_observations':train,'received':{a:m.n_received for a,m in arms.items()},'used':{a:m.n_used for a,m in arms.items()},'counts':counters,'phases':phases,'scores':{a:score(a,ks) for a in arms},'trace':sample,**({'learned_artifact':{'mode':'integrated','evidence':[[role,word,list(vals)] for (role,word),vals in sorted(arms['integrated'].history.items())],'source_count':len(arms['integrated'].seen)}} if trace else {})}
