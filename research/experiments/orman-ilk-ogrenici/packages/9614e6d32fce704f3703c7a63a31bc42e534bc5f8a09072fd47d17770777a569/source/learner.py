"""Controlled semantic-frame learner; grammar and tool inventory are supplied, lexicon is not."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

ASK=('ask',())
NONE=('none',())
ACTIONS=('on','off','query')
TARGETS=tuple(range(8))
@dataclass(frozen=True)
class Observation:
    source: str
    verb: str
    noun: str
    action: str
    target: int

# Shared explicit grammar scaffold. No gold labels or world object passed to learners.
def parse(text, context=None):
    w=text.split()
    if len(w)==2 and w[0]=='durum': return ('statement',None,())
    if len(w)==3 and w[0]=='sakın': return ('prohibit',None,())
    if len(w)==2 and w[0]=='onu': return ('context',w[1],(context,))
    if len(w)==2 and w[0]=='hepsi': return ('all',w[1],())
    if len(w)==4 and w[1:3]==['hariç','hepsi']: return ('exclude',w[3],(w[0],))
    if len(w)==4 and w[1]=='ve':return ('pair',w[3],(w[0],w[2]))
    if len(w)==2:return ('one',w[1],(w[0],))
    return ('unknown',None,())

def decide(frame, lookup, inventory=TARGETS):
    mode,v,ns=frame
    if mode in ('statement','prohibit'):return NONE
    if mode=='unknown':return ASK
    a=lookup('v',v)
    if a is None:return ASK
    ids=tuple(lookup('n',n) if n is not None else None for n in ns)
    if any(i is None for i in ids):return ASK
    if mode=='all':ids=inventory
    if mode=='exclude':ids=tuple(i for i in inventory if i not in ids)
    return (a,tuple(sorted(set(ids))))

class Lexicon:
    def __init__(self, mode):
        self.mode=mode;self.history=defaultdict(list);self.seen=set();self.n_received=0;self.n_used=0
    def observe(self,o):
        self.n_received+=1
        if self.mode in ('integrated','no_recency','reset') and o.source in self.seen:return
        self.seen.add(o.source);self.n_used+=1
        for role,key,value in [('v',o.verb,o.action),('n',o.noun,o.target)]:
            h=self.history[role,key];h.append(value)
            if self.mode in ('integrated','no_provenance','reset') and len(h)>8:del h[0]
    def lookup(self,role,key):
        h=self.history.get((role,key),())
        if not h:return None
        if self.mode=='latest':return h[-1]
        a=Counter(h).most_common(2)
        if self.mode=='majority':return a[0][0]
        # Learned evidence, fixed conservative decision rule, not learned threshold.
        if len(h)<2 or a[0][1]/len(h)<.625 or (len(a)>1 and a[0][1]==a[1][1]):return None
        return a[0][0]
    def predict(self,text,context=None):return decide(parse(text,context),self.lookup)
    def reset(self):self.history.clear();self.seen.clear()

class Flat:
    """Strong recency-weighted token-neighbour baseline; same safe scaffold for non-actions.
    Learns whole command frames, not object/verb factorization; limited to 64 recent examples.
    """
    def __init__(self):self.examples=deque(maxlen=64);self.n_received=0;self.n_used=0
    def observe(self,o):
        self.n_received+=1;self.n_used+=1;self.examples.append((o.noun,o.verb,o.target,o.action))
    def predict(self,text,context=None):
        mode,v,ns=parse(text,context)
        if mode in ('statement','prohibit'):return NONE
        if mode!='one' or not self.examples:return ASK
        n=ns[0];votes=Counter();best=0
        for nn,vv,i,a in reversed(self.examples):
            s=int(nn==n)+int(vv==v)
            if s>best:best=s;votes.clear()
            if s==best and s>0:votes[(a,(i,))]+=1
        if not votes:return ASK
        top=votes.most_common(2)
        if len(top)>1 and top[0][1]==top[1][1]:return ASK
        return top[0][0]
