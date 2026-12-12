import numpy as np
import data as d, model as old
D,V=d.D,d.V
ADDRESS_MODE='control'
LETTER=np.array([len(t)==1 and t.isalpha() for t in d.TOK.tokens],dtype=np.bool_)
def word_starts(q,x):
 letters=x.array(LETTER)[q]; prev=x.concatenate([x.zeros_like(letters[:,:1]),letters[:,:-1]],1);return letters & ~prev
ARMS=('abs_old','abs_local','rope_local','rel_local','rope_gated','rel_gated')
def init(seed,arm):
 p=old.init(seed,'surface','address');r=np.random.default_rng(seed+888)
 if arm.startswith('abs'):p['PE']=np.concatenate([p['PE'],r.normal(0,.05,(160,D)).astype(np.float32)],0)
 if arm=='abs_old':return p
 if not arm.startswith('abs'):p.pop('PE')
 for k in ('pq','pk','rq','rk','shift'):p.pop(k)
 def w(k,s,scale=.07):p[k]=r.normal(0,scale,s).astype(np.float32)
 for k,s in [('aq',(D,D)),('ak',(D,D)),('conv',(3,D,D)),('step',(2*D,3)),('local',(2*D,D)),('cg',(D,1))]:w(k,s)
 if arm.endswith('gated'):w('relgate',(D,1));w('sink',(D,1))
 return p

def rope(z,pos,x):
 # Relative phases; normalizing position origin is algebraically equivalent for self-attention.
 pos=pos-pos[:, :1];f=x.array((10000.**(-np.arange(0,D,2)/D)).astype(np.float32));theta=pos[:,:,None]*f[None,None,:];a,b=z[:,:,::2],z[:,:,1::2];c,s=x.cos(theta),x.sin(theta);return x.stack([a*c-b*s,a*s+b*c],-1).reshape(z.shape)
def encode(p,q,x,arm,pos=None):
 if arm=='abs_old':return old.encode(p,q,x,'surface',pos)[0]
 if pos is None:pos=x.broadcast_to(x.arange(q.shape[1])[None,:],q.shape)
 h=p['E'][q];mask=q!=0
 if arm.startswith('abs'):h=h+p['PE'][pos]
 z=old.norm(h,x);a,b=z@p['encq'],z@p['enck']
 if arm.startswith('rope'):a,b=rope(a,pos,x),rope(b,pos,x)
 score=a@b.transpose(0,2,1)*D**-.5
 if arm.startswith('rel'):score=score-.08*x.abs(pos[:,:,None]-pos[:,None,:])
 h=h+(old.soft(x.where(mask[:,None,:],score,-1e9),x)@(z@p['encv']))@p['enco'];return old.norm(h+x.tanh(old.norm(h,x)@p['encu'])@p['encd'],x)

def local_execute(p,q,y,alpha,x,parts=False):
 # Only raw characters, previous emitted character, and relative pointer state.
 e=p['E'][q]*(q!=0)[:,:,None];zero=x.zeros_like(e[:,:1]);l=x.concatenate([zero,e[:,:-1]],1);r=x.concatenate([e[:,1:],zero],1);phi=x.tanh(l@p['conv'][0]+e@p['conv'][1]+r@p['conv'][2]);chars=(q[:,:,None]==x.arange(V)[None,None,:]).astype(x.float32);mask=q!=0;z=x.zeros_like(alpha[:,:1]);outs=[];states=[];edits=[];gates=[];literals=[];logits=[]
 for t in range(y.shape[1]):
  if t:
   prev=(alpha[:,None,:]@phi)[:,0,:];inp=x.concatenate([prev,p['E'][y[:,t]]],-1);pi=old.soft(inp@p['step'],x);shift1=x.concatenate([z,alpha[:,:-1]],1);shift2=x.concatenate([z,z,alpha[:,:-2]],1);nexta=(pi[:,0:1]*alpha+pi[:,1:2]*shift1+pi[:,2:3]*shift2)*mask;mass=nexta.sum(-1,keepdims=True);alpha=x.where(mass>1e-8,nexta/x.maximum(mass,1e-8),alpha)
  phon=(alpha[:,None,:]@phi)[:,0,:];u=x.tanh(x.concatenate([phon,p['E'][y[:,t]]],-1)@p['local']);literal=(alpha[:,None,:]@chars)[:,0,:];edit=old.soft(u@p['O'],x);gl=u@p['cg'];g=old.sig(gl,x);logits.append(gl);outs.append((1-g)*literal+g*edit);states.append(alpha);edits.append(edit);gates.append(g);literals.append(literal)
 if parts=="logits":return x.stack(outs,1),x.stack(states,1),x.stack(edits,1),x.stack(gates,1),x.stack(literals,1),x.stack(logits,1)
 if parts:return x.stack(outs,1),x.stack(states,1),x.stack(edits,1),x.stack(gates,1),x.stack(literals,1)
 return x.stack(outs,1),x.stack(states,1)
def forward(p,q,y,x,arm,pos=None,anchor=None,trace=False):
 if arm=='abs_old':return old.forward(p,q,y,x,'surface','address',pos_ids=pos,trace=trace)
 h=encode(p,q,x,arm,pos);mask=q!=0;n=y.shape[1];z=p['E'][y]+p['PD'][:n];u=old.norm(z,x);ix=x.arange(n);z=z+old.att(u@p['decq'],u@p['deck'],u@p['decv'],ix[:,None]>=ix[None,:],x)@p['deco'];z=z+old.att(old.norm(z,x)@p['crossq'],h@p['crossk'],h@p['crossv'],mask[:,None,:],x)@p['crosso'];z=old.norm(z+x.tanh(old.norm(z,x)@p['decu'])@p['decd'],x);v=old.soft(z@p['O'],x)
 starts=word_starts(q,x)
 kh=h
 if ADDRESS_MODE in ('masked','both'):
  masked=x.where(starts,d.TOK.ids['?'],q)
  kh=encode(p,masked,x,arm,pos)
 s=((z[:,:1]@p['aq'])@(kh@p['ak']).transpose(0,2,1))[:,0,:]*D**-.5
 address_mask=starts if ADDRESS_MODE in ('boundary','both') else mask
 if arm.endswith('gated'):
  s=s+x.log(old.sig((kh@p['relgate'])[:,:,0],x)+1e-7);sink=(z[:,:1]@p['sink'])[:,0,:];a=old.soft(x.concatenate([x.where(address_mask,s,-1e9),sink],-1),x);mass=1-a[:,-1:];alpha=a[:,:-1]/x.maximum(mass,1e-8)
 else:alpha=old.soft(x.where(address_mask,s,-1e9),x);mass=x.ones_like(alpha[:,:1])
 if anchor is not None:alpha=anchor;mass=x.ones_like(alpha[:,:1])
 cp,ptr=local_execute(p,q,y,alpha,x);g=1-(1-old.sig(z@p['gate'],x))*mass[:,None,:];logp=x.log(g*v+(1-g)*cp+1e-9)
 if trace=="branches":return logp,h,ptr,g,v,cp
 if trace:return logp,h,ptr,g
 return logp,h

def loss(p,q,y,x,arm):
 z,_=forward(p,q,y[:,:-1],x,arm);labels=y[:,1:];mask=labels!=0;ce=-x.take_along_axis(z,labels[:,:,None],axis=-1)[:,:,0];return (ce*mask).sum()/x.maximum(mask.sum(),1)
