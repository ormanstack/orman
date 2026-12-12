"""Frozen diagnostic: inference and ephemeral adaptation only; no Brain reads/writes."""
import argparse, base64, hashlib, io, json, os, time, traceback, itertools, collections, math
from pathlib import Path
import numpy as np
from ahraz_transformer import forward, shapes
from tokenizer import restore_tokenizer
import generation as gen
import new_world as w
ROOT=Path(__file__).resolve().parent
ID='orman-ogrenmenin-dugumleri-smoke-01'
SEEDS=(42,83,121)
SOURCE=json.loads((ROOT/'source.json').read_text())

def unpack(obj):
 raw=base64.b64decode(obj['weights'],validate=True)
 assert hashlib.sha256(raw).hexdigest()==obj['sha256']
 with np.load(io.BytesIO(raw),allow_pickle=False) as z: d={k:z[k] for k in z.files}
 assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in d.values());return d

def model(m):
 p=unpack(m['checkpoint']);d=m['metadata'];c=d['config'];t=gen.Text(restore_tokenizer(d['tokenizer']));l=d['loops']
 assert set(p)==set(shapes(c)) and all(p[k].shape==shapes(c)[k] for k in p) and c['vocab']==t.vocab
 return p,c,t,l

def dig(p):
 h=hashlib.sha256()
 for k in sorted(p):h.update(k.encode());h.update(np.asarray(p[k]).tobytes())
 return h.hexdigest()

def rows():
 # Morphology: 12 known and 12 previously unused matched roots. No new suffix types: all four were trained.
 used=set(sum(w.ROOTS.values(),[]));pool=[''.join(x) for x in itertools.product('bcdgklmnprs','aıeiouöü','lm','kt')];known=[];novel=[]
 for r in w.ROOTS['train']:
  if len(known)==12:break
  choices=[x for x in pool if x not in used and x[1:]==r[1:]]
  if choices:
   n=choices[0];used.add(n);known.append(r);novel.append(n)
 assert len(known)==len(novel)==12 and not set(novel)&set(sum(w.ROOTS.values(),[]))
 # Additional onset-shift probes, disjoint from all earlier root lists.
 shifted=[]
 for r in known:
  choices=[a+r[1:] for a in 'zçşy' if a+r[1:] not in used]
  if choices:shifted.append(choices[0]);used.add(choices[0])
 assert len(shifted)==12
 data=[]
 def add(task,root,template,q,a,opts,**extra):
  opts=list(dict.fromkeys([a]+opts));assert len(opts)>=2
  data.append(dict(task=task,root=root,template=template,q=q,a=a,options=opts,**extra))
 for roots,root in ((known,'known'),(novel,'novel'),(shifted,'novel_shifted_onset')):
  for i,r in enumerate(roots):
   for k in w.CASES:
    a=w.form(r,k);wrong=roots[(i+1)%len(roots)];opts=[w.form(r,z) for z in w.CASES if z!=k]+[w.form(wrong,k),r]
    for template in ('train','new'):
     q=w.morph_q(r,k,'train') if template=='train' else f'{r} sözcüğünü {k} hâlinde yaz.'
     add('morph',root,template,q,a,opts,stem=r,case=k,suffix=a[len(r):])
 # Same verb and role labels across cells. Name identities and wording/order are changed independently.
 for root,names in [('known',['Deniz','Berk','Duru','Cem','Elif','Emre','Işık','Umut']),('novel',['Eylül','Tamer','Pelin','Nihat','Sibel','Aylin','Onur','Fırat'])]:
  for i,a in enumerate(names):
   b=names[(i+1)%len(names)]
   for role,target in [('agent',a),('patient',b)]:
    for template in ('train','new_question','new_order'):
     sent=f'{a}, {b} adlı kişiyi aradı.' if template!='new_order' else f'{b} adlı kişiyi {a} aradı.'
     query=(' Arayan kişi hangisi?' if role=='agent' else ' Aranan kişi hangisi?') if template=='new_question' else (' Eylemi yapan kim?' if role=='agent' else ' Eylem kime yönelik?')
     add('role',root,template,sent+query,target,[b if role=='agent' else a]+[n for n in names if n not in (a,b)][:4],agent=a,patient=b,role=role)
 # Known root/color pairing versus new pairing, within known roots. New-root context is separate.
 old=w.fact_rows('train');known_facts=[(q.split()[1],a) for q,a,_ in old[:12]]
 for i,(r,v) in enumerate(known_facts):
  for root,rr,value in [('known_pair',r,v),('changed_pair',r,w.COLORS[(w.COLORS.index(v)+1)%len(w.COLORS)]),('novel_root',novel[i],v)]:
   for template in ('train','new'):
    q=f'Kayıt: {rr} nesnesi {value}. Rengi ne?' if template=='train' else f'{rr} adlı nesnenin rengi {value}. Renk hangisi?'
    add('fact',root,template,q,value,[c for c in w.COLORS if c!=value],stem=rr,old_value=v if root=='changed_pair' else None)
 assert len({r['q'] for r in data})==len(data)
 return data

def logits(x,p,c,l,xp):return np.asarray(forward(p,xp.array(x),c,xp,loops=l),dtype=np.float64)

def decode_many(p,c,t,l,xp,qs,L=64):
 # Variable lengths, right padding. Causal masking makes padding to the right irrelevant.
 pref=[t.q(q) for q in qs];out=[[] for q in qs];ended=[False]*len(qs);active=list(range(len(qs)))
 for _ in range(L):
  if not active:break
  ss=[pref[i]+out[i] for i in active];lens=[len(s) for s in ss];assert max(lens)<=c['context']
  x=np.array([s+[0]*(max(lens)-len(s)) for s in ss],np.int32);z=logits(x,p,c,l,xp)[np.arange(len(ss)),np.array(lens)-1]
  z[:,[t.pad,t.t.user,t.t.ahraz,t.mask,t.blk]]=-np.inf
  nxt=[]
  for i,k in zip(active,z.argmax(-1)):
   if k==t.end:ended[i]=True
   else:out[i].append(int(k));nxt.append(i)
  active=nxt
 return [(t.decode(a),e) for a,e in zip(out,ended)]

def rank_many(p,c,t,l,xp,items):
 # Full conditional likelihood including EOS, plus length-normalized alternative. No candidate in generation prompt.
 flat=[];spans=[]
 for q,opts in items:
  start=len(flat);flat.extend((q,a,'diagnostic') for a in opts);spans.append((start,len(flat)))
 alln=[];allm=[]
 for i in range(0,len(flat),48):
  a=gen.encode(flat[i:i+48],t);x,y,m=gen.batch(a,np.arange(len(a)),t,'ar',64,np.random.default_rng(0));assert x.shape[1]<=c['context'];z=logits(x,p,c,l,xp);z-=z.max(-1,keepdims=True);ce=np.log(np.exp(z).sum(-1))-np.take_along_axis(z,y[...,None],-1)[...,0];n=(ce*m).sum(-1);alln.extend(n.tolist());allm.extend((n/m.sum(-1)).tolist())
 return [(alln[a:b],allm[a:b]) for a,b in spans]

def edit(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
  prev=cur
 return prev[-1]

def score_rows(p,c,t,l,xp,rs):
 out=[]
 for i in range(0,len(rs),16):
  chunk=rs[i:i+16];gg=decode_many(p,c,t,l,xp,[r['q'] for r in chunk]);ranks=rank_many(p,c,t,l,xp,[(r['q'],r['options']) for r in chunk])
  for r,(text,ended),(s,m) in zip(chunk,gg,ranks):
   z={**r,'text':text,'ended':ended,'exact':text==r['a'],'rank_sum':s,'rank_mean':m,'rank_sum_correct':s[0]<min(s[1:]),'rank_mean_correct':m[0]<min(m[1:])}
   if r['task']=='morph':
    stem=r['stem'];suffix=r['suffix'];matched=next((s for s in sorted({w.form(v,k)[len(v):] for v in w.ROOTS['train'] for k in w.CASES},key=lambda a:(-len(a),a)) if text.endswith(s) and len(text)>len(s)),None)
    inferred=text[:-len(matched)] if matched else text
    z.update(root_prefix=text.startswith(stem),root_prefix_similarity=1-edit(stem,text[:len(stem)])/max(1,len(stem)),expected_suffix=text.endswith(suffix),inferred_stem=inferred,inferred_suffix=matched,internal_harmony=(w.form(inferred,r['case'])==text) if matched and any(v in inferred for v in 'aeıioöuü') else None)
   if r['task']=='role':z['other_role']=text==(r['patient'] if r['role']=='agent' else r['agent'])
   out.append(z)
 return out

def summarize(rs):
 cells={}
 for r in rs:
  k='/'.join(r[a] for a in ('task','root','template'));v=cells.setdefault(k,[]);v.append(r)
 out={}
 for k,rr in cells.items():
  a={'n':len(rr),'mean_rank_chance':float(np.mean([1/len(r['options']) for r in rr]))}
  for metric in ('exact','ended','rank_sum_correct','rank_mean_correct','root_prefix','root_prefix_similarity','expected_suffix','internal_harmony','other_role'):
   vals=[r[metric] for r in rr if metric in r and r[metric] is not None]
   if vals:a[metric]={'sum':float(sum(vals)),'n':len(vals),'rate':float(np.mean(vals))}
  out[k]=a
 return out

def adapt(p,alpha,rs,c,t,l,mx):
 a=gen.encode(rs,t);b=tuple(mx.array(v) for v in gen.batch(a,np.arange(len(a)),t,'ar',64,np.random.default_rng(0)))
 grad=mx.grad(lambda z:gen.loss(z,b,c,mx,'ar',l))
 for _ in range(3):
  g=grad(p);p={k:p[k]-alpha[k]*g[k] for k in p};mx.eval(p)
 return p

def meta_diag(m,mx,progress):
 pn,c,t,l=model(m);base=dig(pn);p={k:mx.array(v) for k,v in pn.items()};alpha=unpack(m['alpha']);assert set(alpha)==set(p) and all(v.shape==() and 0<=float(v)<=.005000001 for v in alpha.values())
 a={k:float(v) for k,v in alpha.items()};readout={'O','ob','fg','fb'};bias={k for k in p if k in ('ob','fb') or k.endswith(('_b1','_b2'))};groups={'learned':set(p),'readout_locked':set(p)-readout,'readout_only':readout,'bias_locked':set(p)-bias,'down_only':{k for k in p if k.endswith('_down')}}
 detail={};s=c['seed'];total=0
 def pred(pp,rr):
  ranks=rank_many(pp,c,t,l,mx,[(q,list(w.COLORS)) for q,_,_ in rr]);return [w.COLORS[int(np.argmin(y))] for _,y in ranks]
 for arm,keys in groups.items():
  aa={k:mx.array(a[k] if k in keys else 0.,dtype=mx.float32) for k in p};records=[]
  for varied in (False,True):
   for ep in w.episodes('final',s,12):
    support=ep['support'] if varied else ep['support'][:1]*3
    pre=pred(p,ep['other_query']);tr=adapt(p,aa,support+ep['other_support'],c,t,l,mx);q=ep['query'];free=decode_many(tr,c,t,l,mx,[x[0] for x in q]);before=pred(tr,ep['other_query']);rev=adapt(tr,aa,ep['correction'],c,t,l,mx);after=pred(rev,ep['other_query']);corrected=pred(rev,ep['revised']);target_choice=pred(tr,q);newcolor=ep['revised'][0][1]
    delta={k:float(np.linalg.norm(np.asarray(rev[k])-np.asarray(tr[k]))) for k in p}
    records.append({'varied':varied,'query':q,'other_query':ep['other_query'],'revised':ep['revised'],'new_color':newcolor,'target_choice':target_choice,'free':[x[0] for x in free],'corrected':corrected,'pre':pre,'before':before,'after':after,'delta_l2':delta});total+=1;progress(total)
  sums=collections.Counter()
  for r in records:
   for y,old,bef,aft in zip([x[1] for x in r['other_query']],r['pre'],r['before'],r['after']):
    sums['unrelated_n']+=1;sums['unrelated_pre']+=old==y;sums['unrelated_before']+=bef==y;sums['unrelated_after']+=aft==y;sums['newly_wrong']+=bef==y and aft!=y;sums['newly_wrong_to_new_color']+=bef==y and aft==r['new_color'];sums['after_wrong_to_new_color']+=aft!=y and aft==r['new_color'];sums['recovered']+=bef!=y and aft==y
   for q,x,y,z in zip(r['query'],r['free'],r['target_choice'],r['corrected']):sums['n']+=1;sums['free']+=x==q[1];sums['choice']+=y==q[1];sums['corrected']+=z==r['new_color'];sums['ghost']+=z==q[1]
  detail[arm]={'summary':dict(sums),'records':records,'active_tensors':sorted(keys)}
 assert dig(p)==base
 return {'alpha_scalar':a,'alpha_l2_share_readout':sum(a[k]**2 for k in readout)/max(1e-30,sum(v*v for v in a.values())),'base_unchanged':True,'arms':detail,'scope':'Existing final episodes, retrospective; masks applied without retraining; no causal claim beyond this ablation.'}

def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def main(output,technical=False):
 models=json.loads((ROOT/'models.json').read_text());assert len(models)==42;rs=rows();jobs=[('preflight','fixture',1)]+[('language',m['name'],1) for m in models]+[('meta',f'order_{s}_lang_first',120) for s in SEEDS]+[('finish','summary',1)];lookup={m['name']:m for m in models};assert len(lookup)==42
 r={'version':ID,'state':'running','plan':jobs,'runs':[],'source':SOURCE,'brain_reads':0,'brain_writes':0,'outer_updates':0,'limitations':['Diagnostic only; no model selection or new training. Known roots include training exposure; new wording and matched roots are authored probes, not independent final. Previous parent training exposure to new authored roots not fully proven absent; disjoint from previous Lab root sets. No unseen suffix types or lexical exceptions in source morphology. Ranking is teacher-forced conditional likelihood, not proof of internal representation. Morphology heuristics can be ambiguous; raw records provided. Meta episodes are retrospective.'],'dataset_sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()};out=Path(output);ts=time.monotonic()
 def save():
  r['elapsed_seconds']=time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,out)
 def progress(n):emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
 try:
  for i,(kind,name,cap) in enumerate(jobs):
   emit('LAB_RUN',{'index':i+1,'total':len(jobs),'arm':name});progress(0)
   if kind=='preflight':
    for m in models:model(m)
    p,c,t,l=model(models[0]);tiny=rs[:2];gg=score_rows(p,c,t,l,np,tiny);assert len(gg)==2 and all(len(x['rank_sum'])==len(x['options']) for x in gg);assert decode_many(p,c,t,l,np,[tiny[0]['q']])[0][0]==gen.decode(np,p,c,t,tiny[0]['q'],'ar',64,l)['text']
    result={'verified_models':len(models),'diagnostic_rows':len(rs),'cell_counts':dict(collections.Counter('/'.join(x[a] for a in ('task','root','template')) for x in rs)),'numpy_fixture_pass':True}
    if not technical:
     import mlx.core as mx
     if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
     mx.set_default_device(mx.gpu);mp={k:mx.array(v) for k,v in p.items()};test=np.array([t.q(tiny[0]['q'])]);diff=float(np.max(np.abs(logits(test,p,c,l,np)-logits(test,mp,c,l,mx))));assert diff<.01;result['numpy_mlx_logit_max_diff']=diff
   elif kind=='language':
    p,c,t,l=model(lookup[name]);p={k:mx.array(v) for k,v in p.items()};rr=score_rows(p,c,t,l,mx,rs);result={'cells':summarize(rr),'records':rr}
   elif kind=='meta':result=meta_diag(lookup[name],mx,progress)
   else:
    agg={};meta={}
    for run in r['runs']:
     if run['kind']=='language':
      arm=run['name'].split('_',2);group=arm[0]+'_'+(arm[2] if len(arm)>2 else 'baseline');dest=agg.setdefault(group,{})
      for k,v in run['result']['cells'].items():
       d=dest.setdefault(k,{})
       for met,val in v.items():
        if not isinstance(val,dict):continue
        x=d.setdefault(met,{'sum':0,'n':0});x['sum']+=val['sum'];x['n']+=val['n']
     if run['kind']=='meta':
      for a,v in run['result']['arms'].items():meta.setdefault(a,collections.Counter()).update(v['summary'])
    result={'language_by_arm':agg,'meta_by_mask':{k:dict(v) for k,v in meta.items()},'interpretation':'Inspect root and template effects separately; compare rank and generation; compare newly-wrong-to-new-color with all newly-wrong. No final selection.'};r['state']='complete'
   r['runs'].append({'kind':kind,'name':name,'result':result});save();emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=120);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.technical)
