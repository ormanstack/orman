import numpy as np, random, collections
import binding as b, data as d, dual_data as dd, model as old
# Oracle labels are evaluator-only; raw strings still go to the frozen model.
def features(parent,texts):
 out=[]
 for i in range(0,len(texts),32):
  q=b.textarray(texts[i:i+32],np); h=old.encode(parent,q,np,'surface')[0];out.append((np.concatenate([h,parent['E'][q]],-1),q!=0))
 return out

def representations(parent,p,texts,arm,read=False):
 ks=[]; vs=[]; gs=[]
 for h,mask in features(parent,texts):
  h=h[None];mask=mask[None];ks.append(b.keys(p,h,mask,np,arm,read)[0]);v=b.pool(h,mask,p['ev'],np);vs.append((v@p['wv'])[0]);gs.append(old.sig(v@p['gate'],np)[0,:,0])
 return tuple(np.concatenate(x,0) for x in (ks,vs,gs))
VALUES=sum((list(v) for v in b.VALUES),[]); VIDX={v:i for i,v in enumerate(VALUES)}
def ridge(p,parent,arm,seed):
 rng=random.Random(seed+4311); texts=[]; ys=[]
 for a,values in enumerate(b.VALUES):
  for v in values:
   for j in range(12):
    texts.append(b.write(rng.choice(dd.R['train']),a,v,j%2));ys.append(VIDX[v])
 _,z,_=representations(parent,p,texts,arm); mu=z.mean(0);scale=max(float(z.std()),1e-5);z=(z-mu)/scale;z=np.c_[z,np.ones(len(z))];w=np.linalg.solve(z.T@z+.1*np.eye(z.shape[1]),z.T@np.eye(len(VALUES))[ys]);return mu,scale,w

def probe(z,fit):
 mu,scale,w=fit;return np.c_[((z-mu)/scale),np.ones(len(z))]@w

def episode(rng,n,cross):
 # New diagnostic episodes, same development root pool; never access old final.
 entities=rng.sample(dd.R['val']+dd.R['val_far'],n+2); pairs=[(entities[i//3],(i%3+i//3)%4) for i in range(n)];rng.shuffle(pairs)
 vals=[rng.choice(b.VALUES[a]) for e,a in pairs];rev=rng.randrange(n);new=rng.choice([v for v in b.VALUES[pairs[rev][1]] if v!=vals[rev]]);writes=[(i,b.write(e,a,vals[i],rng.randrange(2)),vals[i]) for i,(e,a) in enumerate(pairs)];writes.insert(rng.randrange(n+1),(-1,rng.choice(b.FILLER),None));writes.append((rev,b.write(*pairs[rev],new,rng.randrange(2)),new));missing=next((e,a) for e in entities[:(n+2)//3] for a in range(4) if (e,a) not in pairs);qs=[b.query(e,a,2 if cross else rng.randrange(2)) for e,a in pairs+[missing,(entities[-1],0)]];return writes,qs,pairs,vals,rev,new

def run(parent,p,arm,seed,episodes=8):
 fit=ridge(p,parent,arm,seed); records=[];rng=random.Random(seed+8411)
 for n in (4,8,16,32):
  for ix in range(episodes):
   cross=bool(ix%2);ws,qs,pairs,vals,rev,new=episode(rng,n,cross); kw,v,g=representations(parent,p,[w[1] for w in ws],arm);kq,_,_=representations(parent,p,qs,arm,True);wids=np.array([w[0] for w in ws]); ov=np.eye(b.K,dtype=np.float32)[np.array([VIDX[w[2]] if w[2] is not None else 32 for w in ws])]; ok=np.eye(b.K,dtype=np.float32)[np.where(wids<0, n+2,wids)];oq=np.eye(b.K,dtype=np.float32)[:n+2]; eta=float(old.sig(p['eta'],np));
   for phase in (0,1):
    stop=len(ws)-1+phase; truth=vals.copy();truth[rev]=new if phase else vals[rev];truthidx=np.array([VIDX[y] for y in truth]); attrs=np.array([a for _,a in pairs]); options=np.array([[VIDX[z] for z in b.VALUES[a]] for a in attrs]);latest=[max(i for i in range(stop) if wids[i]==j) for j in range(n)];sim=kq[:n]@kw[:stop].T;keycorrect=wids[np.argmax(sim,axis=-1)]==np.arange(n)
    def acc(scores):return (options[np.arange(n),np.argmax(np.take_along_axis(scores,options,axis=-1),axis=-1)]==truthidx)
    direct=acc(probe(v[latest],fit));
    for mode in ('actual','oracle_key','oracle_value','oracle_both'):
     usek=mode in ('oracle_key','oracle_both');usev=mode in ('oracle_value','oracle_both');wk=ok if usek else kw;rq=oq if usek else kq;vv=ov if usev else v;m=np.zeros((b.K,b.K),np.float32);c=np.zeros_like(m)
     for i in range(stop):
      # Exclude filler only when oracle keys supplied, an explicitly labelled oracle intervention.
      if usek and wids[i]<0:continue
      lr=eta*(float(g[i]) if arm in ('product_gate','product_checksum') else 1.);k=wk[i];m+=lr*np.outer(vv[i]-m@k,k)
      if arm=='product_checksum':c+=lr*np.outer(k-c@k,k)
     read=rq@m.T;score=read[:n,:len(VALUES)] if usev else probe(read[:n],fit);correct=acc(score);out,known=b.decode(p,m[None],c[None],rq[None],np,arm);pred=np.argmax(out[0],-1);target=b.targets(truth);exact=np.all((pred[:n]==target)|(target==0),axis=-1) if not usev else np.zeros(n,bool)
     for j in range(n):records.append(dict(n=n,cross=cross,phase=phase,mode=mode,cell='revision' if j==rev else 'same_entity' if pairs[j][0]==pairs[rev][0] else 'other_entity',key_match=bool(keycorrect[j]),value_probe=bool(direct[j]),read_correct=bool(correct[j]),head_exact=bool(exact[j]) if not usev else None,known=float(known[0,j]),target=truth[j],chosen=VALUES[options[j,np.argmax(score[j,options[j]])]]))
     records.append(dict(n=n,cross=cross,phase=phase,mode=mode,cell='unknown',unknown_read_norm=[float(x) for x in np.linalg.norm(read[n:],axis=-1)],known=[float(x) for x in known[0,n:]]))
 return records

def summarize(rows):
 out={}
 for r in rows:
  if r['cell']=='unknown':continue
  for tag in (f"{r['mode']}/all",f"{r['mode']}/{r['n']}/{r['phase']}",f"{r['mode']}/{r['cell']}"):
   x=out.setdefault(tag,dict(n=0,key_match=0,value_probe=0,read_correct=0,head_exact=0,head_n=0));x['n']+=1
   for k in ('key_match','value_probe','read_correct'):x[k]+=int(r[k]);
   if r['head_exact'] is not None:x['head_n']+=1;x['head_exact']+=int(r['head_exact'])
 return out
