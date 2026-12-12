
import argparse,base64,hashlib,io,json,os,time,traceback,random,collections
from pathlib import Path
import numpy as np
import data as d, model as m, smoke_data as sd, parent_run as pr, repair_data as rd, repair, diagnosis
from meta import adam,state,realize
ID='orman-beceri-koruma-smoke-01'
STEPS=800; BATCH=12
JOBS=[('preflight',None)]+[('diagnosis',s) for s in d.SEEDS]+[('parent',s) for s in d.SEEDS]+[('train',[arm,s]) for arm in rd.ARMS for s in d.SEEDS]+[('finish',None)]
def main(output,steps,technical=False,resume=False):
    import mlx.core as mx
    if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
    mx.set_default_device(mx.gpu)
    source=json.loads(Path(__file__).with_name('parents.json').read_text())
    ps=source['checkpoints']; probe=sd.probe(); audit=json.loads(json.dumps(rd.audit())); out=Path(output); ts=time.monotonic()
    r={'version':ID,'state':'running','plan':JOBS,'runs':[],'brain_reads':0,'brain_writes':0,'steps_per_train':steps,'dataset':audit,'parent_source':{k:v for k,v in source.items() if k!='checkpoints'},'parent_hashes':{k:v['sha256'] for k,v in ps.items()},'limitations':['Diagnostic smoke, no independent final or automatic promotion. Parent Adam moments unavailable. High vs low/warmup comparison bundles rate and schedule. Replay equal updates but extra forward examples, not equal FLOPs or exposure. Pointer KL only exact prefix shifts; teacher forced correctness filter, not free-generation certificate. Frozen modules can still receive changed activations. Proxy arm changes roots as a bundle. No new positional architecture or factual binding in this smoke.']}
    if resume and out.exists():
        old=json.loads(out.read_text());assert old['version']==ID and old['steps_per_train']==steps and old['dataset']==r['dataset'] and old['parent_hashes']==r['parent_hashes'] and old['plan']==json.loads(json.dumps(JOBS));r=old;r['state']='running';r.pop('error',None)
    elapsed=float(r.get('elapsed_seconds',0))
    def save():
        r['elapsed_seconds']=elapsed+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
    def parent(seed):return pr.unpack(ps[str(seed)],mx)
    def fit(arm,seed,progress):
        base=parent(seed); p=base; st=state(p,mx);rng=random.Random(seed+7721);hist=[];t=time.monotonic()
        frozen={'E','PD','O','decq','deck','decv','deco','decu','decd','pq','pk','gate','shift','crossq','crossk','crossv','crosso'} if arm=='freeze_pointer_kl' else set()
        needs_teacher=arm in ('logit_kl','pointer_kl','freeze_pointer_kl','proxy_pointer_kl')
        def fun(p,q,q2,y,off,align,tz,ta):return repair.loss(p,q,q2,y,off,align,mx,arm,tz,ta)
        grad=mx.value_and_grad(fun,argnums=0)
        for i in range(1,steps+1):
            q,q2,y,off,align=rd.arrays(rd.pairs(rng,arm,BATCH),mx)
            if needs_teacher:
                tz,_,ta,_=repair.teacher(base,q,y,mx);mx.eval(tz,ta)
            else:tz=ta=mx.array(0.)
            l,g=grad(p,q,q2,y,off,align,tz,ta)
            lr=.00035 if arm=='changed_high' else .0001*min(1,i/100)
            new,st=adam(p,g,st,mx,lr);p={k:base[k] if k in frozen else v for k,v in new.items()};realize(mx,p,st)
            if i==1 or i%100==0 or i==steps:
                v=float(l.item());assert np.isfinite(v);hist.append([i,v]);progress(i)
        assert all(np.array_equal(np.array(p[k]),np.array(base[k])) for k in frozen)
        return {'checkpoint':pr.pack(p),'parent_sha256':ps[str(seed)]['sha256'],'loss':hist,'seconds':time.monotonic()-t,'frozen':sorted(frozen),'probe':pr.evaluate(p,probe,mx,'surface','address')}
    try:
        for i,(kind,spec) in enumerate(JOBS):
            if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
            cap=steps if kind=='train' else 1
            def prog(n):pr.emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
            pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':str(spec) if spec is not None else kind});prog(0)
            if kind=='preflight':
                result={}
                for seed in d.SEEDS:
                    p=parent(seed)
                    for arm in rd.ARMS:
                        q,q2,y,off,align=rd.arrays(rd.pairs(random.Random(7),arm,3),mx)
                        tz,_,ta,_=repair.teacher(p,q,y,mx);mx.eval(tz,ta)
                        l,g=mx.value_and_grad(lambda pp:repair.loss(pp,q,q2,y,off,align,mx,arm,tz,ta))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.array(v)).all() for v in g.values())
                        result[f'{seed}/{arm}']=float(l.item())
            elif kind=='diagnosis':result={'records':diagnosis.run(parent(spec),mx)}
            elif kind=='parent':result={'parent_sha256':ps[str(spec)]['sha256'],'probe':pr.evaluate(parent(spec),probe,mx,'surface','address')}
            elif kind=='train':result=fit(*spec,prog)
            else:
                agg={}
                for run in r['runs']:
                    if run['kind'] not in ('parent','train'):continue
                    arm='parent' if run['kind']=='parent' else run['spec'][0]
                    cells=agg.setdefault(arm,{})
                    for k,v in run['result']['probe']['cells'].items():cells.setdefault(k,collections.Counter()).update(v)
                result={'aggregates':agg,'next':'Review paired changes, retention and seed agreement. Binding track and positional architecture are separate next tests. No automatic promotion.'};r['state']='complete'
            r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
            if technical:r['state']='technical_only';save();return
    except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.steps,a.technical,a.mode=='resume')
