"""Prespecified paired extension of the smoke test. Offline, finite synthetic world."""
import argparse, hashlib, json, math, statistics, time, traceback
from pathlib import Path
import pilot as p
ID='orman-anlamin-davranisi'; LABEL='Orman — Anlamın Davranışı / Ana Vardiya'; N=4096
# Every comparison uses the same worlds, with fixed arms, metric, and direction.
# Coverage and risk are kept separate; a decline in wrong calls alone is not a win.
SPECS=[('representation','context_bank','markov','correct','all'),('context','context_bank','global_bank','correct','all'),('dream','disagreement_dream','random_dream','correct','all'),('mixture','mixture_bank','context_bank','correct','all'),('mixture_error','context_bank','mixture_bank','wrong','all'),('question_entropy','mixture_entropy','mixture_random','correct','all'),('question_value','mixture_value','mixture_entropy','correct','all'),('question_value_random','mixture_value','mixture_random','correct','all'),('repair','local_repair','pooled_repair','correct','all'),('repair_recent','local_repair','recent_repair','correct','all'),('repair_stable','local_repair','recent_repair','correct','stable'),('repair_changed','local_repair','pooled_repair','correct','changed'),('mixture_repair','mixture_local','mixture_pooled','correct','all'),('mixture_vs_old','mixture_local','local_repair','correct','all'),('mixture_wrong','local_repair','mixture_local','wrong','all'),('mixture_stable','mixture_local','mixture_recent','correct','stable'),('mixture_changed','mixture_local','mixture_frozen','correct','changed')]
THRESHOLDS=(.5,.65,.8,.9,.95,.99)
REPAIR=('frozen','pooled_repair','recent_repair','local_repair','mixture_frozen','mixture_pooled','mixture_recent','mixture_local')
METRIC={'correct':0,'wrong':3,'coverage':2,'critical':4}
# 8 regime comparisons + aggregate for each spec (conservative family size; some change-only not applicable).
FAMILY=9*len(SPECS)
def compact(w):
    return {'seed':w['seed'],'scores':[w['scores'][a] for a in p.ARMS], 'repair':[[w['repair'][a][k] for k in ('stable','changed')] for a in REPAIR], 'curves':[w['questions'][k] for k in ('random_curve','disagreement_curve')]+[w['mix_questions'][k] for k in ('random_curve','entropy_curve','value_curve')], 'answered_questions':[sum(not q['unknown'] for q in w['questions'][a]) for a in ('random','disagreement')]+[sum(not q['unknown'] for q in w['mix_questions'][a]) for a in ('random','entropy','value')], 'risk':[w['risk'][a] for a in ('local_repair','mixture_local')], 'artifact_hash':w['artifact_hash'],'mix_artifact_hash':w['mix_artifact_hash'], 'counts':w['counts']}
def metric(w,a,m,subset):
    c=w['scores'][p.ARMS.index(a)] if subset=='all' else w['repair'][REPAIR.index(a)][('stable','changed').index(subset)]
    return c[METRIC[m]]/c[1] if c[1] else None

def comparisons(worlds):
    out=[]
    for name,a,b,m,subset in SPECS:
        pairs=[(metric(w,a,m,subset),metric(w,b,m,subset)) for w in worlds]
        if any((x is None)!=(y is None) for x,y in pairs):raise ValueError('Unpaired score')
        d=[x-y for x,y in pairs if x is not None];n=len(d)
        if not n:continue
        mean=statistics.mean(d);rad=math.sqrt(2*math.log(2*FAMILY/.05)/n);lo=max(-1.,mean-rad);hi=min(1.,mean+rad)
        out.append(dict(id=name,a=a,b=b,metric=m,subset=subset,n=n,mean=mean,lower=lo,upper=hi,method='simultaneous Hoeffding 95% family bound',decision='supported_ge_3pp' if lo>=.03 else 'below_3pp' if hi<.03 else 'inconclusive'))
    return out

def summarize(worlds):
    c={a:[sum(w['scores'][i][k] for w in worlds) for k in range(5)] for i,a in enumerate(p.ARMS)}
    risk={a:[ [sum(w['risk'][j][i][k] for w in worlds) for k in range(5)] for i in range(len(THRESHOLDS))] for j,a in enumerate(('local_repair','mixture_local'))}
    return {'counts':c,'accuracy':{a:x[0]/x[1] for a,x in c.items()},'coverage':{a:x[2]/x[1] for a,x in c.items()},'wrong':{a:x[3]/x[1] for a,x in c.items()},'selective_wrong':{a:x[3]/x[2] if x[2] else None for a,x in c.items()},'risk_counts':risk,'question_curves':{a:[statistics.mean(w['curves'][j][i] for w in worlds) for i in range(9)] for j,a in enumerate(('random_dream','disagreement_dream','mixture_random','mixture_entropy','mixture_value'))},'comparisons':comparisons(worlds)}

def run(path,n,quick):
    start=time.monotonic();r={'version':ID,'display_name':LABEL,'state':'running','config':{'quick':quick,'worlds_per_regime':n,'deadline_seconds':None,'arms':p.ARMS,'repair_order':REPAIR,'risk_thresholds':THRESHOLDS,'comparisons':SPECS,'family_size':FAMILY,'source_hashes':{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ('run.py','pilot.py')},'smoke_report_zip_sha256':'aa994b2a53551633f90ca2ba717003019906791d3404c02499169b90cfa9b427','limits':'Finite supplied operator bank. Exact observed signatures, not discovered latent categories. Object-balanced mixture assumes training objects represent future objects. Question value uses a noiseless candidate-model proxy, not optimal human question selection. Same group can be unidentifiable. All observations simulated, no real tool dispatch, no natural Turkish, no Try promotion. Paired comparisons within worlds; across regimes aggregate is a balanced synthetic mixture, not population estimate.'},'stages':[],'runs':[]}
    def checkpoint():r['elapsed_seconds']=time.monotonic()-start;p.save(path,r)
    try:
        r['preflight']=p.checks()
        for j,(label,*_) in enumerate(p.REGIMES):
            p.emit('LAB_RUN',{'index':j+1,'total':len(p.REGIMES),'arm':label});p.emit('LAB_ELI5',{'text':label+': aynı gözlemlerle bağlam paylaşımı, soru seçimi ve onarım; yanlış tahmin ve çekimserlik ayrı ölçülüyor.'})
            stage={'stage':j,'label':label,'worlds':[],'status':'running'};r['stages'].append(stage)
            for i in range(n):
                w=p.world(914000000+j*100000+i,j,i==0);stage['worlds'].append(compact(w))
                if i==0:stage['trace']={k:w[k] for k in ('artifact','mix_artifact','questions','mix_questions')}
                if (i+1)%8==0 or i+1==n:p.emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':j*n+i+1,'overall_planned':len(p.REGIMES)*n,'overall_unit':'worlds'})
                if (i+1)%512==0:checkpoint()
            stage['summary']=summarize(stage['worlds']);stage['status']='complete';r['runs'].append({'arm':label,'status':'complete','exact':0,'total':0,'summary':stage['summary']});checkpoint()
        r['aggregate']=summarize([w for s in r['stages'] for w in s['worlds']]);r['state']='complete'
    except KeyboardInterrupt:r['state']='interrupted';raise
    except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=N);a.add_argument('--output',required=True);a.add_argument('--quick',action='store_true');v=a.parse_args();run(v.output,2 if v.quick else v.steps,v.quick)
