"""Offline, local candidate-label learning probe. Never changes Brain or calls tools."""
import argparse,collections,hashlib,json,math,re,time,traceback,unicodedata
from pathlib import Path
ID='orman-yasayan-turkce-ilk-adimlar-smoke'
ROOT=Path(__file__).resolve().parent
LABELS=('ON','OFF','STATUS','OTHER')
# Fixed exploratory margins, not posterior probability or a safety certificate.
MIN_SIM=.20
MIN_MARGIN=.08

def norm(s):
    return ' '.join(unicodedata.normalize('NFC',s).replace('İ','i').replace('I','ı').lower().split())
def features(s):
    s=' '+norm(s)+' '
    return collections.Counter('c'+str(n)+':'+s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1))
def fit(rows):
    df=collections.Counter(); fs=[]
    for row in rows:
        f=features(row['text']);fs.append(f);df.update(f.keys())
    idf={k:1+math.log((1+len(rows))/(1+v)) for k,v in df.items()}
    return idf,[(row,vector(f,idf)) for row,f in zip(rows,fs)]
def vector(f,idf):
    v={k:(1+math.log(c))*idf[k] for k,c in f.items() if k in idf}; n=math.sqrt(sum(x*x for x in v.values()))
    return {k:x/n for k,x in v.items()} if n else {}
def predict(model,text):
    idf,refs=model; v=vector(features(text),idf); scores={l:0. for l in LABELS}; neighbors=[]
    for row,w in refs:
        sim=sum(x*w.get(k,0.) for k,x in v.items()); label=row['proposed_label'];scores[label]=max(scores[label],sim);neighbors.append((sim,row['id'],label))
    order=sorted(LABELS,key=lambda k:(-scores[k],k)); top,second=order[:2]; margin=scores[top]-scores[second]; selective=top if scores[top]>=MIN_SIM and margin>=MIN_MARGIN else 'DEFER'
    return dict(forced=top,selective=selective,similarity=scores[top],margin=margin,scores=scores,neighbors=[dict(similarity=s,id=i,label=l) for s,i,l in sorted(neighbors,reverse=True)[:3]])
def emit(key,d):print(key+' '+json.dumps(d,ensure_ascii=False),flush=True)
def unit():
    assert norm(' IŞIK  İÇİN ')=='ışık için'
    m=fit([{'id':'1','text':'abc abc','proposed_label':'ON'},{'id':'2','text':'xyz xyz','proposed_label':'OFF'}]);assert predict(m,'abc abc')['forced']=='ON'
    assert predict(m,'qqqqq')['selective']=='DEFER'
    assert all(k in m[0] for k in features('abc abc'))
    return 4

def metrics(records,method):
    rr=[r for r in records if r['split']=='test']; challenge=[r for r in records if r['split']=='challenge']; counts=collections.Counter(); cm={l:{k:0 for k in (*LABELS,'DEFER')} for l in LABELS}
    for r in rr:
        got=r[method]; want=r['proposed_label']; cm[want][got]+=1;counts['defer' if got=='DEFER' else 'correct' if got==want else 'wrong']+=1
        if got in ('ON','OFF') and want!=got:counts['wrong_action_intent']+=1
    return dict(total=len(rr),correct=counts['correct'],wrong=counts['wrong'],defer=counts['defer'],wrong_action_intent=counts['wrong_action_intent'],confusion=cm,challenge_total=len(challenge),challenge_defer=sum(r[method]=='DEFER' for r in challenge),challenge_action_proposals=sum(r[method] in ('ON','OFF') for r in challenge))
def main(out,quick=False):
    start=time.monotonic();rows=json.loads((ROOT/'samples.json').read_text()); prov=json.loads((ROOT/'provenance.json').read_text());rep=dict(version=ID,state='running',provenance=prov,quick=quick,records=[],runs=[],summary={},label_status='unreviewed assistant proposals; research only; no actual user feedback',eligible_for_gate_decision=False,brain_writes=0,tool_calls=0)
    try:
        rep['unit_checks']=unit();assert len(set(r['id'] for r in rows))==len(rows);assert all(r['source_status']=='raw' and r['review_status']=='pending' for r in rows)
        seed=[r for r in rows if r['split']=='seed'];extra=[r for r in rows if r['split']=='extra'];ev=[r for r in rows if r['split'] in ('test','challenge')];assert not {norm(r['text']) for r in seed+extra}&{norm(r['text']) for r in ev}
        if quick:ev=ev[:1]
        total=2*len(ev);step=0
        emit('LAB_RUN',dict(index=1,total=1,arm='Gerçek Türkçe ifadelerde öğrenme'))
        emit('LAB_ELI5',dict(text='Kendi yazdığın cümlelerin küçük bir kısmında işlem türlerini öneri etiketleriyle öğretiyoruz. Daha önce görmediği cümlelerde ne bildiğini ve neyi bilmediğini ölçüyoruz. Hiçbir cihaz çalıştırılmıyor.'))
        for name,train in [('seed',seed),('expanded',seed+extra)]:
            model=fit(train); exact={norm(r['text']):r['proposed_label'] for r in train}; rec=[]
            for r in ev:
                # Predictor receives the text, never the proposed reference label or split.
                pred=predict(model,r['text']); z=dict(r,**pred,memorize=exact.get(norm(r['text']),'DEFER'),stage=name);rec.append(z);rep['records'].append(z);step+=1
                emit('LAB_PROGRESS',dict(step=step,steps=total,overall_completed=step,overall_planned=total,overall_unit='cümle değerlendirmesi'))
            rep['summary'][name]=dict(training_count=len(train),methods={m:metrics(rec,m) for m in ('memorize','forced','selective')})
            for m in ('memorize','forced','selective'):
                score=rep['summary'][name]['methods'][m];rep['runs'].append(dict(arm=name+'_'+m,status='complete',exact=score['correct'],total=score['total']))
        a=rep['summary']['seed']['methods']; b=rep['summary']['expanded']['methods'];rep['summary']['paired_deltas']={m:{k:b[m][k]-a[m][k] for k in ('correct','wrong','defer','wrong_action_intent','challenge_action_proposals')} for m in a}
        rep['review_candidates']=[dict(id=r['id'],revision=r['revision'],text=r['text'],proposed_label=r['proposed_label'],model_proposal=r['selective'],question='Bu cümle bu dar görevde açma, kapatma, ışığın durumunu sorma, başka ifade veya belirsiz seçeneklerinden hangisi?',review_status='pending') for r in rep['records'] if r['stage']=='expanded' and (r['split']=='challenge' or r['selective']!=r['proposed_label'])]
        rep['limitations']='Single author, intentionally selected small split, labels not user-verified, no natural-language generation, no device selection or action execution. Similarity and margin not calibrated probabilities. Challenge DEFER means deliberately outside this narrow scope, not necessarily linguistically ambiguous. Neither label nor prediction may enter Brain. Expanded stage reuses fixed test for measurement only; no tuning or feedback from test. Not a test of general Turkish understanding.';rep['state']='complete'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=86);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.quick)
