"""Version 1 live observation protocol. Read-only telemetry, not training logic.
Packages call emit_live after a development probe (never held-out final tests).
"""
import json
from collections import deque

MAX_METRICS=4
MAX_LINE=16000

def clean(v,n):
    return ' '.join(v.split())[:n] if isinstance(v,str) else ''

def ratio(v):
    if not isinstance(v,dict):return None
    a,b=v.get('correct'),v.get('total')
    if type(a) is int and type(b) is int and 0<=a<=b<=10**9 and b>0:return {'correct':a,'total':b}

def spec(raw):
    if not isinstance(raw,dict) or raw.get('api')!=1:return {}
    metrics=raw.get('metrics');out=[];seen=set()
    if not isinstance(metrics,list) or not 1<=len(metrics)<=MAX_METRICS:return {}
    for m in metrics:
        if not isinstance(m,dict):return {}
        k=clean(m.get('id'),40);label=clean(m.get('label'),80)
        if not k or not label or k in seen:return {}
        seen.add(k);out.append({'id':k,'label':label})
    primary=raw.get('primary')
    return {'api':1,'metrics':out,'primary':primary if isinstance(primary,str) and primary in seen else out[0]['id']}

def example(raw):
    if not isinstance(raw,dict):return None
    result={k:clean(raw.get(k),n) for k,n in [('context',420),('question',160),('expected',130),('actual',130),('explanation',180)]}
    if not all(result[k] for k in ('question','expected','actual')):return None
    return result

def observation(raw,definition,run,steps):
    if not isinstance(raw,dict) or not definition or not isinstance(run,dict):return None
    step=raw.get('step');phase=raw.get('phase')
    if type(step) is not int or not 0<=step<=steps or phase not in ('development','final'):return None
    if type(raw.get('run')) is not int or raw['run']!=run.get('index'):return None
    if phase=='final' and step!=steps:return None
    metrics=raw.get('metrics');out={}
    if not isinstance(metrics,dict):return None
    for m in definition['metrics']:
        v=ratio(metrics.get(m['id']))
        if v:out[m['id']]=v
    if not out:return None
    return {'run':raw['run'],'step':step,'phase':phase,'metrics':out,'example':example(raw.get('example'))}

def emit_live(run,step,metrics,example=None,phase='development'):
    """Emit measured counts; caller must use independent development data and no training RNG."""
    raw=dict(run=run,step=step,phase=phase,metrics=metrics,example=example)
    line=json.dumps(raw,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if len(line)>MAX_LINE:raise ValueError('LAB_LIVE too large')
    print('LAB_LIVE '+line,flush=True)

def observations(path,definition,steps):
    """Read compact validated events, no parsing of incomplete last lines."""
    if not definition:return []
    events=deque(maxlen=4096);run=None;last=-1;final=False
    try:
        with open(path,encoding='utf-8',errors='replace') as f:
            for line in f:
                if not line.endswith('\n'):continue
                try:
                    if line.startswith('LAB_RUN '):
                        run=json.loads(line[8:]);last=-1;final=False
                    elif line.startswith('LAB_LIVE ') and len(line)<=MAX_LINE+10:
                        e=observation(json.loads(line[9:]),definition,run,steps)
                        if e and e['step']>=last and not final:
                            events.append(e);last=e['step'];final=e['phase']=='final'
                except (ValueError,TypeError,AttributeError):continue
    except OSError:pass
    return list(events)

WORLD_SPEC=spec({'api':1,'primary':'multi','metrics':[{'id':'multi','label':'Çok özellikli nesneler'},{'id':'equal','label':'Aynı değer, ayrı kaynak'},{'id':'novel','label':'Yeni kelimeler'},{'id':'null','label':'Eksik bilgi (tanı)'}]})

def world_final(r,index):
    """Legacy Anlamın Dünyası: use real completed-run report, not interim estimates."""
    if r.get('status')!='complete':return None
    banks=r.get('synthetic_validation') or {};metrics={}
    for key in ('multi','equal','novel','null'):
        v=banks.get(key+'_natural',{});p=ratio({'correct':v.get('source_set_exact' if key=='equal' else 'correct'),'total':v.get('total')})
        if p:metrics[key]=p
    rows=banks.get('multi_natural',{}).get('rows',[])
    sample=next((x for x in rows if isinstance(x,dict) and not x.get('correct')),None) or next((x for x in rows if isinstance(x,dict)),None)
    ex=None
    if sample:
        turns=sample.get('turns') or [];texts=[x.get('text','') for x in turns if isinstance(x,dict)]
        if len(texts)>=2:
            exp=' / '.join(' veya '.join(str(v) for v in a) for a in sample.get('expected',[]) if isinstance(a,list)) or 'Boş hedef'
            act=' / '.join(map(str,sample.get('selected',[]))) or 'Boş hedef'
            why='Kaynak ve cevap doğru.' if sample.get('correct') else 'Cevap metni doğru, kaynak veya sıra yanlış.' if sample.get('value_exact') else 'Beklenen cevap ile seçilen kaynaklar eşleşmedi.'
            ex=example(dict(context=' '.join(texts[:-1]),question=texts[-1],expected=exp,actual=act,explanation=why))
    return {'run':index,'step':None,'phase':'final','metrics':metrics,'example':ex} if metrics else None

def projection(job,phase):
    plan=job.get('story') or {};definition=plan.get('live') or {};run=job.get('run') or {};events=job.get('live_events') or []
    current=[e for e in events if e['run']==run.get('index')];latest=current[-1] if current else None
    if not latest:
        fallback=job.get('live_final')
        if fallback:latest=fallback
        elif events:latest=events[-1]
    action={'preparing':'Model ve örnekler hazırlanıyor.','training':'Model eğitim örnekleriyle çalışıyor.','testing':'Modelin öğrendikleri sınanıyor.','finalizing':'Son ölçümler ve rapor kaydediliyor.','complete':'Koşular tamamlandı.','stopping':'Deney durduruluyor.','stopped':'Deney durduruldu.','error':'Deney hata ile sona erdi.'}.get(phase,'Deney sürüyor.')
    if phase=='training' and plan.get('title')=='Anlamın Dünyası':
        arm=run.get('arm'); modes={'A':'yapay cümleler ve tek özellik','B':'doğal cümleler ve tek özellik','C':'yapay cümleler ve çok özellik','D':'doğal cümleler ve çok özellik'}
        if arm in modes:action='Bu koşuda '+modes[arm]+' karşılaştırılıyor. Şu an eğitim sürüyor; ilişki başarısı sınavda ölçülecek.'
    metrics=[]
    for m in definition.get('metrics',[]):
        p=(latest or {}).get('metrics',{}).get(m['id']);metrics.append({**m,**(p or {'correct':None,'total':None})})
    curve=[];primary=definition.get('primary')
    for e in current:
        p=e['metrics'].get(primary)
        if e['phase']=='development' and p:curve.append({'step':e['step'],**p})
    trend=''
    if len(curve)>=2:
        a,b=curve[-2:]; delta=b['correct']/b['total']-a['correct']/a['total']
        trend=('Son iki ara sınavda doğru cevap oranı '+('arttı.' if delta>0 else 'azaldı.' if delta<0 else 'değişmedi.')+' Bu, henüz nihai sonuç değil.')
    return {'trend':trend,'action':action,'question':clean(plan.get('question'),300),'experiment':clean(plan.get('experiment'),500),'metrics':metrics,'example':(latest or {}).get('example'),'measurement':None if not latest else {k:latest[k] for k in ('run','step','phase')},'curve':curve[-64:],'curve_label':next((m['label'] for m in definition.get('metrics',[]) if m['id']==primary),'')}
