"""Small, read-only status projection for the LAN mobile interface."""
import json, math
from pathlib import Path
from lab_eli5 import ARM_NAMES
from research_story import story
from lab_live import projection



def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def fraction(step, total):
    return min(1, max(0, step / total)) if step is not None and total is not None and total > 0 else None


def read_json(path):
    try:
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def research_context(label, kind='Lab'):
    n=str(label).lower()
    if 'learning micro lab 02' in n:return ('Öğrenme yöntemi ve model boyutu anlam aktarımını nasıl etkiliyor?', 'Eski model kullanılmıyor. 12 fiil ve dört anlam yapısının bazı eşleşmeleri eğitimde yok. Dört model ölçeği ve 71 bin parametreli modelde dört yardımcı dil kaybı ağırlığı karşılaştırılıyor. Her karşıt çiftin iki cümlesi de doğru olmalı.')
    if 'learning micro lab' in n:return ('Olumsuzluğu yeni fiillere aktarabilir mi?', 'Bloom veya eski araçlar kullanılmıyor. Sıfırdan öğrenen modeller aynı cümleleri görüyor; yalnızca yardımcı dil kaybının ağırlığı değişiyor. Aktarım sınavında her olumlu ve olumsuz çiftin iki tarafı da doğru olmalı.')
    return ('Araştırma sürüyor', 'Bu deneyin ayrıntılı amacı henüz tanımlı değil.')


def activity_context(label,phase,arm=None,kind='Lab',diagnostic=False):
    question,benefit=research_context(label,kind)
    method=ARM_NAMES.get(arm,str(arm or ''))
    actions={'preparing':'Model ve deney verileri hazırlanıyor.', 'starting':'Model ve eğitim verileri hazırlanıyor.',
             'training':'Model eğitim örneklerinden öğreniyor.', 'train':'Model eğitim örneklerinden öğreniyor.',
             'validation':'Model ayrı doğrulama örnekleriyle ölçülüyor.', 'validation_tasks':'Modelin görev başarısı ölçülüyor.',
             'testing':'Eğitilen model sınava giriyor; sonuçlar henüz kesinleşmedi.',
             'finalizing':'Son ölçümler ve rapor hazırlanıyor.', 'complete':'İşlem tamamlandı; ölçülen sonuçlar aşağıda.',
             'error':'İşlem hatayla sona erdi; tamamlanmayan sonuçlar başarı sayılmaz.',
             'stopped':'İşlem durduruldu.', 'stopping':'İşlemin güvenli şekilde durması bekleniyor.'}
    action=actions.get(phase,'İşlemin durumu güncelleniyor.')
    if 'learning micro lab' in str(label).lower() and phase in ('training','train'):action='Model, olumlu ve olumsuz emirleri öğreniyor; ayrı geliştirme çiftleriyle yeni fiillere aktarım ölçülüyor.'
    if 'learning micro lab 02' in str(label).lower() and phase in ('training','train'):action='Model emir, istek, unutma ve kendi sözünü düzeltme yapılarını öğreniyor; görülmemiş fiil-yapı çiftlerine aktarım ölçülüyor.'
    if diagnostic and phase in ('training','testing','train'):action='Mevcut modelin davranışı ölçülüyor; bu bir eğitim adımı değil.'
    return {'question':question,'benefit':benefit,'action':action,'method':method}


def compare_findings(findings, state, done, total):
    # Compare only the same metric, the same initialization seeds and the same guidance category.
    # A single best run is not a method average; neither proves statistical superiority.
    from collections import defaultdict
    groups = defaultdict(list)
    for f in findings:
        v = number(f.get('macro'))
        if v is not None and 0 <= v <= 1 and f.get('method') and f.get('macro_label'):
            groups[(bool(f.get('guided')), f['macro_label'])].append(f)
    if not groups:
        return None
    # Prefer raw text and development measurements; final metrics only once the job is complete.
    valid = [(k, rows) for k, rows in groups.items() if state == 'complete' or not k[1].startswith('Final')]
    if not valid:
        return None
    (guided, metric), rows = sorted(valid, key=lambda x:(x[0][0], not x[0][1].startswith('Final') if state=='complete' else False, -len(x[1])))[0]
    best = max(rows, key=lambda f:f['macro'])
    by = defaultdict(dict)
    duplicate = False
    for f in rows:
        seed = number(f.get('seed'))
        if seed is None:continue
        if seed in by[f['method']]:duplicate=True
        by[f['method']][seed] = f['macro']
    shared = set.intersection(*(set(v) for v in by.values())) if len(by)>=2 and not duplicate and len(by)==len({f['method'] for f in rows}) else set()
    means = sorted(((sum(v[s] for s in shared)/len(shared), k) for k,v in by.items()),reverse=True) if shared else []
    leaders = [k for v,k in means if abs(v-means[0][0])<1e-12] if means else []
    return {'metric':metric,'guided':guided,'has_guided':any(k[0] for k in groups),'best':{'method':best['method'],'score':best['macro'],'index':best['index']},
            'leader':{'methods':leaders,'score':means[0][0]} if means else None,
            'ranking':[{'method':k,'score':v} for v,k in means],
            'matched_seeds':len(shared),'methods':len(by),'measured_runs':len(rows),
            'complete':state=='complete' and done==total and total>0,'state':state}


def runner_board(job, state):
    from collections import defaultdict
    planned=(job.get('story') or {}).get('runners',[])
    findings=job.get('findings') or []
    by={r['method']:dict(r,done=0) for r in planned}
    for f in findings:
        name=f.get('method')
        if not name:continue
        row=by.setdefault(name,dict(method=name,guided=bool(f.get('guided')),expected=None,done=0))
        row['done']+=1
    arm=(job.get('run') or {}).get('arm')
    current=ARM_NAMES.get(arm,arm) if arm and state in ('running','stopping') else None
    if current and current not in by:
        by[current]=dict(method=current,guided=any(f.get('method')==current and f.get('guided') for f in findings),expected=None,done=0)
    groups=[]
    for guided in (False,True):
        rows=[dict(r,active=r['method']==current) for r in by.values() if r['guided']==guided]
        if not rows:continue
        c=compare_findings([f for f in findings if bool(f.get('guided'))==guided],state,job.get('completed_runs',0),job.get('total',0))
        ranks={r['method']:r['score'] for r in (c or {}).get('ranking',[])}
        for r in rows:r['score']=ranks.get(r['method'])
        rows.sort(key=lambda r:(r['score'] is None,-(r['score'] or 0),-r['done'],r['method']))
        groups.append({'guided':guided,'metric':(c or {}).get('metric'),'matched_seeds':(c or {}).get('matched_seeds',0),'ranked':len(ranks),'runners':rows})
    return {'groups':groups,'planned':bool(planned)}


def staged_summary(job):
    data=job.get('stage_data')
    if not data:return None
    state=job['state'];run=job.get('run') or {};progress=job.get('progress') or {}
    active=state in ('running','stopping');current=run.get('stage') or str(run.get('arm','')).split(' · ',1)[0]
    step=number(progress.get('step'));steps=number(progress.get('steps',job.get('steps')))
    step_fraction=fraction(step,steps) or 0
    rows=[];offset=0;last=None
    for r in data['stages']:
        planned=r['planned'];completed=r['completed'];failed=r['failed'];processed=completed+failed
        is_current=active and r['name']==current and processed<planned
        # A completed report row may precede the next LAB_RUN log line.
        idx=number(run.get('index'));inflight=is_current and idx is not None and idx>offset+processed
        f=min(1,(processed+(step_fraction if inflight else 0))/planned)
        status=('done' if processed>=planned and not failed else 'failed' if processed>=planned else 'active' if is_current else 'pending' if active else 'incomplete')
        rows.append({**r,'progress':f,'status':status})
        if r.get('last'):last=r['last']
        offset+=planned
    return {'stages':rows,'unlimited':data['unlimited'],'current':current if active else None,'method':run.get('method') or str(run.get('arm','')).partition(' · ')[2],
            'completed':sum(r['completed'] for r in rows),'failed':sum(r['failed'] for r in rows),'planned':offset,'last':last,
            'progress':sum(r['planned']*r['progress'] for r in rows)/max(1,offset)}

def lab_summary(job):
    if not job:
        return {'state': 'idle'}
    state = job['state']
    active = state in ('running', 'stopping')
    run, progress = job.get('run') or {}, job.get('progress') or {}
    f = 1 if state == 'complete' else number(job.get('total_progress'))
    if f is not None:
        f = min(1, max(0, f))
    staged=staged_summary(job)
    if staged is not None:f=staged['progress']
    elapsed = number(job.get('elapsed_seconds'))
    eta = math.ceil(elapsed * (1-f)/f) if active and state != 'stopping' and elapsed is not None and f is not None and .03 <= f < 1 else None
    phase = ('stopping' if state == 'stopping' else 'finalizing' if active and f == 1 else
             'testing' if active and progress and progress.get('step')==progress.get('steps') else
             'training' if active and progress else 'preparing' if active else state)
    return {'state': state, 'kind':'Lab', 'label': job['label'], 'phase': phase, 'progress': f,
            'eta_seconds': eta, 'elapsed_seconds': elapsed, 'staged': staged, 'run_index': number(run.get('index')),
            'run_total': number(run.get('total', job.get('total'))), 'arm': run.get('arm'),
            'seed': number(run.get('seed')), 'step': number(progress.get('step')),
            'steps': number(progress.get('steps', job.get('steps'))),
            'loss': number(progress.get('loss')), 'validation_loss': number(progress.get('validation_loss')),
            'completed_runs': number(job.get('completed_runs')),
            'transfer_curve': [{'step':p['step'],'correct':p['correct'],'total':p['total']} for p in (job.get('transfer_curve') or [])[-64:] if isinstance(p,dict) and all(type(p.get(k)) is int for k in ('step','correct','total')) and 0<=p['correct']<=p['total'] and p['total']>0 and p['step']>=0],
            'findings': job.get('findings', [])[-60:],
            'runners': runner_board(job,state),
            'comparison': compare_findings(job.get('findings', []),state,job.get('completed_runs',0),job.get('total',0)),
            'research': activity_context(job['label'],phase,run.get('arm'),diagnostic=bool(progress.get('diagnostic'))),
            'story': story(job,phase,job.get('findings',[]),job.get('transfer_curve',[])),
            'live': projection(job,phase),
            'report_ready': state == 'complete' and bool(job.get('report_exists')),
            'eli5': [x for x in job.get('eli5', [])[-60:] if isinstance(x,str)],
            'updated_at': number(job.get('started'))}

