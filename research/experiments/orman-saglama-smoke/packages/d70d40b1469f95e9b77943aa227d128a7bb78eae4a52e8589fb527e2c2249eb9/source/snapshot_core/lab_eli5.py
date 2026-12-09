"""Numeric research summaries, no dependency on an assistant or a tool schema."""
import json,re
from lab_live import world_final
from pathlib import Path
ARM_NAMES={'micro03_s':'Küçük · yalnız karar','micro03_m':'Orta · yalnız karar','micro03_a001':'Orta · dil 0,01','micro03_a003':'Orta · dil 0,03','micro03_a010':'Orta · dil 0,10','micro02_s':'19 bin · yalnız karar','micro02_m':'71 bin · yalnız karar','micro02_l':'274 bin · yalnız karar','micro02_xl':'903 bin · yalnız karar','micro02_a001':'71 bin · dil kaybı 0,01','micro02_a003':'71 bin · dil kaybı 0,03','micro02_a010':'71 bin · dil kaybı 0,10','decision_only':'Yalnız karar','language_003':'Dil kaybı 0,03','language_010':'Dil kaybı 0,10'}
def purpose(name):
    if 'learning micro lab 02' in str(name).lower():return 'Kapasite ve yardımcı dil kaybının yeni anlam birleşimlerine aktarımını ölçüyoruz.'
    if 'learning micro lab' in str(name).lower():return 'Sıfırdan öğrenen modellerin olumsuzluk aktarımını ölçüyoruz.'
    return 'Araştırma paketi hazırlanıyor.'
def one_sentence(text):
    return ' '.join(text.split())[:400]
def ratio(g,k,n):
    a,b=g.get(k),g.get(n)
    return (a,b) if type(a) is int and type(b) is int and 0<=a<=b and b>0 else None
def finding(r,i):
    scores=[];final=r.get('final',{});groups=final.get('groups',{}) if isinstance(final,dict) else {}
    if isinstance(groups,dict):
        for name,label,k,n in [('all','Son sınav kararları','exact','total'),('transfer','Aktarım çiftleri','pair_correct','pair_total'),('repair','Düzeltme çiftleri','pair_correct','pair_total')]:
            g=groups.get(name,{})
            if isinstance(g,dict) and (v:=ratio(g,k,n)):scores.append({'label':label,'correct':v[0],'total':v[1]})
    tests=r.get('tests',{})
    if not isinstance(tests,dict):tests={}
    validation=tests.get('validation',{})
    training=tests.get('training',{})
    for v,label in [(training,'Öğretilen çiftler'),(validation,'Geliştirme çiftleri')]:
        if isinstance(v,dict):
            g=v.get('groups',{}).get('all',{})
            if isinstance(g,dict) and (pair:=ratio(g,'pair_correct','pair_total')):scores.append({'label':label,'correct':pair[0],'total':pair[1]})
    if not scores:
        for name,label in [('near','Son sınav'),('novel','Aktarım'),('validation','Doğrulama')]:
            v=tests.get(name,{})
            if not isinstance(v,dict):continue
            g=v.get('groups',{}).get('all',{})
            if isinstance(g,dict) and (a:=ratio(g,'exact','total')):scores.append({'label':label,'correct':a[0],'total':a[1]})
    bank=final if isinstance(final,dict) and final.get('macro_pair_accuracy') is not None else validation
    macro=bank.get('macro_pair_accuracy') if isinstance(bank,dict) else None
    return {'index':i,'method':ARM_NAMES.get(r.get('arm'),str(r.get('arm',''))[:80]),'scores':scores,'seed':r.get('seed'),'guided':r.get('representation') in ('boundary','canonical'),'macro':macro if type(macro) in (int,float) and 0<=macro<=1 else None,'macro_label':('Final · ortak temel sınavlar' if 'synthetic_validation' in r else 'Final · eşit ağırlıklı aktarım') if bank is final else 'Geliştirme · eşit ağırlıklı aktarım'}


def stage_snapshot(obj):
    """Compact view of staged reports; never expose full training rows on mobile."""
    config=obj.get('config') or {}; plans=config.get('stages'); seeds=config.get('seeds')
    if not isinstance(plans,list) or not isinstance(seeds,list) or not seeds:return None
    rows=[];known=set()
    for plan in plans:
        if not isinstance(plan,(list,tuple)) or len(plan)!=2: return None
        name,conditions=plan
        if not isinstance(name,str) or name in known or not isinstance(conditions,list) or not conditions:return None
        known.add(name);rows.append({'name':name,'planned':len(conditions)*len(seeds),'completed':0,'failed':0,'seconds':0.0,'last':None})
    by={r['name']:r for r in rows}
    for r in obj.get('runs',[]):
        if not isinstance(r,dict) or r.get('stage') not in by:continue
        stage=by[r['stage']]
        if r.get('status')!='complete':stage['failed']+=1;continue
        stage['completed']+=1
        secs=r.get('run_seconds')
        if type(secs) in (int,float) and 0<=secs<1e8:stage['seconds']+=secs
        t=r.get('tests') or {};new=t.get('new_validation') or {};old=t.get('independent_exam') or {}
        calc=(new.get('groups') or {}).get('tool_calc',{});prev=(old.get('groups') or {}).get('tool_calc',{})
        stage['last']={'method':r.get('arm'),'seed':r.get('seed'),'math':ratio(calc,'correct','total'),'old_math':ratio(prev,'correct','total')}
    return {'stages':rows,'unlimited':config.get('deadline_seconds') is None}

class ReportSummaries:
    def __init__(self):self.key=None;self.runs=[];self.findings=[];self.stage_data=None;self.live_final=None
    def get(self,path):
        try:
            p=Path(path);st=p.stat();key=(str(p),st.st_ino,st.st_mtime_ns,st.st_size)
            if key==self.key:return self.runs
            obj=json.loads(p.read_text(encoding='utf-8'));runs=obj.get('runs',[])
            if not isinstance(runs,list):return []
            self.stage_data=stage_snapshot(obj)
            self.live_final=next((v for i,r in reversed(list(enumerate(runs,1))) if isinstance(r,dict) and (v:=world_final(r,i))),None) if obj.get("version")=="meaning-world-1" else None
            self.findings=[finding(r,i) for i,r in enumerate(runs,1) if isinstance(r,dict)]
            self.runs=[[f'{f["index"]}. koşu: '+(', '.join(f'{s["label"]} {s["correct"]}/{s["total"]}' for s in f['scores']) or 'Rapor kaydedildi.') ] for f in self.findings];self.key=key
        except (OSError,ValueError,TypeError,AttributeError,RecursionError):return self.runs if self.key and self.key[0]==str(path) else []
        return self.runs
