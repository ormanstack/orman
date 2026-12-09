"""Independent trusted-package launcher; no built-in product experiments."""
import os, sys, subprocess, time, uuid, threading, signal, json, tempfile, zipfile, shutil
from pathlib import Path
from keep_awake import hold_awake
from training_lock import lease,child_options
import lab_packages
from lab_live import observations
from research_story import plan_for
from lab_eli5 import ReportSummaries, purpose, one_sentence


def archive_report(report, target, live=None):
    """Publish a complete ZIP atomically, without replacing any existing file."""
    report, target = Path(report), Path(target)
    if not report.is_file() or report.is_symlink():
        raise OSError('JSON raporu bulunamadı.')
    fd, name = tempfile.mkstemp(prefix='.orman-report-', suffix='.tmp', dir=target.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.write(report, arcname=report.name)
            if live:z.writestr("live-observations.json",json.dumps(live,ensure_ascii=False,allow_nan=False))
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None: raise OSError('ZIP bütünlük kontrolü başarısız.')
        while True:
            try:
                os.link(temp, target)
                return str(target)
            except FileExistsError:
                target = target.with_name(report.stem+'-'+uuid.uuid4().hex[:8]+'.json.zip')
    finally:
        temp.unlink(missing_ok=True)

def export_archive(source,target):
    """Copy, never link, the canonical archive into the disposable export folder."""
    source,target=Path(source),Path(target)
    fd,name=tempfile.mkstemp(prefix='.orman-export-',suffix='.tmp',dir=target.parent)
    os.close(fd);temp=Path(name)
    try:
        shutil.copyfile(source,temp)
        while True:
            try:
                os.link(temp,target);return str(target)
            except FileExistsError:
                target=target.with_name(source.name[:-9]+'-'+uuid.uuid4().hex[:8]+'.json.zip')
    finally:temp.unlink(missing_ok=True)

class Labs:
    def __init__(self, root):
        self.root=Path(root); self.job=None; self.proc=None; self._cleanup=None; self._archive=None; self._summaries=ReportSummaries()
    def active(self):
        return self.proc is not None and (self.proc.poll() is None or (self._cleanup is not None and self._cleanup.is_alive()) or (self._archive is not None and self._archive.is_alive()))
    def start(self, kind, data, downloads=None):
        if self.active():raise ValueError('Bir Lab zaten çalışıyor.')
        if not isinstance(kind,str):raise ValueError('Geçersiz Lab.')
        manifest,source=lab_packages.load(data,kind)
        label,script,filename,steps,total=(manifest[k] for k in ('label','entrypoint','report','steps','total'))
        entry=source/script
        imported=True
        downloads=Path(downloads or Path.home()/'Downloads')
        ident=uuid.uuid4().hex
        # Keep JSON and canonical ZIP in Orman; Downloads is a disposable export.
        name=Path(filename)
        if os.path.lexists(downloads/name) or os.path.lexists(downloads/(name.name+'.zip')):
            name=Path(name.stem+'-'+time.strftime('%Y%m%d-%H%M%S')+'-'+ident[:8]+'.json')
        report=Path(data)/'lab-reports'/ident/name;report.parent.mkdir(parents=True,exist_ok=False)
        target=downloads/(name.name+'.zip')
        log=Path(data)/'lab-logs'/(ident+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-B','-u',str(entry),"fresh",'--steps',str(steps),'--output',str(report)]
        env={**os.environ,'ORMAN_LAB_PROGRESS':'1'}
        if imported:
            env.update(ORMAN_APP_ROOT=str(self.root.resolve()),ORMAN_LAB_PACKAGE=kind,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join([str(source.resolve()),str(self.root.resolve())]))
        with lease(data) as fd, log.open('wb') as f:
            proc=subprocess.Popen(command,cwd=self.root,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,**child_options(fd,data,env))
            hold_awake(proc,f)
        self._cleanup=None;self.proc=proc;self.job={'id':ident,'kind':kind,'label':label,'report':str(report),'log':str(log),'total':total,'steps':steps,'started':time.time(),'stopping':False,'imported':imported,'story':plan_for(manifest,source)}
        job=self.job
        def finalize():
            code=proc.wait()
            if code==0 and not job['stopping']:
                try:
                    payload=json.loads(report.read_text(encoding='utf-8'))
                    if not isinstance(payload,dict) or payload.get('state','complete')!='complete':raise ValueError('Tamamlanmış rapor gerekli.')
                    job['report_valid']=True
                    events=observations(log,job["story"].get("live"),steps)
                    job['local_archive']=archive_report(report,report.with_name(report.name+'.zip'),events)
                    job['archive']=job['local_archive']
                    target.parent.mkdir(parents=True,exist_ok=True)
                    job['archive']=export_archive(job['local_archive'],target)
                except Exception as exc:
                    job['archive_error']=f'ZIP oluşturulamadı: {exc}. Rapor yolu: {report}'
        self._archive=threading.Thread(target=finalize,daemon=True)
        self._archive.start()
        return self.status()
    def status(self):
        if self.job is None:return None
        active=self.active();j=dict(self.job);code=self.proc.poll();j['state']=('stopping' if j['stopping'] else 'running') if active else ('stopped' if j['stopping'] else 'complete' if code==0 and j.get('report_valid') else 'error');j['exit_code']=code
        if not active:self.job.setdefault('finished',time.time())
        j['elapsed_seconds']=max(0,self.job.get('finished',time.time())-j['started'])
        path=Path(j['log'])
        from collections import deque
        lines=deque(maxlen=240); eli5=deque(maxlen=80)
        summaries=self._summaries.get(j['report']); shown=set(); stages=set(); current=0
        curve=[]
        def explain(text,stage):
            if text and stage not in stages:
                stages.add(stage);lines.append('ELI5 · '+text);eli5.append(text)
        def intro(text=None):explain(text or purpose(j['label']),('intro',0))
        def begin(text=None):
            if current:explain(text or f'{current}/{j["run"]["total"]}. koşu başladı.',('begin',current))
        def testing(text=None):
            if current and current not in shown:
                explain(text or 'Eğitim adımları tamamlandı; şimdi sınav sonuçları ölçülüyor.',('testing',current))
        def results(index):
            if 1<=index<=len(summaries) and index not in shown:
                shown.add(index)
                for text in summaries[index-1]:explain(text,('results',index))
        # One explanation per actual phase, not per loss measurement or subgroup.
        # Custom package messages are optional and never duplicated with a generic one.
        try:
            with path.open(encoding='utf-8',errors='replace') as f:
                for line in f:
                    if not line.endswith('\n'):continue
                    if line.startswith('LAB_RUN '):
                        try:
                            run=json.loads(line[len('LAB_RUN '):]);idx=int(run['index']);total=int(run['total'])
                            if 1<=idx<=total:
                                intro();results(current);current=idx
                                j['run']=run;j.pop('progress',None);curve=[]
                                lines.append(line.rstrip('\n'))
                                if not j['imported']:begin()
                                continue
                        except (ValueError,TypeError,KeyError):pass
                    if line.startswith('LAB_ELI5 '):
                        try:
                            text=json.loads(line[len('LAB_ELI5 '):])['text']
                            if isinstance(text,str) and 0<len(text)<=1000:
                                text=one_sentence(text)
                                if not current:intro(text)
                                elif not j.get('progress'):begin(text)
                                elif j['progress'].get('step')==j['progress'].get('steps'):testing(text)
                                # Extra package detail stays in the raw log/JSON report.
                        except (ValueError,TypeError,KeyError):pass
                        continue
                    lines.append(line.rstrip('\n'))
                    if line.startswith('LAB_PROGRESS '):
                        try:
                            progress=json.loads(line[len('LAB_PROGRESS '):]);step=int(progress['step']);steps=int(progress['steps'])
                            if 0<=step<=steps and steps>0:
                                intro();begin();j['progress']=progress
                                a,b=progress.get('transfer_correct'),progress.get('transfer_total')
                                if type(a) is int and type(b) is int and 0<=a<=b and b>0:
                                    curve.append({'step':step,'correct':a,'total':b})
                                if not current:
                                    explain('Ölçüm sürüyor.' if progress.get('diagnostic') else 'Model eğitim örnekleriyle çalışıyor.',('progress',0))
                                elif step==steps and not j['imported'] and not progress.get('diagnostic'):testing()
                        except (ValueError,TypeError,KeyError):pass
        except OSError:pass
        intro()
        begin()
        if current and current>len(summaries) and j.get('progress') and j['progress'].get('step')==j['progress'].get('steps') and not j['progress'].get('diagnostic'):testing()
        for index in range(1,len(summaries)+1):results(index)
        if not active:
            complete=j['state']=='complete' and Path(j['report']).is_file()
            final=('Deney tamamlandı; ZIP raporu Downloads klasöründe.' if j.get('archive') else
                   'Deney tamamlandı; ZIP oluşturulamadı, JSON korundu.' if complete and j.get('archive_error') else
                   'Deney tamamlandı; rapor hazır.' if complete else
                   'İşlem sona erdi; tamamlanmamış sonuçlar kesin başarı sayılmaz.')
            if j.get('archive'):lines.append('ZIP · '+j['archive'])
            if j.get('archive_error'):lines.append(j['archive_error'])
            explain(final,('final',0))
        j['eli5']=list(eli5);j['log_tail']='\n'.join(lines)[-48000:];j['report_exists']=Path(j['report']).is_file()
        j['finished_at']=self.job.get('finished')
        j['completed_runs']=len(summaries);j['transfer_curve']=curve[-64:]
        j['findings']=self._summaries.findings if self._summaries.key and self._summaries.key[0]==j['report'] else []
        if self._summaries.key and self._summaries.key[0]==j['report'] and self._summaries.stage_data:
            j['stage_data']=self._summaries.stage_data
            j['completed_runs']=sum(r['completed'] for r in j['stage_data']['stages'])
        if 'run' in j:
            step=j.get('progress',{}).get('step',0)
            j['total_progress']=(min(max(j['run']['index']-1,0),j['run']['total']-1)*j['steps']+min(max(step,0),j['steps']))/(j['run']['total']*j['steps'])
        elif j['total']==1 and 'progress' in j:j['total_progress']=min(1,j['progress']['step']/j['steps'])
        j['live_events']=observations(path,j['story'].get('live'),j['steps'])[-128:] if j['story'].get('live') else []
        if self._summaries.key and self._summaries.key[0]==j['report']:j['live_final']=self._summaries.live_final
        return j
    def stop(self):
        if not self.active() or self.job['stopping'] or self.proc.poll() is not None:return self.status()
        self.job['stopping']=True
        proc=self.proc
        # Signal the whole experiment process group, including training child processes.
        try:os.killpg(proc.pid,signal.SIGINT)
        except ProcessLookupError:pass
        def finish():
            # The leader may exit before a child that ignores SIGINT. Always
            # signal the original group again before declaring the job stopped.
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:pass
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait()
        self._cleanup=threading.Thread(target=finish,daemon=True)
        self._cleanup.start()
        return self.status()
    def shutdown(self):
        if self.active():
            self.stop()
            if self._cleanup is not None:self._cleanup.join(timeout=10)
            if self.proc.poll() is None:
                try:os.killpg(self.proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                self.proc.wait()

        if self._archive is not None:self._archive.join()
