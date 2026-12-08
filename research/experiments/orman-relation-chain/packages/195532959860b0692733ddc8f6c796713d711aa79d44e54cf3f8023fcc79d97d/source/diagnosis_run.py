"""Orman API 1 overnight orchestrator. One isolated process per block.
Core archives the aggregate JSON; every block also has its own atomic JSON.
"""
import argparse, json, os, subprocess, sys, time, traceback, uuid
from pathlib import Path
from diagnosis_plan import BLOCKS,STEPS,TOTAL,SEEDS,NAT,PRE,BATCH
HERE=Path(__file__).resolve().parent

def save(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def emit(name,**data):
    print(name+' '+json.dumps(data,ensure_ascii=False,allow_nan=False),flush=True)

def merge(report, block_id, child, exit_code=None, error=None):
    """Replace this block's checkpoint, never append duplicate runs."""
    slot=next(b for b in report['blocks'] if b['id']==block_id)
    slot.update({k:v for k,v in child.items() if k!='runs'})
    slot['runs_recorded']=len(child.get('runs',[]))
    if exit_code is not None:slot['exit_code']=exit_code
    if error is not None:slot['error']=error
    prev=[r for r in report['runs'] if r['block']!=block_id]
    new=list(child.get('runs',[]))
    # A process-level failure may occur before an arm records its result.
    # Account for every unattempted arm without pretending it was trained.
    if exit_code is not None:
        if exit_code!=0 or child.get('state')!='complete' or len(new)!=slot['planned_runs'] or any(r.get('status')!='complete' for r in new):
            slot['state']='technical_failures'
        else:slot['state']='complete'
        arms=slot['arms'];done={(r.get('variant'),r.get('seed')) for r in new}
        for seed in SEEDS:
            for arm in arms:
                if (arm,seed) not in done:
                    new.append(dict(status='not_run',block=block_id,stage=slot['title'],arm=slot['title']+' · '+arm,variant=arm,seed=seed,error=error or 'Block exited before recording this run.'))
        slot['completed_runs']=sum(r['status']=='complete' for r in new)
        slot['failed_runs']=sum(r['status']!='complete' for r in new)
    report['runs']=prev+new
    report['completed_runs']=sum(r['status']=='complete' for r in report['runs'])
    report['failed_runs']=sum(r['status']!='complete' for r in report['runs'])
    report['recorded_runs']=len(report['runs'])
    report['actual_examples_completed']=sum(r.get('budget',{}).get('actual_examples',0) for r in report['runs'] if r['status']=='complete')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
    output=Path(a.output).resolve();folder=output.parent/'diagnosis-blocks'/uuid.uuid4().hex;folder.mkdir(parents=True,exist_ok=False)
    report=dict(state='running',version='meaning-error-anatomy-1',display_name='Hatanın Anatomisi',config=dict(steps=STEPS,planned_runs=TOTAL,blocks=len(BLOCKS),seeds=SEEDS,natural_steps=NAT,replay_steps=NAT//2,pre_steps_per_stage=PRE,batch=BATCH,planned_examples=(TOTAL*(NAT+NAT//2)+len(BLOCKS)*len(SEEDS)*3*PRE)*BATCH,independent='Each block starts new models; no learned weights or result-dependent decisions pass between blocks. Same seed/pretraining within each comparison.',limitation='Exact old training protocol reruns; no new learning intervention. Scores, norms and oracle spans are post-training diagnostics only. Reproduction hash mismatches reported, not hidden.'),blocks=[dict(id=i,title=t,arms=arms,planned_runs=len(arms)*len(SEEDS),state='pending',report_file=str((folder/(i+'.json')).relative_to(output.parent))) for i,t,arms in BLOCKS],runs=[],completed_runs=0,failed_runs=0,recorded_runs=0,actual_examples_completed=0)
    start=time.monotonic();save(output,report);offset=0
    try:
        for block_id,title,arms in BLOCKS:
            childfile=folder/(block_id+'.json');childlog=folder/(block_id+'.log');
            slot=next(b for b in report['blocks'] if b['id']==block_id);slot['state']='running';save(output,report)
            emit('LAB_ELI5',text=f'{title}: bağımsız blok başladı.')
            n=len(arms)*len(SEEDS);code=-1;error=None;proc=None
            try:
                with childlog.open('w',encoding='utf8') as log:
                    # Remain in Core's process group so Stop reaches every child.
                    proc=subprocess.Popen([sys.executable,'-B','-u',str(HERE/('dimensions_diagnosis.py' if block_id=='01-dimensions' else 'contrasts_diagnosis.py')),'fresh','--steps',str(STEPS),'--output',str(childfile),'--block',block_id],cwd=str(HERE),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',bufsize=1,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'})
                    for line in proc.stdout:
                        log.write(line);log.flush()
                        if line.startswith('LAB_RUN '):
                            event=json.loads(line[8:]);event['index']+=offset;event['total']=TOTAL;emit('LAB_RUN',**event)
                        elif line.startswith('LAB_SAVED '):
                            merge(report,block_id,read(childfile));report['elapsed_seconds']=time.monotonic()-start;save(output,report)
                        else:print(line.rstrip('\n'),flush=True)
                    code=proc.wait()
            except Exception as exc:
                error=str(exc);traceback.print_exc()
                if proc is not None and proc.poll() is None:
                    proc.terminate();proc.wait()
            try:child=read(childfile) if childfile.exists() else dict(state='failed',runs=[])
            except (OSError,ValueError) as exc:
                child=dict(state='failed',runs=[r for r in report['runs'] if r['block']==block_id]);error=error or str(exc);code=-1
            merge(report,block_id,child,code,error or (f'Block process exit {code}' if code else None));report['elapsed_seconds']=time.monotonic()-start;save(output,report)
            # Always persist a block file, even if setup failed before child saved it.
            # Each standalone file includes every planned result/status, not just successful runs.
            completed_slot=next(b for b in report['blocks'] if b['id']==block_id)
            save(childfile,{**child,'state':completed_slot['state'],'completed_runs':completed_slot['completed_runs'],'failed_runs':completed_slot['failed_runs'],'runs':[r for r in report['runs'] if r['block']==block_id],'exit_code':code,'error':completed_slot.get('error')})
            emit('LAB_ELI5',text=f'{title}: {completed_slot["completed_runs"]}/{n} koşu tamamlandı; sonraki bağımsız bloğa geçiliyor.')
            offset+=n
    except KeyboardInterrupt:
        # Core sends SIGINT to the entire group. Last saved runs remain on disk.
        report['state']='stopped';report['completion_reason']='user_interrupt';report['elapsed_seconds']=time.monotonic()-start;save(output,report);raise
    report.update(state='complete',seconds=time.monotonic()-start,completion_reason='all_runs' if report['completed_runs']==TOTAL else 'technical_failures');save(output,report)

if __name__=='__main__':main()
