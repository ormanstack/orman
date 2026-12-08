import argparse,json,os,time,tempfile
from pathlib import Path
from fixtures import build,validate,digest
from audit import METHODS,evaluate
HERE=Path(__file__).resolve().parent

def emit(k,**p):print(k+' '+json.dumps(p,ensure_ascii=False),flush=True)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.micro03-');
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def main():
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=1);p.add_argument('--output',required=True);args=p.parse_args()
    if args.steps!=1:raise ValueError('Audit steps must equal 1')
    t=time.monotonic();banks=build();validation=validate(banks)
    frozen=json.loads((HERE/'bank-lock.json').read_text());assert validation==frozen,'Bank changed'
    # No final predictions. Hashes verify identity only. Do not tune from final bank.
    report={'version':'learning-micro-03-audit-v2','state':'running','design':'Preflight only; no neural training, no final scoring; train-only lexical baselines; final bank frozen pending language review.','language_review':'v1 external review applied; v2 not independently reviewed','bank_validation':validation,'runs':[]}
    emit('LAB_ELI5',text='Aynı kelimeler farklı anlama geldiğinde basit yöntemlerin nerede zorlandığını ölçüyoruz.')
    for i,method in enumerate(METHODS,1):
        emit('LAB_RUN',index=i,total=len(METHODS),arm=method)
        emit('LAB_ELI5',text=f'{method}: yalnızca geliştirme bankasını ölçüyoruz.')
        emit('LAB_PROGRESS',step=0,steps=1,diagnostic=True)
        r=evaluate(banks['train'],banks['dev'],method);report['runs'].append(r);save(args.output,report)
        emit('LAB_PROGRESS',step=1,steps=1,diagnostic=True)
    report.update(state='complete',seconds=time.monotonic()-t);save(args.output,report)
if __name__=='__main__':main()
