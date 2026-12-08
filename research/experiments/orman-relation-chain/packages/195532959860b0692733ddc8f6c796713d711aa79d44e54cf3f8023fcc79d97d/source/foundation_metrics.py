import numpy as np

def summarize(rows,logits,reads):
    out=[]
    for r,f,z in zip(rows,logits,reads):
        # Actual prior decoder considers all nonpadding positions, including question tokens.
        picked=np.flatnonzero(f[:len(r['words'])]>0).tolist();gold=r['focus_positions'][0];neg=next(a for a in r['anchors'] if a!=gold)
        pos=float(f[gold]);other=float(f[neg]);order=1. if pos>other else .5 if pos==other else 0.
        ids=[int(z[j].argmax()) for j in picked];expected=r['target'][0][0]
        out.append(dict(id=r['id'],context=r['turns'][0]['text'],question=r['turns'][-1]['text'],expected=r['values'][expected],actual=' / '.join(r['values'][i] if i<len(r['values']) else '<invalid>' for i in ids) or 'Hiçbiri',picked=picked,correct=picked==[gold] and ids==[expected],selection=picked==[gold],rank=order,top_one=order==1.,oracle_read=int(z[gold].argmax())==expected,pos_logit=pos,neg_logit=other,all_anchors=all(a in picked for a in r['anchors']),none=not picked,fp=len(set(picked)-{gold}),fn=int(gold not in picked)))
    n=len(out);pairs=list(zip(out[::2],out[1::2]));return dict(correct=sum(r['correct'] for r in out),total=n,selection=sum(r['selection'] for r in out),rank_accuracy=sum(r['rank'] for r in out)/n,oracle_count_top1=sum(r['top_one'] for r in out),oracle_read=sum(r['oracle_read'] for r in out),pair_correct=sum(a['correct'] and b['correct'] for a,b in pairs),pair_total=len(pairs),all_anchors=sum(r['all_anchors'] for r in out),none=sum(r['none'] for r in out),fp=sum(r['fp'] for r in out),fn=sum(r['fn'] for r in out),pos_mean=sum(r['pos_logit'] for r in out)/n,neg_mean=sum(r['neg_logit'] for r in out)/n,rows=out)
