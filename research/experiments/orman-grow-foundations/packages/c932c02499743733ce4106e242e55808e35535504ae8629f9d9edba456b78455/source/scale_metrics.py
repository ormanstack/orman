"""Exact set/provenance and read metrics; no gold count in actual decoding."""
import numpy as np

def summarize(rows,logits,reads,threshold=0.):
    out=[]
    for r,f,z in zip(rows,logits,reads):
        f=np.asarray(f)[:len(r['words'])];picked=np.flatnonzero(f>threshold).tolist();gold=r['focus_positions'];expected=[t[0] for t in r['target']];ids=[int(z[j].argmax()) for j in picked]
        p=[float(f[j]) for j in gold];n=[float(f[j]) for j in r['anchors'] if j not in gold]
        rank=[float(a>b)+.5*float(a==b) for a in p for b in n]
        # Oracle top-k restricted to known candidate anchors; diagnostic only, never actual decoder.
        top=sorted(sorted(r['anchors'],key=lambda j:-float(f[j]))[:len(gold)])
        out.append(dict(id=r['id'],context=r['turns'][0]['text'],question=r['turns'][-1]['text'],expected=' / '.join(r['values'][j] for j in expected) or 'Hiçbiri',actual=' / '.join(r['values'][i] if i<len(r['values']) else '<invalid>' for i in ids) or 'Hiçbiri',picked=picked,gold=gold,correct=picked==gold and ids==expected,selection=picked==gold,count_correct=len(picked)==len(gold),oracle_count=top==gold,oracle_read=sum(int(z[j].argmax())==t for j,t in zip(gold,expected)),oracle_read_total=len(gold),pos_min=min(p) if p else None,neg_max=max(n) if n else None,rank_sum=sum(rank),rank_total=len(rank),fp=len(set(picked)-set(gold)),fn=len(set(gold)-set(picked))))
    s=lambda k:sum(r[k] for r in out);p=[r['pos_min'] for r in out if r['pos_min'] is not None];n=[r['neg_max'] for r in out if r['neg_max'] is not None]
    return dict(total=len(out),correct=s('correct'),selection=s('selection'),count_correct=s('count_correct'),oracle_count=s('oracle_count'),oracle_read=s('oracle_read'),oracle_read_total=s('oracle_read_total'),fp=s('fp'),fn=s('fn'),rank_sum=s('rank_sum'),rank_total=s('rank_total'),pos_min_mean=float(np.mean(p)) if p else None,neg_max_mean=float(np.mean(n)) if n else None,rows=out)

def calibrate(rows,logits):
    # Prespecified threshold grid on independent development data, no final-test labels.
    grid=np.linspace(-4,4,33);scores=[]
    for t in grid:
        scores.append(sum(np.flatnonzero(np.asarray(f)[:len(r['words'])]>t).tolist()==r['focus_positions'] for r,f in zip(rows,logits)))
    best=max(range(len(grid)),key=lambda i:(scores[i],-abs(grid[i]),-i));return float(grid[best]),int(scores[best])
