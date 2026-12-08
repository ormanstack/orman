"""Post-training only. Gold labels are used solely for measurement, never to choose the model's answer."""
import numpy as np
from goal_data import predict_row
THRESHOLDS=(-2.,-1.,-.5,0.,.5,1.,2.)

def floats(x):return np.asarray(x,dtype=float).tolist()
def diagnose(r,f,z,eligible,span_valid,local_norm,context_norm,match_norm):
    pos=np.flatnonzero(eligible); candidates=np.flatnonzero(span_valid);candidates=candidates[candidates!=0]
    gold=r['focus_positions'];gset=set(gold); assert gset.issubset(set(pos)) and len(gold)==len(r['target']) and len(candidates)
    rank=sorted(pos.tolist(),key=lambda j:(-float(f[j]),j)); top=rank[0]
    selected=np.flatnonzero((f>0)&eligible).tolist()
    read=z.argmax(-1);pred=predict_row(r,[int(read[j]) for j in selected]+[0]); oracle=[]
    for j,t in zip(gold,r['target']):
        best=int(read[j]); assert best in candidates and set(t).issubset(set(candidates))
        ordered=sorted(candidates.tolist(),key=lambda k:(-float(z[j,k]),k));gold_rank=min(ordered.index(k)+1 for k in t)
        overlap=any(max(r['spans'][best][0],r['spans'][k][0])<=min(r['spans'][best][1],r['spans'][k][1]) for k in t)
        category='correct' if best in t else 'same_text_other_span' if r['values'][best] in [r['values'][k] for k in t] else 'overlap_wrong_span' if overlap else 'other_source_span'
        oracle.append(dict(focus=j,expected_indices=t,predicted_index=best,expected=[r['values'][k] for k in t],predicted=r['values'][best],predicted_span=r['spans'][best],gold_rank=gold_rank,category=category,reader_margin=float(max(z[j,k] for k in t)-max((z[j,k] for k in candidates if k not in t),default=-1e9)),reader_scores=floats(z[j,candidates])))
    sweep={}
    for threshold in THRESHOLDS:
        pick=np.flatnonzero((f>threshold)&eligible).tolist();p=predict_row(r,[int(read[j]) for j in pick]+[0]);sweep[str(threshold)]=dict(count=len(pick),scope_exact=pick==gold,correct=p['correct'])
    neg=[j for j in pos if j not in gset]
    return dict(id=r['id'],words=r['words'],turns=r['turns'],eligible_positions=pos.tolist(),focus_scores=floats(f[pos]),gold_focus=gold,selected_focus=selected,top1_position=top,top1_gold=top in gset,top1_read_correct=(len(gold)==1 and int(read[top]) in r['target'][0]),scope_margin=float(min(f[j] for j in gold)-max(f[j] for j in neg)) if neg else None,answer=pred,span_ids=candidates.tolist(),span_endpoints=[r['spans'][k] for k in candidates],oracle=oracle,local_norm=floats(local_norm[:len(r['words'])]),context_norm=floats(context_norm[:len(r['words'])]),projected_match_norm=floats(match_norm[:len(r['words'])]),thresholds=sweep)

def summarize(rows):
    single=[r for r in rows if len(r['gold_focus'])==1];bad_count=[r for r in single if len(r['selected_focus'])!=1];oracle=[o for r in rows for o in r['oracle']]
    from collections import Counter
    return dict(total=len(rows),correct=sum(r['answer']['correct'] for r in rows),single_total=len(single),single_top1_gold=sum(r['top1_gold'] for r in single),single_top1_read_correct=sum(r['top1_read_correct'] for r in single),single_bad_count=len(bad_count),single_bad_count_top1_gold=sum(r['top1_gold'] for r in bad_count),oracle_categories=dict(Counter(o['category'] for o in oracle)),threshold_sweep={str(t):dict(scope_exact=sum(r['thresholds'][str(t)]['scope_exact'] for r in rows),correct=sum(r['thresholds'][str(t)]['correct'] for r in rows)) for t in THRESHOLDS},rows=rows)
