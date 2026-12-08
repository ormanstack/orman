from collections import Counter
from goal_data import predict_row

def detail(row,selected,focus=None,oracle=None):
    p=predict_row(row,[*selected,0]); gold=[t[0] for t in row['target']]; picked=list(selected)
    tp=len(set(picked)&set(gold)); fp=len(picked)-tp; fn=len(gold)-tp
    p.update(source_set_exact=Counter(picked)==Counter(gold),value_exact=p['selected']==[row['values'][j] for j in gold],tp=tp,fp=fp,fn=fn,duplicate_count=len(picked)-len(set(picked)),gold_indices=gold,turns=row['turns'])
    if focus is not None:
        p.update(focus_exact=focus==row['focus_positions'],selected_focus=focus,gold_focus=row['focus_positions'],oracle_read_hits=sum(j in t for j,t in zip(oracle,row['target'])),oracle_read_total=len(gold))
    return p

def summarize(rows):
    out=dict(total=len(rows));out.update({k:sum(r.get(k,0) for r in rows) for k in ('correct','source_set_exact','value_exact','count_correct','duplicate','duplicate_count','tp','fp','fn','focus_exact','oracle_read_hits','oracle_read_total')})
    den=2*out['tp']+out['fp']+out['fn'];out['source_f1']=2*out['tp']/den if den else None
    out['count_histogram']=dict(Counter(len(r['selected_indices']) for r in rows));out['rows']=rows
    return out
