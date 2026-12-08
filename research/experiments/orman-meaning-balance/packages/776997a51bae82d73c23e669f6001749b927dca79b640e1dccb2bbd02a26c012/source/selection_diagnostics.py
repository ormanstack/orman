"""Evaluation-only interventions. Never used by the objective or decoder."""
import numpy as np
from probe_bank import evaluate,tokens

def inspect_prediction(row,logits):
    valid=len(row['spans']); n=len(row['target']); scores=logits[:,:valid]
    ids=scores.argmax(-1).tolist(); result=evaluate(row,ids)
    picked=ids[:ids.index(0)] if 0 in ids else ids
    # Gold length is an oracle diagnostic only; force non-STOP for n slots.
    oracle=(scores[:n,1:].argmax(-1)+1).tolist()
    top=[np.argsort(-scores[i,1:],kind='stable')[:5]+1 for i in range(n)]
    qstart=len(row['words'])-len(tokens(row['turns'][-1]['text']))
    result.update(count_correct=len(picked)==n, duplicate_span=len(set(picked))<len(picked),
                  duplicate_text=len(set(result['selected']))<len(result['selected']),
                  question_span=any(row['spans'][i][0]>=qstart for i in picked),
                  oracle_count_correct=all(i in t for i,t in zip(oracle,row['target'])),
                  oracle_count_selected=[row['values'][i] for i in oracle],
                  gold_top5_slots=sum(any(int(i) in t for i in ids5) for t,ids5 in zip(row['target'],top)),
                  selected_indices=picked)
    return result

def diagnostics(rows):
    return dict(total=len(rows),count_correct=sum(r['count_correct'] for r in rows),
                duplicate_span=sum(r['duplicate_span'] for r in rows),duplicate_text=sum(r['duplicate_text'] for r in rows),
                question_span=sum(r['question_span'] for r in rows),oracle_count_correct=sum(r['oracle_count_correct'] for r in rows),
                gold_top5_slots=sum(r['gold_top5_slots'] for r in rows),required_slots=sum(r['required'] for r in rows))
