"""Offline question-clause annotations for synthetic lessons only."""
import numpy as np
from language_data import training as previous, transform
from composition_data import bank as base_bank
from probe_bank import candidates,tokens,norm,S
from bank import W
ARMS={'B':'Kontrol · önceki soru çeşitliliği','D':'Geniş soru çeşitliliği','F':'Öğrenilebilir soru odağı','DF':'Çeşitlilik + odak'}
PATTERNS=(('ne renk','kaç lira'),('hangi renkte','kaça satılıyor'),('rengini söyle','kaç para'),('hangi renge sahip','fiyatı kaç'),('rengini öğrenebilir miyim','ne kadara satılır'),('rengi hakkında bilgi ver','bedelini söyle'))
JOINS=(' ve ','; bir de ', ' ile birlikte ', '; bunun yanında ')
def rewrite(r,styles,join):
    clauses=r['turns'][-1]['text'].rstrip('?').split(' ve ')
    out=[]
    for clause,style in zip(clauses,styles):
        o,p=clause.split(' ',1)
        assert p in ('ne renk','kaç lira')
        out.append(o+' '+PATTERNS[style][int(p=='kaç lira')])
    turns=[dict(t) for t in r['turns']]
    turns[-1]['text']=join.join(out)+'?'
    words,spans,values=candidates(turns)
    start=len(words)-len(tokens(turns[-1]['text']))
    targets=[]
    for t in r['target']:
        hit=[i for i,v in enumerate(values) if i and spans[i][1]<start and norm(v)==norm(r['values'][t[0]])]
        assert len(hit)==1
        targets.append(hit)
    return dict(r,turns=turns,words=words,spans=spans,values=values,target=targets,active_indices=[t[0] for t in targets],stale_indices=[],clauses=out)
def bank():return base_bank(extended=True)
def training(cases,arm):
    rows=[]
    for i,c in enumerate(cases):
        if 'D' not in arm:
            rr=[transform(r,style=(i//3)%3) for r in c['rows']]
            a,b=[r['turns'][-1]['text'].rstrip('?') for r in rr[:2]]
            for r,clauses in zip(rr,([a],[b],[a,b],[b,a])):r['clauses']=clauses
        else:
            a=(i//3)%len(PATTERNS); b=(i//7+1)%len(PATTERNS); join=JOINS[(i//5)%len(JOINS)]
            rr=[rewrite(r,styles,join) for r,styles in zip(c['rows'],([a],[b],[a,b],[b,a]))]
        rows.extend(rr)
    return rows
def focus_arrays(rows):
    result=np.zeros((len(rows),S,W),bool)
    for i,r in enumerate(rows):
        if 'clauses' not in r:continue
        words=r['words']; start=len(words)-len(tokens(r['turns'][-1]['text']))
        assert len(r['clauses'])==len(r['target'])
        for slot,clause in enumerate(r['clauses']):
            ts=tokens(clause)
            hits=[j for j in range(start,len(words)-len(ts)+1) if words[j:j+len(ts)]==ts]
            assert len(hits)==1,(r['id'],clause,hits)
            j=hits[0];result[i,slot,j:j+len(ts)]=True
    return result
