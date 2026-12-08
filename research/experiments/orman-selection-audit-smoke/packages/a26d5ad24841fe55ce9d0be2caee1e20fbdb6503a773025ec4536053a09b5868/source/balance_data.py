"""Balanced exposure and offline slot-focus supervision. No clause labels at inference."""
import random
from unity_data import bank as prior_bank, training as prior_training, triple_training as prior_triple, schedule
from syntax_focus_data import focus_arrays
from composition_data import context,make_row,KNOWN,NOVEL
from synthesis_data import mapping_key,rebuild
ARMS={'W':'İkili · kontrol','WF':'İkili · odak','Q':'%25 üçlü · kontrol','QF':'%25 üçlü · odak','H':'%50 üçlü · kontrol','HF':'%50 üçlü · odak'}
RATIO={'W':0,'WF':0,'Q':1,'QF':1,'H':2,'HF':2}
def is_triple(arm,j):
    return (j%4 in (1,3)) if RATIO[arm]==2 else (j%4==1) if RATIO[arm]==1 else False

def annotate(rows,triple=False):
    out=[]
    for i in range(0,len(rows),4):
        rr=rows[i:i+4]; a,b=[r['turns'][-1]['text'].rstrip('?') for r in rr[:2]]
        if triple:
            c=rr[2]['turns'][-1]['text'].rstrip('?');cs=([a],[b],[c],[a,b,c])
        else:cs=([a],[b],[a,b],[b,a])
        out.extend(dict(r,clauses=list(cl)) for r,cl in zip(rr,cs))
    return out

def training(cases,arm):return annotate(prior_training(cases,'W'))
def triple_training(cases,arm):return annotate(prior_triple(cases,'WT'),True)
HELD=(('için belirtilen renk hangisi','için belirtilen fiyat hangisi'),('hangi renkte olduğu yazıyor','kaç liradan satılıyor'),('renk bilgisini aktarır mısın','ücret bilgisini aktarır mısın'))
# Offline only; each requested entity is explicit. No gold metadata enters model inputs.
def wording(row,qs,styles,join):
    text=join.join(o+' '+HELD[s][int(k=='price')] for (o,k),s in zip(qs,styles))+'?'
    return rebuild(row,text)

def bank():
    data=prior_bank();seen={mapping_key(c['rows'][0]['turns'][0]['text']) for cs in data.values() for c in cs};rng=random.Random(2026120539)
    for group,lex in [('synthesis_balance_fresh',KNOWN),('synthesis_balance_fresh_words',NOVEL)]:
        cases=[]
        for i in range(48):
            while True:
                _,props,facts=context(rng,lex);key=tuple(sorted(props.items()))
                if key not in seen:seen.add(key);break
            a,b,c=rng.sample(list(props),3);cid=f'{group}-{i:03}';styles=tuple((i+j)%len(HELD) for j in range(3));join=(' ve ', '; ayrıca ', ', bunun yanında ')[i%3]
            qs=([a],[b],[a,b],[b,a],[a,b,c],[c,b,a]);forms=([styles[0]],[styles[1]],styles[:2],styles[:2][::-1],styles,styles[::-1]);kinds=('one1','one2','both12','both21','triple123','triple321')
            rows=[wording(make_row(cid,group,k,facts,q,props,False),q,s,join) for k,q,s in zip(kinds,qs,forms)]
            cases.append(dict(id=cid,family='fresh',rows=rows[:4],triples=rows[4:]))
        data[group]=cases
    return data
