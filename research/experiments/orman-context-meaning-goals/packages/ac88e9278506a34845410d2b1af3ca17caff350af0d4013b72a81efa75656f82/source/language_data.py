"""Controlled synthetic linguistic diversity. Text transformations are offline only."""
import re
from composition_data import bank as base_bank, KNOWN, NOVEL
from probe_bank import candidates,norm,tokens
LEX=(('Çanta Bardak Tabak Gömlek Mont Kutu'.split(),'mavi kırmızı siyah beyaz kahverengi gri'.split(),'18 26 39 54 75 109'.split()),('Şapka Defter Kupa Fincan Eldiven Bavul'.split(),'altın gümüş bakır mint zeytin antrasit'.split(),'23 36 59 71 87 125'.split()))
ARMS={'B':'Kontrol · mevcut ders','V':'Soru çeşitliliği','W':'Sözcük çeşitliliği','VW':'Soru + sözcük çeşitliliği'}

def transform(row,lex=None,style=0):
    mapping=dict(zip(sum(KNOWN,[]),sum(lex,[]))) if lex else {}
    def swap(text):return re.sub(r'\b\w+\b',lambda m:mapping.get(m.group(),m.group()),text)
    turns=[dict(t,text=swap(t['text'])) for t in row['turns']]
    if style:
        clauses=turns[-1]['text'].rstrip('?').split(' ve ')
        out=[]
        for clause in clauses:
            o,phrase=clause.split(' ',1); color=phrase=='ne renk';assert color or phrase=='kaç lira',clause
            if style==1: out.append(f'{o} hangi renkte' if color else f'{o} kaça satılıyor')
            elif style==2: out.append(f'{o} rengini söyle' if color else f'{o} kaç para')
            elif style==3: out.append(f'{o} rengi nedir' if color else f'{o} fiyatı nedir')
            elif style==4: out.append(f'ne renkte {o}' if color else f'ne kadar {o}')
            else:raise ValueError(style)
        turns[-1]['text']=(' ve ' if style==1 else '; bir de ' if style==2 else ', ardından ' if style==3 else ', sonra ').join(out)+'?'
    words,spans,values=candidates(turns);qstart=len(words)-len(tokens(turns[-1]['text']))
    targets=[]
    for old in row['target']:
        value=swap(row['values'][old[0]]); hit=[i for i,v in enumerate(values) if i and spans[i][1]<qstart and norm(v)==norm(value)];assert len(hit)==1,(row['id'],value,hit)
        targets.append(hit)
    return dict(row,turns=turns,words=words,spans=spans,values=values,target=targets,active_indices=[t[0] for t in targets],stale_indices=[])

def bank():
    return base_bank(extended=True)

def training(cases,arm):
    rows=[]
    for i,c in enumerate(cases):
        lex=LEX[i%3-1] if 'W' in arm and i%3 else None
        style=i%3 if 'V' in arm else 0
        # Cross lexical and syntactic variants rather than correlating them.
        if 'V' in arm:style=(i//3)%3
        rows.extend(transform(r,lex,style) for r in c['rows'])
    return rows
