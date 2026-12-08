"""Supervision for stage 2 only. Never passed to model inference."""
import numpy as np
from atom_bank import encode,norm,tokenize

def encode_aligned(rows):
    arrays,words=encode(rows);x,q,m,y=arrays;anchors=m.copy()
    for i,r in enumerate(rows):
        if r['stage']==2:
            target=norm(tokenize(r['question'])[0])
            anchors[i]=[bool(m[i,j] and j<len(words[i]) and norm(words[i][j])==target) for j in range(m.shape[1])]
            assert anchors[i].sum()==1,r
    return (*arrays,anchors),words

def exact_diagnostic(row):
    # Hand-coded stage-2 template ceiling, not a trainable system or prediction input.
    if row['stage']!=2:return None
    target=norm(tokenize(row['question'])[0]);matches=[]
    for clause in row['clauses']:
        w=tokenize(clause)
        if len(w)>1 and norm(w[0])==target:matches.append(w[1])
    return len(matches)==1 and norm(matches[0])==norm(row['answer'])
