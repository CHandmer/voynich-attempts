import sys, collections, random
sys.path[:0]=['-gemini/collab/gemini','scripts','']
import info_ledger as IL
from ivtff_parser import load_comparison_corpora
N=33000
def stats(ws):
    ws=ws[:N]; out={}
    for n in (2,3,4,5):
        c=collections.Counter(tuple(ws[i:i+n]) for i in range(len(ws)-n+1))
        rep=[g for g,k in c.items() if k>=2 and len(set(g))>1]   # repeated, not just one word repeated
        out[n]=(len(rep), sum(c[g] for g in rep)/ (len(ws)-n+1))
    return out
def shuf(ws,seed=0):
    r=random.Random(seed); w=ws[:]; r.shuffle(w); return w
rows={}
v=[w for _,_,ls in IL.get('VMS') for x in ls for w in x[0]]; rows['VMS (ZL paragraphs)']=stats(v); rows['VMS words shuffled']=stats(shuf(v))
for g in ('gen:Timm','gen:Gemini'):
    rows[g]=stats([w for _,_,ls in IL.get(g) for x in ls for w in x[0]])
C=load_comparison_corpora(min_tokens=N)
for k in sorted(C):
    ws=[w.lower() for w in C[k][1]]; rows[k]=stats(ws); rows[k+' [shuffled]']=stats(shuf(ws))
for k,s in rows.items(): print(f"{k:40s} len={N}", " ".join(f"n{n}: {s[n][0]:5d} types {100*s[n][1]:5.1f}%tok" for n in (2,3,4,5)))
