"""Exploratory: page x word bursts. For words with >= 30 tokens overall, P(count on page >= k) under a binomial with the page's
length and the word's rate in the same Currier language (VMS) / whole text (references). Null: tokens shuffled across pages within language."""
import sys, collections, random, math
sys.path[:0]=['-gemini/collab/gemini','scripts','']
import info_ledger as IL
from scipy.stats import binom
MINTOK=30; MINPAGE=60
def pages_of(name):
    pg = IL.get(name)
    return [(p, s.split("|")[0], [w for x in ls for w in x[0]]) for p, s, ls in pg]
def screen(pages):
    pages=[p for p in pages if len(p[2])>=MINPAGE]
    byL=collections.defaultdict(collections.Counter); nL=collections.Counter()
    for p,l,ws in pages: byL[l].update(ws); nL[l]+=len(ws)
    cells=[]
    for p,l,ws in pages:
        c=collections.Counter(ws); n=len(ws)
        for w,k in c.items():
            if byL[l][w] < MINTOK or k < 3: continue
            r=byL[l][w]/nL[l]; pv=binom.sf(k-1,n,r)
            cells.append((pv,p,w,k,n*r))
    m=sum(1 for p,l,ws in pages for w in set(ws) if byL[l][w]>=MINTOK)  # tests
    return sorted(cells), m, len(pages)
def shuffled(pages, seed):
    r=random.Random(seed); out=[]
    by=collections.defaultdict(list)
    for p,l,ws in pages: by[l]+=ws
    for v in by.values(): r.shuffle(v)
    for p,l,ws in pages: out.append((p,l,[by[l].pop() for _ in ws]))
    return out
def report(name, pages):
    cells,m,np_=screen(pages); thr=0.01/m
    sig=[c for c in cells if c[0]<thr]
    nulls=[sum(1 for c in screen(shuffled(pages,s))[0] if c[0]<thr) for s in range(5)]
    print(f"\n{name}: pages {np_}, tests {m}, Bonferroni 1% hits {len(sig)}; shuffled-null hits {nulls}; pages with a hit {len(set(c[1] for c in sig))}")
    return sig
V=pages_of("VMS all strata")
sig=report("VMS (all strata, ZL)", V)
for pv,p,w,k,e in sig[:45]: print(f"  {p:8s} {w:12s} {k:3d} on page vs {e:5.1f} expected  p={pv:.1e}")
sp=collections.Counter(c[1] for c in sig); print("pages with most bursts:", sp.most_common(15))
for ref in ("wrap:med:lat_med_herbal","verse:Maerlant","gen:Timm","gen:Gemini"):
    pg=[(p,"x",ws) for p,_,ws in pages_of(ref)]
    # re-page references to VMS-like page length (~170 words)
    allw=[w for _,_,ws in pg for w in ws]; pg=[(f"p{i}","x",allw[i:i+170]) for i in range(0,len(allw),170)]
    s2=report(ref, pg)
    for pv,p,w,k,e in s2[:6]: print(f"  {p:8s} {w:12s} {k:3d} vs {e:5.1f}  p={pv:.1e}")
# f93r detail
d=dict((p,ws) for p,l,ws in V)
c=collections.Counter(d["f93r"]); tot=collections.Counter(w for _,_,ws in V for w in ws)
print("\nf93r tokens",len(d["f93r"]),"; 's' alone:",c["s"],"of",tot["s"],"in whole MS; s-initial words",sum(v for w,v in c.items() if w.startswith("s")),
      "share",round(sum(v for w,v in c.items() if w.startswith("s"))/len(d["f93r"]),3),"vs MS",round(sum(v for w,v in tot.items() if w.startswith("s"))/sum(tot.values()),3))
