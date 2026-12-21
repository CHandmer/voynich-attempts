"""Exploratory (Casey 2026-11-24): does each page look like it has its own key? Under a per-page key a page's commonest words stay
just as common (rank structure persists) but are different words from other pages' commonest words.
C = share of a page's tokens in its own top-K words; T = share of its tokens in the top-K words of all OTHER pages (same stratum).
Identity persistence P = T / C: ~1 if the same words are common everywhere, ~0 under a fresh key per page.
Controls: Latin herbal / Maerlant with (a) a random word bijection per page, (b) a random letter permutation per page, (c) a key
that renews only a fraction f of word types per page. python -I."""
import sys, collections, random, string
sys.path[:0]=['-gemini/collab/gemini','scripts','']
import info_ledger as IL
import numpy as np
K=10; MINPAGE=60; PL=170
def stat(pages):
    pages=[(st,ws) for st,ws in pages if len(ws)>=MINPAGE]; tot=collections.defaultdict(collections.Counter)
    for st,ws in pages: tot[st].update(ws)
    C=[];T=[]
    for st,ws in pages:
        c=collections.Counter(ws); n=len(ws); own=[w for w,_ in c.most_common(K)]
        rest=tot[st]-c; other=set(w for w,_ in rest.most_common(K))
        C.append(sum(c[w] for w in own)/n); T.append(sum(v for w,v in c.items() if w in other)/n)
    C=np.mean(C);T=np.mean(T); return dict(C=C,T=T,P=T/C,n=len(pages))
def repage(name):
    allw=[w for _,_,ls in IL.get(name) for x in ls for w in x[0]]; return [allw[i:i+PL] for i in range(0,len(allw),PL)]
def word_key(pages, f, seed):
    r=random.Random(seed); out=[]
    for ws in pages:
        types=sorted(set(ws)); ch=[t for t in types if r.random()<f]; perm=ch[:]; r.shuffle(perm)
        # renamed types get fresh cipher names (never seen elsewhere), so identity breaks for them
        m={t:f"{t}#{seed}_{len(out)}_{i}" for i,t in enumerate(ch)}
        out.append([m.get(w,w) for w in ws])
    return out
def letter_key(pages, seed):
    r=random.Random(seed); out=[]; L=sorted(set("".join(w for ws in pages for w in ws)))
    for ws in pages:
        p=L[:]; r.shuffle(p); m=dict(zip(L,p)); out.append(["".join(m[c] for c in w) for w in ws])
    return out
rows=[]
V=IL.get("VMS all strata")
vp=[(s.split("|")[0],[w for x in ls for w in x[0]]) for p,s,ls in V]
rows.append(("VMS (pages, within Currier dialect)", stat(vp)))
rows.append(("VMS ignoring dialect", stat([("x",ws) for _,ws in vp])))
for g in ("gen:Timm","gen:Gemini"): rows.append((g, stat([("x",ws) for ws in repage(g)])))
for ref in ("wrap:med:lat_med_herbal","verse:Maerlant"):
    pg=repage(ref); rows.append((ref+" plain", stat([("x",ws) for ws in pg])))
    for f in (0.1,0.25,0.5,1.0): rows.append((f"{ref} per-page word key, {int(f*100)}% of types renewed", stat([("x",ws) for ws in word_key(pg,f,1)])))
    rows.append((ref+" per-page letter key", stat([("x",ws) for ws in letter_key(pg,1)])))
for k,s in rows: print(f"{k:62s} pages {s['n']:3d}  own top-{K} {s['C']:.3f}  others' top-{K} {s['T']:.3f}  persistence {s['P']:.2f}")
