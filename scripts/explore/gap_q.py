# DESCRIPTIVE (2026-12-14, post hoc): q- onsets after drawing gaps (NOTES). Run from the repo root.
import sys, collections
import numpy as np
sys.path[:0]=["scripts/explore","scripts/explore/rings","scripts"]
from gap_starts import parse, roles
from kober import units
P=parse(); gp=[p for p in P if any("|" in l for l in P[p])]
# relative position (word index among real words / (n-1)) for interior words on gap pages, q share by tercile; and G words' relative position
I=collections.defaultdict(list); Gpos=[]; Gq=[]; prevq=collections.Counter(); prevall=collections.Counter()
for p in gp:
    for l in P[p]:
        real=[w for w in l if w!="|"]; n=len(real); j=-1
        for i,w in enumerate(l):
            if w=="|": continue
            j+=1; rel=j/(n-1)
            if l[i-1:i]==["|"]: Gpos.append(rel); Gq.append(w.startswith("q"))
            elif 0<j<n-1 and (i+1>=len(l) or l[i+1]!="|"): I[min(int(rel*5),4)].append(w.startswith("q"))
print("interior q share by fifth of line:",[round(np.mean(I[k]),3) for k in range(5)],[len(I[k]) for k in range(5)])
print("gap-start mean rel position %.2f; q share %.3f"%(np.mean(Gpos),np.mean(Gq)))
g=np.array(Gpos); q=np.array(Gq)
print("expected q for G words at their positions:",round(np.mean([np.mean(I[min(int(r*5),4)]) for r in g]),3))
# what precedes q words in interior: previous word's last unit
for p in gp:
    for l in P[p]:
        for a,b in zip(l,l[1:]):
            if "|" in (a,b): continue
            prevall[units(a)[-1]]+=1; prevq[units(a)[-1]]+=b.startswith("q")
print("P(next is q | prev last unit):",{k:round(prevq[k]/prevall[k],3) for k,_ in prevall.most_common(8)})
gp_prev=collections.Counter()
for p in gp:
    for l in P[p]:
        for i,w in enumerate(l):
            if w=="|" and i>0 and i+1<len(l): gp_prev[units(l[i-1])[-1]]+=1
print("last unit of word before gap:",gp_prev.most_common(6))
print("--- onset shares (S line-start / G gap-start / I interior), gap pages")
R=collections.defaultdict(list)
for p in gp:
    for l in P[p]:
        for r,w,_ in roles(l): R[r].append(w)
for pre in ("qok","qot","qo","ok","ot","o","ch","sh","y","d","s"):
    print(" %-4s"%pre, *["%.3f"%np.mean([w.startswith(pre) for w in R[r]]) for r in ("S","G","I")])
print("q-less twin check: share of G 'o..' words whose 'q'+word is attested:", end=" ")
from collections import Counter
C=Counter(w for p in P for l in P[p] for w in l if w!="|")
for r in ("S","G","I"):
    ows=[w for w in R[r] if w.startswith("o")]; print(r, round(np.mean([C["q"+w]>=3 for w in ows]),3), len(ows), end="; ")
print()
