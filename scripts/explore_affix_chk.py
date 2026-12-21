import math, random, numpy as np
from collections import Counter, defaultdict
exec(open("scripts/explore_affix_slots.py").read().split("cnt=Counter(V)")[0])
V=[w for w in M.vms_words("own") if "?" not in w]; D=[dec(w) for w in V]; rng=random.Random(0)
def H(c): n=sum(c.values()); return -sum(v/n*math.log2(v/n) for v in c.values())
def cmi(x,y,z):  # I(x;y|z)
    return H(Counter(zip(x,z)))+H(Counter(zip(y,z)))-H(Counter(zip(x,y,z)))-H(Counter(z))
cm=Counter(d[1] for d in D); keep={m for m,_ in cm.most_common(30)}
mid=[d[1] if d[1] in keep else "o_" for d in D[1:]]; z=[(d[0],d[2]) for d in D[1:]]; prev=[d[2] for d in D[:-1]]
def strat_shuffle(y,z):
    g=defaultdict(list)
    for i,k in enumerate(z): g[k].append(i)
    y2=y[:]
    for idx in g.values():
        vals=[y[i] for i in idx]; rng.shuffle(vals)
        for i,v in zip(idx,vals): y2[i]=v
    return y2
obs=cmi(mid,prev,z); null=[cmi(mid,strat_shuffle(prev,z),z) for _ in range(200)]
print(f"Check A: I(middle_n ; ending_(n-1) | own affixes) = {obs:.4f} bits; null {np.mean(null):.4f} ± {np.std(null):.4f}; excess {obs-np.mean(null):.4f}; p = {(1+sum(n>=obs for n in null))/201:.3f}")
# reference: I(middle; own affixes)
print(f"   for scale: I(middle_n ; own affixes) = {H(Counter(mid))+H(Counter(z))-H(Counter(zip(mid,z))):.3f} bits")
# Check B: order of 2-glyph middles vs affix class
rows=[]
for d in D:
    u=units(d[1]) if d[1]!="-" else ()
    if len(u)==2 and u[0]!=u[1]: rows.append((frozenset(u), u==tuple(sorted(u)), (d[0],d[2])))
pc=Counter(r[0] for r in rows); ok=[p for p in pc if 20<=sum(1 for r in rows if r[0]==p and r[1])<=pc[p]-20]
R=[r for r in rows if r[0] in ok]; 
pair=[r[0] for r in R]; order=[r[1] for r in R]; aff=[r[2] for r in R]
obs=cmi(order,aff,pair); null=[cmi(strat_shuffle(order,pair),aff,pair) for _ in range(500)]
print(f"Check B: {len(R)} tokens over {len(ok)} reversible pairs ({['/'.join(sorted(p)) for p in ok]}); I(order ; affixes | pair) = {obs:.3f} vs null {np.mean(null):.3f} ± {np.std(null):.3f}; p = {(1+sum(n>=obs for n in null))/501:.3f}")
for p in ok:
    c=Counter((r[2][0],r[1]) for r in R if r[0]==p); a,b=sorted(p)
    print("  ",a+b,"vs",b+a, "by beginning:", {k: f"{c[(k,True)]}:{c[(k,False)]}" for k in sorted({x[0] for x in c}) if c[(k,True)]+c[(k,False)]>=10})
