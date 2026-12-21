import sys, pathlib, math, random
from collections import Counter
exec(open("scripts/explore_affix_slots.py").read().split("cnt=Counter(V)")[0])
V=[w for w in M.vms_words("own") if "?" not in w]
def H(c): n=sum(c.values()); return -sum(v/n*math.log2(v/n) for v in c.values())
def MI(x):
    return H(Counter(x[:-1]))+H(Counter(x[1:]))-H(Counter(zip(x[:-1],x[1:])))
rng=random.Random(0)
def top(seq,k=30):
    c=Counter(seq); keep={a for a,_ in c.most_common(k)}; return [a if a in keep else "other" for a in seq]
for name,f in [("middle",lambda d:d[1]),("prefix",lambda d:d[0]),("suffix",lambda d:d[2])]:
    x=top([f(dec(w)) for w in V]); obs=MI(x); null=[]
    for _ in range(20): y=x[:]; rng.shuffle(y); null.append(MI(y))
    print(f"adjacent-word MI, {name}: {obs-sum(null)/20:.3f} bits (bias-corrected)")
# cross: suffix n-1 -> prefix n
x=[dec(w) for w in V]; a=[d[2] for d in x[:-1]]; b=[d[0] for d in x[1:]]
mi=H(Counter(a))+H(Counter(b))-H(Counter(zip(a,b))); 
nl=[]; 
for _ in range(20): bb=b[:]; rng.shuffle(bb); nl.append(H(Counter(a))+H(Counter(bb))-H(Counter(zip(a,bb))))
print(f"suffix(n-1) -> prefix(n) MI: {mi-sum(nl)/20:.3f} bits")
# Latin letter benchmark
C=M.corpora(10**9); t=[ch for w in C["Latin (Descartes+Pliny)"][:7000] for ch in w]
x=top(t); obs=MI(x); y=x[:]; rng.shuffle(y); print(f"Latin adjacent-letter MI: {obs-MI(y):.3f} bits")
