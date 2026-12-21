import sys, collections, math, random
import numpy as np
sys.path[:0]=["scripts/explore","scripts/explore/rings","scripts"]
from gap_starts import parse, roles
from kober import units
P=parse()
def nxt_feats(P):
    q=collections.Counter(); o=collections.Counter()
    for p in P:
        for l in P[p]:
            for a,b in zip(l,l[1:]):
                if "|" in (a,b): continue
                f=units(b)[0]
                if a.startswith("qo"): q[f]+=1
                elif a.startswith("o"): o[f]+=1
    return q,o
q,o=nxt_feats(P); V=set(q)|set(o); nq=sum(q.values()); no=sum(o.values())
pq={v:(q[v]+.5)/(nq+.5*len(V)) for v in V}; po={v:(o[v]+.5)/(no+.5*len(V)) for v in V}
kl=sum(pq[v]*math.log2(pq[v]/po[v]) for v in V); print("next-onset KL(qo||o) bits/word: %.4f  (nq %d, no %d)"%(kl,nq,no))
# power: with n words of which k are q-drops, expected LLR sum and its sd under H0
def llr(v): return math.log2(pq[v]/po[v])
m_q=sum(pq[v]*llr(v) for v in V); m_o=sum(po[v]*llr(v) for v in V); sd=math.sqrt(sum(po[v]*(llr(v)-m_o)**2 for v in V))
for n,k in ((138,34),(138,57)):
    shift=k*(m_q-m_o); print("n=%d o-words, %d q-drops: expected z = %.2f"%(n,k,shift/(sd*math.sqrt(n))))
