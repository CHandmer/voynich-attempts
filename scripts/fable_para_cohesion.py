import re,sys,random,collections
random.seed(1); NOLAST=int(sys.argv[2])
path=sys.argv[1]
pages={}  # page -> list of (para_id, is_first, is_last, words)
meta={}
pid=0; cur=None
for ln in open(path,encoding='latin-1'):
    ln=ln.rstrip('\n')
    m=re.match(r'<(f\w+)>\s+<!(.*)>',ln)
    if m:
        cur=m.group(1); meta[cur]=dict(x.split('=') for x in m.group(2).split() if '=' in x); continue
    m=re.match(r'<(f\w+)\.(\d+\w*),([@+*=&~/!]?)(\w)(\w*)>\s+(.*)',ln)
    if not m: continue
    pg,_,_,typ,_,txt=m.groups()
    if typ!='P': continue
    first='<%>' in txt; last='<$>' in txt
    if first: pid+=1
    txt=re.sub(r'<!.*?>','',txt); txt=re.sub(r'<[^>]*>','.',txt)
    txt=re.sub(r'\[([^:\]]*):[^\]]*\]',r'\1',txt); txt=re.sub(r'@\d+;?','?',txt)
    txt=txt.replace('{','').replace('}','').replace("'",'')
    ws=[w for w in re.split(r'[.,\s]+',txt) if w]
    pages.setdefault(pg,[]).append((pid,first,last,ws))
freq=collections.Counter(w for p in pages.values() for l in p for w in l[3])
def ed1(a,b):
    if a==b: return False
    la,lb=len(a),len(b)
    if abs(la-lb)>1: return False
    if la==lb: return sum(x!=y for x,y in zip(a,b))==1
    if la>lb: a,b=b,a
    return any(a==b[:i]+b[i+1:] for i in range(len(b)))
def run(sel,maxf,label):
    # per page, per d: sums for same/diff
    rec=[]
    for pg,L in pages.items():
        if not sel(meta[pg]): continue
        ls=[(i,p,[w for w in ws[1:-1] if '?' not in w and freq[w]<=maxf]) for i,(p,f,l,ws) in enumerate(L) if not f and not (NOLAST and l)]
        for x in range(len(ls)):
            for y in range(x+1,len(ls)):
                i,p,a=ls[x]; j,q,b=ls[y]; d=j-i
                if d>5: break
                if not a or not b: continue
                ex=sum(u==v for u in a for v in b); nr=sum(ed1(u,v) for u in a for v in b)
                rec.append((pg,d,p==q,ex,nr,len(a)*len(b)))
    def stat(R):
        out={}
        for k,idx in (('exact',3),('near',4)):
            num=0;wt=0
            for d in range(1,6):
                s=[r for r in R if r[1]==d and r[2]]; o=[r for r in R if r[1]==d and not r[2]]
                if not s or not o: continue
                rs=sum(r[idx] for r in s)/sum(r[5] for r in s); ro=sum(r[idx] for r in o)/sum(r[5] for r in o)
                w=min(len(s),len(o)); num+=w*(rs/ro if ro>0 else 1); wt+=w
            out[k]=num/wt if wt else float('nan')
        return out
    obs=stat(rec)
    bypg=collections.defaultdict(list)
    for r in rec: bypg[r[0]].append(r)
    pgs=list(bypg); bs={'exact':[],'near':[]}
    for _ in range(400):
        R=[r for pg in random.choices(pgs,k=len(pgs)) for r in bypg[pg]]
        s=stat(R)
        for k in s: bs[k].append(s[k])
    print(label,'maxfreq',maxf,'pages',len(pgs),'pairs same/diff',sum(r[2] for r in rec),sum(not r[2] for r in rec))
    for d in range(1,6):
        s=[r for r in rec if r[1]==d and r[2]]; o=[r for r in rec if r[1]==d and not r[2]]
        if s and o: print('  d',d,'n',len(s),len(o),'exact same %.5f diff %.5f | near same %.5f diff %.5f'%(sum(r[3] for r in s)/sum(r[5] for r in s),sum(r[3] for r in o)/sum(r[5] for r in o),sum(r[4] for r in s)/sum(r[5] for r in s),sum(r[4] for r in o)/sum(r[5] for r in o)))
    for k in obs:
        b=sorted(bs[k]); print('  ratio same/diff (d-stratified)',k,'%.3f'%obs[k],'95%% CI %.3f-%.3f'%(b[10],b[389]))
for maxf in (10**9,30):
    run(lambda m:True,maxf,'ALL')
    run(lambda m:m.get('$Q')=='T',maxf,'Q20 stars')
    run(lambda m:m.get('$L')=='B' and m.get('$Q')!='T',maxf,'B non-Q20')
    run(lambda m:m.get('$L')=='A',maxf,'A')
print('--- page x distance stratified (Mantel-Haenszel-style): sum over strata of same-count vs expected under pooled rate')
def mh(sel,maxf,label,idx):
    strata=collections.defaultdict(lambda:[0,0,0,0])
    for pg,L in pages.items():
        if not sel(meta[pg]): continue
        ls=[(i,p,[w for w in ws[1:-1] if '?' not in w and freq[w]<=maxf]) for i,(p,f,l,ws) in enumerate(L) if not f and not (NOLAST and l)]
        for x in range(len(ls)):
            for y in range(x+1,len(ls)):
                i,p,a=ls[x]; j,q,b=ls[y]; d=j-i
                if d>5: break
                if not a or not b: continue
                v=sum(u==v2 for u in a for v2 in b) if idx==3 else sum(ed1(u,v2) for u in a for v2 in b)
                s=strata[(pg,d)]
                if p==q: s[0]+=v; s[1]+=len(a)*len(b)
                else: s[2]+=v; s[3]+=len(a)*len(b)
    def est(keys):
        O=E=0
        for k in keys:
            a,na,b,nb=strata[k]
            if na and nb: O+=a; E+=(a+b)*na/(na+nb)
        return O/E if E else float('nan'),O,E
    keys=list(strata); pg=sorted({k[0] for k in keys}); r,O,E=est(keys)
    bs=[]
    for _ in range(1000):
        ks=[k for p in random.choices(pg,k=len(pg)) for k in keys if k[0]==p]
        bs.append(est(ks)[0])
    bs.sort(); print(label,'maxf',maxf,'exact' if idx==3 else 'near','O/E %.3f (O=%d,E=%.1f) CI %.3f-%.3f'%(r,O,E,bs[25],bs[974]))
for lab,sel in (('A',lambda m:m.get('$L')=='A'),('B',lambda m:m.get('$L')=='B'),('Q20',lambda m:m.get('$Q')=='T')):
    for idx in (3,4): mh(sel,10**9,lab,idx)
