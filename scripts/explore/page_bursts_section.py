import sys, json, collections
sys.path[:0]=['-gemini/collab/gemini','scripts','']
exec(open(sys.argv[1]).read().split("V=pages_of")[0])
P=json.load(open('site/data/pages.json')); sec={f:p.get('section') for p in P for f in p['folios']}
raw=IL.get("VMS all strata")
V=[(p, f"{s.split('|')[0]}|{sec.get(p,'?')}", [w for x in ls for w in x[0]]) for p,s,ls in raw]
sig=report("VMS, rate within Currier language x section", V)
for pv,p,w,k,e in sig[:40]: print(f"  {p:8s} {sec.get(p,''):14s} {w:10s} {k:3d} vs {e:5.1f}  p={pv:.1e}")
cells,m,_=screen(V); print("tests",m)
for c in cells:
    if c[1]=="f93r" and c[2] in ("s","sal","ol","chol","shol","dol","cthol"): print("f93r", c)
# Takahashi check for f93r single s
import re
it=[l for l in open('data/raw/IT2a-n.txt',encoding='latin-1') if l.startswith('<f93r.')]
print("Takahashi f93r standalone s:", sum(len(re.findall(r'(?<![a-z])s(?![a-z])', re.sub(r'<[^>]*>','',l.split('>',1)[1]).replace(',','.'))) for l in it))
