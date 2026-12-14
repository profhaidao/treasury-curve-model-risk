import sys, pandas as pd, numpy as np
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
rows=[]
for f in sorted(a.rglob('*.csv')):
    rel=f.relative_to(a); g=b/rel
    if rel.parts[0]=='00_data': continue
    if not g.exists(): rows.append((str(rel),'MISSING','','')); continue
    x=pd.read_csv(f,encoding='utf-8-sig'); y=pd.read_csv(g,encoding='utf-8-sig')
    if x.shape!=y.shape: rows.append((str(rel),'SHAPE',x.shape,y.shape)); continue
    num=x.select_dtypes('number').columns
    d=(x[num]-y[num]).abs().max().max() if len(num) else 0
    rel_d=((x[num]-y[num]).abs()/(x[num].abs()+1e-12)).max().max() if len(num) else 0
    nonnum=[c for c in x.columns if c not in num]
    txt=all((x[c].fillna('')==y[c].fillna('')).all() for c in nonnum)
    rows.append((str(rel),x.shape[0],f'{d:.2e}',txt))
for r in rows: print(*r, sep=' | ')
