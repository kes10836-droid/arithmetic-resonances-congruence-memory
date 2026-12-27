#!/usr/bin/env python3
"""Additional independent log-lattice check at p=5 for the manuscript."""
import json
from pathlib import Path
from verify_XI_M import make,loggen,hall,smith

p,s,h,D=5,1,8,4
A=make(p)
L=loggen(A,p,s,h,D)
R=loggen(A.T,p,s,h,D)
depths=smith(hall(L,R,p**h,D),p,h)
assert depths==[1,1,3,5,5,6,7],depths
out={'status':'PASS','p':p,'s':s,'h_max':h,'birth_depths':depths,
     'profile':[sum(max(0,j-e) for e in depths) for j in range(1,h+1)]}
print(json.dumps(out,indent=2))
Path(__file__).with_name('article_extra_results.json').write_text(json.dumps(out,indent=2)+'\n')
