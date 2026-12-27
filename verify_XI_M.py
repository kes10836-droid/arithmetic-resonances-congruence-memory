#!/usr/bin/env python3
"""XI-M: finite Lie lattice certificates; exact arithmetic, no group enumeration.
Requires numpy. All integer products checked for int64 bounds or computed exactly.
"""
from functools import lru_cache
from pathlib import Path
import itertools, math, json
import numpy as np

def make(p):
    b=p+1
    S=np.array([[p*((y+x)%p)+((y+2*x)%p)+1 for x in range(p)] for y in range(p)],dtype=np.int64)
    r=np.array([(-u)%p for u in range(p)]+[p]); c=np.arange(b)
    return 1+(np.repeat(np.repeat(S-1,b,0),b,1)+np.tile(r,p)[:,None]+np.tile(c,p)[None,:])%(p*p)

def k(p,d): return d-1-d//(p-1)

def mm(X,Y,mod):
    """For reduced nonnegative int64 residues; exact product."""
    assert mod<2**61
    if not np.any(X) or not np.any(Y): return np.zeros_like(X)
    lim=math.isqrt((2**63-1)//(2*len(X)))
    if mod<=lim: return X@Y%mod
    # Split coefficients so all dot products fit signed int64. Scaling is exact Python int.
    base=lim; xx=[]; yy=[]
    while np.any(X): xx.append(X%base); X=X//base
    while np.any(Y): yy.append(Y%base); Y=Y//base
    Z=np.zeros_like(xx[0],dtype=object)
    for i,x in enumerate(xx):
        for j,y in enumerate(yy):
            Z=(Z+(x@y).astype(object)*pow(base,i+j,mod))%mod
    return Z.astype(np.int64)

@lru_cache(None)
def lyndons(d):
    return tuple(''.join(w) for w in itertools.product('AB',repeat=d)
                 if all(w<w[i:]+w[:i] for i in range(1,d)))

def hall(X,Y,mod,dmax):
    # The standard Lyndon bracketing uses the longest proper Lyndon suffix.
    @lru_cache(None)
    def rec(w):
        if len(w)==1: return X if w=='A' else Y
        j=next(i for i in range(1,len(w)) if w[i:] in lyndons(len(w)-i))
        a,b=rec(w[:j]),rec(w[j:])
        return (mm(a,b,mod)-mm(b,a,mod))%mod
    return [(d,w,rec(w)) for d in range(1,dmax+1) for w in lyndons(d)]

def norm_hall(p,dmax):
    A=make(p); mod=p**(k(p,dmax)+2)
    out=[]
    for d,w,X in hall(A,A.T,mod,dmax):
        assert np.all(X%p**k(p,d)==0)
        out.append((d,w,(X//p**k(p,d)%p**2).ravel()))
    return out

def eliminate(X,base,mod):
    X=X.copy()
    for v,i,_ in base: X=(X-X[i]*v)%mod
    return X

def extend(X,name,base,p,mod):
    X=eliminate(X,base,mod)
    ids=np.flatnonzero(X%p)
    if len(ids):
        i=int(ids[0]); base.append((X*pow(int(X[i]),-1,mod)%mod,i,name))
        return None
    return X

def rank_base(rows,p):
    base=[]
    for X,name in rows: extend(X%p,name,base,p,p)
    return base

def certificate(p):
    dmax=6 if p==7 else 5
    data=norm_hall(p,dmax); b=[]; p2=p*p
    for d,w,X in data:
        if d<=4: assert extend(X,w,b,p,p2) is None
    assert len(b)==8
    # Preserve exact two-digit lifts of lower-degree directions. A rejected column
    # is expressed in previously accepted pivots modulo p, then residual divided by p.
    residual=[]
    for d,w,X in data:
        if d==5:
            R=extend(X,w,b,p,p2)
            if R is not None:
                assert np.all(R%p==0)
                residual.append((R//p,w+'/p'))
    r5=len(b)-8
    b1=rank_base([(X,name) for X,_,name in b],p)
    assert len(b1)==len(b)
    for X,w in residual: extend(X%p,w,b1,p,p)
    delta5=len(b1)-len(b)
    result={'p':p,'degree5_immediate':r5,'degree5_delayed':delta5,
            'basis_pivots_degree5':[(name,int(i)) for _,i,name in b1]}
    if p==7:
        assert (r5,delta5)==(5,1)
        columns=[(X,w) for d,w,X in data if d==6]
        J,w0=columns[0]
        assert np.all(J%p==J[0]%p) and J[0]%p!=0
        assert extend(J%p,w0,b1,p,p) is None
        residual6=[]
        for X,w in columns[1:]:
            c=int(X[0]%p)*pow(int(J[0]%p),-1,p)%p
            R=(X-c*J)%p2
            assert np.all(R%p==0)
            residual6.append((R//p,w+'/p'))
        for X,w in residual6: extend(X%p,w,b1,p,p)
        assert len(b1)==17
        result.update({'degree6_immediate':1,'degree6_delayed':2,
                       'basis_pivots_degree6':[(name,int(i)) for _,i,name in b1]})
    return result

def loggen(A,p,s,h,dmax):
    mod=p**h; X=A*p**s%mod; P=X.copy(); L=np.zeros_like(X)
    for d in range(1,dmax+1):
        L=(L+P.astype(object)*(((-1)**(d+1)*pow(d,-1,mod))%mod))%mod
        L=L.astype(np.int64); P=mm(P,X,mod)
    assert not np.any(P), ('truncation',p,s,h)
    return L

def val(X,p,h):
    if not np.any(X): return h
    d=0
    while np.all(X%p==0): X=X//p;d+=1
    return d

def smith(cols,p,h):
    mod=p**h; cols=[(v.ravel().astype(object),w) for _,w,v in cols]; piv=[]
    while cols:
        vals=[val(v,p,h) for v,w in cols]; d=min(vals)
        if d==h: break
        i=vals.index(d); Y,w=cols.pop(i)
        r=next(j for j,x in enumerate(Y) if int(x//p**d)%p)
        Y=Y*pow(int(Y[r]//p**d),-1,p**(h-d))%mod
        assert Y[r]==p**d
        piv.append(d)
        cols=[((X-(X[r]//p**d)*Y)%mod,z) if X[r]!=0 else (X,z) for X,z in cols]
    return piv

def formal_depths(p,s,r5=0,d5=0):
    b=[s,s,2*s+1,3*s+2,3*s+2]+[4*s+3]*3
    if p==7:
        b += [5*s+4]*5+[5*s+5]+[6*s+4]+[6*s+5]*2
    else:
        b += [5*s+4]*r5+[5*s+5]*d5
    return sorted(b)

def direct(p,s,h,r5=0,d5=0):
    A=make(p); dmax=6 if p==7 else 5; mod=p**h
    assert h<= (dmax+1)*s+k(p,dmax+1) and dmax<p
    L=loggen(A,p,s,h,dmax); R=loggen(A.T,p,s,h,dmax)
    cols=hall(L,R,mod,dmax); ds=smith(cols,p,h)
    expected=[d for d in formal_depths(p,s,r5,d5) if d<h]
    assert ds==expected,(p,s,ds,expected)
    return {'p':p,'s':s,'h_max':h,'hall_columns':len(cols),'birth_depths':ds,
            'log_p_group_size':sum(h-d for d in ds),
            'profile':[sum(max(j-d,0) for d in ds) for j in range(1,h+1)]}

def repeated_resonance_check(p,s,q):
    # Leading cancellation uses the additive commutator valuation and the
    # proven group leading-term transfer from XI-L. Direct matrix verification.
    n=p-1;m=q*n;d=k(p,m);d1=k(p,n);mod=p**(d+1);A=make(p)
    C=A.T.copy()%mod; first=None
    for j in range(2,m+1):
        C=(mm(A,C,mod)-mm(C,A,mod))%mod
        if j==n: first=C.copy()
    assert np.all(C%p**d==0) and np.all(first%p**d1==0)
    Z=C//p**d%p; W=first//p**d1%p
    assert np.all(Z==Z[0,0]) and np.all(W==W[0,0]) and Z[0,0] and W[0,0]
    coef=int(Z[0,0])*pow(int(W[0,0]),-1,p)%p
    assert np.all((Z-coef*W)%p==0)
    return {'p':p,'s':s,'q':q,'first_depth':n*s+d1,'repeat_depth':m*s+d,'repeat_coefficient':coef}

if __name__=='__main__':
    certs=[certificate(p) for p in [7,11,13,17,19]]
    assert [(r['degree5_immediate'],r['degree5_delayed']) for r in certs]==[(5,1),(6,0),(5,1),(6,0),(5,1)]
    tests=[direct(7,1,12),direct(7,2,18)]
    for r in certs[1:]:
        p=r['p']
        tests.append(direct(p,1,11,r['degree5_immediate'],r['degree5_delayed']))
    repeats=[repeated_resonance_check(p,1,q) for p,q in [(5,2),(5,3),(7,2)]]
    result={'status':'PASS','two_jet_certificates':certs,'direct_log_lattice_checks':tests,
            'repeated_resonance_leading_checks':repeats}
    Path(__file__).with_name('XI_M_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','certs':[(r['p'],r['degree5_immediate'],r['degree5_delayed']) for r in certs],
      'direct':[(r['p'],r['s'],r['log_p_group_size'],r['birth_depths']) for r in tests],'repeat':repeats},indent=2))
