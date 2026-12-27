#!/usr/bin/env python3
"""Standalone verifier of the central XI-L and XI-M results.
Exact finite checks accompanying Arithmetic Resonances and Congruence Memory
in Structured p-Adic Matrix Groups (Aleksandr Kiselov).
Requires Python >=3.10 and NumPy. No network or prior files needed.
The full reproducibility archive additionally includes XI-G through XI-K.
"""

import argparse
import json
from pathlib import Path

def run_L():
    """XI-L: exact mixed-word depths, cyclotomic resonances and graded regular certificate.
    No earlier scripts imported. Integer modular arithmetic, no numerical eigenvalues.
    """
    import itertools,json,math,random
    from collections import Counter
    from fractions import Fraction
    from pathlib import Path
    import numpy as np

    def make(p):
        b=p+1;S=np.array([[p*((y+x)%p)+((y+2*x)%p)+1 for x in range(p)] for y in range(p)],dtype=np.int64)
        r=[(-u)%p for u in range(p)]+[p]
        A=np.array([[1+(S[i//b,j//b]-1+r[i%b]+j%b)%(p*p) for j in range(p*b)] for i in range(p*b)],dtype=np.int64)
        return A,S
    def k(p,m):return m-1-m//(p-1)
    def rank(M,p):
        M=np.array(M,dtype=np.int64).copy()%p;r=0
        for j in range(M.shape[1]):
            z=np.flatnonzero(M[r:,j])
            if not len(z):continue
            a=r+z[0];M[[r,a]]=M[[a,r]];M[r]=M[r]*pow(int(M[r,j]),-1,p)%p
            ind=np.arange(len(M))!=r;M[ind]=(M[ind]-M[ind,j,None]*M[r])%p
            r+=1
            if r==len(M):break
        return r
    def c0(w,p):
        c=1
        for j,ch in enumerate(reversed(w)):
            a,r=(1,-2) if ch=='A' else (2,-pow(2,-1,p))
            c=c*a*pow(r%p,-j,p)%p
        return c
    def residue(w,p):
        assert len(w)%(p-1)==0
        return (-1)**(len(w)//(p-1)+1)*c0(w,p)%p
    def product(w,A,p,depth):
        mod=p**depth;n=len(A)
        # Exact int64 when multiplying a reduced matrix by an original generator.
        safe=(mod-1)*int(A.max())*n < 2**63-1
        if not safe:A=A.astype(object)
        P=np.eye(n,dtype=A.dtype)
        for ch in w:P=P@(A if ch=='A' else A.T)%mod
        return P
    def check_word(w,A,S,p):
        m=len(w);d=k(p,m);mod=p**(d+1)
        for M,core in ((A,False),(S,True)):
            P=product(w,M,p,d+1)
            assert np.all(P%p**d==0) and np.any(P//p**d%p)
            H=P//p**d%p
            if m%(p-1)==0:assert np.all(H==residue(w,p)),(p,w,'resonance')
            if core:assert rank(H,p)==m%(p-1)+1,(p,w,'core rank')
    def sample_words():
        out=[];rng=random.Random(20261227)
        for p in (5,7,11,13):
            A,S=make(p);n=p-1
            samples=[]
            if p in (5,7):
                upper=2*n if p==5 else n
                for m in range(1,upper+1):samples+=list(map(''.join,itertools.product('AB',repeat=m)))
                if p==7:
                    for m in range(n+1,2*n+1):
                        samples+=['A'*m,'B'*m]+[''.join(rng.choice('AB') for i in range(m)) for j in range(5)]
            else:
                for m in range(1,n+1):
                    samples+=['A'*m,'B'*m,'A'*(m-1)+'B']+[''.join(rng.choice('AB') for i in range(m)) for j in range(3)]
            for w in samples:check_word(w,A,S,p)
            out.append({'p':p,'word_checks_each_matrix_family':len(samples),'longest_word':max(map(len,samples)),
                        'resonance_words':sum(len(w)%n==0 for w in samples)})
        return out
    def formal_mul(U,V):
        out=Counter()
        for u,a in U.items():
            for v,b in V.items():out[u+v]+=a*b
        return dict(out)
    def formal_comm(U,V):
        out=Counter(formal_mul(U,V));out.subtract(formal_mul(V,U))
        return {w:c for w,c in out.items() if c}
    def c0_exact(w):
        c=Fraction(1)
        for j,ch in enumerate(reversed(w)):
            a,r=(1,Fraction(-2)) if ch=='A' else (2,Fraction(-1,2))
            c*=a*r**(-j)
        return c
    def check_grades(p):
        A,S=make(p);B=A.T;mod=p**4;n=p-1;b=p+1
        comm=lambda X,Y:(X@Y-Y@X)%mod
        C=comm(A,B);D=comm(A,C);E=comm(C,B);F=comm(A,D);G=comm(A,E);H=comm(E,B)
        aa={'A':1};bb={'B':1};cc=formal_comm(aa,bb);dd=formal_comm(aa,cc);ee=formal_comm(cc,bb)
        ff=formal_comm(aa,dd);gg=formal_comm(aa,ee);hh=formal_comm(ee,bb)
        basis=[(C,cc,2),(D,dd,3),(E,ee,3),(F,ff,4),(G,gg,4),(H,hh,4)]
        Z=[A%p,B%p];consts=[]
        for P,form,d in basis:
            assert np.all(P%p**(d-1)==0)
            P=P//p**(d-1)%p;Z.append(P)
            c=sum(coef*c0_exact(w) for w,coef in form.items());consts.append(str(c))
            first=next(iter(form));a=first.count('A');nb=d-a
            ratio=pow((-2)%p,a,p)*pow((-pow(2,-1,p))%p,nb,p)%p
            for j in range(d):
                # H-block constant input with eval (1-zeta)^j; augmentation zero for j>0.
                x=np.zeros(p,dtype=np.int64)
                for y in range(j+1):x[y]=(-1)**y*math.comb(j,y)
                z=P@np.repeat(x,b)%p
                h=z.reshape(p,b).sum(1)*pow(b,-1,p)%p
                val=n-d+j
                poly=[sum(int(h[y])*(-1)**e*math.comb(y,e) for y in range(e,p))%p for e in range(n)]
                pred=(-1)**(d-1)*(c.numerator*pow(c.denominator,-1,p))*pow(ratio,j,p)%p
                assert all(x==0 for x in poly[:val]) and poly[val]==pred,(p,d,j,poly,pred)
        assert consts==['3','-9/4','-18','-27/32','-135/4','-216']
        rk=rank([X.ravel() for X in Z],p);assert rk==8
        return {'p':p,'flattened_rank':rk,'leading_constants':consts,'graded_checks':2+3+3+4+4+4}
    def ad_check(p,m):
        A,S=make(p);d=k(p,m);mod=p**(d+1)
        safe=(mod-1)*int(A.max())*len(A)*2<2**63-1
        if not safe:A=A.astype(object)
        C=A.T.copy()
        for _ in range(m-1):C=(A@C-C@A)%mod
        assert np.all(C%p**d==0)
        # c0 with B in the leftmost position corresponds to j=m-1; use B at right j=0 baseline.
        base=c0('A'*(m-1)+'B',p)
        coeff=(-1)**(m//(p-1)+1)*base*pow(-3,m-1,p)%p
        assert coeff and np.all(C//p**d%p==coeff),(p,m,coeff)
        return {'p':p,'degree':m,'valuation':d,'leading_scalar':coeff}
    def group_ad(p,s):
        # Actual nested group commutator for p=5,7 at first resonance, using Python ints.
        A,S=make(p);A=A.astype(object);m=p-1;d=m*s+k(p,m);mod=p**(d+1);I=np.eye(len(A),dtype=object)
        X=(I+p**s*A)%mod;Y=(I+p**s*A.T)%mod
        def inverse(Z):
            # Geometric sum, valid near identity mod p^h.
            V=(I-Z)%mod;P=I.copy();R=I.copy()
            for _ in range(d+1):
                P=P@V%mod
                if not np.any(P):break
                R=(R+P)%mod
            assert np.array_equal(R@Z%mod,I)
            return R
        Xi=inverse(X);C=Y
        for _ in range(m-1):C=X@C%mod@Xi%mod@inverse(C)%mod
        D=(C-I)%mod;coeff=ad_check(p,m)['leading_scalar']
        assert np.all(D%p**d==0) and np.all(D//p**d==coeff)
        return {'p':p,'s':s,'degree':m,'group_valuation':d,'first_detecting_precision_h':d+1,'leading_scalar':coeff}

    results={'status':'PASS','mixed_words':sample_words(),
       'regular_graded_certificates':[check_grades(p) for p in (7,11,13,17)],
       'lie_resonances':[ad_check(p,m) for p,m in ((5,4),(5,8),(7,6),(7,12),(11,10),(13,12))],
       'group_resonances':[group_ad(p,1) for p in (5,7)]}
    return results


def run_M():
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

    certs=[certificate(p) for p in [7,11,13,17,19]]
    assert [(r['degree5_immediate'],r['degree5_delayed']) for r in certs]==[(5,1),(6,0),(5,1),(6,0),(5,1)]
    tests=[direct(7,1,12),direct(7,2,18)]
    for r in certs[1:]:
        p=r['p']
        tests.append(direct(p,1,11,r['degree5_immediate'],r['degree5_delayed']))
    repeats=[repeated_resonance_check(p,1,q) for p,q in [(5,2),(5,3),(7,2)]]
    return {'status':'PASS','two_jet_certificates':certs,'direct_log_lattice_checks':tests,
            'repeated_resonance_leading_checks':repeats}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=['L','M','LM'],default='LM')
    parser.add_argument('--output',type=Path,default=Path('XI_LM_results.json'))
    args=parser.parse_args()
    out={'status':'PASS'}
    if 'L' in args.suite:
        out['XI_L']=run_L()
        print('XI-L: PASS',flush=True)
    if 'M' in args.suite:
        out['XI_M']=run_M()
        print('XI-M: PASS',flush=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print('Results:',args.output)
if __name__=='__main__':
    main()
