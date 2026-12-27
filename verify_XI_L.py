#!/usr/bin/env python3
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

if __name__=='__main__':
    results={'status':'PASS','mixed_words':sample_words(),
       'regular_graded_certificates':[check_grades(p) for p in (7,11,13,17)],
       'lie_resonances':[ad_check(p,m) for p,m in ((5,4),(5,8),(7,6),(7,12),(11,10),(13,12))],
       'group_resonances':[group_ad(p,1) for p in (5,7)]}
    Path(__file__).with_name('XI_L_results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
