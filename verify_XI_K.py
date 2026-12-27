#!/usr/bin/env python3
"""XI-K: uniform low-order certificate, regular and resonant depth-four profiles.
Exact integer modular computations. Requires NumPy. No previous-script imports.
"""
import itertools,json,math,random
from pathlib import Path
from collections import deque
import numpy as np

def make(p):
    b=p+1;S=np.array([[p*((y+x)%p)+((y+2*x)%p)+1 for x in range(p)] for y in range(p)],dtype=np.int64)
    r=[(-u)%p for u in range(p)]+[p]
    A=np.array([[1+(S[i//b,j//b]-1+r[i%b]+j%b)%(p*p)
                 for j in range(p*b)] for i in range(p*b)],dtype=np.int64)
    return A,S
def rank(M,p):
    M=np.array(M,dtype=np.int64).copy()%p;r=0
    for j in range(M.shape[1]):
        v=np.flatnonzero(M[r:,j])
        if not len(v):continue
        a=r+v[0];M[[r,a]]=M[[a,r]];M[r]=M[r]*pow(int(M[r,j]),-1,p)%p
        ind=np.arange(len(M))!=r;M[ind]=(M[ind]-M[ind,j,None]*M[r])%p
        r+=1
        if r==len(M):break
    return r
def certificate(p):
    A,S=make(p);B=A.T;n=len(A);mod=p**4
    c=lambda X,Y:(X@Y-Y@X)%mod
    C=c(A,B);D=c(A,C);E=c(C,B);F=c(A,D);G=c(A,E);H=c(E,B)
    assert np.all(C%p==0) and np.all(D%p**2==0) and np.all(E%p**2==0)
    # Direct check of the uniform offset formula for [A,B]/p.
    X=(S@S.T-S.T@S)%(p*p);assert np.all(X%p==0)
    u=np.tile(np.arange(p+1),p)
    expected=(np.kron(X//p,np.ones((p+1,p+1),dtype=np.int64))-u[:,None]-u[None,:])%p
    assert np.array_equal(C//p%p,expected)
    # Independent check that S_j applied to the coordinate has quadratic reduction.
    coeffs=[]
    y=np.arange(p,dtype=np.int64)
    for X in (S,S.T):
        z=X@y;assert np.all(z%p==0);f=z//p%p
        q2=(int(f[2])-2*int(f[1])+int(f[0]))*pow(2,-1,p)%p
        q1=(int(f[1])-int(f[0])-q2)%p
        assert np.array_equal(f,(f[0]+q1*y+q2*y*y)%p)
        coeffs.append([int(f[0]),q1,q2])
    W=[np.eye(n,dtype=np.int64)];depths=[]
    for d in range(1,5 if p!=5 else 6):
        W=[X@Y%mod for X in W for Y in (A,B)]
        v=min(next((k for k in range(4) if np.any(X%p**(k+1))),4) for X in W)
        depths.append(v)
    assert depths[:3]==[0,1,2]
    if p==5:
        assert depths[3:]==[2,3]
        assert np.all(F%p**2==0) and np.all(H%p**2==0) and np.all(G%p**3==0)
        assert np.all(F//p**2%p==4) and np.all(H//p**2%p==4)
        assert np.all((H-F)%p**4==0)
        Z=[A,B,C//p,D//p**2,E//p**2,F//p**2,G//p**3]
        mode='resonant'
    else:
        assert depths[3]==3 and all(np.all(X%p**3==0) for X in (F,G,H))
        Z=[A,B,C//p,D//p**2,E//p**2,F//p**3,G//p**3,H//p**3]
        mode='regular'
    R=np.array([X.flatten()%p for X in Z])
    ranks=[rank(R[:d],p) for d in range(1,len(Z)+1)]
    assert ranks==list(range(1,len(Z)+1))
    piv=[]
    for j in range(n*n):
        if rank(R[:,piv+[j]].T,p)>len(piv):piv.append(j)
        if len(piv)==len(Z):break
    return {'p':p,'dimension':n,'mode':mode,'product_depths':depths,'leading_ranks':ranks,
        'unit_minor_entries_1based':[[j//n+1,j%n+1] for j in piv],
        'unit_minor':R[:,piv].tolist(),'core_polynomial_coeffs':coeffs}

def shuffle_minor():
    W=list(map(''.join,itertools.product('AB',repeat=4)))
    rows=[]
    labels=[('A','AAA'),('A','AAB'),('A','ABA'),('A','ABB'),('A','BAA'),('A','BAB'),('A','BBA'),('A','BBB'),
            ('B','AAB'),('B','ABB'),('B','BAB'),('B','BBB'),('AB','AB')]
    for u,v in labels:
        row=[0]*16
        for pos in itertools.combinations(range(4),len(u)):
            P=iter(u);Q=iter(v)
            w=''.join(next(P) if j in pos else next(Q) for j in range(4));row[W.index(w)]+=1
        rows.append(row)
    for w in ('AAAB','AABB','ABBB'):
        rows.append([int(z==w) for z in W])
    # Bareiss fraction-free exact determinant.
    M=[r[:] for r in rows];den=1;sign=1
    for k in range(len(M)-1):
        j=next(j for j in range(k,len(M)) if M[j][k])
        if j!=k:M[j],M[k]=M[k],M[j];sign=-sign
        v=M[k][k]
        for i in range(k+1,len(M)):
            for j in range(k+1,len(M)):
                z=M[i][j]*v-M[i][k]*M[k][j];assert z%den==0
                M[i][j]=z//den
            M[i][k]=0
        den=v
    det=sign*M[-1][-1];assert det==768
    return {'determinant':det,'rank_over_every_prime_ge5':16}

def stats(w):
    a=b=i=j=k=u=v=z=0
    for c in w:
        if c=='A':a+=1
        else:
            u+=math.comb(a,3) if a>=3 else 0;v+=j;z+=k
            j+=a*(a-1)//2;k+=i;i+=a;b+=1
    return a,b,i,j,k,u,v,z
def signature(w,p,s,h,mode):
    a,b,i,j,k,u,v,z=stats(w);r=p**max(0,h-s);m=p**max(0,h-2*s-1);n=p**max(0,h-3*s-2)
    if mode=='regular':q=p**max(0,h-4*s-3);last=(u%q,v%q,z%q)
    elif mode=='resonant':q=p**max(0,h-4*s-2);q1=p**max(0,h-4*s-3);last=((u+z)%q,v%q1)
    else:raise ValueError(mode)
    return (a%r,b%r,i%m,j%n,k%n)+last
def order_exp(s,h,mode):
    base=2*max(0,h-s)+max(0,h-2*s-1)+2*max(0,h-3*s-2)
    return base+(3*max(0,h-4*s-3) if mode=='regular'
                 else max(0,h-4*s-2)+max(0,h-4*s-3))
def op(w,A,p,s,h):
    q=p**h;T=[np.eye(len(A),dtype=np.int64)+p**s*X for X in (A,A.T)]
    P=np.eye(len(A),dtype=np.int64)
    for c in w:P=P@T[c=='B']%q
    return P
def check_words(p,s,mode,maxlen=8):
    A,_=make(p);hmax=4*s+4;mod=p**hmax
    T=[np.eye(len(A),dtype=np.int64)+p**s*X for X in (A,A.T)]
    st=[('',np.eye(len(A),dtype=np.int64))];checks=0
    for n in range(maxlen+1):
        for h in range(1,hmax+1):
            m=p**h;D={};R={}
            for w,P in st:
                k=signature(w,p,s,h,mode);v=(P%m).tobytes()
                assert D.setdefault(k,v)==v and R.setdefault(v,k)==k,(p,s,h,w)
                checks+=1
        if n<maxlen:st=[(w+'AB'[j],P@T[j]%mod) for w,P in st for j in (0,1)]
    # Repeat check across lengths so differing counts can collide after periods.
    rng=random.Random(20261227+p+s);D={};R={}
    for n in range(140):
        w=''.join(rng.choice('AB') for i in range(rng.randrange(35)))
        for h in range(1,hmax+1):
            k=signature(w,p,s,h,mode);v=op(w,A,p,s,h).tobytes()
            # Each precision partition tracked separately.
            assert D.setdefault((h,k),v)==v and R.setdefault((h,v),k)==k
    return {'p':p,'s':s,'word_precision_checks':checks+140*hmax}
def bfs(p,s,h):
    A,_=make(p);n=len(A);q=p**h
    T=[(np.eye(n,dtype=np.int64)+p**s*X)%q for X in (A,A.T)]
    start=np.eye(n,dtype=np.uint8).tobytes()
    seen={start};L=[start]
    for k in L:
        P=np.frombuffer(k,dtype=np.uint8).reshape(n,n).astype(np.int64)
        for X in T:
            z=(P@X%q).astype(np.uint8).tobytes()
            if z not in seen:seen.add(z);L.append(z)
    expected=p**order_exp(s,h,'resonant' if p==5 else 'regular')
    assert len(seen)==expected
    return {'p':p,'s':s,'h':h,'group_order':len(seen)}
def resonance_witness():
    # Two same-composition words with all lower counters equal and delta(U,V,W)=(4,0,-4).
    g1=('ABBAAAB','BAAABBA');g2=('ABBABAAB','BAABABBA')
    w=g1[1]*8+g2[0]*6;v=g1[0]*8+g2[1]*6
    a,b=stats(w),stats(v)
    assert a[:5]==b[:5] and tuple(y-x for x,y in zip(a[5:],b[5:]))==(4,0,-4)
    tests=[]
    for p in (5,7):
        A,_=make(p);h=8
        eq=np.array_equal(op(w,A,p,1,h),op(v,A,p,1,h))
        assert eq==(p==5)
        tests.append({'p':p,'s':1,'h':h,'equal_operator':eq})
    return {'length':len(w),'word1':w,'word2':v,'stats1':a,'stats2':b,'delta_UVW':(4,0,-4),'tests':tests}

if __name__=='__main__':
    certs=[certificate(p) for p in (5,7,11,13,17)]
    tests=[check_words(p,s,'resonant' if p==5 else 'regular') for p in (5,7) for s in (1,2)]
    groups=[bfs(p,1,h) for p,h in [(5,2),(5,3),(7,2)]] # q<=255
    profiles=[{'h':h,'p3':2*max(0,h-1)+max(0,h-3)+2*max(0,h-5)+max(0,h-6)+2*max(0,h-7),
               'p5':order_exp(1,h,'resonant'),'regular':order_exp(1,h,'regular')} for h in range(1,9)]
    out={'status':'PASS','shuffle_minor':shuffle_minor(),'certificates':certs,'test_words':tests,'direct_small_groups':groups,
         'resonance_witness':resonance_witness(),'profiles_s1':profiles}
    Path(__file__).with_name('XI_K_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'status':out['status'],'profiles':profiles,'test_words':tests,'groups':groups,'witness':out['resonance_witness']},indent=2))
