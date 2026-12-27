#!/usr/bin/env python3
"""Exact minimum history measurement architecture and digit decoder.
NumPy with Python integer (object) arithmetic for arbitrary 3-adic precision.
No dependency on previous stage scripts or certificates.
"""
import itertools,json,random,math
from functools import lru_cache
from collections import Counter
from pathlib import Path
import numpy as np

def matrix():
    S=[[4,6,5],[9,8,7],[2,1,3]];r=[0,2,1,3]
    return np.array([[1+(S[i//4][j//4]-1+r[i%4]+j%4)%9 for j in range(12)] for i in range(12)],dtype=object)
def comm(A,B):return A@B-B@A
def rank3(A):
    A=np.array(A,dtype=object).copy()%3;r=0
    if A.ndim<2:return 0
    for j in range(A.shape[1]):
        p=next((i for i in range(r,A.shape[0]) if A[i,j]),None)
        if p is None:continue
        A[[r,p]]=A[[p,r]];A[r]=A[r]*pow(int(A[r,j]),-1,3)%3
        for i in range(A.shape[0]):
            if i!=r:A[i]=(A[i]-A[i,j]*A[r])%3
        r+=1
        if r==A.shape[0]:break
    return r
def pivrows(A):
    out=[]
    for i in range(len(A)):
        if rank3([A[j] for j in out]+[A[i]])>len(out):out.append(i)
    return out
def inv(M,q):
    n=len(M);A=np.hstack([np.array(M,dtype=object),np.eye(n,dtype=object)])%q
    for j in range(n):
        i=next(i for i in range(j,n) if int(A[i,j])%3)
        A[[i,j]]=A[[j,i]];A[j]=A[j]*pow(int(A[j,j]),-1,q)%q
        for i in range(n):
            if i!=j:A[i]=(A[i]-A[i,j]*A[j])%q
    return A[:,n:]
def normalized(A,B):
    C=comm(A,B);D=comm(A,C);E=comm(C,B);F=comm(A,D);G=comm(A,E);H=comm(E,B)
    assert np.all(C%3==0) and all(np.all(X%9==0) for X in (D,E,F,G,H))
    C,D,E,F,G,H=C//3,D//9,E//9,F//9,G//9,H//9
    assert np.all(F%3==1) and np.all(G%3==2) and np.all(H%3==1)
    P=(G+F)//3;Q=(H-F)//3
    return np.array([C,D,E,F,P,Q],dtype=object)
def words(n):return list(map(''.join,itertools.product('AB',repeat=n)))
def stats(w):
    a=b=i=j=k=u=v=z=0
    for c in w:
        if c=='A':a+=1
        else:
            u+=a*(a-1)*(a-2)//6;v+=j;z+=k
            j+=a*(a-1)//2;k+=i;i+=a;b+=1
    return a,b,i,j,k,u-v+z,v,z
def choose(a,b):
    return math.comb(a,b) if a>=b>=0 else 0
def lower(a,b,I,J,K):
    return {'A':a,'B':b,'AA':choose(a,2),'BB':choose(b,2),'AB':I,'BA':a*b-I,
        'AAA':choose(a,3),'BBB':choose(b,3),'AAB':J,'ABA':(a-1)*I-2*J,
        'BAA':choose(a,2)*b-(a-1)*I+J,'ABB':K,'BAB':(b-1)*I-2*K,
        'BBA':a*choose(b,2)-(b-1)*I+K}
@lru_cache(None)
def mix(u,v):
    if not u:return Counter({v:1})
    if not v:return Counter({u:1})
    out=Counter()
    for w,m in mix(u[1:],v).items():out[u[0]+w]+=m
    for w,m in mix(u,v[1:]).items():out[v[0]+w]+=m
    if u[0]==v[0]:
        for w,m in mix(u[1:],v[1:]).items():out[u[0]+w]+=m
    return out
def quartic_system():
    ws=words(4);rows=[np.ones(16,dtype=object)];labels=[('sum',)]
    for w in ('AAAB','AABB','ABBB'):
        rows.append(np.array([int(z==w) for z in ws],dtype=object));labels.append(('coord',w))
    for l in (1,2,3):
        for u in words(l):
            for v in words(4-l):
                c=mix(u,v);rows.append(np.array([c.get(w,0) for w in ws],dtype=object));labels.append(('mix',u,v))
    ind=pivrows(rows);assert len(ind)==16 and ind[:4]==[0,1,2,3]
    return ws,inv(np.array(rows,dtype=object)[ind],9),[labels[i] for i in ind]
WS,QINV,QLABELS=quartic_system()
def n4_virtual(a,b,I,J,K,U,V,W):
    d=lower(a,b,I,J,K);vals={'AAAB':U,'AABB':V,'ABBB':W};rhs=[]
    for tag,*args in QLABELS:
        if tag=='sum':rhs.append(choose(a+b,4))
        elif tag=='coord':rhs.append(vals[args[0]])
        else:
            u,v=args;rhs.append(d[u]*d[v]-sum(m*d[w] for w,m in mix(u,v).items() if len(w)<4))
    return QINV@np.array(rhs,dtype=object)%9

def matpow(A,n,q):
    M=np.eye(len(A),dtype=object)
    while n:
        if n&1:M=M@A%q
        n//=2;A=A@A%q
    return M
def op(w,A,B,s,q):
    T=[np.eye(12,dtype=object)+3**s*X for X in (A,B)]
    P=np.eye(12,dtype=object)
    for c in w:P=P@T[c=='B']%q
    return P
def entries(X,pairs):return np.array([X[i,j] for i,j in pairs],dtype=object)
def setup(A,B,M,s,a,b,pairs):
    h=4*s+4;q=3**h
    T=[np.eye(12,dtype=object)+3**s*X for X in (A,B)]
    ref=matpow(T[0],a,q)@matpow(T[1],b,q)%q
    I0=a*b;J0=choose(a,2)*b;K0=a*choose(b,2)
    U0=choose(a,3)*b;V0=choose(a,2)*choose(b,2);W0=a*choose(b,3);L0=U0-V0+W0
    base4=np.array([choose(a,w.count('A'))*choose(b,w.count('B')) if w==''.join(sorted(w)) else 0 for w in WS],dtype=object)%9
    E=np.array([entries(X,pairs) for X in M],dtype=object).T
    assert rank3(E)==6;EINV=inv(E,3)
    Lmat=((a-1)*(A@B@A-B@A@A)+(b-1)*(B@A@B-B@B@A))
    assert np.all(Lmat%9==0);ell=entries(Lmat//9,pairs)
    W4=[]
    for w in WS:
        P=np.eye(12,dtype=object)
        for c in w:P=P@(A if c=='A' else B)
        W4.append(P)
    assert all(np.all((P-W4[0])%9==0) for P in W4)
    Z=np.array([entries((P-W4[0])//9,pairs) for P in W4],dtype=object).T
    G=E.copy();G[:,0]+=3**(s+1)*ell
    GINV=inv(G,3**(4*s+2))
    def predict(x,y,z,l,v,w):
        N=n4_virtual(a,b,I0+x,J0+y,K0+z,U0+l+v-w,V0+v,W0+w)
        return (3**(2*s+1)*x*E[:,0]+3**(3*s+2)*(y*E[:,1]+z*E[:,2]+x*ell)+3**(4*s+2)*(Z@(N-base4)))%q
    def decode(observed):
        d=(observed-entries(ref,pairs))%q
        h0=4*s+2;h1=h0+1;mod0=3**h0
        c=GINV@(d%mod0)%mod0
        assert all(c[j]==0 for j in range(3,6))
        x=int(c[0])//3**(2*s+1);y=int(c[1])//3**(3*s+2);z=int(c[2])//3**(3*s+2)
        assert c[0]%3**(2*s+1)==0 and c[1]%3**(3*s+2)==0 and c[2]%3**(3*s+2)==0
        residual=(d-predict(x,y,z,0,0,0))%3**h1
        assert np.all(residual%mod0==0)
        c=EINV@(residual//mod0)%3;assert c[4]==c[5]==0
        x+=3**(2*s+1)*int(c[0]);y+=3**s*int(c[1]);z+=3**s*int(c[2]);l=int(c[3])
        residual=(d-predict(x,y,z,l,0,0))%q
        assert np.all(residual%3**h1==0)
        c=EINV@(residual//3**h1)%3
        x+=3**(2*s+2)*int(c[0]);y+=3**(s+1)*int(c[1]);z+=3**(s+1)*int(c[2]);l+=3*int(c[3])
        v=int(c[4]);w=int(c[5])
        pred=predict(x,y,z,l,v,w)
        assert np.array_equal(pred,d),'decoder residual'
        return ((I0+x)%3**(2*s+3),(J0+y)%3**(s+2),(K0+z)%3**(s+2),(L0+l)%9,(V0+v)%3,(W0+w)%3)
    return decode

def common_space(M):
    X=np.concatenate(M,axis=1)%3;Y=np.concatenate(M.transpose(0,2,1),axis=1)%3
    piv=pivrows(X.T);assert len(piv)==5
    U=X[:,piv];assert rank3(np.concatenate([X,Y],axis=1))==5
    # Rank distribution through 5-dimensional quotient U^T x. Choose representatives supported on pivot rows.
    rr=pivrows(U);R=inv(U[rr,:].T,3);count=Counter()
    for v in itertools.product(range(3),repeat=5):
        x=np.zeros(12,dtype=object);x[rr]=R@np.array(v,dtype=object)%3
        assert np.array_equal(U.T@x%3,np.array(v))
        count[rank3((M@x).T)]+=1
    assert max(count)==5
    return {'common_input_output_basis':U.tolist(),'pivot_coordinates_1based':[i+1 for i in rr],
            'rank_common_image':5,'kernel_dimension':7,'probe_quotient_rank_distribution':dict(sorted(count.items()))}
def main():
    A=matrix();B=A.T;M=normalized(A,B);assert rank3(M.reshape(6,-1))==6
    cert=common_space(M)
    early=[pivrows(M[:r,:,0].T) for r in (1,3,4)]
    assert early==[[0],[0,1,2],[0,1,2,4]]
    cert['early_single_probe_e1_coordinate_sets_1based']=[[i+1 for i in rr] for rr in early]
    designs=[[(i,j) for i in (0,1,4) for j in (0,1)],[(i,j) for i in (0,1) for j in (0,1,4)]]
    matrices=[np.array([entries(X,pairs) for X in M],dtype=object).T%3 for pairs in designs]
    assert all(rank3(E)==6 for E in matrices)
    assert all(rank3(M[:,i,:])==5 for i in range(12))
    rng=random.Random(20261227);results=[]
    for s in (1,2,3):
        q=3**(4*s+4);n=0
        for _ in range(80):
            length=rng.choice([0,1,2,4,8,12,30,60,100,200,936])
            w=''.join(rng.choice('AB') for i in range(length));a,b,I,J,K,L,V,W=stats(w)
            P=op(w,A,B,s,q)
            expected=(I%3**(2*s+3),J%3**(s+2),K%3**(s+2),L%9,V%3,W%3)
            for pairs in designs:
                decode=setup(A,B,M,s,a,b,pairs);actual=decode(entries(P,pairs))
                assert actual==expected,(s,length,actual,expected)
                n+=1
        results.append({'s':s,'h':4*s+4,'independent_history_decoder_checks':n})
    out={'status':'PASS','certificate':cert,'designs':[{'pairs_1based':[[i+1,j+1] for i,j in p],
          'matrix_mod3':E.tolist(),'rank':6} for p,E in zip(designs,matrices)],'decoder_results':results}
    Path(__file__).with_name('XI_I_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
