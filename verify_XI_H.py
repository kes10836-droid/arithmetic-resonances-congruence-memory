#!/usr/bin/env python3
"""XI-H finite certificates, exact modular checks, constructive blind witnesses.
Requires numpy. Reconstructs A directly; no earlier script imports.
"""
import itertools
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
def matrix():
    S=[[4,6,5],[9,8,7],[2,1,3]];r=[0,2,1,3]
    return np.array([[1+(S[i//4][j//4]-1+r[i%4]+j%4)%9 for j in range(12)] for i in range(12)],dtype=np.int64)
def comm(A,B):return A@B-B@A
def rank3(M):
    M=np.array(M,dtype=np.int64).copy()%3;r=0
    for j in range(M.shape[1]):
        p=next((i for i in range(r,M.shape[0]) if M[i,j]),None)
        if p is None:continue
        M[[r,p]]=M[[p,r]];M[r]=M[r]*int(M[r,j])%3
        for i in range(M.shape[0]):
            if i!=r:M[i]=(M[i]-M[i,j]*M[r])%3
        r+=1
        if r==M.shape[0]:break
    return r
def words(n):return list(map(''.join,itertools.product('AB',repeat=n)))
def shuffle_certificate():
    W=words(4);idx={w:i for i,w in enumerate(W)}
    Q=[]
    for a in range(1,4):
        for u in words(a):
            for v in words(4-a):
                row=[0]*16
                for pos in itertools.combinations(range(4),a):
                    p=iter(u);q=iter(v)
                    w=''.join(next(p) if j in pos else next(q) for j in range(4))
                    row[idx[w]]+=1
                Q.append(row)
    F={'AAAB':1,'AABA':-3,'ABAA':3,'BAAA':-1}
    G={'AABB':1,'ABAB':-2,'BABA':2,'BBAA':-1}
    H={'ABBB':1,'BABB':-3,'BBAB':3,'BBBA':-1}
    R=np.array([[p.get(w,0) for w in W] for p in (F,G,H)])
    piv=[idx[w] for w in ('AAAB','AABB','ABBB')]
    assert rank3(Q)==13 and np.all(np.array(Q)@R.T==0)
    assert np.array_equal(R[:,piv],np.eye(3,dtype=int))
    assert rank3(Q+np.eye(16,dtype=int)[piv].tolist())==16
    return {'shuffle_rank_mod3':13,'augmented_rank_mod3':16,'words':W,'formal_commutators':R.tolist()}

def certificates(A,B):
    C=comm(A,B);D=comm(A,C);E=comm(C,B)
    F=comm(A,D);G=comm(A,E);H=comm(E,B)
    assert np.all(C%3==0) and all(np.all(X%9==0) for X in (D,E,F,G,H))
    C,D,E,F,G,H=C//3,D//9,E//9,F//9,G//9,H//9
    assert np.all(F%3==1) and np.all(G%3==2) and np.all(H%3==1)
    assert np.all((G+F)%3==0) and np.all((H-F)%3==0)
    P=(G+F)//3;Q=(H-F)//3
    M=np.array([C,D,E,F,P,Q])
    assert rank3(M.reshape(6,-1))==6
    kernels=[]
    for i in range(12):
        rows=M[:,i,:]
        assert rank3(rows[:4])==4 and rank3(rows)==5
        ker=[k for k in itertools.product(range(3),repeat=6) if any(k) and np.all(np.array(k)@rows%3==0)]
        assert len(ker)==2
        kernels.append(ker[0])
    groups=defaultdict(list)
    for i,k in enumerate(kernels):groups[k].append(i+1)
    assert len(groups)==9
    W=[np.eye(12,dtype=np.int64)]
    for n in range(1,7):
        W=[M@X for M in W for X in (A,B)]
        if n in (3,4):assert all(np.array_equal(M%9,W[0]%9) for M in W)
        if n==4:assert all(np.all(M%3==0) for M in W)
        if n==5:assert all(np.array_equal(M%27,W[0]%27) for M in W)
        if n in (5,6):assert all(np.all(M%9==0) for M in W)
    return M,kernels,{'normalized_matrices':M.tolist(),'degree4_leading_matrix_rank':1,
        'global_rank_first4':4,'global_rank_all6':6,'coordinate_ranks':[5]*12,
        'kernel_groups':[{'generator':list(k),'observers':v} for k,v in groups.items()],
        'shuffle_certificate':shuffle_certificate(),'words_through_length6':126}

def advance(st,c):
    a,b,i,j,k,u,v,z=st
    if c=='A':return a+1,b,i,j,k,u,v,z
    return a,b+1,i+a,j+a*(a-1)//2,k+i,u+a*(a-1)*(a-2)//6,v+j,z+k
def stats(w):
    s=(0,)*8
    for c in w:s=advance(s,c)
    return s
def sig(st,s):
    a,b,i,j,k,u,v,z=st;L=u-v+z
    m=3**(2*s+2);n=3**(s+1)
    base=(a,b,i%m,j%n,k%n,L%3)
    quo=(i//m%3,j//n%3,k//n%3,L//3%3,v%3,z%3)
    return base,quo
def quotient(quo,ker):
    j=next(i for i in range(5,-1,-1) if ker[i])
    factor=quo[j]*pow(ker[j],-1,3)%3
    return tuple((a-factor*b)%3 for a,b in zip(quo,ker))
def exhaustive(A,B,kernels,maxlen=12):
    out={}
    for s in (1,2,3):
        h=4*s+4;mod=3**h
        T=[np.eye(12,dtype=np.int64)+3**s*X for X in (A,B)]
        states=[((0,)*8,np.eye(12,dtype=np.int64))]
        checks=0
        for n in range(maxlen+1):
            for top in (False,True):
                mh=mod if top else mod//3
                direct=[{} for _ in range(13)];rev=[{} for _ in range(13)]
                for st,P in states:
                    base,quo=sig(st,s)
                    keys=[base+quo]+[base+quotient(quo,k) for k in kernels] if top else [base]*13
                    Q=P%mh
                    vals=[Q.tobytes()]+[r.tobytes() for r in Q]
                    for z,(key,val) in enumerate(zip(keys,vals)):
                        assert direct[z].setdefault(key,val)==val,(s,n,top,z,'forward')
                        assert rev[z].setdefault((st[:2],val),key)==key,(s,n,top,z,'reverse')
                    checks+=1
            if n<maxlen:states=[(advance(st,c),(M@T[i])%mod) for st,M in states for i,c in enumerate('AB')]
        out[str(s)]={'words':2**(maxlen+1)-1,'precisions':[h-1,h],
                     'full_map_checks':checks,'individual_map_checks':12*checks}
    return out

# Pairs of positive words with the same lower counts and modularly independent changes.
G1=('BA','AB')
G2=[('ABAAB','AABBA'),('BAAAB','ABABA')]
G3=[('ABBAAAB','BAAABBA'),('ABBABAAB','BAABABBA'),('ABABAAAAB','BAAAABABA')]
def gadget(g,n,k):return g[1]*k+g[0]*(n-k)
DELTAS=np.array([np.array(stats(v)[5:])-np.array(stats(u)[5:]) for u,v in G3])
def gadget_cert():
    for u,v in G3:assert stats(u)[:5]==stats(v)[:5]
    assert DELTAS.tolist()==[[-2,3,-1],[-2,4,-2],[-6,5,-1]]
    assert rank3(DELTAS)==3
    return DELTAS.tolist()
def build(s,vec):
    # Target previous signature zero and final normalized increment vec.
    M=3**(2*s+3);N=3**(s+2)
    i,j,k,l,v,z=vec
    targets=(M//3*i,N//3*j,N//3*k,(3*l+v-z)%9,v,z)
    def make(x=0,y=0,z=0,t=(0,0,0)):
        return gadget(G1,M-1,x)+gadget(G2[0],N-1,y)+gadget(G2[1],N-1,z)+''.join(gadget(g,8,c) for g,c in zip(G3,t))
    w=make();x=(targets[0]-stats(w)[2])%M
    w=make(x);dj=(targets[1]-stats(w)[3])%N;dk=(targets[2]-stats(w)[4])%N
    y=(dj+2*dk)%N;z=(-dj-dk)%N
    w=make(x,y,z);diff=(np.array(targets[3:])-np.array(stats(w)[5:]))%9
    combo=next(c for c in itertools.product(range(9),repeat=3) if np.all((np.array(c)@DELTAS-diff)%9==0))
    w=make(x,y,z,combo);st=stats(w);base,quo=sig(st,s)
    assert base[2:]==(0,0,0,0) and quo==tuple(vec),(st,base,quo,vec)
    return w
def witnesses(A,B,kernels,s=1):
    mod=3**(4*s+4);T=[np.eye(12,dtype=np.int64)+3**s*X for X in (A,B)]
    def ev(w):
        M=np.eye(12,dtype=np.int64)
        for c in w:M=M@T[c=='B']%mod
        return M
    w0=build(s,(0,)*6);P0=ev(w0);out=[]
    for ker in sorted(set(kernels)):
        w=build(s,ker);P=ev(w)
        assert stats(w)[:2]==stats(w0)[:2] and not np.array_equal(P0,P)
        blind=[i+1 for i in range(12) if np.array_equal(P0[i],P[i])]
        assert blind==[i+1 for i,k in enumerate(kernels) if ker==k]
        assert np.array_equal(P0%(mod//3),P%(mod//3))
        out.append({'increment':list(ker),'blind_observers':blind,'witness_word':w,'stats':stats(w)})
    return {'s':s,'h':4*s+4,'length':len(w0),'same_counts':stats(w0)[:2],
        'reference_word':w0,'reference_stats':stats(w0),'witnesses':out}
if __name__=='__main__':
    A=matrix();B=A.T;M,ker,cert=certificates(A,B)
    r={'status':'PASS','certificate':cert,'gadget_deltas':gadget_cert(),
       'exhaustive':exhaustive(A,B,ker),'blind_witnesses':witnesses(A,B,ker)}
    path=Path(__file__).with_name('XI_H_results.json');path.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({'status':r['status'],'ranks':cert['coordinate_ranks'],'groups':cert['kernel_groups'],
       'exhaustive':r['exhaustive'],'witness_length':r['blind_witnesses']['length'],
       'witnesses':len(r['blind_witnesses']['witnesses'])},indent=2))
