#!/usr/bin/env python3
"""XI-G: exact order signatures for the original 12x12 matrix.
Requires NumPy. No imports from previous verification scripts.
Proof certificates use exact integers and finite-field elimination.
"""
import itertools
import json
from pathlib import Path
import numpy as np

def matrix():
    S = [[4, 6, 5], [9, 8, 7], [2, 1, 3]]
    r = [0, 2, 1, 3]
    return np.array([[1+(S[i//4][j//4]-1+r[i%4]+j%4)%9
                      for j in range(12)] for i in range(12)], dtype=np.int64)

def comm(A,B): return A@B-B@A

def rank3(M):
    M = np.array(M,dtype=np.int64).copy()%3
    r=0
    for j in range(M.shape[1]):
        p = next((i for i in range(r,M.shape[0]) if M[i,j]),None)
        if p is None: continue
        M[[r,p]]=M[[p,r]]
        M[r]=M[r]*int(M[r,j])%3
        for i in range(M.shape[0]):
            if i!=r: M[i]=(M[i]-M[i,j]*M[r])%3
        r+=1
        if r==M.shape[0]: break
    return r

def advance(st, c):
    a,b,i,j,k = st
    if c==0: return (a+1,b,i,j,k)
    return (a,b+1,i+a,j+a*(a-1)//2,k+i)

def stats(w):
    st=(0,0,0,0,0)
    for c in w: st=advance(st,0 if c=='A' else 1)
    return st

def sig(st,s,h):
    a,b,i,j,k=st
    M=3**max(0,h-2*s-1)
    N=3**max(0,h-3*s-2)
    return a,b,i%M,j%N,k%N

def vp(x):
    x=int(x)
    if not x:return 10**9
    v=0
    while x%3==0:x//=3;v+=1
    return v

def certificate(A,B):
    C=comm(A,B);D=comm(A,C);E=comm(C,B)
    assert np.all(C%3==0) and np.all(D%9==0) and np.all(E%9==0)
    C0,D0,E0=C//3,D//9,E//9
    ranks=[rank3([C0[i],D0[i],E0[i]]) for i in range(12)]
    assert ranks==[3]*12
    products={0:[np.eye(12,dtype=np.int64)]}
    for l in range(1,5):
        products[l]=[M@X for M in products[l-1] for X in (A,B)]
    # All third- and fourth-degree differences are divisible by 9;
    # all fourth-degree products are divisible by 3.
    for l in (3,4):
        assert all(np.array_equal(M%9,products[l][0]%9) for M in products[l])
    assert all(np.all(M%3==0) for M in products[4])
    # Three explicit unit pivots for each observer; no numerical rank.
    minors=[]
    for i in range(12):
        mat=np.array([C0[i],D0[i],E0[i]])%3
        for cols in itertools.combinations(range(12),3):
            if rank3(mat[:,cols])==3:
                minors.append([j+1 for j in cols]);break
    return {'matrix':A.tolist(),'commutator_C0':C0.tolist(),
            'commutator_D0':D0.tolist(),'commutator_E0':E0.tolist(),
            'row_ranks':ranks,'unit_minor_columns_1based':minors,
            'third_products_checked':8,'fourth_products_checked':16}

def exhaustive(A,B,maxlen=12):
    out={}; witness=None
    for s in (1,2,3):
        H=4*s+2; mod=3**(H+1)
        T=[np.eye(12,dtype=np.int64)+3**s*X for X in (A,B)]
        # For given s, tests include every precision from 1 to the theorem bound.
        levels=list(range(1,H+1))
        states=[('',(0,0,0,0,0),np.eye(12,dtype=np.int64))]
        full_checks=0;row_checks=0;word_checks=0;maxclasses=0
        first_failure=None
        for n in range(maxlen+1):
            word_checks+=len(states)
            for h in levels:
                mh=3**h
                maps=[{} for _ in range(13)]
                reverse=[{} for _ in range(13)]
                for w,st,P in states:
                    k=sig(st,s,h);Q=P%mh; counts=st[:2]
                    codes=[Q.tobytes()]+[r.tobytes() for r in Q]
                    for z,code in enumerate(codes):
                        assert maps[z].setdefault(k,code)==code,(s,h,w,z,'forward')
                        assert reverse[z].setdefault((counts,code),k)==k,(s,h,w,z,'reverse')
                    full_checks+=1;row_checks+=12
                if h==H:
                    from collections import Counter
                    maxclasses=max(maxclasses,max(Counter(k[:2] for k in maps[0]).values()))
            if first_failure is None:
                seen={}
                for w,st,P in states:
                    k=sig(st,s,H)
                    if k in seen:
                        w0,P0=seen[k]
                        if not np.array_equal(P,P0):
                            first_failure={'word1':w0,'word2':w,'length':n,'same_signature_at_h':H,
                                           'different_at_h':H+1,'stats1':stats(w0),'stats2':st};break
                    else:seen[k]=(w,P)
            if n<maxlen:
                states=[(w+'AB'[c],advance(st,c),(P@T[c])%mod) for w,st,P in states for c in (0,1)]
        out[str(s)]={'words':word_checks,'precisions':levels,'full_map_checks':full_checks,
            'coordinate_map_checks':row_checks,'max_classes_in_fixed_counts_to_length_12':maxclasses,
            'first_beyond_bound_counterexample':first_failure}
    return out

def sharp_horizon(A,B):
    # One fixed pair with identical exact counts through degree 3.
    # Verify the entire polynomial difference, not just finitely many s.
    w,v='ABBABAAB','BAABABBA'
    assert stats(w)==stats(v)==(4,4,8,7,7)
    A=A.astype(object);B=B.astype(object)
    def coefficients(w):
        P=[np.eye(12,dtype=object)]+[np.zeros((12,12),dtype=object) for _ in w]
        for j,c in enumerate(w):
            for d in range(j+1,0,-1):
                P[d]+=P[d-1]@(A if c=='A' else B)
        return P
    diffs=[X-Y for X,Y in zip(coefficients(w),coefficients(v))]
    vals=[min(vp(x) for x in D.flat) for D in diffs]
    assert vals==[10**9]*4+[2,3,3,4,5]
    return {'words':[w,v],'counts':stats(w),'coefficient_valuations':['inf']*4+vals[4:],
            'exact_operator_difference_valuation':'4*s+2 for every integer s>=1'}

def extremal(A,B,s=1,h=6):
    M=3**max(0,h-2*s-1);N=3**max(0,h-3*s-2)
    # Differences of gadgets (1 minus 0) in (I,J,K):
    # AB-BA: (1,0,0); AABBA-ABAAB: (0,-1,1);
    # ABABA-BAAAB: (0,-2,1). Last two triple differences form a unit matrix.
    g=[('BA','AB'),('ABAAB','AABBA'),('BAAAB','ABABA')]
    mod=3**h;T=[np.eye(12,dtype=np.int64)+3**s*X for X in (A,B)]
    def evaluate(w):
        P=np.eye(12,dtype=np.int64)
        for c in w:P=P@T[0 if c=='A' else 1]%mod
        return P
    def blocks(gad,count,k):return gad[1]*k+gad[0]*(count-k)
    seen=set(); rowsets=[set() for _ in range(12)];sigs=set();counts=set()
    for i,j,k in itertools.product(range(M),range(N),range(N)):
        w=blocks(g[0],M-1,i)+blocks(g[1],N-1,j)+blocks(g[2],N-1,k)
        st=stats(w);P=evaluate(w);counts.add(st[:2]);sigs.add(sig(st,s,h));seen.add(P.tobytes())
        for r,row in enumerate(P):rowsets[r].add(row.tobytes())
    assert len(counts)==1 and len(sigs)==len(seen)==M*N*N
    assert all(len(x)==M*N*N for x in rowsets)
    return {'s':s,'h':h,'fixed_counts':list(counts)[0],'length':2*(M-1)+10*(N-1),
            'attained_classes':len(seen),'classes_for_each_coordinate':[len(x) for x in rowsets]}

if __name__=='__main__':
    A=matrix();B=A.T
    cert=certificate(A,B)
    results={'status':'PASS','certificate':cert,'exhaustive':exhaustive(A,B),
             'sharpness_example':extremal(A,B),'sharp_horizon_all_s':sharp_horizon(A,B)}
    dest=Path(__file__).with_name('XI_G_results.json')
    dest.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({k:v for k,v in results.items() if k!='certificate'},indent=2))
