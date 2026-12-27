#!/usr/bin/env python3
"""XI-J: exact finite group order, minimal streaming signatures, merge laws.
Uses exact integer arithmetic; imports NumPy only for independent checks.
"""
from dataclasses import dataclass
from collections import deque
import json,math,random
from pathlib import Path
import numpy as np

def exponents(s,h):
    assert isinstance(s,int) and isinstance(h,int) and s>=1 and 1<=h<=4*s+4
    r=max(0,h-s);i=max(0,h-2*s-1);j=max(0,h-3*s-2)
    l=max(0,h-4*s-2);v=max(0,h-4*s-3)
    return r,i,j,l,v
def mods(s,h):
    r,i,j,l,v=exponents(s,h)
    return tuple(3**x for x in (r,r,i,j,j,l,v,v))
def reduce_state(st,s,h):return tuple(x%m for x,m in zip(st,mods(s,h)))
def choose(n,k):return math.comb(n,k) if n>=k>=0 else 0
ZERO=(0,)*8
def pack(st,s,h):
    q=0;stride=1
    for x,m in zip(st,mods(s,h)):
        assert 0<=x<m
        q+=x*stride;stride*=m
    return q
def unpack(code,s,h):
    assert 0<=code<3**full_trits(s,h)
    st=[]
    for m in mods(s,h):
        st.append(code%m);code//=m
    assert code==0
    return tuple(st)
def packed_step(code,c,s,h):return pack(step(unpack(code,s,h),c,s,h),s,h)
def packed_merge(x,y,s,h):return pack(merge(unpack(x,s,h),unpack(y,s,h),s,h),s,h)
def step(st,c,s,h):
    a,b,i,j,k,l,v,w=st
    if c=='A':st=(a+1,b,i,j,k,l,v,w)
    elif c=='B':st=(a,b+1,i+a,j+choose(a,2),k+i,l+choose(a,3)-j+k,v+j,w+k)
    else:raise ValueError('binary words use A and B')
    return reduce_state(st,s,h)
def merge(x,y,s,h):
    a,b,i,j,k,l,v,w=x
    A,B,I,J,K,L,V,W=y
    return reduce_state((a+A,b+B,i+I+a*B,
      j+J+a*I+choose(a,2)*B,
      k+K+i*B+a*choose(B,2),
      l+L+a*(J-K)+choose(a,2)*(I-choose(B,2))+choose(a,3)*B
        +(k-j)*B+i*choose(B,2)+a*choose(B,3),
      v+V+a*K+choose(a,2)*choose(B,2)+j*B,
      w+W+a*choose(B,3)+i*choose(B,2)+k*B),s,h)
def power(x,n,s,h):
    out=ZERO
    while n:
        if n&1:out=merge(out,x,s,h)
        n//=2;x=merge(x,x,s,h)
    return out
def trace(w,s,h):
    st=ZERO
    for c in w:st=step(st,c,s,h)
    return st
def exact_stats(w):
    a=b=i=j=k=u=v=z=0
    for c in w:
        if c=='A':a+=1
        else:
            u+=choose(a,3);v+=j;z+=k;j+=choose(a,2);k+=i;i+=a;b+=1
    return a,b,i,j,k,u-v+z,v,z
def order_trits(s,h):
    r,i,j,l,v=exponents(s,h)
    return i+2*j+l+2*v
def full_trits(s,h):
    return 2*exponents(s,h)[0]+order_trits(s,h)
def model():
    S=[[4,6,5],[9,8,7],[2,1,3]];r=[0,2,1,3]
    return np.array([[1+(S[i//4][j//4]-1+r[i%4]+j%4)%9 for j in range(12)] for i in range(12)],dtype=object)
def comm(A,B):return A@B-B@A
def rank3(A):
    A=np.array(A,dtype=object).copy()%3;r=0
    for j in range(A.shape[1]):
        p=next((i for i in range(r,A.shape[0]) if A[i,j]),None)
        if p is None:continue
        A[[r,p]]=A[[p,r]];A[r]=A[r]*pow(int(A[r,j]),-1,3)%3
        for i in range(A.shape[0]):
            if i!=r:A[i]=(A[i]-A[i,j]*A[r])%3
        r+=1
        if r==A.shape[0]:break
    return r
def certificate(A,B):
    C=comm(A,B);D=comm(A,C);E=comm(C,B);F=comm(A,D);G=comm(A,E);H=comm(E,B)
    assert np.all(C%3==0) and all(np.all(X%9==0) for X in (D,E,F,G,H))
    F,G,H=F//9,G//9,H//9
    assert np.all((G+F)%3==0) and np.all((H-F)%3==0)
    X=[A,B,C//3,D//9,E//9,F,(G+F)//3,(H-F)//3]
    M=np.array([x.flatten()%3 for x in X],dtype=object)
    ranks=[rank3(M[:i]) for i in range(1,9)];assert ranks==list(range(1,9))
    # Record a nonsingular 8x8 minor over F3.
    piv=[]
    for j in range(M.shape[1]):
        if rank3(M[:,piv+[j]].T)>len(piv):piv.append(j)
        if len(piv)==8:break
    return {'flattened_rank':8,'prefix_ranks':ranks,'unit_minor_matrix_entries_1based':[[j//12+1,j%12+1] for j in piv],
            'unit_minor_mod3':M[:,piv].tolist()}
def op(w,A,B,s,h):
    q=3**h;T=[np.eye(12,dtype=object)+3**s*X for X in (A,B)]
    P=np.eye(12,dtype=object)
    for c in w:P=P@T[c=='B']%q
    return P
def powmat(X,n,q):
    P=np.eye(12,dtype=object)
    while n:
        if n&1:P=P@X%q
        n//=2;X=X@X%q
    return P
def bfs(A,B,s,h):
    q=3**h
    assert q<=243
    T=[np.array(np.eye(12,dtype=object)+3**s*X,dtype=np.int64)%q for X in (A,B)]
    init=np.eye(12,dtype=np.uint8).tobytes()
    states={init:ZERO};reverse={ZERO:init};stack=[init]
    for key in stack:
        P=np.frombuffer(key,dtype=np.uint8).reshape(12,12).astype(np.int64)
        st=states[key]
        for c,X in zip('AB',T):
            nxt=(P@X%q).astype(np.uint8).tobytes();n=step(st,c,s,h)
            if nxt not in states:states[nxt]=n;stack.append(nxt)
            else:assert states[nxt]==n
            assert reverse.setdefault(n,nxt)==nxt
    expected=3**full_trits(s,h)
    assert len(states)==len(reverse)==expected
    return {'s':s,'h':h,'direct_group_order':len(states),'predicted_group_order':expected,'transitions':2*len(states)}

def random_checks(A,B):
    rng=random.Random(20261227);out=[]
    for s in (1,2,3):
        checks=padding=periods=0
        for h in range(1,4*s+5):
            q=3**h;R=mods(s,h)[0]
            T=[np.eye(12,dtype=object)+3**s*X for X in (A,B)]
            # Exact orders of both generators at this precision.
            for X in T:
                assert np.array_equal(powmat(X,R,q),np.eye(12,dtype=object)%q)
                if R>1:assert not np.array_equal(powmat(X,R//3,q),np.eye(12,dtype=object)%q)
                periods+=1
            maps={};rev={}
            for z in range(40):
                w=''.join(rng.choice('AB') for _ in range(rng.randrange(65)))
                p=rng.randrange(len(w)+1);x,y=w[:p],w[p:]
                st=trace(w,s,h)
                assert st==reduce_state(exact_stats(w),s,h)==merge(trace(x,s,h),trace(y,s,h),s,h)
                packed=pack(st,s,h);assert unpack(packed,s,h)==st
                assert packed_merge(pack(trace(x,s,h),s,h),pack(trace(y,s,h),s,h),s,h)==packed
                assert packed_step(packed,'A',s,h)==pack(step(st,'A',s,h),s,h)
                # Order-only monitor uses a mod modulus I, not b; test independently.
                a=b=i=j=k=l=v=zz=0;_,_,mi,mj,mk,ml,mv,mw=mods(s,h)
                for c in w:
                    if c=='A':a=(a+1)%mi
                    else:
                        i,j,k,l,v,zz=(i+a)%mi,(j+choose(a,2))%mj,(k+i)%mk,(l+choose(a,3)-j+k)%ml,(v+j)%mv,(zz+k)%mw
                assert (i,j,k,l,v,zz)==st[2:]
                P=op(w,A,B,s,h)
                key=tuple(int(t) for t in P.flat)
                assert maps.setdefault(st,key)==key and rev.setdefault(key,st)==st
                for c,X in zip('AB',T):
                    # Append one identity period symbolically, even when it is millions of events.
                    pad=power(trace(c,s,h),R,s,h)
                    assert pad==ZERO
                    assert merge(st,pad,s,h)==st and np.array_equal(P@powmat(X,R,q)%q,P)
                    padding+=1
                n=rng.randrange(1,20);assert power(st,n,s,h)==trace(w*n,s,h)
                assert merge(st,power(st,R-1,s,h),s,h)==ZERO
                assert np.array_equal(powmat(P,R,q),np.eye(12,dtype=object)%q)
                checks+=1
            # The identity word has zero summary even for h<=s; this verifies early truncation.
        out.append({'s':s,'stream_merge_and_power_checks':checks,'identity_period_padding_checks':padding,'generator_order_checks':periods})
    return out

if __name__=='__main__':
    A=model();B=A.T
    cert=certificate(A,B)
    small=[bfs(A,B,s,h) for s,h in [(1,1),(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5)]]
    random_result=random_checks(A,B)
    profiles=[{'h':h,'full_trits':full_trits(1,h),'order_trits':order_trits(1,h),
              'autonomous_order_trits':order_trits(1,h)+exponents(1,h)[1],
              'group_order':3**full_trits(1,h)} for h in range(1,9)]
    r={'status':'PASS','certificate':cert,'small_group_bfs':small,'random_checks':random_result,'s1_profile':profiles}
    Path(__file__).with_name('XI_J_results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
