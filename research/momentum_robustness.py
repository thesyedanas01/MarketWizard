# Published rules, no tuning. Primary: noise area + VWAP stop (Zarattini et al.). Secondary: last half hour (Baltussen et al.)
import sys; sys.path.insert(0,'src')  # run from the repository folder: python research/momentum_robustness.py
import numpy as np, pandas as pd
from state import load_grid,M,TICK
from labels import cost_ticks
g=load_grid(); S=g['sessions']; assert S.max()<pd.Timestamp('2024-01-01')
n=len(S); f={k:np.asarray(g[k],np.float64).reshape(n,M,3)-g['offsets'][:,None,:] for k in('open','high','low','close')}
vol=np.asarray(g['volume'],np.float64).reshape(n,M,3); tr=np.asarray(g['traded']).reshape(n,M,3)
A,Z=930,1320; o,h,l,c=(f[k][:,A:Z] for k in('open','high','low','close')); v=vol[:,A:Z]
full=(tr[:,A].all(1))&(tr[:,1200:Z].mean((1,2))>.9)   # regular full days
prev=np.full((n,3),np.nan); last=None
O=g['offsets']
fd=np.flatnonzero(full)
for a,b in zip(fd[:-1],fd[1:]): prev[b]=f['close'][a,Z-1]+O[a]-O[b]   # yesterday's 16:00 in today's contract
op=o[:,0]; move=np.abs(c/op[:,None]-1)
sig=np.full(move.shape,np.nan)
for i in range(14,len(fd)): sig[fd[i]]=move[fd[i-14:i]].mean(0)
tp=(h+l+c)/3; vw=np.cumsum(tp*v,1)/np.maximum(np.cumsum(v,1),1)
ret=c[:,-1]/prev-1
sd=np.full((n,3),np.nan)
for i in range(15,len(fd)): sd[fd[i]]=ret[fd[i-14:i]].std(0,ddof=1)
use=[d for d in fd[15:]]
half=np.arange(29,390-1,30)   # bars closing at 10:00,10:30..15:30
cost=np.array([cost_ticks(a)*TICK[a]/2 for a in range(3)])

D_=np.array(use)
def positions():
    P=np.zeros((len(D_),len(half),3))
    for j,t in enumerate(half):
        U=np.maximum(op[D_],prev[D_])*(1+sig[D_,t]); L=np.minimum(op[D_],prev[D_])*(1-sig[D_,t]); p=c[D_,t]; w=vw[D_,t]
        P[:,j]=np.where(p>np.maximum(U,w),1,np.where(p<np.minimum(L,w),-1,0))
    return P
def pay(P,delay=0,mult=1):
    fill=np.stack([o[D_,t+1+delay] for t in half]+[c[D_,-1]],1)
    g_=(P*np.diff(fill,axis=1)).sum(1)
    turn=np.abs(np.diff(np.concatenate([np.zeros_like(P[:,:1]),P,np.zeros_like(P[:,:1])],1),axis=1)).sum(1)
    return (g_-turn*cost*mult)/op[D_]
rng=np.random.default_rng(1)
def show(n,x):
    b=x[rng.integers(0,len(x),(4000,len(x)))].mean(1)*1e4; print(f"{n:32s} {x.mean()*1e4:+.2f} bp/day ({np.percentile(b,2.5):+.2f} to {np.percentile(b,97.5):+.2f}) Sharpe {x.mean()/x.std()*252**.5:+.2f}")
P=positions(); m=pay(P).mean(1); show('independent rewrite',m)
for d in (1,5,10): show(f'enter {d} min later',pay(P,d).mean(1))
for k in (1.5,2,3): show(f'costs x{k}',pay(P,0,k).mean(1))
show('longs only',pay(np.maximum(P,0)).mean(1)); show('shorts only',pay(np.minimum(P,0)).mean(1))
k=np.sort(m)[::-1]; 
for q in (5,10,20): show(f'without its best {q} days',k[q:])
# random direction per day, same timing, costs unchanged
base=pay(P,0,0); fee=base-pay(P)
z=[(base*rng.choice([-1,1],len(P))[:,None]-fee).mean() for _ in range(5000)]
print('random directions as good or better:',np.mean(np.array(z)>=m.mean()))
yr=S[use].year.to_numpy()
