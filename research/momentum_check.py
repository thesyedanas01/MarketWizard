# Published rules, no tuning. Primary: noise area + VWAP stop (Zarattini et al.). Secondary: last half hour (Baltussen et al.)
import sys; sys.path.insert(0,'src')  # run from the repository folder: python research/momentum_check.py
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
def run(day):
    out=np.zeros((3,)); gross=np.zeros(3); trades=np.zeros(3); L=np.zeros(3);
    for a in range(3):
        U=max(op[day,a],prev[day,a])*(1+sig[day,:,a]); D=min(op[day,a],prev[day,a])*(1-sig[day,:,a])
        pos=0;pnl=0;turn=0;side=np.zeros(2)
        for j,t in enumerate(half):
            p=c[day,t,a]; w=vw[day,t,a]
            new=1 if p>max(U[t],w) else -1 if p<min(D[t],w) else 0
            nxt=o[day,half[j+1]+1,a] if j+1<len(half) else c[day,-1,a]
            turn+=abs(new-pos); trades[a]+=(new!=0 and new!=pos)
            x=new*(nxt-o[day,t+1,a]); pnl+=x
            pos=new
        turn+=abs(pos)
        gross[a]=pnl/op[day,a]; out[a]=(pnl-turn*cost[a])/op[day,a]
    return out,gross,trades
R=[run(d) for d in use]; net=np.array([r[0] for r in R]); gr=np.array([r[1] for r in R]); T=np.array([r[2] for r in R])
yr=S[use].year.to_numpy(); rng=np.random.default_rng(0)
def line(name,x):
    b=x[rng.integers(0,len(x),(4000,len(x)))].mean(1); lo,hi=np.percentile(b,[2.5,97.5]); eq=np.cumsum(x)
    print(f"{name:34s} bp/day {x.mean()*1e4:+.2f} ({lo*1e4:+.2f} to {hi*1e4:+.2f})  yr {x.mean()*252:+.1%}  Sharpe {x.mean()/x.std()*252**.5:+.2f}  maxDD {(np.maximum.accumulate(eq)-eq).max():.1%}  days>0 {(x>0).mean():.0%}")
lev=np.minimum(4,.02/sd[use])
print(len(use),'days; trades/day per index',T.mean(0).round(2))
line('PRIMARY net, equal weight',net.mean(1)); line('  gross',gr.mean(1))
for a,nm in enumerate(('NQ','ES','YM')): line('  net '+nm,net[:,a])
line('  net, volatility sized',(net*lev).mean(1))
bh=(c[use][:,-1]-op[use])/op[use]-2*cost/op[use]; line('always long 9:30-16:00',bh.mean(1))
print('corr with index day move',np.corrcoef(net.mean(1),bh.mean(1))[0,1].round(2))
for y in range(2017,2024): line(f'  {y}',net.mean(1)[yr==y])
x=net.mean(1); k=np.sort(x)[::-1]; print('share of total from best 5% days',(k[:len(k)//20].sum()/x.sum()).round(2))
# secondary
e=o[use][:,360]; s=np.sign(c[use][:,359]/prev[use]-1); q=s*(c[use][:,-1]-e)/op[use]
line('SECONDARY last 30m net',(q-2*cost/op[use]).mean(1)); line('  gross',q.mean(1))
