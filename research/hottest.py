"""成交最热的股票：每次买入成交额最大的 n 只。用法：python research/hottest.py（先运行 borrowed.py 生成行情缓存）

成交额取前 21 个交易日平均，只从当时的成分股里选；不收资金费，单边成本 0.07%。
"""
import borrowed as b, numpy as np, pandas as pd
C=b.C.ffill().values; R=np.nan_to_num(b.C.ffill().pct_change(fill_method=None).values); q=b.QQQ.pct_change().fillna(0); V=b.T["dollars"].astype(float).rolling(21).mean().values
N=b.inside(b.NDX); S=b.inside([x|y for x,y in zip(b.SPX,b.NDX)]); D=b.DAYS; mt=lambda d:(1+d).groupby(d.index.str[:7]).prod()-1
def run(pool=N,n=10,every=1,shift=0,drop=(),f=None):
    """every: months between rebalances"""
    k=np.ones(len(b.NAMES),bool); k[[b.AT[s] for s in drop]]=False; w=np.zeros(C.shape[1]); out=[]; m=0; pts=[t for t in range(b.FIRST,len(D)-1) if D[t][:7]!=D[t-1][:7]]; pts={t+shift for t in pts[::every]}; tn=0
    for t in range(b.FIRST,len(D)-1):
        fee=0
        if t in pts:
            x=np.where(pool[t-1]&k&np.isfinite(C[t]),np.nan_to_num(V[t-1]),-1); g=np.zeros(len(w)); g[np.argsort(-x)[:n]]=1/n; fee=.0007*abs(g-w).sum(); tn+=abs(g-w).sum(); w=g; global last; last=[b.NAMES[i] for i in np.argsort(-x)[:n]]
        G=w@R[t+1]-fee; out.append(G); w=w*(1+R[t+1])/(1+G)
    return pd.Series(out,D[b.FIRST+1:]),tn/len(out)*252
def show(name,x):
    d,tn=x; s=lambda z:z.mean()/z.std()*252**.5; e=(1+d).cumprod(); g=mt(d)-mt(q[d.index]); a=lambda z:(1+z).prod()**(252/len(z))-1; h=d.index<'2019'; print('%-26s 年化 %.1f%% 回撤 %.0f%% 夏普 %.2f | 前 %.1f%%/%.2f 后 %.1f%%/%.2f | 对QQQ月超额 t %.1f (前%.1f 后%.1f) 换手%.1f'%(name,100*a(d),100*(e/e.cummax()-1).min(),s(d),100*a(d[h]),s(d[h]),100*a(d[~h]),s(d[~h]),*[z.mean()/z.std()*len(z)**.5 for z in (g,g[g.index<'2019'],g[g.index>='2019'])],tn))
Q=q[D[b.FIRST+1]:]; show('QQQ',(Q,0)); show('纳指 最热10 每月',run()); print('现在',last)
for n in (3,5,20): show(f'最热{n}',run(n=n))
for e in (3,6,12): show(f'最热10 每{e}个月换',run(every=e))
for s in (4,8,12,16): show(f'最热10 推后{s}天',run(shift=s))
show('标普+纳指 最热10',run(pool=S)); show('标普+纳指 最热20',run(pool=S,n=20))
show('去掉 NVDA TSLA',run(drop=('NVDA','TSLA'))); show('再去掉 AAPL AMD META',run(drop=('NVDA','TSLA','AAPL','AMD','META')))
r,_=run(); y=(1+r).groupby(r.index.str[:4]).prod()-1; z=(1+Q).groupby(Q.index.str[:4]).prod()-1; print('逐年 最热/QQQ',{k:f'{100*y[k]:.0f}/{100*z[k]:.0f}' for k in y.index})
