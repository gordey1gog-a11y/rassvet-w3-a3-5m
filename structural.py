import numpy as np
import pandas as pd
def indicators(g):
    high,low,c,v=g.high,g.low,g.close,g.volume
    f=pd.DataFrame(index=g.index)
    ret=c.pct_change(fill_method=None)
    flow=(2*g.taker_buy_volume-v)/v.replace(0,np.nan)
    f['ret_1']=ret*10000
    f['taker_imbalance']=flow
    wick=(high-np.maximum(g.open,c))-(np.minimum(g.open,c)-low)
    f['wick_balance']=wick/(high-low).replace(0,np.nan)
    tr=pd.concat([high-low,(high-c.shift(1)).abs(),(low-c.shift(1)).abs()],axis=1).max(axis=1)
    f['atr_bp']=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/c*10000
    for n in (1,3,10,30):
        f[f'move_{n}']=c.pct_change(n,fill_method=None)*10000
        f[f'volume_{n}']=v.rolling(n).mean()/v.shift(n).rolling(288).mean().replace(0,np.nan)
        f[f'flow_{n}']=(2*g.taker_buy_volume-v).rolling(n).sum()/v.rolling(n).sum().replace(0,np.nan)
    f['burst_1m']=g.peak_minute_quote/g.quote_volume.shift(1).rolling(288).mean().replace(0,np.nan)*5
    f['burst_side_1m']=np.sign(g.peak_buy_minute-g.peak_sell_minute)
    f['pullback_speed_ratio']=(f.move_3.abs()/3)/(f.move_10.shift(3).abs()/10).replace(0,np.nan)
    f['pullback_volume_ratio']=v.rolling(3).mean()/v.shift(3).rolling(10).mean().replace(0,np.nan)
    f['impulse_side']=np.sign(f.move_10.shift(3))
    f['is_pullback']=np.sign(f.move_3)==-f.impulse_side
    for n in (12,72,288):
        upper=high.shift(1).rolling(n).max()
        lower=low.shift(1).rolling(n).min()
        f[f'upper_{n}']=(c/upper-1)*10000
        f[f'lower_{n}']=(c/lower-1)*10000
        f[f'up_sweep_{n}']=(high/upper-1)*10000
        f[f'down_sweep_{n}']=(1-low/lower)*10000
        breakout=np.where(c>upper,1,np.where(c<lower,-1,0))
        f[f'break_{n}']=breakout
        last_boundary=None
        trend=0
        retest=np.zeros(len(c),np.int8)
        retest_level=np.full(len(c),np.nan)
        arrays=(c.to_numpy(),high.to_numpy(),low.to_numpy(),upper.to_numpy(),lower.to_numpy())
        for i,(current,h,l,u,d) in enumerate(zip(*arrays)):
            if trend==1 and l<=last_boundary:
                if current>=last_boundary: retest[i]=1; retest_level[i]=last_boundary
                trend=0
            elif trend==-1 and h>=last_boundary:
                if current<=last_boundary: retest[i]=-1; retest_level[i]=last_boundary
                trend=0
            if breakout[i]:
                trend=int(breakout[i])
                last_boundary=u if trend>0 else d
        f[f'retest_{n}']=retest
        f[f'retest_level_{n}']=retest_level
    f['ret_run']=np.where((ret>0)&(ret.shift(1)>0)&(ret.shift(2)>0),1,
                    np.where((ret<0)&(ret.shift(1)<0)&(ret.shift(2)<0),-1,0))
    f['falling_volume']=(v<v.shift(1))&(v.shift(1)<v.shift(2))
    w=(f.wick_balance*f.ret_run)
    f['growing_terminal_wicks']=(w>w.shift(1))&(w.shift(1)>w.shift(2))
    return f
def calendar_levels(g):
    ts=pd.to_datetime(g.index,unit='ms',utc=True).tz_localize(None)
    extra={}
    for freq,name in [('D','day'),('W-SUN','week'),('M','month'),('Y','year')]:
        per=ts.to_period(freq)
        sums=g.groupby(per).agg(high=('high','max'),low=('low','min'),n=('close','size'))
        needed=((sums.index+1).start_time-sums.index.start_time)/pd.Timedelta(minutes=5)
        sums=sums.loc[sums.n.eq(needed)]
        prev=sums.reindex(per-1)
        for col in ['high','low']:
            extra[f'prior_{name}_{col}_bp']=(g.close.to_numpy()/prev[col].to_numpy()-1)*10000
    return pd.DataFrame(extra,index=g.index)
