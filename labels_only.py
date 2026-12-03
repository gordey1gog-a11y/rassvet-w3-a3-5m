import numpy as np
import pandas as pd
try:
    from numba import njit
except ImportError:
    def njit(f): return f

@njit
def detect(close,cuts):
    count=len(close)
    piv=np.empty(count,np.int64)
    conf=np.empty(count,np.int64)
    direction=np.empty(count,np.int8)
    n=0
    hi=lo=0
    trend=0
    for i in range(1,count):
        if close[i]>=close[hi] and trend>=0: hi=i
        if close[i]<=close[lo] and trend<=0: lo=i
        down=trend>=0 and i>hi and close[i]<=close[hi]*(1-cuts[hi])
        up=trend<=0 and i>lo and close[i]>=close[lo]*(1+cuts[lo])
        if down:
            piv[n]=hi
            conf[n]=i
            direction[n]=-1
            n+=1
            trend=-1
            lo=i
        elif up:
            piv[n]=lo
            conf[n]=i
            direction[n]=1
            n+=1
            trend=1
            hi=i
    return piv[:n],conf[:n],direction[:n]

@njit
def inside(c,p,d,volume):
    retrace=np.zeros(len(p)-1)
    runs=np.zeros(len(p)-1,np.int32)
    bars=np.zeros(len(p)-1,np.int32)
    relvol=np.zeros(len(p)-1)
    for k in range(len(p)-1):
        extreme=c[p[k]]
        last=False
        for i in range(p[k]+1,p[k+1]+1):
            adverse=d[k]*(c[i]-c[i-1])<0
            if adverse:
                bars[k]+=1
                relvol[k]+=volume[i]
                if not last: runs[k]+=1
            last=adverse
            if d[k]*(c[i]-extreme)>0: extreme=c[i]
            retrace[k]=max(retrace[k],d[k]*(1-c[i]/extreme)*10000)
    return retrace,runs,bars,relvol

def label(bars,s):
    out=[]
    for _,g in bars.groupby(bars.ts.diff().ne(300000).cumsum()):
        if len(g)<3: continue
        close=g.close.to_numpy(float)
        ts=g.ts.to_numpy('int64')
        tr=np.maximum(g.high-g.low,np.maximum((g.high-g.close.shift()).abs(),(g.low-g.close.shift()).abs()))
        atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean().to_numpy()/close
        for mode,m in [('fixed',x) for x in (30,60,100,200,400)]+[('atr',x) for x in (1,2,3,5)]:
            cuts=np.full(len(close),m/10000.) if mode=='fixed' else atr*m
            valid=np.flatnonzero(np.isfinite(cuts))
            if not len(valid): continue
            start=valid[0]
            p,c,d=detect(close[start:],cuts[start:])
            p=p+start
            c=c+start
            if not len(p): continue
            pull,nruns,nbars,v=inside(close,p,d,g.volume.to_numpy(float))
            a,b=p[:-1],p[1:]
            frame=pd.DataFrame(dict(coin=s,threshold_kind=mode,threshold_value=m,pivot_ts=ts[a],confirmation_ts=ts[c[:-1]],
                next_pivot_ts=ts[b],label_known_ts=ts[c[1:]],direction=d[:-1],threshold_bp=cuts[a]*10000,
                pivot_price=close[a],confirmation_price=close[c[:-1]],end_price=close[b],
                leg_bp=d[:-1]*(close[b]/close[a]-1)*10000,duration_min=(ts[b]-ts[a])/60000,
                max_pullback_bp=pull,pullback_runs=nruns,adverse_bars=nbars,adverse_volume=v))
            tail=pd.DataFrame([dict(coin=s,threshold_kind=mode,threshold_value=m,pivot_ts=ts[p[-1]],confirmation_ts=ts[c[-1]],next_pivot_ts=pd.NA,label_known_ts=pd.NA,direction=d[-1],threshold_bp=cuts[p[-1]]*10000,pivot_price=close[p[-1]],confirmation_price=close[c[-1]],end_price=np.nan,leg_bp=np.nan,duration_min=np.nan,max_pullback_bp=np.nan,pullback_runs=np.nan,adverse_bars=np.nan,adverse_volume=np.nan)])
            frame=pd.concat([frame,tail],ignore_index=True)
            for k in ['next_pivot_ts','label_known_ts']: frame[k]=frame[k].astype('Int64')
            out.append(frame)
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame()

