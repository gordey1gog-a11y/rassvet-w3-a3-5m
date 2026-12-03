import re, zipfile
import numpy as np
import pandas as pd
SEAL=1763164799999
FIELDS = ['open_time','open','high','low','close','volume','close_time','quote_volume','trades','taker_buy_volume','taker_buy_quote','ignore']
BASE = ['open','high','low','close','volume','quote_volume','trades','taker_buy_volume','taker_buy_quote']

def sealed_period(p):
    return bool(re.fullmatch(r'\d{4}-\d{2}(-\d{2})?',p)) and (p[:7]<'2025-11' or (len(p)==10 and '2025-11-01'<=p<='2025-11-14'))

def iter_minutes(path,period):
    assert sealed_period(period)
    last=-1
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as stream:
        for chunk in pd.read_csv(stream,header=None,names=FIELDS,chunksize=8192,low_memory=False):
            times=pd.to_numeric(chunk.open_time,errors='coerce')
            if times.isna().any():
                assert last<0 and times.isna().sum()==1 and times.isna().iloc[0]
                assert chunk.open_time.iloc[0] in ('open_time','open time')
            raw=chunk.loc[times.notna()].apply(pd.to_numeric)
            if raw.empty: continue
            assert raw.close_time.max()<=SEAL
            assert (raw.close_time==raw.open_time+59999).all() and (raw.open_time%60000==0).all()
            assert raw.open_time.is_unique and raw.open_time.is_monotonic_increasing and raw.open_time.iloc[0]>last
            last=raw.open_time.iloc[-1]
            yield raw

def aggregate_minutes(raw):
    bucket=(raw.open_time//300000)*300000+299999
    grouped=raw.groupby(bucket)
    bars=grouped.agg(dict(zip(BASE,['first','max','min','last','sum','sum','sum','sum','sum'])))
    ok=grouped[BASE].count().eq(5).all(axis=1)
    bars=bars.loc[ok]
    bars.index=bars.index.astype('int64').rename('ts')
    # One-minute burst relative to preceding closed minutes, carried across partitions downstream.
    bars['peak_minute_quote']=grouped.quote_volume.max().reindex(bars.index)
    bars['last_minute_flow']=((2*raw.taker_buy_volume-raw.volume)/raw.volume.replace(0,np.nan)).groupby(bucket).last().reindex(bars.index)
    bars['peak_buy_minute']=((2*raw.taker_buy_quote-raw.quote_volume)).groupby(bucket).max().reindex(bars.index)
    bars['peak_sell_minute']=(-(2*raw.taker_buy_quote-raw.quote_volume)).groupby(bucket).max().reindex(bars.index)
    return bars

def read_bars(path,period):
    carry=None
    bars=[]
    for block in iter_minutes(path,period):
        if carry is not None: block=pd.concat([carry,block],ignore_index=True)
        last=block.open_time.iloc[-1]//300000
        mask=block.open_time//300000==last
        carry=block.loc[mask]
        if (~mask).any(): bars.append(aggregate_minutes(block.loc[~mask]))
    if carry is not None: bars.append(aggregate_minutes(carry))
    if not bars:return pd.DataFrame(columns=BASE,index=pd.Index([],name='ts',dtype='int64'))
    return pd.concat(bars)

