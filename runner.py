"""Sealed remote feature worker; inputs are public USD-M archives."""
import argparse
import gc
import hashlib
import json
import os
import time
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from source import SEAL, read_bars, sealed_period
import study_fast as study_features

URL='https://data.binance.vision/data/futures/um'
SESSION=requests.Session()
OUT=Path('output')
CACHE=Path('cache')
def fetch(url,dest,optional):
    for attempt in range(5):
        try:
            with SESSION.get(url,timeout=(15,120),stream=True) as resp:
                if resp.status_code==404 and optional: return False
                resp.raise_for_status()
                with dest.open('wb') as h:
                    for part in resp.iter_content(262144): h.write(part)
            return True
        except requests.RequestException:
            if attempt==4: raise
            time.sleep(2**attempt)
def archived(sym,layer,period,optional=False):
    assert sealed_period(period)
    mode='monthly' if len(period)==7 else 'daily'
    name=f"{sym}-{'fundingRate' if layer=='fundingRate' else '1m'}-{period}.zip"
    url='/'.join([URL,mode,layer,sym]+([] if layer=='fundingRate' else ['1m'])+[name])
    path=CACHE/(layer+'_'+name)
    ck=path.with_suffix('.sha256')
    if not fetch(url+'.CHECKSUM',ck,optional): return None
    fetch(url,path,False)
    with path.open('rb') as h:
        assert hashlib.file_digest(h,'sha256').hexdigest()==ck.read_text().split()[0].lower()
    if layer=='fundingRate':
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as h:
            df=pd.read_csv(h).rename(columns={'calc_time':'ts','last_funding_rate':'rate','funding_interval_hours':'hours'}).set_index('ts')
        assert df.empty or df.index.max()<=SEAL
    else:
        df=read_bars(path,period)
    path.unlink()
    ck.unlink()
    return df
def load_layer(sym,layer,periods):
    blocks=[]
    for p in periods:
        df=archived(sym,layer,p)
        if df is not None and not df.empty: blocks.append(df)
    if not blocks: return pd.DataFrame()
    df=pd.concat(blocks).sort_index()
    assert df.index.is_unique and df.index.max()<=SEAL
    return df
def run(sym,year):
    paths=pd.read_csv('archives.csv',dtype=str)
    local=paths[(paths.symbol==sym)&(paths.period.str[:4].isin([str(year-1),str(year)]))]
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    def load(s,layer):
        part=paths[(paths.symbol==s)&(paths.layer==layer)&(paths.period.str[:4].isin([str(year-1),str(year)]))]
        return load_layer(s,layer,part.period)
    bars=load(sym,'klines')
    if bars.empty: raise ValueError(f'No closed bars {sym}/{year}')
    years=pd.to_datetime(bars.index,unit='ms',utc=True).year
    for layer,col in [('markPriceKlines','mark_price'),('indexPriceKlines','index_price')]:
        derived=load(sym,layer)
        if len(derived): bars[col]=derived.close.reindex(bars.index)
    fund=load(sym,'fundingRate')
    supp=pd.read_csv('settled_nov.csv')
    supp=supp[(supp.symbol==sym)&(supp.status=='OK')].rename(columns={'fundingTime':'ts','fundingRate':'rate'}).set_index('ts')
    if year==2025 and len(supp): fund=pd.concat([fund,supp[['rate']]]).sort_index()
    if len(fund):
        assert fund.index.is_unique and fund.index.max()<=SEAL
        aligned=fund.rate.reindex(bars.index,method='ffill',tolerance=8*3600000)
        bars['funding_rate']=aligned
        bars['funding_change']=fund.rate.diff().reindex(bars.index,method='ffill',tolerance=8*3600000)
    context={}
    for s,k in [('BTCUSDT','btc'),('ETHUSDT','eth')]:
        peer=bars if sym==s else load(s,'klines')
        if len(peer):
            srs=peer.close.copy()
            srs.index=pd.to_datetime(srs.index+1,unit='ms',utc=True)
            context[k]=srs
    bars.index=pd.to_datetime(bars.index+1,unit='ms',utc=True)
    use=bars.index[years==year]
    cols=study_features.feature_frame(bars,'5m',context=context,sample_index=use)
    # Exchange close stamps determine the prior period in the local level pass.
    # The legacy right boundary assigns the midnight-ending bar to the new period.
    delta=2*bars.taker_buy_volume-bars.volume
    cols=cols.drop(columns=['F_5m__CVD__segment_base'],errors='ignore')
    for n in (12,72,288):
        cols[f'F_5m__CVD__window{n}']=delta.groupby(bars.index.to_series().diff().ne(pd.Timedelta(minutes=5)).cumsum()).transform(lambda x:x.rolling(n).sum()).reindex(use).astype('float32')
    cols.index=pd.Index((cols.index.as_unit('ms').asi8-1),name='ts')
    assert cols.index.max()<=SEAL
    by_family={}
    for c in cols: by_family.setdefault(c.split('__')[1],[]).append(c)
    rows=[]
    for f,cc in by_family.items():
        valid=cols[cc].notna().any(axis=1)
        n=int(valid.sum())
        rows.append(dict(coin=sym,year=year,family=f,rows_available=n,share_non_null=n/len(valid),
                         first_ts=int(valid.index[valid][0]) if n else None,last_ts=int(valid.index[valid][-1]) if n else None,
                         status='EMPTY' if not n else 'OK' if n==len(valid) else 'PARTIAL'))
    pd.DataFrame(rows).to_csv(OUT/f'{sym}_{year}_coverage.csv',index=False)
    cols.dropna(axis=1,how='all').to_parquet(OUT/f'{sym}_{year}_features.parquet',compression='zstd')
    print(sym,year,len(cols),len(rows),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('coin')
    a.add_argument('year',type=int)
    args=a.parse_args()
    run(args.coin,args.year)
