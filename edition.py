"""Second edition: native minute factors and verified compact price/funding inputs."""
import csv
import hashlib
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import runner
from source import FIELDS, SEAL
from canonical_factors import shared_factors
archive_original=runner.archived
def minute_frame(path):
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as h:
        df=pd.read_csv(h,header=None,names=FIELDS,low_memory=False)
    vals=pd.to_numeric(df.open_time,errors='coerce')
    if vals.isna().any(): assert vals.isna().sum()==1 and vals.isna().iloc[0]
    df=df.loc[vals.notna(),['close_time','close','high','low','volume','quote_volume']].apply(pd.to_numeric)
    assert df.close_time.max()<=SEAL
    df.index=pd.to_datetime(df.pop('close_time'),unit='ms',utc=True)
    return df
def main(sym,year,scope):
    runner.OUT.mkdir(exist_ok=True)
    runner.CACHE.mkdir(exist_ok=True)
    selected=pd.read_csv('archives.csv',dtype=str)
    chosen=selected[(selected.symbol==sym)&(selected.period.str[:4]==str(year))]
    months=chosen[chosen.layer=='klines'].period.tolist()
    if not months: raise ValueError(f'No input: {sym} {year}')
    previous=selected[(selected.symbol==sym)&(selected.layer=='klines')&(selected.period<months[0])].period.tolist()
    warm=previous[-1:] if previous else []
    # Daily warm-up includes at least one previous complete day; monthly warm-up is bounded.
    state=pd.DataFrame()
    out=[]
    base=[]
    fnd=runner.load_layer(sym,'fundingRate',chosen[chosen.layer=='fundingRate'].period)
    supplement=pd.read_csv('settled_nov.csv')
    supplement=supplement[(supplement.symbol==sym)&(supplement.status=='OK')].rename(columns={'fundingTime':'ts','fundingRate':'rate'}).set_index('ts')
    if year==2025 and len(supplement): fnd=pd.concat([fnd,supplement[['rate']]]).sort_index()
    ledger=None if fnd.empty else pd.Series(fnd.rate.to_numpy(),index=pd.to_datetime(fnd.index,unit='ms',utc=True))
    for p in warm+months:
        assert runner.sealed_period(p)
        mode='monthly' if len(p)==7 else 'daily'
        name=f'{sym}-1m-{p}.zip'
        url=f'{runner.URL}/{mode}/klines/{sym}/1m/{name}'
        path=runner.CACHE/name
        ck=path.with_suffix('.sha256')
        runner.fetch(url+'.CHECKSUM',ck,False)
        runner.fetch(url,path,False)
        with path.open('rb') as h: assert hashlib.file_digest(h,'sha256').hexdigest()==ck.read_text().split()[0].lower()
        df=minute_frame(path)
        bars=runner.read_bars(path,p)
        path.unlink()
        ck.unlink()
        if p in months:
            raw=pd.concat([state,df])
            assert raw.index.is_unique and raw.index.is_monotonic_increasing
            facts=shared_factors(raw,settlements=ledger)
            facts=facts.reindex(pd.to_datetime(bars.index,unit='ms',utc=True))
            facts.index=bars.index
            facts.columns=['F_5m__'+k for k in facts]
            out.append(facts.astype('float32'))
            base.append(bars)
        state=df.tail(2880)
    bars=pd.concat(base).sort_index()
    canon=pd.concat(out).sort_index()
    assert bars.index.is_unique and bars.index.max()<=SEAL
    dest=runner.OUT
    for layer,short in [('markPriceKlines','mark'),('indexPriceKlines','index')]:
        dd=runner.load_layer(sym,layer,chosen[chosen.layer==layer].period)
        if len(dd):
            dd[['close']].to_parquet(dest/f'{sym}_{year}_{short}.parquet',compression='zstd')
    if not fnd.empty: fnd.to_parquet(dest/f'{sym}_{year}_settlements.parquet',compression='zstd')
    bars.to_parquet(dest/f'{sym}_{year}_bars.parquet',compression='zstd')
    canon.to_parquet(dest/f'{sym}_{year}_canonical.parquet',compression='zstd')
    if scope=='full': runner.run(sym,year)
    print(sym,year,len(bars),len(canon.columns),scope,flush=True)
if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
