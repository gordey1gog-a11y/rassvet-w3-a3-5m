"""Rebuild two seed-fixed rows per coin from truncated raw archives."""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import runner
import source
from canonical_factors import shared_factors
from profile_turns import named
def row(path,at):
    return pq.read_table(path,filters=[('ts','=',at)]).to_pandas().loc[at]
def compare(ref,calc,label,sym,at):
    both=ref.index.union(calc.index)
    a=ref.reindex(both).astype('float32');b=calc.reindex(both).astype('float32')
    eq=(a.eq(b)|(a.isna()&b.isna()))
    return pd.DataFrame({'coin':sym,'source':label,'ts':at,'feature':both,'saved':a.to_numpy(),'recomputed':b.to_numpy(),'exact':eq.to_numpy(),'observed':(a.notna()|b.notna()).to_numpy()})
def run(sym):
    root=Path.cwd()
    bars=named(sym,'bars');cats=named(sym,'features');canon=named(sym,'canonical')
    # The first and second listing halves are sampled independently with a fixed seed.
    ts=np.concatenate([pq.read_table(p,columns=['ts']).column('ts').to_numpy() for yr,p in sorted(bars.items()) if yr>=2020])
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('probe50|'+sym).encode()).digest()[:8],'little'))
    points=[int(rng.choice(chunk)) for chunk in np.array_split(ts,2)]
    manifest=pd.read_csv('archives.csv',dtype=str)
    settled=pd.read_csv('settled_nov.csv')
    raw_iter=source.iter_minutes; original_archived=runner.archived;feature_func=runner.study_features.feature_frame
    results=[]
    for at in points:
        dt=pd.to_datetime(at,unit='ms',utc=True)
        year=dt.year
        if year not in cats:raise ValueError('Missing published feature sample')
        truth=row(cats[year],at)
        truth_native=row(canon[year],at)
        with tempfile.TemporaryDirectory() as temp:
            previous=Path.cwd()
            try:
                work=Path(temp);os.chdir(work)
                keep=manifest[manifest.period.le(str(dt.date()))].copy()
                keep.to_csv('archives.csv',index=False)
                settled[settled.fundingTime.le(at)].to_csv('settled_nov.csv',index=False)
                def truncated(path,period):
                    for raw in raw_iter(path,period):
                        prefix=raw[raw.close_time.le(at)]
                        if len(prefix):yield prefix
                        if len(prefix)<len(raw):break
                source.iter_minutes=truncated
                def clipped(s,layer,period,optional=False):
                    block=original_archived(s,layer,period,optional)
                    return block.loc[block.index<=at] if block is not None else None
                runner.archived=clipped
                def single(df,tf,**kw):
                    kw['sample_index']=pd.DatetimeIndex([pd.to_datetime(at+1,unit='ms',utc=True)])
                    return feature_func(df,tf,**kw)
                runner.study_features.feature_frame=single
                runner.run(sym,year)
                calc=row(Path('output')/f'{sym}_{year}_features.parquet',at)
                results.append(compare(truth,calc,'5m_catalogue',sym,at))
                sel=keep[(keep.symbol==sym)&(keep.layer=='klines')].period.sort_values()
                p0=pd.Timestamp(dt.floor('D')-pd.Timedelta(days=3))
                periods=[p for p in sel if (pd.Timestamp(p,tz='UTC')+(pd.offsets.MonthEnd(0) if len(p)==7 else pd.Timedelta(0)))>=p0]
                blocks=[]
                for p in periods:
                    mode='monthly' if len(p)==7 else 'daily'
                    name=f'{sym}-1m-{p}.zip';path=work/name;check=path.with_suffix('.sha256')
                    url=f'{runner.URL}/{mode}/klines/{sym}/1m/{name}'
                    runner.fetch(url+'.CHECKSUM',check,False);runner.fetch(url,path,False)
                    with path.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==check.read_text().split()[0].lower()
                    for raw in truncated(path,p):
                        df=raw[['close_time','close','high','low','volume','quote_volume']].copy()
                        df.index=pd.to_datetime(df.pop('close_time'),unit='ms',utc=True)
                        blocks.append(df)
                    path.unlink();check.unlink()
                data=pd.concat(blocks)
                fpath=next((x for x in (root/'input').rglob(f'{sym}_{year}_settlements.parquet')),None)
                ledger=None
                if fpath:
                    rates=pd.read_parquet(fpath).rate
                    rates=rates.loc[rates.index<=at]
                    ledger=pd.Series(rates.to_numpy(),index=pd.to_datetime(rates.index,unit='ms',utc=True))
                native=shared_factors(data,settlements=ledger).loc[dt]
                native.index=['F_5m__'+c for c in native.index]
                results.append(compare(truth_native,native,'A2_native_minute',sym,at))
            finally:
                os.chdir(previous)
                source.iter_minutes=raw_iter;runner.archived=original_archived
                runner.study_features.feature_frame=feature_func
        dest=root/'probes'/sym;dest.mkdir(exist_ok=True,parents=True)
        pd.concat(results,ignore_index=True).to_parquet(dest/f'{sym}_prefix.parquet',index=False,compression='zstd')
        print(sym,dt,'comparison rows',len(results[-1])+len(results[-2]),flush=True)
if __name__=='__main__':run(sys.argv[1])
