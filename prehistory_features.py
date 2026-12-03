"""Close-clock catalogue and canonical factors for public 2019 listing prefixes."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from source import iter_minutes
from canonical_factors import shared_factors
from runner import URL,fetch
import study_fast
def run(sym):
    native=Path('prefix')/f'{sym}_2019.parquet'
    if not native.exists():return
    prefix=pd.read_parquet(native).set_index('ts').sort_index()
    early=Path('input/prehistory')
    early.mkdir(exist_ok=True,parents=True)
    tag=early/f'{sym}_2019'
    prefix.to_parquet(str(tag)+'_bars.parquet',compression='zstd')
    bar=prefix.copy()
    bar.index=pd.to_datetime(bar.index+1,unit='ms',utc=True)
    ctx={}
    for peer,name in [('BTCUSDT','btc'),('ETHUSDT','eth')]:
        other=pd.read_parquet(Path('prefix')/f'{peer}_2019.parquet').set_index('ts').close
        other.index=pd.to_datetime(other.index+1,unit='ms',utc=True)
        ctx[name]=other
    feat=study_fast.feature_frame(bar,'5m',context=ctx,sample_index=bar.index)
    feat=feat.drop(columns=['F_5m__CVD__segment_base'],errors='ignore')
    delta=2*bar.taker_buy_volume-bar.volume
    for n in (12,72,288):
        feat[f'F_5m__CVD__window{n}']=delta.groupby(bar.index.to_series().diff().ne(pd.Timedelta(minutes=5)).cumsum()).transform(lambda x:x.rolling(n).sum()).astype('float32')
    feat.index=prefix.index
    feat.dropna(axis=1,how='all').to_parquet(str(tag)+'_features.parquet',compression='zstd')
    first=pd.to_datetime(prefix.index[0],unit='ms',utc=True).floor('D')
    last=pd.Timestamp('2019-12-31',tz='UTC')
    blocks=[];records=[]
    for date in pd.date_range(first,last):
        per=str(date.date());name=f'{sym}-1m-{per}.zip'
        path=early/name;ck=path.with_suffix('.sha256')
        url=f'{URL}/daily/klines/{sym}/1m/{name}'
        if not fetch(url+'.CHECKSUM',ck,True):
            records.append((per,'official_day_absent',0));continue
        fetch(url,path,False)
        with path.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==ck.read_text().split()[0].lower()
        day=[]
        for raw in iter_minutes(path,per):
            df=raw[['close_time','close','high','low','volume','quote_volume']].copy()
            df.index=pd.to_datetime(df.pop('close_time'),unit='ms',utc=True)
            day.append(df)
        path.unlink();ck.unlink()
        if day:
            d=pd.concat(day);blocks.append(d);records.append((per,'checksummed',len(d)))
    pd.DataFrame(records,columns=['date','status','minutes']).to_csv(str(tag)+'_days.csv',index=False)
    if blocks:
        raw=pd.concat(blocks).sort_index()
        assert raw.index.is_unique
        parts=[]
        for _,g in raw.groupby(raw.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum()):
            if len(g)>=2:parts.append(shared_factors(g))
        out=pd.concat(parts)
        out=out.reindex(pd.to_datetime(prefix.index,unit='ms',utc=True))
        out.index=prefix.index
        out.columns=['F_5m__'+c for c in out]
    else:out=pd.DataFrame(index=prefix.index)
    out.astype('float32').to_parquet(str(tag)+'_canonical.parquet',compression='zstd')
    print(sym,'2019 catalogue features',len(feat.columns),'official minute days',len(blocks),flush=True)

if __name__=='__main__':
    import sys
    run(sys.argv[1])
