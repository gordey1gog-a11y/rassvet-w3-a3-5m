"""Publish listing-wide turns and compact execution inputs before the full fingerprints."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from source import SEAL
from labels_only import label
from structural import indicators,calendar_levels
from profile_turns import named
from prefix_verify import verify
def main(sym):
    inputs=named(sym,'bars')
    assert inputs
    df=pd.concat([pd.read_parquet(p) for p in inputs.values()]).sort_index()
    pre=Path('prefix')/f'{sym}_2019.parquet'
    if pre.exists():
        d=pd.read_parquet(pre)
        verify(sym,d)
        df=pd.concat([d.set_index('ts'),df]).sort_index()
    assert df.index.is_unique and df.index.max()<=SEAL
    dest=Path('base')/sym
    dest.mkdir(parents=True,exist_ok=True)
    t=label(df.reset_index(),sym)
    t.to_parquet(dest/f'{sym}_turns.parquet',index=False,compression='zstd')
    d=pd.to_datetime(df.index,unit='ms',utc=True)
    groups=[indicators(g) for _,g in df.groupby(df.index.to_series().diff().ne(300000).cumsum())]
    econ=pd.concat(groups).join(calendar_levels(df))
    for yr,g in econ.groupby(d.year):
        g.to_parquet(dest/f'{sym}_{yr}_structure.parquet',compression='zstd')
    t['year']=pd.to_datetime(t.pivot_ts,unit='ms',utc=True).dt.year
    t['hour_utc']=pd.to_datetime(t.pivot_ts,unit='ms',utc=True).dt.hour
    cols=['coin','year','threshold_kind','threshold_value']
    completed=t[t.leg_bp.notna()]
    st=completed.groupby(cols).agg(turns=('leg_bp','size'),leg_p10_bp=('leg_bp',lambda x:x.quantile(.1)),leg_p50_bp=('leg_bp','median'),leg_p90_bp=('leg_bp',lambda x:x.quantile(.9)),duration_p10_min=('duration_min',lambda x:x.quantile(.1)),duration_p50_min=('duration_min','median'),duration_p90_min=('duration_min',lambda x:x.quantile(.9)),pullback_p50_bp=('max_pullback_bp','median'),pullback_p90_bp=('max_pullback_bp',lambda x:x.quantile(.9)),pullback_runs_p50=('pullback_runs','median')).reset_index()
    days=pd.Series(d.year).value_counts()/288
    st['observed_day_equivalents']=st.year.map(days)
    st['turns_per_observed_day']=st.turns/st.observed_day_equivalents
    st.to_csv(dest/f'{sym}_stats.csv',index=False)
    completed.groupby(cols+['hour_utc']).size().rename('n').to_csv(dest/f'{sym}_hours.csv')
    print(sym,'complete bars',len(df),'all turn labels',len(t),'closed legs',len(completed),flush=True)
if __name__=='__main__':main(sys.argv[1])
