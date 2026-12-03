"""Build sealed descriptive fingerprints from published annual feature tapes."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from labels_only import label
from source import SEAL
ROOT=Path('input')
OUT=Path('profiles')
DAY=86400000
def named(sym,suffix):
    result={}
    for path in sorted(ROOT.rglob(f'{sym}_*_{suffix}.parquet')):
        yr=int(path.name.split('_')[1]);result[yr]=path
    return result
def controls(bars,t,sym):
    ts=bars.ts.to_numpy('int64')
    month=pd.to_datetime(ts,unit='ms',utc=True).strftime('%Y-%m').to_numpy()
    idx=pd.Index(ts)
    parts=[]
    t=t.copy()
    t['turn_id']=np.arange(len(t),dtype=np.int64)
    t['month']=month[idx.get_indexer(t.confirmation_ts)]
    for (mode,size),family in t.groupby(['threshold_kind','threshold_value']):
        ordinary=~np.isin(ts,np.union1d(family.pivot_ts,family.confirmation_ts))
        for m,g in family.groupby('month'):
            n=len(g);pool=ts[ordinary&(month==m)]
            seed=int.from_bytes(hashlib.sha256(f'A3_5M|{sym}|{mode}|{size}|{m}'.encode()).digest()[:8],'little')
            rng=np.random.default_rng(seed)
            slots=6 if len(pool) else 1
            shape=(n,slots)
            at=np.zeros(shape,np.int64);at[:,0]=g.confirmation_ts
            if len(pool):at[:,1:]=rng.choice(pool,n*5,replace=len(pool)<n*5).reshape(n,5)
            offset=(g.confirmation_ts-g.pivot_ts).to_numpy()[:,None]
            parts.append(pd.DataFrame({'turn_id':np.repeat(g.turn_id.to_numpy(),slots),
                'slot':np.tile(np.arange(slots,dtype=np.int8),n),'decision_ts':at.ravel(),
                'pivot_or_matched_ts':(at-offset).ravel(),'control_pool':len(pool),
                'replacement':len(pool)<5*n}))
    return pd.concat(parts,ignore_index=True)
def source_times(path):
    frame=pq.ParquetFile(path)
    col='ts'
    table=frame.read(columns=[col])
    return np.asarray(table[col].to_numpy(),dtype=np.int64)
def incidence(codes,rows,selected,ng,nb):
    from scipy.sparse import coo_matrix
    use=selected & (rows>=0)
    return coo_matrix((np.ones(int(use.sum()),dtype=np.int32),(codes[use],rows[use])),shape=(ng,nb)).tocsr()
def measure_year(sym,year,t,bars,links,inputs,extra):
    last=min(pd.Timestamp(f'{year+1}-01-01',tz='UTC').value//1000000-1,SEAL)
    first=pd.Timestamp(f'{year}-01-01',tz='UTC').value//1000000
    q=links[(links.turn_id.isin(t.loc[t.confirmation_ts.between(first,last),'turn_id']))].copy()
    if q.empty:return
    q=q.merge(t[['turn_id','threshold_kind','threshold_value','leg_bp']],on='turn_id',how='left')
    observed=q.slot.eq(0).to_numpy()
    reference=q.loc[observed].copy()
    warm=int(min(q.pivot_or_matched_ts.min(),q.decision_ts.min())-30*DAY)
    index=pd.Index(bars.ts[bars.ts.between(warm,last)],name='ts')
    dates=pd.to_datetime(index,unit='ms',utc=True)
    loc=index.get_indexer(q.decision_ts)
    pivot=index.get_indexer(q.pivot_or_matched_ts)
    assert (loc>=0).all()
    bins=pd.cut(q.leg_bp,[-np.inf,30,60,100,200,400,np.inf],right=False,
        labels=['under30','30to60','60to100','100to200','200to400','400plus']).astype('string').fillna('unresolved')
    codes,classes=pd.factorize(q.threshold_kind+'_'+q.threshold_value.astype(str)+'|'+bins,sort=True)
    ng=len(classes)
    weights={(key,bool(group)):incidence(codes,ix,observed if group else ~observed,ng,len(index))
             for key,ix in [('before_confirmation',loc),('before_pivot',pivot)] for group in (True,False)}
    files=[p for yr,items in inputs.items() if yr>=dates.year.min() and yr<=year for p in items]
    schemas={p:set(pq.ParquetFile(p).schema.names) for p in files}
    names=sorted(set(extra.columns).union(*(s-{'ts'} for s in schemas.values())))
    names=[c for c in names if not any(x in c for x in ('__SWING_LOW_LINE__','__TRENDLINE_TOUCHES__'))]
    names=[c for c in names if c not in ('regime','coin','open_time','close_time','source_timestamp')]
    bytes_per=(len(names)+7)//8
    conf_bits=np.zeros((len(reference),bytes_per),np.uint8)
    pivot_bits=np.zeros_like(conf_bits)
    conf_measured=np.zeros_like(conf_bits)
    pivot_measured=np.zeros_like(conf_bits)
    receipt=[];summary=[]
    in_year=(index.to_numpy()>=first)&(index.to_numpy()<=last)
    universe_year=index.to_numpy()[in_year]
    masks={}
    if files:
        for path in ROOT.rglob(f'{sym}_{year}_coverage.csv'):
            for family in pd.read_csv(path).family:
                masks.setdefault(family,np.zeros(len(universe_year),bool))
    registry=pd.read_csv('catalogue_families.csv')
    for family in registry.family:
        masks.setdefault(family,np.zeros(len(universe_year),bool))

    eligible=dates>=pd.to_datetime(bars.ts.min(),unit='ms',utc=True)+pd.Timedelta(days=30)
    for begin in range(0,len(names),24):
        subset=names[begin:begin+24]
        data=extra.reindex(index)[[c for c in subset if c in extra]].copy()
        for p in files:
            cols=[c for c in subset if c in schemas[p]]
            if not cols:continue
            block=pq.read_table(p,columns=['ts',*cols],filters=[('ts','>=',warm),('ts','<=',last)]).to_pandas(ignore_metadata=True).set_index('ts')
            common=index.intersection(block.index)
            for c in cols:
                if c not in data:data[c]=np.nan
                data.loc[common,c]=block.loc[common,c].to_numpy()
        for j,c in enumerate(subset,begin):
            if c not in data:continue
            col=pd.Series(data[c].to_numpy(dtype=float),index=dates)
            family=c.split('__')[1] if c.startswith('F_5m__') else 'SOURCE_'+c
            masks.setdefault(family,np.zeros(len(universe_year),bool))
            masks[family]|=np.isfinite(col.to_numpy()[in_year])
            prior=col.rolling('30D',closed='left',min_periods=2)
            z=((col-prior.mean())/prior.std(ddof=0).replace(0,np.nan)).where(eligible)
            a=z.abs().ge(2).where(z.notna()).astype(float)
            receipt.append([c,int(col.loc[col.index.year==year].notna().sum()),int(z.loc[z.index.year==year].notna().sum())])
            for n in (1,3,10,30):
                v=a.rolling(f'{5*n}min',closed='left',min_periods=1).max().to_numpy()
                for anchor,ix in [('before_confirmation',loc),('before_pivot',pivot)]:
                    flags_matrix=np.column_stack((np.nan_to_num(v),np.isfinite(v))).astype(np.int32)
                    a1,n1=(weights[anchor,True]@flags_matrix).T
                    a0,n0=(weights[anchor,False]@flags_matrix).T
                    summary.extend((sym,year,classes[k],c,n,anchor,a1[k],n1[k],a0[k],n0[k]) for k in range(ng))
                    if n==30:
                        sel=ix[observed]
                        flags=v[np.maximum(sel,0)]
                        valid=(sel>=0)&np.isfinite(flags)
                        hit=valid&(flags==1)
                        bb,mm=(conf_bits,conf_measured) if anchor=='before_confirmation' else (pivot_bits,pivot_measured)
                        bb[:,j//8]|=(hit.astype(np.uint8)<<(j%8))
                        mm[:,j//8]|=(valid.astype(np.uint8)<<(j%8))
    # Fixed binary masks retain every event, including unresolved and all-empty events.
    e=t.set_index('turn_id').loc[reference.turn_id].reset_index()
    for c,values in [('confirmation_abnormal',conf_bits),('pivot_abnormal',pivot_bits),('confirmation_measured',conf_measured),('pivot_measured',pivot_measured)]:
        e[c]=list(map(bytes,values))
    e['dictionary_id']=f'{sym}_{year}'
    dest=OUT/sym;dest.mkdir(exist_ok=True,parents=True)
    tag=f'{sym}_{year}'
    e.to_parquet(dest/(tag+'_explainer.parquet'),index=False,compression='zstd')
    q[['turn_id','slot','decision_ts','pivot_or_matched_ts','control_pool','replacement']].to_parquet(dest/(tag+'_links.parquet'),index=False,compression='zstd')
    (dest/(tag+'_dictionary.json')).write_text(json.dumps(names))
    coverage=[]
    for family,valid in masks.items():
        obs=universe_year[valid]
        coverage.append((sym,year,family,len(obs),len(obs)/len(valid),int(obs[0]) if len(obs) else None,int(obs[-1]) if len(obs) else None,'EMPTY' if not len(obs) else 'OK' if len(obs)==len(valid) else 'PARTIAL'))
    pd.DataFrame(coverage,columns=['coin','year','family','rows_available','share_non_null','first_ts','last_ts','status']).to_csv(dest/(tag+'_coverage.csv'),index=False)
    pd.DataFrame(receipt,columns=['feature','finite','z_finite']).to_csv(dest/(tag+'_observed.csv'),index=False)
    pd.DataFrame(summary,columns=['coin','year','class','factor','window_bars','anchor','turn_abnormal','turn_observed','control_abnormal','control_observed']).to_parquet(dest/(tag+'_frequencies.parquet'),index=False,compression='zstd')
    print(sym,year,'turns',len(e),'links',len(q),'columns',len(names),flush=True)
def run(sym):
    bars_files=named(sym,'bars')
    cats=named(sym,'features');canon=named(sym,'canonical')
    assert set(bars_files)==set(cats)==set(canon),(sym,set(bars_files),set(cats),set(canon))
    bars=pd.concat([pd.read_parquet(p).reset_index() for p in bars_files.values()],ignore_index=True)
    early=Path('prefix')/f'{sym}_2019.parquet'
    if early.exists() and 2019 not in bars_files:
        from prefix_verify import verify
        prefix=pd.read_parquet(early)
        verify(sym,prefix)
        bars=pd.concat([prefix,bars],ignore_index=True)
    bars=bars.sort_values('ts').reset_index(drop=True)
    assert bars.ts.is_unique and bars.ts.max()<=SEAL
    t=label(bars,sym).reset_index(drop=True);t['turn_id']=np.arange(len(t))
    link=controls(bars,t,sym)
    dest=OUT/sym;dest.mkdir(exist_ok=True,parents=True)
    t.to_parquet(dest/(sym+'_turns.parquet'),index=False,compression='zstd')
    from structural import indicators,calendar_levels
    raw=bars.set_index('ts')
    portions=[indicators(g) for _,g in raw.groupby(raw.index.to_series().diff().ne(300000).cumsum())]
    derived=pd.concat(portions).join(calendar_levels(raw))
    dates=pd.to_datetime(raw.index,unit='ms',utc=True)
    derived['hour_utc']=dates.hour
    derived['minute_of_day']=dates.hour*60+dates.minute
    extra=raw.select_dtypes(include='number').join(derived).astype('float32')
    for year,series in extra.groupby(dates.year):
        series.to_parquet(dest/f'{sym}_{year}_structure.parquet',compression='zstd')

    ins={yr:[cats[yr],canon[yr]] for yr in cats}
    for year in sorted(pd.to_datetime(bars.ts,unit='ms',utc=True).dt.year.unique()):
        measure_year(sym,int(year),t,bars,link,ins,extra)
if __name__=='__main__':run(sys.argv[1])
