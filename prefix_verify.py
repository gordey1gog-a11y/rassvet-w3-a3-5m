"""Validate the public listing prefix against an independently checksummed day."""
import hashlib
from pathlib import Path
import numpy as np
from source import read_bars
def verify(sym,df):
    from runner import fetch,URL
    from tempfile import TemporaryDirectory
    period='2019-12-31'
    name=f'{sym}-1m-{period}.zip'
    uri=f'{URL}/daily/klines/{sym}/1m/{name}'
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/name
        checksum=path.with_suffix('.sha256')
        fetch(uri+'.CHECKSUM',checksum,False)
        fetch(uri,path,False)
        with path.open('rb') as h:
            assert hashlib.file_digest(h,'sha256').hexdigest()==checksum.read_text().split()[0].lower()
        check=read_bars(path,period)
    used=df.set_index('ts').loc[check.index]
    assert len(used)==288 and np.array_equal(used[['open','high','low','close']],check[['open','high','low','close']])
    print(sym,'2019 prefix compared to official day:',len(used),flush=True)
