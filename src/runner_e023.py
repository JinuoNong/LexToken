"""CPU benchmark. Run from a disposable work directory with the compiled binary."""
import argparse
import json
import math
import os
import statistics
import numpy as np
import struct
import subprocess
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--data', type=Path, default=Path('./clickbench'))
    ap.add_argument('--serial', action='store_true', help='Use one CPU thread for the comparison')
    args = ap.parse_args()
    n, threads, runs = (50000, 4, 3) if args.smoke_only else (5000000, 16, 9)
    if args.serial:
        threads = 1
    shards = sorted(args.data.glob('hits_*.parquet'), key=lambda f: int(f.stem.split('_')[-1]))
    cols = {k: [] for k in ['Referer','URL','UserID','EventTime','WatchID']}
    used = 0
    for f in shards:
        if used >= n:
            break
        tab = pq.read_table(f, columns=list(cols), use_threads=False).slice(0,n-used)
        for k in cols:
            if k in ['Referer', 'URL']:
                a = pc.fill_null(tab[k].cast(pa.large_binary()), b'')
            else:
                a = tab[k]
                if a.null_count:
                    raise ValueError('null ordering key')
            cols[k].append(a.combine_chunks())
        used += len(tab)
    if used != n:
        raise ValueError(('wrong data size', used))
    with tempfile.TemporaryDirectory(dir=os.getcwd(),prefix='_tmp_cols_') as folder:
        paths = []
        u,t,w = [pa.concat_arrays(cols[k]).to_numpy() for k in ('UserID','EventTime','WatchID')]
        take = np.lexsort((np.arange(n),w,t,u))
        u = u[take]
        starts = np.r_[True,u[:-1]!=u[1:]]
        row = np.arange(n)
        depth = np.minimum(16,row-np.maximum.accumulate(np.where(starts,row,0))).astype('uint8')
        for k in ('Referer','URL'):
            a = pc.take(pa.concat_arrays(cols[k]),pa.array(take))
            path = Path(folder) / k
            paths.append(str(path))
            with path.open('wb') as out:
                out.write(struct.pack('<I',n))
                for buf in a.buffers()[1:]:
                    out.write(memoryview(buf))
        path = Path(folder) / 'depth'
        path.write_bytes(depth.tobytes())
        raw = subprocess.check_output(['./lex_token_e023',*paths,str(path),str(threads),str(runs)])
    result = json.loads(raw)
    if result['n'] != n or result['errors'] or len(result['counts']) != 16:
        raise ValueError('cardinality or parity')
    result['users'] = int(starts.sum())
    for q,(pairs,ties) in enumerate(result['counts'],1):
        if pairs!=int(np.minimum(depth,q).sum()) or not 0 <= ties <= pairs:
            raise ValueError('partition mismatch')
    for arm in ['direct','head2','two','head8']:
        times = result[arm]['cumulative_ms']
        if len(times)!=runs or any(len(row)!=16 or not all(math.isfinite(t) and t>prev
                    for t,prev in zip(row,[0]+row)) for row in times):
            raise ValueError(arm)
        result[arm]['median_ms'] = [statistics.median(t) for t in zip(*times)]
        print(arm,result[arm]['median_ms'])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

if __name__ == '__main__':
    main()
