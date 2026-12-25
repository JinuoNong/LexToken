"""CPU benchmark. Run from a disposable work directory with the compiled binary."""
import argparse
import json
import math
import os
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
    args = ap.parse_args()
    n, threads, runs = (50000, 4, 3) if args.smoke_only else (5000000, 16, 9)
    shards = sorted(args.data.glob('hits_*.parquet'), key=lambda f: int(f.stem.split('_')[-1]))
    cols = {'Referer': [], 'URL': []}
    used = 0
    for f in shards:
        if used >= n:
            break
        tab = pq.read_table(f, columns=list(cols), use_threads=False).slice(0,n-used)
        for k in cols:
            cols[k].append(pc.fill_null(tab[k].cast(pa.large_binary()), b'').combine_chunks())
        used += len(tab)
    if used != n:
        raise ValueError(('wrong data size', used))
    with tempfile.TemporaryDirectory(dir=os.getcwd(),prefix='_tmp_cols_') as folder:
        paths = []
        for k, parts in cols.items():
            a = pa.concat_arrays(parts)
            path = Path(folder) / k
            paths.append(str(path))
            with path.open('wb') as out:
                out.write(struct.pack('<I',n))
                for buf in a.buffers()[1:]:
                    out.write(memoryview(buf))
        raw = subprocess.check_output(['./lex_token_e020',*paths,str(threads),str(runs)])
    result = json.loads(raw)
    for field in ['native','resegmented']:
        d = result[field]
        if d['n'] != n or d['errors'] or d['strict_prefix_pairs'] <= 0:
            raise ValueError(field)
        if field == 'resegmented' and d['equal'] != n:
            raise ValueError('mismatch')
        for arm in ['direct','five','two','residual']:
            for stage in ['build','scan','total']:
                times = d[arm][stage+'_trials']
                if len(times)!=runs or not all(math.isfinite(t) and t>=0 for t in times):
                    raise ValueError((field,arm,stage))
            print(field,arm,d[arm]['bytes'],d[arm]['build_ms'],d[arm]['scan_ms'],d[arm]['total_ms'])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

if __name__ == '__main__':
    main()
