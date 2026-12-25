#!/usr/bin/env python3
"""Run the e019 single-process, paired, cold cross-dictionary ORDER BY study."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = Path("./clickbench")
ARMS = ("direct", "decode", "tree", "early")


def read_input(data, n):
    chunks, sources = [], []
    left = n
    for path in sorted(data.glob("hits_*.parquet"), key=lambda p: int(p.stem.split("_")[-1])):
        if not left:
            break
        arr = pq.ParquetFile(path).read(columns=["URL"])["URL"].slice(0, left)
        chunks.append(pc.fill_null(arr.combine_chunks().cast(pa.large_binary()), b""))
        sources.append({"file": path.name, "rows": len(arr), "nulls": arr.null_count})
        left -= len(arr)
    if left:
        raise RuntimeError(f"ClickBench is missing {left} rows")
    col = pa.chunked_array(chunks).combine_chunks()
    _, offsets, payload = col.buffers()
    if col.offset or np.frombuffer(offsets, dtype="<u8", count=n+1)[-1] != payload.size:
        raise RuntimeError("bad contiguous byte column")
    return [struct.pack("<I", n), memoryview(offsets), memoryview(payload)], sources


def summarize(rows, groups, n, reps):
    raw = [r["raw_sort_ms"] for r in rows if "raw_sort_ms" in r]
    if len(raw) != reps or any(r.get("verified_rows", n) != n for r in rows):
        raise RuntimeError("raw repetition or row count mismatch")
    summary = []
    for g in groups:
        records = [r for r in rows if r.get("G") == g]
        [meta] = [r for r in records if "U" in r]
        if not (0 < meta["U"] <= meta["sum_V"] <= 16384*g and meta["union_maps_equal"]):
            raise RuntimeError(f"invalid union for G={g}")
        out = {**meta, "col_mib": (meta["payload_bytes"] + meta["dict_bytes"]) / 2**20,
               "aux_mib": meta["aux_bytes"] / 2**20}
        for arm in ARMS:
            trials = sorted((r for r in records if r.get("arm") == arm), key=lambda r: r["trial"])
            if [r["trial"] for r in trials] != list(range(reps)):
                raise RuntimeError(f"incomplete trials {g}/{arm}")
            for row in trials:
                if row["verified_rows"] != n or row["sort_ms"] <= 0 or row["prep_ms"] < 0:
                    raise RuntimeError("bad trial")
                if not math.isclose(row["cold_ms"], row["prep_ms"]+row["sort_ms"], rel_tol=1e-7):
                    raise RuntimeError("timing mismatch")
            out[arm] = {metric: statistics.median(t[metric] for t in trials)
                        for metric in ("prep_ms", "sort_ms", "cold_ms")}
            out[arm]["cold_trials_ms"] = [t["cold_ms"] for t in trials]
        summary.append(out)
    return {"raw_sort_median_ms": statistics.median(raw), "configs": summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--binary", type=Path, default=ROOT / ("lex_token_e019.exe" if sys.platform == "win32" else "lex_token_e019"))
    args = parser.parse_args()
    n, threads, groups = ((100000, 4, [5, 20]) if args.smoke_only else
                          (5000000, 16, [20, 50, 100, 200, 500, 1000]))
    reps = 4
    binary = args.binary.resolve()
    check = subprocess.check_output([str(binary), "--self-test"], text=True)
    if json.loads(check.splitlines()[-1])["self_test"] != "PASS":
        raise RuntimeError("self test failed")
    blocks, sources = read_input(args.data, n)
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block)
    cmd = [str(binary), str(threads), str(reps), *map(str, groups)]
    print(f"e019 self-test PASS, n={n} threads={threads} groups={groups}", flush=True)
    t0 = time.perf_counter()
    rows = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for block in blocks:
                stream.write(block)
        for line in proc.stdout:
            print(line.decode().strip(), flush=True)
            rows.append(json.loads(line))
        if proc.wait():
            raise RuntimeError(f"experiment failed with exit code {proc.returncode}")
    report = {"experiment": "vldb27_lex_order_token_e019", "smoke": args.smoke_only,
              "sources": sources, "column_sha256": digest.hexdigest(), "n": n, "threads": threads,
              "reps": reps, "max_vocab": 16384, "sample_cap": 50000, "wall_s": time.perf_counter()-t0,
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256((ROOT / "lex_token_e019.cpp").read_bytes()).hexdigest(),
              "metric": "Median trial wall time from compressed groups to complete (value, row_id) permutation. Timed setup includes full decode or union. Offline ingestion and checks excluded.",
              "trial_records": rows, **summarize(rows, groups, n, reps)}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("e019 PASS", args.out, flush=True)


if __name__ == "__main__":
    main()
