#!/usr/bin/env python3
"""Run the e021 single-process, paired, cold cross-dictionary ORDER BY study."""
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
ARMS = ("resume32", "restart32", "decode32", "decode12")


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
    if (len(raw) != reps or any(r["verified_rows"] != n for r in rows)
            or any(not math.isfinite(x) or x <= 0 for x in raw)
            or len(rows) != reps + len(groups)*(4*reps+1)):
        raise RuntimeError("invalid repetitions, timing or row count")
    summary = []
    for g in groups:
        records = [r for r in rows if r.get("G") == g]
        [meta] = [r for r in records if "sum_V" in r]
        if not (0 < meta["sum_V"] <= 16384*g and 0 <= meta["copied_prefix_bytes"] <= 32*n
                and 0 <= meta["short_rows"] <= meta["prefix_exhausted_rows"] <= n
                and 0 <= meta["within_token_rows"] <= n - meta["prefix_exhausted_rows"]
                and 0 <= meta["adjacent_32b_ties"] < n):
            raise RuntimeError(f"invalid column for G={g}")
        out = {**meta, "col_mib": (meta["payload_bytes"] + meta["dict_bytes"]) / 2**20}
        for idx, arm in enumerate(ARMS):
            trials = sorted((r for r in records if r.get("arm") == arm), key=lambda r: r["trial"])
            if [r["trial"] for r in trials] != list(range(reps)):
                raise RuntimeError(f"incomplete trials {g}/{arm}")
            for row in trials:
                if ((row["trial"] + row["pos"]) % 4 != idx or row["sort_ms"] <= 0 or row["prep_ms"] < 0
                        or not 0 <= row["key_ms"] <= row["sort_ms"]):
                    raise RuntimeError(f"bad rotating trial for G={g}/{arm}")
                if not math.isclose(row["cold_ms"], row["prep_ms"]+row["sort_ms"], rel_tol=1e-7):
                    raise RuntimeError("timing mismatch")
                parts = ("keys", "bins", "parts", "sample", "offset", "output", "decoded")
                if (row["entry_bytes"] != (16 if arm == "decode12" else 40)
                        or row["keys_bytes"] != row["entry_bytes"] * n
                        or row["output_bytes"] != n*4
                        or (row["decoded_bytes"] > 0) != arm.startswith("decode")
                        or row["extra_bytes"] != sum(row[k+"_bytes"] for k in parts)):
                    raise RuntimeError("memory accounting mismatch")
            out[arm] = {metric: statistics.median(t[metric] for t in trials)
                        for metric in ("prep_ms", "key_ms", "sort_ms", "cold_ms")}
            out[arm]["cold_trials_ms"] = [t["cold_ms"] for t in trials]
            out[arm]["extra_mib"] = max(t["extra_bytes"] for t in trials) / 2**20
            out[arm]["with_input_mib"] = out["col_mib"] + out[arm]["extra_mib"]
        for arm in ARMS[1:]:
            out[arm + "_over_resume"] = out[arm]["cold_ms"] / out["resume32"]["cold_ms"]
        summary.append(out)
    return {"raw_sort_median_ms": statistics.median(raw), "configs": summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--binary", type=Path, default=ROOT / ("lex_token_e021.exe" if sys.platform == "win32" else "lex_token_e021"))
    args = parser.parse_args()
    n, threads, groups = ((100000, 4, [5, 20]) if args.smoke_only else
                          (5000000, 16, [20, 50, 200, 1000]))
    reps = 4
    binary = args.binary.resolve()
    check = subprocess.check_output([str(binary), "--self-test"], text=True)
    if json.loads(check.splitlines()[-1]) != {"self_test": "PASS", "negative_controls": 3}:
        raise RuntimeError("self test failed")
    blocks, sources = read_input(args.data, n)
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block)
    cmd = [str(binary), str(threads), str(reps), *map(str, groups)]
    print(f"e021 self-test PASS, n={n} threads={threads} groups={groups}", flush=True)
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
    report = {"experiment": "vldb27_lex_order_token_e021", "smoke": args.smoke_only,
              "sources": sources, "column_sha256": digest.hexdigest(), "n": n, "threads": threads,
              "reps": reps, "max_vocab": 16384, "sample_cap": 50000, "wall_s": time.perf_counter()-t0,
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256((ROOT / "lex_token_e021.cpp").read_bytes()).hexdigest(),
              "metric": "Median trial wall time from compressed groups to complete (value, row_id) permutation. Setup includes full decode on both decode arms. Sort includes key extraction. Offline ingestion and checks excluded.",
              "memory": "extra_mib sums decoded bytes, sort vector capacities, ID output and all worker parts at reserved capacity. It is a structural upper bound for these arrays, excluding allocator overhead, thread stacks, ingest and verifier. with_input_mib includes the compressed groups.",
              "prefix_bytes": 32, "self_test": json.loads(check.splitlines()[-1]),
              "trial_records": rows, **summarize(rows, groups, n, reps)}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("e021 PASS", args.out, flush=True)


if __name__ == "__main__":
    main()
