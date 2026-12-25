#!/usr/bin/env python3
import argparse
import ctypes
import glob
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e013.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex13_self_test.argtypes = []
    lib.lex13_self_test.restype = ctypes.c_int
    lib.lex13_abi_version.argtypes = []
    lib.lex13_abi_version.restype = ctypes.c_uint64
    lib.lex13_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lex13_run_json.restype = ctypes.c_void_p
    lib.lex13_free_str.argtypes = [ctypes.c_void_p]
    lib.lex13_free_str.restype = None
    return lib


def sanitize_utf8(arr) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    bin_arr = pc.fill_null(arr.cast(pa.large_binary(), safe=False), b"")
    try:
        return bin_arr.cast(pa.large_string(), safe=True)
    except Exception:
        fixed = [v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else "" for v in bin_arr.to_pylist()]
        return pa.array(fixed, type=pa.large_string())


def extract_arrow_views(cols: list[pa.Array]):
    n = len(cols)
    col_n = (ctypes.c_uint32 * n)()
    col_offs = (c_u64_p * n)()
    col_data = (c_u8_p * n)()
    keepalive = []
    for i, arr in enumerate(cols):
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        arr = arr.cast(pa.large_binary(), safe=False)
        ln = len(arr)
        bufs = arr.buffers()
        offs_np = np.frombuffer(bufs[1], dtype=np.uint64)
        if arr.offset != 0:
            base = offs_np[arr.offset]
            offs_view = np.ascontiguousarray(offs_np[arr.offset : arr.offset + ln + 1] - base, dtype=np.uint64)
            end_b = int(offs_np[arr.offset + ln])
            data_view = np.ascontiguousarray(np.frombuffer(bufs[2], dtype=np.uint8)[int(base) : end_b]) if (bufs[2] is not None and end_b > int(base)) else np.zeros(1, dtype=np.uint8)
        else:
            offs_view = offs_np[: ln + 1]
            data_view = np.frombuffer(bufs[2], dtype=np.uint8) if (bufs[2] is not None and len(bufs[2]) > 0) else np.zeros(1, dtype=np.uint8)
        keepalive.extend([arr, offs_view, data_view])
        col_n[i] = ln
        col_offs[i] = offs_view.ctypes.data_as(c_u64_p)
        col_data[i] = data_view.ctypes.data_as(c_u8_p)
    return col_n, col_offs, col_data, keepalive


def run_cpp(lib, suite: str, cols: list[pa.Array], lo_b: bytes, hi_b: bytes, threads: int) -> dict:
    col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    t0 = time.perf_counter()
    ptr = lib.lex13_run_json(
        suite.encode("utf-8"), len(cols), col_n, col_offs, col_data,
        lo_b.hex().encode("utf-8"), hi_b.hex().encode("utf-8"), threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex13_free_str(ptr)
    data = json.loads(raw)
    if "error" in data:
        raise RuntimeError(f"{suite} error: {data['error']}")
    data["_wall_s"] = round(dt, 3)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    N = 100000 if args.smoke_only else 5000000
    nt = 4 if args.smoke_only else 16

    lib = load_lib()
    if lib.lex13_self_test() != 0:
        raise RuntimeError("lex13_self_test failed!")
    print(f"[e013] self_test OK, abi={lib.lex13_abi_version()}", flush=True)

    shards = sorted(glob.glob(CLICKBENCH_GLOB), key=lambda p: int(p.split("_")[-1].split(".")[0]))
    u_c, t_c, r_c = [], [], []
    loaded = 0
    for sf in shards:
        if loaded >= N:
            break
        tbl = pq.ParquetFile(sf).read(columns=["URL", "Title", "Referer"])
        need = N - loaded
        if len(tbl) > need:
            tbl = tbl.slice(0, need)
        u_c.append(sanitize_utf8(tbl["URL"]))
        t_c.append(sanitize_utf8(tbl["Title"]))
        r_c.append(sanitize_utf8(tbl["Referer"]))
        loaded += len(tbl)
    url_arr = pa.chunked_array(u_c).combine_chunks()
    title_arr = pa.chunked_array(t_c).combine_chunks()
    ref_arr = pa.chunked_array(r_c).combine_chunks()
    del u_c, t_c, r_c

    lo_b = b"http://smeshariki.ru/"
    hi_b = b"http://stalker-"

    res = {"smoke": args.smoke_only, "N": N, "threads": nt, "self_test": "PASS"}

    print("[e013] Running fair_latemat_gb...", flush=True)
    res["fair_latemat_gb"] = run_cpp(lib, "fair_latemat_gb", [url_arr, title_arr], lo_b, hi_b, nt)
    print(f"[e013] fair_latemat_gb done in {res['fair_latemat_gb']['_wall_s']}s", flush=True)

    # Fact 3M / Dim 536K (distinct URLs from rows 3M..5M) — exact match to e007/e009/e011 Table 4 protocol!
    fact_n = (N * 3) // 5
    fact_arr = url_arr.slice(0, fact_n)
    dim_arr = pc.unique(url_arr.slice(fact_n, N - fact_n)).cast(pa.large_string())
    print(f"[e013] Running fair_wyhash_join (Fact={len(fact_arr)}, Dim={len(dim_arr)})...", flush=True)
    res["fair_wyhash_join"] = run_cpp(lib, "fair_wyhash_join", [fact_arr, dim_arr], lo_b, hi_b, nt)
    print(f"[e013] fair_wyhash_join done in {res['fair_wyhash_join']['_wall_s']}s", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[e013] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
