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
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e018.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex18_self_test.argtypes = []
    lib.lex18_self_test.restype = ctypes.c_int
    lib.lex18_abi_version.argtypes = []
    lib.lex18_abi_version.restype = ctypes.c_uint64
    lib.lex18_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int,
    ]
    lib.lex18_run_json.restype = ctypes.c_void_p
    lib.lex18_free_str.argtypes = [ctypes.c_void_p]
    lib.lex18_free_str.restype = None
    return lib


def sanitize_bin(arr) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    return pc.fill_null(arr.cast(pa.large_binary(), safe=False), b"")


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


def run_cpp(lib, suite: str, cols: list[pa.Array], lo: bytes, hi: bytes, target_n: int, threads: int) -> dict:
    col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    t0 = time.perf_counter()
    ptr = lib.lex18_run_json(
        suite.encode("utf-8"), len(cols), col_n, col_offs, col_data,
        lo.hex().encode("utf-8"), hi.hex().encode("utf-8"),
        target_n, threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex18_free_str(ptr)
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

    N_load = 200000 if args.smoke_only else 5000000
    target_n = 40000 if args.smoke_only else 1000000
    nt = 4 if args.smoke_only else 16

    lib = load_lib()
    if lib.lex18_self_test() != 0:
        raise RuntimeError("lex18_self_test failed!")
    print(f"[e018] self_test OK, abi={lib.lex18_abi_version()}", flush=True)

    shards = sorted(glob.glob(CLICKBENCH_GLOB), key=lambda p: int(p.split("_")[-1].split(".")[0]))
    url_chunks = []
    loaded = 0
    for sf in shards:
        if loaded >= N_load:
            break
        tbl = pq.ParquetFile(sf).read(columns=["URL"])
        need = N_load - loaded
        if len(tbl) > need:
            tbl = tbl.slice(0, need)
        url_chunks.append(sanitize_bin(tbl["URL"]))
        loaded += len(tbl)
    url_arr = pa.chunked_array(url_chunks).combine_chunks()
    del url_chunks

    q1_lo, q1_hi = b"http://smeshariki.ru/", b"http://stalker-"
    res = {
        "smoke": args.smoke_only,
        "N_cb_loaded": len(url_arr),
        "target_N": target_n,
        "threads": nt,
        "self_test": "PASS",
    }
    print(f"[e018] Running Unified D/N Sweep (N={target_n}, threads={nt})...", flush=True)
    res["unified_dn_sweep"] = run_cpp(lib, "unified_dn_sweep", [url_arr], q1_lo, q1_hi, target_n, nt)
    for pt in res["unified_dn_sweep"]["points"]:
        print(
            f"  D/N={pt['dn_pct']:5.1f}% (D={pt['D']:7d}, avg={pt['avg_len']:.1f}B): "
            f"Raw={pt['raw_mb']:.2f}MB | Dict={pt['dict_mb']:.2f}MB (u32={pt['dict32_mb']:.2f}MB) | "
            f"FC-BP={pt['dict_fcbp_mb']:.2f}MB ({pt['bit_w']}b) | LexToken={pt['lex_mb']:.2f}MB (V={pt['lex_V']})",
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[e018] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
