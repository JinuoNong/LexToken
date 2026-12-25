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
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e012.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_i32_p = ctypes.POINTER(ctypes.c_int32)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex12_self_test.argtypes = []
    lib.lex12_self_test.restype = ctypes.c_int
    lib.lex12_abi_version.argtypes = []
    lib.lex12_abi_version.restype = ctypes.c_uint64
    lib.lex12_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        c_i32_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lex12_run_json.restype = ctypes.c_void_p
    lib.lex12_free_str.argtypes = [ctypes.c_void_p]
    lib.lex12_free_str.restype = None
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


def run_cpp(lib, suite: str, cols: list[pa.Array], lo_b: bytes = b"", hi_b: bytes = b"", threads: int = 16) -> dict:
    col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    t0 = time.perf_counter()
    ptr = lib.lex12_run_json(
        suite.encode("utf-8"), len(cols), col_n, col_offs, col_data, None,
        (lo_b.hex() if lo_b else "-").encode("utf-8"),
        (hi_b.hex() if hi_b else "-").encode("utf-8"),
        WORK_DIR.encode("utf-8"), threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex12_free_str(ptr)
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
    if lib.lex12_self_test() != 0:
        raise RuntimeError("lex12_self_test failed!")
    print(f"[e012] self_test OK, abi={lib.lex12_abi_version()}", flush=True)

    shards = sorted(glob.glob(CLICKBENCH_GLOB), key=lambda p: int(p.split("_")[-1].split(".")[0]))
    u_c, r_c = [], []
    loaded = 0
    for sf in shards:
        if loaded >= N:
            break
        tbl = pq.ParquetFile(sf).read(columns=["URL", "Referer"])
        need = N - loaded
        if len(tbl) > need:
            tbl = tbl.slice(0, need)
        u_c.append(sanitize_utf8(tbl["URL"]))
        r_c.append(sanitize_utf8(tbl["Referer"]))
        loaded += len(tbl)
    url_arr = pa.chunked_array(u_c).combine_chunks()
    ref_arr = pa.chunked_array(r_c).combine_chunks()
    del u_c, r_c

    lo_r, hi_r = "http://smeshariki.ru/", "http://stalker-"
    lo_b, hi_b = lo_r.encode("utf-8"), hi_r.encode("utf-8")

    rep = {
        "smoke": args.smoke_only,
        "N": len(url_arr),
        "threads": nt,
        "q1_lo": lo_r,
        "q1_hi": hi_r,
        "self_test": "LEX12_SELF_TEST_OK",
    }

    print("[e012] 1/3 Running Linear Bridge + Unified Q1 9-trial Variance + Vcap/Scap...", flush=True)
    rep["bridge_and_q1"] = run_cpp(lib, "e012_bridge_q1", [url_arr, ref_arr], lo_b, hi_b, nt)
    bq = rep["bridge_and_q1"]
    print(f"  -> Bridge (URL<->Ref): old={bq['bridge_old_ms']['med']:.2f}ms -> linear={bq['bridge_linear_ms']['med']:.2f}ms (parity=OK)", flush=True)
    print(f"  -> Q1 16t (9-trial med+-iqr): Lex={bq['q1_16t_lex_ms']['med']:.2f}+-{bq['q1_16t_lex_ms']['iqr']:.2f}ms | NoLUT0={bq['q1_16t_nolut0_ms']['med']:.2f}ms | Raw={bq['q1_16t_raw_ms']['med']:.2f}ms", flush=True)

    print("[e012] 2/3 Running 4-System RuleIntervalDir v2 (incl. FSST-FastDec+ElemBS) 1t & 16t...", flush=True)
    rep["ruledir4"] = run_cpp(lib, "e012_ruledir4", [url_arr], threads=nt)
    for row in rep["ruledir4"]["rows"]:
        tk = f"t{nt}"
        print(f"  -> {row['config']}: v2={row[tk]['v2_probe_ms']:.1f}ms ({row[tk]['v2_mb']:.2f}MB) | FSST+EBS={row[tk]['fsst_probe_ms']:.1f}ms | RawHINT={row[tk]['hint_probe_ms']:.1f}ms ({row['hint_mb']:.2f}MB) | RawEBS={row[tk]['ebs_probe_ms']:.1f}ms ({row['ebs_mb']:.2f}MB)", flush=True)

    print("[e012] 3/3 Running DictPool (G=1000, D=50) End-to-End Queries (Q1, TopK100, Distinct)...", flush=True)
    rep["dictpool_q"] = run_cpp(lib, "e012_dictpool_q", [url_arr], lo_b, hi_b, nt)
    dq = rep["dictpool_q"]
    print(f"  -> DictPool G=1000 D=50 ({dq['active_mb']:.1f}MB / union {dq['union_meta_mb']:.2f}MB): Q1={dq['q1_16t_ms']['med']:.2f}ms | TopK100={dq['topk100_16t_ms']['med']:.2f}ms | Dist={dq['distinct_16t_ms']['med']:.2f}ms (parity=OK)", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[e012] ALL DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
