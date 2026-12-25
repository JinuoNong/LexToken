#!/usr/bin/env python3
import argparse
import ctypes
import glob
import json
import os
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e015.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex15_self_test.argtypes = []
    lib.lex15_self_test.restype = ctypes.c_int
    lib.lex15_abi_version.argtypes = []
    lib.lex15_abi_version.restype = ctypes.c_uint64
    lib.lex15_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lex15_run_json.restype = ctypes.c_void_p
    lib.lex15_free_str.argtypes = [ctypes.c_void_p]
    lib.lex15_free_str.restype = None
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


def run_cpp(lib, suite: str, cols: list[pa.Array], lo: bytes = b"", hi: bytes = b"", threads: int = 16) -> dict:
    col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    t0 = time.perf_counter()
    ptr = lib.lex15_run_json(
        suite.encode("utf-8"), len(cols), col_n, col_offs, col_data,
        (lo.hex() if lo else "-").encode("utf-8"),
        (hi.hex() if hi else "-").encode("utf-8"), threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex15_free_str(ptr)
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
    if lib.lex15_self_test() != 0:
        raise RuntimeError("lex15_self_test failed!")
    print(f"[e015] self_test OK, abi={lib.lex15_abi_version()}", flush=True)

    shards = sorted(glob.glob(CLICKBENCH_GLOB), key=lambda p: int(p.split("_")[-1].split(".")[0]))
    u_c = []
    loaded = 0
    for sf in shards:
        if loaded >= N:
            break
        tbl = pq.ParquetFile(sf).read(columns=["URL"])
        need = N - loaded
        if len(tbl) > need:
            tbl = tbl.slice(0, need)
        u_c.append(sanitize_utf8(tbl["URL"]))
        loaded += len(tbl)
    url_arr = pa.chunked_array(u_c).combine_chunks()
    del u_c

    con = duckdb.connect(":memory:")
    con.execute(f"PRAGMA threads={nt}; INSTALL tpch; LOAD tpch; CALL dbgen(sf={'0.02' if args.smoke_only else '1'});")
    li_arr = sanitize_utf8(con.execute("SELECT l_comment FROM lineitem").fetch_arrow_table()["l_comment"])
    oc_arr = sanitize_utf8(con.execute("SELECT o_comment FROM orders").fetch_arrow_table()["o_comment"])
    pt_arr = sanitize_utf8(con.execute("SELECT p_type FROM part").fetch_arrow_table()["p_type"])
    ca_arr = sanitize_utf8(con.execute("SELECT c_address FROM customer").fetch_arrow_table()["c_address"])
    con.close()

    q1_lo, q1_hi = "http://smeshariki.ru/", "http://stalker-"
    tp_lo, tp_hi = "furiously ", "furiously special requests."

    res = {
        "smoke": args.smoke_only, "N_url": len(url_arr), "N_tpch_li": len(li_arr),
        "threads": nt, "self_test": "PASS",
    }

    print("[e015] Module 2: Operator-Level Adversarial Differential Suite...", flush=True)
    res["operator_diff"] = run_cpp(lib, "operator_diff", [url_arr.slice(0, 64)], threads=nt)
    print(f"[e015] operator_diff: {res['operator_diff']['total_checks']} checks, 0 errors ({res['operator_diff']['_wall_s']}s)", flush=True)

    fact_n = (len(url_arr) * 3) // 5
    fact_arr = url_arr.slice(0, fact_n)
    dim_arr = pc.unique(url_arr.slice(fact_n, len(url_arr) - fact_n)).cast(pa.large_string())
    print(f"[e015] Module 1: Unified Same-Codebase Joins (Fact={len(fact_arr)}, Dim={len(dim_arr)})...", flush=True)
    res["unified_joins"] = run_cpp(lib, "unified_joins", [fact_arr, dim_arr], q1_lo.encode(), q1_hi.encode(), threads=nt)
    print(f"[e015] unified_joins done in {res['unified_joins']['_wall_s']}s", flush=True)

    print("[e015] Module 3: Mixed Raw + Compressed Multi-RG Crossover...", flush=True)
    res["mixed_rg"] = run_cpp(lib, "mixed_rg", [url_arr], threads=nt)
    print(f"[e015] mixed_rg done in {res['mixed_rg']['_wall_s']}s", flush=True)

    print("[e015] Module 4A: Paired OptFSST-DP & Fixed-Layout OnPair16 (URL + l_comment)...", flush=True)
    res["optfsst_onpair_url"] = run_cpp(lib, "optfsst_onpair", [url_arr], q1_lo.encode(), q1_hi.encode(), threads=nt)
    res["optfsst_onpair_tpch"] = run_cpp(lib, "optfsst_onpair", [li_arr], tp_lo.encode(), tp_hi.encode(), threads=nt)
    print(f"[e015] optfsst_onpair done ({res['optfsst_onpair_url']['_wall_s']}s / {res['optfsst_onpair_tpch']['_wall_s']}s)", flush=True)

    print("[e015] Module 4B: Short-String & Low-Prefix Columns (p_type, c_address, o_comment)...", flush=True)
    res["short_cols"] = {
        "p_type": run_cpp(lib, "short_col", [pt_arr], b"ECONOMY ", b"LARGE ", threads=nt),
        "c_address": run_cpp(lib, "short_col", [ca_arr], b"A", b"F", threads=nt),
        "o_comment": run_cpp(lib, "short_col", [oc_arr], b"carefully ", b"furious", threads=nt),
    }
    print("[e015] short_cols done!", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[e015] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
