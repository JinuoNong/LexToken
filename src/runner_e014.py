#!/usr/bin/env python3
import argparse
import ctypes
import glob
import json
import os
import statistics
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e014.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex14_self_test.argtypes = []
    lib.lex14_self_test.restype = ctypes.c_int
    lib.lex14_abi_version.argtypes = []
    lib.lex14_abi_version.restype = ctypes.c_uint64
    lib.lex14_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lex14_run_json.restype = ctypes.c_void_p
    lib.lex14_free_str.argtypes = [ctypes.c_void_p]
    lib.lex14_free_str.restype = None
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


def run_cpp(lib, suite: str, cols: list[pa.Array], lo: bytes = b"", hi: bytes = b"",
            lo2: bytes = b"", hi2: bytes = b"", threads: int = 16) -> dict:
    col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    t0 = time.perf_counter()
    ptr = lib.lex14_run_json(
        suite.encode("utf-8"), len(cols), col_n, col_offs, col_data,
        (lo.hex() if lo else "-").encode("utf-8"),
        (hi.hex() if hi else "-").encode("utf-8"),
        (lo2.hex() if lo2 else "-").encode("utf-8"),
        (hi2.hex() if hi2 else "-").encode("utf-8"),
        WORK_DIR.encode("utf-8"), threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex14_free_str(ptr)
    data = json.loads(raw)
    if "error" in data:
        raise RuntimeError(f"{suite} error: {data['error']}")
    data["_wall_s"] = round(dt, 3)
    return data


def read_proc_read_bytes() -> int:
    try:
        with open("/proc/self/io", "r") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def evict_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def bench_parquet_duckdb_cold(url_arr: pa.Array, q1_lo: str, q1_hi: str, q2_lo: str, q2_hi: str, threads: int) -> dict:
    tbl = pa.table({"URL": url_arr})
    out = {}
    q1_sql = f"SELECT COUNT(*) FROM {{src}} WHERE URL >= '{q1_lo}' AND URL <= '{q1_hi}'"
    q2_sql = f"SELECT COUNT(*) FROM {{src}} WHERE URL >= '{q2_lo}' AND URL < '{q2_hi}'"

    for codec in ["NONE", "SNAPPY", "ZSTD"]:
        for use_dict in [False, True]:
            key = f"parquet_{codec.lower()}_dict{int(use_dict)}"
            p = os.path.join(WORK_DIR, f"_{key}.parquet")
            pq.write_table(tbl, p, compression=codec, use_dictionary=use_dict)
            sz_mb = round(os.path.getsize(p) / (1024 * 1024), 3)
            rec = {"file_mb": sz_mb}
            for qname, sql_tmpl in [("q1", q1_sql), ("q2", q2_sql)]:
                times, rbs = [], []
                ans_v = None
                for _ in range(3):
                    evict_file(p)
                    rb0 = read_proc_read_bytes()
                    t0 = time.perf_counter()
                    con = duckdb.connect(":memory:")
                    con.execute(f"PRAGMA threads={threads}; SET default_collation='binary';")
                    ans_v = con.execute(sql_tmpl.format(src=f"read_parquet('{p}')")).fetchone()[0]
                    con.close()
                    dt = (time.perf_counter() - t0) * 1000.0
                    rb1 = read_proc_read_bytes()
                    times.append(dt)
                    rbs.append((rb1 - rb0) / (1024 * 1024))
                times.sort()
                rec[qname] = {
                    "med_ms": round(times[1], 2), "iqr_ms": round(times[2] - times[0], 2),
                    "proc_read_mb": round(statistics.median(rbs), 2), "ans": int(ans_v),
                }
            os.remove(p)
            out[key] = rec

    # DuckDB native FSST file
    dbp = os.path.join(WORK_DIR, "_e14_duck_fsst.duckdb")
    if os.path.exists(dbp):
        os.remove(dbp)
    con = duckdb.connect(dbp)
    con.execute(f"PRAGMA threads={threads}; SET force_compression='fsst';")
    con.register("t_in", tbl)
    con.execute("CREATE TABLE u AS SELECT URL FROM t_in; CHECKPOINT;")
    con.close()
    sz_mb = round(os.path.getsize(dbp) / (1024 * 1024), 3)
    rec = {"file_mb": sz_mb}
    for qname, sql_tmpl in [("q1", q1_sql), ("q2", q2_sql)]:
        times, rbs = [], []
        ans_v = None
        for _ in range(3):
            evict_file(dbp)
            rb0 = read_proc_read_bytes()
            t0 = time.perf_counter()
            con = duckdb.connect(dbp, read_only=True)
            con.execute(f"PRAGMA threads={threads}; SET default_collation='binary';")
            ans_v = con.execute(sql_tmpl.format(src="u")).fetchone()[0]
            con.close()
            dt = (time.perf_counter() - t0) * 1000.0
            rb1 = read_proc_read_bytes()
            times.append(dt)
            rbs.append((rb1 - rb0) / (1024 * 1024))
        times.sort()
        rec[qname] = {
            "med_ms": round(times[1], 2), "iqr_ms": round(times[2] - times[0], 2),
            "proc_read_mb": round(statistics.median(rbs), 2), "ans": int(ans_v),
        }
    for f in (dbp, dbp + ".wal"):
        if os.path.exists(f):
            os.remove(f)
    out["duckdb_fsst"] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    N = 100000 if args.smoke_only else 5000000
    nt = 4 if args.smoke_only else 16

    lib = load_lib()
    if lib.lex14_self_test() != 0:
        raise RuntimeError("lex14_self_test failed!")
    print(f"[e014] self_test OK, abi={lib.lex14_abi_version()}", flush=True)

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

    # TPC-H SF=1 l_comment via DuckDB tpch extension
    con = duckdb.connect(":memory:")
    con.execute(f"PRAGMA threads={nt}; INSTALL tpch; LOAD tpch; CALL dbgen(sf={'0.02' if args.smoke_only else '1'});")
    li_arr = sanitize_utf8(con.execute("SELECT l_comment FROM lineitem").fetch_arrow_table()["l_comment"])
    con.close()

    q1_lo, q1_hi = "http://smeshariki.ru/", "http://stalker-"
    q2_lo, q2_hi = "http://irr.ru/", "http://irr.ru0"
    tp_lo, tp_hi = "furiously ", "furiously special requests."

    res = {"smoke": args.smoke_only, "N_url": len(url_arr), "N_tpch": len(li_arr), "threads": nt, "self_test": "PASS"}

    print("[e014] Running adversarial_diff...", flush=True)
    res["adversarial_diff"] = run_cpp(lib, "adversarial_diff", [url_arr.slice(0, 100)], threads=nt)

    print("[e014] Running Module 1 (HOPE-ALM-Interval-16b vs Complete-Trie-16b vs LexToken on URL)...", flush=True)
    res["hope_alm_url"] = run_cpp(lib, "hope_alm_interval", [url_arr], q1_lo.encode(), q1_hi.encode(), threads=nt)
    print(f"[e014] hope_alm_url done in {res['hope_alm_url']['_wall_s']}s", flush=True)

    print("[e014] Running Module 1b (HOPE-ALM-Interval-16b on TPC-H l_comment)...", flush=True)
    res["hope_alm_tpch"] = run_cpp(lib, "hope_alm_interval", [li_arr], tp_lo.encode(), tp_hi.encode(), threads=nt)
    print(f"[e014] hope_alm_tpch done in {res['hope_alm_tpch']['_wall_s']}s", flush=True)

    print("[e014] Running Module 2 (Matched 16t pread Cold File I/O + Parquet dict=True/False)...", flush=True)
    res["cold_io_cpp"] = run_cpp(lib, "cold_io_matched", [url_arr], q1_lo.encode(), q1_hi.encode(), q2_lo.encode(), q2_hi.encode(), threads=nt)
    res["cold_io_parquet_duckdb"] = bench_parquet_duckdb_cold(url_arr, q1_lo, q1_hi, q2_lo, q2_hi, nt)
    # Cross-check Q1 and Q2 exact parity between C++ and Parquet/DuckDB!
    for k, v in res["cold_io_parquet_duckdb"].items():
        if v["q1"]["ans"] != res["cold_io_cpp"]["lextok_q1"]["ans"] or v["q2"]["ans"] != res["cold_io_cpp"]["lextok_q2"]["ans"]:
            raise RuntimeError(f"Cold IO parity mismatch on {k}!")
    print("[e014] Module 2 done & 0-error verified!", flush=True)

    print("[e014] Running Module 3 (Multi-RG Space Breakdown & On-Demand LRU Bridge Crossover)...", flush=True)
    res["multirg_crossover"] = run_cpp(lib, "multirg_crossover", [url_arr], threads=nt)
    print(f"[e014] multirg_crossover done in {res['multirg_crossover']['_wall_s']}s", flush=True)

    fact_n = (len(url_arr) * 3) // 5
    fact_arr = url_arr.slice(0, fact_n)
    dim_arr = pc.unique(url_arr.slice(fact_n, len(url_arr) - fact_n)).cast(pa.large_string())
    print(f"[e014] Running Module 4 (Join Stage Breakdown + Materialization: Fact={len(fact_arr)}, Dim={len(dim_arr)})...", flush=True)
    res["join_stages"] = run_cpp(lib, "join_stages", [fact_arr, dim_arr], threads=nt)
    print(f"[e014] join_stages done in {res['join_stages']['_wall_s']}s", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[e014] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
