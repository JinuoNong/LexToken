#!/usr/bin/env python3
import argparse
import ctypes
import gc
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
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e010.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex10_self_test.argtypes = []
    lib.lex10_self_test.restype = ctypes.c_int
    lib.lex10_abi_version.argtypes = []
    lib.lex10_abi_version.restype = ctypes.c_uint64
    lib.lex10_run_inmem_json.argtypes = [
        ctypes.c_char_p,                 # suite
        ctypes.c_uint32,                 # ncols
        c_u32_p,                         # col_n
        ctypes.POINTER(c_u64_p),         # col_offs
        ctypes.POINTER(c_u8_p),          # col_data
        ctypes.c_char_p,                 # qspec_text
        ctypes.c_char_p,                 # qlo_hex
        ctypes.c_char_p,                 # qhi_hex
        ctypes.c_int,                    # threads
        ctypes.c_uint32,                 # trace_sort_n
    ]
    lib.lex10_run_inmem_json.restype = ctypes.c_void_p
    lib.lex10_free_str.argtypes = [ctypes.c_void_p]
    lib.lex10_free_str.restype = None
    return lib


def sql_q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def configure_duckdb(c: duckdb.DuckDBPyConnection, work_dir: str) -> None:
    tmp_d = os.path.join(work_dir, "duck_tmp")
    ext_d = os.path.join(work_dir, "duck_ext")
    os.makedirs(tmp_d, exist_ok=True)
    os.makedirs(ext_d, exist_ok=True)
    c.execute(f"SET home_directory='{work_dir}';")
    c.execute(f"SET temp_directory='{tmp_d}';")
    c.execute(f"SET extension_directory='{ext_d}';")


def sanitize_utf8(arr) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    bin_arr = pc.fill_null(arr.cast(pa.large_binary(), safe=False), b"")
    try:
        return bin_arr.cast(pa.large_string(), safe=True)
    except Exception:
        py_vals = bin_arr.to_pylist()
        fixed = [v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else "" for v in py_vals]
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
            if bufs[2] is not None and end_b > int(base):
                data_view = np.ascontiguousarray(np.frombuffer(bufs[2], dtype=np.uint8)[int(base) : end_b])
            else:
                data_view = np.zeros(1, dtype=np.uint8)
        else:
            offs_view = offs_np[: ln + 1]
            data_view = np.frombuffer(bufs[2], dtype=np.uint8) if bufs[2] is not None else np.zeros(1, dtype=np.uint8)
        if not offs_view.flags.c_contiguous:
            offs_view = np.ascontiguousarray(offs_view, dtype=np.uint64)
        if not data_view.flags.c_contiguous:
            data_view = np.ascontiguousarray(data_view, dtype=np.uint8)
        col_n[i] = ln
        col_offs[i] = offs_view.ctypes.data_as(c_u64_p)
        col_data[i] = data_view.ctypes.data_as(c_u8_p)
        keepalive.extend([arr, offs_view, data_view])
    return n, col_n, col_offs, col_data, keepalive


def run_cpp_inmem(lib, suite: str, cols: list[pa.Array], qspec_text: str = "",
                  qlo_bytes: bytes = b"", qhi_bytes: bytes = b"",
                  threads: int = 16, trace_sort_n: int = 200000) -> dict:
    n, col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    t0 = time.perf_counter()
    ptr = lib.lex10_run_inmem_json(
        suite.encode("utf-8"),
        n,
        col_n,
        col_offs,
        col_data,
        qspec_text.encode("utf-8"),
        (qlo_bytes.hex() if qlo_bytes else "-").encode("utf-8"),
        (qhi_bytes.hex() if qhi_bytes else "-").encode("utf-8"),
        threads,
        trace_sort_n,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"lex10_run_inmem_json returned NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex10_free_str(ptr)
    data = json.loads(raw)
    if "error" in data:
        raise RuntimeError(f"C++ in-mem error in {suite}: {data['error']}")
    data["_wall_s"] = round(dt, 3)
    return data


def med_func_ms(fn, reps: int = 5):
    out = fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), out


def make_qspec(queries: list[tuple]) -> str:
    lines = []
    for name, qtype, c0, c1, lo_b, ilo, hi_b, ihi, k in queries:
        hlo = lo_b.hex() if lo_b else "-"
        hhi = hi_b.hex() if hi_b else "-"
        lines.append(f"{name}|{qtype}|{c0}|{c1}|{hlo}|{1 if ilo else 0}|{hhi}|{1 if ihi else 0}|{k}")
    return "\n".join(lines) + "\n"


def bench_duckdb_clickbench(cb_tbl: pa.Table, lo_r: str, hi_r: str, lo_p: str, hi_p: str,
                            work_dir: str, run_t1: bool = True) -> dict:
    db_fsst = os.path.join(work_dir, "cb_fsst.duckdb")
    for p in [db_fsst, db_fsst + ".wal"]:
        if os.path.exists(p):
            os.remove(p)

    results = {}
    for label, db_path, comp_mode in [
        ("DuckDB_Uncomp", ":memory:", "uncompressed"),
        ("DuckDB_FSST", db_fsst, "fsst"),
    ]:
        c = duckdb.connect(db_path)
        configure_duckdb(c, work_dir)
        c.execute(f"PRAGMA threads=16; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp_mode}';")
        c.register("cb_arrow", cb_tbl)
        t_b0 = time.perf_counter()
        c.execute("CREATE TABLE hits AS SELECT row_id, URL, Referer, Title, RegionID FROM cb_arrow;")
        if db_path != ":memory:":
            c.execute("CHECKPOINT;")
        build_ms = (time.perf_counter() - t_b0) * 1000.0
        c.unregister("cb_arrow")

        codecs = {}
        for cn, co, cnt in c.execute(
            "SELECT column_name, compression, count(*) FROM pragma_storage_info('hits') "
            "WHERE column_name IN ('URL','Referer','Title') GROUP BY 1,2"
        ).fetchall():
            codecs.setdefault(cn, {})[str(co)] = int(cnt)
        file_mb = round(os.path.getsize(db_path) / (1024.0 * 1024.0), 2) if db_path != ":memory:" else None

        rec = {"build_ms": round(build_ms, 2), "db_file_mb": file_mb, "codecs": codecs}
        nt_list = [16, 1] if run_t1 else [16]
        for nt in nt_list:
            c.execute(f"PRAGMA threads={nt};")
            c.execute("PREPARE p_q1 AS SELECT COUNT(*) FROM hits WHERE URL >= $1 AND URL <= $2;")
            c.execute("PREPARE p_q2 AS SELECT COUNT(*) FROM hits WHERE URL >= $1 AND URL < $2;")
            c.execute("PREPARE p_q3 AS SELECT MIN(URL), MAX(URL) FROM hits WHERE URL <> '';")
            c.execute("PREPARE p_q4 AS SELECT row_id FROM hits ORDER BY URL DESC, row_id ASC LIMIT 100;")
            c.execute("PREPARE p_q5 AS SELECT row_id, Title, URL FROM hits WHERE URL >= $1 AND URL <= $2 ORDER BY URL DESC, row_id ASC LIMIT 100;")
            c.execute("PREPARE p_dist AS SELECT COUNT(DISTINCT URL) FROM hits WHERE URL >= $1 AND URL <= $2;")
            c.execute("PREPARE p_gb AS SELECT URL, COUNT(*) FROM hits WHERE URL >= $1 AND URL <= $2 GROUP BY URL;")
            c.execute("PREPARE p_hyb AS SELECT RegionID, COUNT(*) FROM hits WHERE URL >= $1 AND URL <= $2 GROUP BY RegionID;")

            eq1 = f"EXECUTE p_q1({sql_q(lo_r)}, {sql_q(hi_r)});"
            eq2 = f"EXECUTE p_q2({sql_q(lo_p)}, {sql_q(hi_p)});"
            eq5 = f"EXECUTE p_q5({sql_q(lo_r)}, {sql_q(hi_r)});"
            edist = f"EXECUTE p_dist({sql_q(lo_r)}, {sql_q(hi_r)});"
            egb = f"EXECUTE p_gb({sql_q(lo_r)}, {sql_q(hi_r)});"
            ehyb = f"EXECUTE p_hyb({sql_q(lo_r)}, {sql_q(hi_r)});"

            # Warm cache pass
            c.execute(eq1).fetchone()

            q1_ms, q1_ans = med_func_ms(lambda: c.execute(eq1).fetchone()[0], 5)
            q2_ms, q2_ans = med_func_ms(lambda: c.execute(eq2).fetchone()[0], 5)
            q3_ms, q3_ans = med_func_ms(lambda: c.execute("EXECUTE p_q3;").fetchone(), 5)
            q4_ms, q4_ans = med_func_ms(lambda: c.execute("EXECUTE p_q4;").fetchnumpy()["row_id"].tolist(), 5)
            q5_ms, q5_ans = med_func_ms(lambda: [int(r[0]) for r in c.execute(eq5).fetchall()], 5)
            q6a_ms, _ = med_func_ms(lambda: c.execute("SELECT COUNT(*) FROM (SELECT URL FROM hits ORDER BY URL ASC, row_id ASC);").fetchone()[0], 3)
            q7_ms, _ = med_func_ms(lambda: c.execute("SELECT COUNT(*) FROM (SELECT Referer, URL FROM hits ORDER BY Referer ASC, URL ASC, row_id ASC);").fetchone()[0], 3)
            qd_ms, qd_ans = med_func_ms(lambda: c.execute(edist).fetchone()[0], 5)
            qgb_ms, qgb_ans = med_func_ms(lambda: len(c.execute(egb).fetchall()), 5)
            qhyb_ms, qhyb_ans = med_func_ms(lambda: len(c.execute(ehyb).fetchall()), 5)

            lit_q1_sql = f"SELECT COUNT(*) FROM hits WHERE URL >= {sql_q(lo_r)} AND URL <= {sql_q(hi_r)};"
            lit_q1_ms, _ = med_func_ms(lambda: c.execute(lit_q1_sql).fetchone()[0], 5)

            for pname in ["p_q1", "p_q2", "p_q3", "p_q4", "p_q5", "p_dist", "p_gb", "p_hyb"]:
                c.execute(f"DEALLOCATE PREPARE {pname};")

            rec[f"t{nt}"] = {
                "Q1_range_ms": round(q1_ms, 2), "Q1_lit_sql_ms": round(lit_q1_ms, 2), "Q1_ans": int(q1_ans),
                "Q2_prefix_ms": round(q2_ms, 2), "Q2_ans": int(q2_ans),
                "Q3_minmax_ms": round(q3_ms, 2), "Q3_min": q3_ans[0], "Q3_max": q3_ans[1],
                "Q4_topk100_ms": round(q4_ms, 2), "Q4_top0": int(q4_ans[0]) if q4_ans else -1,
                "Q5_latemat_ms": round(q5_ms, 2), "Q5_top0": int(q5_ans[0]) if q5_ans else -1,
                "Q6a_sort_ms": round(q6a_ms, 2),
                "Q7_sort2_ms": round(q7_ms, 2),
                "Distinct_ms": round(qd_ms, 2), "Distinct_ans": int(qd_ans),
                "GroupByStr_ms": round(qgb_ms, 2), "GroupByStr_groups": int(qgb_ans),
                "Hybrid_Region_ms": round(qhyb_ms, 2), "Hybrid_Region_groups": int(qhyb_ans),
            }
        c.close()
        if db_path != ":memory:":
            for p in [db_path, db_path + ".wal"]:
                if os.path.exists(p):
                    os.remove(p)
        results[label] = rec
    return results


def bench_duckdb_tpch(li_tbl: pa.Table, pt_tbl: pa.Table, cu_tbl: pa.Table,
                      lo_l: str, hi_l: str, lo_p: str, hi_p: str, mkt_lo: str, mkt_hi: str,
                      work_dir: str) -> dict:
    db_fsst = os.path.join(work_dir, "tpch_fsst.duckdb")
    for p in [db_fsst, db_fsst + ".wal"]:
        if os.path.exists(p):
            os.remove(p)
    results = {}
    for label, db_path, comp_mode in [
        ("DuckDB_Uncomp", ":memory:", "uncompressed"),
        ("DuckDB_FSST", db_fsst, "fsst"),
    ]:
        c = duckdb.connect(db_path)
        configure_duckdb(c, work_dir)
        c.execute(f"PRAGMA threads=16; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp_mode}';")
        c.register("li_src", li_tbl)
        c.register("pt_src", pt_tbl)
        c.register("cu_src", cu_tbl)
        tb0 = time.perf_counter()
        c.execute("CREATE TABLE lineitem AS SELECT row_id, l_comment, l_shipinstruct FROM li_src;")
        c.execute("CREATE TABLE part AS SELECT p_type, p_brand FROM pt_src;")
        c.execute("CREATE TABLE customer AS SELECT c_mktsegment FROM cu_src;")
        if db_path != ":memory:":
            c.execute("CHECKPOINT;")
        build_ms = (time.perf_counter() - tb0) * 1000.0
        c.unregister("li_src"); c.unregister("pt_src"); c.unregister("cu_src")
        file_mb = round(os.path.getsize(db_path) / (1024.0 * 1024.0), 2) if db_path != ":memory:" else None

        rec = {"build_ms": round(build_ms, 2), "db_file_mb": file_mb}
        for nt in [16, 1]:
            c.execute(f"PRAGMA threads={nt};")
            c.execute("PREPARE pl1 AS SELECT COUNT(*) FROM lineitem WHERE l_comment >= $1 AND l_comment <= $2;")
            c.execute("PREPARE pl2 AS SELECT COUNT(*) FROM lineitem WHERE l_comment >= $1 AND l_comment < $2;")
            c.execute("PREPARE pl3 AS SELECT MIN(l_comment), MAX(l_comment) FROM lineitem WHERE l_comment <> '';")
            c.execute("PREPARE pl4 AS SELECT row_id FROM lineitem ORDER BY l_comment DESC, row_id ASC LIMIT 100;")
            c.execute("PREPARE pl5 AS SELECT row_id, l_shipinstruct, l_comment FROM lineitem WHERE l_comment >= $1 AND l_comment <= $2 ORDER BY l_comment DESC, row_id ASC LIMIT 100;")
            c.execute("PREPARE pmkt AS SELECT COUNT(*) FROM customer WHERE c_mktsegment >= $1 AND c_mktsegment <= $2;")

            el1 = f"EXECUTE pl1({sql_q(lo_l)}, {sql_q(hi_l)});"
            el2 = f"EXECUTE pl2({sql_q(lo_p)}, {sql_q(hi_p)});"
            el5 = f"EXECUTE pl5({sql_q(lo_l)}, {sql_q(hi_l)});"
            emkt = f"EXECUTE pmkt({sql_q(mkt_lo)}, {sql_q(mkt_hi)});"
            c.execute(el1).fetchone()

            m1, a1 = med_func_ms(lambda: c.execute(el1).fetchone()[0], 5)
            m2, a2 = med_func_ms(lambda: c.execute(el2).fetchone()[0], 5)
            m3, a3 = med_func_ms(lambda: c.execute("EXECUTE pl3;").fetchone(), 5)
            m4, _ = med_func_ms(lambda: c.execute("EXECUTE pl4;").fetchnumpy()["row_id"].tolist(), 5)
            m5, _ = med_func_ms(lambda: c.execute(el5).fetchall(), 5)
            ml_s, _ = med_func_ms(lambda: c.execute("SELECT COUNT(*) FROM (SELECT l_comment FROM lineitem ORDER BY l_comment ASC, row_id ASC);").fetchone()[0], 3)
            mmkt, amkt = med_func_ms(lambda: c.execute(emkt).fetchone()[0], 5)
            mp_s2, _ = med_func_ms(lambda: c.execute("SELECT COUNT(*) FROM (SELECT p_type, p_brand FROM part ORDER BY p_type ASC, p_brand ASC);").fetchone()[0], 3)
            for pn in ["pl1", "pl2", "pl3", "pl4", "pl5", "pmkt"]:
                c.execute(f"DEALLOCATE PREPARE {pn};")
            rec[f"t{nt}"] = {
                "L_Range_ms": round(m1, 2), "L_Range_ans": int(a1),
                "L_Prefix_ms": round(m2, 2), "L_Prefix_ans": int(a2),
                "L_MinMax_ms": round(m3, 2), "L_Min": a3[0], "L_Max": a3[1],
                "L_TopK100_ms": round(m4, 2),
                "L_LateMat_ms": round(m5, 2),
                "L_Sort_ms": round(ml_s, 2),
                "C_Mkt_Range_ms": round(mmkt, 2), "C_Mkt_ans": int(amkt),
                "P_Sort2_ms": round(mp_s2, 2),
            }
        c.close()
        if db_path != ":memory:":
            for p in [db_path, db_path + ".wal"]:
                if os.path.exists(p):
                    os.remove(p)
        results[label] = rec
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    cb_n = 10000 if args.smoke_only else 5000000
    tpch_sf = 0.05 if args.smoke_only else 1.0
    trace_sort_n = 4000 if args.smoke_only else 200000
    t_main = 4 if args.smoke_only else 16

    lib = load_lib()
    if lib.lex10_self_test() != 0:
        raise RuntimeError("lex10_self_test failed!")
    report = {"smoke": args.smoke_only, "cb_n": cb_n, "tpch_sf": tpch_sf, "self_test": "SELF_TEST_OK"}
    print("[e010] C++ SELF_TEST_OK verified.", flush=True)

    # 1. Load ClickBench shards straight into PyArrow RAM (zero .bin NFS I/O!)
    shards = sorted(glob.glob(CLICKBENCH_GLOB), key=lambda p: int(p.split("_")[-1].split(".")[0]))
    if not shards:
        raise RuntimeError(f"No parquet shards found at {CLICKBENCH_GLOB}")
    u_c, r_c, t_c, g_c = [], [], [], []
    loaded = 0
    for sf in shards:
        if loaded >= cb_n:
            break
        tbl_s = pq.ParquetFile(sf).read(columns=["URL", "Referer", "Title", "RegionID"])
        need = cb_n - loaded
        if len(tbl_s) > need:
            tbl_s = tbl_s.slice(0, need)
        u_c.append(sanitize_utf8(tbl_s["URL"]))
        r_c.append(sanitize_utf8(tbl_s["Referer"]))
        t_c.append(sanitize_utf8(tbl_s["Title"]))
        g_c.append(tbl_s["RegionID"].combine_chunks().cast(pa.int32()))
        loaded += len(tbl_s)

    url_arr = pa.chunked_array(u_c).combine_chunks()
    ref_arr = pa.chunked_array(r_c).combine_chunks()
    tit_arr = pa.chunked_array(t_c).combine_chunks()
    reg_arr = pa.chunked_array(g_c).combine_chunks()
    del u_c, r_c, t_c, g_c
    n_cb = len(url_arr)
    cb_tbl = pa.table({
        "row_id": pa.array(np.arange(n_cb, dtype=np.uint32), pa.uint32()),
        "URL": url_arr, "Referer": ref_arr, "Title": tit_arr, "RegionID": reg_arr,
    })

    lo_r, hi_r = "http://smeshariki.ru/", "http://stalker-"
    lo_p, hi_p = "http://irr.ru/", "http://irr.ru0"
    if args.smoke_only:
        # Ensure non-empty smoke predicate if 10K subset lacks exact bounds
        u_list = [x for x in url_arr.to_pylist() if x]
        u_sort = sorted(u_list)
        if len(u_sort) > 20:
            lo_r = u_sort[len(u_sort) // 4]
            hi_r = u_sort[len(u_sort) // 4 + max(5, len(u_sort) // 50)]
            lo_p = lo_r
            hi_p = hi_r + "\x7f"

    print(f"[e010] Loaded ClickBench N={n_cb} into RAM. Running DuckDB...", flush=True)
    report["clickbench_duckdb"] = bench_duckdb_clickbench(cb_tbl, lo_r, hi_r, lo_p, hi_p, WORK_DIR, run_t1=True)
    del cb_tbl, reg_arr
    gc.collect()

    cb_qspec = make_qspec([
        ("Q1_Range", "RANGE", 0, 0, lo_r.encode("utf-8"), True, hi_r.encode("utf-8"), True, 0),
        ("Q2_Prefix", "RANGE", 0, 0, lo_p.encode("utf-8"), True, hi_p.encode("utf-8"), False, 0),
        ("Q3_MinMax", "MINMAX", 0, 0, b"", True, b"", True, 0),
        ("Q4_TopK100", "TOPK", 0, 0, b"", True, b"", True, 100),
        ("Q5_LateMat", "LATEMAT_C0", 0, 2, lo_r.encode("utf-8"), True, hi_r.encode("utf-8"), True, 100),
        ("Q6a_Sort", "SORT", 0, 0, b"", True, b"", True, 0),
        ("Q7_2ColSort", "SORT2", 1, 0, b"", True, b"", True, 0),
        ("Distinct", "DISTINCT", 0, 0, lo_r.encode("utf-8"), True, hi_r.encode("utf-8"), True, 0),
        ("GroupByStr", "GROUPBY", 0, 0, lo_r.encode("utf-8"), True, hi_r.encode("utf-8"), True, 0),
    ])
    print(f"[e010] Running C++ M1 ClickBench ({t_main}t & 1t) in-memory...", flush=True)
    report["clickbench_cpp_tmain"] = run_cpp_inmem(lib, "m1", [url_arr, ref_arr, tit_arr], qspec_text=cb_qspec, threads=t_main)
    report["clickbench_cpp_t1"] = run_cpp_inmem(lib, "m1", [url_arr, ref_arr, tit_arr], qspec_text=cb_qspec, threads=1)

    dk = "t16"
    duck_u = report["clickbench_duckdb"]["DuckDB_Uncomp"][dk]
    cpp_qs = {q["name"]: q["ans"] for q in report["clickbench_cpp_tmain"]["queries"]}
    assert duck_u["Q1_ans"] == cpp_qs["Q1_Range"], f"Q1 mismatch {duck_u['Q1_ans']} vs {cpp_qs['Q1_Range']}"
    assert duck_u["Q2_ans"] == cpp_qs["Q2_Prefix"], f"Q2 mismatch {duck_u['Q2_ans']} vs {cpp_qs['Q2_Prefix']}"
    assert duck_u["Distinct_ans"] == cpp_qs["Distinct"], f"Dist mismatch {duck_u['Distinct_ans']} vs {cpp_qs['Distinct']}"
    assert duck_u["GroupByStr_groups"] == cpp_qs["GroupByStr"], f"GB mismatch {duck_u['GroupByStr_groups']} vs {cpp_qs['GroupByStr']}"
    print("[e010] ClickBench C++ <-> DuckDB Parity VERIFIED!", flush=True)

    del ref_arr, tit_arr
    gc.collect()

    lo_rb, hi_rb = lo_r.encode("utf-8"), hi_r.encode("utf-8")
    print("[e010] Running Module 2 (D/N Crossover)...", flush=True)
    report["m2_dn_crossover"] = run_cpp_inmem(lib, "m2", [url_arr], threads=t_main)

    print("[e010] Running Module 3 (Real IceLakeCacheSim + RDTSCP)...", flush=True)
    report["m3_microarch"] = run_cpp_inmem(lib, "m3", [url_arr], qlo_bytes=lo_rb, qhi_bytes=hi_rb, trace_sort_n=trace_sort_n)

    print("[e010] Running Module 4 (LUT0 Selectivity + 100% Straddle)...", flush=True)
    report["m4_selectivity"] = run_cpp_inmem(lib, "m4", [url_arr], threads=t_main)

    print("[e010] Running Module 5 (1D Interval Joins: RuleDir vs ElemBS/HINT/FSST_FastDec)...", flush=True)
    report["m5_interval_joins_tmain"] = run_cpp_inmem(lib, "m5", [url_arr], threads=t_main)
    if not args.smoke_only:
        report["m5_interval_joins_t1"] = run_cpp_inmem(lib, "m5", [url_arr], threads=1)

    print("[e010] Running Module 6 (Genuine 1K Union + G=50 + Shared1K + GroupBy)...", flush=True)
    report["m6_multirg"] = run_cpp_inmem(lib, "m6", [url_arr], qlo_bytes=lo_rb, qhi_bytes=hi_rb, threads=t_main)

    print("[e010] Running Module 7 (HOPE/Ablations/Guardrail/Sweeps/Drift-Shift)...", flush=True)
    report["m7_ablation_drift"] = run_cpp_inmem(lib, "m7", [url_arr], qlo_bytes=lo_rb, qhi_bytes=hi_rb, threads=t_main)

    del url_arr
    gc.collect()

    # 2. TPC-H SF=1 (6M lineitem + 200K part + 150K customer)
    print(f"[e010] Generating TPC-H SF={tpch_sf} in :memory: DuckDB...", flush=True)
    tcon = duckdb.connect(":memory:")
    configure_duckdb(tcon, WORK_DIR)
    tcon.execute("PRAGMA threads=16;")
    try:
        tcon.execute("LOAD tpch;")
    except Exception:
        tcon.execute("INSTALL tpch; LOAD tpch;")
    tcon.execute(f"CALL dbgen(sf={tpch_sf});")
    li_raw = tcon.execute("SELECT (row_number() OVER () - 1)::UINTEGER AS row_id, l_comment, l_shipinstruct FROM lineitem").to_arrow_table()
    pt_raw = tcon.execute("SELECT p_type, p_brand FROM part").to_arrow_table()
    cu_raw = tcon.execute("SELECT c_mktsegment FROM customer").to_arrow_table()
    tcon.close()

    li_c = sanitize_utf8(li_raw["l_comment"])
    li_s = sanitize_utf8(li_raw["l_shipinstruct"])
    pt_t = sanitize_utf8(pt_raw["p_type"])
    pt_b = sanitize_utf8(pt_raw["p_brand"])
    cu_m = sanitize_utf8(cu_raw["c_mktsegment"])
    li_tbl = pa.table({"row_id": li_raw["row_id"].combine_chunks().cast(pa.uint32()), "l_comment": li_c, "l_shipinstruct": li_s})
    pt_tbl = pa.table({"p_type": pt_t, "p_brand": pt_b})
    cu_tbl = pa.table({"c_mktsegment": cu_m})

    lo_l, hi_l = "furiously ", "furiously special requests."
    lo_lp, hi_lp = "regular ", "regular0"
    mkt_lo, mkt_hi = "BUILDING", "HOUSEHOLD"

    report["tpch_duckdb"] = bench_duckdb_tpch(li_tbl, pt_tbl, cu_tbl, lo_l, hi_l, lo_lp, hi_lp, mkt_lo, mkt_hi, WORK_DIR)
    li_qspec = make_qspec([
        ("L_Range", "RANGE", 0, 0, lo_l.encode(), True, hi_l.encode(), True, 0),
        ("L_Prefix", "RANGE", 0, 0, lo_lp.encode(), True, hi_lp.encode(), False, 0),
        ("L_MinMax", "MINMAX", 0, 0, b"", True, b"", True, 0),
        ("L_TopK100", "TOPK", 0, 0, b"", True, b"", True, 100),
        ("L_LateMat", "LATEMAT_C0", 0, 1, lo_l.encode(), True, hi_l.encode(), True, 100),
        ("L_Sort", "SORT", 0, 0, b"", True, b"", True, 0),
    ])
    report["tpch_li_cpp_tmain"] = run_cpp_inmem(lib, "m1", [li_c, li_s], qspec_text=li_qspec, threads=t_main)
    report["tpch_li_cpp_t1"] = run_cpp_inmem(lib, "m1", [li_c, li_s], qspec_text=li_qspec, threads=1)

    pt_qspec = make_qspec([("P_Sort2", "SORT2", 0, 1, b"", True, b"", True, 0)])
    report["tpch_part_cpp_tmain"] = run_cpp_inmem(lib, "m1", [pt_t, pt_b], qspec_text=pt_qspec, threads=t_main)

    cu_qspec = make_qspec([("C_Mkt_Range", "RANGE", 0, 0, mkt_lo.encode(), True, mkt_hi.encode(), True, 0)])
    report["tpch_cust_cpp_tmain"] = run_cpp_inmem(lib, "m1", [cu_m], qspec_text=cu_qspec, threads=t_main)

    td = report["tpch_duckdb"]["DuckDB_Uncomp"]["t16"]
    tl = {q["name"]: q["ans"] for q in report["tpch_li_cpp_tmain"]["queries"]}
    tc = {q["name"]: q["ans"] for q in report["tpch_cust_cpp_tmain"]["queries"]}
    assert td["L_Range_ans"] == tl["L_Range"], f"TPCH L_Range mismatch {td['L_Range_ans']} vs {tl['L_Range']}"
    assert td["L_Prefix_ans"] == tl["L_Prefix"], f"TPCH L_Prefix mismatch {td['L_Prefix_ans']} vs {tl['L_Prefix']}"
    assert td["C_Mkt_ans"] == tc["C_Mkt_Range"], f"TPCH C_Mkt mismatch {td['C_Mkt_ans']} vs {tc['C_Mkt_Range']}"
    print("[e010] TPC-H C++ <-> DuckDB Parity VERIFIED!", flush=True)

    out_path = os.path.join(WORK_DIR, "e010_remote_out.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[e010] Saved {out_path}", flush=True)
    print("E010_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
