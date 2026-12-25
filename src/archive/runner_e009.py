
import ctypes
import gc
import glob
import json
import os
import time
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.environ.get("LEXTOKEN_ROOT", os.getcwd())
LIB_PATH = f"{ROOT}/observed/prior_runs/liblextoken_e009.so"
OUT_JSON = f"{ROOT}/observed/prior_runs/e009.json"
TMP_DB_CB = f"{ROOT}/results/tmpdir/_tmp_e009_cb.duckdb"
TMP_DB_TP1 = f"{ROOT}/results/tmpdir/_tmp_e009_tp1.duckdb"
TMP_DB_TP2 = f"{ROOT}/results/tmpdir/_tmp_e009_tp2.duckdb"
TMP_DB_RJ = f"{ROOT}/results/tmpdir/_tmp_e009_rj.duckdb"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex9_create.restype = ctypes.c_void_p
lib.lex9_destroy.argtypes = [ctypes.c_void_p]
lib.lex9_self_test.restype = ctypes.c_int
lib.lex9_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex9_load_corpus_raw.restype = ctypes.c_int
lib.lex9_build_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_double, ctypes.c_uint32,
    c_dbl_p, c_dbl_p, c_dbl_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u32_p
]
lib.lex9_build_col.restype = ctypes.c_int
lib.lex9_build_hope_col.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_dbl_p, c_u32_p, c_u32_p, c_dbl_p]
lib.lex9_build_hope_col.restype = ctypes.c_int
lib.lex9_build_fsst_col.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex9_build_fsst_col.restype = ctypes.c_int
lib.lex9_bench_range.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex9_bench_range.restype = ctypes.c_uint64
lib.lex9_bench_minmax.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_u32_p, c_dbl_p]
lib.lex9_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex9_bench_latemat.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, c_u32_p, c_u64_p, c_dbl_p
]
lib.lex9_bench_latemat.restype = ctypes.c_uint32
lib.lex9_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex9_bench_sort_2col.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex9_bench_range_distinct.argtypes = [
    ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dbl_p
]
lib.lex9_bench_range_distinct.restype = ctypes.c_uint64
lib.lex9_build_multi_rg.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u64_p, c_u32_p
]
lib.lex9_build_multi_rg.restype = ctypes.c_int
lib.lex9_mrg_bench_range.argtypes = [
    ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p
]
lib.lex9_mrg_bench_range.restype = ctypes.c_uint64
lib.lex9_mrg_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex9_mrg_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p]
lib.lex9_mrg_bench_distinct.argtypes = [
    ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p
]
lib.lex9_mrg_bench_distinct.restype = ctypes.c_uint64
lib.lex9_stress_union_high_v.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32,
    c_dbl_p, c_dbl_p, c_u64_p, c_u32_p
]
lib.lex9_build_rule_table.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, c_dbl_p]
lib.lex9_build_rule_table.restype = ctypes.c_int
lib.lex9_bench_overlap_join.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_u64_p, c_u64_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u64_p, c_u64_p, c_u64_p, c_u32_p, c_u32_p
]
lib.lex9_profile_microarch_range.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, c_u8_p, ctypes.c_uint32,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u64_p
]
lib.lex9_profile_microarch_sort.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u64_p
]

assert lib.lex9_self_test() == 0, "C++ self-test failed!"


def median_ms(fn, warmup=1, iters=3):
    out = None
    for _ in range(warmup):
        out = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], out


def perm_sig(arr):
    a = np.asarray(arr, dtype=np.uint64)
    with np.errstate(over="ignore"):
        pos = np.arange(len(a), dtype=np.uint64) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        h = int(np.sum((a + np.uint64(1)) * pos))
    return [h, a[:5].tolist(), a[-5:].tolist()]


def sanitize_binary_chunk(arr: pa.Array) -> pa.Array:
    try:
        return arr.cast(pa.large_string())
    except Exception:
        lst = arr.to_pylist()
        fixed = [b.decode("utf-8", "replace") if isinstance(b, (bytes, bytearray)) else ("" if b is None else str(b)) for b in lst]
        return pa.array(fixed, type=pa.large_string())


def arrow_str_to_cpp_corpus(h, arr) -> int:
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    arr = arr.cast(pa.large_string())
    bufs = arr.buffers()
    offs_all = np.frombuffer(bufs[1], dtype=np.uint64)
    offs_buf = offs_all[arr.offset : arr.offset + len(arr) + 1]
    base_b = int(offs_buf[0])
    offs_buf = np.ascontiguousarray(offs_buf - np.uint64(base_b), dtype=np.uint64)
    end_b = int(offs_all[arr.offset + len(arr)])
    if bufs[2] is not None and end_b > base_b:
        data_buf = np.ascontiguousarray(np.frombuffer(bufs[2], dtype=np.uint8)[base_b:end_b])
    else:
        data_buf = np.zeros(1, dtype=np.uint8)
    return lib.lex9_load_corpus_raw(h, len(arr), offs_buf.ctypes.data_as(c_u64_p), data_buf.ctypes.data_as(c_u8_p))


def c_buf(b: bytes):
    arr = np.frombuffer(b, dtype=np.uint8)
    return arr.ctypes.data_as(c_u8_p), len(b), arr


def clean_db(db_path):
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext):
                os.remove(db_path + ext)


results = {
    "duckdb_version": duckdb.__version__,
    "pyarrow_version": pa.__version__,
    "clickbench_5m": {"storage": {}, "threads": {}, "adhoc_vs_prepared": {}, "sampling_sweep_url_5m": []},
    "tpch_sf1": {"storage": {}, "threads": {}},
    "tpch_sf2": {"storage": {}, "threads": {}},
    "microarch_1m_url": {"build": {}, "range": [], "sort": []},
    "multi_rg_5m_url": {"rows": [], "stress_1000rg_high_v": {}, "single_rg_agg1": {}},
    "overlapping_range_join_3m": {},
}

# ============================================================================
# Part 1: Unified ClickBench 5M (DuckDB Prepared + PyArrow + Frozen LexToken)
# ============================================================================
print("=== [Part 1] Unified ClickBench 5M (Prepared Statements + Full Ingestion) ===")
shards = sorted(glob.glob(f"{ROOT}/data/clickbench/hits_*.parquet"), key=lambda x: int(x.split("_")[-1].split(".")[0]))
url_c, ref_c, tit_c = [], [], []
for sf in shards:
    t = pq.ParquetFile(sf).read(columns=["URL", "Referer", "Title"])
    url_c.append(sanitize_binary_chunk(t["URL"].combine_chunks()))
    ref_c.append(sanitize_binary_chunk(t["Referer"].combine_chunks()))
    tit_c.append(sanitize_binary_chunk(t["Title"].combine_chunks()))

url_5m = pa.chunked_array(url_c).combine_chunks()
ref_5m = pa.chunked_array(ref_c).combine_chunks()
tit_5m = pa.chunked_array(tit_c).combine_chunks()
N5 = len(url_5m)
cb_tbl = pa.table({"row_id": pa.array(np.arange(N5, dtype=np.uint32), pa.uint32()),
                   "URL": url_5m, "Referer": ref_5m, "Title": tit_5m})
LO_CB_R, HI_CB_R = "http://smeshariki.ru/", "http://stalker-"
LO_CB_P, HI_CB_P = "http://irr.ru/", "http://irr.ru0"

cb_truth = {}
for arm, dbp, comp in [
    ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
    ("DuckDB_1.5.6_FSST", TMP_DB_CB, "fsst"),
]:
    clean_db(dbp)
    con = duckdb.connect(dbp)
    con.execute(f"SET threads=16; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    t0 = time.perf_counter()
    con.register("src", cb_tbl)
    con.execute("CREATE TABLE hits AS SELECT row_id, URL, Referer, Title FROM src;")
    if dbp != ":memory:":
        con.execute("CHECKPOINT;")
    build_ms = (time.perf_counter() - t0) * 1000.0
    fmb = os.path.getsize(dbp) / (1024.0 * 1024.0) if dbp != ":memory:" else None
    codecs = {}
    for cn, co, cnt in con.execute("SELECT column_name, compression, count(*) FROM pragma_storage_info('hits') WHERE column_name IN ('URL','Referer','Title') GROUP BY 1,2").fetchall():
        codecs.setdefault(cn, {})[str(co)] = int(cnt)
    results["clickbench_5m"]["storage"][arm] = {"build_ms": build_ms, "file_mb": fmb, "codecs": codecs}

    for _ in range(2):
        con.execute("SELECT count(*), sum(length(URL)), sum(length(Referer)), sum(length(Title)) FROM hits;").fetchall()

    con.execute("PREPARE p_q1 AS SELECT count(*) FROM hits WHERE URL >= $1 AND URL <= $2;")
    con.execute("PREPARE p_q2 AS SELECT count(*) FROM hits WHERE URL >= $1 AND URL < $2;")
    con.execute("PREPARE p_q3 AS SELECT min(URL), max(URL) FROM hits WHERE length(URL) > 0;")
    con.execute("PREPARE p_q4 AS SELECT row_id FROM hits ORDER BY URL DESC, row_id ASC LIMIT 100;")
    con.execute("PREPARE p_q5 AS SELECT row_id, Title, URL FROM hits WHERE URL >= $1 AND URL <= $2 ORDER BY URL DESC, row_id ASC LIMIT 100;")

    for nt in (1, 16):
        con.execute(f"SET threads={nt};")
        tk = f"{nt}t"
        q1_ms, q1 = median_ms(lambda: con.execute(f"EXECUTE p_q1('{LO_CB_R}', '{HI_CB_R}');").fetchone()[0])
        q2_ms, q2 = median_ms(lambda: con.execute(f"EXECUTE p_q2('{LO_CB_P}', '{HI_CB_P}');").fetchone()[0])
        q1_ad_ms, _ = median_ms(lambda: con.execute(f"SELECT count(*) FROM hits WHERE URL >= '{LO_CB_R}' AND URL <= '{HI_CB_R}';").fetchone()[0])
        q2_ad_ms, _ = median_ms(lambda: con.execute(f"SELECT count(*) FROM hits WHERE URL >= '{LO_CB_P}' AND URL < '{HI_CB_P}';").fetchone()[0])
        q3_ms, q3 = median_ms(lambda: con.execute("EXECUTE p_q3;").fetchone())
        q4_ms, q4 = median_ms(lambda: con.execute("EXECUTE p_q4;").fetchnumpy()["row_id"].tolist())
        q5_ms, q5 = median_ms(lambda: con.execute(f"EXECUTE p_q5('{LO_CB_R}', '{HI_CB_R}');").fetchall())
        q6_ms, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM hits ORDER BY URL ASC, row_id ASC;"))
        sig_u = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        q7_ms, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM hits ORDER BY Referer ASC, URL ASC, row_id ASC;"))
        sig_2 = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        con.execute("DROP TABLE IF EXISTS _s;")
        cur = {"q1": int(q1), "q2": int(q2), "q3": list(q3), "q4": list(map(int, q4)),
               "q5_ids": [int(r[0]) for r in q5], "sig_u": sig_u, "sig_2": sig_2}
        if not cb_truth:
            cb_truth.update(cur)
        else:
            for k in cur:
                assert cur[k] == cb_truth[k], f"CB parity fail on {arm} {tk} {k}"
        results["clickbench_5m"]["threads"].setdefault(tk, {})[arm] = {
            "Q1_Range_ms": q1_ms, "Q2_Prefix_ms": q2_ms, "Q3_MinMax_ms": q3_ms,
            "Q4_TopK100_ms": q4_ms, "Q5_LateMat_ms": q5_ms, "Q6a_Sort_ms": q6_ms, "Q7_2ColSort_ms": q7_ms
        }
        results["clickbench_5m"]["adhoc_vs_prepared"].setdefault(arm, {})[tk] = {
            "Q1_prep": q1_ms, "Q1_adhoc": q1_ad_ms, "Q2_prep": q2_ms, "Q2_adhoc": q2_ad_ms
        }
        print(f"  CB {arm} [{tk} Prepared]: build={build_ms:.0f} Q1={q1_ms:.2f}(adhoc {q1_ad_ms:.2f}) Q2={q2_ms:.2f} Q3={q3_ms:.2f} Q4={q4_ms:.2f} Q5={q5_ms:.2f} Q6a={q6_ms:.1f} Q7={q7_ms:.1f}")
    con.close()
    clean_db(dbp)

for nt in (1, 16):
    pa.set_cpu_count(nt); pa.set_io_thread_count(nt)
    tk = f"{nt}t"
    q1_ms, q1 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(url_5m, LO_CB_R), pc.less_equal(url_5m, HI_CB_R))).as_py())
    q2_ms, q2 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(url_5m, LO_CB_P), pc.less(url_5m, HI_CB_P))).as_py())
    def pa_q3():
        ne = pc.filter(url_5m, pc.greater(pc.binary_length(url_5m), 0))
        mm = pc.min_max(ne).as_py()
        return [mm["min"], mm["max"]]
    q3_ms, q3 = median_ms(pa_q3)
    q4_ms, q4 = median_ms(lambda: cb_tbl.take(pc.select_k_unstable(cb_tbl, k=100, sort_keys=[("URL", "descending"), ("row_id", "ascending")]))["row_id"].to_numpy().tolist())
    def pa_q5():
        sub = cb_tbl.filter(pc.and_kleene(pc.greater_equal(url_5m, LO_CB_R), pc.less_equal(url_5m, HI_CB_R))).combine_chunks()
        return sub.take(pc.select_k_unstable(sub, k=100, sort_keys=[("URL", "descending"), ("row_id", "ascending")]))["row_id"].to_numpy().tolist()
    q5_ms, q5 = median_ms(pa_q5)
    q6_ms, q6 = median_ms(lambda: pc.sort_indices(cb_tbl, sort_keys=[("URL", "ascending"), ("row_id", "ascending")]).to_numpy())
    q7_ms, q7 = median_ms(lambda: pc.sort_indices(cb_tbl, sort_keys=[("Referer", "ascending"), ("URL", "ascending"), ("row_id", "ascending")]).to_numpy())
    assert int(q1) == cb_truth["q1"] and int(q2) == cb_truth["q2"] and q3 == cb_truth["q3"] and q4 == cb_truth["q4"] and q5 == cb_truth["q5_ids"]
    assert perm_sig(q6) == cb_truth["sig_u"] and perm_sig(q7) == cb_truth["sig_2"]
    results["clickbench_5m"]["threads"][tk]["PyArrow_25.0"] = {
        "Q1_Range_ms": q1_ms, "Q2_Prefix_ms": q2_ms, "Q3_MinMax_ms": q3_ms,
        "Q4_TopK100_ms": q4_ms, "Q5_LateMat_ms": q5_ms, "Q6a_Sort_ms": q6_ms, "Q7_2ColSort_ms": q7_ms
    }

h_cb = lib.lex9_create()
try:
    cid_u5 = arrow_str_to_cpp_corpus(h_cb, url_5m)
    cid_r5 = arrow_str_to_cpp_corpus(h_cb, ref_5m)
    cid_t5 = arrow_str_to_cpp_corpus(h_cb, tit_5m)
    url_1m = url_5m.slice(0, 1000000)
    fact_url_3m = pa.chunked_array(url_c[2:]).combine_chunks()
    del cb_tbl, ref_5m, tit_5m, ref_c, tit_c
    gc.collect()

    lex_cols = {}
    cols_meta = {}
    t_b0 = time.perf_counter()
    for nm, cid in [("URL", cid_u5), ("Referer", cid_r5), ("Title", cid_t5)]:
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        lex_cols[nm] = lib.lex9_build_col(h_cb, cid, 65535, 16, 2.0, 50000, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                          ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        cols_meta[nm] = {"raw_mb": rmb.value, "active_mb": amb.value, "ratio": rat.value, "bypassed": bool(byp.value),
                         "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value, "V": int(v.value)}
    cb_build_mono_ms = (time.perf_counter() - t_b0) * 1000.0
    results["clickbench_5m"]["storage"]["LexToken"] = {
        "total_mb": sum(x["active_mb"] for x in cols_meta.values()),
        "raw_total_mb": sum(x["raw_mb"] for x in cols_meta.values()),
        "build_mono_16t_ms": cb_build_mono_ms,
        "train_total_ms": sum(x["train_ms"] for x in cols_meta.values()),
        "renum_total_ms": sum(x["renum_ms"] for x in cols_meta.values()),
        "enc16t_total_ms": sum(x["enc16t_ms"] for x in cols_meta.values()),
        "cols": cols_meta,
    }

    lr_p, lr_l, _lr_a = c_buf(LO_CB_R.encode()); hr_p, hr_l, _hr_a = c_buf(HI_CB_R.encode())
    lp_p, lp_l, _lp_a = c_buf(LO_CB_P.encode()); hp_p, hp_l, _hp_a = c_buf(HI_CB_P.encode())
    top_buf = np.zeros(100, dtype=np.uint32); perm_buf = np.zeros(N5, dtype=np.uint32)
    mn_id, mx_id = ctypes.c_uint32(), ctypes.c_uint32()
    for nt in (1, 16):
        tk = f"{nt}t"
        q1_ms, q2_ms, q3_ms, q4_ms, q5_ms, q6_ms, q7_ms = [ctypes.c_double() for _ in range(7)]
        c1 = lib.lex9_bench_range(h_cb, lex_cols["URL"], lr_p, lr_l, 1, hr_p, hr_l, 1, nt, ctypes.byref(q1_ms))
        c2 = lib.lex9_bench_range(h_cb, lex_cols["URL"], lp_p, lp_l, 1, hp_p, hp_l, 0, nt, ctypes.byref(q2_ms))
        lib.lex9_bench_minmax(h_cb, lex_cols["URL"], nt, ctypes.byref(mn_id), ctypes.byref(mx_id), ctypes.byref(q3_ms))
        lib.lex9_bench_topk(h_cb, lex_cols["URL"], 100, 1, nt, top_buf.ctypes.data_as(c_u32_p), ctypes.byref(q4_ms))
        assert top_buf.tolist() == cb_truth["q4"], f"CB Q4 mismatch {nt}"
        m5 = ctypes.c_uint64()
        lib.lex9_bench_latemat(h_cb, lex_cols["URL"], lex_cols["Title"], lr_p, lr_l, 1, hr_p, hr_l, 1, 100, nt, top_buf.ctypes.data_as(c_u32_p), ctypes.byref(m5), ctypes.byref(q5_ms))
        lib.lex9_bench_sort(h_cb, lex_cols["URL"], nt, perm_buf.ctypes.data_as(c_u32_p), ctypes.byref(q6_ms))
        sig_u = perm_sig(perm_buf)
        lib.lex9_bench_sort_2col(h_cb, lex_cols["Referer"], lex_cols["URL"], nt, perm_buf.ctypes.data_as(c_u32_p), ctypes.byref(q7_ms))
        sig_2 = perm_sig(perm_buf)
        assert int(c1) == cb_truth["q1"] and int(c2) == cb_truth["q2"] and int(m5.value) == cb_truth["q1"]
        assert top_buf.tolist() == cb_truth["q5_ids"] and sig_u == cb_truth["sig_u"] and sig_2 == cb_truth["sig_2"]
        assert url_5m[int(mn_id.value)].as_py() == cb_truth["q3"][0] and url_5m[int(mx_id.value)].as_py() == cb_truth["q3"][1]
        results["clickbench_5m"]["threads"][tk]["LexToken"] = {
            "Q1_Range_ms": q1_ms.value, "Q2_Prefix_ms": q2_ms.value, "Q3_MinMax_ms": q3_ms.value,
            "Q4_TopK100_ms": q4_ms.value, "Q5_LateMat_ms": q5_ms.value, "Q6a_Sort_ms": q6_ms.value, "Q7_2ColSort_ms": q7_ms.value
        }
        print(f"  CB LexToken [{tk}]: build={cb_build_mono_ms:.0f} Q1={q1_ms.value:.2f} Q2={q2_ms.value:.2f} Q3={q3_ms.value:.2f} Q4={q4_ms.value:.2f} Q5={q5_ms.value:.2f} Q6a={q6_ms.value:.1f} Q7={q7_ms.value:.1f} (0 ERR)")

    # Sampling sweep on URL 5M: 0.2% (10K), 1.0% (50K), 5.0% (250K)
    for scap, pct in [(10000, "0.2%"), (50000, "1.0%"), (250000, "5.0%")]:
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        scidx = lib.lex9_build_col(h_cb, cid_u5, 65535, 16, 2.0, scap, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                   ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        rq1, sq6 = ctypes.c_double(), ctypes.c_double()
        cc1 = lib.lex9_bench_range(h_cb, scidx, lr_p, lr_l, 1, hr_p, hr_l, 1, 16, ctypes.byref(rq1))
        lib.lex9_bench_sort(h_cb, scidx, 16, perm_buf.ctypes.data_as(c_u32_p), ctypes.byref(sq6))
        assert int(cc1) == cb_truth["q1"] and perm_sig(perm_buf) == cb_truth["sig_u"]
        results["clickbench_5m"]["sampling_sweep_url_5m"].append({
            "sample_cap": scap, "sample_pct": pct, "active_mb": amb.value, "ratio": rat.value, "V": int(v.value),
            "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value,
            "total_build_ms": tr.value + rn.value + en.value, "Q1_16t_ms": rq1.value, "Q6a_16t_ms": sq6.value
        })
        print(f"  Sampling Sweep URL 5M ({pct}={scap}): train={tr.value:.1f}ms enc={en.value:.1f}ms MB={amb.value:.1f} Q1={rq1.value:.2f} Q6a={sq6.value:.1f}")

    # Part 4 helper on same loaded 5M URL corpus!
    print("=== [Part 4] GlobalLexUnion Multi-RG Scaling (G=20, 200, 1000) & High-V Stress ===")
    con_g = duckdb.connect(); con_g.execute("SET threads=16; SET default_collation='binary';")
    con_g.register("u5", pa.table({"URL": url_5m}))
    gt_u5_distinct = con_g.execute("SELECT count(DISTINCT URL) FROM u5;").fetchone()[0]
    gt_u5_agg1 = con_g.execute(f"SELECT count(DISTINCT URL) FROM u5 WHERE URL >= '{LO_CB_R}' AND URL <= '{HI_CB_R}';").fetchone()[0]
    con_g.close()

    # Single-RG canonical vs homomorphic AGG1 overhead check
    d_can_ms, d_hom_ms = ctypes.c_double(), ctypes.c_double()
    d_can = lib.lex9_bench_range_distinct(h_cb, lex_cols["URL"], lr_p, lr_l, 1, hr_p, hr_l, 1, 0, 16, ctypes.byref(d_can_ms))
    d_hom = lib.lex9_bench_range_distinct(h_cb, lex_cols["URL"], lr_p, lr_l, 1, hr_p, hr_l, 1, 1, 16, ctypes.byref(d_hom_ms))
    d_can_1t_ms, d_hom_1t_ms = ctypes.c_double(), ctypes.c_double()
    lib.lex9_bench_range_distinct(h_cb, lex_cols["URL"], lr_p, lr_l, 1, hr_p, hr_l, 1, 0, 1, ctypes.byref(d_can_1t_ms))
    lib.lex9_bench_range_distinct(h_cb, lex_cols["URL"], lr_p, lr_l, 1, hr_p, hr_l, 1, 1, 1, ctypes.byref(d_hom_1t_ms))
    assert int(d_can) == gt_u5_agg1 and int(d_hom) == gt_u5_agg1
    results["multi_rg_5m_url"]["single_rg_agg1"] = {
        "distinct_count": int(gt_u5_agg1),
        "canonical_1t_ms": d_can_1t_ms.value, "homomorphic_1t_ms": d_hom_1t_ms.value,
        "canonical_16t_ms": d_can_ms.value, "homomorphic_16t_ms": d_hom_ms.value,
    }

    for G in (20, 200, 1000):
        mb_g, bms_g, umb_g, ums_g = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        svg_g, u_g = ctypes.c_uint64(), ctypes.c_uint32()
        midx = lib.lex9_build_multi_rg(h_cb, cid_u5, G, 65535, 16, ctypes.byref(mb_g), ctypes.byref(bms_g),
                                       ctypes.byref(umb_g), ctypes.byref(ums_g), ctypes.byref(svg_g), ctypes.byref(u_g))
        rg_ms, tk_ms, stot_ms, sun_ms, sloc_ms, smg_ms = [ctypes.c_double() for _ in range(6)]
        sk_u = ctypes.c_uint32()
        rc = lib.lex9_mrg_bench_range(h_cb, midx, lr_p, lr_l, 1, hr_p, hr_l, 1, 1, 16, ctypes.byref(sk_u), ctypes.byref(rg_ms))
        lib.lex9_mrg_bench_topk(h_cb, midx, 100, 0, 16, top_buf.ctypes.data_as(c_u32_p), ctypes.byref(tk_ms))
        assert int(rc) == cb_truth["q1"] and top_buf.tolist() == cb_truth["q4"], f"MultiRG G={G} TopK mismatch"
        tk_leg_ms = ctypes.c_double()
        if G == 20:
            lib.lex9_mrg_bench_topk(h_cb, midx, 100, 1, 16, top_buf.ctypes.data_as(c_u32_p), ctypes.byref(tk_leg_ms))
            assert top_buf.tolist() == cb_truth["q4"]

        lib.lex9_mrg_bench_sort(h_cb, midx, 16, perm_buf.ctypes.data_as(c_u32_p), ctypes.byref(stot_ms), ctypes.byref(sun_ms), ctypes.byref(sloc_ms), ctypes.byref(smg_ms))
        assert perm_sig(perm_buf) == cb_truth["sig_u"], f"MultiRG G={G} Sort mismatch"

        dist_full_ms, dist_agg1_ms = ctypes.c_double(), ctypes.c_double()
        dfull = lib.lex9_mrg_bench_distinct(h_cb, midx, None, 0, 1, None, 0, 1, 16, ctypes.byref(dist_full_ms))
        dagg1 = lib.lex9_mrg_bench_distinct(h_cb, midx, lr_p, lr_l, 1, hr_p, hr_l, 1, 16, ctypes.byref(dist_agg1_ms))
        assert int(dfull) == gt_u5_distinct and int(dagg1) == gt_u5_agg1, f"MultiRG G={G} Distinct mismatch"

        row_g = {
            "G": G, "col_mb": mb_g.value, "build_16t_ms": bms_g.value,
            "union_meta_mb": umb_g.value, "union_build_ms": ums_g.value, "sum_vg": int(svg_g.value), "U_unique": int(u_g.value),
            "range_16t_ms": rg_ms.value, "topk_union_16t_ms": tk_ms.value,
            "topk_legacy_pairwise_16t_ms": tk_leg_ms.value if G == 20 else None,
            "sort_16t_total_ms": stot_ms.value, "sort_union_ms": sun_ms.value, "sort_local_ms": sloc_ms.value, "sort_merge_ms": smg_ms.value,
            "distinct_full_16t_ms": dist_full_ms.value, "distinct_agg1_16t_ms": dist_agg1_ms.value,
        }
        results["multi_rg_5m_url"]["rows"].append(row_g)
        print(f"  Multi-RG G={G}: col={mb_g.value:.1f}MB meta={umb_g.value:.2f}MB u_ms={ums_g.value:.1f} topk={tk_ms.value:.2f}ms sort={stot_ms.value:.1f}ms dist_full={dist_full_ms.value:.1f}ms dist_agg1={dist_agg1_ms.value:.1f}ms (0 ERR)")

    st_ms, st_mb, st_svg, st_u = ctypes.c_double(), ctypes.c_double(), ctypes.c_uint64(), ctypes.c_uint32()
    lib.lex9_stress_union_high_v(h_cb, cid_u5, 1000, 65535, ctypes.byref(st_ms), ctypes.byref(st_mb), ctypes.byref(st_svg), ctypes.byref(st_u))
    results["multi_rg_5m_url"]["stress_1000rg_high_v"] = {
        "G": 1000, "sum_vg": int(st_svg.value), "U_unique": int(st_u.value),
        "union_build_ms": st_ms.value, "union_meta_mb": st_mb.value,
        "legacy_pairwise_est_gb": (1000 * 999 / 2) * (st_svg.value / 1000.0) * 18.0 / (1024.0 ** 3),
    }
    print(f"  High-V G=1000 Stress: sum_Vg={st_svg.value:,}, U={st_u.value:,}, union_build={st_ms.value:.1f}ms, meta={st_mb.value:.2f}MB (vs {results['multi_rg_5m_url']['stress_1000rg_high_v']['legacy_pairwise_est_gb']:.1f} GB pairwise!)")
finally:
    lib.lex9_destroy(h_cb)
gc.collect()

# ============================================================================
# Part 3: Microarchitectural RDTSCP & Build Breakdown (ClickBench 1M URL)
# ============================================================================
print("=== [Part 3] Microarchitectural RDTSCP Profiling (1t ClickBench 1M URL) ===")
h_ma = lib.lex9_create()
try:
    cid_u1 = arrow_str_to_cpp_corpus(h_ma, url_1m)
    rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
    lc1 = lib.lex9_build_col(h_ma, cid_u1, 65535, 16, 2.0, 50000, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                             ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
    h_mb, h_v, h_int, h_ms = ctypes.c_double(), ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_double()
    hc1 = lib.lex9_build_hope_col(h_ma, cid_u1, 16, ctypes.byref(h_mb), ctypes.byref(h_v), ctypes.byref(h_int), ctypes.byref(h_ms))
    f_ms = ctypes.c_double()
    fc1 = lib.lex9_build_fsst_col(h_ma, cid_u1, 16, ctypes.byref(f_ms))
    results["microarch_1m_url"]["build"] = {
        "raw_mb": rmb.value, "lextoken_mb": amb.value, "lextoken_16t_ms": tr.value + rn.value + en.value,
        "lex_train_ms": tr.value, "lex_renum_ms": rn.value, "lex_enc16t_ms": en.value,
        "hope_mb": h_mb.value, "hope_16t_ms": h_ms.value, "hope_internal": int(h_int.value),
        "fsst_phys_16t_ms": f_ms.value,
    }
    lr_p, lr_l, _ = c_buf(LO_CB_R.encode()); hr_p, hr_l, _ = c_buf(HI_CB_R.encode())
    ref_r_cnt, ref_s_sig = None, None
    for vid, vname in [(0, "Raw_Uncomp"), (1, "FSST_Decode"), (2, "HOPE_ALM16"), (3, "LexToken_NoLUT0"), (4, "LexToken_Full")]:
        wms, cy, bpr, clpr, brpr, slp = [ctypes.c_double() for _ in range(6)]
        chk = ctypes.c_uint64()
        lib.lex9_profile_microarch_range(h_ma, cid_u1, lc1, hc1, fc1, vid, lr_p, lr_l, hr_p, hr_l,
                                         ctypes.byref(wms), ctypes.byref(cy), ctypes.byref(bpr), ctypes.byref(clpr),
                                         ctypes.byref(brpr), ctypes.byref(slp), ctypes.byref(chk))
        if ref_r_cnt is None: ref_r_cnt = int(chk.value)
        else: assert int(chk.value) == ref_r_cnt, f"Microarch range parity err on {vname}"
        results["microarch_1m_url"]["range"].append({
            "variant": vname, "wall_ms": wms.value, "cycles_per_row": cy.value,
            "bytes_per_row": bpr.value, "cache_lines_per_row": clpr.value, "branches_per_row": brpr.value, "slow_pct": slp.value
        })
        print(f"  MA Range [{vname}]: {wms.value:.2f}ms, {cy.value:.1f} cyc/row, {bpr.value:.1f} B/row, {clpr.value:.2f} CL/row, slow={slp.value:.2f}%")
    for vid, vname in [(0, "Duck12B_Raw"), (1, "FSST_DecodeSort"), (2, "HOPE_ALM16"), (3, "LexToken_NoHead"), (4, "LexToken_Full")]:
        wms, cy, bpr, slp = [ctypes.c_double() for _ in range(4)]
        chk = ctypes.c_uint64()
        lib.lex9_profile_microarch_sort(h_ma, cid_u1, lc1, hc1, fc1, vid, ctypes.byref(wms), ctypes.byref(cy),
                                        ctypes.byref(bpr), ctypes.byref(slp), ctypes.byref(chk))
        if ref_s_sig is None: ref_s_sig = int(chk.value)
        else: assert int(chk.value) == ref_s_sig, f"Microarch sort parity err on {vname}"
        results["microarch_1m_url"]["sort"].append({
            "variant": vname, "wall_ms": wms.value, "cycles_per_row": cy.value,
            "bytes_per_row": bpr.value, "residual_or_slow_pct": slp.value
        })
        print(f"  MA Sort  [{vname}]: {wms.value:.1f}ms, {cy.value:.1f} cyc/row, {bpr.value:.1f} B/rec, slow/res={slp.value:.2f}%")
finally:
    lib.lex9_destroy(h_ma)
del url_1m
gc.collect()

# ============================================================================
# Part 2: Unified TPC-H SF=1 (6M/1.5M) & TPC-H SF=2 (12M, BOTH 1t & 16t!)
# ============================================================================
def run_tpch_suite(sf: int, db_path: str, out_dict: dict, include_orders: bool):
    print(f"=== [Part 2] TPC-H SF={sf} Prepared Benchmark ===")
    gcon = duckdb.connect(); gcon.execute(f"SET threads=16; SET default_collation='binary'; INSTALL tpch; LOAD tpch; CALL dbgen(sf={sf});")
    li = gcon.execute("SELECT (row_number() OVER () - 1)::UINTEGER AS row_id, l_comment, l_shipinstruct FROM lineitem").fetch_arrow_table()
    od = gcon.execute("SELECT (row_number() OVER () - 1)::UINTEGER AS o_id, o_comment FROM orders").fetch_arrow_table() if include_orders else None
    gcon.close()
    li = pa.table({"row_id": li["row_id"].combine_chunks().cast(pa.uint32()),
                   "l_comment": li["l_comment"].combine_chunks().cast(pa.large_string()),
                   "l_shipinstruct": li["l_shipinstruct"].combine_chunks().cast(pa.large_string())})
    if od is not None:
        od = pa.table({"o_id": od["o_id"].combine_chunks().cast(pa.uint32()),
                       "o_comment": od["o_comment"].combine_chunks().cast(pa.large_string())})

    LO_L, HI_L = "furiously ", "furiously special requests."
    LO_P, HI_P = "regular ", "regular0"
    truth_t = {}
    for arm, dbp, comp in [("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"), ("DuckDB_1.5.6_FSST", db_path, "fsst")]:
        clean_db(dbp)
        con = duckdb.connect(dbp)
        con.execute(f"SET threads=16; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
        t0 = time.perf_counter()
        con.register("li_src", li); con.execute("CREATE TABLE lineitem AS SELECT * FROM li_src;")
        if od is not None:
            con.register("od_src", od); con.execute("CREATE TABLE orders AS SELECT * FROM od_src;")
        if dbp != ":memory:": con.execute("CHECKPOINT;")
        bms = (time.perf_counter() - t0) * 1000.0
        fmb = os.path.getsize(dbp) / (1024.0 * 1024.0) if dbp != ":memory:" else None
        for _ in range(2): con.execute("SELECT count(*), sum(length(l_comment)), sum(length(l_shipinstruct)) FROM lineitem;").fetchall()
        out_dict["storage"][arm] = {"build_ms": bms, "file_mb": fmb}

        con.execute("PREPARE pl1 AS SELECT count(*) FROM lineitem WHERE l_comment >= $1 AND l_comment <= $2;")
        con.execute("PREPARE pl2 AS SELECT count(*) FROM lineitem WHERE l_comment >= $1 AND l_comment < $2;")
        con.execute("PREPARE pl3 AS SELECT min(l_comment), max(l_comment) FROM lineitem WHERE length(l_comment) > 0;")
        con.execute("PREPARE pl4 AS SELECT row_id FROM lineitem ORDER BY l_comment DESC, row_id ASC LIMIT 100;")
        con.execute("PREPARE pl5 AS SELECT row_id, l_shipinstruct, l_comment FROM lineitem WHERE l_comment >= $1 AND l_comment <= $2 ORDER BY l_comment DESC, row_id ASC LIMIT 100;")

        for nt in (1, 16):
            con.execute(f"SET threads={nt};"); tk = f"{nt}t"
            m1, r1 = median_ms(lambda: con.execute(f"EXECUTE pl1('{LO_L}', '{HI_L}');").fetchone()[0])
            m2, r2 = median_ms(lambda: con.execute(f"EXECUTE pl2('{LO_P}', '{HI_P}');").fetchone()[0])
            m3, r3 = median_ms(lambda: con.execute("EXECUTE pl3;").fetchone())
            m4, r4 = median_ms(lambda: con.execute("EXECUTE pl4;").fetchnumpy()["row_id"].tolist())
            m5, r5 = median_ms(lambda: con.execute(f"EXECUTE pl5('{LO_L}', '{HI_L}');").fetchall())
            ms_l, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM lineitem ORDER BY l_comment ASC, row_id ASC;"))
            sig_l = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
            cur = {"l1": int(r1), "l2": int(r2), "l3": list(r3), "l4": list(map(int, r4)),
                   "l5_ids": [int(x[0]) for x in r5], "sig_l": sig_l}
            if od is not None:
                ms_o, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT o_id FROM orders ORDER BY o_comment ASC, o_id ASC;"))
                cur["sig_o"] = perm_sig(con.execute("SELECT o_id FROM _s;").fetchnumpy()["o_id"])
            con.execute("DROP TABLE IF EXISTS _s;")
            if not truth_t: truth_t.update(cur)
            else:
                for k in cur: assert cur[k] == truth_t[k], f"TPCH SF={sf} {arm} {tk} {k} mismatch!"
            dd = {"L_Range_ms": m1, "L_Prefix_ms": m2, "L_MinMax_ms": m3, "L_TopK100_ms": m4, "L_LateMat100_ms": m5, "L_Sort_ms": ms_l}
            if od is not None: dd["O_Sort_ms"] = ms_o
            out_dict["threads"].setdefault(tk, {})[arm] = dd
            print(f"  TPCH SF={sf} {arm} [{tk} Prep]: build={bms:.0f} R={m1:.2f} P={m2:.2f} MM={m3:.2f} TK={m4:.2f} LM={m5:.2f} Sort={ms_l:.1f}")
        con.close(); clean_db(dbp)

    # PyArrow for SF=1 and SF=2
    lc_arr = li["l_comment"].combine_chunks()
    iters_pa_sort = 5 if sf == 1 else 3
    for nt in (1, 16):
        pa.set_cpu_count(nt); pa.set_io_thread_count(nt); tk = f"{nt}t"
        m1, r1 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(lc_arr, LO_L), pc.less_equal(lc_arr, HI_L))).as_py())
        m2, r2 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(lc_arr, LO_P), pc.less(lc_arr, HI_P))).as_py())
        def pa_l3():
            mm = pc.min_max(lc_arr).as_py()
            return [mm["min"], mm["max"]]
        m3, r3 = median_ms(pa_l3)
        m4, r4 = median_ms(lambda: li.take(pc.select_k_unstable(li, k=100, sort_keys=[("l_comment", "descending"), ("row_id", "ascending")]))["row_id"].to_numpy().tolist())
        def pa_l5():
            sub = li.filter(pc.and_kleene(pc.greater_equal(lc_arr, LO_L), pc.less_equal(lc_arr, HI_L))).combine_chunks()
            return sub.take(pc.select_k_unstable(sub, k=100, sort_keys=[("l_comment", "descending"), ("row_id", "ascending")]))["row_id"].to_numpy().tolist()
        m5, r5 = median_ms(pa_l5)
        ms_l, sl = median_ms(lambda: pc.sort_indices(li, sort_keys=[("l_comment", "ascending"), ("row_id", "ascending")]).to_numpy(), warmup=1, iters=iters_pa_sort)
        assert int(r1) == truth_t["l1"] and int(r2) == truth_t["l2"] and list(r3) == truth_t["l3"] and r4 == truth_t["l4"] and r5 == truth_t["l5_ids"] and perm_sig(sl) == truth_t["sig_l"]
        dd_pa = {"L_Range_ms": m1, "L_Prefix_ms": m2, "L_MinMax_ms": m3, "L_TopK100_ms": m4, "L_LateMat100_ms": m5, "L_Sort_ms": ms_l}
        if od is not None:
            ms_o, so = median_ms(lambda: pc.sort_indices(od, sort_keys=[("o_comment", "ascending"), ("o_id", "ascending")]).to_numpy(), warmup=1, iters=iters_pa_sort)
            assert perm_sig(so) == truth_t["sig_o"]
            dd_pa["O_Sort_ms"] = ms_o
        out_dict["threads"][tk]["PyArrow_25.0"] = dd_pa

    h_tp = lib.lex9_create()
    try:
        lc_col = li["l_comment"].combine_chunks()
        c_lc = arrow_str_to_cpp_corpus(h_tp, lc_col)
        c_ls = arrow_str_to_cpp_corpus(h_tp, li["l_shipinstruct"].combine_chunks())
        c_oc = arrow_str_to_cpp_corpus(h_tp, od["o_comment"].combine_chunks()) if od is not None else -1
        del li, od; gc.collect()

        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        t_b0 = time.perf_counter()
        col_lc = lib.lex9_build_col(h_tp, c_lc, 65535, 16, 2.0, 50000, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                    ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        lc_meta = {"raw_mb": rmb.value, "active_mb": amb.value, "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value}
        col_ls = lib.lex9_build_col(h_tp, c_ls, 65535, 16, 2.0, 50000, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                    ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        ls_meta = {"raw_mb": rmb.value, "active_mb": amb.value, "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value}
        oc_meta = None
        if c_oc >= 0:
            col_oc = lib.lex9_build_col(h_tp, c_oc, 65535, 16, 2.0, 50000, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                        ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
            oc_meta = {"raw_mb": rmb.value, "active_mb": amb.value, "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value}
        lex_bms = (time.perf_counter() - t_b0) * 1000.0
        tot_mb = lc_meta["active_mb"] + ls_meta["active_mb"] + (oc_meta["active_mb"] if oc_meta else 0.0)
        raw_mb_tot = lc_meta["raw_mb"] + ls_meta["raw_mb"] + (oc_meta["raw_mb"] if oc_meta else 0.0)
        out_dict["storage"]["LexToken"] = {
            "build_16t_ms": lex_bms, "active_mb": tot_mb, "raw_mb": raw_mb_tot,
            "lc": lc_meta, "ls": ls_meta, "oc": oc_meta
        }

        ll_p, ll_l, _ = c_buf(LO_L.encode()); hl_p, hl_l, _ = c_buf(HI_L.encode())
        lp_p, lp_l, _ = c_buf(LO_P.encode()); hp_p, hp_l, _ = c_buf(HI_P.encode())
        top_t = np.zeros(100, dtype=np.uint32); perm_l = np.zeros(len(lc_col), dtype=np.uint32)
        perm_o = np.zeros(1500000 * sf, dtype=np.uint32) if include_orders else None
        mn_i, mx_i = ctypes.c_uint32(), ctypes.c_uint32()

        for nt in (1, 16):
            tk = f"{nt}t"
            m1, m2, m3, m4, m5, ms_l, ms_o = [ctypes.c_double() for _ in range(7)]
            r1 = lib.lex9_bench_range(h_tp, col_lc, ll_p, ll_l, 1, hl_p, hl_l, 1, nt, ctypes.byref(m1))
            r2 = lib.lex9_bench_range(h_tp, col_lc, lp_p, lp_l, 1, hp_p, hp_l, 0, nt, ctypes.byref(m2))
            lib.lex9_bench_minmax(h_tp, col_lc, nt, ctypes.byref(mn_i), ctypes.byref(mx_i), ctypes.byref(m3))
            lib.lex9_bench_topk(h_tp, col_lc, 100, 1, nt, top_t.ctypes.data_as(c_u32_p), ctypes.byref(m4))
            assert top_t.tolist() == truth_t["l4"]
            mm5 = ctypes.c_uint64()
            lib.lex9_bench_latemat(h_tp, col_lc, col_ls, ll_p, ll_l, 1, hl_p, hl_l, 1, 100, nt, top_t.ctypes.data_as(c_u32_p), ctypes.byref(mm5), ctypes.byref(m5))
            lib.lex9_bench_sort(h_tp, col_lc, nt, perm_l.ctypes.data_as(c_u32_p), ctypes.byref(ms_l))
            assert int(r1) == truth_t["l1"] and int(r2) == truth_t["l2"] and int(mm5.value) == truth_t["l1"] and top_t.tolist() == truth_t["l5_ids"]
            assert perm_sig(perm_l) == truth_t["sig_l"] and lc_col[int(mn_i.value)].as_py() == truth_t["l3"][0] and lc_col[int(mx_i.value)].as_py() == truth_t["l3"][1]
            dd = {"L_Range_ms": m1.value, "L_Prefix_ms": m2.value, "L_MinMax_ms": m3.value,
                  "L_TopK100_ms": m4.value, "L_LateMat100_ms": m5.value, "L_Sort_ms": ms_l.value}
            if include_orders:
                lib.lex9_bench_sort(h_tp, col_oc, nt, perm_o.ctypes.data_as(c_u32_p), ctypes.byref(ms_o))
                assert perm_sig(perm_o) == truth_t["sig_o"]
                dd["O_Sort_ms"] = ms_o.value
            out_dict["threads"][tk]["LexToken"] = dd
            print(f"  TPCH SF={sf} LexToken [{tk}]: build={lex_bms:.0f} MB={tot_mb:.1f} R={m1.value:.2f} P={m2.value:.2f} MM={m3.value:.2f} TK={m4.value:.2f} LM={m5.value:.2f} Sort={ms_l.value:.1f}")
    finally:
        lib.lex9_destroy(h_tp)
    gc.collect()


run_tpch_suite(1, TMP_DB_TP1, results["tpch_sf1"], include_orders=True)
run_tpch_suite(2, TMP_DB_TP2, results["tpch_sf2"], include_orders=False)

# ============================================================================
# Part 5: General Overlapping-Rule Cold Range Join (Fact 3M x 10K Rules, Depth ~3x)
# ============================================================================
print("=== [Part 5] Overlapping-Rule Cold Range Join (Fact 3M x 10K Overlapping Rules) ===")
NF = len(fact_url_3m)
con_tmp = duckdb.connect(); con_tmp.execute("SET threads=16; SET default_collation='binary';")
con_tmp.register("f3", pa.table({"fact_id": pa.array(np.arange(NF, dtype=np.uint32), pa.uint32()), "URL": fact_url_3m}))
sorted_u = con_tmp.execute("SELECT DISTINCT URL FROM f3 WHERE length(URL) > 0 ORDER BY URL ASC;").fetchnumpy()["URL"].tolist()
con_tmp.close()

M_OVERLAP = 10000
step_r = max(1, (len(sorted_u) - 10) // M_OVERLAP)
r_lo_list, r_hi_list = [], []
for idx in range(M_OVERLAP):
    base = min(idx * step_r, len(sorted_u) - 20)
    lo_s = sorted_u[base]
    # Half narrow sub-intervals + half wide ~3x-overlapping intervals + nesting!
    span = 1 if (idx % 3 == 0) else (3 if (idx % 3 == 1) else 5)
    hi_idx = min(len(sorted_u) - 1, base + step_r * span)
    hi_s = sorted_u[hi_idx]
    if lo_s < hi_s:
        r_lo_list.append(lo_s)
        r_hi_list.append(hi_s)

M_ACT = len(r_lo_list)
fact_tbl_3m = pa.table({"fact_id": pa.array(np.arange(NF, dtype=np.uint32), pa.uint32()), "URL": fact_url_3m})
rules_tbl = pa.table({"rule_id": pa.array(np.arange(M_ACT, dtype=np.uint32), pa.uint32()),
                      "lo": pa.array(r_lo_list, pa.large_string()), "hi": pa.array(r_hi_list, pa.large_string())})
rj_truth = {}
for arm, dbp, comp in [("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"), ("DuckDB_1.5.6_FSST", TMP_DB_RJ, "fsst")]:
    clean_db(dbp)
    con = duckdb.connect(dbp)
    con.execute(f"SET threads=16; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    con.register("fs", fact_tbl_3m); con.register("rs", rules_tbl)
    con.execute("CREATE TABLE fact AS SELECT * FROM fs; CREATE TABLE rules AS SELECT * FROM rs;")
    if dbp != ":memory:": con.execute("CHECKPOINT;")
    for _ in range(2): con.execute("SELECT count(*), sum(length(URL)) FROM fact; SELECT count(*), sum(length(lo)) FROM rules;").fetchall()
    sql_rj = "SELECT count(*)::BIGINT, sum(f.fact_id::HUGEINT * 1315423911 + r.rule_id + 1) FROM fact f JOIN rules r ON f.URL >= r.lo AND f.URL < r.hi;"
    for nt in (1, 16):
        con.execute(f"SET threads={nt};"); tk = f"{nt}t"
        ms_j, res_j = median_ms(lambda: con.execute(sql_rj).fetchone(), warmup=1, iters=3)
        prs, chk128 = int(res_j[0]), int(res_j[1]) & ((1 << 64) - 1)
        if not rj_truth: rj_truth = {"pairs": prs, "checksum": chk128}
        else: assert prs == rj_truth["pairs"] and chk128 == rj_truth["checksum"], f"Overlap Join mismatch on {arm} {tk}"
        results["overlapping_range_join_3m"].setdefault(tk, {})[arm] = ms_j
        print(f"  OverlapJoin {arm} [{tk}]: {ms_j:.2f} ms (pairs={prs:,})")
    con.close(); clean_db(dbp)

h_rj = lib.lex9_create()
try:
    cf = arrow_str_to_cpp_corpus(h_rj, fact_url_3m)
    crlo = arrow_str_to_cpp_corpus(h_rj, rules_tbl["lo"])
    crhi = arrow_str_to_cpp_corpus(h_rj, rules_tbl["hi"])
    del fact_url_3m, fact_tbl_3m, rules_tbl, sorted_u, url_5m, url_c; gc.collect()
    rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
    fidx = lib.lex9_build_col(h_rj, cf, 65535, 16, 2.0, 50000, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                              ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
    r_mb = ctypes.c_double()
    rt_idx = lib.lex9_build_rule_table(h_rj, crlo, crhi, 65535, 16, ctypes.byref(r_mb))
    results["overlapping_range_join_3m"]["M_rules"] = M_ACT
    results["overlapping_range_join_3m"]["fact_mb"] = amb.value
    results["overlapping_range_join_3m"]["rules_mb"] = r_mb.value
    results["overlapping_range_join_3m"]["pairs"] = rj_truth["pairs"]
    for nt in (1, 16):
        tk = f"{nt}t"
        prs, chk = ctypes.c_uint64(), ctypes.c_uint64()
        tms, bms, pms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        acc, rej, strad = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        el_k, max_d = ctypes.c_uint32(), ctypes.c_uint32()
        lib.lex9_bench_overlap_join(h_rj, fidx, rt_idx, nt, ctypes.byref(prs), ctypes.byref(chk),
                                    ctypes.byref(tms), ctypes.byref(bms), ctypes.byref(pms),
                                    ctypes.byref(acc), ctypes.byref(rej), ctypes.byref(strad), ctypes.byref(el_k), ctypes.byref(max_d))
        assert int(prs.value) == rj_truth["pairs"] and int(chk.value) == rj_truth["checksum"], f"OverlapJoin Lex mismatch {tk}"
        results["overlapping_range_join_3m"][tk]["LexToken"] = {
            "total_ms": tms.value, "bridge_dir_ms": bms.value, "probe_ms": pms.value,
            "o1_accepts": int(acc.value), "o1_rejects": int(rej.value), "straddles": int(strad.value),
            "o1_pct": 100.0 * (acc.value + rej.value) / NF,
            "elem_buckets": int(el_k.value), "max_overlap_depth": int(max_d.value)
        }
        print(f"  OverlapJoin LexToken [{tk}]: {tms.value:.2f}ms (dir={bms.value:.2f}, probe={pms.value:.2f}, O1={100.0*(acc.value+rej.value)/NF:.2f}%, K={el_k.value:,}, depth={max_d.value}, 0 ERR)")
finally:
    lib.lex9_destroy(h_rj)

os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"E009_ALL_DONE -> {OUT_JSON}")
