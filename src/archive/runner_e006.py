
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
LIB_PATH = f"{ROOT}/observed/prior_runs/liblextoken_e006.so"
OUT_JSON = f"{ROOT}/observed/prior_runs/e006.json"
TMP_DB_CB = f"{ROOT}/results/tmpdir/_tmp_e006_cb_fsst.duckdb"
TMP_DB_TP = f"{ROOT}/results/tmpdir/_tmp_e006_tp_fsst.duckdb"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex6_create.restype = ctypes.c_void_p
lib.lex6_destroy.argtypes = [ctypes.c_void_p]
lib.lex6_self_test.restype = ctypes.c_int
lib.lex6_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex6_load_corpus_raw.restype = ctypes.c_int
lib.lex6_build_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u32_p
]
lib.lex6_build_col.restype = ctypes.c_int
lib.lex6_build_hope_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_dbl_p, c_u32_p, c_u32_p, c_u32_p, c_dbl_p
]
lib.lex6_build_hope_col.restype = ctypes.c_int
lib.lex6_decode_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32, c_u32_p]
lib.lex6_bench_range.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex6_bench_range.restype = ctypes.c_uint64
lib.lex6_bench_minmax.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_u32_p, c_dbl_p]
lib.lex6_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex6_bench_latemat.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, c_u32_p, c_u64_p, c_dbl_p
]
lib.lex6_bench_latemat.restype = ctypes.c_uint32
lib.lex6_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex6_bench_sort_2col.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex6_hope_bench_range.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex6_hope_bench_range.restype = ctypes.c_uint64
lib.lex6_hope_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex6_hope_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]

assert lib.lex6_self_test() == 0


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
    return lib.lex6_load_corpus_raw(h, len(arr), offs_buf.ctypes.data_as(c_u64_p), data_buf.ctypes.data_as(c_u8_p))


def sanitize_binary_chunk(arr: pa.Array) -> pa.Array:
    try:
        return arr.cast(pa.large_string())
    except Exception:
        lst = arr.to_pylist()
        fixed = [b.decode("utf-8", "replace") if isinstance(b, (bytes, bytearray)) else ("" if b is None else str(b)) for b in lst]
        return pa.array(fixed, type=pa.large_string())


results = {
    "duckdb_version": duckdb.__version__,
    "pyarrow_version": pa.__version__,
    "clickbench_5m_upgrade": {"storage": {}, "threads": {}},
    "tpch_sf1_upgrade": {"storage": {}, "threads": {}},
    "hope_alm16_comparison": {},
}

# ============================================================================
# Part 1: ClickBench 5M Upgrade (FirstToken3WayLUT + Skew-Proof 2-Tier 2-Col)
# ============================================================================
print("=== [Part 1] ClickBench 5M Upgrade Showdown ===")
shards = sorted(glob.glob(f"{ROOT}/data/clickbench/hits_*.parquet"), key=lambda x: int(x.split("_")[-1].split(".")[0]))
url_chunks, ref_chunks, tit_chunks = [], [], []
for sf in shards:
    t = pq.ParquetFile(sf).read(columns=["URL", "Referer", "Title"])
    url_chunks.append(sanitize_binary_chunk(t["URL"].combine_chunks()))
    ref_chunks.append(sanitize_binary_chunk(t["Referer"].combine_chunks()))
    tit_chunks.append(sanitize_binary_chunk(t["Title"].combine_chunks()))

url_col = pa.chunked_array(url_chunks).combine_chunks()
ref_col = pa.chunked_array(ref_chunks).combine_chunks()
tit_col = pa.chunked_array(tit_chunks).combine_chunks()
N = len(url_col)
arrow_tbl = pa.table({"row_id": pa.array(np.arange(N, dtype=np.uint32), type=pa.uint32()),
                      "URL": url_col, "Referer": ref_col, "Title": tit_col})
LO_RANGE, HI_RANGE = "http://smeshariki.ru/", "http://stalker-"
LO_PREF, HI_PREF = "http://irr.ru/", "http://irr.ru0"

cb_truth = {}
for arm_name, db_path, comp in [
    ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
    ("DuckDB_1.5.6_FSST", TMP_DB_CB, "fsst"),
]:
    if db_path != ":memory:" and os.path.exists(db_path):
        os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute(f"SET threads=16; SET memory_limit='32GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    t0 = time.perf_counter()
    con.register("src", arrow_tbl)
    con.execute("CREATE TABLE hits AS SELECT * FROM src;")
    if db_path != ":memory:":
        con.execute("CHECKPOINT;")
    bms = (time.perf_counter() - t0) * 1000.0
    codecs = {}
    for cn, co, cnt in con.execute("SELECT column_name, compression, count(*) FROM pragma_storage_info('hits') WHERE column_name IN ('URL','Referer','Title') GROUP BY 1,2").fetchall():
        codecs.setdefault(cn, {})[str(co)] = int(cnt)
    fmb = os.path.getsize(db_path) / (1024.0 * 1024.0) if db_path != ":memory:" else None
    results["clickbench_5m_upgrade"]["storage"][arm_name] = {"build_ms": bms, "file_mb": fmb, "codecs": codecs}
    for _ in range(2):
        con.execute("SELECT count(*), sum(length(URL)), sum(length(Referer)), sum(length(Title)) FROM hits;").fetchall()
    for nt in (1, 16):
        con.execute(f"SET threads={nt};")
        tk = f"{nt}t"
        q1_ms, q1 = median_ms(lambda: con.execute(f"SELECT count(*) FROM hits WHERE URL >= '{LO_RANGE}' AND URL <= '{HI_RANGE}';").fetchone()[0])
        q2_ms, q2 = median_ms(lambda: con.execute(f"SELECT count(*) FROM hits WHERE URL >= '{LO_PREF}' AND URL < '{HI_PREF}';").fetchone()[0])
        q5_ms, q5 = median_ms(lambda: con.execute(f"SELECT row_id, Title, URL FROM hits WHERE URL >= '{LO_RANGE}' AND URL <= '{HI_RANGE}' ORDER BY URL DESC, row_id ASC LIMIT 100;").fetchall())
        q6a_ms, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM hits ORDER BY URL ASC, row_id ASC;"))
        sig_u = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        q7_ms, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM hits ORDER BY Referer ASC, URL ASC, row_id ASC;"))
        sig_2c = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        con.execute("DROP TABLE IF EXISTS _s;")
        cur = {"q1": int(q1), "q2": int(q2), "q5_ids": [int(r[0]) for r in q5], "sig_u": sig_u, "sig_2c": sig_2c}
        if not cb_truth:
            cb_truth.update(cur)
        else:
            for k in cur:
                assert cur[k] == cb_truth[k]
        results["clickbench_5m_upgrade"]["threads"].setdefault(tk, {})[arm_name] = {
            "Q1_Range_Narrow_ms": q1_ms, "Q2_Prefix_ms": q2_ms, "Q5_LateMat_TopK100_ms": q5_ms,
            "Q6a_FullSort_URL_ms": q6a_ms, "Q7_FullSort_2Col_ms": q7_ms
        }
        print(f"  CB {arm_name} [{tk}]: Q1={q1_ms:.2f} Q2={q2_ms:.2f} Q5={q5_ms:.2f} Q6a={q6a_ms:.1f} Q7={q7_ms:.1f}")
    con.close()
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext): os.remove(db_path + ext)

for nt in (1, 16):
    pa.set_cpu_count(nt); pa.set_io_thread_count(nt)
    tk = f"{nt}t"
    q1_ms, q1 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(url_col, LO_RANGE), pc.less_equal(url_col, HI_RANGE))).as_py())
    q2_ms, q2 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(url_col, LO_PREF), pc.less(url_col, HI_PREF))).as_py())
    def pa_l5():
        sub = arrow_tbl.filter(pc.and_kleene(pc.greater_equal(url_col, LO_RANGE), pc.less_equal(url_col, HI_RANGE))).combine_chunks()
        return sub.take(pc.select_k_unstable(sub, k=100, sort_keys=[("URL", "descending"), ("row_id", "ascending")]))["row_id"].to_numpy()
    q5_ms, _ = median_ms(pa_l5)
    q6a_ms, s_u = median_ms(lambda: pc.sort_indices(arrow_tbl, sort_keys=[("URL", "ascending"), ("row_id", "ascending")]).to_numpy())
    q7_ms, s_2 = median_ms(lambda: pc.sort_indices(arrow_tbl, sort_keys=[("Referer", "ascending"), ("URL", "ascending"), ("row_id", "ascending")]).to_numpy())
    assert q1 == cb_truth["q1"] and q2 == cb_truth["q2"] and perm_sig(s_u) == cb_truth["sig_u"] and perm_sig(s_2) == cb_truth["sig_2c"]
    results["clickbench_5m_upgrade"]["threads"][tk]["PyArrow_25.0_Cpp"] = {
        "Q1_Range_Narrow_ms": q1_ms, "Q2_Prefix_ms": q2_ms, "Q5_LateMat_TopK100_ms": q5_ms,
        "Q6a_FullSort_URL_ms": q6a_ms, "Q7_FullSort_2Col_ms": q7_ms
    }
    print(f"  CB PyArrow [{tk}]: Q1={q1_ms:.2f} Q2={q2_ms:.2f} Q5={q5_ms:.2f} Q6a={q6a_ms:.1f} Q7={q7_ms:.1f}")

h_cb = lib.lex6_create()
try:
    cu = arrow_str_to_cpp_corpus(h_cb, url_col)
    cr = arrow_str_to_cpp_corpus(h_cb, ref_col)
    ct = arrow_str_to_cpp_corpus(h_cb, tit_col)
    # Also retain 1M views BEFORE deleting full 5M arrays for Part 3!
    url_1m = url_col.slice(0, 1000000)
    ref_1m = ref_col.slice(0, 1000000)
    tit_1m = tit_col.slice(0, 1000000)
    del arrow_tbl, url_col, ref_col, tit_col, url_chunks, ref_chunks, tit_chunks
    gc.collect()

    lex_cols = {}
    cols_meta = {}
    for nm, cid in [("URL", cu), ("Referer", cr), ("Title", ct)]:
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        lex_cols[nm] = lib.lex6_build_col(h_cb, cid, 65535, 16, 1, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                          ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        cols_meta[nm] = {"raw_mb": rmb.value, "active_mb": amb.value, "ratio": rat.value, "bypassed": bool(byp.value),
                         "train_ms": tr.value, "renum_ms": rn.value, "enc_ms": en.value, "V": int(v.value)}
    results["clickbench_5m_upgrade"]["storage"]["LexToken_e006"] = {
        "total_mb": sum(x["active_mb"] for x in cols_meta.values()),
        "raw_total_mb": sum(x["raw_mb"] for x in cols_meta.values()),
        "cols": cols_meta,
    }
    lo_r = np.frombuffer(LO_RANGE.encode("utf-8"), dtype=np.uint8)
    hi_r = np.frombuffer(HI_RANGE.encode("utf-8"), dtype=np.uint8)
    lo_p = np.frombuffer(LO_PREF.encode("utf-8"), dtype=np.uint8)
    hi_p = np.frombuffer(HI_PREF.encode("utf-8"), dtype=np.uint8)
    top5 = np.zeros(100, dtype=np.uint32)
    perm = np.zeros(N, dtype=np.uint32)
    for nt in (1, 16):
        tk = f"{nt}t"
        q1_ms, q2_ms, q5_ms, q6a_ms, q7_ms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        c1 = lib.lex6_bench_range(h_cb, lex_cols["URL"], lo_r.ctypes.data_as(c_u8_p), len(lo_r), 1, hi_r.ctypes.data_as(c_u8_p), len(hi_r), 1, nt, ctypes.byref(q1_ms))
        c2 = lib.lex6_bench_range(h_cb, lex_cols["URL"], lo_p.ctypes.data_as(c_u8_p), len(lo_p), 1, hi_p.ctypes.data_as(c_u8_p), len(hi_p), 0, nt, ctypes.byref(q2_ms))
        m5 = ctypes.c_uint64()
        lib.lex6_bench_latemat(h_cb, lex_cols["URL"], lex_cols["Title"], lo_r.ctypes.data_as(c_u8_p), len(lo_r), 1,
                               hi_r.ctypes.data_as(c_u8_p), len(hi_r), 1, 100, nt, top5.ctypes.data_as(c_u32_p), ctypes.byref(m5), ctypes.byref(q5_ms))
        lib.lex6_bench_sort(h_cb, lex_cols["URL"], nt, perm.ctypes.data_as(c_u32_p), ctypes.byref(q6a_ms))
        sig_u = perm_sig(perm)
        lib.lex6_bench_sort_2col(h_cb, lex_cols["Referer"], lex_cols["URL"], nt, perm.ctypes.data_as(c_u32_p), ctypes.byref(q7_ms))
        sig_2c = perm_sig(perm)
        assert int(c1) == cb_truth["q1"] and int(c2) == cb_truth["q2"] and int(m5.value) == cb_truth["q1"]
        assert top5.tolist() == cb_truth["q5_ids"] and sig_u == cb_truth["sig_u"] and sig_2c == cb_truth["sig_2c"]
        results["clickbench_5m_upgrade"]["threads"][tk]["LexToken_e006"] = {
            "Q1_Range_Narrow_ms": q1_ms.value, "Q2_Prefix_ms": q2_ms.value, "Q5_LateMat_TopK100_ms": q5_ms.value,
            "Q6a_FullSort_URL_ms": q6a_ms.value, "Q7_FullSort_2Col_ms": q7_ms.value
        }
        print(f"  CB LexToken_e006 [{tk}]: Q1={q1_ms.value:.2f} Q2={q2_ms.value:.2f} Q5={q5_ms.value:.2f} Q6a={q6a_ms.value:.1f} Q7={q7_ms.value:.1f} (0 ERRORS)")
finally:
    lib.lex6_destroy(h_cb)
gc.collect()

# ============================================================================
# Part 2: Official TPC-H SF=1 Upgrade (lineitem 6M Short-String RangeGate)
# ============================================================================
print("=== [Part 2] TPC-H SF=1 Upgrade (FirstToken3WayLUT) ===")
gcon = duckdb.connect()
gcon.execute("SET threads=16; SET default_collation='binary'; INSTALL tpch; LOAD tpch; CALL dbgen(sf=1);")
li_tbl = gcon.execute("SELECT (row_number() OVER () - 1)::UINTEGER AS row_id, l_comment, l_shipinstruct FROM lineitem").fetch_arrow_table()
gcon.close()
li_tbl = pa.table({
    "row_id": li_tbl["row_id"].combine_chunks().cast(pa.uint32()),
    "l_comment": li_tbl["l_comment"].combine_chunks().cast(pa.large_string()),
    "l_shipinstruct": li_tbl["l_shipinstruct"].combine_chunks().cast(pa.large_string()),
})
NL = len(li_tbl)
LO_L, HI_L = "furiously ", "furiously special requests."
LO_P, HI_P = "regular ", "regular0"
tp_truth = {}
for arm_name, db_path, comp in [
    ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
    ("DuckDB_1.5.6_FSST", TMP_DB_TP, "fsst"),
]:
    if db_path != ":memory:" and os.path.exists(db_path): os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute(f"SET threads=16; SET memory_limit='24GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    con.register("li", li_tbl)
    con.execute("CREATE TABLE lineitem AS SELECT * FROM li;")
    if db_path != ":memory:": con.execute("CHECKPOINT;")
    for _ in range(2): con.execute("SELECT count(*), sum(length(l_comment)) FROM lineitem;").fetchall()
    for nt in (1, 16):
        con.execute(f"SET threads={nt};")
        tk = f"{nt}t"
        q1_ms, q1 = median_ms(lambda: con.execute(f"SELECT count(*) FROM lineitem WHERE l_comment >= '{LO_L}' AND l_comment <= '{HI_L}';").fetchone()[0])
        q2_ms, q2 = median_ms(lambda: con.execute(f"SELECT count(*) FROM lineitem WHERE l_comment >= '{LO_P}' AND l_comment < '{HI_P}';").fetchone()[0])
        q5_ms, q5 = median_ms(lambda: con.execute(f"SELECT row_id, l_shipinstruct, l_comment FROM lineitem WHERE l_comment >= '{LO_L}' AND l_comment <= '{HI_L}' ORDER BY l_comment DESC, row_id ASC LIMIT 100;").fetchall())
        cur = {"q1": int(q1), "q2": int(q2), "q5_ids": [int(r[0]) for r in q5]}
        if not tp_truth: tp_truth.update(cur)
        else:
            for k in cur: assert cur[k] == tp_truth[k]
        results["tpch_sf1_upgrade"]["threads"].setdefault(tk, {})[arm_name] = {
            "L_Range_ms": q1_ms, "L_Prefix_ms": q2_ms, "L_LateMat100_ms": q5_ms
        }
    con.close()
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext): os.remove(db_path + ext)

lcom = li_tbl["l_comment"].combine_chunks()
for nt in (1, 16):
    pa.set_cpu_count(nt); pa.set_io_thread_count(nt)
    tk = f"{nt}t"
    q1_ms, q1 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(lcom, LO_L), pc.less_equal(lcom, HI_L))).as_py())
    q2_ms, q2 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(lcom, LO_P), pc.less(lcom, HI_P))).as_py())
    def pa_l5():
        sub = li_tbl.filter(pc.and_kleene(pc.greater_equal(lcom, LO_L), pc.less_equal(lcom, HI_L))).combine_chunks()
        return sub.take(pc.select_k_unstable(sub, k=100, sort_keys=[("l_comment", "descending"), ("row_id", "ascending")]))["row_id"].to_numpy()
    q5_ms, _ = median_ms(pa_l5)
    assert q1 == tp_truth["q1"] and q2 == tp_truth["q2"]
    results["tpch_sf1_upgrade"]["threads"][tk]["PyArrow_25.0_Cpp"] = {"L_Range_ms": q1_ms, "L_Prefix_ms": q2_ms, "L_LateMat100_ms": q5_ms}

tp_lcom_1m = lcom.slice(0, 1000000)
h_tp = lib.lex6_create()
try:
    clc = arrow_str_to_cpp_corpus(h_tp, lcom)
    clsh = arrow_str_to_cpp_corpus(h_tp, li_tbl["l_shipinstruct"])
    del li_tbl, lcom
    gc.collect()
    rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
    col_lc = lib.lex6_build_col(h_tp, clc, 65535, 16, 1, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
    col_ls = lib.lex6_build_col(h_tp, clsh, 65535, 16, 1, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
    lo_r = np.frombuffer(LO_L.encode("utf-8"), dtype=np.uint8); hi_r = np.frombuffer(HI_L.encode("utf-8"), dtype=np.uint8)
    lo_p = np.frombuffer(LO_P.encode("utf-8"), dtype=np.uint8); hi_p = np.frombuffer(HI_P.encode("utf-8"), dtype=np.uint8)
    top5 = np.zeros(100, dtype=np.uint32)
    for nt in (1, 16):
        tk = f"{nt}t"
        q1_ms, q2_ms, q5_ms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        c1 = lib.lex6_bench_range(h_tp, col_lc, lo_r.ctypes.data_as(c_u8_p), len(lo_r), 1, hi_r.ctypes.data_as(c_u8_p), len(hi_r), 1, nt, ctypes.byref(q1_ms))
        c2 = lib.lex6_bench_range(h_tp, col_lc, lo_p.ctypes.data_as(c_u8_p), len(lo_p), 1, hi_p.ctypes.data_as(c_u8_p), len(hi_p), 0, nt, ctypes.byref(q2_ms))
        m5 = ctypes.c_uint64()
        lib.lex6_bench_latemat(h_tp, col_lc, col_ls, lo_r.ctypes.data_as(c_u8_p), len(lo_r), 1,
                               hi_r.ctypes.data_as(c_u8_p), len(hi_r), 1, 100, nt, top5.ctypes.data_as(c_u32_p), ctypes.byref(m5), ctypes.byref(q5_ms))
        assert int(c1) == tp_truth["q1"] and int(c2) == tp_truth["q2"] and int(m5.value) == tp_truth["q1"] and top5.tolist() == tp_truth["q5_ids"]
        results["tpch_sf1_upgrade"]["threads"][tk]["LexToken_e006"] = {
            "L_Range_ms": q1_ms.value, "L_Prefix_ms": q2_ms.value, "L_LateMat100_ms": q5_ms.value
        }
        print(f"  TPCH LexToken_e006 [{tk}]: L_Range={q1_ms.value:.2f} L_Pref={q2_ms.value:.2f} L_Late={q5_ms.value:.2f} (0 ERRORS)")
finally:
    lib.lex6_destroy(h_tp)
gc.collect()

# ============================================================================
# Part 3: HOPE-ALM-16b (SIGMOD'20) vs LexToken Direct Rival Comparison (1M rows)
# ============================================================================
print("=== [Part 3] HOPE-ALM-16b (SIGMOD'20) vs LexToken Direct Rival ===")
specs = [
    ("CB_URL_1M", url_1m, "http://smeshariki.ru/", "http://stalker-"),
    ("CB_Referer_1M", ref_1m, "http://google.", "http://yandex."),
    ("CB_Title_1M", tit_1m, "News", "Sport"),
    ("TPCH_lcomment_1M", tp_lcom_1m, "furiously ", "furiously special requests."),
]
h_riv = lib.lex6_create()
try:
    for name, arr, lo_s, hi_s in specs:
        cid = arrow_str_to_cpp_corpus(h_riv, arr)
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); lv = ctypes.c_uint32()
        lcol = lib.lex6_build_col(h_riv, cid, 65535, 16, 0, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                  ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(lv))
        hmb, hms = ctypes.c_double(), ctypes.c_double()
        hv, h_int, h_mb_toks = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        hcol = lib.lex6_build_hope_col(h_riv, cid, 16, ctypes.byref(hmb), ctypes.byref(hv), ctypes.byref(h_int), ctypes.byref(h_mb_toks), ctypes.byref(hms))

        lo_b = np.frombuffer(lo_s.encode("utf-8"), dtype=np.uint8)
        hi_b = np.frombuffer(hi_s.encode("utf-8"), dtype=np.uint8)
        entry = {
            "raw_mb": rmb.value,
            "lex_mb": amb.value, "lex_comp_ratio": rat.value, "lex_vocab": int(lv.value),
            "lex_build_16t_ms": tr.value + rn.value + en.value,
            "hope_mb": hmb.value, "hope_comp_ratio": rmb.value / max(1e-6, hmb.value),
            "hope_vocab": int(hv.value), "hope_internal_expanded": int(h_int.value),
            "hope_multibyte_slots": int(h_mb_toks.value), "hope_build_16t_ms": hms.value,
            "threads": {}
        }
        top_l = np.zeros(100, dtype=np.uint32); top_h = np.zeros(100, dtype=np.uint32)
        p_l = np.zeros(len(arr), dtype=np.uint32); p_h = np.zeros(len(arr), dtype=np.uint32)
        for nt in (1, 16):
            l_rms, h_rms, l_tms, h_tms, l_sms, h_sms = (ctypes.c_double() for _ in range(6))
            lc = lib.lex6_bench_range(h_riv, lcol, lo_b.ctypes.data_as(c_u8_p), len(lo_b), 1, hi_b.ctypes.data_as(c_u8_p), len(hi_b), 1, nt, ctypes.byref(l_rms))
            hc = lib.lex6_hope_bench_range(h_riv, hcol, lo_b.ctypes.data_as(c_u8_p), len(lo_b), 1, hi_b.ctypes.data_as(c_u8_p), len(hi_b), 1, nt, ctypes.byref(h_rms))
            lib.lex6_bench_topk(h_riv, lcol, 100, 1, nt, top_l.ctypes.data_as(c_u32_p), ctypes.byref(l_tms))
            lib.lex6_hope_bench_topk(h_riv, hcol, 100, nt, top_h.ctypes.data_as(c_u32_p), ctypes.byref(h_tms))
            lib.lex6_bench_sort(h_riv, lcol, nt, p_l.ctypes.data_as(c_u32_p), ctypes.byref(l_sms))
            lib.lex6_hope_bench_sort(h_riv, hcol, nt, p_h.ctypes.data_as(c_u32_p), ctypes.byref(h_sms))
            assert int(lc) == int(hc), f"HOPE range parity mismatch on {name}"
            assert top_l.tolist() == top_h.tolist(), f"HOPE topk parity mismatch on {name}"
            assert perm_sig(p_l) == perm_sig(p_h), f"HOPE sort parity mismatch on {name}"
            entry["threads"][f"{nt}t"] = {
                "lex_range_ms": l_rms.value, "hope_range_ms": h_rms.value,
                "lex_topk100_ms": l_tms.value, "hope_topk100_ms": h_tms.value,
                "lex_sort_ms": l_sms.value, "hope_sort_ms": h_sms.value,
            }
        results["hope_alm16_comparison"][name] = entry
        print(f"  {name}: Lex={entry['lex_mb']:.2f}MB ({entry['lex_comp_ratio']:.2f}x) vs HOPE={entry['hope_mb']:.2f}MB ({entry['hope_comp_ratio']:.2f}x, V={entry['hope_vocab']}, I={entry['hope_internal_expanded']}) | 16t Sort Lex={entry['threads']['16t']['lex_sort_ms']:.1f} vs HOPE={entry['threads']['16t']['hope_sort_ms']:.1f}ms")
finally:
    lib.lex6_destroy(h_riv)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("E006_ALL_DONE")
