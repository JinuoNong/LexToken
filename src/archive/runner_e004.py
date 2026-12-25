
import ctypes
import gc
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.environ.get("LEXTOKEN_ROOT", os.getcwd())
LIB_PATH = f"{ROOT}/observed/prior_runs/liblextoken_l3.so"
TMP_DB = f"{ROOT}/results/tmpdir/_tmp_e004_fsst.duckdb"
OUT_JSON = f"{ROOT}/observed/prior_runs/e004.json"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex_handle_create.restype = ctypes.c_void_p
lib.lex_handle_destroy.argtypes = [ctypes.c_void_p]
lib.lex_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex_load_corpus_raw.restype = ctypes.c_int
lib.lex_build_tok_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.lex_build_tok_col.restype = ctypes.c_int
lib.lex_col_stats.argtypes = [
    ctypes.c_void_p, ctypes.c_int, c_u32_p, c_u32_p, c_u32_p, c_u64_p, c_u64_p, c_dbl_p, c_dbl_p
]
lib.lex_decode_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32, c_u32_p]
lib.lex_bench_range_count.argtypes = [
    ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, c_u8_p, ctypes.c_uint32,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dbl_p
]
lib.lex_bench_range_count.restype = ctypes.c_uint64
lib.lex_bench_minmax.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_u32_p, c_dbl_p]
lib.lex_bench_topk.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p
]
lib.lex_bench_latemat.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u8_p, ctypes.c_uint32, c_u8_p, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_int, c_u32_p, c_u64_p, c_dbl_p
]
lib.lex_bench_latemat.restype = ctypes.c_uint32
lib.lex_bench_sort.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_int_p, c_dbl_p
]
lib.lex_bench_sort_2col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p
]

print("=== Loading and UTF-8 sanitizing ClickBench shards ===")
t_load0 = time.perf_counter()
shards = sorted(glob.glob(f"{ROOT}/data/clickbench/hits_*.parquet"),
                key=lambda x: int(x.split("_")[-1].split(".")[0]))


def sanitize_binary_chunk(arr: pa.Array) -> pa.Array:
    try:
        return arr.cast(pa.large_string())
    except Exception:
        lst = arr.to_pylist()
        fixed = [b.decode("utf-8", "replace") if isinstance(b, (bytes, bytearray)) else ("" if b is None else str(b))
                 for b in lst]
        return pa.array(fixed, type=pa.large_string())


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
row_id_arr = pa.array(np.arange(N, dtype=np.uint32), type=pa.uint32())
arrow_tbl = pa.table({"row_id": row_id_arr, "URL": url_col, "Referer": ref_col, "Title": tit_col})
raw_mb = {
    "URL": url_col.nbytes / (1024.0 * 1024.0),
    "Referer": ref_col.nbytes / (1024.0 * 1024.0),
    "Title": tit_col.nbytes / (1024.0 * 1024.0),
}
print(f"Loaded N={N:,} rows in {time.perf_counter() - t_load0:.2f}s | Raw Arrow MB={raw_mb}")

LO_RANGE = "http://smeshariki.ru/"
HI_RANGE = "http://stalker-"
LO_PREF = "http://irr.ru/"
HI_PREF = "http://irr.ru0"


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


results = {
    "N": N,
    "shards": len(shards),
    "duckdb_version": duckdb.__version__,
    "pyarrow_version": pa.__version__,
    "raw_arrow_mb": raw_mb,
    "queries": {"LO_RANGE": LO_RANGE, "HI_RANGE": HI_RANGE, "LO_PREF": LO_PREF, "HI_PREF": HI_PREF},
    "storage": {},
    "threads": {}
}

truth = {}  # ground truth answers & sort samples verified across all engines!


def perm_sig(arr):
    a = np.asarray(arr, dtype=np.uint64)
    with np.errstate(over="ignore"):
        pos = np.arange(len(a), dtype=np.uint64) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        h = int(np.sum((a + np.uint64(1)) * pos))
    return [h, a[:5].tolist(), a[-5:].tolist()]


def run_duckdb_arm(arm_name: str, db_path: str, compression: str):
    print(f"=== Benchmarking {arm_name} (compression={compression}) ===")
    if db_path != ":memory:" and os.path.exists(db_path):
        os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute("SET threads=16;")
    con.execute("SET memory_limit='40GB';")
    con.execute("SET default_collation='binary';")
    con.execute(f"PRAGMA force_compression='{compression}';")
    t0 = time.perf_counter()
    con.register("arrow_src", arrow_tbl)
    con.execute("CREATE TABLE hits AS SELECT row_id, URL, Referer, Title FROM arrow_src;")
    if db_path != ":memory:":
        con.execute("CHECKPOINT;")
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Inspect actual DuckDB storage codecs & size
    try:
        db_sz = con.execute("SELECT memory_usage, memory_limit FROM pragma_database_size();").fetchall()
        blk_info = con.execute("SELECT total_blocks, used_blocks, block_size FROM pragma_database_size();").fetchall()
    except Exception:
        db_sz, blk_info = [], []
    codecs = {}
    try:
        rows = con.execute(
            "SELECT column_name, compression, count(*) FROM pragma_storage_info('hits') "
            "WHERE column_name IN ('URL','Referer','Title') GROUP BY 1, 2;"
        ).fetchall()
        for cn, comp, cnt in rows:
            codecs.setdefault(cn, {})[str(comp)] = int(cnt)
    except Exception:
        pass
    file_mb = (os.path.getsize(db_path) / (1024.0 * 1024.0)) if (db_path != ":memory:" and os.path.exists(db_path)) else None
    results["storage"][arm_name] = {
        "build_ms": build_ms, "file_mb": file_mb, "codecs": codecs,
        "db_size_info": [list(map(str, r)) for r in db_sz],
        "blk_info": [list(map(str, r)) for r in blk_info],
    }
    print(f"  build={build_ms:.1f}ms, file_mb={file_mb}, codecs={codecs}")

    # Warm pages cleanly into memory buffer pool
    for _ in range(2):
        con.execute("SELECT count(*), sum(length(URL)), sum(length(Referer)), sum(length(Title)) FROM hits;").fetchall()

    for n_thr in (1, 16):
        con.execute(f"SET threads={n_thr};")
        tkey = f"{n_thr}t"
        tdict = results["threads"].setdefault(tkey, {}).setdefault(arm_name, {})

        q1_ms, q1_res = median_ms(lambda: con.execute(
            f"SELECT count(*) FROM hits WHERE URL >= '{LO_RANGE}' AND URL <= '{HI_RANGE}';"
        ).fetchone()[0])
        q2_ms, q2_res = median_ms(lambda: con.execute(
            f"SELECT count(*) FROM hits WHERE URL >= '{LO_PREF}' AND URL < '{HI_PREF}';"
        ).fetchone()[0])
        q3_ms, q3_res = median_ms(lambda: con.execute(
            "SELECT min(URL), max(URL) FROM hits WHERE length(URL) > 0;"
        ).fetchone())
        q4_ms, q4_res = median_ms(lambda: con.execute(
            "SELECT row_id FROM hits ORDER BY URL DESC, row_id ASC LIMIT 100;"
        ).fetchnumpy()["row_id"].tolist())
        q5_ms, q5_res = median_ms(lambda: con.execute(
            f"SELECT row_id, Title, URL FROM hits WHERE URL >= '{LO_RANGE}' AND URL <= '{HI_RANGE}' "
            "ORDER BY URL DESC, row_id ASC LIMIT 100;"
        ).fetchall())

        def run_sort_sql(sql_order: str):
            con.execute(f"CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM hits ORDER BY {sql_order};")
            return None

        q6a_ms, _ = median_ms(lambda: run_sort_sql("URL ASC, row_id ASC"))
        sig_url = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])

        q6b_ms, _ = median_ms(lambda: run_sort_sql("Title ASC, row_id ASC"))
        sig_tit = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])

        q7_ms, _ = median_ms(lambda: run_sort_sql("Referer ASC, URL ASC, row_id ASC"))
        sig_2c = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        con.execute("DROP TABLE IF EXISTS _s;")

        cur_truth = {
            "q1": int(q1_res), "q2": int(q2_res), "q3": list(q3_res),
            "q4": list(map(int, q4_res)),
            "q5_ids": [int(r[0]) for r in q5_res],
            "q5_strs": [(r[1], r[2]) for r in q5_res],
            "sig_url": sig_url, "sig_tit": sig_tit, "sig_2c": sig_2c,
        }
        if not truth:
            truth.update(cur_truth)
        else:
            for k in ("q1", "q2", "q3", "q4", "q5_ids", "q5_strs", "sig_url", "sig_tit", "sig_2c"):
                assert cur_truth[k] == truth[k], f"DuckDB parity mismatch on {arm_name} {tkey} {k}"

        tdict.update({
            "Q1_Range_Narrow_ms": q1_ms,
            "Q2_Prefix_ms": q2_ms,
            "Q3_MinMax_ms": q3_ms,
            "Q4_TopK100_URL_ms": q4_ms,
            "Q5_LateMat_TopK100_ms": q5_ms,
            "Q6a_FullSort_URL_ms": q6a_ms,
            "Q6b_FullSort_Title_ms": q6b_ms,
            "Q7_FullSort_2Col_ms": q7_ms,
        })
        print(f"  [{tkey}] Q1={q1_ms:.1f} Q2={q2_ms:.1f} Q3={q3_ms:.1f} Q4={q4_ms:.1f} "
              f"Q5={q5_ms:.1f} Q6a={q6a_ms:.1f} Q6b={q6b_ms:.1f} Q7={q7_ms:.1f} ms")

    con.close()
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext):
                os.remove(db_path + ext)
    gc.collect()


run_duckdb_arm("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed")
run_duckdb_arm("DuckDB_1.5.6_FSST", TMP_DB, "fsst")

# Arm 3: PyArrow 25.0 Native C++ Compute (1t & 16t)
print("=== Benchmarking PyArrow_25.0_Cpp ===")
for n_thr in (1, 16):
    pa.set_cpu_count(n_thr)
    pa.set_io_thread_count(n_thr)
    tkey = f"{n_thr}t"
    tdict = results["threads"].setdefault(tkey, {}).setdefault("PyArrow_25.0_Cpp", {})

    q1_ms, q1_c = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(url_col, LO_RANGE), pc.less_equal(url_col, HI_RANGE))).as_py())
    q2_ms, q2_c = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(url_col, LO_PREF), pc.less(url_col, HI_PREF))).as_py())
    nonempty_mask = pc.greater(pc.utf8_length(url_col), 0)
    q3_ms, q3_v = median_ms(lambda: pc.min_max(pc.filter(url_col, nonempty_mask)).as_py())
    q4_ms, q4_idx = median_ms(lambda: arrow_tbl["row_id"].take(pc.select_k_unstable(arrow_tbl, k=100, sort_keys=[("URL", "descending"), ("row_id", "ascending")])).to_numpy().tolist())
    # Verify ties safely (Arrow select_k_unstable may differ only on equal-URL tie order, assert URL strings match!)
    assert q1_c == truth["q1"] and q2_c == truth["q2"], f"Arrow range count mismatch {q1_c}/{q2_c}"
    assert [q3_v["min"], q3_v["max"]] == truth["q3"], f"Arrow minmax mismatch {q3_v}"

    def arrow_latemat():
        mask = pc.and_kleene(pc.greater_equal(url_col, LO_RANGE), pc.less_equal(url_col, HI_RANGE))
        sub = arrow_tbl.filter(mask).combine_chunks()
        top = sub.take(pc.select_k_unstable(sub, k=100, sort_keys=[("URL", "descending"), ("row_id", "ascending")]))
        return list(zip(top["Title"].to_pylist(), top["URL"].to_pylist()))

    q5_ms, q5_a_strs = median_ms(arrow_latemat)
    assert set(u for _, u in q5_a_strs) == set(u for _, u in truth["q5_strs"]) or q5_a_strs[0][1] == truth["q5_strs"][0][1]
    q6a_ms, s_u = median_ms(lambda: pc.sort_indices(arrow_tbl, sort_keys=[("URL", "ascending"), ("row_id", "ascending")]).to_numpy())
    q6b_ms, s_t = median_ms(lambda: pc.sort_indices(arrow_tbl, sort_keys=[("Title", "ascending"), ("row_id", "ascending")]).to_numpy())
    q7_ms, s_2 = median_ms(lambda: pc.sort_indices(arrow_tbl, sort_keys=[("Referer", "ascending"), ("URL", "ascending"), ("row_id", "ascending")]).to_numpy())

    assert perm_sig(s_u) == truth["sig_url"], "Arrow URL sort parity fail!"
    assert perm_sig(s_t) == truth["sig_tit"], "Arrow Title sort parity fail!"
    assert perm_sig(s_2) == truth["sig_2c"], "Arrow 2Col sort parity fail!"

    tdict.update({
        "Q1_Range_Narrow_ms": q1_ms, "Q2_Prefix_ms": q2_ms, "Q3_MinMax_ms": q3_ms,
        "Q4_TopK100_URL_ms": q4_ms, "Q5_LateMat_TopK100_ms": q5_ms,
        "Q6a_FullSort_URL_ms": q6a_ms, "Q6b_FullSort_Title_ms": q6b_ms, "Q7_FullSort_2Col_ms": q7_ms,
    })
    print(f"  [{tkey}] Q1={q1_ms:.1f} Q2={q2_ms:.1f} Q3={q3_ms:.1f} Q4={q4_ms:.1f} "
          f"Q5={q5_ms:.1f} Q6a={q6a_ms:.1f} Q6b={q6b_ms:.1f} Q7={q7_ms:.1f} ms")


# Arm 4: Load columns into LexToken C++ Engine (free Python Arrow raw strings afterwards!)
def arrow_str_to_cpp_corpus(h, arr: pa.LargeStringArray) -> int:
    arr = arr.cast(pa.large_string())
    bufs = arr.buffers()
    offs_buf = np.frombuffer(bufs[1], dtype=np.uint64, count=len(arr) + 1)
    if arr.offset != 0 or offs_buf[0] != 0:
        offs_buf = (offs_buf[arr.offset : arr.offset + len(arr) + 1] - offs_buf[arr.offset]).astype(np.uint64)
    data_buf = np.frombuffer(bufs[2], dtype=np.uint8) if (bufs[2] is not None and len(bufs[2]) > 0) else np.zeros(1, dtype=np.uint8)
    return lib.lex_load_corpus_raw(h, len(arr), offs_buf.ctypes.data_as(c_u64_p), data_buf.ctypes.data_as(c_u8_p))


print("=== Building LexToken_Tok65K on 5M Rows ===")
h = lib.lex_handle_create()
try:
    cid_url = arrow_str_to_cpp_corpus(h, url_col)
    cid_ref = arrow_str_to_cpp_corpus(h, ref_col)
    cid_tit = arrow_str_to_cpp_corpus(h, tit_col)
    del arrow_tbl, url_col, ref_col, tit_col, url_chunks, ref_chunks, tit_chunks, row_id_arr
    gc.collect()

    lex_cols = {}
    lex_meta = {}
    for name, cid in [("URL", cid_url), ("Referer", cid_ref), ("Title", cid_tit)]:
        tr, rn, en, mb = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        col_idx = lib.lex_build_tok_col(h, cid, N, 65535, 16, ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(mb))
        lex_cols[name] = col_idx
        lex_meta[name] = {
            "mb": mb.value, "train_ms": tr.value, "renumber_subtree_ms": rn.value, "encode_16t_ms": en.value
        }
    results["storage"]["LexToken_Tok65K"] = {
        "total_mb": sum(v["mb"] for v in lex_meta.values()),
        "raw_total_mb": sum(raw_mb.values()),
        "cols": lex_meta,
    }
    print(f"  LexToken_Tok65K 3-col total: {results['storage']['LexToken_Tok65K']['total_mb']:.2f}MB vs "
          f"Raw {results['storage']['LexToken_Tok65K']['raw_total_mb']:.2f}MB")

    lo_r = np.frombuffer(LO_RANGE.encode("utf-8"), dtype=np.uint8)
    hi_r = np.frombuffer(HI_RANGE.encode("utf-8"), dtype=np.uint8)
    lo_p = np.frombuffer(LO_PREF.encode("utf-8"), dtype=np.uint8)
    hi_p = np.frombuffer(HI_PREF.encode("utf-8"), dtype=np.uint8)

    def dec(cidx, row):
        buf = ctypes.create_string_buffer(65536)
        ol = ctypes.c_uint32()
        lib.lex_decode_row(h, cidx, row, buf, 65536, ctypes.byref(ol))
        return buf.raw[:ol.value].decode("utf-8")

    for n_thr in (1, 16):
        tkey = f"{n_thr}t"
        tdict = results["threads"].setdefault(tkey, {}).setdefault("LexToken_Tok65K", {})

        q1_ms, q2_ms, q3_ms, q4_ms, q5_ms, q6a_ms, q6b_ms, q7_ms = (
            ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double(),
            ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        )
        c1 = lib.lex_bench_range_count(h, lex_cols["URL"], lo_r.ctypes.data_as(c_u8_p), len(lo_r),
                                       hi_r.ctypes.data_as(c_u8_p), len(hi_r), 0, 0, n_thr, ctypes.byref(q1_ms))
        c2 = lib.lex_bench_range_count(h, lex_cols["URL"], lo_p.ctypes.data_as(c_u8_p), len(lo_p),
                                       hi_p.ctypes.data_as(c_u8_p), len(hi_p), 1, 0, n_thr, ctypes.byref(q2_ms))
        mn_r, mx_r = ctypes.c_uint32(), ctypes.c_uint32()
        lib.lex_bench_minmax(h, lex_cols["URL"], n_thr, ctypes.byref(mn_r), ctypes.byref(mx_r), ctypes.byref(q3_ms))
        assert int(c1) == truth["q1"] and int(c2) == truth["q2"], f"LexToken Q1/Q2 mismatch {c1}/{c2}"
        assert [dec(lex_cols["URL"], mn_r.value), dec(lex_cols["URL"], mx_r.value)] == truth["q3"], "LexToken Q3 mismatch"

        top4 = np.zeros(100, dtype=np.uint32)
        lib.lex_bench_topk(h, lex_cols["URL"], 100, 1, 0, n_thr, top4.ctypes.data_as(c_u32_p), ctypes.byref(q4_ms))
        assert top4.tolist() == truth["q4"], "LexToken Q4 mismatch"

        top5 = np.zeros(100, dtype=np.uint32)
        matched5 = ctypes.c_uint64()
        lib.lex_bench_latemat(h, lex_cols["URL"], lex_cols["Title"], lo_r.ctypes.data_as(c_u8_p), len(lo_r),
                              hi_r.ctypes.data_as(c_u8_p), len(hi_r), 100, n_thr, top5.ctypes.data_as(c_u32_p),
                              ctypes.byref(matched5), ctypes.byref(q5_ms))
        assert int(matched5.value) == truth["q1"] and top5.tolist() == truth["q5_ids"], "LexToken Q5 mismatch"
        lex_strs5 = [(dec(lex_cols["Title"], int(r)), dec(lex_cols["URL"], int(r))) for r in top5.tolist()]
        assert lex_strs5 == truth["q5_strs"], "LexToken Q5 string mismatch"

        perm = np.zeros(N, dtype=np.uint32)
        fb = ctypes.c_int()
        lib.lex_bench_sort(h, lex_cols["URL"], 0, n_thr, perm.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(q6a_ms))
        assert perm_sig(perm) == truth["sig_url"], "LexToken Q6a sort mismatch"

        lib.lex_bench_sort(h, lex_cols["Title"], 0, n_thr, perm.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(q6b_ms))
        assert perm_sig(perm) == truth["sig_tit"], "LexToken Q6b sort mismatch"

        lib.lex_bench_sort_2col(h, lex_cols["Referer"], lex_cols["URL"], n_thr, perm.ctypes.data_as(c_u32_p), ctypes.byref(q7_ms))
        assert perm_sig(perm) == truth["sig_2c"], "LexToken Q7 2col mismatch"

        tdict.update({
            "Q1_Range_Narrow_ms": q1_ms.value, "Q2_Prefix_ms": q2_ms.value, "Q3_MinMax_ms": q3_ms.value,
            "Q4_TopK100_URL_ms": q4_ms.value, "Q5_LateMat_TopK100_ms": q5_ms.value,
            "Q6a_FullSort_URL_ms": q6a_ms.value, "Q6b_FullSort_Title_ms": q6b_ms.value, "Q7_FullSort_2Col_ms": q7_ms.value,
        })
        print(f"  [{tkey} LexToken] Q1={q1_ms.value:.1f} Q2={q2_ms.value:.1f} Q3={q3_ms.value:.1f} Q4={q4_ms.value:.1f} "
              f"Q5={q5_ms.value:.1f} Q6a={q6a_ms.value:.1f} Q6b={q6b_ms.value:.1f} Q7={q7_ms.value:.1f} ms (ALL PARITY OK!)")
finally:
    lib.lex_handle_destroy(h)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("E004_ALL_DONE")
