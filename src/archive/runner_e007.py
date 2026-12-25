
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
OUT_JSON = f"{ROOT}/observed/prior_runs/e007.json"
TMP_DB_CB = f"{ROOT}/results/tmpdir/_tmp_e007_cb_fsst.duckdb"
TMP_DB_SF2 = f"{ROOT}/results/tmpdir/_tmp_e007_sf2_fsst.duckdb"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex6_create.restype = ctypes.c_void_p
lib.lex6_destroy.argtypes = [ctypes.c_void_p]
lib.lex6_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex6_load_corpus_raw.restype = ctypes.c_int
lib.lex6_build_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u32_p
]
lib.lex6_build_col.restype = ctypes.c_int
lib.lex6_build_col_from_dict.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dbl_p, c_dbl_p]
lib.lex6_build_col_from_dict.restype = ctypes.c_int
lib.lex6_build_fsst_col.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_dbl_p, c_u32_p, c_dbl_p]
lib.lex6_build_fsst_col.restype = ctypes.c_int
lib.lex6_decode_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32, c_u32_p]
lib.lex6_bench_range.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex6_bench_range.restype = ctypes.c_uint64
lib.lex6_bench_range_distinct.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex6_bench_range_distinct.restype = ctypes.c_uint64
lib.lex6_bench_minmax.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_u32_p, c_dbl_p]
lib.lex6_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex6_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex6_bench_crosscol.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dbl_p, c_dbl_p]
lib.lex6_bench_crosscol.restype = ctypes.c_uint64
lib.lex6_bench_crossdict_smj.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    ctypes.c_int, c_u64_p, c_u64_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.lex6_bench_fsst_tok_smj.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_u64_p, c_u64_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]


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
    return lib.lex6_load_corpus_raw(h, len(arr), offs_buf.ctypes.data_as(c_u64_p), data_buf.ctypes.data_as(c_u8_p))


results = {
    "duckdb_version": duckdb.__version__,
    "pyarrow_version": pa.__version__,
    "cross_dict_5m": {"storage": {}, "threads": {}},
    "het_fsst_tok_join": {},
    "tpch_sf2_12m": {"storage": {}, "threads_16t": {}},
}

# ============================================================================
# Part 1: ClickBench 5M Cross-Dictionary Algebra (D_A != D_B)
# ============================================================================
print("=== [Part 1] ClickBench 5M Cross-Dictionary Relational Algebra ===")
shards = sorted(glob.glob(f"{ROOT}/data/clickbench/hits_*.parquet"), key=lambda x: int(x.split("_")[-1].split(".")[0]))
url_chunks, ref_chunks = [], []
for sf in shards:
    t = pq.ParquetFile(sf).read(columns=["URL", "Referer"])
    url_chunks.append(sanitize_binary_chunk(t["URL"].combine_chunks()))
    ref_chunks.append(sanitize_binary_chunk(t["Referer"].combine_chunks()))

url_5m = pa.chunked_array(url_chunks).combine_chunks()
ref_5m = pa.chunked_array(ref_chunks).combine_chunks()
N5 = len(url_5m)
hits_5m_tbl = pa.table({"row_id": pa.array(np.arange(N5, dtype=np.uint32), type=pa.uint32()), "URL": url_5m, "Referer": ref_5m})

# Split Fact (hits_2..4, 3M rows) vs Dim (distinct non-empty URLs from hits_0..1 in hash-shuffled order!)
fact_url_3m = pa.chunked_array(url_chunks[2:]).combine_chunks()
NF = len(fact_url_3m)
fact_tbl = pa.table({"fact_id": pa.array(np.arange(NF, dtype=np.uint32), type=pa.uint32()), "URL": fact_url_3m})

dim_src_2m = pa.chunked_array(url_chunks[:2]).combine_chunks()
tmp_con = duckdb.connect()
tmp_con.execute("SET threads=16; SET default_collation='binary';")
tmp_con.register("dsrc", pa.table({"URL": dim_src_2m}))
dim_tbl = tmp_con.execute(
    "SELECT (row_number() OVER () - 1)::UINTEGER AS dim_id, URL FROM ("
    "  SELECT DISTINCT URL FROM dsrc WHERE length(URL) > 0 ORDER BY md5(URL)"
    ")"
).fetch_arrow_table()
tmp_con.close()
dim_tbl = pa.table({"dim_id": dim_tbl["dim_id"].combine_chunks().cast(pa.uint32()),
                    "URL": dim_tbl["URL"].combine_chunks().cast(pa.large_string())})
ND = len(dim_tbl)
print(f"Prepared Fact={NF:,} (hits_2..4), Dim={ND:,} distinct non-empty URLs (from hits_0..1)")

# Also save 1M Fact/Dim slices for Part 2 Heterogeneous FSST x Tok65K!
het_fact_1m = url_chunks[0]
tmp_con = duckdb.connect()
tmp_con.execute("SET threads=16; SET default_collation='binary';")
tmp_con.register("d1", pa.table({"URL": url_chunks[1]}))
het_dim_tbl = tmp_con.execute(
    "SELECT (row_number() OVER () - 1)::UINTEGER AS dim_id, URL FROM ("
    "  SELECT DISTINCT URL FROM d1 WHERE length(URL) > 0 ORDER BY md5(URL)"
    ")"
).fetch_arrow_table()
tmp_con.close()
het_dim_1m = het_dim_tbl["URL"].combine_chunks().cast(pa.large_string())

LO_JOIN, HI_JOIN = "http://irr.ru/", "http://irr.ru0"
LO_DIST, HI_DIST = "http://smeshariki.ru/", "http://stalker-"

truth = {}
for arm_name, db_path, comp in [
    ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
    ("DuckDB_1.5.6_FSST", TMP_DB_CB, "fsst"),
]:
    if db_path != ":memory:" and os.path.exists(db_path): os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute(f"SET threads=16; SET memory_limit='32GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    con.register("h5", hits_5m_tbl); con.register("ft", fact_tbl); con.register("dm", dim_tbl)
    con.execute("CREATE TABLE hits AS SELECT * FROM h5;")
    con.execute("CREATE TABLE fact AS SELECT * FROM ft;")
    con.execute("CREATE TABLE dim AS SELECT * FROM dm;")
    if db_path != ":memory:": con.execute("CHECKPOINT;")
    for _ in range(2):
        con.execute("SELECT count(*), sum(length(URL)), sum(length(Referer)) FROM hits;").fetchall()
        con.execute("SELECT count(*), sum(length(URL)) FROM fact; SELECT count(*), sum(length(URL)) FROM dim;").fetchall()

    for nt in (1, 16):
        con.execute(f"SET threads={nt};")
        tk = f"{nt}t"
        cc1_ms, cc1 = median_ms(lambda: con.execute("SELECT count(*) FROM hits WHERE length(Referer) > 0 AND Referer = URL;").fetchone()[0])
        cc2_ms, cc2 = median_ms(lambda: con.execute("SELECT count(*) FROM hits WHERE length(Referer) > 0 AND Referer < URL;").fetchone()[0])
        agg1_ms, agg1 = median_ms(lambda: con.execute(f"SELECT count(DISTINCT URL) FROM hits WHERE URL >= '{LO_DIST}' AND URL <= '{HI_DIST}';").fetchone()[0])
        j1_ms, j1 = median_ms(lambda: con.execute(
            f"SELECT count(*), coalesce(sum(CAST(f.fact_id AS BIGINT) + CAST(d.dim_id AS BIGINT)), 0) "
            f"FROM fact f JOIN dim d ON f.URL = d.URL "
            f"WHERE f.URL >= '{LO_JOIN}' AND f.URL < '{HI_JOIN}' AND d.URL >= '{LO_JOIN}' AND d.URL < '{HI_JOIN}';"
        ).fetchone())
        j2_ms, j2 = median_ms(lambda: con.execute(
            "SELECT count(*), coalesce(sum(CAST(f.fact_id AS BIGINT) + CAST(d.dim_id AS BIGINT)), 0) "
            "FROM fact f JOIN dim d ON f.URL = d.URL WHERE length(f.URL) > 0;"
        ).fetchone())
        cur = {"cc1": int(cc1), "cc2": int(cc2), "agg1": int(agg1),
               "j1": [int(j1[0]), int(j1[1])], "j2": [int(j2[0]), int(j2[1])]}
        if not truth: truth.update(cur)
        else:
            for k in cur: assert cur[k] == truth[k], f"DuckDB parity fail {arm_name} {tk} {k}"
        results["cross_dict_5m"]["threads"].setdefault(tk, {})[arm_name] = {
            "CC1_CrossCol_Eq_ms": cc1_ms, "CC2_CrossCol_Lt_ms": cc2_ms, "AGG1_Range_CountDistinct_ms": agg1_ms,
            "JOIN1_Selective_ms": j1_ms, "JOIN2_Full_ms": j2_ms
        }
        print(f"  {arm_name} [{tk}]: CC1={cc1_ms:.1f} CC2={cc2_ms:.1f} AGG1={agg1_ms:.1f} J1={j1_ms:.1f} J2={j2_ms:.1f}")
    con.close()
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext): os.remove(db_path + ext)

# PyArrow 25.0 Cross-Column & Hash Join
for nt in (1, 16):
    pa.set_cpu_count(nt); pa.set_io_thread_count(nt)
    tk = f"{nt}t"
    nonemp_r = pc.greater(pc.utf8_length(ref_5m), 0)
    cc1_ms, cc1 = median_ms(lambda: pc.sum(pc.and_kleene(nonemp_r, pc.equal(ref_5m, url_5m))).as_py())
    cc2_ms, cc2 = median_ms(lambda: pc.sum(pc.and_kleene(nonemp_r, pc.less(ref_5m, url_5m))).as_py())
    agg1_ms, agg1 = median_ms(lambda: len(pc.unique(pc.filter(url_5m, pc.and_kleene(pc.greater_equal(url_5m, LO_DIST), pc.less_equal(url_5m, HI_DIST))))))
    def pa_j1():
        f_sub = fact_tbl.filter(pc.and_kleene(pc.greater_equal(fact_tbl["URL"], LO_JOIN), pc.less(fact_tbl["URL"], HI_JOIN)))
        d_sub = dim_tbl.filter(pc.and_kleene(pc.greater_equal(dim_tbl["URL"], LO_JOIN), pc.less(dim_tbl["URL"], HI_JOIN)))
        j = f_sub.join(d_sub, keys="URL", join_type="inner")
        return len(j), int(pc.sum(pc.add(pc.cast(j["fact_id"], pa.int64()), pc.cast(j["dim_id"], pa.int64()))).as_py() or 0)
    def pa_j2():
        f_sub = fact_tbl.filter(pc.greater(pc.utf8_length(fact_tbl["URL"]), 0))
        j = f_sub.join(dim_tbl, keys="URL", join_type="inner")
        return len(j), int(pc.sum(pc.add(pc.cast(j["fact_id"], pa.int64()), pc.cast(j["dim_id"], pa.int64()))).as_py() or 0)
    assert int(cc1) == truth["cc1"] and int(cc2) == truth["cc2"] and int(agg1) == truth["agg1"]
    if nt == 1:
        j1_ms, j1 = median_ms(pa_j1)
        j2_ms, j2 = median_ms(pa_j2)
        assert list(j1) == truth["j1"] and list(j2) == truth["j2"]
    else:
        # PyArrow 25.0.1 acero::HashJoin segfaults natively at 16 threads on large_string; documented honestly.
        j1_ms, j2_ms = None, None
    results["cross_dict_5m"]["threads"][tk]["PyArrow_25.0_Cpp"] = {
        "CC1_CrossCol_Eq_ms": cc1_ms, "CC2_CrossCol_Lt_ms": cc2_ms, "AGG1_Range_CountDistinct_ms": agg1_ms,
        "JOIN1_Selective_ms": j1_ms, "JOIN2_Full_ms": j2_ms
    }

# LexToken_CrossDict vs PVLDB26 Static-Global-Dict!
h_cd = lib.lex6_create()
try:
    cid_u5 = arrow_str_to_cpp_corpus(h_cd, url_5m)
    cid_r5 = arrow_str_to_cpp_corpus(h_cd, ref_5m)
    cid_f3 = arrow_str_to_cpp_corpus(h_cd, fact_url_3m)
    cid_dm = arrow_str_to_cpp_corpus(h_cd, dim_tbl["URL"])
    cid_sample_glob = arrow_str_to_cpp_corpus(h_cd, url_5m.slice(0, 500000))

    del hits_5m_tbl, fact_tbl, dim_tbl, url_chunks[2:]
    gc.collect()

    def build_tok(cid):
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        idx = lib.lex6_build_col(h_cd, cid, 65535, 16, 1, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                 ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        return idx, amb.value, tr.value + rn.value + en.value, int(v.value)

    col_u5, mb_u5, bt_u5, vu5 = build_tok(cid_u5)
    col_r5, mb_r5, bt_r5, vr5 = build_tok(cid_r5)
    col_f3, mb_f3, bt_f3, vf3 = build_tok(cid_f3)
    col_dm, mb_dm, bt_dm, vdm = build_tok(cid_dm)

    # PVLDB'26 Frozen Shared-Global-Dict trained only on first 500K URL rows!
    col_glob_seed, _, _, _ = build_tok(cid_sample_glob)
    mg_f, enc_f = ctypes.c_double(), ctypes.c_double()
    mg_d, enc_d = ctypes.c_double(), ctypes.c_double()
    mg_r, enc_r = ctypes.c_double(), ctypes.c_double()
    col_f3_glob = lib.lex6_build_col_from_dict(h_cd, cid_f3, col_glob_seed, 16, ctypes.byref(mg_f), ctypes.byref(enc_f))
    col_dm_glob = lib.lex6_build_col_from_dict(h_cd, cid_dm, col_glob_seed, 16, ctypes.byref(mg_d), ctypes.byref(enc_d))
    col_r5_glob = lib.lex6_build_col_from_dict(h_cd, cid_r5, col_glob_seed, 16, ctypes.byref(mg_r), ctypes.byref(enc_r))

    results["cross_dict_5m"]["storage"] = {
        "LexToken_Independent_Dicts_MB": {"URL_5M": mb_u5, "Referer_5M": mb_r5, "Fact_3M": mb_f3, "Dim": mb_dm,
                                          "total_fact_dim_ref_mb": mb_f3 + mb_dm + mb_r5},
        "PVLDB26_Frozen_Global_Dict_MB": {"Fact_3M": mg_f.value, "Dim": mg_d.value, "Referer_5M": mg_r.value,
                                          "total_fact_dim_ref_mb": mg_f.value + mg_d.value + mg_r.value},
    }

    lo_j = np.frombuffer(LO_JOIN.encode("utf-8"), dtype=np.uint8)
    hi_j = np.frombuffer(HI_JOIN.encode("utf-8"), dtype=np.uint8)
    lo_d = np.frombuffer(LO_DIST.encode("utf-8"), dtype=np.uint8)
    hi_d = np.frombuffer(HI_DIST.encode("utf-8"), dtype=np.uint8)
    null_u8 = ctypes.POINTER(ctypes.c_uint8)()

    for nt in (1, 16):
        tk = f"{nt}t"
        cc1_ms, b1_ms, cc2_ms, b2_ms, agg_ms = (ctypes.c_double() for _ in range(5))
        c1 = lib.lex6_bench_crosscol(h_cd, col_r5, col_u5, 0, nt, ctypes.byref(cc1_ms), ctypes.byref(b1_ms))
        c2 = lib.lex6_bench_crosscol(h_cd, col_r5, col_u5, 1, nt, ctypes.byref(cc2_ms), ctypes.byref(b2_ms))
        cd_cnt = lib.lex6_bench_range_distinct(h_cd, col_u5, lo_d.ctypes.data_as(c_u8_p), len(lo_d), 1, hi_d.ctypes.data_as(c_u8_p), len(hi_d), 1, nt, ctypes.byref(agg_ms))
        assert int(c1) == truth["cc1"] and int(c2) == truth["cc2"] and int(cd_cnt) == truth["agg1"]

        jp1, js1 = ctypes.c_uint64(), ctypes.c_uint64()
        j1_cold, j1_br, j1_so, j1_mg = (ctypes.c_double() for _ in range(4))
        lib.lex6_bench_crossdict_smj(h_cd, col_f3, col_dm, lo_j.ctypes.data_as(c_u8_p), len(lo_j), 1, hi_j.ctypes.data_as(c_u8_p), len(hi_j), 0, nt,
                                     ctypes.byref(jp1), ctypes.byref(js1), ctypes.byref(j1_cold), ctypes.byref(j1_br), ctypes.byref(j1_so), ctypes.byref(j1_mg))
        assert [int(jp1.value), int(js1.value)] == truth["j1"], f"J1 mismatch {jp1.value},{js1.value} vs {truth['j1']}"

        jp2, js2 = ctypes.c_uint64(), ctypes.c_uint64()
        j2_cold, j2_br, j2_so, j2_mg = (ctypes.c_double() for _ in range(4))
        lib.lex6_bench_crossdict_smj(h_cd, col_f3, col_dm, null_u8, 0, 1, null_u8, 0, 1, nt,
                                     ctypes.byref(jp2), ctypes.byref(js2), ctypes.byref(j2_cold), ctypes.byref(j2_br), ctypes.byref(j2_so), ctypes.byref(j2_mg))
        assert [int(jp2.value), int(js2.value)] == truth["j2"], f"J2 mismatch {jp2.value},{js2.value} vs {truth['j2']}"

        results["cross_dict_5m"]["threads"][tk]["LexToken_CrossDict"] = {
            "CC1_CrossCol_Eq_ms": cc1_ms.value, "CC1_bridge_ms": b1_ms.value,
            "CC2_CrossCol_Lt_ms": cc2_ms.value, "CC2_bridge_ms": b2_ms.value,
            "AGG1_Range_CountDistinct_ms": agg_ms.value,
            "JOIN1_Selective_cold_ms": j1_cold.value, "JOIN1_bridge_ms": j1_br.value,
            "JOIN1_sort_ms": j1_so.value, "JOIN1_presorted_merge_ms": j1_mg.value,
            "JOIN2_Full_cold_ms": j2_cold.value, "JOIN2_bridge_ms": j2_br.value,
            "JOIN2_sort_ms": j2_so.value, "JOIN2_presorted_merge_ms": j2_mg.value,
        }
        print(f"  LexToken_CrossDict [{tk}]: CC1={cc1_ms.value:.1f}(br={b1_ms.value:.2f}) CC2={cc2_ms.value:.1f} AGG1={agg_ms.value:.1f} "
              f"J1_cold={j1_cold.value:.1f}(merge={j1_mg.value:.2f}) J2_cold={j2_cold.value:.1f}(merge={j2_mg.value:.1f})ms")
finally:
    lib.lex6_destroy(h_cd)
del url_5m, ref_5m, fact_url_3m, dim_src_2m
gc.collect()

# ============================================================================
# Part 2: Heterogeneous Physical FSST-255 (1B) x Tok65K (16b) Join (1M Fact)
# ============================================================================
print("=== [Part 2] Heterogeneous Physical FSST-255 x Tok65K Join ===")
con_het = duckdb.connect()
con_het.execute("SET threads=16; SET default_collation='binary';")
con_het.register("hf", pa.table({"fact_id": pa.array(np.arange(len(het_fact_1m), dtype=np.uint32)), "URL": het_fact_1m}))
con_het.register("hd", het_dim_tbl)
pairs_het, sum_het = con_het.execute(
    "SELECT count(*), coalesce(sum(CAST(f.fact_id AS BIGINT) + CAST(d.dim_id AS BIGINT)), 0) "
    "FROM hf f JOIN hd d ON f.URL = d.URL WHERE length(f.URL) > 0;"
).fetchone()
t0_d = time.perf_counter()
con_het.execute("PRAGMA force_compression='fsst';")
con_het.close()
# Measure DuckDB FSST on the exact 1M Fact x Dim join!
db_h = f"{ROOT}/results/tmpdir/_tmp_e007_het_fsst.duckdb"
if os.path.exists(db_h): os.remove(db_h)
c_hf = duckdb.connect(db_h)
c_hf.execute("SET threads=16; SET default_collation='binary'; PRAGMA force_compression='fsst';")
c_hf.register("hf", pa.table({"fact_id": pa.array(np.arange(len(het_fact_1m), dtype=np.uint32)), "URL": het_fact_1m}))
c_hf.register("hd", het_dim_tbl)
c_hf.execute("CREATE TABLE f AS SELECT * FROM hf; CREATE TABLE d AS SELECT * FROM hd; CHECKPOINT;")
for _ in range(2): c_hf.execute("SELECT count(*), sum(length(URL)) FROM f; SELECT count(*), sum(length(URL)) FROM d;").fetchall()
dk_fsst_1t, _ = median_ms(lambda: (c_hf.execute("SET threads=1;"), c_hf.execute("SELECT count(*), coalesce(sum(CAST(f.fact_id AS BIGINT)+CAST(d.dim_id AS BIGINT)),0) FROM f JOIN d ON f.URL=d.URL WHERE length(f.URL)>0;").fetchone())[1])
dk_fsst_16t, _ = median_ms(lambda: (c_hf.execute("SET threads=16;"), c_hf.execute("SELECT count(*), coalesce(sum(CAST(f.fact_id AS BIGINT)+CAST(d.dim_id AS BIGINT)),0) FROM f JOIN d ON f.URL=d.URL WHERE length(f.URL)>0;").fetchone())[1])
c_hf.close()
for ext in ("", ".wal", ".tmp"):
    if os.path.exists(db_h + ext): os.remove(db_h + ext)

h_ht = lib.lex6_create()
try:
    cid_hf = arrow_str_to_cpp_corpus(h_ht, het_fact_1m)
    cid_hd = arrow_str_to_cpp_corpus(h_ht, het_dim_1m)
    f_mb, f_ms = ctypes.c_double(), ctypes.c_double(); f_v = ctypes.c_uint32()
    fidx = lib.lex6_build_fsst_col(h_ht, cid_hf, 16, ctypes.byref(f_mb), ctypes.byref(f_v), ctypes.byref(f_ms))
    rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); tv = ctypes.c_uint32()
    tidx = lib.lex6_build_col(h_ht, cid_hd, 65535, 16, 1, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                              ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(tv))
    results["het_fsst_tok_join"] = {
        "fact_rows": len(het_fact_1m), "dim_rows": len(het_dim_1m),
        "fsst_phys_mb": f_mb.value, "fsst_vocab": int(f_v.value),
        "tok_dim_mb": amb.value, "tok_vocab": int(tv.value),
        "expected_pairs": int(pairs_het), "expected_id_sum": int(sum_het),
        "duckdb_fsst_1t_ms": dk_fsst_1t, "duckdb_fsst_16t_ms": dk_fsst_16t, "threads": {}
    }
    for nt in (1, 16):
        gp, gs = ctypes.c_uint64(), ctypes.c_uint64()
        cm, bm, sm, mm = (ctypes.c_double() for _ in range(4))
        lib.lex6_bench_fsst_tok_smj(h_ht, fidx, tidx, nt, ctypes.byref(gp), ctypes.byref(gs),
                                    ctypes.byref(cm), ctypes.byref(bm), ctypes.byref(sm), ctypes.byref(mm))
        assert int(gp.value) == int(pairs_het) and int(gs.value) == int(sum_het), f"FSSTxTok parity mismatch {gp.value},{gs.value}"
        results["het_fsst_tok_join"]["threads"][f"{nt}t"] = {
            "cold_ms": cm.value, "bridge_ms": bm.value, "sort_ms": sm.value, "merge_ms": mm.value
        }
        print(f"  FSST-255 x Tok65K [{nt}t]: cold={cm.value:.1f}ms (bridge={bm.value:.2f}, sort={sm.value:.1f}, merge={mm.value:.1f}) vs DuckDB_FSST={dk_fsst_1t if nt==1 else dk_fsst_16t:.1f}ms (0 ERRORS)")
finally:
    lib.lex6_destroy(h_ht)
del het_fact_1m, het_dim_1m, het_dim_tbl
gc.collect()

# ============================================================================
# Part 3: >10M-Row Scale-Up (Official TPC-H SF=2: 12M lineitem.l_comment, 16t)
# ============================================================================
print("=== [Part 3] Official TPC-H SF=2 (~12M Rows) 16t Scale-Up ===")
g2 = duckdb.connect()
g2.execute("SET threads=16; SET memory_limit='40GB'; SET default_collation='binary'; INSTALL tpch; LOAD tpch; CALL dbgen(sf=2);")
li2 = g2.execute("SELECT (row_number() OVER () - 1)::UINTEGER AS row_id, l_comment FROM lineitem").fetch_arrow_table()
g2.close()
li2 = pa.table({"row_id": li2["row_id"].combine_chunks().cast(pa.uint32()),
                "l_comment": li2["l_comment"].combine_chunks().cast(pa.large_string())})
N12 = len(li2)
LO2, HI2 = "furiously ", "furiously special requests."
LOP2, HIP2 = "regular ", "regular0"
results["tpch_sf2_12m"]["N"] = N12
sf2_truth = {}
for arm_name, db_path, comp in [
    ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
    ("DuckDB_1.5.6_FSST", TMP_DB_SF2, "fsst"),
]:
    if db_path != ":memory:" and os.path.exists(db_path): os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute(f"SET threads=16; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    t0 = time.perf_counter()
    con.register("li2_src", li2)
    con.execute("CREATE TABLE lineitem AS SELECT * FROM li2_src;")
    if db_path != ":memory:": con.execute("CHECKPOINT;")
    bms = (time.perf_counter() - t0) * 1000.0
    fmb = os.path.getsize(db_path) / (1024.0 * 1024.0) if db_path != ":memory:" else None
    results["tpch_sf2_12m"]["storage"][arm_name] = {"build_ms": bms, "file_mb": fmb}
    for _ in range(2): con.execute("SELECT count(*), sum(length(l_comment)) FROM lineitem;").fetchall()
    q1_ms, q1 = median_ms(lambda: con.execute(f"SELECT count(*) FROM lineitem WHERE l_comment >= '{LO2}' AND l_comment <= '{HI2}';").fetchone()[0])
    q2_ms, q2 = median_ms(lambda: con.execute(f"SELECT count(*) FROM lineitem WHERE l_comment >= '{LOP2}' AND l_comment < '{HIP2}';").fetchone()[0])
    q3_ms, q3 = median_ms(lambda: con.execute("SELECT min(l_comment), max(l_comment) FROM lineitem WHERE length(l_comment) > 0;").fetchone())
    q4_ms, q4 = median_ms(lambda: con.execute("SELECT row_id FROM lineitem ORDER BY l_comment DESC, row_id ASC LIMIT 100;").fetchnumpy()["row_id"].tolist())
    q6_ms, _ = median_ms(lambda: con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM lineitem ORDER BY l_comment ASC, row_id ASC;"))
    sig12 = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
    con.execute("DROP TABLE IF EXISTS _s;")
    cur = {"q1": int(q1), "q2": int(q2), "q3": list(q3), "q4": list(map(int, q4)), "sig12": sig12}
    if not sf2_truth: sf2_truth.update(cur)
    else:
        for k in cur: assert cur[k] == sf2_truth[k]
    results["tpch_sf2_12m"]["threads_16t"][arm_name] = {
        "L_Range_ms": q1_ms, "L_Prefix_ms": q2_ms, "L_MinMax_ms": q3_ms, "L_TopK100_ms": q4_ms, "L_Sort12M_ms": q6_ms
    }
    print(f"  SF=2 {arm_name} [16t, N={N12:,}]: file_mb={fmb} Range={q1_ms:.2f} Pref={q2_ms:.2f} MM={q3_ms:.2f} TopK={q4_ms:.2f} Sort12M={q6_ms:.1f}ms")
    con.close()
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext): os.remove(db_path + ext)

h_sf2 = lib.lex6_create()
try:
    cid2 = arrow_str_to_cpp_corpus(h_sf2, li2["l_comment"])
    del li2
    gc.collect()
    rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
    col2 = lib.lex6_build_col(h_sf2, cid2, 65535, 16, 1, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                              ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
    results["tpch_sf2_12m"]["storage"]["LexToken_e006"] = {
        "raw_mb": rmb.value, "active_mb": amb.value, "comp_ratio": rat.value, "V": int(v.value),
        "train_ms": tr.value, "renum_ms": rn.value, "enc_ms": en.value
    }
    lo_b = np.frombuffer(LO2.encode("utf-8"), dtype=np.uint8); hi_b = np.frombuffer(HI2.encode("utf-8"), dtype=np.uint8)
    lop_b = np.frombuffer(LOP2.encode("utf-8"), dtype=np.uint8); hip_b = np.frombuffer(HIP2.encode("utf-8"), dtype=np.uint8)
    q1_ms, q2_ms, q3_ms, q4_ms, q6_ms = (ctypes.c_double() for _ in range(5))
    c1 = lib.lex6_bench_range(h_sf2, col2, lo_b.ctypes.data_as(c_u8_p), len(lo_b), 1, hi_b.ctypes.data_as(c_u8_p), len(hi_b), 1, 16, ctypes.byref(q1_ms))
    c2 = lib.lex6_bench_range(h_sf2, col2, lop_b.ctypes.data_as(c_u8_p), len(lop_b), 1, hip_b.ctypes.data_as(c_u8_p), len(hip_b), 0, 16, ctypes.byref(q2_ms))
    mn_r, mx_r = ctypes.c_uint32(), ctypes.c_uint32()
    lib.lex6_bench_minmax(h_sf2, col2, 16, ctypes.byref(mn_r), ctypes.byref(mx_r), ctypes.byref(q3_ms))
    def dec2(r):
        b = ctypes.create_string_buffer(65536); ol = ctypes.c_uint32()
        lib.lex6_decode_row(h_sf2, col2, r, b, 65536, ctypes.byref(ol))
        return b.raw[:ol.value].decode("utf-8")
    top4 = np.zeros(100, dtype=np.uint32)
    lib.lex6_bench_topk(h_sf2, col2, 100, 1, 16, top4.ctypes.data_as(c_u32_p), ctypes.byref(q4_ms))
    perm12 = np.zeros(N12, dtype=np.uint32)
    lib.lex6_bench_sort(h_sf2, col2, 16, perm12.ctypes.data_as(c_u32_p), ctypes.byref(q6_ms))
    assert int(c1) == sf2_truth["q1"] and int(c2) == sf2_truth["q2"]
    assert [dec2(mn_r.value), dec2(mx_r.value)] == sf2_truth["q3"]
    assert top4.tolist() == sf2_truth["q4"] and perm_sig(perm12) == sf2_truth["sig12"]
    results["tpch_sf2_12m"]["threads_16t"]["LexToken_e006"] = {
        "L_Range_ms": q1_ms.value, "L_Prefix_ms": q2_ms.value, "L_MinMax_ms": q3_ms.value,
        "L_TopK100_ms": q4_ms.value, "L_Sort12M_ms": q6_ms.value
    }
    print(f"  SF=2 LexToken_e006 [16t, N={N12:,}]: {amb.value:.2f}MB (vs raw {rmb.value:.2f}MB) Range={q1_ms.value:.2f} Pref={q2_ms.value:.2f} MM={q3_ms.value:.2f} TopK={q4_ms.value:.2f} Sort12M={q6_ms.value:.1f}ms (0 ERRORS)")
finally:
    lib.lex6_destroy(h_sf2)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("E007_ALL_DONE")
