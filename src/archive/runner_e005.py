
import ctypes
import gc
import json
import os
import time
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.environ.get("LEXTOKEN_ROOT", os.getcwd())
LIB_PATH = f"{ROOT}/observed/prior_runs/liblextoken_e005.so"
TMP_DB = f"{ROOT}/results/tmpdir/_tmp_e005_tpch_fsst.duckdb"
OUT_JSON = f"{ROOT}/observed/prior_runs/e005.json"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex5_create.restype = ctypes.c_void_p
lib.lex5_destroy.argtypes = [ctypes.c_void_p]
lib.lex5_self_test.restype = ctypes.c_int
lib.lex5_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex5_load_corpus_raw.restype = ctypes.c_int
lib.lex5_load_corpus_bin.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.lex5_load_corpus_bin.restype = ctypes.c_int
lib.lex5_build_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.lex5_build_col.restype = ctypes.c_int
lib.lex5_decode_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32, c_u32_p]
lib.lex5_bench_range.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex5_bench_range.restype = ctypes.c_uint64
lib.lex5_bench_minmax.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_u32_p, c_dbl_p]
lib.lex5_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex5_bench_latemat.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u8_p, ctypes.c_uint32, c_u8_p, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_int, c_u32_p, c_u64_p, c_dbl_p
]
lib.lex5_bench_latemat.restype = ctypes.c_uint32
lib.lex5_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]

assert lib.lex5_self_test() == 0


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


def arrow_str_to_cpp_corpus(h, arr: pa.LargeStringArray) -> int:
    arr = arr.cast(pa.large_string())
    bufs = arr.buffers()
    offs_buf = np.frombuffer(bufs[1], dtype=np.uint64, count=len(arr) + 1)
    if arr.offset != 0 or offs_buf[0] != 0:
        offs_buf = (offs_buf[arr.offset : arr.offset + len(arr) + 1] - offs_buf[arr.offset]).astype(np.uint64)
    data_buf = np.frombuffer(bufs[2], dtype=np.uint8) if (bufs[2] is not None and len(bufs[2]) > 0) else np.zeros(1, dtype=np.uint8)
    return lib.lex5_load_corpus_raw(h, len(arr), offs_buf.ctypes.data_as(c_u64_p), data_buf.ctypes.data_as(c_u8_p))


results = {"guardrail_32b_audit": {}, "tpch_sf1": {"storage": {}, "threads": {}}}

# 1. Part A: 32-bit Offset + comp_ratio < 2.0 Guardrail Audit on ClickBench 1M + UUID
print("=== [Part A] 32b-Offset comp_ratio<2.0 Guardrail Audit ===")
parq0 = pq.ParquetFile(f"{ROOT}/data/clickbench/hits_0.parquet")
h_audit = lib.lex5_create()
try:
    for col_name in ["URL", "Referer", "Title", "SearchPhrase", "UserAgentMinor"]:
        col_raw = parq0.read(columns=[col_name])[col_name].combine_chunks()
        try:
            col_ls = col_raw.cast(pa.large_string())
        except Exception:
            col_ls = pa.array(
                [b.decode("utf-8", "replace") if isinstance(b, (bytes, bytearray)) else "" for b in col_raw.to_pylist()],
                type=pa.large_string()
            )
        cid = arrow_str_to_cpp_corpus(h_audit, col_ls)
        rmb, cmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int()
        tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        cidx = lib.lex5_build_col(h_audit, cid, 16, 1, ctypes.byref(rmb), ctypes.byref(cmb), ctypes.byref(amb),
                                  ctypes.byref(rat), ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en))
        ms_s1, ms_s16 = ctypes.c_double(), ctypes.c_double()
        p = np.zeros(len(col_ls), dtype=np.uint32)
        lib.lex5_bench_sort(h_audit, cidx, 1, p.ctypes.data_as(c_u32_p), ctypes.byref(ms_s1))
        lib.lex5_bench_sort(h_audit, cidx, 16, p.ctypes.data_as(c_u32_p), ctypes.byref(ms_s16))
        results["guardrail_32b_audit"][f"ClickBench_{col_name}"] = {
            "raw_mb": rmb.value, "comp_ratio": rat.value, "active_mb": amb.value,
            "bypassed": bool(byp.value), "sort_1t_ms": ms_s1.value, "sort_16t_ms": ms_s16.value
        }
        print(f"  {col_name}: raw={rmb.value:.2f}MB ratio={rat.value:.2f}x bypassed={bool(byp.value)} active={amb.value:.2f}MB | Sort 1t={ms_s1.value:.1f} 16t={ms_s16.value:.1f}ms")

    # UUID_36B_1M: compare guardrail=1 vs guardrail=0!
    u_cid = lib.lex5_load_corpus_bin(h_audit, f"{ROOT}/data/clickbench/uuid_36b.bin".encode("utf-8"))
    for gr, key in [(1, "UUID_36B_1M_WithGuard"), (0, "UUID_36B_1M_NoGuard")]:
        rmb, cmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int()
        tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        cidx = lib.lex5_build_col(h_audit, u_cid, 16, gr, ctypes.byref(rmb), ctypes.byref(cmb), ctypes.byref(amb),
                                  ctypes.byref(rat), ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en))
        ms_s1, ms_s16 = ctypes.c_double(), ctypes.c_double()
        p = np.zeros(1000000, dtype=np.uint32)
        lib.lex5_bench_sort(h_audit, cidx, 1, p.ctypes.data_as(c_u32_p), ctypes.byref(ms_s1))
        lib.lex5_bench_sort(h_audit, cidx, 16, p.ctypes.data_as(c_u32_p), ctypes.byref(ms_s16))
        results["guardrail_32b_audit"][key] = {
            "raw_mb": rmb.value, "comp_ratio": rat.value, "active_mb": amb.value,
            "bypassed": bool(byp.value), "sort_1t_ms": ms_s1.value, "sort_16t_ms": ms_s16.value
        }
        print(f"  {key}: raw={rmb.value:.2f}MB ratio={rat.value:.2f}x bypassed={bool(byp.value)} active={amb.value:.2f}MB | Sort 1t={ms_s1.value:.1f} 16t={ms_s16.value:.1f}ms")
finally:
    lib.lex5_destroy(h_audit)


# 2. Part B: Official TPC-H SF=1 Showdown (6.0M lineitem + 1.5M orders)
print("=== [Part B] Generating Official TPC-H SF=1 in DuckDB ===")
gen_con = duckdb.connect()
gen_con.execute("SET threads=16; SET default_collation='binary'; INSTALL tpch; LOAD tpch; CALL dbgen(sf=1);")
li_tbl = gen_con.execute(
    "SELECT (row_number() OVER () - 1)::UINTEGER AS row_id, l_comment, l_shipinstruct FROM lineitem"
).fetch_arrow_table()
ord_tbl = gen_con.execute(
    "SELECT (row_number() OVER () - 1)::UINTEGER AS row_id, o_comment FROM orders"
).fetch_arrow_table()
part_pname = gen_con.execute("SELECT p_name FROM part").fetch_arrow_table()["p_name"].combine_chunks().cast(pa.large_string())
gen_con.close()

# Audit part.p_name too in guardrail_32b_audit before TPC-H query loop!
h_pt = lib.lex5_create()
try:
    cp_id = arrow_str_to_cpp_corpus(h_pt, part_pname)
    rmb, cmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    cp_col = lib.lex5_build_col(h_pt, cp_id, 16, 1, ctypes.byref(rmb), ctypes.byref(cmb), ctypes.byref(amb),
                                ctypes.byref(rat), ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en))
    p1, p16 = ctypes.c_double(), ctypes.c_double()
    pbuf = np.zeros(len(part_pname), dtype=np.uint32)
    lib.lex5_bench_sort(h_pt, cp_col, 1, pbuf.ctypes.data_as(c_u32_p), ctypes.byref(p1))
    lib.lex5_bench_sort(h_pt, cp_col, 16, pbuf.ctypes.data_as(c_u32_p), ctypes.byref(p16))
    results["guardrail_32b_audit"]["TPCH_part_pname_200k"] = {
        "raw_mb": rmb.value, "comp_ratio": rat.value, "active_mb": amb.value,
        "bypassed": bool(byp.value), "sort_1t_ms": p1.value, "sort_16t_ms": p16.value
    }
    print(f"  TPCH part.p_name: raw={rmb.value:.2f}MB ratio={rat.value:.2f}x bypassed={bool(byp.value)} active={amb.value:.2f}MB | Sort 1t={p1.value:.1f} 16t={p16.value:.1f}ms")
finally:
    lib.lex5_destroy(h_pt)
del part_pname

li_tbl = pa.table({
    "row_id": li_tbl["row_id"].combine_chunks().cast(pa.uint32()),
    "l_comment": li_tbl["l_comment"].combine_chunks().cast(pa.large_string()),
    "l_shipinstruct": li_tbl["l_shipinstruct"].combine_chunks().cast(pa.large_string()),
})
ord_tbl = pa.table({
    "row_id": ord_tbl["row_id"].combine_chunks().cast(pa.uint32()),
    "o_comment": ord_tbl["o_comment"].combine_chunks().cast(pa.large_string()),
})
NL, NO = len(li_tbl), len(ord_tbl)
print(f"Generated TPC-H SF=1: lineitem={NL:,}, orders={NO:,}")

# Deterministic TPC-H clause predicates (18B+ shared prefix defeats German-12B inline prefix!)
LO_L = "furiously "
HI_L = "furiously special requests."
LO_P = "regular "
HI_P = "regular0"

results["tpch_sf1"]["NL"] = NL
results["tpch_sf1"]["NO"] = NO
truth = {}


def run_tpch_duckdb(arm_name: str, db_path: str, compression: str):
    print(f"=== Benchmarking TPC-H {arm_name} ({compression}) ===")
    if db_path != ":memory:" and os.path.exists(db_path):
        os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute(f"SET threads=16; SET memory_limit='24GB'; SET default_collation='binary'; PRAGMA force_compression='{compression}';")
    t0 = time.perf_counter()
    con.register("li_src", li_tbl)
    con.register("ord_src", ord_tbl)
    con.execute("CREATE TABLE lineitem AS SELECT * FROM li_src;")
    con.execute("CREATE TABLE orders AS SELECT * FROM ord_src;")
    if db_path != ":memory:":
        con.execute("CHECKPOINT;")
    bms = (time.perf_counter() - t0) * 1000.0
    codecs = {}
    for tbln, cns in [("lineitem", ("l_comment", "l_shipinstruct")), ("orders", ("o_comment",))]:
        in_sql = "(" + ",".join(f"'{x}'" for x in cns) + ")"
        rows = con.execute(f"SELECT column_name, compression, count(*) FROM pragma_storage_info('{tbln}') WHERE column_name IN {in_sql} GROUP BY 1,2").fetchall()
        for cn, comp, cnt in rows:
            codecs.setdefault(cn, {})[str(comp)] = int(cnt)
    fmb = (os.path.getsize(db_path) / (1024.0 * 1024.0)) if (db_path != ":memory:" and os.path.exists(db_path)) else None
    results["tpch_sf1"]["storage"][arm_name] = {"build_ms": bms, "file_mb": fmb, "codecs": codecs}
    print(f"  build={bms:.1f}ms, file_mb={fmb}, codecs={codecs}")

    for _ in range(2):
        con.execute("SELECT count(*), sum(length(l_comment)), sum(length(l_shipinstruct)) FROM lineitem;").fetchall()
        con.execute("SELECT count(*), sum(length(o_comment)) FROM orders;").fetchall()

    for n_thr in (1, 16):
        con.execute(f"SET threads={n_thr};")
        tk = f"{n_thr}t"
        td = results["tpch_sf1"]["threads"].setdefault(tk, {}).setdefault(arm_name, {})

        q1_ms, q1 = median_ms(lambda: con.execute(f"SELECT count(*) FROM lineitem WHERE l_comment >= '{LO_L}' AND l_comment <= '{HI_L}';").fetchone()[0])
        q2_ms, q2 = median_ms(lambda: con.execute(f"SELECT count(*) FROM lineitem WHERE l_comment >= '{LO_P}' AND l_comment < '{HI_P}';").fetchone()[0])
        q3_ms, q3 = median_ms(lambda: con.execute("SELECT min(l_comment), max(l_comment) FROM lineitem WHERE length(l_comment) > 0;").fetchone())
        q4_ms, q4 = median_ms(lambda: con.execute("SELECT row_id FROM lineitem ORDER BY l_comment DESC, row_id ASC LIMIT 100;").fetchnumpy()["row_id"].tolist())
        q5_ms, q5 = median_ms(lambda: con.execute(
            f"SELECT row_id, l_shipinstruct, l_comment FROM lineitem WHERE l_comment >= '{LO_L}' AND l_comment <= '{HI_L}' ORDER BY l_comment DESC, row_id ASC LIMIT 100;"
        ).fetchall())

        def s_li(): con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM lineitem ORDER BY l_comment ASC, row_id ASC;")
        def s_or(): con.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT row_id FROM orders ORDER BY o_comment ASC, row_id ASC;")
        q6_ms, _ = median_ms(s_li)
        sig_li = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        q7_ms, _ = median_ms(s_or)
        sig_or = perm_sig(con.execute("SELECT row_id FROM _s;").fetchnumpy()["row_id"])
        con.execute("DROP TABLE IF EXISTS _s;")

        cur = {"q1": int(q1), "q2": int(q2), "q3": list(q3), "q4": list(map(int, q4)),
               "q5_ids": [int(r[0]) for r in q5], "q5_strs": [(r[1], r[2]) for r in q5],
               "sig_li": sig_li, "sig_or": sig_or}
        if not truth:
            truth.update(cur)
        else:
            for k in cur:
                assert cur[k] == truth[k], f"TPC-H parity mismatch {arm_name} {tk} {k}"
        td.update({"L_Range_ms": q1_ms, "L_Prefix_ms": q2_ms, "L_MinMax_ms": q3_ms, "L_TopK100_ms": q4_ms,
                   "L_LateMat100_ms": q5_ms, "L_Sort6M_ms": q6_ms, "O_Sort1500K_ms": q7_ms})
        print(f"  [{tk}] L_Range={q1_ms:.1f} L_Pref={q2_ms:.1f} L_MM={q3_ms:.1f} L_TopK={q4_ms:.1f} L_Late={q5_ms:.1f} L_Sort6M={q6_ms:.1f} O_Sort={q7_ms:.1f}")
    con.close()
    if db_path != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(db_path + ext): os.remove(db_path + ext)
    gc.collect()


run_tpch_duckdb("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed")
run_tpch_duckdb("DuckDB_1.5.6_FSST", TMP_DB, "fsst")

# PyArrow 25.0 TPC-H
print("=== Benchmarking TPC-H PyArrow_25.0_Cpp ===")
lcom, ocom = li_tbl["l_comment"].combine_chunks(), ord_tbl["o_comment"].combine_chunks()
for n_thr in (1, 16):
    pa.set_cpu_count(n_thr); pa.set_io_thread_count(n_thr)
    tk = f"{n_thr}t"
    td = results["tpch_sf1"]["threads"].setdefault(tk, {}).setdefault("PyArrow_25.0_Cpp", {})
    q1_ms, q1 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(lcom, LO_L), pc.less_equal(lcom, HI_L))).as_py())
    q2_ms, q2 = median_ms(lambda: pc.sum(pc.and_kleene(pc.greater_equal(lcom, LO_P), pc.less(lcom, HI_P))).as_py())
    nm = pc.greater(pc.utf8_length(lcom), 0)
    q3_ms, q3 = median_ms(lambda: pc.min_max(pc.filter(lcom, nm)).as_py())
    q4_ms, _ = median_ms(lambda: li_tbl["row_id"].take(pc.select_k_unstable(li_tbl, k=100, sort_keys=[("l_comment", "descending"), ("row_id", "ascending")])).to_numpy())
    def pa_late():
        sub = li_tbl.filter(pc.and_kleene(pc.greater_equal(lcom, LO_L), pc.less_equal(lcom, HI_L))).combine_chunks()
        top = sub.take(pc.select_k_unstable(sub, k=100, sort_keys=[("l_comment", "descending"), ("row_id", "ascending")]))
        return list(zip(top["l_shipinstruct"].to_pylist(), top["l_comment"].to_pylist()))
    q5_ms, q5_a = median_ms(pa_late)
    q6_ms, s_li = median_ms(lambda: pc.sort_indices(li_tbl, sort_keys=[("l_comment", "ascending"), ("row_id", "ascending")]).to_numpy())
    q7_ms, s_or = median_ms(lambda: pc.sort_indices(ord_tbl, sort_keys=[("o_comment", "ascending"), ("row_id", "ascending")]).to_numpy())
    assert q1 == truth["q1"] and q2 == truth["q2"] and [q3["min"], q3["max"]] == truth["q3"]
    assert perm_sig(s_li) == truth["sig_li"] and perm_sig(s_or) == truth["sig_or"]
    td.update({"L_Range_ms": q1_ms, "L_Prefix_ms": q2_ms, "L_MinMax_ms": q3_ms, "L_TopK100_ms": q4_ms,
               "L_LateMat100_ms": q5_ms, "L_Sort6M_ms": q6_ms, "O_Sort1500K_ms": q7_ms})
    print(f"  [{tk}] L_Range={q1_ms:.1f} L_Pref={q2_ms:.1f} L_MM={q3_ms:.1f} L_TopK={q4_ms:.1f} L_Late={q5_ms:.1f} L_Sort6M={q6_ms:.1f} O_Sort={q7_ms:.1f}")

# LexToken (32b + guardrail) TPC-H
print("=== Building LexToken_32b on TPC-H SF=1 ===")
h = lib.lex5_create()
try:
    c_lc = arrow_str_to_cpp_corpus(h, lcom)
    c_ls = arrow_str_to_cpp_corpus(h, li_tbl["l_shipinstruct"].combine_chunks())
    c_oc = arrow_str_to_cpp_corpus(h, ocom)
    del li_tbl, ord_tbl, lcom, ocom; gc.collect()
    lmeta = {}
    lcols = {}
    for nm, cid in [("l_comment", c_lc), ("l_shipinstruct", c_ls), ("o_comment", c_oc)]:
        rmb, cmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        cidx = lib.lex5_build_col(h, cid, 16, 1, ctypes.byref(rmb), ctypes.byref(cmb), ctypes.byref(amb),
                                  ctypes.byref(rat), ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en))
        lcols[nm] = cidx
        lmeta[nm] = {"raw_mb": rmb.value, "active_mb": amb.value, "comp_ratio": rat.value, "bypassed": bool(byp.value),
                     "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value}
    results["tpch_sf1"]["storage"]["LexToken_32b"] = lmeta
    print("  LexToken TPC-H meta:", lmeta)

    lo_l_b, hi_l_b = np.frombuffer(LO_L.encode(), np.uint8), np.frombuffer(HI_L.encode(), np.uint8)
    lo_p_b, hi_p_b = np.frombuffer(LO_P.encode(), np.uint8), np.frombuffer(HI_P.encode(), np.uint8)
    def dec(cidx, row):
        buf = ctypes.create_string_buffer(4096); ol = ctypes.c_uint32()
        lib.lex5_decode_row(h, cidx, row, buf, 4096, ctypes.byref(ol))
        return buf.raw[:ol.value].decode("utf-8")

    for n_thr in (1, 16):
        tk = f"{n_thr}t"; td = results["tpch_sf1"]["threads"].setdefault(tk, {}).setdefault("LexToken_32b", {})
        q1m, q2m, q3m, q4m, q5m, q6m, q7m = (ctypes.c_double() for _ in range(7))
        c1 = lib.lex5_bench_range(h, lcols["l_comment"], lo_l_b.ctypes.data_as(c_u8_p), len(lo_l_b), hi_l_b.ctypes.data_as(c_u8_p), len(hi_l_b), 0, n_thr, ctypes.byref(q1m))
        c2 = lib.lex5_bench_range(h, lcols["l_comment"], lo_p_b.ctypes.data_as(c_u8_p), len(lo_p_b), hi_p_b.ctypes.data_as(c_u8_p), len(hi_p_b), 1, n_thr, ctypes.byref(q2m))
        mn, mx = ctypes.c_uint32(), ctypes.c_uint32()
        lib.lex5_bench_minmax(h, lcols["l_comment"], n_thr, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(q3m))
        assert int(c1) == truth["q1"] and int(c2) == truth["q2"]
        assert [dec(lcols["l_comment"], mn.value), dec(lcols["l_comment"], mx.value)] == truth["q3"]
        top4 = np.zeros(100, np.uint32)
        lib.lex5_bench_topk(h, lcols["l_comment"], 100, 1, n_thr, top4.ctypes.data_as(c_u32_p), ctypes.byref(q4m))
        assert top4.tolist() == truth["q4"]
        top5 = np.zeros(100, np.uint32); m5 = ctypes.c_uint64()
        lib.lex5_bench_latemat(h, lcols["l_comment"], lcols["l_shipinstruct"], lo_l_b.ctypes.data_as(c_u8_p), len(lo_l_b),
                               hi_l_b.ctypes.data_as(c_u8_p), len(hi_l_b), 100, n_thr, top5.ctypes.data_as(c_u32_p), ctypes.byref(m5), ctypes.byref(q5m))
        assert int(m5.value) == truth["q1"] and top5.tolist() == truth["q5_ids"]
        pli = np.zeros(NL, np.uint32); por = np.zeros(NO, np.uint32)
        lib.lex5_bench_sort(h, lcols["l_comment"], n_thr, pli.ctypes.data_as(c_u32_p), ctypes.byref(q6m))
        lib.lex5_bench_sort(h, lcols["o_comment"], n_thr, por.ctypes.data_as(c_u32_p), ctypes.byref(q7m))
        assert perm_sig(pli) == truth["sig_li"] and perm_sig(por) == truth["sig_or"]
        td.update({"L_Range_ms": q1m.value, "L_Prefix_ms": q2m.value, "L_MinMax_ms": q3m.value, "L_TopK100_ms": q4m.value,
                   "L_LateMat100_ms": q5m.value, "L_Sort6M_ms": q6m.value, "O_Sort1500K_ms": q7m.value})
        print(f"  [{tk}] L_Range={q1m.value:.1f} L_Pref={q2m.value:.1f} L_MM={q3m.value:.1f} L_TopK={q4m.value:.1f} L_Late={q5m.value:.1f} L_Sort6M={q6m.value:.1f} O_Sort={q7m.value:.1f} (ALL PARITY OK!)")
finally:
    lib.lex5_destroy(h)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("E005_ALL_DONE")
