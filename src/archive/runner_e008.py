
import ctypes
import gc
import glob
import json
import os
import time
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.environ.get("LEXTOKEN_ROOT", os.getcwd())
LIB_PATH = f"{ROOT}/observed/prior_runs/liblextoken_e008.so"
OUT_JSON = f"{ROOT}/observed/prior_runs/e008.json"
TMP_DB_RJ = f"{ROOT}/results/tmpdir/_tmp_e008_rj.duckdb"
TMP_DB_HYB = f"{ROOT}/results/tmpdir/_tmp_e008_hyb.duckdb"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex8_create.restype = ctypes.c_void_p
lib.lex8_destroy.argtypes = [ctypes.c_void_p]
lib.lex8_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex8_load_corpus_raw.restype = ctypes.c_int
lib.lex8_build_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_double,
    c_dbl_p, c_dbl_p, c_dbl_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u32_p
]
lib.lex8_build_col.restype = ctypes.c_int
lib.lex8_build_multi_rg.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, c_dbl_p, c_dbl_p]
lib.lex8_build_multi_rg.restype = ctypes.c_int
lib.lex8_mrg_bench_range.argtypes = [
    ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p
]
lib.lex8_mrg_bench_range.restype = ctypes.c_uint64
lib.lex8_mrg_bench_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex8_mrg_bench_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p]
lib.lex8_build_rule_table.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, c_dbl_p]
lib.lex8_build_rule_table.restype = ctypes.c_int
lib.lex8_bench_range_join.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_u64_p, c_u64_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u64_p, c_u64_p, c_u64_p
]
lib.lex8_bench_col_range.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, c_dbl_p]
lib.lex8_bench_col_range.restype = ctypes.c_uint64
lib.lex8_bench_col_sort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_u32_p, c_dbl_p]
lib.lex8_hybrid_filter_decode.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    c_u8_p, ctypes.c_uint32, ctypes.c_int, c_u8_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
    c_u32_p, ctypes.c_uint32, c_u32_p, c_u8_p, ctypes.c_uint64, c_dbl_p, c_dbl_p
]
lib.lex8_hybrid_filter_decode.restype = ctypes.c_uint64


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
    return lib.lex8_load_corpus_raw(h, len(arr), offs_buf.ctypes.data_as(c_u64_p), data_buf.ctypes.data_as(c_u8_p))


results = {
    "duckdb_version": duckdb.__version__,
    "multi_rg_5m": {},
    "range_join_3m": {},
    "hybrid_sql_5m": {},
    "sensitivity": {"vocab_sweep_url_1m": [], "tau_sweep_8cols": {}},
}

shards = sorted(glob.glob(f"{ROOT}/data/clickbench/hits_*.parquet"), key=lambda x: int(x.split("_")[-1].split(".")[0]))
url_chunks, ref_chunks, title_chunks, sp_chunks, uam_chunks, reg_chunks = [], [], [], [], [], []
for sf in shards:
    t = pq.ParquetFile(sf).read(columns=["URL", "Referer", "Title", "SearchPhrase", "UserAgentMinor", "RegionID"])
    url_chunks.append(sanitize_binary_chunk(t["URL"].combine_chunks()))
    ref_chunks.append(sanitize_binary_chunk(t["Referer"].combine_chunks()))
    title_chunks.append(sanitize_binary_chunk(t["Title"].combine_chunks()))
    if len(sp_chunks) == 0:
        sp_chunks.append(sanitize_binary_chunk(t["SearchPhrase"].combine_chunks()))
        uam_chunks.append(sanitize_binary_chunk(t["UserAgentMinor"].combine_chunks()))
    reg_chunks.append(t["RegionID"].combine_chunks().cast(pa.int32()))

url_5m = pa.chunked_array(url_chunks).combine_chunks()
ref_5m = pa.chunked_array(ref_chunks).combine_chunks()
title_5m = pa.chunked_array(title_chunks).combine_chunks()
reg_5m = pa.chunked_array(reg_chunks).combine_chunks()
N5 = len(url_5m)

# ============================================================================
# Part 1: Multi-Row-Group (G=20 x 250K) Build, Zone-Map & 20-Way Merge Sort
# ============================================================================
print("=== [Part 1] Multi-RG (20 RGs x 250K) ClickBench 5M ===")
LO_R_B, HI_R_B = b"http://smeshariki.ru/", b"http://stalker-"
LO_P_B, HI_P_B = b"http://irr.ru/", b"http://irr.ru0"
lo_r_arr = np.frombuffer(LO_R_B, dtype=np.uint8)
hi_r_arr = np.frombuffer(HI_R_B, dtype=np.uint8)
lo_p_arr = np.frombuffer(LO_P_B, dtype=np.uint8)
hi_p_arr = np.frombuffer(HI_P_B, dtype=np.uint8)
LO_R, LO_R_L = lo_r_arr.ctypes.data_as(c_u8_p), len(LO_R_B)
HI_R, HI_R_L = hi_r_arr.ctypes.data_as(c_u8_p), len(HI_R_B)
LO_P, LO_P_L = lo_p_arr.ctypes.data_as(c_u8_p), len(LO_P_B)
HI_P, HI_P_L = hi_p_arr.ctypes.data_as(c_u8_p), len(HI_P_B)

# Ground truth from DuckDB on 5M URL
con_gt = duckdb.connect()
con_gt.execute("SET threads=16; SET default_collation='binary';")
con_gt.register("u5", pa.table({"row_id": pa.array(np.arange(N5, dtype=np.uint32), pa.uint32()), "URL": url_5m}))
gt_r = con_gt.execute(f"SELECT count(*) FROM u5 WHERE URL >= '{LO_R_B.decode()}' AND URL <= '{HI_R_B.decode()}';").fetchone()[0]
gt_p = con_gt.execute(f"SELECT count(*) FROM u5 WHERE URL >= '{LO_P_B.decode()}' AND URL < '{HI_P_B.decode()}';").fetchone()[0]
gt_top100 = con_gt.execute("SELECT row_id FROM u5 ORDER BY URL DESC, row_id ASC LIMIT 100;").fetchnumpy()["row_id"].tolist()
gt_sig = perm_sig(con_gt.execute("SELECT row_id FROM u5 ORDER BY URL ASC, row_id ASC;").fetchnumpy()["row_id"])
con_gt.close()

h1 = lib.lex8_create()
try:
    cu = arrow_str_to_cpp_corpus(h1, url_5m)
    cr = arrow_str_to_cpp_corpus(h1, ref_5m)
    ct = arrow_str_to_cpp_corpus(h1, title_5m)

    # Monolithic 1-RG 16t build vs 20-RG 16t parallel build across URL/Referer/Title
    mono_mb, mono_build_ms = 0.0, 0.0
    mrg_mb, mrg_build_ms = 0.0, 0.0
    col_u_idx = -1
    mrg_u_idx = -1
    for name, cid in [("URL", cu), ("Referer", cr), ("Title", ct)]:
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        t0 = time.perf_counter()
        cidx = lib.lex8_build_col(h1, cid, 65535, 16, 2.0, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                  ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        t_mono = (time.perf_counter() - t0) * 1000.0
        mono_mb += amb.value; mono_build_ms += t_mono

        mmb, mms = ctypes.c_double(), ctypes.c_double()
        midx = lib.lex8_build_multi_rg(h1, cid, 20, 65535, 16, ctypes.byref(mmb), ctypes.byref(mms))
        mrg_mb += mmb.value; mrg_build_ms += mms.value
        if name == "URL": col_u_idx, mrg_u_idx = cidx, midx
        results["multi_rg_5m"][f"col_{name}"] = {
            "mono_mb": amb.value, "mono_build_16t_ms": t_mono,
            "mrg20_mb": mmb.value, "mrg20_build_16t_ms": mms.value,
        }
        print(f"  Build {name}: Mono {amb.value:.1f}MB in {t_mono:.1f}ms vs 20-RG {mmb.value:.1f}MB in {mms.value:.1f}ms ({t_mono/mms.value:.2f}x faster)")

    results["multi_rg_5m"]["total_3col"] = {
        "mono_mb": mono_mb, "mono_build_16t_ms": mono_build_ms,
        "mrg20_mb": mrg_mb, "mrg20_build_16t_ms": mrg_build_ms,
    }

    # Unclustered queries: monolithic vs 20-RG (1t & 16t) + perm check!
    perm_m = np.zeros(N5, dtype=np.uint32)
    q1_mono_ms = ctypes.c_double(); lib.lex8_bench_col_range(h1, col_u_idx, LO_R, LO_R_L, 1, HI_R, HI_R_L, 1, 16, ctypes.byref(q1_mono_ms))
    sort_mono_ms = ctypes.c_double(); lib.lex8_bench_col_sort(h1, col_u_idx, 16, perm_m.ctypes.data_as(c_u32_p), ctypes.byref(sort_mono_ms))
    assert perm_sig(perm_m) == gt_sig

    for nt in (1, 16):
        sk1, sk2 = ctypes.c_uint32(), ctypes.c_uint32()
        r1_ms, p1_ms, tk_ms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        c1 = lib.lex8_mrg_bench_range(h1, mrg_u_idx, LO_R, LO_R_L, 1, HI_R, HI_R_L, 1, 1, nt, ctypes.byref(sk1), ctypes.byref(r1_ms))
        c2 = lib.lex8_mrg_bench_range(h1, mrg_u_idx, LO_P, LO_P_L, 1, HI_P, HI_P_L, 0, 1, nt, ctypes.byref(sk2), ctypes.byref(p1_ms))
        assert int(c1) == gt_r and int(c2) == gt_p
        top_buf = np.zeros(100, dtype=np.uint32)
        lib.lex8_mrg_bench_topk(h1, mrg_u_idx, 100, nt, top_buf.ctypes.data_as(c_u32_p), ctypes.byref(tk_ms))
        assert top_buf.tolist() == gt_top100
        sm_tot, sm_br, sm_so, sm_mg = (ctypes.c_double() for _ in range(4))
        perm20 = np.zeros(N5, dtype=np.uint32)
        lib.lex8_mrg_bench_sort(h1, mrg_u_idx, nt, perm20.ctypes.data_as(c_u32_p),
                                ctypes.byref(sm_tot), ctypes.byref(sm_br), ctypes.byref(sm_so), ctypes.byref(sm_mg))
        assert perm_sig(perm20) == gt_sig
        results["multi_rg_5m"][f"unclustered_{nt}t"] = {
            "range_ms": r1_ms.value, "skipped_rgs_range": int(sk1.value),
            "prefix_ms": p1_ms.value, "skipped_rgs_prefix": int(sk2.value),
            "topk100_ms": tk_ms.value,
            "sort20_total_ms": sm_tot.value, "sort20_bridges_ms": sm_br.value,
            "sort20_local_sort_ms": sm_so.value, "sort20_merge_ms": sm_mg.value,
            "mono_16t_range_ms": q1_mono_ms.value if nt == 16 else None,
            "mono_16t_sort_ms": sort_mono_ms.value if nt == 16 else None,
        }
        print(f"  20-RG Unclustered [{nt}t]: Range={r1_ms.value:.2f} Pref={p1_ms.value:.2f} TopK={tk_ms.value:.2f} "
              f"20WaySort={sm_tot.value:.1f}ms (190_bridges={sm_br.value:.1f}, local={sm_so.value:.1f}, merge={sm_mg.value:.1f}) [0 ERRORS]")

    # Clustered (URL-sorted) 20-RG Zone-Map Pruning Benchmark!
    url_sorted_tbl = pa.table({"URL": url_5m.take(perm_m)})
    cu_cl = arrow_str_to_cpp_corpus(h1, url_sorted_tbl["URL"])
    cl_mb, cl_bms = ctypes.c_double(), ctypes.c_double()
    mrg_cl = lib.lex8_build_multi_rg(h1, cu_cl, 20, 65535, 16, ctypes.byref(cl_mb), ctypes.byref(cl_bms))
    sk_z, sk_nz, sk_p = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
    z_ms, nz_ms, zp_ms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    cz1 = lib.lex8_mrg_bench_range(h1, mrg_cl, LO_R, LO_R_L, 1, HI_R, HI_R_L, 1, 1, 16, ctypes.byref(sk_z), ctypes.byref(z_ms))
    cnz = lib.lex8_mrg_bench_range(h1, mrg_cl, LO_R, LO_R_L, 1, HI_R, HI_R_L, 1, 0, 16, ctypes.byref(sk_nz), ctypes.byref(nz_ms))
    czp = lib.lex8_mrg_bench_range(h1, mrg_cl, LO_P, LO_P_L, 1, HI_P, HI_P_L, 0, 1, 16, ctypes.byref(sk_p), ctypes.byref(zp_ms))
    assert int(cz1) == gt_r and int(cnz) == gt_r and int(czp) == gt_p
    results["multi_rg_5m"]["clustered_16t"] = {
        "mb": cl_mb.value, "build_ms": cl_bms.value,
        "range_no_zm_ms": nz_ms.value,
        "range_with_zm_ms": z_ms.value, "range_skipped_rgs": int(sk_z.value),
        "prefix_with_zm_ms": zp_ms.value, "prefix_skipped_rgs": int(sk_p.value),
    }
    print(f"  20-RG Clustered [16t]: Range noZM={nz_ms.value:.2f}ms -> withZM={z_ms.value:.2f}ms (skipped {sk_z.value}/20 RGs), PrefixZM={zp_ms.value:.2f}ms (skipped {sk_p.value}/20) [0 ERRORS]")
finally:
    lib.lex8_destroy(h1)

# ============================================================================
# Part 2: Cold Cross-Dictionary Prefix / Interval Inequality Join (Fact 3M x Rules)
# ============================================================================
print("=== [Part 2] Cold Cross-Dict Prefix / Interval Inequality Join ===")
fact_url_3m = pa.chunked_array(url_chunks[2:]).combine_chunks()
NF = len(fact_url_3m)
fact_tbl = pa.table({"fact_id": pa.array(np.arange(NF, dtype=np.uint32), pa.uint32()), "URL": fact_url_3m})

# Unique sorted URLs from hits_0..1
con_u = duckdb.connect()
con_u.execute("SET threads=16; SET default_collation='binary';")
con_u.register("dsrc", pa.table({"URL": pa.chunked_array(url_chunks[:2]).combine_chunks()}))
uniq_urls = con_u.execute("SELECT DISTINCT URL FROM dsrc WHERE length(URL) > 0 ORDER BY URL ASC;").fetch_arrow_table()["URL"].to_pylist()
con_u.close()
print(f"Unique sorted Dim URLs={len(uniq_urls):,}")

for M in (10000, 50000):
    stride = len(uniq_urls) // M
    span = max(1, stride // 3)
    lo_list, hi_list = [], []
    for k in range(M):
        i0 = k * stride
        i1 = i0 + span
        lo_list.append(uniq_urls[i0])
        hi_list.append(uniq_urls[i1])
        assert uniq_urls[i0] < uniq_urls[i1]
        if k > 0: assert hi_list[k - 1] <= lo_list[k]
    rules_tbl = pa.table({
        "rule_id": pa.array(np.arange(M, dtype=np.uint32), pa.uint32()),
        "lo_url": pa.array(lo_list, type=pa.large_string()),
        "hi_url": pa.array(hi_list, type=pa.large_string()),
    })

    rj_res = {"M": M, "threads": {}}
    rj_truth = None
    for arm_name, dbp, comp in [
        ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
        ("DuckDB_1.5.6_FSST", TMP_DB_RJ, "fsst"),
    ]:
        if dbp != ":memory:" and os.path.exists(dbp): os.remove(dbp)
        con = duckdb.connect(dbp)
        con.execute(f"SET threads=16; SET memory_limit='32GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
        con.register("ft", fact_tbl); con.register("rt", rules_tbl)
        con.execute("CREATE TABLE fact AS SELECT * FROM ft; CREATE TABLE rules AS SELECT * FROM rt;")
        if dbp != ":memory:": con.execute("CHECKPOINT;")
        for _ in range(2): con.execute("SELECT count(*), sum(length(URL)) FROM fact; SELECT count(*), sum(length(lo_url)) FROM rules;").fetchall()
        for nt in (1, 16):
            con.execute(f"SET threads={nt};")
            ms, ans = median_ms(lambda: con.execute(
                "SELECT count(*), coalesce(sum(CAST(f.fact_id AS BIGINT) + CAST(r.rule_id AS BIGINT)), 0) "
                "FROM fact f JOIN rules r ON f.URL >= r.lo_url AND f.URL < r.hi_url;"
            ).fetchone(), warmup=1, iters=3)
            cur = [int(ans[0]), int(ans[1])]
            if rj_truth is None: rj_truth = cur
            else: assert cur == rj_truth, f"RJ truth mismatch {arm_name} {cur} vs {rj_truth}"
            rj_res["threads"].setdefault(f"{nt}t", {})[arm_name] = ms
            print(f"  RangeJoin M={M} {arm_name} [{nt}t]: {ms:.2f}ms (pairs={cur[0]:,})")
        con.close()
        if dbp != ":memory:":
            for ext in ("", ".wal", ".tmp"):
                if os.path.exists(dbp + ext): os.remove(dbp + ext)

    # LexToken RuleIntervalDir (D_F != D_R)
    h2 = lib.lex8_create()
    try:
        cf = arrow_str_to_cpp_corpus(h2, fact_url_3m)
        clo = arrow_str_to_cpp_corpus(h2, rules_tbl["lo_url"])
        chi = arrow_str_to_cpp_corpus(h2, rules_tbl["hi_url"])
        rmb, fmb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
        fidx = lib.lex8_build_col(h2, cf, 65535, 16, 2.0, ctypes.byref(rmb), ctypes.byref(fmb), ctypes.byref(rat),
                                  ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
        rt_mb = ctypes.c_double()
        rtidx = lib.lex8_build_rule_table(h2, clo, chi, 65535, 16, ctypes.byref(rt_mb))
        rj_res["fact_mb"] = fmb.value; rj_res["rules_mb"] = rt_mb.value
        rj_res["expected_pairs"] = rj_truth[0]; rj_res["expected_id_sum"] = rj_truth[1]
        for nt in (1, 16):
            gp, gs, acc, rej, strad = (ctypes.c_uint64() for _ in range(5))
            tm, bm, pm = (ctypes.c_double() for _ in range(3))
            lib.lex8_bench_range_join(h2, fidx, rtidx, nt, ctypes.byref(gp), ctypes.byref(gs),
                                      ctypes.byref(tm), ctypes.byref(bm), ctypes.byref(pm),
                                      ctypes.byref(acc), ctypes.byref(rej), ctypes.byref(strad))
            assert [int(gp.value), int(gs.value)] == rj_truth, f"LexToken RJ parity fail {gp.value},{gs.value} vs {rj_truth}"
            rj_res["threads"][f"{nt}t"]["LexToken_RuleIntervalDir"] = {
                "total_ms": tm.value, "bridge_dir_ms": bm.value, "probe_ms": pm.value,
                "o1_accepts": int(acc.value), "o1_rejects": int(rej.value), "straddles": int(strad.value),
            }
            print(f"  RangeJoin M={M} LexToken [{nt}t]: total={tm.value:.2f}ms (br+dir={bm.value:.2f}, probe={pm.value:.2f}, "
                  f"O1_acc={acc.value:,}, O1_rej={rej.value:,}, strad={strad.value:,}) [0 ERRORS]")
    finally:
        lib.lex8_destroy(h2)
    results["range_join_3m"][f"M_{M}"] = rj_res

# ============================================================================
# Part 3a: Hybrid LexToken Predicate+LateMat Pushdown -> DuckDB SQL GroupBy (5M)
# ============================================================================
print("=== [Part 3a] Hybrid LexToken -> DuckDB SQL Analytical Pipeline (ClickBench 5M) ===")
hits_hyb_tbl = pa.table({"RegionID": reg_5m, "URL": url_5m, "Title": title_5m})
reg_np = reg_5m.to_numpy(zero_copy_only=False)
HYB_SQL_FULL = (
    "SELECT RegionID, count(*) AS cnt, min(Title) AS min_t "
    "FROM hits WHERE URL >= 'http://smeshariki.ru/' AND URL <= 'http://stalker-' "
    "GROUP BY RegionID ORDER BY cnt DESC, RegionID ASC LIMIT 10;"
)
hyb_truth = None
for arm_name, dbp, comp in [
    ("DuckDB_1.5.6_Uncompressed", ":memory:", "uncompressed"),
    ("DuckDB_1.5.6_FSST", TMP_DB_HYB, "fsst"),
]:
    if dbp != ":memory:" and os.path.exists(dbp): os.remove(dbp)
    con = duckdb.connect(dbp)
    con.execute(f"SET threads=16; SET memory_limit='32GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
    con.register("hh", hits_hyb_tbl)
    con.execute("CREATE TABLE hits AS SELECT * FROM hh;")
    if dbp != ":memory:": con.execute("CHECKPOINT;")
    for _ in range(2): con.execute("SELECT count(*), sum(RegionID), sum(length(URL)), sum(length(Title)) FROM hits;").fetchall()
    for nt in (1, 16):
        con.execute(f"SET threads={nt};")
        ms, rows = median_ms(lambda: con.execute(HYB_SQL_FULL).fetchall())
        cur = [(int(r[0]), int(r[1]), str(r[2])) for r in rows]
        if hyb_truth is None: hyb_truth = cur
        else: assert cur == hyb_truth, f"Hybrid truth mismatch {arm_name}"
        results["hybrid_sql_5m"].setdefault(f"{nt}t", {})[arm_name] = ms
        print(f"  {arm_name} [{nt}t]: {ms:.2f}ms (top1={cur[0]})")
    con.close()
    if dbp != ":memory:":
        for ext in ("", ".wal", ".tmp"):
            if os.path.exists(dbp + ext): os.remove(dbp + ext)

h3 = lib.lex8_create()
try:
    cu3 = arrow_str_to_cpp_corpus(h3, url_5m)
    ct3 = arrow_str_to_cpp_corpus(h3, title_5m)
    rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); v = ctypes.c_uint32()
    uc3 = lib.lex8_build_col(h3, cu3, 65535, 16, 2.0, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                             ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))
    tc3 = lib.lex8_build_col(h3, ct3, 65535, 16, 2.0, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                             ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(v))

    CAP_RIDS = 500000
    CAP_BYTES = 64 * 1024 * 1024
    out_rids = np.empty(CAP_RIDS, dtype=np.uint32)
    out_offs = np.empty(CAP_RIDS + 1, dtype=np.uint32)
    out_data = np.empty(CAP_BYTES, dtype=np.uint8)

    con_agg = duckdb.connect()
    con_agg.execute("SET default_collation='binary';")
    for nt in (1, 16):
        con_agg.execute(f"SET threads={nt};")
        def run_hybrid():
            fm, mm = ctypes.c_double(), ctypes.c_double()
            t0 = time.perf_counter()
            nm = lib.lex8_hybrid_filter_decode(
                h3, uc3, tc3, LO_R, LO_R_L, 1, HI_R, HI_R_L, 1, nt,
                out_rids.ctypes.data_as(c_u32_p), CAP_RIDS,
                out_offs.ctypes.data_as(c_u32_p), out_data.ctypes.data_as(c_u8_p), CAP_BYTES,
                ctypes.byref(fm), ctypes.byref(mm)
            )
            assert nm <= CAP_RIDS
            t_hand0 = time.perf_counter()
            rids_view = out_rids[:nm]
            sub_reg = pa.array(reg_np[rids_view], type=pa.int32())
            tot_b = int(out_offs[nm])
            sub_title = pa.StringArray.from_buffers(
                int(nm), pa.py_buffer(out_offs[:nm + 1]), pa.py_buffer(out_data[:tot_b])
            )
            sub_tbl = pa.table({"RegionID": sub_reg, "Title": sub_title})
            t_agg0 = time.perf_counter()
            con_agg.register("sub", sub_tbl)
            ans = con_agg.execute("SELECT RegionID, count(*) AS cnt, min(Title) AS min_t FROM sub GROUP BY RegionID ORDER BY cnt DESC, RegionID ASC LIMIT 10;").fetchall()
            t_end = time.perf_counter()
            return [(int(r[0]), int(r[1]), str(r[2])) for r in ans], fm.value, mm.value, (t_agg0 - t_hand0) * 1000.0, (t_end - t_agg0) * 1000.0, int(nm)

        # Warmup once then take 3 medians
        run_hybrid()
        tots, fms, mms, hms, ams = [], [], [], [], []
        last_ans, last_nm = None, 0
        for _ in range(3):
            t_s = time.perf_counter()
            ans, fm_v, mm_v, hm_v, am_v, nm_v = run_hybrid()
            tots.append((time.perf_counter() - t_s) * 1000.0)
            fms.append(fm_v); mms.append(mm_v); hms.append(hm_v); ams.append(am_v)
            last_ans, last_nm = ans, nm_v
        assert last_ans == hyb_truth
        for L in (tots, fms, mms, hms, ams): L.sort()
        results["hybrid_sql_5m"][f"{nt}t"]["LexToken_Hybrid_DuckDB"] = {
            "total_ms": tots[1], "filter_ms": fms[1], "mat_ms": mms[1],
            "arrow_handoff_ms": hms[1], "duckdb_agg_ms": ams[1], "matched_rows": last_nm,
        }
        print(f"  LexToken+DuckDB [{nt}t]: total={tots[1]:.2f}ms (filter={fms[1]:.2f}, mat={mms[1]:.2f}, handoff={hms[1]:.2f}, agg={ams[1]:.2f}, rows={last_nm:,}) [0 ERRORS]")
    con_agg.close()
finally:
    lib.lex8_destroy(h3)

# ============================================================================
# Part 3b: Hyperparameter Sensitivity Sweeps (V and tau_comp)
# ============================================================================
del url_5m, ref_5m, title_5m, reg_5m, fact_url_3m, fact_tbl, hits_hyb_tbl, reg_np
gc.collect()
print("=== [Part 3b] Vocabulary V and Guardrail tau_comp Sensitivity Sweeps ===")
h4 = lib.lex8_create()
try:
    cu_1m = arrow_str_to_cpp_corpus(h4, url_chunks[0])
    # V sweep on ClickBench URL 1M
    for V in (255, 1024, 4096, 16384, 32768, 65535):
        rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); av = ctypes.c_uint32()
        cidx = lib.lex8_build_col(h4, cu_1m, V, 16, 0.0, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                  ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(av))
        r_ms, s_ms = ctypes.c_double(), ctypes.c_double()
        lib.lex8_bench_col_range(h4, cidx, LO_R, LO_R_L, 1, HI_R, HI_R_L, 1, 16, ctypes.byref(r_ms))
        lib.lex8_bench_col_sort(h4, cidx, 16, None, ctypes.byref(s_ms))
        results["sensitivity"]["vocab_sweep_url_1m"].append({
            "V_cap": V, "V_actual": int(av.value), "active_mb": amb.value, "comp_ratio": rat.value,
            "train_ms": tr.value, "renum_ms": rn.value, "enc16t_ms": en.value,
            "range_16t_ms": r_ms.value, "sort_16t_ms": s_ms.value,
        })
        print(f"  Sweep V={V:5d}: MB={amb.value:.2f} ({rat.value:.2f}x) range16t={r_ms.value:.2f}ms sort16t={s_ms.value:.2f}ms")

    # Gather 8 columns for tau_comp sweep
    con_t = duckdb.connect()
    con_t.execute("SET threads=16; INSTALL tpch; LOAD tpch; CALL dbgen(sf=1);")
    tpch_lc = con_t.execute("SELECT l_comment FROM lineitem LIMIT 1000000").fetch_arrow_table()["l_comment"].combine_chunks().cast(pa.large_string())
    tpch_pn = con_t.execute("SELECT p_name FROM part").fetch_arrow_table()["p_name"].combine_chunks().cast(pa.large_string())
    con_t.close()
    with open(f"{ROOT}/data/clickbench/uuid_36b.bin", "rb") as uuid_f:
        n_u = int.from_bytes(uuid_f.read(4), "little")
        u_offs = np.frombuffer(uuid_f.read((n_u + 1) * 4), dtype=np.uint32).astype(np.uint64)
        u_data = np.frombuffer(uuid_f.read(), dtype=np.uint8)

    col_specs = [
        ("CB_URL_1M", cu_1m, True),
        ("CB_Referer_1M", arrow_str_to_cpp_corpus(h4, ref_chunks[0]), True),
        ("CB_Title_1M", arrow_str_to_cpp_corpus(h4, title_chunks[0]), True),
        ("CB_SearchPhrase_1M", arrow_str_to_cpp_corpus(h4, sp_chunks[0]), False),
        ("CB_UserAgentMinor_1M", arrow_str_to_cpp_corpus(h4, uam_chunks[0]), False),
        ("UUID_36B_1M", lib.lex8_load_corpus_raw(h4, n_u, np.ascontiguousarray(u_offs).ctypes.data_as(c_u64_p), np.ascontiguousarray(u_data).ctypes.data_as(c_u8_p)), False),
        ("TPCH_lcomment_1M", arrow_str_to_cpp_corpus(h4, tpch_lc), True),
        ("TPCH_pname_200K", arrow_str_to_cpp_corpus(h4, tpch_pn), True),
    ]
    for tau in (1.25, 1.50, 1.75, 2.00, 2.50, 3.00):
        row_t = {"tau": tau, "correct_cols": 0, "cols": {}}
        for cname, cid, exp_compress in col_specs:
            rmb, amb, rat = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            byp = ctypes.c_int(); tr, rn, en = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(); av = ctypes.c_uint32()
            cidx = lib.lex8_build_col(h4, cid, 65535, 16, tau, ctypes.byref(rmb), ctypes.byref(amb), ctypes.byref(rat),
                                      ctypes.byref(byp), ctypes.byref(tr), ctypes.byref(rn), ctypes.byref(en), ctypes.byref(av))
            s_ms = ctypes.c_double()
            lib.lex8_bench_col_sort(h4, cidx, 16, None, ctypes.byref(s_ms))
            compressed = (int(byp.value) == 0)
            ok = (compressed == exp_compress)
            if ok: row_t["correct_cols"] += 1
            row_t["cols"][cname] = {"ratio": rat.value, "bypassed": not compressed, "sort16t_ms": s_ms.value, "mb": amb.value}
        results["sensitivity"]["tau_sweep_8cols"][f"tau_{tau:.2f}"] = row_t
        print(f"  Sweep tau={tau:.2f}: correct={row_t['correct_cols']}/8")
finally:
    lib.lex8_destroy(h4)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("E008_ALL_DONE")
