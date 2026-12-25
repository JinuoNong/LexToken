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
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e011.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")
LLAMA_TOK_JSON = os.environ.get("LLAMA_TOK_JSON", "models/Meta-Llama-3.1-8B-Instruct/tokenizer.json")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_i32_p = ctypes.POINTER(ctypes.c_int32)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex11_self_test.argtypes = []
    lib.lex11_self_test.restype = ctypes.c_int
    lib.lex11_abi_version.argtypes = []
    lib.lex11_abi_version.restype = ctypes.c_uint64
    lib.lex11_run_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.POINTER(c_u64_p),
        ctypes.POINTER(c_u8_p),
        c_i32_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.lex11_run_json.restype = ctypes.c_void_p
    lib.lex11_free_str.argtypes = [ctypes.c_void_p]
    lib.lex11_free_str.restype = None
    return lib


def bytes_to_unicode_inv():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_llama3_65k_vocab_arrow(max_v: int = 65535) -> pa.Array:
    with open(LLAMA_TOK_JSON, "r", encoding="utf-8") as f:
        tj = json.load(f)
    vocab = tj["model"]["vocab"]
    u2b = bytes_to_unicode_inv()
    # Sort by BPE merge rank (token ID) ascending so we keep the 65,535 most frequent/earliest tokens
    items = sorted(vocab.items(), key=lambda kv: kv[1])
    seen = set(bytes([b]) for b in range(256))
    toks = [bytes([b]) for b in range(256)]
    for tok_str, _tid in items:
        if len(toks) >= max_v:
            break
        try:
            raw_b = bytes([u2b[ch] for ch in tok_str])
        except KeyError:
            raw_b = tok_str.encode("utf-8", errors="ignore")
        if 1 <= len(raw_b) <= 64 and raw_b not in seen:
            seen.add(raw_b)
            toks.append(raw_b)
    return pa.array(toks, type=pa.large_binary())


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
            data_view = np.ascontiguousarray(np.frombuffer(bufs[2], dtype=np.uint8)[int(base) : end_b]) if (bufs[2] is not None and end_b > int(base)) else np.zeros(1, dtype=np.uint8)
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


def run_cpp(lib, suite: str, cols: list[pa.Array], int_np: np.ndarray | None = None,
            lo_b: bytes = b"", hi_b: bytes = b"", threads: int = 16) -> dict:
    n, col_n, col_offs, col_data, _ka = extract_arrow_views(cols)
    int_p = int_np.ctypes.data_as(c_i32_p) if int_np is not None else ctypes.cast(0, c_i32_p)
    t0 = time.perf_counter()
    ptr = lib.lex11_run_json(
        suite.encode("utf-8"),
        n, col_n, col_offs, col_data, int_p,
        (lo_b.hex() if lo_b else "-").encode("utf-8"),
        (hi_b.hex() if hi_b else "-").encode("utf-8"),
        WORK_DIR.encode("utf-8"),
        threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL return for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex11_free_str(ptr)
    res = json.loads(raw)
    if "error" in res:
        raise RuntimeError(f"C++ error in {suite}: {res['error']}")
    res["_wall_s"] = round(dt, 3)
    return res


def configure_duckdb(c: duckdb.DuckDBPyConnection, work_dir: str) -> None:
    tmp_d = os.path.join(work_dir, "duck_tmp")
    ext_d = os.path.join(work_dir, "duck_ext")
    os.makedirs(tmp_d, exist_ok=True)
    os.makedirs(ext_d, exist_ok=True)
    c.execute(f"SET home_directory='{work_dir}';")
    c.execute(f"SET temp_directory='{tmp_d}';")
    c.execute(f"SET extension_directory='{ext_d}';")


def sql_q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def med_ms(fn, reps: int = 5):
    out = fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(ts), 2), out


def raw_hash61_py(b: bytes) -> int:
    m61 = (1 << 61) - 1
    base = 1315423911
    h = 0
    for byte in b:
        h = (h * base + (byte + 1)) % m61
    return h


def mix64_py(z: int) -> int:
    mask = (1 << 64) - 1
    z &= mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def bench_duckdb_joins_and_gb(fact_arr: pa.Array, dim_arr: pa.Array, cb_tbl: pa.Table,
                              lo_r: str, hi_r: str, work_dir: str, threads: int = 16) -> dict:
    db_fsst = os.path.join(work_dir, "e11_fsst.duckdb")
    for p in (db_fsst, db_fsst + ".wal"):
        if os.path.exists(p):
            os.remove(p)

    fact_tbl = pa.table({"fid": pa.array(np.arange(len(fact_arr), dtype=np.int32)), "k": fact_arr})
    dim_tbl = pa.table({"did": pa.array(np.arange(len(dim_arr), dtype=np.int32)), "k": dim_arr})
    f1m_tbl = pa.table({"fid": pa.array(np.arange(min(len(fact_arr), 1000000), dtype=np.int32)),
                        "k": fact_arr.slice(0, min(len(fact_arr), 1000000))})
    out = {}
    for label, db_path, comp in [
        ("DuckDB_Uncomp", ":memory:", "uncompressed"),
        ("DuckDB_FSST", db_fsst, "fsst"),
    ]:
        c = duckdb.connect(db_path)
        configure_duckdb(c, work_dir)
        c.execute(f"PRAGMA threads={threads}; SET memory_limit='40GB'; SET default_collation='binary'; PRAGMA force_compression='{comp}';")
        c.register("ft_a", fact_tbl); c.register("dt_a", dim_tbl); c.register("f1_a", f1m_tbl); c.register("cb_a", cb_tbl)
        c.execute("CREATE TABLE fact AS SELECT * FROM ft_a;")
        c.execute("CREATE TABLE dim AS SELECT * FROM dt_a;")
        c.execute("CREATE TABLE fact1m AS SELECT * FROM f1_a;")
        c.execute("CREATE TABLE hits AS SELECT * FROM cb_a;")
        if db_path != ":memory:":
            c.execute("CHECKPOINT;")
        for nm in ("ft_a", "dt_a", "f1_a", "cb_a"):
            c.unregister(nm)

        rec = {}
        for nt in ([1, threads] if threads > 1 else [1]):
            c.execute(f"PRAGMA threads={nt};")
            c.execute("PREPARE pj1 AS SELECT COUNT(*) FROM fact f JOIN dim d ON f.k = d.k WHERE f.k >= $1 AND f.k <= $2;")
            c.execute("PREPARE pj2 AS SELECT COUNT(*) FROM fact f JOIN dim d ON f.k = d.k;")
            c.execute("PREPARE pjh AS SELECT COUNT(*) FROM fact1m f JOIN dim d ON f.k = d.k;")
            c.execute("PREPARE pgb AS SELECT RegionID, COUNT(*), MIN(Title) FROM hits WHERE URL >= $1 AND URL <= $2 GROUP BY RegionID;")
            q1_sql = f"EXECUTE pj1({sql_q(lo_r)}, {sql_q(hi_r)});"
            gb_sql = f"EXECUTE pgb({sql_q(lo_r)}, {sql_q(hi_r)});"
            j1_ms, j1_cnt = med_ms(lambda: c.execute(q1_sql).fetchone()[0], 3)
            j2_ms, j2_cnt = med_ms(lambda: c.execute("EXECUTE pj2;").fetchone()[0], 3)
            jh_ms, jh_cnt = med_ms(lambda: c.execute("EXECUTE pjh;").fetchone()[0], 3)
            gb_ms, gb_rows = med_ms(lambda: c.execute(gb_sql).fetchall(), 5)
            # Compute bit-exact parity checksum matching C++ GroupByMinMax!
            gb_rows_sorted = sorted(gb_rows, key=lambda r: int(r[0]))
            chk = 0
            tot_m = 0
            for rid, cnt, mtitle in gb_rows_sorted:
                tot_m += int(cnt)
                th = raw_hash61_py(mtitle.encode("utf-8"))
                u_rid = int(rid) & 0xFFFFFFFF
                chk = mix64_py(chk ^ ((u_rid * 1315423911) & 0xFFFFFFFFFFFFFFFF) ^ ((int(cnt) * 2654435761) & 0xFFFFFFFFFFFFFFFF) ^ th)
            for pn in ("pj1", "pj2", "pjh", "pgb"):
                c.execute(f"DEALLOCATE PREPARE {pn};")
            rec[f"t{nt}"] = {
                "join1_ms": j1_ms, "join1_pairs": int(j1_cnt),
                "join2_ms": j2_ms, "join2_pairs": int(j2_cnt),
                "het1m_ms": jh_ms, "het1m_pairs": int(jh_cnt),
                "gb_minmax_ms": gb_ms, "gb_matched": tot_m,
                "gb_groups": len(gb_rows_sorted), "gb_checksum": chk,
            }
        c.close()
        if db_path != ":memory:":
            for p in (db_path, db_path + ".wal"):
                if os.path.exists(p):
                    os.remove(p)
        out[label] = rec
    return out


def bench_cold_parquet_and_duckdb(url_arr: pa.Array, lo_r: str, hi_r: str, work_dir: str, threads: int = 16) -> dict:
    """Cold file read + Q1 Range filter on Parquet (Uncomp/Snappy/Zstd) & DuckDB FSST file after POSIX_FADV_DONTNEED."""
    tbl = pa.table({"URL": url_arr})
    res = {}
    for comp in ("none", "snappy", "zstd"):
        pfile = os.path.join(work_dir, f"cold_url_{comp}.parquet")
        pq.write_table(tbl, pfile, compression=comp, use_dictionary=False)
        sz_mb = round(os.path.getsize(pfile) / (1024.0 * 1024.0), 2)
        fd = os.open(pfile, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        c = duckdb.connect(":memory:")
        configure_duckdb(c, work_dir)
        c.execute(f"PRAGMA threads={threads}; SET default_collation='binary';")
        t0 = time.perf_counter()
        ans = c.execute(f"SELECT COUNT(*) FROM read_parquet({sql_q(pfile)}) WHERE URL >= {sql_q(lo_r)} AND URL <= {sql_q(hi_r)};").fetchone()[0]
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        c.close()
        os.remove(pfile)
        res[f"parquet_{comp}"] = {"file_mb": sz_mb, "cold_q1_ms": dt_ms, "ans": int(ans)}

    # Persistent DuckDB FSST file cold read
    db_file = os.path.join(work_dir, "cold_url_fsst.duckdb")
    for p in (db_file, db_file + ".wal"):
        if os.path.exists(p):
            os.remove(p)
    c = duckdb.connect(db_file)
    configure_duckdb(c, work_dir)
    c.execute(f"PRAGMA threads={threads}; SET default_collation='binary'; PRAGMA force_compression='fsst';")
    c.register("u_a", tbl)
    c.execute("CREATE TABLE u AS SELECT * FROM u_a; CHECKPOINT;")
    c.close()
    sz_mb = round(os.path.getsize(db_file) / (1024.0 * 1024.0), 2)
    fd = os.open(db_file, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    c = duckdb.connect(db_file, read_only=True)
    configure_duckdb(c, work_dir)
    c.execute(f"PRAGMA threads={threads}; SET default_collation='binary';")
    t0 = time.perf_counter()
    ans = c.execute(f"SELECT COUNT(*) FROM u WHERE URL >= {sql_q(lo_r)} AND URL <= {sql_q(hi_r)};").fetchone()[0]
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    c.close()
    for p in (db_file, db_file + ".wal"):
        if os.path.exists(p):
            os.remove(p)
    res["duckdb_fsst_file"] = {"file_mb": sz_mb, "cold_q1_ms": dt_ms, "ans": int(ans)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lib = load_lib()
    rc = lib.lex11_self_test()
    if rc != 0:
        raise RuntimeError(f"lex11_self_test failed with rc={rc}")
    print(f"[e011] self_test OK, abi={lib.lex11_abi_version()}", flush=True)

    n_rows = 100000 if args.smoke else 5000000
    files = sorted(glob.glob(CLICKBENCH_GLOB))[: (1 if args.smoke else 5)]
    print(f"[e011] Loading ClickBench N={n_rows} from {len(files)} parquet file(s)...", flush=True)
    tables = [pq.read_table(f, columns=["URL", "Referer", "Title", "RegionID"]) for f in files]
    full_tbl = pa.concat_tables(tables).slice(0, n_rows)
    url_s = sanitize_utf8(full_tbl["URL"])
    ref_s = sanitize_utf8(full_tbl["Referer"])
    tit_s = sanitize_utf8(full_tbl["Title"])
    reg_np = np.ascontiguousarray(full_tbl["RegionID"].combine_chunks().cast(pa.int32()).to_numpy(zero_copy_only=False), dtype=np.int32)
    cb_tbl = pa.table({"URL": url_s, "Referer": ref_s, "Title": tit_s, "RegionID": pa.array(reg_np)})
    del tables, full_tbl
    gc.collect()

    lo_r, hi_r = "http://smeshariki.ru/", "http://stalker-"
    lo_b, hi_b = lo_r.encode("utf-8"), hi_r.encode("utf-8")

    # Fact 3M / Dim (distinct URLs from rows 3M..5M) matching e007/e009 cross-dict join protocol
    fact_n = min(len(url_s), 60000 if args.smoke else 3000000)
    fact_arr = url_s.slice(0, fact_n)
    dim_src = url_s.slice(fact_n, len(url_s) - fact_n)
    dim_arr = pc.unique(dim_src).cast(pa.large_string())
    print(f"[e011] Join split: Fact={len(fact_arr)}, Dim={len(dim_arr)}", flush=True)

    out = {"smoke": bool(args.smoke), "N": n_rows, "threads": args.threads, "self_test": "LEX11_SELF_TEST_OK"}

    print("[e011] Running DuckDB Joins & GroupBy-MinTitle baseline...", flush=True)
    out["duckdb_joins_gb"] = bench_duckdb_joins_and_gb(fact_arr, dim_arr, cb_tbl, lo_r, hi_r, WORK_DIR, args.threads)

    print("[e011] Running Module A: HomoHashJoin (D_F != D_D, FSSTxTok, OnPairxTok)...", flush=True)
    out["module_a_homohash"] = run_cpp(lib, "homohash", [fact_arr, dim_arr], None, lo_b, hi_b, args.threads)
    # Bit-exact parity vs DuckDB!
    tkey = f"t{args.threads}"
    dk = out["duckdb_joins_gb"]["DuckDB_Uncomp"][tkey]
    ma = out["module_a_homohash"]["runs"][tkey]
    assert dk["join1_pairs"] == ma["join1_sel"]["pairs"], f"JOIN1 parity mismatch: {dk['join1_pairs']} vs {ma['join1_sel']['pairs']}"
    assert dk["join2_pairs"] == ma["join2_full"]["pairs"], f"JOIN2 parity mismatch: {dk['join2_pairs']} vs {ma['join2_full']['pairs']}"
    assert dk["het1m_pairs"] == ma["het_1m"]["pairs"], f"Het1M parity mismatch: {dk['het1m_pairs']} vs {ma['het_1m']['pairs']}"
    print(f"  -> Module A PASS! JOIN2 16t: DuckDB Unc={dk['join2_ms']}ms FSST={out['duckdb_joins_gb']['DuckDB_FSST'][tkey]['join2_ms']}ms | Cpp-Raw={ma['join2_full']['raw_ms']:.2f}ms | LexToken HomoHash={ma['join2_full']['lex_ms']:.2f}ms", flush=True)

    print("[e011] Running Module C: Zero-Decompression GROUP BY RegionID, COUNT(*), MIN(Title)...", flush=True)
    out["module_c_groupby_minmax"] = run_cpp(lib, "groupby_minmax", [url_s, tit_s], reg_np, lo_b, hi_b, args.threads)
    mc = out["module_c_groupby_minmax"]["runs"][tkey]
    assert dk["gb_matched"] == mc["matched_rows"], f"GB matched mismatch: {dk['gb_matched']} vs {mc['matched_rows']}"
    assert dk["gb_groups"] == mc["num_groups"], f"GB groups mismatch: {dk['gb_groups']} vs {mc['num_groups']}"
    assert dk["gb_checksum"] == mc["parity_checksum"], f"GB checksum mismatch: {dk['gb_checksum']} vs {mc['parity_checksum']}"
    print(f"  -> Module C PASS (0 errors)! 16t: DuckDB Unc={dk['gb_minmax_ms']}ms FSST={out['duckdb_joins_gb']['DuckDB_FSST'][tkey]['gb_minmax_ms']}ms | Cpp-Raw={mc['raw_ms']:.2f}ms | LexToken Pushdown={mc['lex_ms']:.2f}ms", flush=True)

    print("[e011] Running Module B: Two-Level Prefix-Adaptive Compressed HINT (RuleIntervalDir v2)...", flush=True)
    out["module_b_ruledir_v2"] = run_cpp(lib, "ruledir_v2", [url_s], None, b"", b"", args.threads)
    for row in out["module_b_ruledir_v2"]["rows"]:
        rt = row[tkey]
        print(f"  -> {row['config']}: v2={rt['v2_probe_ms']:.1f}ms ({rt['v2_mb']:.2f}MB, strad={rt['strad_pct']:.1f}%) vs RawHINT={rt['hint_probe_ms']:.1f}ms ({row['hint_mb']:.2f}MB) vs RawElemBS={rt['ebs_probe_ms']:.1f}ms ({row['ebs_mb']:.2f}MB)", flush=True)

    print("[e011] Running Module D: 4-Codec Universality (Llama3-Tok65K, OnPair-16b, Tok65K) on ClickBench URL & English TPC-H l_comment...", flush=True)
    llama_v = load_llama3_65k_vocab_arrow(65535)
    out["module_d_four_codecs_url"] = run_cpp(lib, "four_codecs", [url_s, llama_v], None, lo_b, hi_b, args.threads)
    for cd in out["module_d_four_codecs_url"]["codecs"]:
        print(f"  -> URL {cd['codec']}: {cd['mb']:.1f}MB ({cd['cr']:.2f}x) | R16t dec={cd['r16_dec_ms']:.1f}ms -> lex={cd['r16_lex_ms']:.2f}ms | Sort16t dec={cd['s16_dec_ms']:.1f}ms -> lex={cd['s16_lex_ms']:.1f}ms", flush=True)

    # Also test English natural text: official DuckDB dbgen(sf=1) TPC-H l_comment!
    c_tpch = duckdb.connect(":memory:")
    configure_duckdb(c_tpch, WORK_DIR)
    c_tpch.execute(f"PRAGMA threads={args.threads}; CALL dbgen(sf={0.02 if args.smoke else 1});")
    li_arr = sanitize_utf8(c_tpch.execute("SELECT l_comment FROM lineitem;").fetch_arrow_table()["l_comment"])
    c_tpch.close()
    out["module_d_four_codecs_tpch"] = run_cpp(lib, "four_codecs", [li_arr, llama_v], None, b"carefully ", b"furious", args.threads)
    for cd in out["module_d_four_codecs_tpch"]["codecs"]:
        print(f"  -> TPCH {cd['codec']}: {cd['mb']:.1f}MB ({cd['cr']:.2f}x) | R16t dec={cd['r16_dec_ms']:.1f}ms -> lex={cd['r16_lex_ms']:.2f}ms | Sort16t dec={cd['s16_dec_ms']:.1f}ms -> lex={cd['s16_lex_ms']:.1f}ms", flush=True)
    del li_arr
    gc.collect()

    print("[e011] Running Module E: Dict-Pool G=1000 D=50 + Cold File I/O...", flush=True)
    out["module_e_dictpool_coldio"] = run_cpp(lib, "dictpool_coldio", [url_s], None, lo_b, hi_b, args.threads)
    out["module_e_cold_parquet_duckdb"] = bench_cold_parquet_and_duckdb(url_s, lo_r, hi_r, WORK_DIR, args.threads)
    cold_ans = out["module_e_dictpool_coldio"]["cold_io_5m_url"]["q1_ans"]
    for k, v in out["module_e_cold_parquet_duckdb"].items():
        assert v["ans"] == cold_ans, f"Cold IO parity mismatch on {k}: {v['ans']} vs {cold_ans}"
    print("  -> Module E PASS (0 errors)!", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[e011] ALL MODULES DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
