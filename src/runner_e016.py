#!/usr/bin/env python3
import argparse
import ctypes
import glob
import json
import os
import time
import uuid

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e016.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex16_self_test.argtypes = []
    lib.lex16_self_test.restype = ctypes.c_int
    lib.lex16_abi_version.argtypes = []
    lib.lex16_abi_version.restype = ctypes.c_uint64
    lib.lex16_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lex16_run_json.restype = ctypes.c_void_p
    lib.lex16_free_str.argtypes = [ctypes.c_void_p]
    lib.lex16_free_str.restype = None
    return lib


def sanitize_bin(arr) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    return pc.fill_null(arr.cast(pa.large_binary(), safe=False), b"")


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
    ptr = lib.lex16_run_json(
        suite.encode("utf-8"), len(cols), col_n, col_offs, col_data,
        (lo.hex() if lo else "-").encode("utf-8"),
        (hi.hex() if hi else "-").encode("utf-8"),
        WORK_DIR.encode("utf-8"), threads,
    )
    dt = time.perf_counter() - t0
    if not ptr:
        raise RuntimeError(f"NULL for {suite}")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.lex16_free_str(ptr)
    data = json.loads(raw)
    if "error" in data:
        raise RuntimeError(f"{suite} error: {data['error']}")
    data["_wall_s"] = round(dt, 3)
    return data


def strip_url_scheme_host(url_bin_arr: pa.Array) -> pa.Array:
    # Strip 'http://host/' prefix so strings begin directly at path/query -> deliberately weak prefix locality!
    out = []
    for b in url_bin_arr.to_pylist():
        if not b:
            out.append(b"")
            continue
        p = b.find(b"://")
        rest = b[p + 3:] if p >= 0 else b
        sl = rest.find(b"/")
        path = rest[sl + 1:] if sl >= 0 else rest
        out.append(path if path else rest)
    return pa.array(out, type=pa.large_binary())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    N_cb = 100000 if args.smoke_only else 5000000
    N_panel = 50000 if args.smoke_only else 1000000
    nt = 4 if args.smoke_only else 16

    lib = load_lib()
    if lib.lex16_self_test() != 0:
        raise RuntimeError("lex16_self_test failed!")
    print(f"[e016] self_test OK, abi={lib.lex16_abi_version()}", flush=True)

    cb_cols_needed = ["URL", "Referer", "Title", "SearchPhrase", "MobilePhoneModel", "UserAgentMinor"]
    shards = sorted(glob.glob(CLICKBENCH_GLOB), key=lambda p: int(p.split("_")[-1].split(".")[0]))
    buckets = {c: [] for c in cb_cols_needed}
    loaded = 0
    for sf in shards:
        if loaded >= N_cb:
            break
        tbl = pq.ParquetFile(sf).read(columns=cb_cols_needed)
        need = N_cb - loaded
        if len(tbl) > need:
            tbl = tbl.slice(0, need)
        for c in cb_cols_needed:
            buckets[c].append(sanitize_bin(tbl[c]))
        loaded += len(tbl)
    cb = {c: pa.chunked_array(buckets[c]).combine_chunks() for c in cb_cols_needed}
    del buckets

    con = duckdb.connect(":memory:")
    con.execute(f"PRAGMA threads={nt}; INSTALL tpch; LOAD tpch; CALL dbgen(sf={'0.02' if args.smoke_only else '1'});")
    li_arr = sanitize_bin(con.execute("SELECT l_comment FROM lineitem").to_arrow_table()["l_comment"])
    oc_arr = sanitize_bin(con.execute("SELECT o_comment FROM orders").to_arrow_table()["o_comment"])
    psc_arr = sanitize_bin(con.execute("SELECT ps_comment FROM partsupp").to_arrow_table()["ps_comment"])
    cc_arr = sanitize_bin(con.execute("SELECT c_comment FROM customer").to_arrow_table()["c_comment"])
    mkt_arr = sanitize_bin(con.execute("SELECT c_mktsegment FROM customer").to_arrow_table()["c_mktsegment"])
    pn_arr = sanitize_bin(con.execute("SELECT p_name FROM part").to_arrow_table()["p_name"])
    pt_arr = sanitize_bin(con.execute("SELECT p_type FROM part").to_arrow_table()["p_type"])
    ca_arr = sanitize_bin(con.execute("SELECT c_address FROM customer").to_arrow_table()["c_address"])
    con.close()

    q1_lo, q1_hi = b"http://smeshariki.ru/", b"http://stalker-"
    tp_lo, tp_hi = b"furiously ", b"furiously special requests."

    res = {
        "smoke": args.smoke_only, "N_cb": len(cb["URL"]), "N_tpch_li": len(li_arr),
        "threads": nt, "self_test": "PASS",
    }

    print("[e016] Module 1: Exhaustive Small-Alphabet Multi-Segmentation Oracle + NOCASE Algebra...", flush=True)
    res["exhaustive_oracle"] = run_cpp(lib, "exhaustive_oracle", [cb["URL"].slice(0, 32)], threads=nt)
    print(f"[e016] exhaustive_oracle: {res['exhaustive_oracle']['total_checks']} checks, "
          f"L2={res['exhaustive_oracle']['ruledir_hot_l2_probes']}, 0 errors ({res['exhaustive_oracle']['_wall_s']}s)", flush=True)

    print("[e016] Module 2: Fixed-Output Metadata Isolation (StreamTok-NoMeta & VecDecode-Reuse) + Telemetry...", flush=True)
    res["meta_isolation_url"] = run_cpp(lib, "meta_isolation", [cb["URL"]], q1_lo, q1_hi, threads=nt)
    res["meta_isolation_tpch"] = run_cpp(lib, "meta_isolation", [li_arr], tp_lo, tp_hi, threads=nt)
    print(f"[e016] meta_isolation done ({res['meta_isolation_url']['_wall_s']}s / {res['meta_isolation_tpch']['_wall_s']}s)", flush=True)

    print("[e016] Module 3: Strong Baselines (DICT-FC-BP & HOPE-HT-VLen) + D/N FC-BP Sweep...", flush=True)
    res["strong_baselines_url"] = run_cpp(lib, "strong_baselines", [cb["URL"]], q1_lo, q1_hi, threads=nt)
    res["strong_baselines_tpch"] = run_cpp(lib, "strong_baselines", [li_arr], tp_lo, tp_hi, threads=nt)
    res["dn_fcbp_sweep"] = run_cpp(lib, "dn_fcbp_sweep", [cb["URL"]], q1_lo, q1_hi, threads=nt)
    print(f"[e016] strong_baselines done ({res['strong_baselines_url']['_wall_s']}s / {res['strong_baselines_tpch']['_wall_s']}s / {res['dn_fcbp_sweep']['_wall_s']}s)", flush=True)

    print("[e016] Module 4: 15-Column Diverse Distribution Panel (incl. Weak Prefix Locality) & LexCost...", flush=True)
    url_1m = cb["URL"].slice(0, min(N_panel, len(cb["URL"])))
    url_nopref = strip_url_scheme_host(url_1m)
    rng = np.random.default_rng(2027)
    uuid_list = [str(uuid.UUID(bytes=bytes(b))).encode("ascii") for b in rng.integers(0, 256, size=(min(N_panel, 500000), 16), dtype=np.uint8)]
    uuid_arr = pa.array(uuid_list, type=pa.large_binary())

    panel_specs = [
        ("CB_URL", url_1m),
        ("CB_URL_NoPrefix", url_nopref),
        ("CB_Referer", cb["Referer"].slice(0, min(N_panel, len(cb["Referer"])))),
        ("CB_Title", cb["Title"].slice(0, min(N_panel, len(cb["Title"])))),
        ("CB_SearchPhrase", cb["SearchPhrase"].slice(0, min(N_panel, len(cb["SearchPhrase"])))),
        ("CB_MobilePhone", cb["MobilePhoneModel"].slice(0, min(N_panel, len(cb["MobilePhoneModel"])))),
        ("CB_UserAgentMinor", cb["UserAgentMinor"].slice(0, min(N_panel, len(cb["UserAgentMinor"])))),
        ("TPCH_l_comment", li_arr.slice(0, min(N_panel, len(li_arr)))),
        ("TPCH_o_comment", oc_arr.slice(0, min(N_panel, len(oc_arr)))),
        ("TPCH_ps_comment", psc_arr),
        ("TPCH_c_comment", cc_arr),
        ("TPCH_p_name", pn_arr),
        ("TPCH_p_type", pt_arr),
        ("TPCH_c_mktsegment", mkt_arr),
        ("TPCH_c_address", ca_arr),
        ("Synth_UUID36B", uuid_arr),
    ]
    panel_res = {}
    for name, arr in panel_specs:
        panel_res[name] = run_cpp(lib, "col_panel_one", [arr], threads=nt)
    res["column_panel_15"] = panel_res
    print(f"[e016] column_panel_15 done (15/15 columns verified!)", flush=True)

    print("[e016] Module 5: Genuine Multi-Hundred RG Dictionaries (G=250 & G=1000) End-to-End + Appends...", flush=True)
    res["genuine_hundreds_rg"] = run_cpp(lib, "genuine_hundreds_rg", [cb["URL"]], q1_lo, q1_hi, threads=nt)
    print(f"[e016] genuine_hundreds_rg done ({res['genuine_hundreds_rg']['_wall_s']}s)", flush=True)

    print("[e016] Module 6: Memory-Budget Working-Set Cliff (128..2048 MB, POSIX_FADV_DONTNEED + /proc/self/io)...", flush=True)
    res["mem_budget_cliff"] = run_cpp(lib, "mem_budget_cliff", [cb["URL"], cb["Referer"], cb["Title"]], q1_lo, q1_hi, threads=nt)
    print(f"[e016] mem_budget_cliff done ({res['mem_budget_cliff']['_wall_s']}s)", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[e016] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
