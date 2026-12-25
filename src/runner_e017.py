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
SO_PATH = os.path.join(WORK_DIR, "liblextoken_e017.so")
CLICKBENCH_GLOB = os.environ.get("CLICKBENCH_GLOB", "data/clickbench/hits_*.parquet")

c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)


def load_lib():
    lib = ctypes.CDLL(SO_PATH)
    lib.lex17_self_test.argtypes = []
    lib.lex17_self_test.restype = ctypes.c_int
    lib.lex17_abi_version.argtypes = []
    lib.lex17_abi_version.restype = ctypes.c_uint64
    lib.lex17_run_json.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, c_u32_p,
        ctypes.POINTER(c_u64_p), ctypes.POINTER(c_u8_p),
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lex17_run_json.restype = ctypes.c_void_p
    lib.lex17_free_str.argtypes = [ctypes.c_void_p]
    lib.lex17_free_str.restype = None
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
    ptr = lib.lex17_run_json(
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
        lib.lex17_free_str(ptr)
    data = json.loads(raw)
    if "error" in data:
        raise RuntimeError(f"{suite} error: {data['error']}")
    data["_wall_s"] = round(dt, 3)
    return data


def strip_url_scheme_host(url_bin_arr: pa.Array) -> pa.Array:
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


def summarize_lexcost_policies(panel_res: dict) -> dict:
    workloads = {
        "scan_heavy": (10.0, 0.0, False),
        "balanced": (10.0, 2.0, False),
        "sort_heavy": (2.0, 5.0, False),
        "mem_bounded_45pct": (10.0, 2.0, True),
    }
    out = {}
    for wname, (ws, wso, mem_cap) in workloads.items():
        totals = {"always_raw": 0.0, "always_fcbp": 0.0, "always_lex": 0.0,
                  "static_heuristic": 0.0, "workload_lexcost": 0.0, "oracle_opt": 0.0}
        oracle_matches_static = 0
        oracle_matches_workload = 0
        for cname, d in panel_res.items():
            b_lim = d["mb"]["raw"] * 0.45 if mem_cap else 1e9
            def op_cost(key: str) -> float:
                c = ws * d["scan_16t_ms"][key] + wso * d["sort_16t_ms"][key]
                excess = max(0.0, d["mb"][key] - b_lim)
                # Penalize excess over per-column memory cap at measured 1.25 GB/s NVMe spill write+read
                if excess > 0.0:
                    c += (ws + wso) * (excess * 1.6)
                return c
            costs = {"Raw32": op_cost("raw"), "DICT-FC-BP": op_cost("fcbp"), "LexToken": op_cost("lex")}
            best_layout = min(costs, key=costs.get)
            totals["always_raw"] += costs["Raw32"]
            totals["always_fcbp"] += costs["DICT-FC-BP"]
            totals["always_lex"] += costs["LexToken"]
            st_r = d["routes"]["static"]
            wk_r = d["routes"][wname]
            totals["static_heuristic"] += costs[st_r]
            totals["workload_lexcost"] += costs[wk_r]
            totals["oracle_opt"] += costs[best_layout]
            if st_r == best_layout:
                oracle_matches_static += 1
            if wk_r == best_layout:
                oracle_matches_workload += 1
        out[wname] = {
            "total_ms": {k: round(v, 2) for k, v in totals.items()},
            "static_oracle_accuracy": f"{oracle_matches_static}/{len(panel_res)}",
            "workload_oracle_accuracy": f"{oracle_matches_workload}/{len(panel_res)}",
            "workload_efficiency_vs_oracle_pct": round(100.0 * totals["oracle_opt"] / max(0.001, totals["workload_lexcost"]), 2),
            "static_efficiency_vs_oracle_pct": round(100.0 * totals["oracle_opt"] / max(0.001, totals["static_heuristic"]), 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    N_cb = 100000 if args.smoke_only else 5000000
    N_panel = 50000 if args.smoke_only else 1000000
    nt = 4 if args.smoke_only else 16

    lib = load_lib()
    if lib.lex17_self_test() != 0:
        raise RuntimeError("lex17_self_test failed!")
    print(f"[e017] self_test OK, abi={lib.lex17_abi_version()}", flush=True)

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
    res = {"smoke": args.smoke_only, "N_cb": len(cb["URL"]), "N_tpch_li": len(li_arr), "threads": nt, "self_test": "PASS"}

    print("[e017] Module 1: Quotient-Key Dictionary Algebra (Ordered Cross-Dict/Multi-RG NOCASE) + Complete HotSub Oracle...", flush=True)
    res["quotient_and_hotsub"] = run_cpp(lib, "quotient_and_hotsub_oracle", [cb["URL"], cb["Referer"]], q1_lo, q1_hi, threads=nt)
    print(f"[e017] Module 1 OK: {res['quotient_and_hotsub']['ordered_nocase_checks']} ordered NOCASE checks, 0 errors ({res['quotient_and_hotsub']['_wall_s']}s)", flush=True)

    print("[e017] Module 2: Matched Memory Manager + 2048-Row VecBatch-Stream Decode + Explicit Spill R/W...", flush=True)
    res["matched_mem_manager"] = run_cpp(lib, "matched_mem_manager", [cb["URL"], cb["Referer"], cb["Title"]], q1_lo, q1_hi, threads=nt)
    print(f"[e017] Module 2 OK ({res['matched_mem_manager']['_wall_s']}s)", flush=True)

    print("[e017] Module 3: Multi-RG Plan Matrix (Zero-Union Local-TopK vs Lazy Bridge vs VecBatch vs GlobalLexUnion)...", flush=True)
    res["multirg_plan_matrix"] = run_cpp(lib, "multirg_plan_matrix", [cb["URL"]], threads=nt)
    print(f"[e017] Module 3 OK ({res['multirg_plan_matrix']['_wall_s']}s)", flush=True)

    print("[e017] Module 4: Token-OVC vs Byte-OVC Composable Sort -> Ordered GroupBy Pipeline...", flush=True)
    res["token_ovc_url"] = run_cpp(lib, "token_ovc_pipeline", [cb["URL"]], threads=nt)
    res["token_ovc_tpch"] = run_cpp(lib, "token_ovc_pipeline", [li_arr], threads=nt)
    print(f"[e017] Module 4 OK ({res['token_ovc_url']['_wall_s']}s / {res['token_ovc_tpch']['_wall_s']}s)", flush=True)

    print("[e017] Module 5: Decoupled 4x4 (Selectivity x Straddle) Grid + Duplicate-Heavy Join Breakdown...", flush=True)
    res["grid_and_dup_join"] = run_cpp(lib, "grid_and_dup_join", [cb["URL"]], threads=nt)
    print(f"[e017] Module 5 OK ({res['grid_and_dup_join']['_wall_s']}s)", flush=True)

    print("[e017] Module 6: Workload- & Memory-Aware LexCost Policy across 16 Columns...", flush=True)
    url_1m = cb["URL"].slice(0, min(N_panel, len(cb["URL"])))
    url_nopref = strip_url_scheme_host(url_1m)
    rng = np.random.default_rng(2027)
    uuid_list = [str(uuid.UUID(bytes=bytes(b))).encode("ascii") for b in rng.integers(0, 256, size=(min(N_panel, 500000), 16), dtype=np.uint8)]
    uuid_arr = pa.array(uuid_list, type=pa.large_binary())
    panel_specs = [
        ("CB_URL", url_1m), ("CB_URL_NoPrefix", url_nopref),
        ("CB_Referer", cb["Referer"].slice(0, min(N_panel, len(cb["Referer"])))),
        ("CB_Title", cb["Title"].slice(0, min(N_panel, len(cb["Title"])))),
        ("CB_SearchPhrase", cb["SearchPhrase"].slice(0, min(N_panel, len(cb["SearchPhrase"])))),
        ("CB_MobilePhone", cb["MobilePhoneModel"].slice(0, min(N_panel, len(cb["MobilePhoneModel"])))),
        ("CB_UserAgentMinor", cb["UserAgentMinor"].slice(0, min(N_panel, len(cb["UserAgentMinor"])))),
        ("TPCH_l_comment", li_arr.slice(0, min(N_panel, len(li_arr)))),
        ("TPCH_o_comment", oc_arr.slice(0, min(N_panel, len(oc_arr)))),
        ("TPCH_ps_comment", psc_arr), ("TPCH_c_comment", cc_arr),
        ("TPCH_p_name", pn_arr), ("TPCH_p_type", pt_arr),
        ("TPCH_c_mktsegment", mkt_arr), ("TPCH_c_address", ca_arr),
        ("Synth_UUID36B", uuid_arr),
    ]
    panel_res = {}
    for name, arr in panel_specs:
        panel_res[name] = run_cpp(lib, "workload_lexcost_one", [arr], threads=nt)
    res["workload_lexcost_panel"] = panel_res
    res["workload_lexcost_summary"] = summarize_lexcost_policies(panel_res)
    print(f"[e017] Module 6 OK (16/16 columns)", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[e017] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
