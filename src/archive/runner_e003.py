
import ctypes
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

ROOT = os.environ.get("LEXTOKEN_ROOT", os.getcwd())
LIB_PATH = f"{ROOT}/observed/prior_runs/liblextoken_l3.so"
PARQ0 = f"{ROOT}/data/clickbench/hits_0.parquet"
UUID_BIN = f"{ROOT}/data/clickbench/uuid_36b.bin"
OUT_JSON = f"{ROOT}/observed/prior_runs/e003.json"

lib = ctypes.CDLL(LIB_PATH)
c_u32_p = ctypes.POINTER(ctypes.c_uint32)
c_u64_p = ctypes.POINTER(ctypes.c_uint64)
c_u16_p = ctypes.POINTER(ctypes.c_uint16)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)

lib.lex_handle_create.restype = ctypes.c_void_p
lib.lex_handle_destroy.argtypes = [ctypes.c_void_p]
lib.lex_self_test.restype = ctypes.c_int

lib.lex_load_corpus_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint32, c_u64_p, c_u8_p]
lib.lex_load_corpus_raw.restype = ctypes.c_int
lib.lex_load_corpus_bin.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.lex_load_corpus_bin.restype = ctypes.c_int

lib.lex_build_tok_col.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.lex_build_tok_col.restype = ctypes.c_int

lib.lex_build_frozen_append.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
    c_dbl_p, c_dbl_p
]
lib.lex_build_frozen_append.restype = ctypes.c_int

lib.lex_load_external_renumber.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, c_u8_p, c_u32_p,
    ctypes.c_uint32, c_u64_p, c_u16_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.lex_load_external_renumber.restype = ctypes.c_int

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
lib.lex_bench_sort.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u32_p, c_int_p, c_dbl_p
]

assert lib.lex_self_test() == 0, "C++ L3 self-test failed!"


def gpt2_u2b():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


U2B = gpt2_u2b()


def decode_bpe_token_bytes(tok_str: str) -> bytes:
    return bytes(U2B[ch] for ch in tok_str)


def utf8_strings_from_parquet(col_name: str, limit: int = 1000000):
    tbl = pq.ParquetFile(PARQ0).read(columns=[col_name])
    raw_list = tbl[col_name].to_pylist()[:limit]
    strs = []
    b_list = []
    for x in raw_list:
        if x is None:
            b = b""
        elif isinstance(x, bytes):
            b = x
        else:
            b = x.encode("utf-8", "replace")
        s = b.decode("utf-8", "replace")
        strs.append(s)
        b_list.append(s.encode("utf-8"))
    return strs, b_list


def encode_strings_corpus(h, b_list):
    N = len(b_list)
    offs = np.zeros(N + 1, dtype=np.uint64)
    lens = np.fromiter((len(b) for b in b_list), dtype=np.uint64, count=N)
    np.cumsum(lens, out=offs[1:])
    flat = np.frombuffer(b"".join(b_list), dtype=np.uint8)
    data_ptr = flat.ctypes.data_as(c_u8_p) if len(flat) > 0 else ctypes.cast(ctypes.create_string_buffer(1), c_u8_p)
    cid = lib.lex_load_corpus_raw(h, N, offs.ctypes.data_as(c_u64_p), data_ptr)
    return cid, offs


def build_hf_bpe_vocab_and_encode(strs, b_list, vocab_size=32768, train_limit=None):
    # Train real HuggingFace Rust Byte-Level BPE on sampled rows and encode full column
    sample_pool = strs[:train_limit] if train_limit else strs
    step = max(1, len(sample_pool) // 100000)
    train_iter = sample_pool[::step]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[]
    )
    t_tr0 = time.perf_counter()
    tok.train_from_iterator(train_iter, trainer=trainer)
    train_ms = (time.perf_counter() - t_tr0) * 1000.0

    # Extract raw byte vocabulary (truncate/split rare >255B tokens if any exist, ensure all 256 1B tokens exist)
    vmap = tok.get_vocab()
    max_id = max(vmap.values())
    inv = [b""] * (max_id + 1)
    for ts, tid in vmap.items():
        inv[tid] = decode_bpe_token_bytes(ts)

    t_en0 = time.perf_counter()
    row_ids = []
    batch = 50000
    for start in range(0, len(strs), batch):
        encs = tok.encode_batch(strs[start:start + batch])
        row_ids.extend(e.ids for e in encs)
    encode_ms = (time.perf_counter() - t_en0) * 1000.0

    # Verify strict lossless reconstruction on deterministic spots BEFORE building LexDict
    for idx in [0, 1, 17, 100, 12345, len(strs) // 2, len(strs) - 1]:
        rec = b"".join(inv[t] for t in row_ids[idx])
        assert rec == b_list[idx], f"HF BPE roundtrip mismatch at row {idx}: {len(rec)} vs {len(b_list[idx])}"

    # Split any >255B rare BPE tokens on the fly and ensure every 256 byte literal exists in vocab
    byte_id = {bytes([b]): None for b in range(256)}
    valid_vocab = []
    old_to_compact = {}
    for b in range(256):
        cid = len(valid_vocab)
        valid_vocab.append(bytes([b]))
        byte_id[bytes([b])] = cid
    for tid, tb in enumerate(inv):
        if len(tb) == 1:
            old_to_compact[tid] = byte_id[tb]
        elif 1 < len(tb) <= 255:
            old_to_compact[tid] = len(valid_vocab)
            valid_vocab.append(tb)
        elif len(tb) > 255:
            old_to_compact[tid] = None  # handled below by splitting into bytes

    N = len(row_ids)
    offs = np.zeros(N + 1, dtype=np.uint64)
    flat_ids = []
    for i, ids in enumerate(row_ids):
        offs[i] = len(flat_ids)
        for t in ids:
            nt = old_to_compact[t]
            if nt is not None:
                flat_ids.append(nt)
            else:
                for byte_val in inv[t]:
                    flat_ids.append(byte_val)
    offs[N] = len(flat_ids)
    toks_arr = np.asarray(flat_ids, dtype=np.uint16)

    dict_offs = np.zeros(len(valid_vocab) + 1, dtype=np.uint32)
    dlens = np.fromiter((len(v) for v in valid_vocab), dtype=np.uint32, count=len(valid_vocab))
    np.cumsum(dlens, out=dict_offs[1:])
    dict_bytes = np.frombuffer(b"".join(valid_vocab), dtype=np.uint8)
    return {
        "train_ms": train_ms,
        "encode_ms": encode_ms,
        "V": len(valid_vocab),
        "dict_bytes": dict_bytes,
        "dict_offs": dict_offs,
        "row_offs": offs,
        "row_toks": toks_arr,
    }


def decode_idx_str(h, col_idx, row_idx):
    buf = ctypes.create_string_buffer(4096)
    ol = ctypes.c_uint32()
    lib.lex_decode_row(h, col_idx, row_idx, buf, 4096, ctypes.byref(ol))
    return buf.raw[:ol.value]


results = {
    "bpe32k_columns": {},
    "tok65k_build_amortization": {},
    "frozen_append_evolution": {},
    "sort_guardrail_audit": {}
}

h = lib.lex_handle_create()
try:
    bpe_specs = [
        ("URL", b"http://", b"http://n", b"http://yandex.ru/"),
        ("Title", b"\xd0\x9c", b"\xd0\x9f", b"\xd0\xaf"),
        ("SearchPhrase", b"a", b"m", b"http"),
        ("UserAgentMinor", b"0", b"5", b"1"),
    ]
    for col_name, r_lo, r_hi, pref in bpe_specs:
        print(f"=== [A] HF Rust Byte-Level BPE-32K on {col_name} (1M rows) ===")
        strs, b_list = utf8_strings_from_parquet(col_name, 1000000)
        bpe = build_hf_bpe_vocab_and_encode(strs, b_list, vocab_size=32768)

        renum_ms = ctypes.c_double()
        mb = ctypes.c_double()
        avg_bpt = ctypes.c_double()
        cidx = lib.lex_load_external_renumber(
            h, bpe["V"],
            bpe["dict_bytes"].ctypes.data_as(c_u8_p), bpe["dict_offs"].ctypes.data_as(c_u32_p),
            len(strs), bpe["row_offs"].ctypes.data_as(c_u64_p), bpe["row_toks"].ctypes.data_as(c_u16_p),
            ctypes.byref(renum_ms), ctypes.byref(mb), ctypes.byref(avg_bpt)
        )
        cN, cV, cMaxLen = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        cRawB, cTotTok = ctypes.c_uint64(), ctypes.c_uint64()
        lib.lex_col_stats(h, cidx, ctypes.byref(cN), ctypes.byref(cV), ctypes.byref(cMaxLen),
                          ctypes.byref(cRawB), ctypes.byref(cTotTok), ctypes.byref(mb), ctypes.byref(avg_bpt))

        # Range count (1t & 16t)
        t_ours_1, t_lazy_1, t_eager_1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_ours_16, t_lazy_16 = ctypes.c_double(), ctypes.c_double()
        lo_arr = np.frombuffer(r_lo, dtype=np.uint8)
        hi_arr = np.frombuffer(r_hi, dtype=np.uint8)
        c_ours = lib.lex_bench_range_count(h, cidx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 0, 1, ctypes.byref(t_ours_1))
        c_lazy = lib.lex_bench_range_count(h, cidx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 1, 1, ctypes.byref(t_lazy_1))
        c_eag = lib.lex_bench_range_count(h, cidx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 2, 1, ctypes.byref(t_eager_1))
        c_ours16 = lib.lex_bench_range_count(h, cidx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 0, 16, ctypes.byref(t_ours_16))
        c_lazy16 = lib.lex_bench_range_count(h, cidx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 1, 16, ctypes.byref(t_lazy_16))
        assert c_ours == c_lazy == c_eag == c_ours16 == c_lazy16, "BPE range parity error!"

        # TopK-100 DESC (1t)
        top_o = np.zeros(100, dtype=np.uint32)
        top_l = np.zeros(100, dtype=np.uint32)
        tk_ours_ms, tk_lazy_ms = ctypes.c_double(), ctypes.c_double()
        lib.lex_bench_topk(h, cidx, 100, 1, 0, 1, top_o.ctypes.data_as(c_u32_p), ctypes.byref(tk_ours_ms))
        lib.lex_bench_topk(h, cidx, 100, 1, 1, 1, top_l.ctypes.data_as(c_u32_p), ctypes.byref(tk_lazy_ms))
        assert np.array_equal(top_o, top_l), f"BPE TopK parity fail on {col_name}"

        # FullSort (1t & 16t): Ours vs Eager
        perm_o = np.zeros(len(strs), dtype=np.uint32)
        perm_e = np.zeros(len(strs), dtype=np.uint32)
        fb = ctypes.c_int()
        s_ours_1, s_eag_1, s_ours_16, s_eag_16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib.lex_bench_sort(h, cidx, 0, 1, perm_o.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(s_ours_1))
        lib.lex_bench_sort(h, cidx, 2, 1, perm_e.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(s_eag_1))
        assert np.array_equal(perm_o, perm_e), f"BPE 1t sort parity fail on {col_name}"
        lib.lex_bench_sort(h, cidx, 0, 16, perm_o.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(s_ours_16))
        lib.lex_bench_sort(h, cidx, 2, 16, perm_e.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(s_eag_16))
        assert np.array_equal(perm_o, perm_e), f"BPE 16t sort parity fail on {col_name}"

        raw_mb = cRawB.value / (1024.0 * 1024.0)
        results["bpe32k_columns"][col_name] = {
            "V": cV.value, "max_tok_len": cMaxLen.value, "raw_mb": raw_mb, "bpe_mb": mb.value,
            "avg_bpt": avg_bpt.value,
            "bpe_train_ms": bpe["train_ms"], "bpe_encode_ms": bpe["encode_ms"], "lex_renumber_ms": renum_ms.value,
            "range_matches": int(c_ours),
            "range_1t_ms": {"ours": t_ours_1.value, "lazy": t_lazy_1.value, "eager": t_eager_1.value},
            "range_16t_ms": {"ours": t_ours_16.value, "lazy": t_lazy_16.value},
            "topk100_1t_ms": {"ours": tk_ours_ms.value, "lazy": tk_lazy_ms.value},
            "sort_1t_ms": {"ours": s_ours_1.value, "eager": s_eag_1.value, "guardrail_fallback": bool(fb.value)},
            "sort_16t_ms": {"ours": s_ours_16.value, "eager": s_eag_16.value}
        }
        print(f"  {col_name}: raw={raw_mb:.1f}MB -> BPE={mb.value:.1f}MB (renum={renum_ms.value:.2f}ms) | "
              f"Range1t {t_ours_1.value:.2f} vs Lazy {t_lazy_1.value:.2f}ms | "
              f"TopK {tk_ours_ms.value:.2f} vs {tk_lazy_ms.value:.2f}ms | "
              f"Sort1t {s_ours_1.value:.1f} vs Eag {s_eag_1.value:.1f}ms | "
              f"Sort16t {s_ours_16.value:.1f} vs Eag {s_eag_16.value:.1f}ms")

        if col_name in ("URL", "Title"):
            # (B) & (C): Tok65K Build Amortization & Frozen-Dict 10% -> 100% Row-Group Append
            cid, _offs_ref = encode_strings_corpus(h, b_list)
            tr_ms, rn_ms, en1_ms, tok_mb = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            tk1 = lib.lex_build_tok_col(h, cid, len(strs), 65535, 1, ctypes.byref(tr_ms), ctypes.byref(rn_ms), ctypes.byref(en1_ms), ctypes.byref(tok_mb))
            tr16_ms, rn16_ms, en16_ms, tok16_mb = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            tk16 = lib.lex_build_tok_col(h, cid, len(strs), 65535, 16, ctypes.byref(tr16_ms), ctypes.byref(rn16_ms), ctypes.byref(en16_ms), ctypes.byref(tok16_mb))
            results["tok65k_build_amortization"][col_name] = {
                "raw_mb": raw_mb, "tok65k_mb": tok16_mb.value,
                "train_ms": tr_ms.value, "renumber_subtree_ms": rn16_ms.value,
                "encode_1t_ms": en1_ms.value, "encode_16t_ms": en16_ms.value,
                "renum_pct_of_build_1t": 100.0 * rn_ms.value / max(1e-6, tr_ms.value + rn_ms.value + en1_ms.value)
            }
            print(f"  [Tok65K Build {col_name}] train={tr_ms.value:.1f}ms, renum+subtree={rn16_ms.value:.2f}ms, "
                  f"enc1t={en1_ms.value:.1f}ms, enc16t={en16_ms.value:.1f}ms")

            ora_mb, frz_mb = ctypes.c_double(), ctypes.c_double()
            ora_idx = lib.lex_build_frozen_append(h, cid, 100000, 65535, 16, ctypes.byref(ora_mb), ctypes.byref(frz_mb))
            frz_idx = ora_idx + 1
            fo_r, ff_r = ctypes.c_double(), ctypes.c_double()
            fo_s, ff_s = ctypes.c_double(), ctypes.c_double()
            c1 = lib.lex_bench_range_count(h, ora_idx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 0, 16, ctypes.byref(fo_r))
            c2 = lib.lex_bench_range_count(h, frz_idx, lo_arr.ctypes.data_as(c_u8_p), len(r_lo), hi_arr.ctypes.data_as(c_u8_p), len(r_hi), 0, 0, 16, ctypes.byref(ff_r))
            assert c1 == c2, "Frozen append range parity fail!"
            p1 = np.zeros(len(strs), dtype=np.uint32)
            p2 = np.zeros(len(strs), dtype=np.uint32)
            lib.lex_bench_sort(h, ora_idx, 0, 16, p1.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(fo_s))
            lib.lex_bench_sort(h, frz_idx, 0, 16, p2.ctypes.data_as(c_u32_p), ctypes.byref(fb), ctypes.byref(ff_s))
            assert np.array_equal(p1, p2), "Frozen append sort parity fail!"
            results["frozen_append_evolution"][col_name] = {
                "train_fraction": 0.10, "oracle_mb": ora_mb.value, "frozen_rg0_mb": frz_mb.value,
                "size_ratio": frz_mb.value / ora_mb.value,
                "range_16t_ms": {"oracle": fo_r.value, "frozen_rg0": ff_r.value},
                "sort_16t_ms": {"oracle": fo_s.value, "frozen_rg0": ff_s.value}
            }
            print(f"  [Frozen RG0 10%->100% {col_name}] MB: {ora_mb.value:.2f} -> {frz_mb.value:.2f}MB | "
                  f"Sort16t: {fo_s.value:.1f} -> {ff_s.value:.1f}ms")

    # (D) 5-Line Guardrail Verification on UUID_36B_1M vs URL
    print("=== [D] 5-Line Sort Guardrail Audit on UUID_36B_1M ===")
    u_cid = lib.lex_load_corpus_bin(h, UUID_BIN.encode("utf-8"))
    utr, urn, uen, umb = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    u_col = lib.lex_build_tok_col(h, u_cid, 1000000, 65535, 16, ctypes.byref(utr), ctypes.byref(urn), ctypes.byref(uen), ctypes.byref(umb))
    uN, uV, uML = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
    uRB, uTT = ctypes.c_uint64(), ctypes.c_uint64()
    u_bpt = ctypes.c_double()
    lib.lex_col_stats(h, u_col, ctypes.byref(uN), ctypes.byref(uV), ctypes.byref(uML), ctypes.byref(uRB), ctypes.byref(uTT), ctypes.byref(umb), ctypes.byref(u_bpt))
    pu1, pu2 = np.zeros(uN.value, dtype=np.uint32), np.zeros(uN.value, dtype=np.uint32)
    fb_g, fb_ng = ctypes.c_int(), ctypes.c_int()
    ms_guard_1, ms_noguard_1, ms_guard_16, ms_noguard_16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    lib.lex_bench_sort(h, u_col, 0, 1, pu1.ctypes.data_as(c_u32_p), ctypes.byref(fb_g), ctypes.byref(ms_guard_1))
    lib.lex_bench_sort(h, u_col, 1, 1, pu2.ctypes.data_as(c_u32_p), ctypes.byref(fb_ng), ctypes.byref(ms_noguard_1))
    assert np.array_equal(pu1, pu2), "UUID guardrail 1t sort parity fail!"
    lib.lex_bench_sort(h, u_col, 0, 16, pu1.ctypes.data_as(c_u32_p), ctypes.byref(fb_g), ctypes.byref(ms_guard_16))
    lib.lex_bench_sort(h, u_col, 1, 16, pu2.ctypes.data_as(c_u32_p), ctypes.byref(fb_ng), ctypes.byref(ms_noguard_16))
    assert np.array_equal(pu1, pu2), "UUID guardrail 16t sort parity fail!"
    results["sort_guardrail_audit"]["UUID_36B_1M"] = {
        "avg_bpt": u_bpt.value, "triggered": bool(fb_g.value),
        "sort_1t_ms": {"with_guardrail": ms_guard_1.value, "no_guardrail": ms_noguard_1.value},
        "sort_16t_ms": {"with_guardrail": ms_guard_16.value, "no_guardrail": ms_noguard_16.value}
    }
    print(f"  UUID_36B_1M: avg_bpt={u_bpt.value:.3f}, triggered={bool(fb_g.value)} | "
          f"1t: {ms_guard_1.value:.1f} vs {ms_noguard_1.value:.1f}ms | 16t: {ms_guard_16.value:.1f} vs {ms_noguard_16.value:.1f}ms")
finally:
    lib.lex_handle_destroy(h)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print("E003_ALL_DONE")
