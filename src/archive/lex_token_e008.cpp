// lex_token_e008.cpp — Standalone L3+ Extension Engine:
//   1. MultiRgCol (G independent Row-Groups D_0 != ... != D_{G-1}):
//      - 16-core lock-free parallel build
//      - Compressed Token-Domain Zone-Map pruning + RangeGate
//      - 16-core parallel G-Way Cross-Dictionary Tournament Merge Sort
//   2. Cold Cross-Dictionary Prefix / Interval Inequality Join (Fact [D_F] x Rules [D_R != D_F]):
//      - FirstTokenRuleIntervalDir over CrossDictBridge(D_F, D_R)
//      - Zero sorting of Fact, zero decompression of rows
//   3. End-to-End Hybrid SQL Predicate/Materialization Exports (filter + selective decode)
//   4. Comprehensive --self-test with non-canonical tokenizations & strict negative controls
//
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra lex_token_e008.cpp -o lex_token_e008
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra lex_token_e008.cpp -o liblextoken_e008.so
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#endif

namespace lex8 {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline int raw_cmp(const uint8_t* a, uint32_t la, const uint8_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    if (m > 0) {
        int c = std::memcmp(a, b, m);
        if (c != 0) return c < 0 ? -1 : 1;
    }
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

inline uint64_t load_be64_pad(const uint8_t* p, uint32_t len, uint32_t off) {
    if (off >= len) return 0ULL;
    uint32_t rem = len - off;
    uint64_t v = 0;
    if (rem >= 8) std::memcpy(&v, p + off, 8);
    else { uint8_t buf[8]{}; std::memcpy(buf, p + off, rem); std::memcpy(&v, buf, 8); }
    return __builtin_bswap64(v);
}

inline uint32_t load_be32_pad(const uint8_t* p, uint32_t len, uint32_t off) {
    if (off >= len) return 0U;
    uint32_t rem = len - off;
    uint32_t v = 0;
    if (rem >= 4) std::memcpy(&v, p + off, 4);
    else { uint8_t buf[4]{}; std::memcpy(buf, p + off, rem); std::memcpy(&v, buf, 4); }
    return __builtin_bswap32(v);
}

struct Corpus {
    uint32_t N = 0;
    std::vector<uint64_t> offs;
    std::vector<uint8_t> data;

    std::string_view view(uint32_t i) const {
        return std::string_view(reinterpret_cast<const char*>(data.data() + offs[i]),
                                static_cast<size_t>(offs[i + 1] - offs[i]));
    }
    const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    uint32_t len(uint32_t i) const { return static_cast<uint32_t>(offs[i + 1] - offs[i]); }
    double size_mb() const {
        return (offs.size() * 4.0 + data.size()) / (1024.0 * 1024.0);
    }
    Corpus slice_copy(uint32_t s, uint32_t e) const {
        Corpus out;
        out.N = e - s;
        out.offs.resize(static_cast<size_t>(out.N) + 1);
        uint64_t base = offs[s], endb = offs[e];
        for (uint32_t i = 0; i <= out.N; ++i) out.offs[i] = offs[s + i] - base;
        if (endb > base) out.data.assign(data.begin() + base, data.begin() + endb);
        return out;
    }
};

template <typename SliceSortFn, typename CmpRidsFn>
std::vector<uint32_t> parallel_sample_sort_rids(const uint32_t* rids, uint32_t n, int n_threads,
                                                SliceSortFn&& slice_sort_fn, CmpRidsFn&& cmp_rids) {
    int nt = std::max(1, n_threads);
    if (nt == 1 || n < 8192) return slice_sort_fn(rids, n);
    uint32_t sn = std::min<uint32_t>(n, static_cast<uint32_t>(64 * nt));
    std::vector<uint32_t> samp(sn);
    for (uint32_t i = 0; i < sn; ++i) {
        uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(i) * n) / sn);
        samp[i] = rids ? rids[idx] : idx;
    }
    auto sorted_samp = slice_sort_fn(samp.data(), sn);
    std::vector<uint32_t> piv_ids(nt - 1);
    for (int b = 1; b < nt; ++b) piv_ids[b - 1] = sorted_samp[(static_cast<size_t>(b) * sn) / nt];

    std::vector<std::vector<std::vector<uint32_t>>> tb(nt, std::vector<std::vector<uint32_t>>(nt));
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * n) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * n) / nt);
        ts.emplace_back([&, t, s, e]() {
            for (int b = 0; b < nt; ++b) tb[t][b].reserve((e - s) / nt + 32);
            for (uint32_t pos = s; pos < e; ++pos) {
                uint32_t row = rids ? rids[pos] : pos;
                int lo = 0, hi = nt - 1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1;
                    int c = cmp_rids(row, piv_ids[m]);
                    if ((c != 0) ? (c < 0) : (row < piv_ids[m])) hi = m;
                    else lo = m + 1;
                }
                tb[t][lo].push_back(row);
            }
        });
    }
    for (auto& th : ts) th.join();

    std::vector<uint32_t> boff(nt + 1, 0);
    for (int b = 0; b < nt; ++b) {
        uint32_t cnt = 0;
        for (int t = 0; t < nt; ++t) cnt += static_cast<uint32_t>(tb[t][b].size());
        boff[b + 1] = boff[b] + cnt;
    }
    std::vector<uint32_t> out(n);
    ts.clear();
    for (int b = 0; b < nt; ++b) {
        ts.emplace_back([&, b]() {
            uint32_t bsz = boff[b + 1] - boff[b];
            if (bsz == 0) return;
            std::vector<uint32_t> bucket;
            bucket.reserve(bsz);
            for (int t = 0; t < nt; ++t) bucket.insert(bucket.end(), tb[t][b].begin(), tb[t][b].end());
            auto sorted = slice_sort_fn(bucket.data(), bsz);
            std::memcpy(out.data() + boff[b], sorted.data(), static_cast<size_t>(bsz) * 4);
        });
    }
    for (auto& th : ts) th.join();
    return out;
}

struct DuckKey { uint64_t k0; uint32_t k1; uint32_t row_id; };

std::vector<uint32_t> sort_duck12b_slice(const Corpus& c, const uint32_t* rids, uint32_t n) {
    std::vector<DuckKey> keys(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i;
        keys[i] = {load_be64_pad(c.ptr(rid), c.len(rid), 0), load_be32_pad(c.ptr(rid), c.len(rid), 8), rid};
    }
    std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
        if (a.k0 != b.k0) return a.k0 < b.k0;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        uint32_t la = c.len(a.row_id), lb = c.len(b.row_id);
        if (la <= 12 && lb <= 12) return (la != lb) ? (la < lb) : (a.row_id < b.row_id);
        int cmp = raw_cmp(c.ptr(a.row_id), la, c.ptr(b.row_id), lb);
        return (cmp != 0) ? (cmp < 0) : (a.row_id < b.row_id);
    });
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = keys[i].row_id;
    return perm;
}

std::vector<uint32_t> parallel_sort_duck12b_subset(const Corpus& c, const uint32_t* rids, uint32_t n, int n_threads) {
    return parallel_sample_sort_rids(
        rids, n, n_threads,
        [&](const uint32_t* sub, uint32_t sn) { return sort_duck12b_slice(c, sub, sn); },
        [&](uint32_t a, uint32_t b) { return raw_cmp(c.ptr(a), c.len(a), c.ptr(b), c.len(b)); });
}

inline std::pair<bool, std::string> next_prefix_str(std::string_view p) {
    std::string s(p);
    while (!s.empty() && static_cast<uint8_t>(s.back()) == 0xFF) s.pop_back();
    if (s.empty()) return {false, ""};
    s.back() = static_cast<char>(static_cast<uint8_t>(s.back()) + 1);
    return {true, std::move(s)};
}

// ============================================================================
// 1. Core LexDict, RangeGate, Single-Column Build & Operations
// ============================================================================
struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 255;
    uint32_t V = 0;
    uint32_t max_len = 1;
    std::vector<std::string> toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint32_t> subtree_end;
    uint16_t byte_rank[256]{};
    uint32_t b_lo[257]{};

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        toks = std::move(raw_unique_sorted);
        V = static_cast<uint32_t>(toks.size());
        if (V == 0 || V > 65535) throw std::runtime_error("LexDict V must be in 1..65535");
        tok_len.resize(V);
        arena_offs.resize(static_cast<size_t>(V) + 1, 0);
        subtree_end.resize(V);
        max_len = 1;
        size_t total_b = 0;
        for (uint32_t i = 0; i < V; ++i) {
            if (toks[i].empty() || toks[i].size() > MAX_TOK_LEN)
                throw std::runtime_error("Invalid dict token length");
            uint8_t l = static_cast<uint8_t>(toks[i].size());
            tok_len[i] = l;
            if (l > max_len) max_len = l;
            arena_offs[i] = static_cast<uint32_t>(total_b);
            total_b += l;
        }
        arena_offs[V] = static_cast<uint32_t>(total_b);
        arena.resize(total_b);
        std::fill(std::begin(byte_rank), std::end(byte_rank), static_cast<uint16_t>(0xFFFF));
        for (uint32_t i = 0; i < V; ++i) {
            std::memcpy(arena.data() + arena_offs[i], toks[i].data(), tok_len[i]);
            if (tok_len[i] == 1) byte_rank[static_cast<uint8_t>(toks[i][0])] = static_cast<uint16_t>(i);
        }
        std::vector<uint32_t> stk;
        stk.reserve(64);
        for (uint32_t i = 0; i < V; ++i) {
            while (!stk.empty()) {
                uint32_t top = stk.back();
                if (toks[i].size() > toks[top].size() && std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0)
                    break;
                subtree_end[top] = i - 1;
                stk.pop_back();
            }
            stk.push_back(i);
        }
        while (!stk.empty()) { subtree_end[stk.back()] = V - 1; stk.pop_back(); }
        std::fill(std::begin(b_lo), std::end(b_lo), V);
        for (uint32_t i = 0; i < V; ++i) {
            uint8_t c0 = static_cast<uint8_t>(toks[i][0]);
            if (b_lo[c0] == V) b_lo[c0] = i;
        }
        for (int b = 255; b >= 0; --b) if (b_lo[b] == V) b_lo[b] = b_lo[b + 1];
    }

    inline const uint8_t* ptr(uint16_t id) const { return arena.data() + arena_offs[id]; }
};

struct BoundSpec {
    struct Step { uint16_t lo_b, r_ge, r_gt, r_eq; };
    std::string pat;
    uint32_t pref_stride = 2;
    std::vector<Step> steps;
    std::vector<uint16_t> pref_flat;
    inline const uint16_t* pref_row(uint32_t d) const { return pref_flat.data() + static_cast<size_t>(d) * pref_stride; }
};

BoundSpec compile_bound(const LexDict& d, const uint8_t* p, uint32_t plen) {
    BoundSpec bs;
    bs.pat.assign(reinterpret_cast<const char*>(p), plen);
    bs.pref_stride = d.max_len + 1;
    bs.steps.resize(plen);
    bs.pref_flat.assign(static_cast<size_t>(plen) * bs.pref_stride, static_cast<uint16_t>(0xFFFF));
    auto sv_lt = [](const std::string& a, std::string_view b) { return std::string_view(a) < b; };
    auto sv_lt2 = [](std::string_view a, const std::string& b) { return a < std::string_view(b); };
    for (uint32_t off = 0; off < plen; ++off) {
        BoundSpec::Step& st = bs.steps[off];
        std::string_view suf(reinterpret_cast<const char*>(p + off), plen - off);
        st.lo_b = static_cast<uint16_t>(d.b_lo[p[off]]);
        auto it_ge = std::lower_bound(d.toks.begin(), d.toks.end(), suf, sv_lt);
        st.r_ge = static_cast<uint16_t>(it_ge - d.toks.begin());
        auto it_gt = std::upper_bound(it_ge, d.toks.end(), suf, sv_lt2);
        st.r_gt = static_cast<uint16_t>(it_gt - d.toks.begin());
        st.r_eq = (st.r_ge < st.r_gt) ? st.r_ge : static_cast<uint16_t>(0xFFFF);
        uint16_t* prow = bs.pref_flat.data() + static_cast<size_t>(off) * bs.pref_stride;
        uint32_t max_l = std::min<uint32_t>(d.max_len, static_cast<uint32_t>(suf.size()) - 1);
        auto b_start = d.toks.begin() + d.b_lo[p[off]];
        auto b_end = d.toks.begin() + d.b_lo[p[off] + 1];
        for (uint32_t L = 1; L <= max_l; ++L) {
            std::string_view sub(suf.data(), L);
            auto it = std::lower_bound(b_start, b_end, sub, sv_lt);
            if (it != b_end && *it == sub) prow[L] = static_cast<uint16_t>(it - d.toks.begin());
        }
    }
    return bs;
}

struct RangeGate {
    BoundSpec bsL, bsU;
    bool inc_lo = true;
    bool inc_hi = true;
    uint8_t empty_pass = 0;
    bool always_empty = false;
    std::vector<uint8_t> lut0;
};

RangeGate compile_range_gate(const LexDict& d, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                           const uint8_t* hi, uint32_t hi_l, bool inc_hi) {
    RangeGate rg;
    rg.inc_lo = inc_lo;
    rg.inc_hi = inc_hi;
    int lu = raw_cmp(lo, lo_l, hi, hi_l);
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) {
        rg.empty_pass = 0;
        rg.always_empty = true;
        rg.lut0.assign(d.V, 0);
        return rg;
    }
    bool emp_ge_lo = (lo_l == 0) ? inc_lo : false;
    bool emp_le_hi = (hi_l > 0) ? true : inc_hi;
    rg.empty_pass = (emp_ge_lo && emp_le_hi) ? 1 : 0;
    rg.bsL = compile_bound(d, lo, lo_l);
    rg.bsU = compile_bound(d, hi, hi_l);
    rg.lut0.assign(d.V, 0);

    auto sv_lt = [](const std::string& a, std::string_view b) { return std::string_view(a) < b; };
    auto sv_lt2 = [](std::string_view a, const std::string& b) { return a < std::string_view(b); };
    std::string_view svL(reinterpret_cast<const char*>(lo), lo_l);
    std::string_view svU(reinterpret_cast<const char*>(hi), hi_l);

    uint32_t r_ge_L = static_cast<uint32_t>(std::lower_bound(d.toks.begin(), d.toks.end(), svL, sv_lt) - d.toks.begin());
    uint32_t r_gt_L = static_cast<uint32_t>(std::upper_bound(d.toks.begin() + r_ge_L, d.toks.end(), svL, sv_lt2) - d.toks.begin());
    uint32_t r_ge_U = static_cast<uint32_t>(std::lower_bound(d.toks.begin(), d.toks.end(), svU, sv_lt) - d.toks.begin());
    uint32_t r_gt_U = static_cast<uint32_t>(std::upper_bound(d.toks.begin() + r_ge_U, d.toks.end(), svU, sv_lt2) - d.toks.begin());

    uint32_t acc_lo = inc_lo ? r_ge_L : r_gt_L;
    if (acc_lo < r_ge_U) std::memset(rg.lut0.data() + acc_lo, 1, r_ge_U - acc_lo);
    if (!inc_lo) for (uint32_t t = r_ge_L; t < r_gt_L; ++t) rg.lut0[t] = 2;
    if (inc_hi) for (uint32_t t = r_ge_U; t < r_gt_U; ++t) rg.lut0[t] = 2;
    if (lo_l > 1) {
        uint32_t max_l = std::min<uint32_t>(d.max_len, lo_l - 1);
        const uint16_t* prow = rg.bsL.pref_row(0);
        for (uint32_t L = 1; L <= max_l; ++L) if (prow[L] != 0xFFFF) rg.lut0[prow[L]] = 2;
    }
    if (hi_l > 1) {
        uint32_t max_l = std::min<uint32_t>(d.max_len, hi_l - 1);
        const uint16_t* prow = rg.bsU.pref_row(0);
        for (uint32_t L = 1; L <= max_l; ++L) if (prow[L] != 0xFFFF) rg.lut0[prow[L]] = 2;
    }
    return rg;
}

struct TokEncoderTrie {
    struct Node { int32_t child[256]; int32_t tok_id = -1; Node() { std::fill(std::begin(child), std::end(child), -1); } };
    std::vector<Node> nodes;
    void build(const LexDict& d) {
        nodes.clear();
        nodes.emplace_back();
        for (uint32_t tid = 0; tid < d.V; ++tid) {
            int32_t cur = 0;
            const uint8_t* ptr = d.ptr(static_cast<uint16_t>(tid));
            uint8_t l = d.tok_len[tid];
            for (uint8_t k = 0; k < l; ++k) {
                int32_t nxt = nodes[cur].child[ptr[k]];
                if (nxt < 0) { nxt = static_cast<int32_t>(nodes.size()); nodes[cur].child[ptr[k]] = nxt; nodes.emplace_back(); }
                cur = nxt;
            }
            nodes[cur].tok_id = static_cast<int32_t>(tid);
        }
    }
    inline void encode(const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t i = 0;
        while (i < len) {
            int32_t cur = 0, best_id = -1;
            uint32_t best_l = 0, j = i;
            while (j < len) {
                int32_t nxt = nodes[cur].child[p[j]];
                if (nxt < 0) break;
                cur = nxt; ++j;
                if (nodes[cur].tok_id >= 0) { best_id = nodes[cur].tok_id; best_l = j - i; }
            }
            if (best_id < 0 || best_l == 0) throw std::runtime_error("Encoder incomplete");
            out.push_back(static_cast<uint16_t>(best_id));
            i += best_l;
        }
    }
};

struct LexTokCol {
    LexDict dict;
    uint32_t N = 0;
    uint64_t raw_bytes = 0;
    double raw_comp_ratio = 1.0;
    bool bypassed = false;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
    Corpus raw_fallback;

    double compressed_mb() const {
        return (offs.size() * 4.0 + toks.size() * 2.0 + dict.arena.size() + dict.arena_offs.size() * 4.0) /
               (1024.0 * 1024.0);
    }
    double active_mb() const {
        return bypassed ? raw_fallback.size_mb() : compressed_mb();
    }
    std::string decode_row(uint32_t row) const {
        if (bypassed) return std::string(raw_fallback.view(row));
        std::string s;
        for (uint32_t k = offs[row]; k < offs[row + 1]; ++k) {
            uint16_t t = toks[k];
            s.append(reinterpret_cast<const char*>(dict.ptr(t)), dict.tok_len[t]);
        }
        return s;
    }
};

std::vector<std::string> train_tok_vocab(const Corpus& c, uint32_t max_vocab = 65535) {
    uint32_t samp_n = std::min<uint32_t>({c.N, 50000U, std::max<uint32_t>(4096U, c.N / 12U)});
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, samp_n));
    struct SStr { std::vector<uint32_t> ids; };
    std::vector<std::string> vocab;
    vocab.reserve(max_vocab);
    for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
    std::vector<SStr> sents;
    sents.reserve(samp_n);
    for (uint32_t i = 0; i < c.N && sents.size() < samp_n; i += stride) {
        const uint8_t* p = c.ptr(i);
        uint32_t l = std::min<uint32_t>(c.len(i), 256);
        SStr s; s.ids.resize(l);
        for (uint32_t j = 0; j < l; ++j) s.ids[j] = p[j];
        sents.push_back(std::move(s));
    }
    for (int round = 0; round < 24 && vocab.size() < max_vocab; ++round) {
        std::unordered_map<uint64_t, uint32_t> pair_cnt;
        pair_cnt.reserve(1 << 16);
        for (const auto& s : sents) {
            for (size_t j = 0; j + 1 < s.ids.size(); ++j)
                ++pair_cnt[(static_cast<uint64_t>(s.ids[j]) << 32) | s.ids[j + 1]];
        }
        std::vector<std::pair<uint32_t, uint64_t>> top;
        top.reserve(pair_cnt.size());
        for (const auto& kv : pair_cnt) {
            if (kv.second >= 4) {
                uint32_t a = static_cast<uint32_t>(kv.first >> 32), b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL);
                if (vocab[a].size() + vocab[b].size() <= 64) top.emplace_back(kv.second, kv.first);
            }
        }
        if (top.empty()) break;
        size_t take = std::min<size_t>({top.size(), 4096, max_vocab - vocab.size()});
        std::nth_element(top.begin(), top.begin() + take, top.end(),
                         [](const auto& x, const auto& y) { return x.first > y.first; });
        std::unordered_map<uint64_t, uint32_t> merge_map;
        merge_map.reserve(take * 2);
        for (size_t k = 0; k < take; ++k) {
            uint64_t key = top[k].second;
            uint32_t a = static_cast<uint32_t>(key >> 32), b = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
            uint32_t nid = static_cast<uint32_t>(vocab.size());
            vocab.push_back(vocab[a] + vocab[b]);
            merge_map[key] = nid;
        }
        for (auto& s : sents) {
            if (s.ids.size() < 2) continue;
            std::vector<uint32_t> nxt;
            nxt.reserve(s.ids.size());
            for (size_t j = 0; j < s.ids.size();) {
                if (j + 1 < s.ids.size()) {
                    auto it = merge_map.find((static_cast<uint64_t>(s.ids[j]) << 32) | s.ids[j + 1]);
                    if (it != merge_map.end()) { nxt.push_back(it->second); j += 2; continue; }
                }
                nxt.push_back(s.ids[j++]);
            }
            s.ids.swap(nxt);
        }
    }
    return vocab;
}

void encode_corpus_into_col(const Corpus& c, LexTokCol& col, int n_threads) {
    TokEncoderTrie trie;
    trie.build(col.dict);
    col.offs.resize(static_cast<size_t>(c.N) + 1);
    int nt = std::max(1, n_threads);
    if (nt == 1 || c.N < 4096) {
        col.toks.reserve(c.data.size() / 2 + 256);
        for (uint32_t i = 0; i < c.N; ++i) {
            col.offs[i] = static_cast<uint32_t>(col.toks.size());
            trie.encode(c.ptr(i), c.len(i), col.toks);
        }
        col.offs[c.N] = static_cast<uint32_t>(col.toks.size());
        return;
    }
    std::vector<std::vector<uint16_t>> local_toks(nt);
    std::vector<std::vector<uint32_t>> local_offs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s;
            local_offs[t].resize(static_cast<size_t>(rn) + 1);
            local_toks[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
            for (uint32_t i = 0; i < rn; ++i) {
                local_offs[t][i] = static_cast<uint32_t>(local_toks[t].size());
                trie.encode(c.ptr(s + i), c.len(s + i), local_toks[t]);
            }
            local_offs[t][rn] = static_cast<uint32_t>(local_toks[t].size());
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> base_tok_off(nt + 1, 0);
    for (int t = 0; t < nt; ++t) base_tok_off[t + 1] = base_tok_off[t] + local_toks[t].size();
    col.toks.resize(base_tok_off[nt]);
    ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t bo = static_cast<uint32_t>(base_tok_off[t]);
            for (uint32_t i = 0; i < e - s; ++i) col.offs[s + i] = bo + local_offs[t][i];
            if (!local_toks[t].empty()) std::memcpy(col.toks.data() + bo, local_toks[t].data(), local_toks[t].size() * 2);
        });
    }
    for (auto& th : ts) th.join();
    col.offs[c.N] = static_cast<uint32_t>(base_tok_off[nt]);
}

LexTokCol build_col_with_threshold(const Corpus& c, uint32_t max_vocab, int n_threads, double guardrail_thresh,
                                   double* out_train_ms = nullptr, double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab(c, max_vocab);
    auto t1 = Clock::now();
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > max_vocab) vocab.resize(max_vocab);

    LexTokCol col;
    col.N = c.N;
    col.raw_bytes = c.offs[c.N];
    col.dict.finalize_sorted(std::move(vocab));
    auto t2 = Clock::now();

    encode_corpus_into_col(c, col, n_threads);
    auto t3 = Clock::now();

    if (out_train_ms) *out_train_ms = ms_since(t0, t1);
    if (out_renum_ms) *out_renum_ms = ms_since(t1, t2);
    if (out_enc_ms) *out_enc_ms = ms_since(t2, t3);

    double raw_total_bytes = static_cast<double>(c.offs.size() * 4ULL + c.data.size());
    double comp_bytes = col.compressed_mb() * 1024.0 * 1024.0;
    col.raw_comp_ratio = raw_total_bytes / std::max(1.0, comp_bytes);

    if (guardrail_thresh > 0.0 && col.raw_comp_ratio < guardrail_thresh) {
        col.bypassed = true;
        col.raw_fallback = c;
        std::vector<uint32_t>().swap(col.offs);
        std::vector<uint16_t>().swap(col.toks);
        col.dict = LexDict{};
    }
    return col;
}

inline int lex_dict_cmp_tok_streams(const LexDict& dict, const uint16_t* a, uint32_t la,
                                    const uint16_t* b, uint32_t lb, uint32_t start_tok_lcp, uint32_t* out_tok_lcp) {
    uint32_t ia = start_tok_lcp, ib = start_tok_lcp;
    while (ia < la && ib < lb && a[ia] == b[ib]) { ++ia; ++ib; }
    if (out_tok_lcp) *out_tok_lcp = ia;
    if (ia == la && ib == lb) return 0;
    if (ia == la) return -1;
    if (ib == lb) return 1;
    uint16_t ta = a[ia], tb = b[ib];
    if (ta < tb) { if (tb > dict.subtree_end[ta]) return -1; }
    else { if (ta > dict.subtree_end[tb]) return 1; }
    uint32_t oa = 0, ob = 0;
    if (ta < tb) { ob = dict.tok_len[ta]; ++ia; if (ia == la) return -1; }
    else { oa = dict.tok_len[tb]; ++ib; if (ib == lb) return 1; }
    while (true) {
        if (oa == 0 && ob == 0) {
            while (ia < la && ib < lb && a[ia] == b[ib]) { ++ia; ++ib; }
            if (ia == la && ib == lb) return 0;
            if (ia == la) return -1;
            if (ib == lb) return 1;
            uint16_t x = a[ia], y = b[ib];
            if (x < y) { if (y > dict.subtree_end[x]) return -1; ob = dict.tok_len[x]; ++ia; if (ia == la) return -1; }
            else { if (x > dict.subtree_end[y]) return 1; oa = dict.tok_len[y]; ++ib; if (ib == lb) return 1; }
            continue;
        }
        if (ia == la && ib == lb) return 0;
        if (ia == la) return -1;
        if (ib == lb) return 1;
        uint16_t xa = a[ia], yb = b[ib];
        uint32_t rla = dict.tok_len[xa] - oa, rlb = dict.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(dict.ptr(xa) + oa, dict.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == dict.tok_len[xa]) { ++ia; oa = 0; }
        if (ob == dict.tok_len[yb]) { ++ib; ob = 0; }
        if (ia == la && ib == lb) return 0;
        if (ia == la) return -1;
        if (ib == lb) return 1;
    }
}

inline int cmp_any_rows(const LexTokCol& col, uint32_t a, uint32_t b) {
    if (col.bypassed) return raw_cmp(col.raw_fallback.ptr(a), col.raw_fallback.len(a),
                                     col.raw_fallback.ptr(b), col.raw_fallback.len(b));
    return lex_dict_cmp_tok_streams(col.dict, col.toks.data() + col.offs[a], col.offs[a + 1] - col.offs[a],
                                    col.toks.data() + col.offs[b], col.offs[b + 1] - col.offs[b], 0, nullptr);
}

inline int cmp_tok_bound(const LexTokCol& col, uint32_t idx, uint32_t end_idx, const BoundSpec& bs) {
    uint32_t d = 0, plen = static_cast<uint32_t>(bs.pat.size());
    while (true) {
        if (idx == end_idx) return (d == plen) ? 0 : -1;
        if (d == plen) return 1;
        const BoundSpec::Step& st = bs.steps[d];
        uint16_t t = col.toks[idx];
        if (t < st.lo_b) return -1;
        if (t >= st.r_gt) return 1;
        if (t == st.r_eq) return (idx + 1 == end_idx) ? 0 : 1;
        uint8_t L = col.dict.tok_len[t];
        if (L < plen - d && bs.pref_row(d)[L] == t) { ++idx; d += L; continue; }
        return -1;
    }
}

inline int cmp_raw_vs_lex_stream(const uint8_t* raw_p, uint32_t raw_l,
                                 const LexDict& dict, const uint16_t* toks, uint32_t n_toks) {
    uint32_t rp = 0, ti = 0;
    while (rp < raw_l && ti < n_toks) {
        uint16_t t = toks[ti];
        uint8_t tl = dict.tok_len[t];
        const uint8_t* tp = dict.ptr(t);
        uint32_t rem = raw_l - rp;
        uint32_t m = rem < tl ? rem : tl;
        int r = std::memcmp(raw_p + rp, tp, m);
        if (r != 0) return r < 0 ? -1 : 1;
        rp += m;
        if (m == tl) ++ti;
        else return -1;  // raw ended inside non-empty token t
    }
    if (rp == raw_l && ti == n_toks) return 0;
    return (rp == raw_l) ? -1 : 1;
}

inline uint8_t straddle_pass(const LexTokCol& col, uint32_t st, uint32_t en, const RangeGate& rg) {
    int lc = cmp_tok_bound(col, st, en, rg.bsL);
    if (!(rg.inc_lo ? (lc >= 0) : (lc > 0))) return 0;
    int uc = cmp_tok_bound(col, st, en, rg.bsU);
    return (rg.inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0;
}

uint64_t parallel_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                              const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    RangeGate rg;
    if (!col.bypassed) rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!col.bypassed && rg.always_empty) return 0;

    auto eval_slice = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
                }
            }
        } else {
            const uint8_t* __restrict__ lut = rg.lut0.data();
            const uint16_t* __restrict__ toks = col.toks.data();
            const uint32_t* __restrict__ offs = col.offs.data();
            const uint8_t emp = rg.empty_pass;
            uint32_t st = offs[s];
            for (uint32_t i = s; i < e; ++i) {
                uint32_t en = offs[i + 1];
                uint8_t code = (st < en) ? lut[toks[st]] : emp;
                if (UNLIKELY(code == 2)) code = straddle_pass(col, st, en, rg);
                c += code;
                st = en;
            }
        }
        return c;
    };
    if (nt == 1 || col.N < 8192) return eval_slice(0, col.N);
    std::vector<uint64_t> counts(nt, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { counts[t] = eval_slice(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : counts) tot += v;
    return tot;
}

std::vector<uint32_t> parallel_range_filter_rids(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    RangeGate rg;
    if (!col.bypassed) rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!col.bypassed && rg.always_empty) return {};
    std::vector<std::vector<uint32_t>> locals(nt);
    auto run_slice = [&](int t, uint32_t s, uint32_t e) {
        locals[t].reserve((e - s) / 16 + 32);
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) locals[t].push_back(i);
                }
            }
            return;
        }
        const uint8_t* __restrict__ lut = rg.lut0.data();
        const uint16_t* __restrict__ toks = col.toks.data();
        const uint32_t* __restrict__ offs = col.offs.data();
        const uint8_t emp = rg.empty_pass;
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            uint8_t code = (st < en) ? lut[toks[st]] : emp;
            if (UNLIKELY(code == 2)) code = straddle_pass(col, st, en, rg);
            if (code) locals[t].push_back(i);
            st = en;
        }
    };
    if (nt == 1 || col.N < 8192) run_slice(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(run_slice, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    size_t tot = 0; for (const auto& v : locals) tot += v.size();
    std::vector<uint32_t> out; out.reserve(tot);
    for (const auto& v : locals) out.insert(out.end(), v.begin(), v.end());
    return out;
}

std::pair<uint32_t, uint32_t> parallel_minmax_nonempty(const LexTokCol& col, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                if (col.raw_fallback.len(i) == 0) continue;
                if (mn == UINT32_MAX) { mn = mx = i; continue; }
                int r1 = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), col.raw_fallback.ptr(mn), col.raw_fallback.len(mn));
                if (r1 < 0 || (r1 == 0 && i < mn)) mn = i;
                int r2 = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), col.raw_fallback.ptr(mx), col.raw_fallback.len(mx));
                if (r2 > 0 || (r2 == 0 && i < mx)) mx = i;
            }
            return std::make_pair(mn, mx);
        }
        uint32_t mn_off = 0, mx_off = 0, mn_len = 0, mx_len = 0;
        uint16_t mn_t0 = 0, mn_sub = 0, mx_t0 = 0, mx_lo_b0 = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = col.offs[i], en = col.offs[i + 1], l = en - st;
            if (l == 0) continue;
            uint16_t t0 = col.toks[st];
            if (mn == UINT32_MAX) {
                mn = mx = i; mn_off = mx_off = st; mn_len = mx_len = l;
                mn_t0 = mx_t0 = t0;
                mn_sub = static_cast<uint16_t>(col.dict.subtree_end[t0]);
                mx_lo_b0 = col.dict.byte_rank[col.dict.ptr(t0)[0]];
                if (mx_lo_b0 == 0xFFFF) mx_lo_b0 = static_cast<uint16_t>(col.dict.b_lo[col.dict.ptr(t0)[0]]);
                continue;
            }
            if (t0 <= mn_sub) {
                int r = (t0 < mn_t0 && mn_t0 > col.dict.subtree_end[t0]) ? -1
                      : lex_dict_cmp_tok_streams(col.dict, col.toks.data() + st, l, col.toks.data() + mn_off, mn_len, 0, nullptr);
                if (r < 0 || (r == 0 && i < mn)) {
                    mn = i; mn_off = st; mn_len = l; mn_t0 = t0; mn_sub = static_cast<uint16_t>(col.dict.subtree_end[t0]);
                }
            }
            if (t0 >= mx_lo_b0) {
                int r = (t0 < mx_t0 && mx_t0 > col.dict.subtree_end[t0]) ? -1
                      : ((mx_t0 < t0 && t0 > col.dict.subtree_end[mx_t0]) ? 1
                         : lex_dict_cmp_tok_streams(col.dict, col.toks.data() + st, l, col.toks.data() + mx_off, mx_len, 0, nullptr));
                if (r > 0 || (r == 0 && i < mx)) {
                    mx = i; mx_off = st; mx_len = l; mx_t0 = t0;
                    mx_lo_b0 = col.dict.byte_rank[col.dict.ptr(t0)[0]];
                    if (mx_lo_b0 == 0xFFFF) mx_lo_b0 = static_cast<uint16_t>(col.dict.b_lo[col.dict.ptr(t0)[0]]);
                }
            }
        }
        return std::make_pair(mn, mx);
    };
    if (nt == 1 || col.N < 8192) return slice_mm(0, col.N);
    std::vector<std::pair<uint32_t, uint32_t>> locals(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { locals[t] = slice_mm(s, e); });
    }
    for (auto& th : ts) th.join();
    uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
    for (auto [lmn, lmx] : locals) {
        if (lmn != UINT32_MAX && (mn == UINT32_MAX || cmp_any_rows(col, lmn, mn) < 0 || (cmp_any_rows(col, lmn, mn) == 0 && lmn < mn))) mn = lmn;
        if (lmx != UINT32_MAX && (mx == UINT32_MAX || cmp_any_rows(col, lmx, mx) > 0 || (cmp_any_rows(col, lmx, mx) == 0 && lmx < mx))) mx = lmx;
    }
    return {mn, mx};
}

template <bool Desc>
std::vector<uint32_t> topk_slice(const LexTokCol& col, const uint32_t* idx_subset, uint32_t lo, uint32_t hi, uint32_t K) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = cmp_any_rows(col, a, b);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap; heap.reserve(K);
    if (col.bypassed) {
        for (uint32_t pos = lo; pos < hi; ++pos) {
            uint32_t row = idx_subset ? idx_subset[pos] : pos;
            if (heap.size() < K) { heap.push_back(row); std::push_heap(heap.begin(), heap.end(), better); }
            else if (better(row, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better); heap.back() = row; std::push_heap(heap.begin(), heap.end(), better);
            }
        }
        std::sort(heap.begin(), heap.end(), better);
        return heap;
    }
    uint32_t thr_id = 0, thr_off = 0, thr_len = 0;
    uint16_t thr_t0 = 0, thr_sub_end0 = 0, thr_lo_b0 = 0;
    auto refresh_gate = [&]() {
        thr_id = heap.front(); thr_off = col.offs[thr_id]; thr_len = col.offs[thr_id + 1] - thr_off;
        if (thr_len > 0) {
            thr_t0 = col.toks[thr_off]; thr_sub_end0 = static_cast<uint16_t>(col.dict.subtree_end[thr_t0]);
            uint8_t c0 = col.dict.ptr(thr_t0)[0];
            thr_lo_b0 = col.dict.byte_rank[c0];
            if (thr_lo_b0 == 0xFFFF) thr_lo_b0 = static_cast<uint16_t>(col.dict.b_lo[c0]);
        } else { thr_t0 = 0; thr_sub_end0 = 0; thr_lo_b0 = 0; }
    };
    for (uint32_t pos = lo; pos < hi; ++pos) {
        uint32_t row = idx_subset ? idx_subset[pos] : pos;
        if (heap.size() < K) {
            heap.push_back(row); std::push_heap(heap.begin(), heap.end(), better);
            if (heap.size() == K) refresh_gate();
            continue;
        }
        uint32_t st = col.offs[row], en = col.offs[row + 1], rlen = en - st;
        if (thr_len > 0 && rlen > 0) {
            uint16_t t0 = col.toks[st];
            if constexpr (!Desc) {
                if (t0 > thr_sub_end0) continue;
                if (t0 < thr_t0 && thr_t0 > col.dict.subtree_end[t0]) goto accept_row;
            } else {
                if (t0 < thr_lo_b0) continue;
                if (t0 < thr_t0 && thr_t0 > col.dict.subtree_end[t0]) continue;
                if (t0 > thr_sub_end0) goto accept_row;
            }
        }
        {
            int r = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + st, rlen, col.toks.data() + thr_off, thr_len, 0, nullptr);
            bool take = Desc ? (r > 0 || (r == 0 && row < thr_id)) : (r < 0 || (r == 0 && row < thr_id));
            if (!take) continue;
        }
    accept_row:
        std::pop_heap(heap.begin(), heap.end(), better); heap.back() = row; std::push_heap(heap.begin(), heap.end(), better); refresh_gate();
    }
    std::sort(heap.begin(), heap.end(), better);
    return heap;
}

struct TokSortEntry { uint64_t head; uint32_t off; uint32_t row_id; uint32_t len; };

inline uint64_t pack_head(const uint16_t* toks, uint32_t st, uint32_t rlen, uint32_t d) {
    uint16_t h[4];
    for (int k = 0; k < 4; ++k) h[k] = (d + k < rlen) ? toks[st + d + k] : static_cast<uint16_t>(0xFFFF);
    uint64_t res; std::memcpy(&res, h, 8); return res;
}

void lex_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi, uint32_t known_d, uint32_t head_base, const LexTokCol& col) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i]; const uint16_t* cp = col.toks.data() + cur.off; uint32_t j = i;
                while (j > lo) {
                    const TokSortEntry& prev = arr[j - 1];
                    int cmp = lex_dict_cmp_tok_streams(col.dict, cp, cur.len, col.toks.data() + prev.off, prev.len, known_d, nullptr);
                    if (cmp > 0 || (cmp == 0 && cur.row_id > prev.row_id)) break;
                    arr[j] = prev; --j;
                }
                arr[j] = cur;
            }
            return;
        }
        if (known_d >= head_base + 4 && (hi - lo) >= 48) {
            for (uint32_t i = lo; i < hi; ++i) arr[i].head = pack_head(col.toks.data(), arr[i].off, arr[i].len, known_d);
            head_base = known_d;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto less_entry = [&](const TokSortEntry& x, const TokSortEntry& y) -> bool {
            int cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + x.off, x.len, col.toks.data() + y.off, y.len, known_d, nullptr);
            return (cmp != 0) ? (cmp < 0) : (x.row_id < y.row_id);
        };
        if (less_entry(arr[mid], arr[lo])) std::swap(arr[mid], arr[lo]);
        if (less_entry(arr[hi - 1], arr[lo])) std::swap(arr[hi - 1], arr[lo]);
        if (less_entry(arr[hi - 1], arr[mid])) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);
        TokSortEntry piv = arr[lo]; uint16_t piv_h[4]; std::memcpy(piv_h, &piv.head, 8);
        const uint16_t* p_toks = col.toks.data() + piv.off; uint32_t p_len = piv.len; uint32_t local_d = known_d - head_base;
        uint32_t lt = lo, gt = hi, i = lo + 1, min_lcp_lt = UINT32_MAX, min_lcp_gt = UINT32_MAX;
        while (i < gt) {
            uint32_t m_tok = known_d; int cmp = 0;
            if (local_d < 4) {
                uint16_t ah[4]; std::memcpy(ah, &arr[i].head, 8); uint32_t k = local_d;
                while (k < 4 && ah[k] == piv_h[k] && ah[k] != 0xFFFF) ++k;
                if (k < 4) {
                    uint16_t ta = ah[k], tb = piv_h[k]; m_tok = head_base + k;
                    if (ta == 0xFFFF && tb == 0xFFFF) cmp = 0;
                    else if (ta == 0xFFFF) cmp = -1; else if (tb == 0xFFFF) cmp = 1;
                    else if (ta < tb && tb > col.dict.subtree_end[ta]) cmp = -1;
                    else if (tb < ta && ta > col.dict.subtree_end[tb]) cmp = 1;
                    else cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, m_tok, nullptr);
                } else cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, head_base + 4, &m_tok);
            } else cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, known_d, &m_tok);
            if (cmp < 0) { if (m_tok < min_lcp_lt) min_lcp_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (m_tok < min_lcp_gt) min_lcp_gt = m_tok; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        if (gt - lt > 1) std::sort(arr + lt, arr + gt, [](const TokSortEntry& a, const TokSortEntry& b) { return a.row_id < b.row_id; });
        uint32_t ndl = (min_lcp_lt == UINT32_MAX) ? known_d : min_lcp_lt, ndg = (min_lcp_gt == UINT32_MAX) ? known_d : min_lcp_gt;
        if (lt - lo < hi - gt) { if (lt - lo > 1) lex_qsort_rec(arr, lo, lt, ndl, head_base, col); lo = gt; known_d = ndg; }
        else { if (hi - gt > 1) lex_qsort_rec(arr, gt, hi, ndg, head_base, col); hi = lt; known_d = ndl; }
    }
}

std::vector<uint32_t> sort_lex_slice(const LexTokCol& col, const uint32_t* rids, uint32_t n) {
    if (col.bypassed) return sort_duck12b_slice(col.raw_fallback, rids, n);
    std::vector<TokSortEntry> arr(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i; uint32_t st = col.offs[rid], rlen = col.offs[rid + 1] - st;
        arr[i] = {pack_head(col.toks.data(), st, rlen, 0), st, rid, rlen};
    }
    if (n > 1) lex_qsort_rec(arr.data(), 0, n, 0, 0, col);
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = arr[i].row_id;
    return perm;
}

std::vector<uint32_t> parallel_sort_subset(const LexTokCol& col, const uint32_t* rids, uint32_t n, int n_threads) {
    if (col.bypassed) return parallel_sort_duck12b_subset(col.raw_fallback, rids, n, n_threads);
    return parallel_sample_sort_rids(
        rids, n, n_threads,
        [&](const uint32_t* sub, uint32_t sn) { return sort_lex_slice(col, sub, sn); },
        [&](uint32_t a, uint32_t b) { return cmp_any_rows(col, a, b); });
}

inline std::vector<uint32_t> parallel_sort(const LexTokCol& col, int n_threads) {
    return parallel_sort_subset(col, nullptr, col.N, n_threads);
}

// ============================================================================
// 2. CrossDictBridge (O(V_A + V_B)) + Stream Comparator
// ============================================================================
struct CrossDictBridge {
    std::vector<uint16_t> exact_in_B;
    std::vector<uint32_t> lb_in_B;
    std::vector<uint32_t> gt_pref_in_B;
    std::vector<uint32_t> lb_in_A;
    std::vector<uint32_t> gt_pref_in_A;
};

CrossDictBridge build_cross_dict_bridge(const LexDict& A, const LexDict& B) {
    CrossDictBridge br;
    br.exact_in_B.assign(A.V, static_cast<uint16_t>(0xFFFF));
    br.lb_in_B.resize(A.V);
    br.gt_pref_in_B.resize(A.V);
    br.lb_in_A.resize(B.V);
    br.gt_pref_in_A.resize(B.V);

    uint32_t ia = 0, ib = 0;
    while (ia < A.V && ib < B.V) {
        if (A.toks[ia] < B.toks[ib]) {
            br.lb_in_B[ia] = ib;
            ++ia;
        } else if (B.toks[ib] < A.toks[ia]) {
            br.lb_in_A[ib] = ia;
            ++ib;
        } else {
            br.lb_in_B[ia] = ib;
            br.exact_in_B[ia] = static_cast<uint16_t>(ib);
            br.lb_in_A[ib] = ia;
            ++ia; ++ib;
        }
    }
    while (ia < A.V) { br.lb_in_B[ia++] = B.V; }
    while (ib < B.V) { br.lb_in_A[ib++] = A.V; }

    auto sv_lt = [](const std::string& x, std::string_view y) { return std::string_view(x) < y; };
    for (uint32_t i = 0; i < A.V; ++i) {
        uint32_t alen = static_cast<uint32_t>(A.toks[i].size());
        uint32_t start_j = br.lb_in_B[i] + (br.exact_in_B[i] != 0xFFFF ? 1U : 0U);
        if (start_j >= B.V || B.toks[start_j].size() <= alen ||
            std::memcmp(B.toks[start_j].data(), A.toks[i].data(), alen) != 0) {
            br.gt_pref_in_B[i] = start_j;
        } else {
            auto [has_u, u] = next_prefix_str(A.toks[i]);
            uint32_t hi_lim = B.b_lo[static_cast<uint8_t>(A.toks[i][0]) + 1];
            if (!has_u) { br.gt_pref_in_B[i] = hi_lim; }
            else {
                auto it = std::lower_bound(B.toks.begin() + start_j + 1, B.toks.begin() + hi_lim, std::string_view(u), sv_lt);
                br.gt_pref_in_B[i] = static_cast<uint32_t>(it - B.toks.begin());
            }
        }
    }
    for (uint32_t j = 0; j < B.V; ++j) {
        uint32_t blen = static_cast<uint32_t>(B.toks[j].size());
        uint32_t start_i = br.lb_in_A[j];
        if (start_i < A.V && A.toks[start_i] == B.toks[j]) ++start_i;
        if (start_i >= A.V || A.toks[start_i].size() <= blen ||
            std::memcmp(A.toks[start_i].data(), B.toks[j].data(), blen) != 0) {
            br.gt_pref_in_A[j] = start_i;
        } else {
            auto [has_u, u] = next_prefix_str(B.toks[j]);
            uint32_t hi_lim = A.b_lo[static_cast<uint8_t>(B.toks[j][0]) + 1];
            if (!has_u) { br.gt_pref_in_A[j] = hi_lim; }
            else {
                auto it = std::lower_bound(A.toks.begin() + start_i + 1, A.toks.begin() + hi_lim, std::string_view(u), sv_lt);
                br.gt_pref_in_A[j] = static_cast<uint32_t>(it - A.toks.begin());
            }
        }
    }
    return br;
}

template <bool ShamDisablePrefixCheck = false>
inline int cross_dict_cmp_streams(const LexDict& A, const LexDict& B, const CrossDictBridge& br,
                                  const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) {
    uint32_t ia = 0, ib = 0, oa = 0, ob = 0;
    while (true) {
        if (oa == 0 && ob == 0) {
            if (ia == la && ib == lb) return 0;
            if (ia == la) return -1;
            if (ib == lb) return 1;
            uint16_t ta = a[ia], tb = b[ib];
            if (br.exact_in_B[ta] == tb) { ++ia; ++ib; continue; }
            if constexpr (ShamDisablePrefixCheck) {
                return (tb >= br.lb_in_B[ta]) ? -1 : 1;
            }
            if (tb >= br.lb_in_B[ta]) {
                if (tb >= br.gt_pref_in_B[ta]) return -1;
                ob = A.tok_len[ta]; ++ia;
                if (ia == la) return -1;
            } else {
                if (ta >= br.gt_pref_in_A[tb]) return 1;
                oa = B.tok_len[tb]; ++ib;
                if (ib == lb) return 1;
            }
            continue;
        }
        if (ia == la && ib == lb) return 0;
        if (ia == la) return -1;
        if (ib == lb) return 1;
        uint16_t xa = a[ia], yb = b[ib];
        uint32_t rla = A.tok_len[xa] - oa, rlb = B.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(A.ptr(xa) + oa, B.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == A.tok_len[xa]) { ++ia; oa = 0; }
        if (ob == B.tok_len[yb]) { ++ib; ob = 0; }
    }
}

// ============================================================================
// 3. MultiRgCol: G Independent Row-Groups + Zone-Map + 20-Way Merge Sort
// ============================================================================
struct MultiRgCol {
    uint32_t G = 0;
    uint32_t N = 0;
    std::vector<uint32_t> rg_start, rg_end;
    std::vector<LexTokCol> rgs;
    std::vector<uint8_t> has_empty, has_nonempty;
    std::vector<uint32_t> min_rid, max_rid;

    double active_mb() const {
        double s = 0;
        for (const auto& r : rgs) s += r.active_mb();
        return s;
    }
    uint64_t raw_bytes() const {
        uint64_t b = 0;
        for (const auto& r : rgs) b += r.raw_bytes;
        return b;
    }
    std::string decode_global_row(uint32_t grow) const {
        auto it = std::upper_bound(rg_end.begin(), rg_end.end(), grow);
        uint32_t g = static_cast<uint32_t>(it - rg_end.begin());
        return rgs[g].decode_row(grow - rg_start[g]);
    }
};

MultiRgCol build_multi_rg_col(const Corpus& c, uint32_t G, uint32_t max_vocab, int n_threads, double guardrail_thresh = 2.0) {
    MultiRgCol mc;
    mc.N = c.N;
    mc.G = std::min<uint32_t>(std::max<uint32_t>(1, G), std::max<uint32_t>(1, c.N));
    mc.rg_start.resize(mc.G);
    mc.rg_end.resize(mc.G);
    mc.rgs.resize(mc.G);
    mc.has_empty.assign(mc.G, 0);
    mc.has_nonempty.assign(mc.G, 0);
    mc.min_rid.assign(mc.G, UINT32_MAX);
    mc.max_rid.assign(mc.G, UINT32_MAX);

    for (uint32_t g = 0; g < mc.G; ++g) {
        mc.rg_start[g] = static_cast<uint32_t>((static_cast<uint64_t>(g) * c.N) / mc.G);
        mc.rg_end[g] = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * c.N) / mc.G);
    }

    int nt = std::max(1, n_threads);
    std::atomic<uint32_t> next_g{0};
    auto worker = [&]() {
        while (true) {
            uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
            if (g >= mc.G) break;
            Corpus sub = c.slice_copy(mc.rg_start[g], mc.rg_end[g]);
            for (uint32_t i = 0; i < sub.N; ++i) {
                if (sub.len(i) == 0) { mc.has_empty[g] = 1; break; }
            }
            mc.rgs[g] = build_col_with_threshold(sub, max_vocab, 1, guardrail_thresh);
            auto mm = parallel_minmax_nonempty(mc.rgs[g], 1);
            if (mm.first != UINT32_MAX) {
                mc.has_nonempty[g] = 1;
                mc.min_rid[g] = mm.first;
                mc.max_rid[g] = mm.second;
            }
        }
    };
    if (nt == 1 || mc.G == 1) {
        if (mc.G == 1 && nt > 1) {
            Corpus sub = c.slice_copy(mc.rg_start[0], mc.rg_end[0]);
            for (uint32_t i = 0; i < sub.N; ++i) if (sub.len(i) == 0) { mc.has_empty[0] = 1; break; }
            mc.rgs[0] = build_col_with_threshold(sub, max_vocab, nt, guardrail_thresh);
            auto mm = parallel_minmax_nonempty(mc.rgs[0], nt);
            if (mm.first != UINT32_MAX) { mc.has_nonempty[0] = 1; mc.min_rid[0] = mm.first; mc.max_rid[0] = mm.second; }
        } else worker();
    } else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(worker);
        for (auto& th : ts) th.join();
    }
    return mc;
}

inline int cmp_col_row_vs_raw(const LexTokCol& col, uint32_t rid, const uint8_t* raw_p, uint32_t raw_l) {
    if (col.bypassed) return raw_cmp(col.raw_fallback.ptr(rid), col.raw_fallback.len(rid), raw_p, raw_l);
    return -cmp_raw_vs_lex_stream(raw_p, raw_l, col.dict, col.toks.data() + col.offs[rid], col.offs[rid + 1] - col.offs[rid]);
}

uint64_t multi_rg_range_count(const MultiRgCol& mc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                              const uint8_t* hi, uint32_t hi_l, bool inc_hi, bool use_zonemap,
                              int n_threads, uint32_t* out_skipped_rgs = nullptr) {
    int lu = raw_cmp(lo, lo_l, hi, hi_l);
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) {
        if (out_skipped_rgs) *out_skipped_rgs = mc.G;
        return 0;
    }
    bool emp_pass = ((lo_l == 0) ? inc_lo : false) && ((hi_l > 0) ? true : inc_hi);

    std::vector<uint32_t> active_rgs;
    active_rgs.reserve(mc.G);
    uint32_t skipped = 0;
    for (uint32_t g = 0; g < mc.G; ++g) {
        if (use_zonemap) {
            bool emp_hit = emp_pass && mc.has_empty[g];
            if (!emp_hit) {
                if (!mc.has_nonempty[g]) { ++skipped; continue; }
                int cmx = cmp_col_row_vs_raw(mc.rgs[g], mc.max_rid[g], lo, lo_l);
                if (cmx < 0 || (cmx == 0 && !inc_lo)) { ++skipped; continue; }
                int cmn = cmp_col_row_vs_raw(mc.rgs[g], mc.min_rid[g], hi, hi_l);
                if (cmn > 0 || (cmn == 0 && !inc_hi)) { ++skipped; continue; }
            }
        }
        active_rgs.push_back(g);
    }
    if (out_skipped_rgs) *out_skipped_rgs = skipped;
    if (active_rgs.empty()) return 0;

    int nt = std::max(1, n_threads);
    uint64_t total = 0;
    if (nt == 1 || active_rgs.size() < static_cast<size_t>(nt)) {
        for (uint32_t g : active_rgs) {
            total += parallel_range_count(mc.rgs[g], lo, lo_l, inc_lo, hi, hi_l, inc_hi, nt);
        }
        return total;
    }
    std::vector<uint64_t> loc(active_rgs.size(), 0);
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&]() {
            while (true) {
                size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= active_rgs.size()) break;
                uint32_t g = active_rgs[k];
                loc[k] = parallel_range_count(mc.rgs[g], lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
            }
        });
    }
    for (auto& th : ts) th.join();
    for (uint64_t v : loc) total += v;
    return total;
}

inline int cmp_multirg_rows(const MultiRgCol& mc, const std::vector<CrossDictBridge>& bridges,
                            uint32_t ga, uint32_t la, uint32_t gb, uint32_t lb) {
    if (ga == gb) return cmp_any_rows(mc.rgs[ga], la, lb);
    const auto& ca = mc.rgs[ga];
    const auto& cb = mc.rgs[gb];
    if (ca.bypassed || cb.bypassed) {
        std::string sa = ca.decode_row(la);
        std::string sb = cb.decode_row(lb);
        return raw_cmp(reinterpret_cast<const uint8_t*>(sa.data()), static_cast<uint32_t>(sa.size()),
                       reinterpret_cast<const uint8_t*>(sb.data()), static_cast<uint32_t>(sb.size()));
    }
    if (ga < gb) {
        return cross_dict_cmp_streams(ca.dict, cb.dict, bridges[static_cast<size_t>(ga) * mc.G + gb],
                                      ca.toks.data() + ca.offs[la], ca.offs[la + 1] - ca.offs[la],
                                      cb.toks.data() + cb.offs[lb], cb.offs[lb + 1] - cb.offs[lb]);
    }
    return -cross_dict_cmp_streams(cb.dict, ca.dict, bridges[static_cast<size_t>(gb) * mc.G + ga],
                                   cb.toks.data() + cb.offs[lb], cb.offs[lb + 1] - cb.offs[lb],
                                   ca.toks.data() + ca.offs[la], ca.offs[la + 1] - ca.offs[la]);
}

std::vector<uint32_t> multi_rg_topk_desc(const MultiRgCol& mc, uint32_t K, int n_threads) {
    uint32_t G = mc.G;
    std::vector<std::vector<uint32_t>> per_rg(G);
    int nt = std::max(1, n_threads);
    if (nt == 1) {
        for (uint32_t g = 0; g < G; ++g) per_rg[g] = topk_slice<true>(mc.rgs[g], nullptr, 0, mc.rgs[g].N, K);
    } else {
        std::atomic<uint32_t> next_g{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                    if (g >= G) break;
                    per_rg[g] = topk_slice<true>(mc.rgs[g], nullptr, 0, mc.rgs[g].N, K);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    // Build bridges across active RGs having candidates
    std::vector<CrossDictBridge> bridges(static_cast<size_t>(G) * G);
    for (uint32_t a = 0; a < G; ++a) {
        if (per_rg[a].empty() || mc.rgs[a].bypassed) continue;
        for (uint32_t b = a + 1; b < G; ++b) {
            if (!per_rg[b].empty() && !mc.rgs[b].bypassed)
                bridges[static_cast<size_t>(a) * G + b] = build_cross_dict_bridge(mc.rgs[a].dict, mc.rgs[b].dict);
        }
    }
    struct Cand { uint32_t g, l, global_id; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(G) * K);
    for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t l : per_rg[g]) cands.push_back({g, l, mc.rg_start[g] + l});
    }
    uint32_t keep = std::min<uint32_t>(K, static_cast<uint32_t>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(), [&](const Cand& a, const Cand& b) {
        int r = cmp_multirg_rows(mc, bridges, a.g, a.l, b.g, b.l);
        return (r != 0) ? (r > 0) : (a.global_id < b.global_id);
    });
    std::vector<uint32_t> out(keep);
    for (uint32_t i = 0; i < keep; ++i) out[i] = cands[i].global_id;
    return out;
}

std::vector<uint32_t> multi_rg_sort(const MultiRgCol& mc, int n_threads,
                                    double* out_bridge_ms = nullptr, double* out_sort_ms = nullptr, double* out_merge_ms = nullptr) {
    uint32_t G = mc.G, N = mc.N;
    int nt = std::max(1, n_threads);

    auto t0 = Clock::now();
    std::vector<CrossDictBridge> bridges(static_cast<size_t>(G) * G);
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    pairs.reserve(static_cast<size_t>(G) * G / 2);
    for (uint32_t a = 0; a < G; ++a) {
        if (mc.rgs[a].bypassed) continue;
        for (uint32_t b = a + 1; b < G; ++b) {
            if (!mc.rgs[b].bypassed) pairs.emplace_back(a, b);
        }
    }
    if (nt == 1) {
        for (auto [a, b] : pairs) bridges[static_cast<size_t>(a) * G + b] = build_cross_dict_bridge(mc.rgs[a].dict, mc.rgs[b].dict);
    } else {
        std::atomic<size_t> next_p{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    size_t k = next_p.fetch_add(1, std::memory_order_relaxed);
                    if (k >= pairs.size()) break;
                    auto [a, b] = pairs[k];
                    bridges[static_cast<size_t>(a) * G + b] = build_cross_dict_bridge(mc.rgs[a].dict, mc.rgs[b].dict);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    auto t1 = Clock::now();

    std::vector<std::vector<uint32_t>> lperms(G);
    if (nt == 1) {
        for (uint32_t g = 0; g < G; ++g) lperms[g] = parallel_sort(mc.rgs[g], 1);
    } else if (G <= static_cast<uint32_t>(nt) && G >= 4) {
        int concurrent = std::min<int>(4, static_cast<int>(G));
        int sub_nt = std::max(1, nt / concurrent);
        std::atomic<uint32_t> next_g{0};
        std::vector<std::thread> ts;
        for (int w = 0; w < concurrent; ++w) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                    if (g >= G) break;
                    lperms[g] = parallel_sort(mc.rgs[g], sub_nt);
                }
            });
        }
        for (auto& th : ts) th.join();
    } else {
        for (uint32_t g = 0; g < G; ++g) lperms[g] = parallel_sort(mc.rgs[g], nt);
    }
    auto t2 = Clock::now();

    std::vector<uint32_t> out(N);
    auto less_gl = [&](uint32_t ga, uint32_t la, uint32_t gb, uint32_t lb) {
        int c = cmp_multirg_rows(mc, bridges, ga, la, gb, lb);
        if (c != 0) return c < 0;
        return (mc.rg_start[ga] + la) < (mc.rg_start[gb] + lb);
    };

    if (nt == 1 || N < 8192) {
        struct HeapNode { uint32_t g, pos, l; };
        auto hcmp = [&](const HeapNode& a, const HeapNode& b) { return less_gl(b.g, b.l, a.g, a.l); };
        std::priority_queue<HeapNode, std::vector<HeapNode>, decltype(hcmp)> pq(hcmp);
        for (uint32_t g = 0; g < G; ++g) if (!lperms[g].empty()) pq.push({g, 0, lperms[g][0]});
        uint32_t wpos = 0;
        while (!pq.empty()) {
            HeapNode cur = pq.top(); pq.pop();
            out[wpos++] = mc.rg_start[cur.g] + cur.l;
            uint32_t np = cur.pos + 1;
            if (np < lperms[cur.g].size()) pq.push({cur.g, np, lperms[cur.g][np]});
        }
    } else {
        struct Piv { uint32_t g, l; };
        std::vector<Piv> samp;
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t sz = static_cast<uint32_t>(lperms[g].size());
            uint32_t step = std::max<uint32_t>(1, sz / 64);
            for (uint32_t p = 0; p < sz; p += step) samp.push_back({g, lperms[g][p]});
        }
        std::sort(samp.begin(), samp.end(), [&](const Piv& a, const Piv& b) { return less_gl(a.g, a.l, b.g, b.l); });
        std::vector<Piv> pivs(nt - 1);
        for (int t = 1; t < nt; ++t) pivs[t - 1] = samp[(static_cast<size_t>(t) * samp.size()) / nt];

        std::vector<std::vector<uint32_t>> seg(nt + 1, std::vector<uint32_t>(G, 0));
        for (uint32_t g = 0; g < G; ++g) seg[nt][g] = static_cast<uint32_t>(lperms[g].size());
        for (int t = 1; t < nt; ++t) {
            const Piv& pv = pivs[t - 1];
            for (uint32_t g = 0; g < G; ++g) {
                uint32_t lo = 0, hi = static_cast<uint32_t>(lperms[g].size());
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (less_gl(g, lperms[g][mid], pv.g, pv.l)) lo = mid + 1;
                    else hi = mid;
                }
                seg[t][g] = lo;
            }
        }
        std::vector<uint32_t> out_off(nt + 1, 0);
        for (int t = 0; t < nt; ++t) {
            uint32_t cnt = 0;
            for (uint32_t g = 0; g < G; ++g) cnt += (seg[t + 1][g] - seg[t][g]);
            out_off[t + 1] = out_off[t] + cnt;
        }
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                struct HeapNode { uint32_t g, pos, l; };
                auto hcmp = [&](const HeapNode& a, const HeapNode& b) { return less_gl(b.g, b.l, a.g, a.l); };
                std::priority_queue<HeapNode, std::vector<HeapNode>, decltype(hcmp)> pq(hcmp);
                for (uint32_t g = 0; g < G; ++g) {
                    uint32_t s = seg[t][g], e = seg[t + 1][g];
                    if (s < e) pq.push({g, s, lperms[g][s]});
                }
                uint32_t wpos = out_off[t];
                while (!pq.empty()) {
                    HeapNode cur = pq.top(); pq.pop();
                    out[wpos++] = mc.rg_start[cur.g] + cur.l;
                    uint32_t np = cur.pos + 1;
                    if (np < seg[t + 1][cur.g]) pq.push({cur.g, np, lperms[cur.g][np]});
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    auto t3 = Clock::now();
    if (out_bridge_ms) *out_bridge_ms = ms_since(t0, t1);
    if (out_sort_ms) *out_sort_ms = ms_since(t1, t2);
    if (out_merge_ms) *out_merge_ms = ms_since(t2, t3);
    return out;
}

// ============================================================================
// 4. Cold Cross-Dictionary Prefix / Interval Inequality Join
// ============================================================================
struct RuleTable {
    uint32_t M = 0;
    LexTokCol lo_col;
    LexTokCol hi_col;  // Note: shares hi_col.dict == lo_col.dict!
};

RuleTable build_compressed_rule_table(const Corpus& lo_raw, const Corpus& hi_raw, uint32_t max_vocab, int n_threads) {
    if (lo_raw.N != hi_raw.N) throw std::runtime_error("Rule lo/hi row count mismatch");
    RuleTable rt;
    rt.M = lo_raw.N;
    Corpus combined;
    combined.N = lo_raw.N + hi_raw.N;
    combined.offs.resize(static_cast<size_t>(combined.N) + 1);
    combined.data.reserve(lo_raw.data.size() + hi_raw.data.size());
    uint64_t pos = 0;
    for (uint32_t i = 0; i < lo_raw.N; ++i) {
        combined.offs[i] = pos;
        combined.data.insert(combined.data.end(), lo_raw.ptr(i), lo_raw.ptr(i) + lo_raw.len(i));
        pos += lo_raw.len(i);
    }
    for (uint32_t i = 0; i < hi_raw.N; ++i) {
        combined.offs[lo_raw.N + i] = pos;
        combined.data.insert(combined.data.end(), hi_raw.ptr(i), hi_raw.ptr(i) + hi_raw.len(i));
        pos += hi_raw.len(i);
    }
    combined.offs[combined.N] = pos;

    auto vocab = train_tok_vocab(combined, max_vocab);
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > max_vocab) vocab.resize(max_vocab);
    LexDict shared_d;
    shared_d.finalize_sorted(std::move(vocab));

    rt.lo_col.N = lo_raw.N;
    rt.lo_col.raw_bytes = lo_raw.offs[lo_raw.N];
    rt.lo_col.dict = shared_d;
    encode_corpus_into_col(lo_raw, rt.lo_col, n_threads);

    rt.hi_col.N = hi_raw.N;
    rt.hi_col.raw_bytes = hi_raw.offs[hi_raw.N];
    rt.hi_col.dict = std::move(shared_d);
    encode_corpus_into_col(hi_raw, rt.hi_col, n_threads);
    return rt;
}

struct RuleDirEntry {
    uint8_t mode = 0;   // 0=REJECT, 1=ACCEPT_EXACT_RULE, 2=STRADDLE
    uint32_t r_lo = 0;  // mode==1 -> exact rule_id; mode==2 -> [r_lo, r_hi)
    uint32_t r_hi = 0;
};

struct RuleJoinStats {
    uint64_t pairs = 0;
    uint64_t id_sum = 0;
    double bridge_dir_ms = 0;
    double probe_ms = 0;
    uint64_t o1_accepts = 0;
    uint64_t o1_rejects = 0;
    uint64_t straddles = 0;
};

template <bool ShamDisablePrefixBounds = false>
RuleJoinStats parallel_crossdict_range_join(const LexTokCol& fact, const RuleTable& rules, int n_threads) {
    RuleJoinStats st;
    if (rules.M == 0 || fact.N == 0) return st;

    if (fact.bypassed) {
        const LexDict& dr = rules.lo_col.dict;
        int nt = std::max(1, n_threads);
        struct TRes { uint64_t pairs = 0, sum = 0; };
        std::vector<TRes> tres(nt);
        auto raw_probe = [&](int tid, uint32_t s, uint32_t e) {
            TRes loc;
            for (uint32_t i = s; i < e; ++i) {
                const uint8_t* rp = fact.raw_fallback.ptr(i);
                uint32_t rl = fact.raw_fallback.len(i);
                uint32_t b_lo = 0, b_hi = rules.M;
                while (b_lo < b_hi) {
                    uint32_t mid = b_lo + ((b_hi - b_lo) >> 1);
                    uint32_t hs = rules.hi_col.offs[mid], hl = rules.hi_col.offs[mid + 1] - hs;
                    if (cmp_raw_vs_lex_stream(rp, rl, dr, rules.hi_col.toks.data() + hs, hl) < 0) b_hi = mid;
                    else b_lo = mid + 1;
                }
                if (b_lo < rules.M) {
                    uint32_t ls = rules.lo_col.offs[b_lo], ll = rules.lo_col.offs[b_lo + 1] - ls;
                    if (cmp_raw_vs_lex_stream(rp, rl, dr, rules.lo_col.toks.data() + ls, ll) >= 0) {
                        ++loc.pairs; loc.sum += static_cast<uint64_t>(i) + b_lo;
                    }
                }
            }
            tres[tid] = loc;
        };
        auto t0 = Clock::now();
        if (nt == 1 || fact.N < 8192) raw_probe(0, 0, fact.N);
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact.N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact.N) / nt);
                ts.emplace_back(raw_probe, t, s, e);
            }
            for (auto& th : ts) th.join();
        }
        st.probe_ms = ms_since(t0, Clock::now());
        for (const auto& x : tres) { st.pairs += x.pairs; st.id_sum += x.sum; }
        return st;
    }

    auto t0 = Clock::now();
    CrossDictBridge br = build_cross_dict_bridge(fact.dict, rules.lo_col.dict);
    const LexDict& df = fact.dict;
    const LexDict& dr = rules.lo_col.dict;

    int32_t empty_rule = -1;
    if (rules.lo_col.offs[1] == 0 && rules.hi_col.offs[1] > 0) empty_rule = 0;

    std::vector<RuleDirEntry> dir(df.V);
    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        uint16_t tok0 = static_cast<uint16_t>(t0_id);
        // Binary search first rule r with rules.hi[r] > T_F[t0] (in compressed domain via CrossDictBridge)
        uint32_t lo = 0, hi = rules.M;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint32_t hs = rules.hi_col.offs[mid], hl = rules.hi_col.offs[mid + 1] - hs;
            int cmp = cross_dict_cmp_streams(df, dr, br, &tok0, 1, rules.hi_col.toks.data() + hs, hl);
            if (cmp >= 0) lo = mid + 1;  // T_F[t0] >= rules.hi[mid] -> skip mid
            else hi = mid;
        }
        uint32_t r0 = lo;
        if (r0 >= rules.M) { dir[t0_id] = {0, 0, 0}; continue; }

        if constexpr (ShamDisablePrefixBounds) {
            // Negative control: ignore prefix upper bound `next_prefix(T_F[t0])` -> truncates straddling suffixes!
            uint32_t ls = rules.lo_col.offs[r0], ll = rules.lo_col.offs[r0 + 1] - ls;
            int clo = cross_dict_cmp_streams(df, dr, br, &tok0, 1, rules.lo_col.toks.data() + ls, ll);
            dir[t0_id] = (clo >= 0) ? RuleDirEntry{1, r0, r0 + 1} : RuleDirEntry{0, 0, 0};
            continue;
        }

        auto [has_u, u] = next_prefix_str(df.toks[t0_id]);
        uint32_t r1 = rules.M;
        if (has_u) {
            const uint8_t* up = reinterpret_cast<const uint8_t*>(u.data());
            uint32_t ul = static_cast<uint32_t>(u.size());
            uint32_t b_lo = r0, b_hi = rules.M;
            while (b_lo < b_hi) {
                uint32_t mid = b_lo + ((b_hi - b_lo) >> 1);
                uint32_t ls = rules.lo_col.offs[mid], ll = rules.lo_col.offs[mid + 1] - ls;
                if (cmp_raw_vs_lex_stream(up, ul, dr, rules.lo_col.toks.data() + ls, ll) <= 0) b_hi = mid;
                else b_lo = mid + 1;
            }
            r1 = b_lo;
        }
        if (r1 <= r0) { dir[t0_id] = {0, 0, 0}; continue; }

        if (r1 == r0 + 1 && has_u) {
            uint32_t ls = rules.lo_col.offs[r0], ll = rules.lo_col.offs[r0 + 1] - ls;
            int clo = cross_dict_cmp_streams(df, dr, br, &tok0, 1, rules.lo_col.toks.data() + ls, ll);
            if (clo >= 0) {
                uint32_t hs = rules.hi_col.offs[r0], hl = rules.hi_col.offs[r0 + 1] - hs;
                const uint8_t* up = reinterpret_cast<const uint8_t*>(u.data());
                uint32_t ul = static_cast<uint32_t>(u.size());
                if (cmp_raw_vs_lex_stream(up, ul, dr, rules.hi_col.toks.data() + hs, hl) <= 0) {
                    dir[t0_id] = {1, r0, r0 + 1};
                    continue;
                }
            }
        }
        dir[t0_id] = {2, r0, r1};
    }
    auto t1 = Clock::now();
    st.bridge_dir_ms = ms_since(t0, t1);

    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0, acc = 0, rej = 0, strad = 0; };
    std::vector<TRes> tres(nt);

    auto probe_slice = [&](int tid, uint32_t s, uint32_t e) {
        TRes loc;
        const uint32_t* __restrict__ foffs = fact.offs.data();
        const uint16_t* __restrict__ ftoks = fact.toks.data();
        const RuleDirEntry* __restrict__ dptr = dir.data();
        for (uint32_t i = s; i < e; ++i) {
            uint32_t fs = foffs[i], fe = foffs[i + 1], fl = fe - fs;
            if (UNLIKELY(fl == 0)) {
                if (empty_rule >= 0) { ++loc.pairs; loc.sum += static_cast<uint64_t>(i) + empty_rule; ++loc.acc; }
                else ++loc.rej;
                continue;
            }
            const RuleDirEntry& e0 = dptr[ftoks[fs]];
            if (LIKELY(e0.mode == 0)) { ++loc.rej; continue; }
            if (e0.mode == 1) {
                ++loc.pairs; loc.sum += static_cast<uint64_t>(i) + e0.r_lo; ++loc.acc;
                continue;
            }
            ++loc.strad;
            const uint16_t* fp = ftoks + fs;
            uint32_t b_lo = e0.r_lo, b_hi = e0.r_hi;
            while (b_lo < b_hi) {
                uint32_t mid = b_lo + ((b_hi - b_lo) >> 1);
                uint32_t hs = rules.hi_col.offs[mid], hl = rules.hi_col.offs[mid + 1] - hs;
                if (cross_dict_cmp_streams(df, dr, br, fp, fl, rules.hi_col.toks.data() + hs, hl) < 0) b_hi = mid;
                else b_lo = mid + 1;
            }
            if (b_lo < e0.r_hi) {
                uint32_t ls = rules.lo_col.offs[b_lo], ll = rules.lo_col.offs[b_lo + 1] - ls;
                if (cross_dict_cmp_streams(df, dr, br, fp, fl, rules.lo_col.toks.data() + ls, ll) >= 0) {
                    ++loc.pairs; loc.sum += static_cast<uint64_t>(i) + b_lo;
                }
            }
        }
        tres[tid] = loc;
    };

    auto t2 = Clock::now();
    if (nt == 1 || fact.N < 8192) probe_slice(0, 0, fact.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact.N) / nt);
            ts.emplace_back(probe_slice, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    auto t3 = Clock::now();
    st.probe_ms = ms_since(t2, t3);
    for (const auto& x : tres) {
        st.pairs += x.pairs; st.id_sum += x.sum;
        st.o1_accepts += x.acc; st.o1_rejects += x.rej; st.straddles += x.strad;
    }
    return st;
}

// ============================================================================
// 5. Strict Self-Test Suite (Parity + Non-Canonical + Negative Controls)
// ============================================================================
void run_self_test() {
    std::cout << "[SELF-TEST] Running e008 MultiRG Tournament Sort + ZoneMap + CrossDict Rule Interval Join...\n";
    std::mt19937 rng(202708);
    Corpus raw;
    const uint32_t N = 4000;
    raw.N = N; raw.offs.resize(N + 1, 0);
    std::vector<std::string> urls;
    for (int i = 0; i < 600; ++i) {
        if (i % 7 == 0) urls.push_back("");
        else if (i % 5 == 0) urls.push_back(std::string("http://z\x00\xff/") + std::to_string(i));
        else urls.push_back("http://site" + std::to_string(10 + (i % 50)) + ".ru/p/" + std::to_string(i * 17));
    }
    for (uint32_t i = 0; i < N; ++i) {
        const std::string& s = urls[rng() % urls.size()];
        raw.data.insert(raw.data.end(), s.begin(), s.end());
        raw.offs[i + 1] = raw.data.size();
    }

    // 1. Test MultiRgCol (G=10 Row-Groups) on unclustered & clustered layouts (forced compressed to test CrossDictBridge tournament!)
    auto mc = build_multi_rg_col(raw, 10, 4096, 8, 0.0);
    for (uint32_t g = 0; g < mc.G; ++g) if (mc.rgs[g].bypassed) throw std::runtime_error("Expected compressed RG!");
    uint32_t skipped_un = 0;
    uint64_t c_mr = multi_rg_range_count(mc, reinterpret_cast<const uint8_t*>("http://site20"), 13, true,
                                         reinterpret_cast<const uint8_t*>("http://site35"), 13, true, true, 8, &skipped_un);
    uint64_t c_ref = 0;
    for (uint32_t i = 0; i < N; ++i) {
        auto sv = raw.view(i);
        if (sv >= "http://site20" && sv <= "http://site35") ++c_ref;
    }
    if (c_mr != c_ref) throw std::runtime_error("MultiRG unclustered range mismatch!");

    auto sorted_perm = multi_rg_sort(mc, 8);
    std::vector<uint32_t> ref_perm(N); std::iota(ref_perm.begin(), ref_perm.end(), 0);
    std::sort(ref_perm.begin(), ref_perm.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw.ptr(a), raw.len(a), raw.ptr(b), raw.len(b));
        return (c != 0) ? (c < 0) : (a < b);
    });
    if (sorted_perm != ref_perm) throw std::runtime_error("MultiRG 10-way tournament sort parity mismatch!");

    // TopK100 parity
    auto tk = multi_rg_topk_desc(mc, 50, 8);
    std::vector<uint32_t> tk_ref = ref_perm;
    std::sort(tk_ref.begin(), tk_ref.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw.ptr(a), raw.len(a), raw.ptr(b), raw.len(b));
        return (c != 0) ? (c > 0) : (a < b);
    });
    tk_ref.resize(50);
    if (tk != tk_ref) throw std::runtime_error("MultiRG TopK parity mismatch!");

    // Clustered (sorted) RG Zone-Map pruning check
    Corpus clustered; clustered.N = N; clustered.offs.resize(N + 1, 0);
    for (uint32_t i = 0; i < N; ++i) {
        auto sv = raw.view(sorted_perm[i]);
        clustered.data.insert(clustered.data.end(), sv.begin(), sv.end());
        clustered.offs[i + 1] = clustered.data.size();
    }
    auto mc_cl = build_multi_rg_col(clustered, 10, 4096, 8, 0.0);
    uint32_t skipped_cl = 0;
    uint64_t c_cl = multi_rg_range_count(mc_cl, reinterpret_cast<const uint8_t*>("http://site25"), 13, true,
                                         reinterpret_cast<const uint8_t*>("http://site26"), 13, false, true, 8, &skipped_cl);
    uint64_t c_cl_ref = 0;
    for (uint32_t i = 0; i < N; ++i) {
        auto sv = clustered.view(i);
        if (sv >= "http://site25" && sv < "http://site26") ++c_cl_ref;
    }
    if (c_cl != c_cl_ref || skipped_cl == 0) throw std::runtime_error("MultiRG clustered ZoneMap check failed!");

    // 2. Test Cross-Dictionary Prefix / Interval Inequality Join + Negative Control
    std::vector<std::pair<std::string, std::string>> rule_vec;
    for (int s = 12; s <= 56; s += 4) {
        std::string lo = "http://site" + std::to_string(s) + ".ru/p/";
        std::string hi = "http://site" + std::to_string(s) + ".ru/p/450";
        rule_vec.emplace_back(lo, hi);
    }
    Corpus r_lo_c, r_hi_c;
    r_lo_c.N = r_hi_c.N = static_cast<uint32_t>(rule_vec.size());
    r_lo_c.offs.resize(r_lo_c.N + 1, 0);
    r_hi_c.offs.resize(r_hi_c.N + 1, 0);
    for (uint32_t r = 0; r < rule_vec.size(); ++r) {
        r_lo_c.data.insert(r_lo_c.data.end(), rule_vec[r].first.begin(), rule_vec[r].first.end());
        r_lo_c.offs[r + 1] = r_lo_c.data.size();
        r_hi_c.data.insert(r_hi_c.data.end(), rule_vec[r].second.begin(), rule_vec[r].second.end());
        r_hi_c.offs[r + 1] = r_hi_c.data.size();
    }
    auto fact_col = build_col_with_threshold(raw, 4096, 4, 0.0);
    if (fact_col.bypassed) throw std::runtime_error("Expected compressed fact_col!");
    auto fact_bypass = build_col_with_threshold(raw, 4096, 4, 999.0);
    if (!fact_bypass.bypassed) throw std::runtime_error("Expected bypassed fact_bypass!");
    auto rtable = build_compressed_rule_table(r_lo_c, r_hi_c, 4096, 4);

    uint64_t exp_p = 0, exp_s = 0;
    for (uint32_t i = 0; i < N; ++i) {
        auto sv = raw.view(i);
        for (uint32_t r = 0; r < rule_vec.size(); ++r) {
            if (sv >= rule_vec[r].first && sv < rule_vec[r].second) { ++exp_p; exp_s += (i + r); }
        }
    }
    auto rj_ok = parallel_crossdict_range_join<false>(fact_col, rtable, 8);
    if (rj_ok.pairs != exp_p || rj_ok.id_sum != exp_s) throw std::runtime_error("CrossDict RangeJoin parity mismatch!");
    auto rj_byp = parallel_crossdict_range_join<false>(fact_bypass, rtable, 8);
    if (rj_byp.pairs != exp_p || rj_byp.id_sum != exp_s) throw std::runtime_error("Bypassed RangeJoin parity mismatch!");

    // Negative control: craft overlapping prefix rule where ShamDisablePrefixBounds MUST fail!
    Corpus neg_f, neg_lo, neg_hi;
    neg_f.N = 10; neg_f.offs.resize(11, 0);
    std::vector<std::string> nf_s = {"http://a", "http://a1", "http://a9", "http://az", "http://b0"};
    for (uint32_t i = 0; i < 10; ++i) {
        const auto& s = nf_s[i % nf_s.size()];
        neg_f.data.insert(neg_f.data.end(), s.begin(), s.end());
        neg_f.offs[i + 1] = neg_f.data.size();
    }
    neg_lo.N = 1; neg_lo.offs = {0, 8}; neg_lo.data.assign({'h','t','t','p',':','/','/','a'});
    neg_hi.N = 1; neg_hi.offs = {0, 9}; neg_hi.data.assign({'h','t','t','p',':','/','/','a','5'});
    auto nf_col = build_col_with_threshold(neg_f, 1024, 1, 0.0);
    auto nrt = build_compressed_rule_table(neg_lo, neg_hi, 1024, 1);
    auto rok = parallel_crossdict_range_join<false>(nf_col, nrt, 1);
    auto rbad = parallel_crossdict_range_join<true>(nf_col, nrt, 1);
    if (rok.pairs != 4 || rbad.pairs == 4) throw std::runtime_error("Negative control failed to catch ShamDisablePrefixBounds!");

    std::cout << "[SELF-TEST] ALL PASS: MultiRG(10 RGs), ZoneMap Skip=" << skipped_cl << "/10, 10-Way Sort, TopK, RuleIntervalDir + NegControl (0 errors).\n";
}

}  // namespace lex8

struct Lex8Handle {
    std::vector<lex8::Corpus> corpora;
    std::vector<lex8::LexTokCol> cols;
    std::vector<lex8::MultiRgCol> mcols;
    std::vector<lex8::RuleTable> rtables;
};

extern "C" {
void* lex8_create() { return new Lex8Handle(); }
void lex8_destroy(void* h) { delete static_cast<Lex8Handle*>(h); }

int lex8_load_corpus_raw(void* hp, uint32_t N, const uint64_t* offs, const uint8_t* data) {
    auto* h = static_cast<Lex8Handle*>(hp);
    lex8::Corpus c; c.N = N; c.offs.assign(offs, offs + N + 1);
    c.data.assign(data, data + c.offs[N]);
    h->corpora.push_back(std::move(c));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex8_build_col(void* hp, int cid, uint32_t max_vocab, int n_threads, double guardrail_thresh,
                   double* out_raw_mb, double* out_active_mb, double* out_ratio, int* out_bypassed,
                   double* out_tr_ms, double* out_rn_ms, double* out_en_ms, uint32_t* out_v) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& raw = h->corpora[cid];
    double tr = 0, rn = 0, en = 0;
    auto col = lex8::build_col_with_threshold(raw, max_vocab, n_threads, guardrail_thresh, &tr, &rn, &en);
    if (out_raw_mb) *out_raw_mb = raw.size_mb();
    if (out_active_mb) *out_active_mb = col.active_mb();
    if (out_ratio) *out_ratio = col.raw_comp_ratio;
    if (out_bypassed) *out_bypassed = col.bypassed ? 1 : 0;
    if (out_tr_ms) *out_tr_ms = tr;
    if (out_rn_ms) *out_rn_ms = rn;
    if (out_en_ms) *out_en_ms = en;
    if (out_v) *out_v = col.dict.V;
    h->cols.push_back(std::move(col));
    return static_cast<int>(h->cols.size()) - 1;
}

int lex8_build_multi_rg(void* hp, int cid, uint32_t G, uint32_t max_vocab, int n_threads,
                        double* out_mb, double* out_build_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    auto t0 = lex8::Clock::now();
    auto mc = lex8::build_multi_rg_col(h->corpora[cid], G, max_vocab, n_threads);
    double ms = lex8::ms_since(t0, lex8::Clock::now());
    if (out_mb) *out_mb = mc.active_mb();
    if (out_build_ms) *out_build_ms = ms;
    h->mcols.push_back(std::move(mc));
    return static_cast<int>(h->mcols.size()) - 1;
}

uint64_t lex8_mrg_bench_range(void* hp, int midx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                              const uint8_t* hi, uint32_t hi_l, int inc_hi, int use_zm, int n_threads,
                              uint32_t* out_skipped, double* out_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& mc = h->mcols[midx];
    uint32_t sk = 0;
    uint64_t ans = lex8::multi_rg_range_count(mc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, use_zm != 0, n_threads, &sk);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex8::Clock::now();
        ans = lex8::multi_rg_range_count(mc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, use_zm != 0, n_threads, &sk);
        ts.push_back(lex8::ms_since(t0, lex8::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_skipped) *out_skipped = sk;
    if (out_ms) *out_ms = ts[1];
    return ans;
}

void lex8_mrg_bench_topk(void* hp, int midx, uint32_t K, int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& mc = h->mcols[midx];
    auto res = lex8::multi_rg_topk_desc(mc, K, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex8::Clock::now();
        res = lex8::multi_rg_topk_desc(mc, K, n_threads);
        ts.push_back(lex8::ms_since(t0, lex8::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_rows) std::memcpy(out_rows, res.data(), res.size() * 4);
    if (out_ms) *out_ms = ts[1];
}

void lex8_mrg_bench_sort(void* hp, int midx, int n_threads, uint32_t* out_perm,
                         double* out_total_ms, double* out_bridge_ms, double* out_sort_ms, double* out_merge_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& mc = h->mcols[midx];
    double br = 0, so = 0, mg = 0;
    auto perm = lex8::multi_rg_sort(mc, n_threads, &br, &so, &mg);
    std::vector<double> tot_ts, br_ts, so_ts, mg_ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex8::Clock::now();
        perm = lex8::multi_rg_sort(mc, n_threads, &br, &so, &mg);
        tot_ts.push_back(lex8::ms_since(t0, lex8::Clock::now()));
        br_ts.push_back(br); so_ts.push_back(so); mg_ts.push_back(mg);
    }
    std::sort(tot_ts.begin(), tot_ts.end()); std::sort(br_ts.begin(), br_ts.end());
    std::sort(so_ts.begin(), so_ts.end()); std::sort(mg_ts.begin(), mg_ts.end());
    if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4);
    if (out_total_ms) *out_total_ms = tot_ts[1];
    if (out_bridge_ms) *out_bridge_ms = br_ts[1];
    if (out_sort_ms) *out_sort_ms = so_ts[1];
    if (out_merge_ms) *out_merge_ms = mg_ts[1];
}

int lex8_build_rule_table(void* hp, int lo_cid, int hi_cid, uint32_t max_vocab, int n_threads, double* out_mb) {
    auto* h = static_cast<Lex8Handle*>(hp);
    auto rt = lex8::build_compressed_rule_table(h->corpora[lo_cid], h->corpora[hi_cid], max_vocab, n_threads);
    if (out_mb) *out_mb = rt.lo_col.active_mb() + rt.hi_col.active_mb();
    h->rtables.push_back(std::move(rt));
    return static_cast<int>(h->rtables.size()) - 1;
}

void lex8_bench_range_join(void* hp, int fact_cidx, int rt_idx, int n_threads,
                           uint64_t* out_pairs, uint64_t* out_id_sum,
                           double* out_total_ms, double* out_br_ms, double* out_probe_ms,
                           uint64_t* out_acc, uint64_t* out_rej, uint64_t* out_strad) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& fc = h->cols[fact_cidx];
    const auto& rt = h->rtables[rt_idx];
    auto r = lex8::parallel_crossdict_range_join<false>(fc, rt, n_threads);
    std::vector<double> tots, brs, prs;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex8::Clock::now();
        r = lex8::parallel_crossdict_range_join<false>(fc, rt, n_threads);
        tots.push_back(lex8::ms_since(t0, lex8::Clock::now()));
        brs.push_back(r.bridge_dir_ms); prs.push_back(r.probe_ms);
    }
    std::sort(tots.begin(), tots.end()); std::sort(brs.begin(), brs.end()); std::sort(prs.begin(), prs.end());
    if (out_pairs) *out_pairs = r.pairs;
    if (out_id_sum) *out_id_sum = r.id_sum;
    if (out_total_ms) *out_total_ms = tots[1];
    if (out_br_ms) *out_br_ms = brs[1];
    if (out_probe_ms) *out_probe_ms = prs[1];
    if (out_acc) *out_acc = r.o1_accepts;
    if (out_rej) *out_rej = r.o1_rejects;
    if (out_strad) *out_strad = r.straddles;
}

uint64_t lex8_bench_col_range(void* hp, int cidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                              const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& col = h->cols[cidx];
    uint64_t ans = lex8::parallel_range_count(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex8::Clock::now();
        ans = lex8::parallel_range_count(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
        ts.push_back(lex8::ms_since(t0, lex8::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts[1];
    return ans;
}

void lex8_bench_col_sort(void* hp, int cidx, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& col = h->cols[cidx];
    auto perm = lex8::parallel_sort(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex8::Clock::now();
        perm = lex8::parallel_sort(col, n_threads);
        ts.push_back(lex8::ms_since(t0, lex8::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4);
    if (out_ms) *out_ms = ts[1];
}

// Hybrid Pushdown Helper: filter filter_cidx -> decode matched payload_cidx into flat Arrow-compatible buffers!
uint64_t lex8_hybrid_filter_decode(void* hp, int filter_cidx, int payload_cidx,
                                   const uint8_t* lo, uint32_t lo_l, int inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads,
                                   uint32_t* out_rids, uint32_t cap_rids,
                                   uint32_t* out_str_offs, uint8_t* out_str_data, uint64_t cap_bytes,
                                   double* out_filter_ms, double* out_mat_ms) {
    auto* h = static_cast<Lex8Handle*>(hp);
    const auto& fcol = h->cols[filter_cidx];
    const auto& pcol = h->cols[payload_cidx];
    auto t0 = lex8::Clock::now();
    auto rids = lex8::parallel_range_filter_rids(fcol, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    auto t1 = lex8::Clock::now();
    uint64_t n_match = rids.size();
    uint64_t write_n = std::min<uint64_t>(n_match, cap_rids);
    if (out_rids && write_n > 0) std::memcpy(out_rids, rids.data(), write_n * 4);

    int nt = std::max(1, n_threads);
    if (nt == 1 || write_n < 2048) {
        uint64_t bpos = 0;
        if (out_str_offs) out_str_offs[0] = 0;
        for (uint64_t i = 0; i < write_n; ++i) {
            std::string s = pcol.decode_row(rids[i]);
            if (bpos + s.size() <= cap_bytes && out_str_data) {
                if (!s.empty()) std::memcpy(out_str_data + bpos, s.data(), s.size());
            }
            bpos += s.size();
            if (out_str_offs) out_str_offs[i + 1] = static_cast<uint32_t>(bpos);
        }
    } else {
        std::vector<std::vector<uint8_t>> lbufs(nt);
        std::vector<std::vector<uint32_t>> loffs(nt);
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint64_t s = (static_cast<uint64_t>(t) * write_n) / nt;
            uint64_t e = (static_cast<uint64_t>(t + 1) * write_n) / nt;
            ts.emplace_back([&, t, s, e]() {
                uint64_t rn = e - s;
                loffs[t].resize(rn + 1, 0);
                lbufs[t].reserve(rn * 32 + 256);
                for (uint64_t i = 0; i < rn; ++i) {
                    loffs[t][i] = static_cast<uint32_t>(lbufs[t].size());
                    std::string str = pcol.decode_row(rids[s + i]);
                    lbufs[t].insert(lbufs[t].end(), str.begin(), str.end());
                }
                loffs[t][rn] = static_cast<uint32_t>(lbufs[t].size());
            });
        }
        for (auto& th : ts) th.join();
        std::vector<uint64_t> base_off(nt + 1, 0);
        for (int t = 0; t < nt; ++t) base_off[t + 1] = base_off[t] + lbufs[t].size();
        if (out_str_offs) out_str_offs[0] = 0;
        ts.clear();
        for (int t = 0; t < nt; ++t) {
            uint64_t s = (static_cast<uint64_t>(t) * write_n) / nt;
            uint64_t e = (static_cast<uint64_t>(t + 1) * write_n) / nt;
            ts.emplace_back([&, t, s, e]() {
                uint64_t bo = base_off[t];
                if (out_str_offs) {
                    for (uint64_t i = 0; i < e - s; ++i) out_str_offs[s + i + 1] = static_cast<uint32_t>(bo + loffs[t][i + 1]);
                }
                if (out_str_data && bo + lbufs[t].size() <= cap_bytes && !lbufs[t].empty()) {
                    std::memcpy(out_str_data + bo, lbufs[t].data(), lbufs[t].size());
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    auto t2 = lex8::Clock::now();
    if (out_filter_ms) *out_filter_ms = lex8::ms_since(t0, t1);
    if (out_mat_ms) *out_mat_ms = lex8::ms_since(t1, t2);
    return n_match;
}
}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--self-test") {
        lex8::run_self_test();
        return 0;
    }
    return 0;
}
#endif
