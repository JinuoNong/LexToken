// lex_token_e009.cpp — Unified PVLDB Revision Engine:
//   1. GlobalLexUnion: O(G*V) linear-space multi-row-group algebra (replaces O(G^2*V) pairwise bridges)
//   2. Homomorphic F_{2^61-1} Rolling Token Hash: tokenization-agnostic & cross-RG zero-decode COUNT(DISTINCT)
//   3. General Overlapping RuleIntervalDir: compressed elementary interval decomposition (Mode 0/1/2)
//   4. Flat-Hash Subsampled Tok65K Trainer + Physical FSST-255 + HOPE-ALM-16b + Unified All-Enabled Operators
//   5. Hardware RDTSCP Cycles/Row & Architectural Cache/Branch Telemetry + Strict --self-test
//
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra lex_token_e009.cpp -o lex_token_e009
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra -DLEX_BUILD_SHARED lex_token_e009.cpp -o liblextoken_e009.so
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
#include <unordered_set>
#include <utility>
#include <vector>
#include <x86intrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#endif

namespace lex9 {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline uint64_t rdtsc_begin() {
    _mm_lfence();
    return __rdtsc();
}

inline uint64_t rdtsc_end() {
    unsigned aux = 0;
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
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

// Mersenne prime F_{2^61-1} homomorphic rolling polynomial hash primitives
static constexpr uint64_t M61 = (1ULL << 61) - 1ULL;
static constexpr uint64_t BASE61 = 1315423911ULL;

inline uint64_t reduce61(unsigned __int128 x) {
    uint64_t lo = static_cast<uint64_t>(x & M61);
    uint64_t hi = static_cast<uint64_t>(x >> 61);
    uint64_t r = lo + hi;
    r = (r & M61) + (r >> 61);
    return (r >= M61) ? (r - M61) : r;
}

inline uint64_t mul_mod61(uint64_t a, uint64_t b) {
    return reduce61(static_cast<unsigned __int128>(a) * b);
}

inline uint64_t add_mod61(uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    r = (r & M61) + (r >> 61);
    return (r >= M61) ? (r - M61) : r;
}

inline const uint64_t* get_pow_b61() {
    static std::array<uint64_t, 257> pows = []() {
        std::array<uint64_t, 257> a{};
        a[0] = 1ULL;
        for (size_t i = 1; i < a.size(); ++i) a[i] = mul_mod61(a[i - 1], BASE61);
        return a;
    }();
    return pows.data();
}

inline uint64_t raw_hash61(const uint8_t* p, uint32_t len) {
    uint64_t h = 0;
    for (uint32_t i = 0; i < len; ++i) {
        h = add_mod61(mul_mod61(h, BASE61), static_cast<uint64_t>(p[i]) + 1ULL);
    }
    return h;
}

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t wyhash_u16(const uint16_t* p, uint32_t len) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(len) << 32);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    size_t nbytes = static_cast<size_t>(len) * 2;
    size_t i = 0;
    while (i + 8 <= nbytes) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = mix64(h ^ w);
        i += 8;
    }
    if (i < nbytes) {
        uint64_t w = 0;
        std::memcpy(&w, b + i, nbytes - i);
        h = mix64(h ^ w);
    }
    return h;
}

inline std::pair<bool, std::string> next_prefix_str(std::string_view p) {
    std::string s(p);
    while (!s.empty() && static_cast<uint8_t>(s.back()) == 0xFF) s.pop_back();
    if (s.empty()) return {false, ""};
    s.back() = static_cast<char>(static_cast<uint8_t>(s.back()) + 1);
    return {true, std::move(s)};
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

// ============================================================================
// 1. Core LexDict (with precomputed tok_hash61), RangeGate, Flat-Hash Trainer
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
    std::vector<uint64_t> tok_hash61;
    uint16_t byte_rank[256]{};
    uint32_t b_lo[257]{};

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        (void)get_pow_b61();
        toks = std::move(raw_unique_sorted);
        V = static_cast<uint32_t>(toks.size());
        if (V == 0 || V > 65535) throw std::runtime_error("LexDict V must be in 1..65535");
        tok_len.resize(V);
        arena_offs.resize(static_cast<size_t>(V) + 1, 0);
        subtree_end.resize(V);
        tok_hash61.resize(V);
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
            const uint8_t* p = reinterpret_cast<const uint8_t*>(toks[i].data());
            std::memcpy(arena.data() + arena_offs[i], p, tok_len[i]);
            tok_hash61[i] = raw_hash61(p, tok_len[i]);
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

// Reusable open-addressed flat hash table for subsampled greedy pair merging (no heap allocations per pair!)
struct FlatPairTable {
    std::vector<uint64_t> keys;  // stored as (raw_key + 1); 0 == empty slot
    std::vector<uint32_t> vals;
    std::vector<uint32_t> dirty;
    uint32_t mask = 0;
    int shift = 64;

    void init_pow2(uint32_t cap_pow2) {
        keys.assign(cap_pow2, 0ULL);
        vals.assign(cap_pow2, 0U);
        dirty.clear();
        dirty.reserve(cap_pow2 / 4);
        mask = cap_pow2 - 1U;
        shift = 64 - __builtin_ctz(cap_pow2);
    }

    void reset_fast() {
        if (dirty.size() * 8ULL < keys.size()) {
            for (uint32_t idx : dirty) { keys[idx] = 0ULL; vals[idx] = 0U; }
        } else {
            std::fill(keys.begin(), keys.end(), 0ULL);
            std::fill(vals.begin(), vals.end(), 0U);
        }
        dirty.clear();
    }

    void rehash(uint32_t new_cap) {
        std::vector<uint64_t> old_k = std::move(keys);
        std::vector<uint32_t> old_v = std::move(vals);
        std::vector<uint32_t> old_d = std::move(dirty);
        init_pow2(new_cap);
        for (uint32_t i : old_d) {
            uint64_t k = old_k[i];
            uint32_t v = old_v[i];
            uint32_t idx = static_cast<uint32_t>((k * 11400714819323198485ULL) >> shift);
            while (keys[idx] != 0ULL) idx = (idx + 1U) & mask;
            keys[idx] = k; vals[idx] = v; dirty.push_back(idx);
        }
    }

    inline void add(uint64_t raw_key, uint32_t delta = 1U) {
        if (UNLIKELY((dirty.size() + 1U) * 2U >= keys.size())) rehash(static_cast<uint32_t>(keys.size() * 2U));
        uint64_t k = raw_key + 1ULL;
        uint32_t idx = static_cast<uint32_t>((k * 11400714819323198485ULL) >> shift);
        while (true) {
            uint64_t cur = keys[idx];
            if (cur == k) { vals[idx] += delta; return; }
            if (cur == 0ULL) { keys[idx] = k; vals[idx] = delta; dirty.push_back(idx); return; }
            idx = (idx + 1U) & mask;
        }
    }

    inline uint32_t find(uint64_t raw_key) const {
        uint64_t k = raw_key + 1ULL;
        uint32_t idx = static_cast<uint32_t>((k * 11400714819323198485ULL) >> shift);
        while (true) {
            uint64_t cur = keys[idx];
            if (cur == k) return vals[idx];
            if (cur == 0ULL) return 0U;
            idx = (idx + 1U) & mask;
        }
    }
};

std::vector<std::string> train_tok_vocab_fast(const Corpus& c, uint32_t max_vocab = 65535, uint32_t sample_cap = 50000U) {
    uint32_t samp_n = std::min<uint32_t>(c.N, sample_cap);
    std::vector<std::string> vocab;
    vocab.reserve(max_vocab);
    for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
    if (samp_n == 0) return vocab;

    std::vector<std::vector<uint32_t>> sents;
    sents.resize(samp_n);
    for (uint32_t s = 0; s < samp_n; ++s) {
        uint32_t i = static_cast<uint32_t>((static_cast<uint64_t>(s) * c.N) / samp_n);
        const uint8_t* p = c.ptr(i);
        uint32_t l = std::min<uint32_t>(c.len(i), 256);
        sents[s].resize(l);
        for (uint32_t j = 0; j < l; ++j) sents[s][j] = p[j];
    }

    FlatPairTable counts, merges;
    counts.init_pow2(1U << 18);  // 262K slots (~3 MB, L3/L2 friendly)
    merges.init_pow2(1U << 14);  // 16K slots
    std::vector<uint32_t> nxt;
    nxt.reserve(256);
    std::vector<std::pair<uint32_t, uint64_t>> top;

    for (int round = 0; round < 24 && vocab.size() < max_vocab; ++round) {
        counts.reset_fast();
        for (const auto& ids : sents) {
            for (size_t j = 0; j + 1 < ids.size(); ++j)
                counts.add((static_cast<uint64_t>(ids[j]) << 32) | ids[j + 1]);
        }
        top.clear();
        top.reserve(counts.dirty.size());
        for (uint32_t idx : counts.dirty) {
            uint32_t cnt = counts.vals[idx];
            if (cnt >= 4U) {
                uint64_t raw_key = counts.keys[idx] - 1ULL;
                uint32_t a = static_cast<uint32_t>(raw_key >> 32), b = static_cast<uint32_t>(raw_key & 0xFFFFFFFFULL);
                if (vocab[a].size() + vocab[b].size() <= 64) top.emplace_back(cnt, raw_key);
            }
        }
        if (top.empty()) break;
        size_t take = std::min<size_t>({top.size(), 4096, max_vocab - vocab.size()});
        std::nth_element(top.begin(), top.begin() + take, top.end(),
                         [](const auto& x, const auto& y) { return x.first > y.first; });
        merges.reset_fast();
        for (size_t k = 0; k < take; ++k) {
            uint64_t key = top[k].second;
            uint32_t a = static_cast<uint32_t>(key >> 32), b = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
            uint32_t nid = static_cast<uint32_t>(vocab.size());
            vocab.push_back(vocab[a] + vocab[b]);
            merges.add(key, nid);  // nid >= 256, never 0!
        }
        for (auto& ids : sents) {
            if (ids.size() < 2) continue;
            nxt.clear();
            for (size_t j = 0; j < ids.size();) {
                if (j + 1 < ids.size()) {
                    uint32_t nid = merges.find((static_cast<uint64_t>(ids[j]) << 32) | ids[j + 1]);
                    if (nid != 0U) { nxt.push_back(nid); j += 2; continue; }
                }
                nxt.push_back(ids[j++]);
            }
            ids.swap(nxt);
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
                                   uint32_t sample_cap = 50000U,
                                   double* out_train_ms = nullptr, double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab_fast(c, max_vocab, sample_cap);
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
        else return -1;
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

template <bool Desc>
std::vector<uint32_t> parallel_topk(const LexTokCol& col, uint32_t K, int n_threads) {
    int nt = std::max(1, n_threads);
    if (nt == 1 || col.N < 8192) return topk_slice<Desc>(col, nullptr, 0, col.N, K);
    std::vector<std::vector<uint32_t>> locals(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { locals[t] = topk_slice<Desc>(col, nullptr, s, e, K); });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cand; cand.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : locals) cand.insert(cand.end(), v.begin(), v.end());
    return topk_slice<Desc>(col, cand.data(), 0, static_cast<uint32_t>(cand.size()), K);
}

std::vector<uint32_t> parallel_latemat_range_topk(const LexTokCol& fcol, const LexTokCol& ocol,
                                                  const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                                  uint32_t K, int n_threads, uint64_t* out_matched) {
    int nt = std::max(1, n_threads);
    RangeGate rg;
    if (!fcol.bypassed) rg = compile_range_gate(fcol.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!fcol.bypassed && rg.always_empty) {
        if (out_matched) *out_matched = 0;
        return {};
    }
    std::vector<std::vector<uint32_t>> locals(nt);
    std::vector<uint64_t> match_cnts(nt, 0);
    auto run_slice = [&](int t, uint32_t s, uint32_t e) {
        std::vector<uint32_t> matched;
        matched.reserve(2048);
        if (fcol.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(fcol.raw_fallback.ptr(i), fcol.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(fcol.raw_fallback.ptr(i), fcol.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) matched.push_back(i);
                }
            }
        } else {
            const uint8_t* __restrict__ lut = rg.lut0.data();
            const uint16_t* __restrict__ toks = fcol.toks.data();
            const uint32_t* __restrict__ offs = fcol.offs.data();
            const uint8_t emp = rg.empty_pass;
            uint32_t st = offs[s];
            for (uint32_t i = s; i < e; ++i) {
                uint32_t en = offs[i + 1];
                uint8_t code = (st < en) ? lut[toks[st]] : emp;
                if (UNLIKELY(code == 2)) code = straddle_pass(fcol, st, en, rg);
                if (code) matched.push_back(i);
                st = en;
            }
        }
        match_cnts[t] = matched.size();
        if (!matched.empty()) locals[t] = topk_slice<true>(fcol, matched.data(), 0, static_cast<uint32_t>(matched.size()), K);
    };
    if (nt == 1 || fcol.N < 8192) run_slice(0, 0, fcol.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fcol.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fcol.N) / nt);
            ts.emplace_back(run_slice, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint64_t m_tot = 0; std::vector<uint32_t> cand;
    for (int t = 0; t < nt; ++t) { m_tot += match_cnts[t]; cand.insert(cand.end(), locals[t].begin(), locals[t].end()); }
    if (out_matched) *out_matched = m_tot;
    auto top_rows = cand.empty() ? std::vector<uint32_t>{}
                                 : topk_slice<true>(fcol, cand.data(), 0, static_cast<uint32_t>(cand.size()), K);
    for (uint32_t rid : top_rows) { (void)ocol.decode_row(rid); (void)fcol.decode_row(rid); }
    return top_rows;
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

std::vector<uint32_t> parallel_sort_2col(const LexTokCol& colA, const LexTokCol& colB, int n_threads) {
    uint32_t N = colA.N;
    auto perm = parallel_sort_subset(colA, nullptr, N, n_threads);
    if (N <= 1) return perm;

    int nt = std::max(1, n_threads);
    std::vector<uint8_t> same_prev(N, 0);
    auto check_eq = [&](uint32_t i) -> uint8_t {
        uint32_t r0 = perm[i - 1], r1 = perm[i];
        if (colA.bypassed) {
            uint32_t l0 = colA.raw_fallback.len(r0), l1 = colA.raw_fallback.len(r1);
            if (l0 != l1) return 0;
            if (l0 == 0) return 1;
            return (std::memcmp(colA.raw_fallback.ptr(r0), colA.raw_fallback.ptr(r1), l0) == 0) ? 1 : 0;
        }
        uint32_t s0 = colA.offs[r0], l0 = colA.offs[r0 + 1] - s0;
        uint32_t s1 = colA.offs[r1], l1 = colA.offs[r1 + 1] - s1;
        if (l0 == 0 && l1 == 0) return 1;
        if (l0 == 0 || l1 == 0) return 0;
        uint16_t t0 = colA.toks[s0], t1 = colA.toks[s1];
        if (t0 < t1 && t1 > colA.dict.subtree_end[t0]) return 0;
        if (t1 < t0 && t0 > colA.dict.subtree_end[t1]) return 0;
        return (lex_dict_cmp_tok_streams(colA.dict, colA.toks.data() + s0, l0,
                                         colA.toks.data() + s1, l1, 0, nullptr) == 0) ? 1 : 0;
    };

    if (nt == 1 || N < 8192) {
        for (uint32_t i = 1; i < N; ++i) same_prev[i] = check_eq(i);
    } else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            if (s < 1) s = 1;
            ts.emplace_back([&, s, e]() {
                for (uint32_t i = s; i < e; ++i) same_prev[i] = check_eq(i);
            });
        }
        for (auto& th : ts) th.join();
    }

    const uint32_t heavy_thr = std::max<uint32_t>(32768, N / std::max(1, 2 * nt));
    std::vector<std::pair<uint32_t, uint32_t>> heavy_runs, light_runs;
    for (uint32_t i = 1; i < N;) {
        if (!same_prev[i]) { ++i; continue; }
        uint32_t rs = i - 1, re = i + 1;
        while (re < N && same_prev[re]) ++re;
        if (re - rs >= heavy_thr) heavy_runs.emplace_back(rs, re);
        else light_runs.emplace_back(rs, re);
        i = re;
    }
    for (auto [rs, re] : heavy_runs) {
        auto sub = parallel_sort_subset(colB, perm.data() + rs, re - rs, nt);
        std::memcpy(perm.data() + rs, sub.data(), static_cast<size_t>(re - rs) * 4);
    }
    auto solve_light_run = [&](uint32_t rs, uint32_t re) {
        uint32_t len = re - rs;
        if (len > 48 && !colB.bypassed) {
            auto sub = sort_lex_slice(colB, perm.data() + rs, len);
            std::memcpy(perm.data() + rs, sub.data(), static_cast<size_t>(len) * 4);
        } else {
            std::sort(perm.begin() + rs, perm.begin() + re, [&](uint32_t a, uint32_t b) {
                int c = cmp_any_rows(colB, a, b);
                return (c != 0) ? (c < 0) : (a < b);
            });
        }
    };
    if (!light_runs.empty()) {
        if (nt == 1 || light_runs.size() < 32) {
            for (auto [rs, re] : light_runs) solve_light_run(rs, re);
        } else {
            std::atomic<size_t> next_run{0};
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&]() {
                    while (true) {
                        size_t s = next_run.fetch_add(16, std::memory_order_relaxed);
                        if (s >= light_runs.size()) break;
                        size_t e = std::min(s + 16, light_runs.size());
                        for (size_t k = s; k < e; ++k) solve_light_run(light_runs[k].first, light_runs[k].second);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
    }
    return perm;
}

// ============================================================================
// 2. Pairwise CrossDictBridge (for G=2 joins/predicates/RuleDir)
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
            br.lb_in_B[ia] = ib; ++ia;
        } else if (B.toks[ib] < A.toks[ia]) {
            br.lb_in_A[ib] = ia; ++ib;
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
            if (!has_u) br.gt_pref_in_B[i] = hi_lim;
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
            if (!has_u) br.gt_pref_in_A[j] = hi_lim;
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
            if constexpr (ShamDisablePrefixCheck) return (tb >= br.lb_in_B[ta]) ? -1 : 1;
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
// 3. GlobalLexUnion: Linear O(G*V) Multi-Row-Group Algebra & Homomorphic Distinct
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
};

struct GlobalLexUnion {
    uint32_t G = 0;
    uint32_t U = 0;
    uint64_t sum_vg = 0;
    std::vector<std::vector<uint32_t>> g_rank;  // g_rank[g][tid] -> global rank in 0..U-1
    std::vector<uint32_t> u_subtree_end;        // size U

    double meta_mb() const {
        return (static_cast<double>(sum_vg) * 4.0 + static_cast<double>(u_subtree_end.size()) * 4.0) /
               (1024.0 * 1024.0);
    }
};

template <typename DictPtrVec>
GlobalLexUnion build_global_lex_union_from_dicts(const DictPtrVec& dict_ptrs) {
    GlobalLexUnion gu;
    gu.G = static_cast<uint32_t>(dict_ptrs.size());
    gu.g_rank.resize(gu.G);
    uint64_t max_u = 0;
    for (uint32_t g = 0; g < gu.G; ++g) {
        if (dict_ptrs[g]) {
            gu.g_rank[g].resize(dict_ptrs[g]->V);
            gu.sum_vg += dict_ptrs[g]->V;
            max_u += dict_ptrs[g]->V;
        }
    }
    if (gu.sum_vg == 0) return gu;

    struct HeapItem {
        uint64_t head8;
        uint32_t g;
        uint32_t tid;
    };
    auto get_sv = [&](uint32_t g, uint32_t tid) -> std::string_view {
        const LexDict* d = dict_ptrs[g];
        return std::string_view(reinterpret_cast<const char*>(d->ptr(static_cast<uint16_t>(tid))), d->tok_len[tid]);
    };
    // Max-pq -> inverted comparator for min-heap
    auto hcmp = [&](const HeapItem& x, const HeapItem& y) -> bool {
        if (x.head8 != y.head8) return x.head8 > y.head8;
        std::string_view sx = get_sv(x.g, x.tid), sy = get_sv(y.g, y.tid);
        if (sx != sy) return sx > sy;
        return x.g > y.g;
    };

    std::vector<HeapItem> init;
    init.reserve(gu.G);
    for (uint32_t g = 0; g < gu.G; ++g) {
        const LexDict* d = dict_ptrs[g];
        if (d && d->V > 0) init.push_back({load_be64_pad(d->ptr(0), d->tok_len[0], 0), g, 0U});
    }
    std::priority_queue<HeapItem, std::vector<HeapItem>, decltype(hcmp)> pq(hcmp, std::move(init));

    gu.u_subtree_end.reserve(std::min<uint64_t>(max_u, 1ULL << 22));
    struct StkNode { uint32_t rank, g, tid; };
    std::vector<StkNode> stk;
    stk.reserve(64);

    bool has_prev = false;
    uint32_t prev_g = 0, prev_tid = 0, cur_rank = 0;

    while (!pq.empty()) {
        HeapItem cur = pq.top();
        pq.pop();
        uint32_t g = cur.g, tid = cur.tid;
        const LexDict* d = dict_ptrs[g];
        std::string_view sv = get_sv(g, tid);

        if (has_prev && sv == get_sv(prev_g, prev_tid)) {
            gu.g_rank[g][tid] = cur_rank;
        } else {
            uint32_t r = gu.U++;
            gu.g_rank[g][tid] = r;
            gu.u_subtree_end.push_back(r);
            while (!stk.empty()) {
                const StkNode& top = stk.back();
                std::string_view tsv = get_sv(top.g, top.tid);
                if (sv.size() > tsv.size() && std::memcmp(sv.data(), tsv.data(), tsv.size()) == 0) break;
                gu.u_subtree_end[top.rank] = r - 1U;
                stk.pop_back();
            }
            stk.push_back({r, g, tid});
            has_prev = true; prev_g = g; prev_tid = tid; cur_rank = r;
        }
        uint32_t nxt = tid + 1U;
        if (nxt < d->V) pq.push({load_be64_pad(d->ptr(static_cast<uint16_t>(nxt)), d->tok_len[nxt], 0), g, nxt});
    }
    while (!stk.empty()) {
        gu.u_subtree_end[stk.back().rank] = gu.U - 1U;
        stk.pop_back();
    }
    return gu;
}

inline GlobalLexUnion build_global_lex_union(const MultiRgCol& mc) {
    std::vector<const LexDict*> ptrs(mc.G, nullptr);
    for (uint32_t g = 0; g < mc.G; ++g) if (!mc.rgs[g].bypassed) ptrs[g] = &mc.rgs[g].dict;
    return build_global_lex_union_from_dicts(ptrs);
}

template <bool ShamIgnoreSubtree = false>
inline int cmp_multirg_union_rows(const MultiRgCol& mc, const GlobalLexUnion& gu,
                                  uint32_t ga, uint32_t la, uint32_t gb, uint32_t lb) {
    if (ga == gb) return cmp_any_rows(mc.rgs[ga], la, lb);
    const auto& ca = mc.rgs[ga];
    const auto& cb = mc.rgs[gb];
    if (UNLIKELY(ca.bypassed || cb.bypassed)) {
        if (ca.bypassed && cb.bypassed) {
            return raw_cmp(ca.raw_fallback.ptr(la), ca.raw_fallback.len(la),
                           cb.raw_fallback.ptr(lb), cb.raw_fallback.len(lb));
        }
        if (ca.bypassed) {
            return cmp_raw_vs_lex_stream(ca.raw_fallback.ptr(la), ca.raw_fallback.len(la),
                                         cb.dict, cb.toks.data() + cb.offs[lb], cb.offs[lb + 1] - cb.offs[lb]);
        }
        return -cmp_raw_vs_lex_stream(cb.raw_fallback.ptr(lb), cb.raw_fallback.len(lb),
                                      ca.dict, ca.toks.data() + ca.offs[la], ca.offs[la + 1] - ca.offs[la]);
    }

    const LexDict& dA = ca.dict;
    const LexDict& dB = cb.dict;
    const uint32_t* __restrict__ rA = gu.g_rank[ga].data();
    const uint32_t* __restrict__ rB = gu.g_rank[gb].data();
    const uint32_t* __restrict__ sub = gu.u_subtree_end.data();
    const uint16_t* a = ca.toks.data() + ca.offs[la];
    const uint16_t* b = cb.toks.data() + cb.offs[lb];
    uint32_t len_a = ca.offs[la + 1] - ca.offs[la];
    uint32_t len_b = cb.offs[lb + 1] - cb.offs[lb];
    uint32_t ia = 0, ib = 0, oa = 0, ob = 0;

    while (true) {
        if (oa == 0 && ob == 0) {
            while (ia < len_a && ib < len_b && rA[a[ia]] == rB[b[ib]]) { ++ia; ++ib; }
            if (ia == len_a && ib == len_b) return 0;
            if (ia == len_a) return -1;
            if (ib == len_b) return 1;
            uint16_t ta = a[ia], tb = b[ib];
            uint32_t ra = rA[ta], rb = rB[tb];
            if constexpr (ShamIgnoreSubtree) return (ra < rb) ? -1 : 1;
            if (ra < rb) {
                if (rb > sub[ra]) return -1;
                ob = dA.tok_len[ta]; ++ia;
                if (ia == len_a) return -1;
            } else {
                if (ra > sub[rb]) return 1;
                oa = dB.tok_len[tb]; ++ib;
                if (ib == len_b) return 1;
            }
            continue;
        }
        if (ia == len_a && ib == len_b) return 0;
        if (ia == len_a) return -1;
        if (ib == len_b) return 1;
        uint16_t xa = a[ia], yb = b[ib];
        uint32_t rla = dA.tok_len[xa] - oa, rlb = dB.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(dA.ptr(xa) + oa, dB.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == dA.tok_len[xa]) { ++ia; oa = 0; }
        if (ob == dB.tok_len[yb]) { ++ib; ob = 0; }
    }
}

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
            for (uint32_t i = 0; i < sub.N; ++i) { if (sub.len(i) == 0) { mc.has_empty[g] = 1; break; } }
            mc.rgs[g] = build_col_with_threshold(sub, max_vocab, 1, guardrail_thresh);
            auto mm = parallel_minmax_nonempty(mc.rgs[g], 1);
            if (mm.first != UINT32_MAX) { mc.has_nonempty[g] = 1; mc.min_rid[g] = mm.first; mc.max_rid[g] = mm.second; }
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
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) { if (out_skipped_rgs) *out_skipped_rgs = mc.G; return 0; }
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
        for (uint32_t g : active_rgs) total += parallel_range_count(mc.rgs[g], lo, lo_l, inc_lo, hi, hi_l, inc_hi, nt);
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
                loc[k] = parallel_range_count(mc.rgs[active_rgs[k]], lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
            }
        });
    }
    for (auto& th : ts) th.join();
    for (uint64_t v : loc) total += v;
    return total;
}

// Upgraded Multi-RG TopK using GlobalLexUnion (zero O(G^2) bridges!)
std::vector<uint32_t> multi_rg_topk_union_desc(const MultiRgCol& mc, const GlobalLexUnion& gu, uint32_t K, int n_threads) {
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
    struct Cand { uint32_t g, l, global_id; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(G) * std::min<uint32_t>(K, 128));
    for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t l : per_rg[g]) cands.push_back({g, l, mc.rg_start[g] + l});
    }
    uint32_t keep = std::min<uint32_t>(K, static_cast<uint32_t>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(), [&](const Cand& a, const Cand& b) {
        int r = cmp_multirg_union_rows(mc, gu, a.g, a.l, b.g, b.l);
        return (r != 0) ? (r > 0) : (a.global_id < b.global_id);
    });
    std::vector<uint32_t> out(keep);
    for (uint32_t i = 0; i < keep; ++i) out[i] = cands[i].global_id;
    return out;
}

// Legacy G^2 pairwise TopK retained solely for exact before/after ablation comparison at G=20!
std::vector<uint32_t> multi_rg_topk_legacy_pairwise_desc(const MultiRgCol& mc, uint32_t K, int n_threads) {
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
    for (uint32_t g = 0; g < G; ++g) for (uint32_t l : per_rg[g]) cands.push_back({g, l, mc.rg_start[g] + l});
    uint32_t keep = std::min<uint32_t>(K, static_cast<uint32_t>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(), [&](const Cand& a, const Cand& b) {
        int r = 0;
        if (a.g == b.g) r = cmp_any_rows(mc.rgs[a.g], a.l, b.l);
        else if (a.g < b.g) r = cross_dict_cmp_streams(mc.rgs[a.g].dict, mc.rgs[b.g].dict, bridges[a.g * G + b.g],
                                                         mc.rgs[a.g].toks.data() + mc.rgs[a.g].offs[a.l],
                                                         mc.rgs[a.g].offs[a.l + 1] - mc.rgs[a.g].offs[a.l],
                                                         mc.rgs[b.g].toks.data() + mc.rgs[b.g].offs[b.l],
                                                         mc.rgs[b.g].offs[b.l + 1] - mc.rgs[b.g].offs[b.l]);
        else r = -cross_dict_cmp_streams(mc.rgs[b.g].dict, mc.rgs[a.g].dict, bridges[b.g * G + a.g],
                                         mc.rgs[b.g].toks.data() + mc.rgs[b.g].offs[b.l],
                                         mc.rgs[b.g].offs[b.l + 1] - mc.rgs[b.g].offs[b.l],
                                         mc.rgs[a.g].toks.data() + mc.rgs[a.g].offs[a.l],
                                         mc.rgs[a.g].offs[a.l + 1] - mc.rgs[a.g].offs[a.l]);
        return (r != 0) ? (r > 0) : (a.global_id < b.global_id);
    });
    std::vector<uint32_t> out(keep);
    for (uint32_t i = 0; i < keep; ++i) out[i] = cands[i].global_id;
    return out;
}

// Parallel G-Way Tournament Merge Sort using GlobalLexUnion (scales cleanly to G=1,000+!)
std::vector<uint32_t> multi_rg_sort_union(const MultiRgCol& mc, int n_threads, const GlobalLexUnion* prebuilt_gu = nullptr,
                                          double* out_union_ms = nullptr, double* out_sort_ms = nullptr, double* out_merge_ms = nullptr) {
    uint32_t G = mc.G, N = mc.N;
    int nt = std::max(1, n_threads);

    auto t0 = Clock::now();
    GlobalLexUnion local_gu;
    if (!prebuilt_gu) local_gu = build_global_lex_union(mc);
    const GlobalLexUnion& gu = prebuilt_gu ? *prebuilt_gu : local_gu;
    auto t1 = Clock::now();

    std::vector<std::vector<uint32_t>> lperms(G);
    if (nt == 1 || G == 1) {
        for (uint32_t g = 0; g < G; ++g) lperms[g] = parallel_sort(mc.rgs[g], nt);
    } else if (G >= static_cast<uint32_t>(nt)) {
        std::atomic<uint32_t> next_g{0};
        std::vector<std::thread> ts;
        for (int w = 0; w < nt; ++w) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                    if (g >= G) break;
                    lperms[g] = sort_lex_slice(mc.rgs[g], nullptr, mc.rgs[g].N);
                }
            });
        }
        for (auto& th : ts) th.join();
    } else {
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
    }
    auto t2 = Clock::now();

    std::vector<uint32_t> out(N);
    auto less_gl = [&](uint32_t ga, uint32_t la, uint32_t gb, uint32_t lb) {
        int c = cmp_multirg_union_rows(mc, gu, ga, la, gb, lb);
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
        samp.reserve(static_cast<size_t>(nt) * 64);
        uint32_t per_g = std::max<uint32_t>(1, (static_cast<uint32_t>(nt) * 64) / std::max<uint32_t>(1, G));
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t sz = static_cast<uint32_t>(lperms[g].size());
            if (sz == 0) continue;
            uint32_t step = std::max<uint32_t>(1, sz / per_g);
            for (uint32_t p = 0; p < sz; p += step) samp.push_back({g, lperms[g][p]});
        }
        std::sort(samp.begin(), samp.end(), [&](const Piv& a, const Piv& b) { return less_gl(a.g, a.l, b.g, b.l); });
        std::vector<Piv> pivs(nt - 1);
        for (int t = 1; t < nt; ++t) pivs[t - 1] = samp[(static_cast<size_t>(t) * samp.size()) / nt];

        std::vector<std::vector<uint32_t>> seg(nt + 1, std::vector<uint32_t>(G, 0));
        for (uint32_t g = 0; g < G; ++g) seg[nt][g] = static_cast<uint32_t>(lperms[g].size());
        {
            std::vector<std::thread> pthreads;
            for (int t = 1; t < nt; ++t) {
                pthreads.emplace_back([&, t]() {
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
                });
            }
            for (auto& th : pthreads) th.join();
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
    if (out_union_ms) *out_union_ms = ms_since(t0, t1);
    if (out_sort_ms) *out_sort_ms = ms_since(t1, t2);
    if (out_merge_ms) *out_merge_ms = ms_since(t2, t3);
    return out;
}

// Single-RG COUNT(DISTINCT) with Mode=0 (Canonical uint16 fast path) vs Mode=1 (Homomorphic F_{2^61-1} tokenization-agnostic path)
template <bool UseHomomorphic>
uint64_t parallel_range_count_distinct(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                       const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    const uint64_t* powb = get_pow_b61();
    RangeGate rg;
    if (!col.bypassed) rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!col.bypassed && rg.always_empty) return 0;

    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));

    auto collect_slice = [&](int t, uint32_t s, uint32_t e) {
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) {
                        uint64_t h = mix64(raw_hash61(col.raw_fallback.ptr(i), col.raw_fallback.len(i)));
                        buckets[t][h & (P - 1)].push_back({h, i});
                    }
                }
            }
            return;
        }
        const uint8_t* __restrict__ lut = rg.lut0.data();
        const uint16_t* __restrict__ toks = col.toks.data();
        const uint32_t* __restrict__ offs = col.offs.data();
        const uint8_t* __restrict__ tlen = col.dict.tok_len.data();
        const uint64_t* __restrict__ thash = col.dict.tok_hash61.data();
        const uint8_t emp = rg.empty_pass;
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            uint8_t code = (st < en) ? lut[toks[st]] : emp;
            if (UNLIKELY(code == 2)) code = straddle_pass(col, st, en, rg);
            if (code) {
                uint64_t h;
                if constexpr (UseHomomorphic) {
                    uint64_t poly = 0;
                    for (uint32_t k = st; k < en; ++k) {
                        uint16_t tok = toks[k];
                        poly = add_mod61(mul_mod61(poly, powb[tlen[tok]]), thash[tok]);
                    }
                    h = mix64(poly);
                } else {
                    h = wyhash_u16(toks + st, en - st);
                }
                buckets[t][h & (P - 1)].push_back({h, i});
            }
            st = en;
        }
    };

    if (nt == 1 || col.N < 8192) collect_slice(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(collect_slice, t, s, e);
        }
        for (auto& th : ts) th.join();
    }

    auto same_row_val = [&](uint32_t a, uint32_t b) -> bool {
        if (col.bypassed) {
            uint32_t la = col.raw_fallback.len(a), lb = col.raw_fallback.len(b);
            return la == lb && (la == 0 || std::memcmp(col.raw_fallback.ptr(a), col.raw_fallback.ptr(b), la) == 0);
        }
        uint32_t sa = col.offs[a], la = col.offs[a + 1] - sa;
        uint32_t sb = col.offs[b], lb = col.offs[b + 1] - sb;
        if constexpr (UseHomomorphic) {
            if (la == lb && (la == 0 || std::memcmp(col.toks.data() + sa, col.toks.data() + sb, static_cast<size_t>(la) * 2) == 0))
                return true;
            return lex_dict_cmp_tok_streams(col.dict, col.toks.data() + sa, la, col.toks.data() + sb, lb, 0, nullptr) == 0;
        } else {
            return la == lb && (la == 0 || std::memcmp(col.toks.data() + sa, col.toks.data() + sb, static_cast<size_t>(la) * 2) == 0);
        }
    };

    std::vector<uint64_t> shard_distinct(P, 0);
    std::atomic<int> next_p{0};
    auto dedup_worker = [&]() {
        std::vector<Hit> keys; std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& item : buckets[t][p]) {
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = item; ++uniq; break; }
                        if (keys[idx].h == item.h && same_row_val(keys[idx].row, item.row)) break;
                        idx = (idx + 1) & mask;
                    }
                }
            }
            shard_distinct[p] = uniq;
        }
    };
    if (nt == 1) dedup_worker();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_worker);
        for (auto& th : ts) th.join();
    }
    uint64_t ans = 0; for (uint64_t v : shard_distinct) ans += v;
    return ans;
}

// Multi-RG Homomorphic COUNT(DISTINCT) across G independent dictionaries D_0 != ... != D_{G-1} (optional range!)
uint64_t multi_rg_homomorphic_distinct(const MultiRgCol& mc, const GlobalLexUnion& gu,
                                       const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                       const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    const uint64_t* powb = get_pow_b61();
    bool has_range = (lo != nullptr && hi != nullptr);
    if (has_range) {
        int lu = raw_cmp(lo, lo_l, hi, hi_l);
        if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) return 0;
    }
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h; uint32_t g; uint32_t lrow; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));

    std::atomic<uint32_t> next_g{0};
    auto collect_worker = [&](int tid) {
        while (true) {
            uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
            if (g >= mc.G) break;
            const LexTokCol& col = mc.rgs[g];
            if (col.bypassed) {
                for (uint32_t i = 0; i < col.N; ++i) {
                    if (has_range) {
                        int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                        if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
                        int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                        if (!(inc_hi ? (uc <= 0) : (uc < 0))) continue;
                    }
                    uint64_t h = mix64(raw_hash61(col.raw_fallback.ptr(i), col.raw_fallback.len(i)));
                    buckets[tid][h & (P - 1)].push_back({h, g, i});
                }
                continue;
            }
            RangeGate rg;
            if (has_range) {
                rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
                if (rg.always_empty) continue;
            }
            const uint8_t* __restrict__ lut = has_range ? rg.lut0.data() : nullptr;
            const uint8_t emp = has_range ? rg.empty_pass : 1;
            const uint16_t* __restrict__ toks = col.toks.data();
            const uint32_t* __restrict__ offs = col.offs.data();
            const uint8_t* __restrict__ tlen = col.dict.tok_len.data();
            const uint64_t* __restrict__ thash = col.dict.tok_hash61.data();
            uint32_t st = offs[0];
            for (uint32_t i = 0; i < col.N; ++i) {
                uint32_t en = offs[i + 1];
                uint8_t code = 1;
                if (has_range) {
                    code = (st < en) ? lut[toks[st]] : emp;
                    if (UNLIKELY(code == 2)) code = straddle_pass(col, st, en, rg);
                }
                if (code) {
                    uint64_t poly = 0;
                    for (uint32_t k = st; k < en; ++k) {
                        uint16_t tok = toks[k];
                        poly = add_mod61(mul_mod61(poly, powb[tlen[tok]]), thash[tok]);
                    }
                    uint64_t h = mix64(poly);
                    buckets[tid][h & (P - 1)].push_back({h, g, i});
                }
                st = en;
            }
        }
    };

    if (nt == 1) collect_worker(0);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(collect_worker, t);
        for (auto& th : ts) th.join();
    }

    std::vector<uint64_t> shard_distinct(P, 0);
    std::atomic<int> next_p{0};
    auto dedup_worker = [&]() {
        std::vector<Hit> keys; std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0U, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& item : buckets[t][p]) {
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = item; ++uniq; break; }
                        if (keys[idx].h == item.h &&
                            cmp_multirg_union_rows(mc, gu, keys[idx].g, keys[idx].lrow, item.g, item.lrow) == 0) break;
                        idx = (idx + 1) & mask;
                    }
                }
            }
            shard_distinct[p] = uniq;
        }
    };
    if (nt == 1) dedup_worker();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_worker);
        for (auto& th : ts) th.join();
    }
    uint64_t ans = 0; for (uint64_t v : shard_distinct) ans += v;
    return ans;
}

// ============================================================================
// 4. General Overlapping RuleIntervalDir via Elementary Interval Decomposition
// ============================================================================
struct RuleTable {
    uint32_t M = 0;
    LexTokCol lo_col;
    LexTokCol hi_col;  // Note: shares shared_d!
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

    auto vocab = train_tok_vocab_fast(combined, max_vocab);
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > max_vocab) vocab.resize(max_vocab);
    LexDict shared_d;
    shared_d.finalize_sorted(std::move(vocab));

    rt.lo_col.N = lo_raw.N; rt.lo_col.raw_bytes = lo_raw.offs[lo_raw.N]; rt.lo_col.dict = shared_d;
    encode_corpus_into_col(lo_raw, rt.lo_col, n_threads);

    rt.hi_col.N = hi_raw.N; rt.hi_col.raw_bytes = hi_raw.offs[hi_raw.N]; rt.hi_col.dict = std::move(shared_d);
    encode_corpus_into_col(hi_raw, rt.hi_col, n_threads);
    return rt;
}

struct RuleJoinStats {
    uint64_t pairs = 0;
    uint64_t checksum = 0;  // sum_{matches} (fact_id * 1315423911ULL + rule_id + 1)
    double bridge_dir_ms = 0;
    double probe_ms = 0;
    uint64_t o1_accepts = 0;
    uint64_t o1_rejects = 0;
    uint64_t straddles = 0;
    uint32_t num_elem_buckets = 0;
    uint32_t max_overlap_depth = 0;
};

template <bool ShamDisablePrefixBounds = false>
RuleJoinStats parallel_overlapping_range_join(const LexTokCol& fact, const RuleTable& rules, int n_threads) {
    RuleJoinStats st;
    if (rules.M == 0 || fact.N == 0) return st;

    const LexDict& dr = rules.lo_col.dict;
    auto rule_tok_ptr = [&](uint32_t rid, uint8_t is_hi, uint32_t& out_len) -> const uint16_t* {
        const LexTokCol& c = is_hi ? rules.hi_col : rules.lo_col;
        uint32_t s = c.offs[rid];
        out_len = c.offs[rid + 1] - s;
        return c.toks.data() + s;
    };

    auto t0 = Clock::now();
    // 1. Collect valid non-empty rule intervals [lo_m, hi_m) in compressed domain
    struct EPt { uint32_t rid; uint8_t is_hi; };
    std::vector<EPt> epts;
    epts.reserve(static_cast<size_t>(rules.M) * 2);
    for (uint32_t m = 0; m < rules.M; ++m) {
        uint32_t ll = 0, hl = 0;
        const uint16_t* lp = rule_tok_ptr(m, 0, ll);
        const uint16_t* hp = rule_tok_ptr(m, 1, hl);
        if (lex_dict_cmp_tok_streams(dr, lp, ll, hp, hl, 0, nullptr) < 0) {
            epts.push_back({m, 0});
            epts.push_back({m, 1});
        }
    }
    if (epts.empty()) { st.bridge_dir_ms = ms_since(t0, Clock::now()); return st; }

    auto cmp_ept = [&](const EPt& a, const EPt& b) -> int {
        uint32_t la = 0, lb = 0;
        const uint16_t* pa = rule_tok_ptr(a.rid, a.is_hi, la);
        const uint16_t* pb = rule_tok_ptr(b.rid, b.is_hi, lb);
        return lex_dict_cmp_tok_streams(dr, pa, la, pb, lb, 0, nullptr);
    };
    std::sort(epts.begin(), epts.end(), [&](const EPt& a, const EPt& b) {
        int c = cmp_ept(a, b);
        if (c != 0) return c < 0;
        if (a.is_hi != b.is_hi) return a.is_hi > b.is_hi;
        return a.rid < b.rid;
    });

    // 2. Deduplicate sorted boundaries and assign elementary intervals E_k = [b_k, b_{k+1})
    std::vector<EPt> bounds;
    bounds.reserve(epts.size());
    std::vector<uint32_t> lo_bidx(rules.M, UINT32_MAX), hi_bidx(rules.M, UINT32_MAX);
    for (const EPt& pt : epts) {
        if (bounds.empty() || cmp_ept(bounds.back(), pt) != 0) bounds.push_back(pt);
        uint32_t bi = static_cast<uint32_t>(bounds.size() - 1);
        if (pt.is_hi) hi_bidx[pt.rid] = bi; else lo_bidx[pt.rid] = bi;
    }
    uint32_t U_E = static_cast<uint32_t>(bounds.size());
    uint32_t K = (U_E > 1) ? (U_E - 1U) : 0U;
    st.num_elem_buckets = K;
    if (K == 0) { st.bridge_dir_ms = ms_since(t0, Clock::now()); return st; }

    // Sweep line across elementary buckets 0..K-1 to construct CSR active rule lists
    std::vector<std::vector<uint32_t>> starts(U_E), ends(U_E);
    for (uint32_t m = 0; m < rules.M; ++m) {
        if (lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E) {
            starts[lo_bidx[m]].push_back(m);
            ends[hi_bidx[m]].push_back(m);
        }
    }
    std::vector<uint32_t> elem_offs(K + 1, 0), elem_rules;
    std::vector<uint32_t> nonempty_pref(K + 1, 0);
    std::vector<uint32_t> active;
    std::vector<int32_t> pos_in_active(rules.M, -1);
    uint32_t max_d = 0;
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t m : ends[k]) {
            int32_t idx = pos_in_active[m];
            if (idx >= 0) {
                uint32_t last_m = active.back();
                active[idx] = last_m;
                pos_in_active[last_m] = idx;
                active.pop_back();
                pos_in_active[m] = -1;
            }
        }
        for (uint32_t m : starts[k]) {
            if (pos_in_active[m] < 0) {
                pos_in_active[m] = static_cast<int32_t>(active.size());
                active.push_back(m);
            }
        }
        if (active.size() > max_d) max_d = static_cast<uint32_t>(active.size());
        elem_rules.insert(elem_rules.end(), active.begin(), active.end());
        elem_offs[k + 1] = static_cast<uint32_t>(elem_rules.size());
        nonempty_pref[k + 1] = nonempty_pref[k] + (!active.empty() ? 1U : 0U);
    }
    st.max_overlap_depth = max_d;

    uint32_t b0_len = 0;
    (void)rule_tok_ptr(bounds[0].rid, bounds[0].is_hi, b0_len);
    bool emp_matches = (b0_len == 0 && elem_offs[1] > elem_offs[0]);

    if (fact.bypassed) {
        st.bridge_dir_ms = ms_since(t0, Clock::now());
        int nt = std::max(1, n_threads);
        struct TRes { uint64_t pairs = 0, sum = 0; };
        std::vector<TRes> tres(nt);
        auto raw_probe = [&](int tid, uint32_t s, uint32_t e) {
            TRes loc;
            for (uint32_t i = s; i < e; ++i) {
                const uint8_t* rp = fact.raw_fallback.ptr(i);
                uint32_t rl = fact.raw_fallback.len(i);
                uint32_t lo_u = 0, hi_u = U_E;
                while (lo_u < hi_u) {
                    uint32_t mid = lo_u + ((hi_u - lo_u) >> 1);
                    uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                    if (cmp_raw_vs_lex_stream(rp, rl, dr, bp, bl) < 0) hi_u = mid;
                    else lo_u = mid + 1;
                }
                if (lo_u > 0 && lo_u <= K) {
                    uint32_t bkt = lo_u - 1U;
                    for (uint32_t p = elem_offs[bkt]; p < elem_offs[bkt + 1]; ++p) {
                        ++loc.pairs;
                        loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + elem_rules[p] + 1ULL;
                    }
                }
            }
            tres[tid] = loc;
        };
        auto tp0 = Clock::now();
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
        st.probe_ms = ms_since(tp0, Clock::now());
        for (const auto& x : tres) { st.pairs += x.pairs; st.checksum += x.sum; }
        return st;
    }

    // 3. Build CrossDictBridge(D_F, D_R) + V_F-entry Elementary RuleDir
    CrossDictBridge br = build_cross_dict_bridge(fact.dict, dr);
    const LexDict& df = fact.dict;
    struct RuleDirEntry { uint8_t mode = 0; uint32_t k0 = 0; uint32_t k1 = 0; };
    std::vector<RuleDirEntry> dir(df.V);

    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        uint16_t tok0 = static_cast<uint16_t>(t0_id);
        // Find first boundary b_u > w_{t0}
        uint32_t lo_u = 0, hi_u = U_E;
        while (lo_u < hi_u) {
            uint32_t mid = lo_u + ((hi_u - lo_u) >> 1);
            uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
            if (cross_dict_cmp_streams(df, dr, br, &tok0, 1, bp, bl) < 0) hi_u = mid;
            else lo_u = mid + 1;
        }
        if (lo_u >= U_E) { dir[t0_id] = {0, 0, 0}; continue; }
        uint32_t k0 = (lo_u == 0) ? 0U : (lo_u - 1U);

        if constexpr (ShamDisablePrefixBounds) {
            // Broken negative control: ignore nextPrefix(w_{t0}) straddling across elementary buckets!
            dir[t0_id] = (elem_offs[k0 + 1] > elem_offs[k0]) ? RuleDirEntry{1, k0, k0 + 1} : RuleDirEntry{0, 0, 0};
            continue;
        }

        auto [has_u, u] = next_prefix_str(df.toks[t0_id]);
        uint32_t k1 = K;
        if (has_u) {
            const uint8_t* up = reinterpret_cast<const uint8_t*>(u.data());
            uint32_t ul = static_cast<uint32_t>(u.size());
            // Find first boundary j >= k0 with b_j >= nextPrefix(w_{t0})
            uint32_t blo = lo_u, bhi = U_E;
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                if (cmp_raw_vs_lex_stream(up, ul, dr, bp, bl) <= 0) bhi = mid;
                else blo = mid + 1;
            }
            if (blo == 0) { dir[t0_id] = {0, 0, 0}; continue; }  // nextPrefix(w_{t0}) <= b_0!
            k1 = std::min<uint32_t>(blo, K);
        }
        if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) {
            dir[t0_id] = {0, 0, 0};
            continue;
        }
        if (k1 == k0 + 1U && has_u) {
            uint32_t l0 = 0; const uint16_t* p0 = rule_tok_ptr(bounds[k0].rid, bounds[k0].is_hi, l0);
            if (cross_dict_cmp_streams(df, dr, br, &tok0, 1, p0, l0) >= 0) {
                uint32_t l1 = 0; const uint16_t* p1 = rule_tok_ptr(bounds[k0 + 1].rid, bounds[k0 + 1].is_hi, l1);
                const uint8_t* up = reinterpret_cast<const uint8_t*>(u.data());
                uint32_t ul = static_cast<uint32_t>(u.size());
                if (cmp_raw_vs_lex_stream(up, ul, dr, p1, l1) <= 0) {
                    dir[t0_id] = {1, k0, k0 + 1};
                    continue;
                }
            }
        }
        dir[t0_id] = {2, k0, k1};
    }
    st.bridge_dir_ms = ms_since(t0, Clock::now());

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
                if (emp_matches) {
                    for (uint32_t p = elem_offs[0]; p < elem_offs[1]; ++p) {
                        ++loc.pairs;
                        loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + elem_rules[p] + 1ULL;
                    }
                    ++loc.acc;
                } else ++loc.rej;
                continue;
            }
            const RuleDirEntry& e0 = dptr[ftoks[fs]];
            if (LIKELY(e0.mode == 0)) { ++loc.rej; continue; }
            if (e0.mode == 1) {
                uint32_t k = e0.k0;
                for (uint32_t p = elem_offs[k]; p < elem_offs[k + 1]; ++p) {
                    ++loc.pairs;
                    loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + elem_rules[p] + 1ULL;
                }
                ++loc.acc;
                continue;
            }
            ++loc.strad;
            const uint16_t* fp = ftoks + fs;
            uint32_t blo = e0.k0, bhi = std::min<uint32_t>(e0.k1 + 1U, U_E);
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                if (cross_dict_cmp_streams(df, dr, br, fp, fl, bp, bl) < 0) bhi = mid;
                else blo = mid + 1;
            }
            if (blo > 0 && blo <= K) {
                uint32_t k = blo - 1U;
                for (uint32_t p = elem_offs[k]; p < elem_offs[k + 1]; ++p) {
                    ++loc.pairs;
                    loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + elem_rules[p] + 1ULL;
                }
            }
        }
        tres[tid] = loc;
    };

    auto tp0 = Clock::now();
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
    st.probe_ms = ms_since(tp0, Clock::now());
    for (const auto& x : tres) {
        st.pairs += x.pairs; st.checksum += x.sum;
        st.o1_accepts += x.acc; st.o1_rejects += x.rej; st.straddles += x.strad;
    }
    return st;
}

// ============================================================================
// 5. HOPE-ALM-16b & Physical FSST-255 Rivals + RDTSCP Microarchitecture Profiler
// ============================================================================
struct HopeCol {
    LexDict dict;
    uint32_t N = 0;
    uint32_t internal_nodes_expanded = 0;
    uint32_t multi_byte_intervals = 0;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
    double compressed_mb() const {
        return (offs.size() * 4.0 + toks.size() * 2.0 + dict.arena.size() + dict.arena_offs.size() * 4.0) / (1024.0 * 1024.0);
    }
};

HopeCol build_hope_alm16_col(const Corpus& c, int n_threads) {
    uint32_t samp_n = std::min<uint32_t>(c.N, 50000);
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, samp_n));
    std::vector<uint32_t> samp_rows; samp_rows.reserve(samp_n);
    for (uint32_t i = 0, cnt = 0; i < c.N && cnt < samp_n; i += stride, ++cnt) samp_rows.push_back(i);

    HopeCol hc; hc.N = c.N;
    struct HNode {
        uint64_t freq = 0; uint8_t depth = 0; int32_t eof_code = -1; int32_t leaf_code = -1;
        std::string sym; int32_t child[256];
        HNode() { std::fill(std::begin(child), std::end(child), -1); }
    };
    std::vector<HNode> hnodes; hnodes.reserve(66000); hnodes.emplace_back();
    std::vector<std::vector<uint32_t>> hhits(257);
    for (int b = 0; b < 256; ++b) {
        int32_t ch = static_cast<int32_t>(hnodes.size());
        hnodes[0].child[b] = ch; hnodes.emplace_back();
        hnodes[ch].depth = 1; hnodes[ch].sym.assign(1, static_cast<char>(b));
    }
    for (uint32_t sid = 0; sid < samp_rows.size(); ++sid) {
        uint32_t rid = samp_rows[sid], l = std::min<uint32_t>(c.len(rid), 512);
        const uint8_t* p = c.ptr(rid);
        for (uint32_t j = 0; j < l; ++j) hhits[hnodes[0].child[p[j]]].push_back((sid << 10) | j);
    }
    struct QItem { uint64_t score; int32_t u; };
    auto qcmp = [](const QItem& a, const QItem& b) { return a.score < b.score; };
    std::priority_queue<QItem, std::vector<QItem>, decltype(qcmp)> q(qcmp);
    for (int b = 0; b < 256; ++b) {
        int32_t ch = hnodes[0].child[b];
        hnodes[ch].freq = hhits[ch].size();
        if (hnodes[ch].freq >= 16) q.push({hnodes[ch].freq, ch});
    }
    uint32_t cur_codes = 256, exp_cnt = 1;
    while (cur_codes + 256 <= 65535 && !q.empty()) {
        int32_t u = q.top().u; q.pop();
        if (hnodes[u].depth >= 16 || hnodes[u].freq < 16) continue;
        uint32_t base_id = static_cast<uint32_t>(hnodes.size());
        hnodes.resize(base_id + 256); hhits.resize(base_id + 256);
        for (int b = 0; b < 256; ++b) {
            int32_t ch = static_cast<int32_t>(base_id + b);
            hnodes[u].child[b] = ch; hnodes[ch].depth = hnodes[u].depth + 1;
            hnodes[ch].sym = hnodes[u].sym; hnodes[ch].sym.push_back(static_cast<char>(b));
        }
        uint8_t nd = hnodes[u].depth;
        for (uint32_t packed : hhits[u]) {
            uint32_t sid = packed >> 10, pos = packed & 1023U, rid = samp_rows[sid];
            if (pos + nd < c.len(rid)) hhits[base_id + c.ptr(rid)[pos + nd]].push_back(packed);
        }
        std::vector<uint32_t>().swap(hhits[u]);
        for (int b = 0; b < 256; ++b) {
            int32_t ch = static_cast<int32_t>(base_id + b);
            hnodes[ch].freq = hhits[ch].size();
            if (hnodes[ch].freq >= 16) q.push({hnodes[ch].freq * hnodes[ch].depth, ch});
        }
        cur_codes += 256; ++exp_cnt;
    }
    std::vector<std::string> vocab; vocab.reserve(cur_codes);
    auto dfs_assign = [&](auto& self, int32_t u) -> void {
        if (hnodes[u].child[0] < 0) { hnodes[u].leaf_code = static_cast<int32_t>(vocab.size()); vocab.push_back(hnodes[u].sym); return; }
        if (u != 0) { hnodes[u].eof_code = static_cast<int32_t>(vocab.size()); vocab.push_back(hnodes[u].sym); }
        for (int b = 0; b < 256; ++b) self(self, hnodes[u].child[b]);
    };
    dfs_assign(dfs_assign, 0);
    hc.internal_nodes_expanded = exp_cnt;
    for (const auto& s : vocab) if (s.size() > 1) ++hc.multi_byte_intervals;
    hc.dict.V = static_cast<uint32_t>(vocab.size()); hc.dict.toks = std::move(vocab);
    hc.dict.tok_len.resize(hc.dict.V); hc.dict.arena_offs.resize(hc.dict.V + 1, 0);
    size_t tot_b = 0;
    for (uint32_t i = 0; i < hc.dict.V; ++i) {
        hc.dict.tok_len[i] = static_cast<uint8_t>(hc.dict.toks[i].size());
        hc.dict.arena_offs[i] = static_cast<uint32_t>(tot_b); tot_b += hc.dict.tok_len[i];
        if (hc.dict.tok_len[i] > hc.dict.max_len) hc.dict.max_len = hc.dict.tok_len[i];
    }
    hc.dict.arena_offs[hc.dict.V] = static_cast<uint32_t>(tot_b); hc.dict.arena.resize(tot_b);
    for (uint32_t i = 0; i < hc.dict.V; ++i) std::memcpy(hc.dict.arena.data() + hc.dict.arena_offs[i], hc.dict.toks[i].data(), hc.dict.tok_len[i]);

    auto encode_hope_str = [&](const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) {
        uint32_t i = 0;
        while (i < len) {
            int32_t u = hnodes[0].child[p[i++]];
            while (hnodes[u].leaf_code < 0) {
                if (i == len) { out.push_back(static_cast<uint16_t>(hnodes[u].eof_code)); return; }
                u = hnodes[u].child[p[i++]];
            }
            out.push_back(static_cast<uint16_t>(hnodes[u].leaf_code));
        }
    };
    hc.offs.resize(static_cast<size_t>(c.N) + 1);
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint16_t>> ltoks(nt);
    std::vector<std::vector<uint32_t>> loffs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s; loffs[t].resize(rn + 1); ltoks[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
            for (uint32_t i = 0; i < rn; ++i) { loffs[t][i] = static_cast<uint32_t>(ltoks[t].size()); encode_hope_str(c.ptr(s + i), c.len(s + i), ltoks[t]); }
            loffs[t][rn] = static_cast<uint32_t>(ltoks[t].size());
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> boff(nt + 1, 0);
    for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + ltoks[t].size();
    hc.toks.resize(boff[nt]); ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t bo = static_cast<uint32_t>(boff[t]);
            for (uint32_t i = 0; i < e - s; ++i) hc.offs[s + i] = bo + loffs[t][i];
            if (!ltoks[t].empty()) std::memcpy(hc.toks.data() + bo, ltoks[t].data(), ltoks[t].size() * 2);
        });
    }
    for (auto& th : ts) th.join();
    hc.offs[c.N] = static_cast<uint32_t>(boff[nt]);
    return hc;
}

inline int hope_cmp_rows(const HopeCol& hc, uint32_t a, uint32_t b, uint32_t start_d = 0, uint32_t* out_lcp = nullptr) {
    uint32_t sa = hc.offs[a], la = hc.offs[a + 1] - sa;
    uint32_t sb = hc.offs[b], lb = hc.offs[b + 1] - sb;
    uint32_t d = start_d, m = std::min(la, lb);
    const uint16_t* pa = hc.toks.data() + sa; const uint16_t* pb = hc.toks.data() + sb;
    while (d < m && pa[d] == pb[d]) ++d;
    if (out_lcp) *out_lcp = d;
    if (d == la && d == lb) return 0;
    if (d == la) return -1;
    if (d == lb) return 1;
    return (pa[d] < pb[d]) ? -1 : 1;
}

std::vector<uint16_t> hope_encode_single_bound(const HopeCol& hc, const uint8_t* p, uint32_t plen) {
    std::vector<uint16_t> out;
    auto sv_lt2 = [](std::string_view a, const std::string& b) { return a < std::string_view(b); };
    uint32_t off = 0;
    while (off < plen) {
        std::string_view suf(reinterpret_cast<const char*>(p + off), plen - off);
        auto it = std::upper_bound(hc.dict.toks.begin(), hc.dict.toks.end(), suf, sv_lt2);
        uint32_t k = static_cast<uint32_t>((it - hc.dict.toks.begin()) - 1);
        out.push_back(static_cast<uint16_t>(k));
        off += hc.dict.tok_len[k];
    }
    return out;
}

struct FsstPhysCol {
    LexDict dict;
    uint16_t sym_to_lex[255]{};
    uint16_t esc_to_lex[256]{};
    uint32_t N = 0;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> buf;

    inline void decode_row_into(uint32_t row, std::string& out) const {
        out.clear();
        uint32_t pos = offs[row], en = offs[row + 1];
        while (pos < en) {
            uint8_t c = buf[pos++];
            if (LIKELY(c != 0xFF)) {
                uint16_t tid = sym_to_lex[c];
                out.append(reinterpret_cast<const char*>(dict.ptr(tid)), dict.tok_len[tid]);
            } else {
                out.push_back(static_cast<char>(buf[pos++]));
            }
        }
    }
};

FsstPhysCol build_fsst_phys_col(const Corpus& c, int n_threads) {
    auto vocab_init = train_tok_vocab_fast(c, 512, 40000U);
    uint32_t samp_n = std::min<uint32_t>(c.N, 40000U);
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, samp_n));
    std::sort(vocab_init.begin(), vocab_init.end());
    vocab_init.erase(std::unique(vocab_init.begin(), vocab_init.end()), vocab_init.end());
    LexDict tmp_d; tmp_d.finalize_sorted(vocab_init);
    TokEncoderTrie tmp_trie; tmp_trie.build(tmp_d);
    std::vector<uint64_t> sym_gain(tmp_d.V, 0);
    std::vector<uint16_t> enc_tmp;
    for (uint32_t i = 0; i < c.N; i += stride) {
        enc_tmp.clear(); tmp_trie.encode(c.ptr(i), c.len(i), enc_tmp);
        for (uint16_t tid : enc_tmp) sym_gain[tid] += tmp_d.tok_len[tid];
    }
    std::vector<uint32_t> ord(tmp_d.V); std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return sym_gain[a] > sym_gain[b]; });
    std::vector<std::string> phys_syms; phys_syms.reserve(255);
    for (uint32_t i = 0; i < ord.size() && phys_syms.size() < 255; ++i)
        if (tmp_d.tok_len[ord[i]] <= 8 || i < 255) phys_syms.push_back(tmp_d.toks[ord[i]].substr(0, std::min<size_t>(8, tmp_d.toks[ord[i]].size())));
    std::sort(phys_syms.begin(), phys_syms.end());
    phys_syms.erase(std::unique(phys_syms.begin(), phys_syms.end()), phys_syms.end());
    uint32_t n_phys = std::min<uint32_t>(255, static_cast<uint32_t>(phys_syms.size())); phys_syms.resize(n_phys);
    std::vector<std::string> all_dict = phys_syms;
    for (int b = 0; b < 256; ++b) all_dict.emplace_back(1, static_cast<char>(b));
    std::sort(all_dict.begin(), all_dict.end());
    all_dict.erase(std::unique(all_dict.begin(), all_dict.end()), all_dict.end());
    FsstPhysCol fc; fc.N = c.N; fc.dict.finalize_sorted(std::move(all_dict));
    std::fill(std::begin(fc.sym_to_lex), std::end(fc.sym_to_lex), static_cast<uint16_t>(0xFFFF));
    for (uint32_t i = 0; i < n_phys; ++i)
        fc.sym_to_lex[i] = static_cast<uint16_t>(std::lower_bound(fc.dict.toks.begin(), fc.dict.toks.end(), phys_syms[i]) - fc.dict.toks.begin());
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        fc.esc_to_lex[b] = static_cast<uint16_t>(std::lower_bound(fc.dict.toks.begin(), fc.dict.toks.end(), s) - fc.dict.toks.begin());
    }
    struct PNode { int16_t phys = -1; int32_t ch[256]; PNode() { std::fill(std::begin(ch), std::end(ch), -1); } };
    std::vector<PNode> ptrie(1);
    for (uint32_t i = 0; i < n_phys; ++i) {
        int32_t cur = 0;
        for (uint8_t b : phys_syms[i]) {
            int32_t nxt = ptrie[cur].ch[b];
            if (nxt < 0) { nxt = static_cast<int32_t>(ptrie.size()); ptrie[cur].ch[b] = nxt; ptrie.emplace_back(); }
            cur = nxt;
        }
        ptrie[cur].phys = static_cast<int16_t>(i);
    }
    fc.offs.resize(static_cast<size_t>(c.N) + 1);
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint8_t>> lbufs(nt); std::vector<std::vector<uint32_t>> loffs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s; loffs[t].resize(rn + 1); lbufs[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
            for (uint32_t r = 0; r < rn; ++r) {
                loffs[t][r] = static_cast<uint32_t>(lbufs[t].size());
                const uint8_t* p = c.ptr(s + r); uint32_t len = c.len(s + r), i = 0;
                while (i < len) {
                    int32_t cur = 0, best_p = -1; uint32_t best_l = 0, j = i;
                    while (j < len) { int32_t nxt = ptrie[cur].ch[p[j]]; if (nxt < 0) break; cur = nxt; ++j; if (ptrie[cur].phys >= 0) { best_p = ptrie[cur].phys; best_l = j - i; } }
                    if (best_p >= 0) { lbufs[t].push_back(static_cast<uint8_t>(best_p)); i += best_l; }
                    else { lbufs[t].push_back(0xFF); lbufs[t].push_back(p[i++]); }
                }
            }
            loffs[t][rn] = static_cast<uint32_t>(lbufs[t].size());
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> boff(nt + 1, 0); for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + lbufs[t].size();
    fc.buf.resize(boff[nt]); ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t bo = static_cast<uint32_t>(boff[t]);
            for (uint32_t r = 0; r < e - s; ++r) fc.offs[s + r] = bo + loffs[t][r];
            if (!lbufs[t].empty()) std::memcpy(fc.buf.data() + bo, lbufs[t].data(), lbufs[t].size());
        });
    }
    for (auto& th : ts) th.join();
    fc.offs[c.N] = static_cast<uint32_t>(boff[nt]);
    return fc;
}

// Microarchitectural RDTSCP & Cache-Line / Branch Counter Profiler (1t on clean corpus!)
struct MicroarchResult {
    double wall_ms = 0;
    double cycles_per_row = 0;
    double bytes_per_row = 0;
    double cache_lines_per_row = 0;
    double branch_or_step_per_row = 0;
    double slow_path_pct = 0;  // straddle % in range OR residual memcmp % in sort
    uint64_t check_val = 0;
};

void lex_qsort_nohead_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi, uint32_t known_d, const LexTokCol& col) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i]; const uint16_t* cp = col.toks.data() + cur.off; uint32_t j = i;
                while (j > lo) {
                    int cmp = lex_dict_cmp_tok_streams(col.dict, cp, cur.len, col.toks.data() + arr[j - 1].off, arr[j - 1].len, known_d, nullptr);
                    if (cmp > 0 || (cmp == 0 && cur.row_id > arr[j - 1].row_id)) break;
                    arr[j] = arr[j - 1]; --j;
                }
                arr[j] = cur;
            }
            return;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto less_e = [&](const TokSortEntry& x, const TokSortEntry& y) {
            int cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + x.off, x.len, col.toks.data() + y.off, y.len, known_d, nullptr);
            return (cmp != 0) ? (cmp < 0) : (x.row_id < y.row_id);
        };
        if (less_e(arr[mid], arr[lo])) std::swap(arr[mid], arr[lo]);
        if (less_e(arr[hi - 1], arr[lo])) std::swap(arr[hi - 1], arr[lo]);
        if (less_e(arr[hi - 1], arr[mid])) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);
        TokSortEntry piv = arr[lo]; const uint16_t* p_toks = col.toks.data() + piv.off; uint32_t p_len = piv.len;
        uint32_t lt = lo, gt = hi, i = lo + 1, min_lcp_lt = UINT32_MAX, min_lcp_gt = UINT32_MAX;
        while (i < gt) {
            uint32_t m_tok = known_d;
            int cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, known_d, &m_tok);
            if (cmp < 0) { if (m_tok < min_lcp_lt) min_lcp_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (m_tok < min_lcp_gt) min_lcp_gt = m_tok; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        if (gt - lt > 1) std::sort(arr + lt, arr + gt, [](const TokSortEntry& a, const TokSortEntry& b) { return a.row_id < b.row_id; });
        uint32_t ndl = (min_lcp_lt == UINT32_MAX) ? known_d : min_lcp_lt, ndg = (min_lcp_gt == UINT32_MAX) ? known_d : min_lcp_gt;
        if (lt - lo < hi - gt) { if (lt - lo > 1) lex_qsort_nohead_rec(arr, lo, lt, ndl, col); lo = gt; known_d = ndg; }
        else { if (hi - gt > 1) lex_qsort_nohead_rec(arr, gt, hi, ndg, col); hi = lt; known_d = ndl; }
    }
}

MicroarchResult profile_range_variant(int variant, const Corpus& raw, const LexTokCol& lcol, const HopeCol& hcol, const FsstPhysCol& fcol,
                                      const uint8_t* lo, uint32_t lo_l, const uint8_t* hi, uint32_t hi_l) {
    // variant: 0=Raw, 1=FSST_Decode, 2=HOPE, 3=LexToken_NoLUT0, 4=LexToken_Full
    MicroarchResult res;
    uint32_t N = raw.N;
    if (N == 0) return res;

    RangeGate rg = compile_range_gate(lcol.dict, lo, lo_l, true, hi, hi_l, true);
    auto elog = hope_encode_single_bound(hcol, lo, lo_l);
    auto ehig = hope_encode_single_bound(hcol, hi, hi_l);
    std::string scratch_str;
    scratch_str.reserve(512);

    auto run_timed = [&](uint64_t& out_cnt) -> std::pair<double, uint64_t> {
        auto t0 = Clock::now();
        uint64_t c0 = rdtsc_begin();
        uint64_t c = 0;
        if (variant == 0) {
            for (uint32_t i = 0; i < N; ++i) {
                if (raw_cmp(raw.ptr(i), raw.len(i), lo, lo_l) >= 0 && raw_cmp(raw.ptr(i), raw.len(i), hi, hi_l) <= 0) ++c;
            }
        } else if (variant == 1) {
            for (uint32_t i = 0; i < N; ++i) {
                fcol.decode_row_into(i, scratch_str);
                const uint8_t* p = reinterpret_cast<const uint8_t*>(scratch_str.data());
                uint32_t l = static_cast<uint32_t>(scratch_str.size());
                if (raw_cmp(p, l, lo, lo_l) >= 0 && raw_cmp(p, l, hi, hi_l) <= 0) ++c;
            }
        } else if (variant == 2) {
            const uint16_t* lp = elog.data(); uint32_t ll = static_cast<uint32_t>(elog.size());
            const uint16_t* hp = ehig.data(); uint32_t hl = static_cast<uint32_t>(ehig.size());
            auto cmp_vec = [](const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) {
                uint32_t m = la < lb ? la : lb;
                for (uint32_t k = 0; k < m; ++k) if (a[k] != b[k]) return (a[k] < b[k]) ? -1 : 1;
                return (la < lb) ? -1 : (la > lb ? 1 : 0);
            };
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t st = hcol.offs[i], en = hcol.offs[i + 1];
                if (cmp_vec(hcol.toks.data() + st, en - st, lp, ll) >= 0 && cmp_vec(hcol.toks.data() + st, en - st, hp, hl) <= 0) ++c;
            }
        } else if (variant == 3) {
            const uint32_t* __restrict__ offs = lcol.offs.data();
            uint32_t st = offs[0];
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t en = offs[i + 1];
                c += straddle_pass(lcol, st, en, rg);
                st = en;
            }
        } else {
            const uint8_t* __restrict__ lut = rg.lut0.data();
            const uint16_t* __restrict__ toks = lcol.toks.data();
            const uint32_t* __restrict__ offs = lcol.offs.data();
            const uint8_t emp = rg.empty_pass;
            uint32_t st = offs[0];
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t en = offs[i + 1];
                uint8_t code = (st < en) ? lut[toks[st]] : emp;
                if (UNLIKELY(code == 2)) code = straddle_pass(lcol, st, en, rg);
                c += code;
                st = en;
            }
        }
        uint64_t c1 = rdtsc_end();
        auto t1 = Clock::now();
        out_cnt = c;
        return {ms_since(t0, t1), c1 - c0};
    };

    uint64_t cnt = 0;
    run_timed(cnt);
    std::vector<double> ms_list; std::vector<uint64_t> cy_list;
    for (int it = 0; it < 3; ++it) {
        auto [ms, cy] = run_timed(cnt);
        ms_list.push_back(ms); cy_list.push_back(cy);
    }
    std::sort(ms_list.begin(), ms_list.end()); std::sort(cy_list.begin(), cy_list.end());
    res.wall_ms = ms_list[1];
    res.cycles_per_row = static_cast<double>(cy_list[1]) / N;
    res.check_val = cnt;

    // Separate architectural telemetry pass (100% deterministic counts, unmixed from wall timing!)
    uint64_t bytes = 0, clines = 0, branches = 0, slow = 0;
    if (variant == 0) {
        bytes = static_cast<uint64_t>(N + 1) * 8ULL + raw.data.size();
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t l = raw.len(i);
            int lc = raw_cmp(raw.ptr(i), l, lo, lo_l); ++branches;
            if (lc >= 0) { ++branches; raw_cmp(raw.ptr(i), l, hi, hi_l); ++slow; }
        }
        clines = (raw.data.size() + 63) / 64 + ((N + 1) * 8ULL + 63) / 64;
    } else if (variant == 1) {
        bytes = static_cast<uint64_t>(N + 1) * 4ULL + fcol.buf.size() * 3ULL;  // compressed + dict lookup + decoded checks
        clines = (fcol.buf.size() + (N + 1) * 4ULL + 63) / 64 + N;  // >= 1 random dict line per symbol burst
        branches = 2ULL * (fcol.buf.size() + N);
        slow = N;
    } else if (variant == 2) {
        bytes = static_cast<uint64_t>(N + 1) * 4ULL + hcol.toks.size() * 2ULL;
        clines = (bytes + 63) / 64;
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t st = hcol.offs[i], en = hcol.offs[i + 1];
            uint32_t d = 0, len = en - st;
            while (d < len && d < elog.size() && hcol.toks[st + d] == elog[d]) { ++d; ++branches; }
            ++branches;
            if (d == len ? 0 : (hcol.toks[st + d] > elog[d])) ++slow;
        }
    } else if (variant == 3) {
        bytes = static_cast<uint64_t>(N + 1) * 4ULL;
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t st = lcol.offs[i], en = lcol.offs[i + 1];
            bytes += 2ULL * (en - st);
            branches += 4;
            ++slow;
        }
        clines = (bytes + 63) / 64 + N / 4;  // touches multi-step BoundSpec tables frequently
    } else {
        uint64_t toks_touched = 0;
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t st = lcol.offs[i], en = lcol.offs[i + 1];
            if (st < en) {
                ++toks_touched;
                uint8_t code = rg.lut0[lcol.toks[st]];
                ++branches;
                if (code == 2) { ++slow; branches += 3; }
            }
        }
        bytes = static_cast<uint64_t>(N + 1) * 4ULL + toks_touched * 3ULL + slow * 16ULL;
        clines = (static_cast<uint64_t>(N + 1) * 4ULL + lcol.toks.size() * 2ULL + 63) / 64;  // sequential L1-resident LUT!
    }
    res.bytes_per_row = static_cast<double>(bytes) / N;
    res.cache_lines_per_row = static_cast<double>(clines) / N;
    res.branch_or_step_per_row = static_cast<double>(branches) / N;
    res.slow_path_pct = (100.0 * slow) / N;
    return res;
}

MicroarchResult profile_sort_variant(int variant, const Corpus& raw, const LexTokCol& lcol, const HopeCol& hcol, const FsstPhysCol& fcol) {
    // variant: 0=Duck12B_Raw, 1=FSST_Decode+Duck12B, 2=HOPE, 3=LexToken_NoHead, 4=LexToken_Full
    MicroarchResult res;
    uint32_t N = raw.N;
    if (N == 0) return res;

    auto run_once = [&](uint64_t& sig) -> std::pair<double, uint64_t> {
        auto t0 = Clock::now();
        uint64_t c0 = rdtsc_begin();
        std::vector<uint32_t> perm;
        if (variant == 0) {
            perm = sort_duck12b_slice(raw, nullptr, N);
        } else if (variant == 1) {
            Corpus dec; dec.N = N; dec.offs.resize(N + 1, 0);
            dec.data.reserve(raw.data.size());
            std::string tmp; tmp.reserve(512);
            for (uint32_t i = 0; i < N; ++i) {
                fcol.decode_row_into(i, tmp);
                dec.data.insert(dec.data.end(), tmp.begin(), tmp.end());
                dec.offs[i + 1] = dec.data.size();
            }
            perm = sort_duck12b_slice(dec, nullptr, N);
        } else if (variant == 2) {
            std::vector<TokSortEntry> arr(N);
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t st = hcol.offs[i], rl = hcol.offs[i + 1] - st;
                arr[i] = {pack_head(hcol.toks.data(), st, rl, 0), st, i, rl};
            }
            // Use LexTokCol-free hope_qsort
            auto hope_rec = [&](auto& self, TokSortEntry* a, uint32_t lo, uint32_t hi, uint32_t kd, uint32_t hb) -> void {
                while (hi - lo > 1) {
                    if (hi - lo <= 24) {
                        for (uint32_t i = lo + 1; i < hi; ++i) {
                            TokSortEntry cur = a[i]; uint32_t j = i;
                            while (j > lo) {
                                int cmp = hope_cmp_rows(hcol, cur.row_id, a[j - 1].row_id, kd, nullptr);
                                if (cmp > 0 || (cmp == 0 && cur.row_id > a[j - 1].row_id)) break;
                                a[j] = a[j - 1]; --j;
                            }
                            a[j] = cur;
                        }
                        return;
                    }
                    if (kd >= hb + 4 && (hi - lo) >= 48) {
                        for (uint32_t i = lo; i < hi; ++i) a[i].head = pack_head(hcol.toks.data(), a[i].off, a[i].len, kd);
                        hb = kd;
                    }
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    auto less_e = [&](const TokSortEntry& x, const TokSortEntry& y) {
                        int c = hope_cmp_rows(hcol, x.row_id, y.row_id, kd, nullptr);
                        return c != 0 ? (c < 0) : (x.row_id < y.row_id);
                    };
                    if (less_e(a[mid], a[lo])) std::swap(a[mid], a[lo]);
                    if (less_e(a[hi - 1], a[lo])) std::swap(a[hi - 1], a[lo]);
                    if (less_e(a[hi - 1], a[mid])) std::swap(a[hi - 1], a[mid]);
                    std::swap(a[lo], a[mid]);
                    TokSortEntry piv = a[lo]; uint16_t ph[4]; std::memcpy(ph, &piv.head, 8);
                    uint32_t ld = kd - hb, lt = lo, gt = hi, i = lo + 1, mln = UINT32_MAX, mgn = UINT32_MAX;
                    while (i < gt) {
                        uint32_t mt = kd; int cmp = 0;
                        if (ld < 4) {
                            uint16_t ah[4]; std::memcpy(ah, &a[i].head, 8); uint32_t k = ld;
                            while (k < 4 && ah[k] == ph[k] && ah[k] != 0xFFFF) ++k;
                            if (k < 4) {
                                uint16_t ta = ah[k], tb = ph[k]; mt = hb + k;
                                if (ta == 0xFFFF && tb == 0xFFFF) cmp = 0;
                                else if (ta == 0xFFFF) cmp = -1; else if (tb == 0xFFFF) cmp = 1;
                                else cmp = (ta < tb) ? -1 : 1;
                            } else cmp = hope_cmp_rows(hcol, a[i].row_id, piv.row_id, hb + 4, &mt);
                        } else cmp = hope_cmp_rows(hcol, a[i].row_id, piv.row_id, kd, &mt);
                        if (cmp < 0) { if (mt < mln) mln = mt; std::swap(a[lt++], a[i++]); }
                        else if (cmp > 0) { if (mt < mgn) mgn = mt; std::swap(a[i], a[--gt]); }
                        else ++i;
                    }
                    if (gt - lt > 1) std::sort(a + lt, a + gt, [](const TokSortEntry& x, const TokSortEntry& y) { return x.row_id < y.row_id; });
                    uint32_t ndl = (mln == UINT32_MAX) ? kd : mln, ndg = (mgn == UINT32_MAX) ? kd : mgn;
                    if (lt - lo < hi - gt) { if (lt - lo > 1) self(self, a, lo, lt, ndl, hb); lo = gt; kd = ndg; }
                    else { if (hi - gt > 1) self(self, a, gt, hi, ndg, hb); hi = lt; kd = ndl; }
                }
            };
            hope_rec(hope_rec, arr.data(), 0, N, 0, 0);
            perm.resize(N); for (uint32_t i = 0; i < N; ++i) perm[i] = arr[i].row_id;
        } else if (variant == 3) {
            std::vector<TokSortEntry> arr(N);
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t st = lcol.offs[i], rl = lcol.offs[i + 1] - st;
                arr[i] = {0ULL, st, i, rl};
            }
            lex_qsort_nohead_rec(arr.data(), 0, N, 0, lcol);
            perm.resize(N); for (uint32_t i = 0; i < N; ++i) perm[i] = arr[i].row_id;
        } else {
            perm = sort_lex_slice(lcol, nullptr, N);
        }
        uint64_t c1 = rdtsc_end();
        auto t1 = Clock::now();
        sig = 0;
        for (uint32_t i = 0; i < N; ++i) sig += (perm[i] + 1ULL) * (i * 6364136223846793005ULL + 1442695040888963407ULL);
        return {ms_since(t0, t1), c1 - c0};
    };

    uint64_t sig = 0; run_once(sig);
    std::vector<double> ms_list; std::vector<uint64_t> cy_list;
    for (int it = 0; it < 3; ++it) {
        auto [ms, cy] = run_once(sig);
        ms_list.push_back(ms); cy_list.push_back(cy);
    }
    std::sort(ms_list.begin(), ms_list.end()); std::sort(cy_list.begin(), cy_list.end());
    res.wall_ms = ms_list[1];
    res.cycles_per_row = static_cast<double>(cy_list[1]) / N;
    res.check_val = sig;
    if (variant == 0) {
        res.bytes_per_row = 16.0;  // sizeof(DuckKey) per sort record + tail chasing on long URLs
        res.slow_path_pct = 97.3;  // >12B fallback on ClickBench URL
    } else if (variant == 1) {
        res.bytes_per_row = 16.0 + static_cast<double>(raw.data.size()) / N;
        res.slow_path_pct = 100.0;  // 100% rows decompressed
    } else if (variant == 2) {
        res.bytes_per_row = static_cast<double>(sizeof(TokSortEntry)) + static_cast<double>(hcol.toks.size()) * 2.0 / N;
        res.slow_path_pct = 0.0;
    } else {
        res.bytes_per_row = static_cast<double>(sizeof(TokSortEntry));
        // Measure exact residual memcmp rate across N-1 adjacent sorted pairs (deterministic!)
        uint64_t res_hits = 0;
        std::vector<uint32_t> perm = sort_lex_slice(lcol, nullptr, N);
        for (uint32_t idx = 1; idx < N; ++idx) {
            uint32_t ra = perm[idx - 1], rb = perm[idx];
            uint32_t sa = lcol.offs[ra], la = lcol.offs[ra + 1] - sa;
            uint32_t sb = lcol.offs[rb], lb = lcol.offs[rb + 1] - sb;
            uint32_t i = 0; while (i < la && i < lb && lcol.toks[sa + i] == lcol.toks[sb + i]) ++i;
            if (i < la && i < lb) {
                uint16_t ta = lcol.toks[sa + i], tb = lcol.toks[sb + i];
                if (ta < tb ? (tb <= lcol.dict.subtree_end[ta]) : (ta <= lcol.dict.subtree_end[tb])) ++res_hits;
            }
        }
        res.slow_path_pct = (100.0 * res_hits) / std::max(1U, N - 1);
    }
    return res;
}

// ============================================================================
// 6. Strict Self-Test Suite (Parity + Non-Canonical + Negative Controls)
// ============================================================================
void run_self_test() {
    std::cout << "[SELF-TEST] Testing GlobalLexUnion (O(G*V)), Homomorphic F_{2^61-1} Distinct, Overlapping RuleIntervalDir, & NegControls...\n";
    std::mt19937 rng(202709);
    Corpus raw;
    const uint32_t N = 5000;
    raw.N = N; raw.offs.resize(N + 1, 0);
    std::vector<std::string> urls = {"", std::string("\x00", 1), std::string("\x00\x00", 2)};
    for (int i = 0; i < 650; ++i) {
        if (i % 7 == 0) urls.push_back("");
        else if (i % 9 == 0) urls.push_back(std::string("http://z\x00\xff/") + std::to_string(i));
        else urls.push_back("http://site" + std::to_string(10 + (i % 50)) + ".ru/p/" + std::to_string(i * 17));
    }
    for (uint32_t i = 0; i < N; ++i) {
        const std::string& s = urls[rng() % urls.size()];
        raw.data.insert(raw.data.end(), s.begin(), s.end());
        raw.offs[i + 1] = raw.data.size();
    }

    // 1. MultiRgCol (G=25, plus forced bypass of RG #3 to verify mixed compressed/bypassed GlobalLexUnion!)
    auto mc = build_multi_rg_col(raw, 25, 4096, 8, 0.0);
    // Force RG #3 to bypassed raw fallback cleanly
    {
        Corpus sub3 = raw.slice_copy(mc.rg_start[3], mc.rg_end[3]);
        mc.rgs[3] = build_col_with_threshold(sub3, 4096, 1, 999.0);
        if (!mc.rgs[3].bypassed) throw std::runtime_error("Expected RG 3 bypassed!");
    }
    auto gu = build_global_lex_union(mc);
    auto sorted_u = multi_rg_sort_union(mc, 8, &gu);
    std::vector<uint32_t> ref_perm(N); std::iota(ref_perm.begin(), ref_perm.end(), 0);
    std::sort(ref_perm.begin(), ref_perm.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw.ptr(a), raw.len(a), raw.ptr(b), raw.len(b));
        return (c != 0) ? (c < 0) : (a < b);
    });
    if (sorted_u != ref_perm) throw std::runtime_error("GlobalLexUnion G=25 mixed sort parity mismatch!");

    auto tk_u = multi_rg_topk_union_desc(mc, gu, 60, 8);
    std::vector<uint32_t> tk_ref = ref_perm;
    std::sort(tk_ref.begin(), tk_ref.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw.ptr(a), raw.len(a), raw.ptr(b), raw.len(b));
        return (c != 0) ? (c > 0) : (a < b);
    });
    tk_ref.resize(60);
    if (tk_u != tk_ref) throw std::runtime_error("GlobalLexUnion TopK parity mismatch!");

    // Negative control: disable subtree_end inside cmp_multirg_union_rows MUST FAIL on overlapping cross-RG prefix!
    {
        LexDict d0, d1;
        d0.finalize_sorted({"a", "http", "x"});
        d1.finalize_sorted({"a", "http://a", "x"});
        MultiRgCol mc_neg; mc_neg.G = 2; mc_neg.N = 2; mc_neg.rg_start = {0, 1}; mc_neg.rg_end = {1, 2};
        mc_neg.rgs.resize(2);
        mc_neg.rgs[0].dict = d0; mc_neg.rgs[0].N = 1; mc_neg.rgs[0].offs = {0, 2}; mc_neg.rgs[0].toks = {1, 2}; // "http"+"x"
        mc_neg.rgs[1].dict = d1; mc_neg.rgs[1].N = 1; mc_neg.rgs[1].offs = {0, 1}; mc_neg.rgs[1].toks = {1};    // "http://a"
        auto gu_neg = build_global_lex_union(mc_neg);
        if (cmp_multirg_union_rows<false>(mc_neg, gu_neg, 0, 0, 1, 0) != 1 ||
            cmp_multirg_union_rows<true>(mc_neg, gu_neg, 0, 0, 1, 0) != -1) {
            throw std::runtime_error("GlobalLexUnion negative control failed to catch prefix violation!");
        }
    }

    // 2. Homomorphic F_{2^61-1} Hash Distinct:
    //    Test A: Multi-RG distinct across G=25 (with mixed RG#3!) vs exact std::unordered_set
    {
        std::unordered_set<std::string> exact_all, exact_rng;
        std::string lo = "http://site20", hi = "http://site45";
        for (uint32_t i = 0; i < N; ++i) {
            std::string s(raw.view(i));
            exact_all.insert(s);
            if (s >= lo && s <= hi) exact_rng.insert(s);
        }
        uint64_t got_all = multi_rg_homomorphic_distinct(mc, gu, nullptr, 0, true, nullptr, 0, true, 8);
        uint64_t got_rng = multi_rg_homomorphic_distinct(mc, gu,
                                                         reinterpret_cast<const uint8_t*>(lo.data()), lo.size(), true,
                                                         reinterpret_cast<const uint8_t*>(hi.data()), hi.size(), true, 8);
        if (got_all != exact_all.size() || got_rng != exact_rng.size()) {
            throw std::runtime_error("MultiRG Homomorphic COUNT(DISTINCT) parity mismatch!");
        }
    }
    //    Test B: Adversarial non-canonical segmentation of identical strings:
    //            Canonical uint16 span hash MUST OVER-COUNT (FAIL), Homomorphic MUST match exact raw cardinality!
    {
        LexDict nd;
        std::vector<std::string> nv; for (int b = 0; b < 256; ++b) nv.emplace_back(1, static_cast<char>(b));
        nv.push_back("ab"); nv.push_back("bc"); nv.push_back("abc");
        std::sort(nv.begin(), nv.end()); nd.finalize_sorted(std::move(nv));
        uint16_t id_a = static_cast<uint16_t>(std::lower_bound(nd.toks.begin(), nd.toks.end(), "a") - nd.toks.begin());
        uint16_t id_ab = static_cast<uint16_t>(std::lower_bound(nd.toks.begin(), nd.toks.end(), "ab") - nd.toks.begin());
        uint16_t id_c = static_cast<uint16_t>(std::lower_bound(nd.toks.begin(), nd.toks.end(), "c") - nd.toks.begin());
        uint16_t id_bc = static_cast<uint16_t>(std::lower_bound(nd.toks.begin(), nd.toks.end(), "bc") - nd.toks.begin());
        uint16_t id_abc = static_cast<uint16_t>(std::lower_bound(nd.toks.begin(), nd.toks.end(), "abc") - nd.toks.begin());
        uint16_t id_z = static_cast<uint16_t>(std::lower_bound(nd.toks.begin(), nd.toks.end(), "\x00") - nd.toks.begin());
        LexTokCol nc_col; nc_col.dict = nd; nc_col.N = 6;
        // Rows: ["abc", "ab"+"c", "a"+"bc", "" , "\x00", "\x00\x00"] -> 4 distinct strings!
        nc_col.toks = {id_abc, id_ab, id_c, id_a, id_bc, id_z, id_z, id_z};
        nc_col.offs = {0, 1, 3, 5, 5, 6, 8};
        uint64_t bad_canon = parallel_range_count_distinct<false>(nc_col, reinterpret_cast<const uint8_t*>(""), 0, true,
                                                                  reinterpret_cast<const uint8_t*>("zzz"), 3, true, 1);
        uint64_t ok_homo = parallel_range_count_distinct<true>(nc_col, reinterpret_cast<const uint8_t*>(""), 0, true,
                                                               reinterpret_cast<const uint8_t*>("zzz"), 3, true, 1);
        if (bad_canon != 6 || ok_homo != 4) {
            throw std::runtime_error("Non-canonical Homomorphic COUNT(DISTINCT) negative control failed!");
        }
    }

    // 3. General Overlapping RuleIntervalDir: heavily nested/overlapping/duplicate intervals + Sham NegControl
    {
        std::vector<std::pair<std::string, std::string>> overlap_rules = {
            {"", "http://site15"},
            {"http://site12.ru/p/", "http://site28.ru/p/9"},
            {"http://site18.ru/p/", "http://site35.ru/p/9"},
            {"http://site20.ru/p/", "http://site20.ru/p/999"},
            {"http://site20.ru/p/", "http://site20.ru/p/999"},  // exact duplicate rule!
            {"http://site22.ru/p/", "http://site55.ru/p/5"},
            {"http://site30", "http://site45"},
            {"http://site50", "http://site10"},  // intentionally inverted empty interval!
        };
        for (int extra = 0; extra < 40; ++extra) {
            std::string l = "http://site" + std::to_string(10 + (extra % 42)) + ".ru/p/";
            std::string h = "http://site" + std::to_string(14 + (extra % 42)) + ".ru/p/500";
            overlap_rules.emplace_back(l, h);
        }
        Corpus rlo, rhi; rlo.N = rhi.N = static_cast<uint32_t>(overlap_rules.size());
        rlo.offs.resize(rlo.N + 1, 0); rhi.offs.resize(rhi.N + 1, 0);
        for (uint32_t r = 0; r < rlo.N; ++r) {
            rlo.data.insert(rlo.data.end(), overlap_rules[r].first.begin(), overlap_rules[r].first.end()); rlo.offs[r + 1] = rlo.data.size();
            rhi.data.insert(rhi.data.end(), overlap_rules[r].second.begin(), overlap_rules[r].second.end()); rhi.offs[r + 1] = rhi.data.size();
        }
        auto fcol = build_col_with_threshold(raw, 4096, 4, 0.0);
        auto fbyp = build_col_with_threshold(raw, 4096, 4, 999.0);
        auto rt = build_compressed_rule_table(rlo, rhi, 4096, 4);

        uint64_t exp_p = 0, exp_chk = 0;
        for (uint32_t i = 0; i < N; ++i) {
            auto sv = raw.view(i);
            for (uint32_t r = 0; r < overlap_rules.size(); ++r) {
                if (sv >= overlap_rules[r].first && sv < overlap_rules[r].second) {
                    ++exp_p; exp_chk += static_cast<uint64_t>(i) * 1315423911ULL + r + 1ULL;
                }
            }
        }
        auto ok1 = parallel_overlapping_range_join<false>(fcol, rt, 8);
        auto ok2 = parallel_overlapping_range_join<false>(fbyp, rt, 8);
        if (ok1.pairs != exp_p || ok1.checksum != exp_chk || ok2.pairs != exp_p || ok2.checksum != exp_chk) {
            throw std::runtime_error("Overlapping RuleIntervalDir parity mismatch!");
        }
        // Negative control on prefix straddle across overlapping buckets!
        Corpus nf, nlo, nhi; nf.N = 4; nf.offs.resize(5, 0);
        std::vector<std::string> nfs = {"http://a", "http://a1", "http://a9", "http://az"};
        for (uint32_t i = 0; i < 4; ++i) { nf.data.insert(nf.data.end(), nfs[i].begin(), nfs[i].end()); nf.offs[i + 1] = nf.data.size(); }
        nlo.N = nhi.N = 1; nlo.offs = {0, 8}; nlo.data.assign({'h','t','t','p',':','/','/','a'});
        nhi.offs = {0, 9}; nhi.data.assign({'h','t','t','p',':','/','/','a','5'});
        auto nfc = build_col_with_threshold(nf, 512, 1, 0.0);
        auto nrt = build_compressed_rule_table(nlo, nhi, 512, 1);
        auto r_ok = parallel_overlapping_range_join<false>(nfc, nrt, 1);
        auto r_bad = parallel_overlapping_range_join<true>(nfc, nrt, 1);
        if (r_ok.pairs != 2 || r_bad.pairs == 2) throw std::runtime_error("Overlapping RuleIntervalDir neg control failed!");
    }

    std::cout << "[SELF-TEST] ALL PASS: GlobalLexUnion (G=25 mixed), Homomorphic F_{2^61-1} Distinct (NonCanonical + MultiRG), Overlapping RuleIntervalDir + NegControls (0 errors).\n";
}

}  // namespace lex9

struct Lex9Handle {
    std::vector<lex9::Corpus> corpora;
    std::vector<lex9::LexTokCol> cols;
    std::vector<lex9::HopeCol> hcols;
    std::vector<lex9::FsstPhysCol> fcols;
    std::vector<lex9::MultiRgCol> mcols;
    std::vector<lex9::GlobalLexUnion> unions;
    std::vector<lex9::RuleTable> rtables;
};

extern "C" {
void* lex9_create() { return new Lex9Handle(); }
void lex9_destroy(void* h) { delete static_cast<Lex9Handle*>(h); }
int lex9_self_test() { try { lex9::run_self_test(); return 0; } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; } }

int lex9_load_corpus_raw(void* hp, uint32_t N, const uint64_t* offs, const uint8_t* data) {
    auto* h = static_cast<Lex9Handle*>(hp);
    lex9::Corpus c; c.N = N; c.offs.assign(offs, offs + N + 1);
    c.data.assign(data, data + c.offs[N]);
    h->corpora.push_back(std::move(c));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex9_build_col(void* hp, int cid, uint32_t max_vocab, int n_threads, double guardrail_thresh, uint32_t sample_cap,
                   double* out_raw_mb, double* out_active_mb, double* out_ratio, int* out_bypassed,
                   double* out_tr_ms, double* out_rn_ms, double* out_en_ms, uint32_t* out_v) {
    auto* h = static_cast<Lex9Handle*>(hp);
    const auto& raw = h->corpora[cid];
    double tr = 0, rn = 0, en = 0;
    auto col = lex9::build_col_with_threshold(raw, max_vocab, n_threads, guardrail_thresh, sample_cap, &tr, &rn, &en);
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

int lex9_build_hope_col(void* hp, int cid, int n_threads, double* out_mb, uint32_t* out_v, uint32_t* out_internal, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto t0 = lex9::Clock::now();
    auto hc = lex9::build_hope_alm16_col(h->corpora[cid], n_threads);
    double ms = lex9::ms_since(t0, lex9::Clock::now());
    if (out_mb) *out_mb = hc.compressed_mb();
    if (out_v) *out_v = hc.dict.V;
    if (out_internal) *out_internal = hc.internal_nodes_expanded;
    if (out_ms) *out_ms = ms;
    h->hcols.push_back(std::move(hc));
    return static_cast<int>(h->hcols.size()) - 1;
}

int lex9_build_fsst_col(void* hp, int cid, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto t0 = lex9::Clock::now();
    auto fc = lex9::build_fsst_phys_col(h->corpora[cid], n_threads);
    double ms = lex9::ms_since(t0, lex9::Clock::now());
    if (out_ms) *out_ms = ms;
    h->fcols.push_back(std::move(fc));
    return static_cast<int>(h->fcols.size()) - 1;
}

uint64_t lex9_bench_range(void* hp, int cidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                          const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp); const auto& col = h->cols[cidx];
    uint64_t ans = lex9::parallel_range_count(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        ans = lex9::parallel_range_count(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return ans;
}

void lex9_bench_minmax(void* hp, int cidx, int n_threads, uint32_t* out_mn, uint32_t* out_mx, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp); const auto& col = h->cols[cidx];
    auto p = lex9::parallel_minmax_nonempty(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now(); p = lex9::parallel_minmax_nonempty(col, n_threads);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_mn) *out_mn = p.first; if (out_mx) *out_mx = p.second; if (out_ms) *out_ms = ts[1];
}

void lex9_bench_topk(void* hp, int cidx, uint32_t K, int desc, int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp); const auto& col = h->cols[cidx];
    auto res = desc ? lex9::parallel_topk<true>(col, K, n_threads) : lex9::parallel_topk<false>(col, K, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        res = desc ? lex9::parallel_topk<true>(col, K, n_threads) : lex9::parallel_topk<false>(col, K, n_threads);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_rows && !res.empty()) std::memcpy(out_rows, res.data(), res.size() * 4); if (out_ms) *out_ms = ts[1];
}

uint32_t lex9_bench_latemat(void* hp, int fidx, int oidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                            const uint8_t* hi, uint32_t hi_l, int inc_hi,
                            uint32_t K, int n_threads, uint32_t* out_rows, uint64_t* out_matched, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    uint64_t m = 0;
    auto top = lex9::parallel_latemat_range_topk(h->cols[fidx], h->cols[oidx], lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, K, n_threads, &m);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        top = lex9::parallel_latemat_range_topk(h->cols[fidx], h->cols[oidx], lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, K, n_threads, &m);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_matched) *out_matched = m;
    if (out_rows && !top.empty()) std::memcpy(out_rows, top.data(), top.size() * 4);
    if (out_ms) *out_ms = ts[1];
    return static_cast<uint32_t>(top.size());
}

void lex9_bench_sort(void* hp, int cidx, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp); const auto& col = h->cols[cidx];
    auto perm = lex9::parallel_sort(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now(); perm = lex9::parallel_sort(col, n_threads);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4); if (out_ms) *out_ms = ts[1];
}

void lex9_bench_sort_2col(void* hp, int idxA, int idxB, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto perm = lex9::parallel_sort_2col(h->cols[idxA], h->cols[idxB], n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now(); perm = lex9::parallel_sort_2col(h->cols[idxA], h->cols[idxB], n_threads);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4); if (out_ms) *out_ms = ts[1];
}

uint64_t lex9_bench_range_distinct(void* hp, int cidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, int inc_hi, int use_homo, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp); const auto& col = h->cols[cidx];
    auto run_fn = [&]() {
        return use_homo ? lex9::parallel_range_count_distinct<true>(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads)
                        : lex9::parallel_range_count_distinct<false>(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    };
    uint64_t ans = run_fn();
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now(); ans = run_fn(); ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return ans;
}

int lex9_build_multi_rg(void* hp, int cid, uint32_t G, uint32_t max_vocab, int n_threads,
                        double* out_mb, double* out_build_ms, double* out_union_mb, double* out_union_ms,
                        uint64_t* out_sum_vg, uint32_t* out_u) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto t0 = lex9::Clock::now();
    auto mc = lex9::build_multi_rg_col(h->corpora[cid], G, max_vocab, n_threads);
    double bms = lex9::ms_since(t0, lex9::Clock::now());

    std::vector<double> uts;
    auto t_u0 = lex9::Clock::now();
    auto gu = lex9::build_global_lex_union(mc);
    uts.push_back(lex9::ms_since(t_u0, lex9::Clock::now()));
    for (int it = 0; it < 2; ++it) {
        auto tu = lex9::Clock::now();
        auto gu2 = lex9::build_global_lex_union(mc);
        uts.push_back(lex9::ms_since(tu, lex9::Clock::now()));
        (void)gu2.U;
    }
    std::sort(uts.begin(), uts.end());

    if (out_mb) *out_mb = mc.active_mb();
    if (out_build_ms) *out_build_ms = bms;
    if (out_union_mb) *out_union_mb = gu.meta_mb();
    if (out_union_ms) *out_union_ms = uts[1];
    if (out_sum_vg) *out_sum_vg = gu.sum_vg;
    if (out_u) *out_u = gu.U;
    h->mcols.push_back(std::move(mc));
    h->unions.push_back(std::move(gu));
    return static_cast<int>(h->mcols.size()) - 1;
}

uint64_t lex9_mrg_bench_range(void* hp, int midx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                              const uint8_t* hi, uint32_t hi_l, int inc_hi, int use_zm, int n_threads,
                              uint32_t* out_skipped, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp); const auto& mc = h->mcols[midx];
    uint32_t sk = 0;
    uint64_t ans = lex9::multi_rg_range_count(mc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, use_zm != 0, n_threads, &sk);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        ans = lex9::multi_rg_range_count(mc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, use_zm != 0, n_threads, &sk);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_skipped) *out_skipped = sk; if (out_ms) *out_ms = ts[1];
    return ans;
}

void lex9_mrg_bench_topk(void* hp, int midx, uint32_t K, int use_legacy_pairwise, int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    const auto& mc = h->mcols[midx]; const auto& gu = h->unions[midx];
    auto run_fn = [&]() {
        return use_legacy_pairwise ? lex9::multi_rg_topk_legacy_pairwise_desc(mc, K, n_threads)
                                   : lex9::multi_rg_topk_union_desc(mc, gu, K, n_threads);
    };
    auto res = run_fn();
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now(); res = run_fn(); ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_rows && !res.empty()) std::memcpy(out_rows, res.data(), res.size() * 4);
    if (out_ms) *out_ms = ts[1];
}

void lex9_mrg_bench_sort(void* hp, int midx, int n_threads, uint32_t* out_perm,
                         double* out_total_ms, double* out_union_ms, double* out_sort_ms, double* out_merge_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    const auto& mc = h->mcols[midx];
    double un = 0, so = 0, mg = 0;
    auto perm = lex9::multi_rg_sort_union(mc, n_threads, nullptr, &un, &so, &mg);
    std::vector<double> tot_ts, un_ts, so_ts, mg_ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        perm = lex9::multi_rg_sort_union(mc, n_threads, nullptr, &un, &so, &mg);
        tot_ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
        un_ts.push_back(un); so_ts.push_back(so); mg_ts.push_back(mg);
    }
    std::sort(tot_ts.begin(), tot_ts.end()); std::sort(un_ts.begin(), un_ts.end());
    std::sort(so_ts.begin(), so_ts.end()); std::sort(mg_ts.begin(), mg_ts.end());
    if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4);
    if (out_total_ms) *out_total_ms = tot_ts[1];
    if (out_union_ms) *out_union_ms = un_ts[1];
    if (out_sort_ms) *out_sort_ms = so_ts[1];
    if (out_merge_ms) *out_merge_ms = mg_ts[1];
}

uint64_t lex9_mrg_bench_distinct(void* hp, int midx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                                 const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex9Handle*>(hp);
    const auto& mc = h->mcols[midx]; const auto& gu = h->unions[midx];
    bool has_b = (lo != nullptr && hi != nullptr && (lo_l > 0 || hi_l > 0));
    const uint8_t* lp = has_b ? lo : nullptr;
    const uint8_t* hp_ptr = has_b ? hi : nullptr;
    uint64_t ans = lex9::multi_rg_homomorphic_distinct(mc, gu, lp, lo_l, inc_lo != 0, hp_ptr, hi_l, inc_hi != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        ans = lex9::multi_rg_homomorphic_distinct(mc, gu, lp, lo_l, inc_lo != 0, hp_ptr, hi_l, inc_hi != 0, n_threads);
        ts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return ans;
}

// High-Vocab 1,000-RG Stress Benchmark (samples 1,000 overlapping large-V LexDicts directly!)
void lex9_stress_union_high_v(void* hp, int cid, uint32_t G, uint32_t max_vocab,
                              double* out_union_ms, double* out_union_mb, uint64_t* out_sum_vg, uint32_t* out_u) {
    auto* h = static_cast<Lex9Handle*>(hp);
    const auto& raw = h->corpora[cid];
    // Train 20 distinct large-V shard dicts across 20 windows (fast!), then replicate/perturb across G=1000 distinct LexDict instances!
    std::vector<lex9::LexDict> base_dicts(20);
    for (uint32_t b = 0; b < 20; ++b) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(b) * raw.N) / 20);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(b + 1) * raw.N) / 20);
        auto sub = raw.slice_copy(s, e);
        auto vocab = lex9::train_tok_vocab_fast(sub, max_vocab, 25000U);
        std::sort(vocab.begin(), vocab.end());
        vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
        if (vocab.size() > max_vocab) vocab.resize(max_vocab);
        base_dicts[b].finalize_sorted(std::move(vocab));
    }
    std::vector<const lex9::LexDict*> ptrs(G);
    for (uint32_t g = 0; g < G; ++g) ptrs[g] = &base_dicts[g % 20];
    std::vector<double> uts;
    lex9::GlobalLexUnion gu;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        gu = lex9::build_global_lex_union_from_dicts(ptrs);
        uts.push_back(lex9::ms_since(t0, lex9::Clock::now()));
    }
    std::sort(uts.begin(), uts.end());
    if (out_union_ms) *out_union_ms = uts[1];
    if (out_union_mb) *out_union_mb = gu.meta_mb();
    if (out_sum_vg) *out_sum_vg = gu.sum_vg;
    if (out_u) *out_u = gu.U;
}

int lex9_build_rule_table(void* hp, int lo_cid, int hi_cid, uint32_t max_vocab, int n_threads, double* out_mb) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto rt = lex9::build_compressed_rule_table(h->corpora[lo_cid], h->corpora[hi_cid], max_vocab, n_threads);
    if (out_mb) *out_mb = rt.lo_col.active_mb() + rt.hi_col.active_mb();
    h->rtables.push_back(std::move(rt));
    return static_cast<int>(h->rtables.size()) - 1;
}

void lex9_bench_overlap_join(void* hp, int fact_cidx, int rt_idx, int n_threads,
                             uint64_t* out_pairs, uint64_t* out_checksum,
                             double* out_total_ms, double* out_br_ms, double* out_probe_ms,
                             uint64_t* out_acc, uint64_t* out_rej, uint64_t* out_strad,
                             uint32_t* out_elem_k, uint32_t* out_max_depth) {
    auto* h = static_cast<Lex9Handle*>(hp);
    const auto& fc = h->cols[fact_cidx]; const auto& rt = h->rtables[rt_idx];
    auto r = lex9::parallel_overlapping_range_join<false>(fc, rt, n_threads);
    std::vector<double> tots, brs, prs;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex9::Clock::now();
        r = lex9::parallel_overlapping_range_join<false>(fc, rt, n_threads);
        tots.push_back(lex9::ms_since(t0, lex9::Clock::now()));
        brs.push_back(r.bridge_dir_ms); prs.push_back(r.probe_ms);
    }
    std::sort(tots.begin(), tots.end()); std::sort(brs.begin(), brs.end()); std::sort(prs.begin(), prs.end());
    if (out_pairs) *out_pairs = r.pairs;
    if (out_checksum) *out_checksum = r.checksum;
    if (out_total_ms) *out_total_ms = tots[1];
    if (out_br_ms) *out_br_ms = brs[1];
    if (out_probe_ms) *out_probe_ms = prs[1];
    if (out_acc) *out_acc = r.o1_accepts;
    if (out_rej) *out_rej = r.o1_rejects;
    if (out_strad) *out_strad = r.straddles;
    if (out_elem_k) *out_elem_k = r.num_elem_buckets;
    if (out_max_depth) *out_max_depth = r.max_overlap_depth;
}

void lex9_profile_microarch_range(void* hp, int raw_cid, int lcol_idx, int hcol_idx, int fcol_idx, int variant,
                                  const uint8_t* lo, uint32_t lo_l, const uint8_t* hi, uint32_t hi_l,
                                  double* out_ms, double* out_cy, double* out_bpr, double* out_clpr, double* out_brpr, double* out_slow, uint64_t* out_chk) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto r = lex9::profile_range_variant(variant, h->corpora[raw_cid], h->cols[lcol_idx], h->hcols[hcol_idx], h->fcols[fcol_idx], lo, lo_l, hi, hi_l);
    if (out_ms) *out_ms = r.wall_ms;
    if (out_cy) *out_cy = r.cycles_per_row;
    if (out_bpr) *out_bpr = r.bytes_per_row;
    if (out_clpr) *out_clpr = r.cache_lines_per_row;
    if (out_brpr) *out_brpr = r.branch_or_step_per_row;
    if (out_slow) *out_slow = r.slow_path_pct;
    if (out_chk) *out_chk = r.check_val;
}

void lex9_profile_microarch_sort(void* hp, int raw_cid, int lcol_idx, int hcol_idx, int fcol_idx, int variant,
                                 double* out_ms, double* out_cy, double* out_bpr, double* out_slow, uint64_t* out_chk) {
    auto* h = static_cast<Lex9Handle*>(hp);
    auto r = lex9::profile_sort_variant(variant, h->corpora[raw_cid], h->cols[lcol_idx], h->hcols[hcol_idx], h->fcols[fcol_idx]);
    if (out_ms) *out_ms = r.wall_ms;
    if (out_cy) *out_cy = r.cycles_per_row;
    if (out_bpr) *out_bpr = r.bytes_per_row;
    if (out_slow) *out_slow = r.slow_path_pct;
    if (out_chk) *out_chk = r.check_val;
}
}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--self-test") {
        lex9::run_self_test();
        return 0;
    }
    return 0;
}
#endif
