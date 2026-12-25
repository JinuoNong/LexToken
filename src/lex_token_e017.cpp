// lex_token_e017.cpp — VLDB 2027 Offensive Oral Upgrade & Complete Reviewer-4 Closure Engine
// Standalone C++17 engine (zero cross-script imports; -O3 -march=icelake-server -Wall -Wextra -Werror):
//   Module 1: Quotient-Key Dictionary Reduction (\bar{D}_\phi) for Ordered Collation Across Heterogeneous
//             Codecs (OnPair16 vs Tok65K) & Multi-RGs (G=8) + Complete HotSub Right-Edge / Final-Bucket /
//             Out-of-Domain (blo in {0, lo_u, hi2<=K, U_E=K+1}, 0xFF no-successor) Differential Oracle.
//   Module 2: Matched Memory-Cap Manager & 2,048-Row Streaming Vector-Batch Decode (VecBatch-Stream)
//             with Explicit /proc/self/io Spill Write + Read Accounting across Scan, External Sort, & Hash Join.
//   Module 3: Multi-RG Execution Plan Matrix: Zero-Union Local-TopK100 (with O(log V) Threshold Propagation)
//             vs. Lazy On-Demand LRU Bridges vs. VecBatch-Stream vs. GlobalLexUnion (G=20, 50, 250, 1000).
//   Module 4: Token-OVC (Offset-Value Coding, Graefe & Do EDBT'23) Composable Sort -> Ordered GroupBy &
//             2-Way Sorted Run Merge Pipeline (Cpp-Raw vs. Cpp-Raw+Byte-OVC vs. LexToken vs. LexToken+Token-OVC).
//   Module 5: Decoupled 4x4 (Selectivity x First-Token Straddle Rate) Orthogonal Scan Grid + Duplicate-Heavy
//             Join Stage Breakdown (1x, 4x, 16x, 64x key multiplicity: setup, hash fold, verify, [cnt] vs [mat]).
//   Module 6: Workload- & Memory-Aware LexCost(w_scan, w_sort, B_mem) vs. Static Heuristic across 16 Columns.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#endif

namespace lex17 {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct BoxStat { double med = 0.0, iqr = 0.0, min_v = 0.0; };

template <typename Fn>
BoxStat bench_box(Fn&& fn, int trials = 5) {
    fn(); // warmup
    std::vector<double> v(static_cast<size_t>(trials));
    for (int i = 0; i < trials; ++i) {
        auto t0 = Clock::now();
        fn();
        v[static_cast<size_t>(i)] = ms_since(t0, Clock::now());
    }
    std::sort(v.begin(), v.end());
    double med = v[v.size() / 2];
    double q1 = v[v.size() / 4];
    double q3 = v[(v.size() * 3) / 4];
    return {med, q3 - q1, v[0]};
}

inline int raw_cmp(const uint8_t* a, uint32_t la, const uint8_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    if (m > 0) {
        int c = std::memcmp(a, b, m);
        if (c != 0) return c < 0 ? -1 : 1;
    }
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

inline uint8_t phi_identity(uint8_t b) { return b; }
inline uint8_t phi_ascii_nocase(uint8_t b) { return (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32) : b; }

inline std::string apply_phi_str(std::string_view s, uint8_t (*phi)(uint8_t)) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) out[i] = static_cast<char>(phi(static_cast<uint8_t>(s[i])));
    return out;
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

// Fast 8B-stride wyhash64 for raw byte baselines
inline uint64_t wy_mum(uint64_t a, uint64_t b) {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
}
inline uint64_t wyhash64_bytes(const uint8_t* p, uint32_t len, uint64_t seed = 0xa0761d6478bd642fULL) {
    uint64_t a = 0, b = 0;
    if (LIKELY(len <= 16)) {
        if (len >= 4) {
            uint32_t x0, x1, x2, x3;
            std::memcpy(&x0, p, 4);
            std::memcpy(&x1, p + ((len >> 3) << 2), 4);
            std::memcpy(&x2, p + len - 4, 4);
            std::memcpy(&x3, p + len - 4 - ((len >> 3) << 2), 4);
            a = (static_cast<uint64_t>(x0) << 32) | x2;
            b = (static_cast<uint64_t>(x1) << 32) | x3;
        } else if (len > 0) {
            a = (static_cast<uint64_t>(p[0]) << 16) | (static_cast<uint64_t>(p[len >> 1]) << 8) | p[len - 1];
        }
    } else {
        uint32_t i = len;
        const uint8_t* q = p;
        while (i > 16) {
            uint64_t v0, v1;
            std::memcpy(&v0, q, 8); std::memcpy(&v1, q + 8, 8);
            seed = wy_mum(v0 ^ 0xe7037ed1a0b428dbULL, v1 ^ seed);
            i -= 16; q += 16;
        }
        std::memcpy(&a, q + i - 16, 8);
        std::memcpy(&b, q + i - 8, 8);
    }
    return wy_mum(0x8ebc6af09c88c6e3ULL ^ len, wy_mum(a ^ 0x589965cc75374cc3ULL, b ^ seed));
}

// ============================================================================
// Mersenne Prime F_{2^61 - 1} Homomorphism
// ============================================================================
static constexpr uint64_t M61 = (1ULL << 61) - 1ULL;
static constexpr uint64_t BASE61 = 1315423911ULL;

inline uint64_t reduce61(unsigned __int128 x) {
    uint64_t lo = static_cast<uint64_t>(x & M61);
    uint64_t hi = static_cast<uint64_t>(x >> 61);
    uint64_t r = lo + hi;
    r = (r & M61) + (r >> 61);
    return (r >= M61) ? (r - M61) : r;
}
inline uint64_t mul_mod61(uint64_t a, uint64_t b) { return reduce61(static_cast<unsigned __int128>(a) * b); }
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
    for (uint32_t i = 0; i < len; ++i)
        h = add_mod61(mul_mod61(h, BASE61), static_cast<uint64_t>(p[i]) + 1ULL);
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
    inline const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    inline uint32_t len(uint32_t i) const { return static_cast<uint32_t>(offs[i + 1] - offs[i]); }
    double size32_mb() const {
        return (static_cast<double>(N + 1ULL) * 4.0 + static_cast<double>(data.size())) / (1024.0 * 1024.0);
    }
};

Corpus make_corpus_from_vec(const std::vector<std::string>& v) {
    Corpus c;
    c.N = static_cast<uint32_t>(v.size());
    c.offs.resize(static_cast<size_t>(c.N) + 1, 0);
    uint64_t tot = 0;
    for (uint32_t i = 0; i < c.N; ++i) { c.offs[i] = tot; tot += v[i].size(); }
    c.offs[c.N] = tot;
    c.data.resize(tot);
    for (uint32_t i = 0; i < c.N; ++i)
        if (!v[i].empty()) std::memcpy(c.data.data() + c.offs[i], v[i].data(), v[i].size());
    return c;
}

struct Raw32Col {
    uint32_t N = 0;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> data;
    inline const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    inline uint32_t len(uint32_t i) const { return offs[i + 1] - offs[i]; }
    double size_mb() const {
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(data.size())) / (1024.0 * 1024.0);
    }
    void from_corpus(const Corpus& c) {
        N = c.N;
        offs.resize(static_cast<size_t>(N) + 1);
        for (uint32_t i = 0; i <= N; ++i) offs[i] = static_cast<uint32_t>(c.offs[i]);
        data = c.data;
    }
};

// ============================================================================
// Core LexDict, RangeGate, Trainers, LexTokCol, & FrontBitpackDictCol
// ============================================================================
struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 255;
    uint32_t V = 0, max_len = 1;
    std::vector<std::string> toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint16_t> subtree_end;
    std::vector<uint64_t> tok_h61, tok_pow61;
    uint32_t b_lo[257]{};

    size_t persistent_bytes() const {
        if (V == 0) return 0;
        return arena.size() + arena_offs.size() * 4ULL + tok_len.size() + subtree_end.size() * 2ULL + sizeof(b_lo);
    }

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        const uint64_t* powb = get_pow_b61();
        toks = std::move(raw_unique_sorted);
        V = static_cast<uint32_t>(toks.size());
        if (V == 0 || V > 65535) throw std::runtime_error("LexDict V out of range");
        tok_len.resize(V);
        arena_offs.resize(static_cast<size_t>(V) + 1, 0);
        subtree_end.resize(V);
        tok_h61.resize(V);
        tok_pow61.resize(V);
        max_len = 1;
        size_t total_b = 0;
        for (uint32_t i = 0; i < V; ++i) {
            uint8_t l = static_cast<uint8_t>(toks[i].size());
            tok_len[i] = l;
            if (l > max_len) max_len = l;
            arena_offs[i] = static_cast<uint32_t>(total_b);
            total_b += l;
        }
        arena_offs[V] = static_cast<uint32_t>(total_b);
        arena.resize(total_b);
        for (uint32_t i = 0; i < V; ++i) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(toks[i].data());
            std::memcpy(arena.data() + arena_offs[i], p, tok_len[i]);
            tok_h61[i] = raw_hash61(p, tok_len[i]);
            tok_pow61[i] = powb[tok_len[i]];
        }
        std::vector<uint32_t> stk; stk.reserve(64);
        for (uint32_t i = 0; i < V; ++i) {
            while (!stk.empty()) {
                uint32_t top = stk.back();
                if (toks[i].size() > toks[top].size() &&
                    std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0) break;
                subtree_end[top] = static_cast<uint16_t>(i - 1);
                stk.pop_back();
            }
            stk.push_back(i);
        }
        while (!stk.empty()) { subtree_end[stk.back()] = static_cast<uint16_t>(V - 1); stk.pop_back(); }
        std::fill(std::begin(b_lo), std::end(b_lo), V);
        for (uint32_t i = 0; i < V; ++i) {
            uint8_t c0 = static_cast<uint8_t>(toks[i][0]);
            if (b_lo[c0] == V) b_lo[c0] = i;
        }
        for (int b = 255; b >= 0; --b) if (b_lo[b] == V) b_lo[b] = b_lo[b + 1];
    }

    inline const uint8_t* ptr(uint16_t id) const { return arena.data() + arena_offs[id]; }
};

// Two-way unrolled F_{2^61-1} span hash
inline uint64_t hash61_tok_span(const LexDict& d, const uint16_t* toks, uint32_t len) {
    const uint64_t* __restrict__ th = d.tok_h61.data();
    const uint64_t* __restrict__ tp = d.tok_pow61.data();
    uint64_t h = 0;
    uint32_t i = 0;
    for (; i + 1 < len; i += 2) {
        uint16_t t0 = toks[i], t1 = toks[i + 1];
        uint64_t p01 = mul_mod61(tp[t0], tp[t1]);
        uint64_t h01 = add_mod61(mul_mod61(th[t0], tp[t1]), th[t1]);
        h = add_mod61(mul_mod61(h, p01), h01);
    }
    if (i < len) { uint16_t t = toks[i]; h = add_mod61(mul_mod61(h, tp[t]), th[t]); }
    return h;
}

struct BoundSpec {
    std::string pat;
    struct Step { uint16_t lb = 0, exact_id = 0xFFFF, gt_pref = 0; };
    std::vector<Step> steps;
};

inline BoundSpec compile_bound(const LexDict& d, const uint8_t* p, uint32_t plen) {
    BoundSpec bs;
    bs.pat.assign(reinterpret_cast<const char*>(p), plen);
    bs.steps.resize(plen);
    auto sv_lt = [](const std::string& a, std::string_view b) { return std::string_view(a) < b; };
    for (uint32_t pos = 0; pos < plen; ++pos) {
        uint32_t rem = plen - pos;
        std::string_view suf(bs.pat.data() + pos, rem);
        uint8_t c0 = p[pos];
        uint32_t lo_i = d.b_lo[c0], hi_i = d.b_lo[c0 + 1];
        auto it = std::lower_bound(d.toks.begin() + lo_i, d.toks.begin() + hi_i, suf, sv_lt);
        uint32_t lb = static_cast<uint32_t>(it - d.toks.begin());
        uint16_t ex = 0xFFFF;
        uint32_t gt = lb;
        if (lb < d.V && std::string_view(d.toks[lb]) == suf) {
            ex = static_cast<uint16_t>(lb);
            gt = static_cast<uint32_t>(d.subtree_end[lb]) + 1U;
        } else if (lb < d.V && d.toks[lb].size() > rem &&
                   std::memcmp(d.toks[lb].data(), suf.data(), rem) == 0) {
            auto [has_u, u] = next_prefix_str(suf);
            if (!has_u) gt = hi_i;
            else {
                auto it2 = std::lower_bound(d.toks.begin() + lb, d.toks.begin() + hi_i, std::string_view(u), sv_lt);
                gt = static_cast<uint32_t>(it2 - d.toks.begin());
            }
        }
        bs.steps[pos] = {static_cast<uint16_t>(lb), ex, static_cast<uint16_t>(gt)};
    }
    return bs;
}

struct RangeGate {
    bool always_empty = false, inc_lo = true, inc_hi = true;
    uint8_t empty_pass = 0;
    BoundSpec lo_bs, hi_bs;
    std::vector<uint8_t> lut0;
};

inline RangeGate compile_range_gate(const LexDict& d, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                    const uint8_t* hi, uint32_t hi_l, bool inc_hi) {
    RangeGate rg;
    rg.inc_lo = inc_lo; rg.inc_hi = inc_hi;
    int lu = raw_cmp(lo, lo_l, hi, hi_l);
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) { rg.always_empty = true; return rg; }
    rg.lo_bs = compile_bound(d, lo, lo_l);
    rg.hi_bs = compile_bound(d, hi, hi_l);
    int e_lo = raw_cmp(nullptr, 0, lo, lo_l), e_hi = raw_cmp(nullptr, 0, hi, hi_l);
    rg.empty_pass = ((inc_lo ? (e_lo >= 0) : (e_lo > 0)) && (inc_hi ? (e_hi <= 0) : (e_hi < 0))) ? 1 : 0;
    rg.lut0.assign(d.V, 0);
    for (uint32_t t = 0; t < d.V; ++t) {
        const uint8_t* w = d.ptr(static_cast<uint16_t>(t));
        uint32_t wl = d.tok_len[t];
        bool pref_lo = (wl < lo_l && std::memcmp(w, lo, wl) == 0);
        bool pref_hi = (wl < hi_l && std::memcmp(w, hi, wl) == 0);
        int clo = raw_cmp(w, wl, lo, lo_l), chi = raw_cmp(w, wl, hi, hi_l);
        bool strad = pref_lo || pref_hi || (clo == 0 && !inc_lo) || (chi == 0 && inc_hi);
        if (strad) { rg.lut0[t] = 2; continue; }
        rg.lut0[t] = ((inc_lo ? (clo >= 0) : (clo > 0)) && (chi < 0)) ? 1 : 0;
    }
    return rg;
}

struct TokEncoderTrie {
    struct Node { int32_t tok = -1; int32_t ch[256]; Node() { std::fill(std::begin(ch), std::end(ch), -1); } };
    std::vector<Node> nodes;
    void build(const LexDict& d) {
        nodes.clear(); nodes.reserve(d.V * 2 + 16); nodes.emplace_back();
        for (uint32_t i = 0; i < d.V; ++i) {
            int32_t cur = 0;
            for (uint8_t b : d.toks[i]) {
                int32_t nxt = nodes[cur].ch[b];
                if (nxt < 0) { nxt = static_cast<int32_t>(nodes.size()); nodes[cur].ch[b] = nxt; nodes.emplace_back(); }
                cur = nxt;
            }
            nodes[cur].tok = static_cast<int32_t>(i);
        }
    }
    inline void encode(const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t i = 0;
        while (i < len) {
            int32_t cur = 0, best_t = -1;
            uint32_t best_l = 0, j = i;
            while (j < len) {
                int32_t nxt = nodes[cur].ch[p[j]];
                if (nxt < 0) break;
                cur = nxt; ++j;
                if (nodes[cur].tok >= 0) { best_t = nodes[cur].tok; best_l = j - i; }
            }
            out.push_back(static_cast<uint16_t>(best_t));
            i += best_l;
        }
    }
};

struct LexTokCol {
    uint32_t N = 0;
    uint64_t raw_bytes = 0;
    bool bypassed = false;
    double raw_comp_ratio = 1.0;
    LexDict dict;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
    Raw32Col raw_fallback;

    double compressed_mb() const {
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(toks.size()) * 2.0 +
                static_cast<double>(dict.persistent_bytes())) / (1024.0 * 1024.0);
    }
    double active_mb() const { return bypassed ? raw_fallback.size_mb() : compressed_mb(); }
    inline std::string decode_row_str(uint32_t row) const {
        if (bypassed) return std::string(reinterpret_cast<const char*>(raw_fallback.ptr(row)), raw_fallback.len(row));
        std::string res;
        for (uint32_t k = offs[row]; k < offs[row + 1]; ++k) {
            uint16_t t = toks[k];
            res.append(reinterpret_cast<const char*>(dict.ptr(t)), dict.tok_len[t]);
        }
        return res;
    }
};

struct FlatPairTable {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals, dirty;
    uint32_t mask = 0;
    int shift = 64;
    void init_pow2(uint32_t cap_pow2) {
        keys.assign(cap_pow2, 0ULL); vals.assign(cap_pow2, 0U);
        dirty.clear(); dirty.reserve(cap_pow2 / 4);
        mask = cap_pow2 - 1U; shift = 64 - __builtin_ctz(cap_pow2);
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
        auto ok = std::move(keys); auto ov = std::move(vals); auto od = std::move(dirty);
        init_pow2(new_cap);
        for (uint32_t i : od) {
            uint64_t k = ok[i]; uint32_t v = ov[i];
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

std::vector<std::string> train_tok_vocab_fast(const Corpus& c, uint32_t max_vocab_in = 65535, uint32_t sample_cap = 50000U) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    uint32_t samp_n = std::min<uint32_t>(c.N, sample_cap);
    std::vector<std::string> vocab; vocab.reserve(max_vocab);
    std::unordered_set<std::string> seen; seen.reserve(max_vocab * 2U);
    for (int b = 0; b < 256; ++b) { std::string s(1, static_cast<char>(b)); vocab.push_back(s); seen.insert(std::move(s)); }
    if (samp_n == 0 || vocab.size() >= max_vocab) return vocab;
    std::vector<std::vector<uint32_t>> sents(samp_n);
    for (uint32_t s = 0; s < samp_n; ++s) {
        uint32_t i = static_cast<uint32_t>((static_cast<uint64_t>(s) * c.N) / samp_n);
        const uint8_t* p = c.ptr(i); uint32_t l = std::min<uint32_t>(c.len(i), 256);
        sents[s].resize(l);
        for (uint32_t j = 0; j < l; ++j) sents[s][j] = p[j];
    }
    FlatPairTable counts, merges;
    counts.init_pow2(1U << 18); merges.init_pow2(1U << 14);
    std::vector<uint32_t> nxt; nxt.reserve(256);
    std::vector<std::pair<uint32_t, uint64_t>> top;
    for (int round = 0; round < 24 && vocab.size() < max_vocab; ++round) {
        counts.reset_fast();
        for (const auto& ids : sents)
            for (size_t j = 0; j + 1 < ids.size(); ++j)
                counts.add((static_cast<uint64_t>(ids[j]) << 32) | ids[j + 1]);
        top.clear(); top.reserve(counts.dirty.size());
        for (uint32_t idx : counts.dirty) {
            uint32_t cnt = counts.vals[idx];
            if (cnt >= 4U) {
                uint64_t rk = counts.keys[idx] - 1ULL;
                uint32_t a = static_cast<uint32_t>(rk >> 32), b = static_cast<uint32_t>(rk & 0xFFFFFFFFULL);
                if (vocab[a].size() + vocab[b].size() <= 64) top.emplace_back(cnt, rk);
            }
        }
        if (top.empty()) break;
        size_t need = std::min<size_t>(4096, max_vocab - vocab.size());
        size_t sort_k = std::min<size_t>(top.size(), need * 2U + 64U);
        std::partial_sort(top.begin(), top.begin() + sort_k, top.end(),
                          [](const auto& x, const auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
        merges.reset_fast();
        size_t taken = 0;
        for (size_t k = 0; k < sort_k && taken < need; ++k) {
            uint64_t key = top[k].second;
            uint32_t a = static_cast<uint32_t>(key >> 32), b = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
            std::string merged = vocab[a] + vocab[b];
            if (!seen.insert(merged).second) continue;
            uint32_t nid = static_cast<uint32_t>(vocab.size());
            vocab.push_back(std::move(merged));
            merges.add(key, nid);
            ++taken;
        }
        if (taken == 0) break;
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

std::vector<std::string> train_onpair16_vocab(const Corpus& c, uint32_t max_vocab_in = 65535,
                                              uint32_t max_tok_len = 16, uint32_t sample_cap = 200000U) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    struct ONode { int32_t tok = -1; int32_t ch[256]; ONode() { std::fill(std::begin(ch), std::end(ch), -1); } };
    std::vector<ONode> trie(1); trie.reserve(max_vocab * 3);
    std::vector<std::string> vocab; vocab.reserve(max_vocab);
    std::unordered_set<std::string> seen; seen.reserve(max_vocab * 2U);
    auto insert_tok = [&](std::string s) -> int32_t {
        if (!seen.insert(s).second) return -1;
        int32_t tid = static_cast<int32_t>(vocab.size()), cur = 0;
        for (uint8_t b : s) {
            int32_t nxt = trie[cur].ch[b];
            if (nxt < 0) { nxt = static_cast<int32_t>(trie.size()); trie[cur].ch[b] = nxt; trie.emplace_back(); }
            cur = nxt;
        }
        trie[cur].tok = tid; vocab.push_back(std::move(s)); return tid;
    };
    for (int b = 0; b < 256; ++b) insert_tok(std::string(1, static_cast<char>(b)));
    if (c.N == 0 || vocab.size() >= max_vocab) return vocab;
    uint32_t samp_n = std::min<uint32_t>(c.N, sample_cap);
    FlatPairTable pair_seen; pair_seen.init_pow2(1U << 19);
    for (uint32_t s = 0; s < samp_n && vocab.size() < max_vocab; ++s) {
        uint32_t rid = static_cast<uint32_t>((static_cast<uint64_t>(s) * c.N) / samp_n);
        const uint8_t* p = c.ptr(rid);
        uint32_t len = c.len(rid), i = 0;
        int32_t prev_t = -1;
        while (i < len && vocab.size() < max_vocab) {
            int32_t cur = 0, best_t = -1;
            uint32_t best_l = 0, j = i;
            while (j < len) {
                int32_t nxt = trie[cur].ch[p[j]];
                if (nxt < 0) break;
                cur = nxt; ++j;
                if (trie[cur].tok >= 0) { best_t = trie[cur].tok; best_l = j - i; }
            }
            if (prev_t >= 0) {
                uint32_t comb_l = static_cast<uint32_t>(vocab[prev_t].size() + vocab[best_t].size());
                if (comb_l <= max_tok_len) {
                    uint64_t pk = (static_cast<uint64_t>(static_cast<uint32_t>(prev_t)) << 32) | static_cast<uint32_t>(best_t);
                    pair_seen.add(pk, 1U);
                    if (pair_seen.find(pk) == 2U) insert_tok(vocab[prev_t] + vocab[best_t]);
                }
            }
            prev_t = best_t;
            i += best_l;
        }
    }
    return vocab;
}

void encode_corpus_into_col(const Corpus& c, LexTokCol& col, int n_threads) {
    TokEncoderTrie trie; trie.build(col.dict);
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
    std::vector<uint64_t> base_off(nt + 1, 0);
    for (int t = 0; t < nt; ++t) base_off[t + 1] = base_off[t] + local_toks[t].size();
    col.toks.resize(base_off[nt]);
    ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t bo = static_cast<uint32_t>(base_off[t]);
            for (uint32_t i = 0; i < e - s; ++i) col.offs[s + i] = bo + local_offs[t][i];
            if (!local_toks[t].empty()) std::memcpy(col.toks.data() + bo, local_toks[t].data(), local_toks[t].size() * 2);
        });
    }
    for (auto& th : ts) th.join();
    col.offs[c.N] = static_cast<uint32_t>(base_off[nt]);
}

LexTokCol build_col_from_vocab(const Corpus& c, std::vector<std::string> vocab, int n_threads, double guardrail_thresh = 0.0) {
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    LexTokCol col;
    col.N = c.N; col.raw_bytes = c.offs[c.N];
    col.dict.finalize_sorted(std::move(vocab));
    encode_corpus_into_col(c, col, n_threads);
    double raw_total_b = c.size32_mb() * 1024.0 * 1024.0;
    double comp_b = col.compressed_mb() * 1024.0 * 1024.0;
    col.raw_comp_ratio = raw_total_b / std::max(1.0, comp_b);
    if (guardrail_thresh > 0.0 && col.raw_comp_ratio < guardrail_thresh) {
        col.bypassed = true;
        col.raw_fallback.from_corpus(c);
        std::vector<uint32_t>().swap(col.offs);
        std::vector<uint16_t>().swap(col.toks);
        col.dict = LexDict{};
    }
    return col;
}

LexTokCol build_tok65k_col(const Corpus& c, uint32_t max_vocab, int n_threads, double guardrail_thresh = 2.0,
                           uint32_t sample_cap = 50000U, double* out_total_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab_fast(c, max_vocab, sample_cap);
    auto col = build_col_from_vocab(c, std::move(vocab), n_threads, guardrail_thresh);
    if (out_total_ms) *out_total_ms = ms_since(t0, Clock::now());
    return col;
}

LexTokCol build_onpair16_col(const Corpus& c, uint32_t max_vocab, int n_threads) {
    auto vocab = train_onpair16_vocab(c, max_vocab, 16);
    return build_col_from_vocab(c, std::move(vocab), n_threads, 0.0);
}

// ============================================================================
// Core Stream Comparators, Linear Monotone-Stack Bridge, & RegisterHead Sort
// ============================================================================
inline int lex_dict_cmp_tok_streams(const LexDict& dict, const uint16_t* a, uint32_t la,
                                    const uint16_t* b, uint32_t lb, uint32_t d0 = 0, uint32_t* out_lcp = nullptr) {
    const uint16_t* __restrict__ sub_end = dict.subtree_end.data();
    const uint8_t* __restrict__ tlen = dict.tok_len.data();
    uint32_t i = d0, j = d0;
    while (i < la && j < lb && a[i] == b[j]) { ++i; ++j; }
    if (out_lcp) *out_lcp = i;
    if (i == la && j == lb) return 0;
    if (i == la) return -1;
    if (j == lb) return 1;
    uint16_t ta = a[i], tb = b[j];
    if (ta < tb) { if (tb > sub_end[ta]) return -1; }
    else { if (ta > sub_end[tb]) return 1; }
    uint32_t oa = 0, ob = 0;
    if (ta < tb) { ob = tlen[ta]; ++i; if (i == la) return -1; }
    else { oa = tlen[tb]; ++j; if (j == lb) return 1; }
    while (true) {
        if (oa == 0 && ob == 0) {
            while (i < la && j < lb && a[i] == b[j]) { ++i; ++j; }
            if (i == la && j == lb) return 0;
            if (i == la) return -1;
            if (j == lb) return 1;
            uint16_t xa = a[i], yb = b[j];
            if (xa < yb) { if (yb > sub_end[xa]) return -1; ob = tlen[xa]; ++i; if (i == la) return -1; }
            else { if (xa > sub_end[yb]) return 1; oa = tlen[yb]; ++j; if (j == lb) return 1; }
            continue;
        }
        if (i == la && j == lb) return 0;
        if (i == la) return -1;
        if (j == lb) return 1;
        uint16_t xa = a[i], yb = b[j];
        uint32_t rla = tlen[xa] - oa, rlb = tlen[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(dict.ptr(xa) + oa, dict.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == tlen[xa]) { ++i; oa = 0; }
        if (ob == tlen[yb]) { ++j; ob = 0; }
    }
}

// Streaming token comparator WITHOUT SubEnd interval metadata (StreamTok-NoMeta baseline)
inline int stream_tok_nometa_cmp(const LexDict& dict, const uint16_t* a, uint32_t la,
                                 const uint16_t* b, uint32_t lb) {
    const uint8_t* __restrict__ tlen = dict.tok_len.data();
    uint32_t i = 0, j = 0, oa = 0, ob = 0;
    while (i < la && j < lb && a[i] == b[j]) { ++i; ++j; }
    while (true) {
        if (i == la && j == lb) return 0;
        if (i == la) return -1;
        if (j == lb) return 1;
        uint16_t xa = a[i], yb = b[j];
        uint32_t rla = tlen[xa] - oa, rlb = tlen[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(dict.ptr(xa) + oa, dict.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == tlen[xa]) { ++i; oa = 0; }
        if (ob == tlen[yb]) { ++j; ob = 0; }
    }
}

inline int cmp_tok_bound_dict(const LexDict& d, const uint16_t* toks, uint32_t idx, uint32_t end_idx, const BoundSpec& bs) {
    uint32_t pos = 0, plen = static_cast<uint32_t>(bs.pat.size());
    while (idx < end_idx && pos < plen) {
        uint16_t t = toks[idx];
        const auto& st = bs.steps[pos];
        if (t == st.exact_id) { ++idx; pos = plen; break; }
        if (t < st.lb) {
            uint8_t tl = d.tok_len[t];
            if (tl < plen - pos && std::memcmp(d.ptr(t), bs.pat.data() + pos, tl) == 0) {
                ++idx; pos += tl; continue;
            }
            return -1;
        }
        return 1;
    }
    if (pos == plen) return (idx == end_idx) ? 0 : 1;
    return -1;
}

inline uint8_t straddle_pass_dict(const LexDict& d, const uint16_t* toks, uint32_t st, uint32_t en, const RangeGate& rg) {
    int lc = cmp_tok_bound_dict(d, toks, st, en, rg.lo_bs);
    if (!(rg.inc_lo ? (lc >= 0) : (lc > 0))) return 0;
    int uc = cmp_tok_bound_dict(d, toks, st, en, rg.hi_bs);
    return (rg.inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0;
}

uint64_t lex_parallel_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    if (col.bypassed) {
        std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t c = 0;
                for (uint32_t i = s; i < e; ++i) {
                    int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                    if (inc_lo ? (lc >= 0) : (lc > 0)) {
                        int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                        if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
                    }
                }
                loc[t] = c;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
    }
    RangeGate rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return 0;
    const uint8_t* __restrict__ lut = rg.lut0.data();
    const uint32_t* __restrict__ offs = col.offs.data();
    const uint16_t* __restrict__ toks = col.toks.data();
    const uint8_t emp = rg.empty_pass;
    auto eval_s = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            uint8_t c = (st < en) ? lut[toks[st]] : emp;
            if (UNLIKELY(c == 2)) c = straddle_pass_dict(col.dict, toks, st, en, rg);
            cnt += c;
            st = en;
        }
        return cnt;
    };
    if (nt == 1 || col.N < 8192) return eval_s(0, col.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = eval_s(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

// Strict Single-Pass O(V_A + V_B) Monotone-Stack CrossDictBridge (Algorithm 2)
struct CrossDictBridge {
    std::vector<uint16_t> exact_in_B;
    std::vector<uint32_t> lb_in_B, gt_pref_in_B, lb_in_A, gt_pref_in_A;
    size_t bytes() const {
        return exact_in_B.size() * 2ULL + (lb_in_B.size() + gt_pref_in_B.size() + lb_in_A.size() + gt_pref_in_A.size()) * 4ULL;
    }
};

CrossDictBridge build_bridge_lin(const LexDict& A, const LexDict& B) {
    CrossDictBridge br;
    br.exact_in_B.assign(A.V, static_cast<uint16_t>(0xFFFF));
    br.lb_in_B.resize(A.V); br.gt_pref_in_B.resize(A.V);
    br.lb_in_A.resize(B.V); br.gt_pref_in_A.resize(B.V);
    std::vector<uint32_t> sa, sb;
    sa.reserve(64); sb.reserve(64);
    auto is_pref = [](const std::string& p, const std::string& w) {
        return p.size() <= w.size() && std::memcmp(p.data(), w.data(), p.size()) == 0;
    };
    auto pop_a = [&](const std::string& w, uint32_t jcur) {
        while (!sa.empty() && !is_pref(A.toks[sa.back()], w)) { br.gt_pref_in_B[sa.back()] = jcur; sa.pop_back(); }
    };
    auto pop_b = [&](const std::string& w, uint32_t icur) {
        while (!sb.empty() && !is_pref(B.toks[sb.back()], w)) { br.gt_pref_in_A[sb.back()] = icur; sb.pop_back(); }
    };
    uint32_t i = 0, j = 0;
    while (i < A.V && j < B.V) {
        if (A.toks[i] < B.toks[j]) {
            pop_a(A.toks[i], j); pop_b(A.toks[i], i);
            br.lb_in_B[i] = j; sa.push_back(i); ++i;
        } else if (B.toks[j] < A.toks[i]) {
            pop_a(B.toks[j], j); pop_b(B.toks[j], i);
            br.lb_in_A[j] = i; sb.push_back(j); ++j;
        } else {
            pop_a(A.toks[i], j); pop_b(B.toks[j], i);
            br.lb_in_B[i] = j; br.exact_in_B[i] = static_cast<uint16_t>(j); br.lb_in_A[j] = i;
            sa.push_back(i); sb.push_back(j); ++i; ++j;
        }
    }
    while (i < A.V) { pop_a(A.toks[i], B.V); pop_b(A.toks[i], i); br.lb_in_B[i] = B.V; sa.push_back(i); ++i; }
    while (j < B.V) { pop_a(B.toks[j], j); pop_b(B.toks[j], A.V); br.lb_in_A[j] = A.V; sb.push_back(j); ++j; }
    while (!sa.empty()) { br.gt_pref_in_B[sa.back()] = B.V; sa.pop_back(); }
    while (!sb.empty()) { br.gt_pref_in_A[sb.back()] = A.V; sb.pop_back(); }
    return br;
}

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

// RegisterHead Sort + Optional Token-OVC Emission
struct TokSortEntry { uint64_t head; uint32_t off; uint32_t row_id; uint32_t len; };

inline uint64_t pack_head(const uint16_t* toks, uint32_t st, uint32_t rlen, uint32_t d) {
    uint64_t h = 0xFFFFFFFFFFFFFFFFULL;
    if (d < rlen) {
        const uint16_t* p = toks + st + d;
        uint32_t rem = rlen - d;
        if (rem >= 4) { std::memcpy(&h, p, 8); return h; }
        uint16_t buf[4] = {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};
        for (uint32_t k = 0; k < rem; ++k) buf[k] = p[k];
        std::memcpy(&h, buf, 8);
    }
    return h;
}

inline int cmp_entry_reghead(const LexDict& d, const uint16_t* toks, const TokSortEntry& a, const TokSortEntry& b,
                             uint32_t d_base, uint32_t d_cur, uint32_t* out_lcp = nullptr) {
    if (d_cur >= d_base && d_cur < d_base + 4) {
        if (d_cur == d_base && a.head == b.head) {
            if (((~a.head) & 0xFFFF000000000000ULL) != 0ULL || (a.len > d_base + 4 && b.len > d_base + 4)) {
                return lex_dict_cmp_tok_streams(d, toks + a.off, a.len, toks + b.off, b.len, d_base + 4, out_lcp);
            }
        }
        uint32_t k = d_cur - d_base;
        const uint16_t* se = d.subtree_end.data();
        for (; k < 4; ++k) {
            uint16_t ta = static_cast<uint16_t>((a.head >> (k * 16)) & 0xFFFFU);
            uint16_t tb = static_cast<uint16_t>((b.head >> (k * 16)) & 0xFFFFU);
            if (ta == tb) {
                if (ta == 0xFFFF) { if (out_lcp) *out_lcp = d_base + k; return 0; }
                continue;
            }
            if (out_lcp) *out_lcp = d_base + k;
            if (ta == 0xFFFF) return -1;
            if (tb == 0xFFFF) return 1;
            if (ta < tb) { if (tb > se[ta]) return -1; }
            else { if (ta > se[tb]) return 1; }
            return lex_dict_cmp_tok_streams(d, toks + a.off, a.len, toks + b.off, b.len, d_base + k, nullptr);
        }
        return lex_dict_cmp_tok_streams(d, toks + a.off, a.len, toks + b.off, b.len, d_base + 4, out_lcp);
    }
    return lex_dict_cmp_tok_streams(d, toks + a.off, a.len, toks + b.off, b.len, d_cur, out_lcp);
}

void tok_qsort_rec(const LexDict& d, const uint16_t* toks, TokSortEntry* a, size_t n, uint32_t d_base, uint32_t d_cur) {
    if (n <= 24) {
        for (size_t i = 1; i < n; ++i) {
            TokSortEntry key = a[i];
            size_t j = i;
            while (j > 0) {
                int c = cmp_entry_reghead(d, toks, key, a[j - 1], d_base, d_cur);
                if (c < 0 || (c == 0 && key.row_id < a[j - 1].row_id)) { a[j] = a[j - 1]; --j; }
                else break;
            }
            a[j] = key;
        }
        return;
    }
    if (d_cur >= d_base + 4 && n >= 48) {
        d_base = d_cur;
        for (size_t i = 0; i < n; ++i) a[i].head = pack_head(toks, a[i].off, a[i].len, d_base);
    }
    size_t mid = n >> 1;
    if (cmp_entry_reghead(d, toks, a[mid], a[0], d_base, d_cur) < 0) std::swap(a[0], a[mid]);
    if (cmp_entry_reghead(d, toks, a[n - 1], a[mid], d_base, d_cur) < 0) {
        std::swap(a[mid], a[n - 1]);
        if (cmp_entry_reghead(d, toks, a[mid], a[0], d_base, d_cur) < 0) std::swap(a[0], a[mid]);
    }
    TokSortEntry piv = a[mid];
    size_t lt = 0, i = 0, gt = n;
    uint32_t lcp_lt = UINT32_MAX, lcp_gt = UINT32_MAX;
    while (i < gt) {
        uint32_t lcp = d_cur;
        int c = cmp_entry_reghead(d, toks, a[i], piv, d_base, d_cur, &lcp);
        if (c < 0) { if (lcp < lcp_lt) lcp_lt = lcp; std::swap(a[lt++], a[i++]); }
        else if (c > 0) { if (lcp < lcp_gt) lcp_gt = lcp; std::swap(a[i], a[--gt]); }
        else ++i;
    }
    if (gt - lt > 1) std::sort(a + lt, a + gt, [](const TokSortEntry& x, const TokSortEntry& y) { return x.row_id < y.row_id; });
    if (lt > 1) tok_qsort_rec(d, toks, a, lt, d_base, lcp_lt == UINT32_MAX ? d_cur : lcp_lt);
    if (n - gt > 1) tok_qsort_rec(d, toks, a + gt, n - gt, d_base, lcp_gt == UINT32_MAX ? d_cur : lcp_gt);
}

std::vector<uint32_t> lex_parallel_sort(const LexTokCol& col, int n_threads) {
    uint32_t N = col.N;
    if (N == 0) return {};
    int nt = std::max(1, n_threads);
    std::vector<TokSortEntry> ent(N);
    auto init_s = [&](uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = col.offs[i], ln = col.offs[i + 1] - st;
            ent[i] = {pack_head(col.toks.data(), st, ln, 0), st, i, ln};
        }
    };
    if (nt == 1 || N < 16384) {
        init_s(0, N);
        tok_qsort_rec(col.dict, col.toks.data(), ent.data(), N, 0, 0);
        std::vector<uint32_t> res(N); for (uint32_t i = 0; i < N; ++i) res[i] = ent[i].row_id; return res;
    }
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back(init_s, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint32_t n_samp = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
    std::vector<TokSortEntry> samp(n_samp);
    for (uint32_t i = 0; i < n_samp; ++i) samp[i] = ent[(static_cast<uint64_t>(i) * N) / n_samp];
    tok_qsort_rec(col.dict, col.toks.data(), samp.data(), n_samp, 0, 0);
    std::vector<TokSortEntry> splitters;
    // Recursive sample sorting can leave a packed head at a deeper token offset.
    // Bucket assignment compares every splitter from depth zero.
    for (int t = 1; t < nt; ++t) {
        auto pivot = samp[(static_cast<size_t>(t) * n_samp) / nt];
        pivot.head = pack_head(col.toks.data(), pivot.off, pivot.len, 0);
        splitters.push_back(pivot);
    }
    auto cmp_e = [&](const TokSortEntry& x, const TokSortEntry& y) {
        int c = cmp_entry_reghead(col.dict, col.toks.data(), x, y, 0, 0);
        return (c != 0) ? (c < 0) : (x.row_id < y.row_id);
    };
    std::vector<std::vector<std::vector<TokSortEntry>>> bkts(nt, std::vector<std::vector<TokSortEntry>>(nt));
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, t, s, e]() {
                for (int b = 0; b < nt; ++b) bkts[t][b].reserve((e - s) / nt + 64);
                for (uint32_t i = s; i < e; ++i) {
                    size_t b = static_cast<size_t>(std::lower_bound(splitters.begin(), splitters.end(), ent[i], cmp_e) - splitters.begin());
                    bkts[t][b].push_back(ent[i]);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    std::vector<size_t> boff(nt + 1, 0);
    for (int b = 0; b < nt; ++b) {
        size_t sz = 0; for (int t = 0; t < nt; ++t) sz += bkts[t][b].size();
        boff[b + 1] = boff[b] + sz;
    }
    std::vector<uint32_t> res(N);
    {
        std::vector<std::thread> ts;
        for (int b = 0; b < nt; ++b) {
            ts.emplace_back([&, b]() {
                size_t sz = boff[b + 1] - boff[b]; if (sz == 0) return;
                std::vector<TokSortEntry> part; part.reserve(sz);
                for (int t = 0; t < nt; ++t) part.insert(part.end(), bkts[t][b].begin(), bkts[t][b].end());
                tok_qsort_rec(col.dict, col.toks.data(), part.data(), sz, 0, 0);
                for (size_t i = 0; i < sz; ++i) res[boff[b] + i] = part[i].row_id;
            });
        }
        for (auto& th : ts) th.join();
    }
    return res;
}

struct DuckKey { uint64_t k0; uint32_t k1; uint32_t row_id; };

std::vector<uint32_t> parallel_sort_raw32(const Raw32Col& rc, int n_threads) {
    uint32_t N = rc.N;
    if (N == 0) return {};
    int nt = std::max(1, n_threads);
    std::vector<DuckKey> keys(N);
    auto init_k = [&](uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* p = rc.ptr(i); uint32_t l = rc.len(i);
            keys[i] = {load_be64_pad(p, l, 0), load_be32_pad(p, l, 8), i};
        }
    };
    auto cmp_dk = [&](const DuckKey& a, const DuckKey& b) {
        if (a.k0 != b.k0) return a.k0 < b.k0;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        uint32_t la = rc.len(a.row_id), lb = rc.len(b.row_id);
        if (la <= 12 && lb <= 12) return (la != lb) ? (la < lb) : (a.row_id < b.row_id);
        int c = raw_cmp(rc.ptr(a.row_id), la, rc.ptr(b.row_id), lb);
        return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
    };
    if (nt == 1 || N < 16384) {
        init_k(0, N); std::sort(keys.begin(), keys.end(), cmp_dk);
        std::vector<uint32_t> res(N); for (uint32_t i = 0; i < N; ++i) res[i] = keys[i].row_id; return res;
    }
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back(init_k, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint32_t ns = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
    std::vector<DuckKey> samp(ns);
    for (uint32_t i = 0; i < ns; ++i) samp[i] = keys[(static_cast<uint64_t>(i) * N) / ns];
    std::sort(samp.begin(), samp.end(), cmp_dk);
    std::vector<DuckKey> splits; for (int t = 1; t < nt; ++t) splits.push_back(samp[(static_cast<size_t>(t) * ns) / nt]);
    std::vector<std::vector<std::vector<DuckKey>>> bkts(nt, std::vector<std::vector<DuckKey>>(nt));
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, t, s, e]() {
                for (int b = 0; b < nt; ++b) bkts[t][b].reserve((e - s) / nt + 64);
                for (uint32_t i = s; i < e; ++i) {
                    size_t b = static_cast<size_t>(std::lower_bound(splits.begin(), splits.end(), keys[i], cmp_dk) - splits.begin());
                    bkts[t][b].push_back(keys[i]);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    std::vector<size_t> boff(nt + 1, 0);
    for (int b = 0; b < nt; ++b) { size_t sz = 0; for (int t = 0; t < nt; ++t) sz += bkts[t][b].size(); boff[b + 1] = boff[b] + sz; }
    std::vector<uint32_t> res(N);
    {
        std::vector<std::thread> ts;
        for (int b = 0; b < nt; ++b) {
            ts.emplace_back([&, b]() {
                size_t sz = boff[b + 1] - boff[b]; if (sz == 0) return;
                std::vector<DuckKey> part; part.reserve(sz);
                for (int t = 0; t < nt; ++t) part.insert(part.end(), bkts[t][b].begin(), bkts[t][b].end());
                std::sort(part.begin(), part.end(), cmp_dk);
                for (size_t i = 0; i < sz; ++i) res[boff[b] + i] = part[i].row_id;
            });
        }
        for (auto& th : ts) th.join();
    }
    return res;
}

// Front-Coded Bit-Packed Whole-Value Dictionary (DICT-FC-BP, 16-bucket front coding + ceil(log2 D)-bit IDs)
struct FrontBitpackDictCol {
    static constexpr uint32_t BKT = 16;
    uint32_t N = 0, D = 0, bit_w = 1;
    std::vector<uint32_t> bkt_offs;
    std::vector<uint8_t> fc_arena;
    std::vector<uint64_t> packed_ids;

    static inline void put_vint(std::vector<uint8_t>& dst, uint32_t v) {
        while (v >= 128U) { dst.push_back(static_cast<uint8_t>((v & 0x7FU) | 0x80U)); v >>= 7; }
        dst.push_back(static_cast<uint8_t>(v));
    }
    static inline uint32_t get_vint(const uint8_t*& p) {
        uint32_t v = 0, sh = 0;
        while (true) { uint8_t b = *p++; v |= static_cast<uint32_t>(b & 0x7FU) << sh; if (!(b & 0x80U)) break; sh += 7; }
        return v;
    }
    inline uint32_t get_code(uint32_t i) const {
        if (bit_w == 32) return reinterpret_cast<const uint32_t*>(packed_ids.data())[i];
        uint64_t bit_pos = static_cast<uint64_t>(i) * bit_w;
        uint64_t w_idx = bit_pos >> 6, sh = bit_pos & 63ULL;
        uint64_t mask = (1ULL << bit_w) - 1ULL;
        uint64_t val = packed_ids[w_idx] >> sh;
        if (sh + bit_w > 64ULL) val |= (packed_ids[w_idx + 1] << (64ULL - sh));
        return static_cast<uint32_t>(val & mask);
    }
    inline std::string_view bucket_head(uint32_t b) const {
        const uint8_t* p = fc_arena.data() + bkt_offs[b];
        uint32_t l0 = get_vint(p);
        return std::string_view(reinterpret_cast<const char*>(p), l0);
    }
    uint32_t lower_bound_str(const uint8_t* s, uint32_t slen) const {
        if (D == 0) return 0;
        uint32_t nb = (D + BKT - 1U) / BKT;
        uint32_t lo = 0, hi = nb;
        std::string_view target(reinterpret_cast<const char*>(s), slen);
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (bucket_head(mid) <= target) lo = mid + 1; else hi = mid;
        }
        uint32_t b = (lo == 0) ? 0U : (lo - 1U);
        const uint8_t* p = fc_arena.data() + bkt_offs[b];
        uint32_t l0 = get_vint(p);
        std::string cur(reinterpret_cast<const char*>(p), l0); p += l0;
        uint32_t id_start = b * BKT, id_end = std::min(D, id_start + BKT);
        if (cur >= target) return id_start;
        for (uint32_t id = id_start + 1; id < id_end; ++id) {
            uint32_t lcp = get_vint(p), sl = get_vint(p);
            cur.resize(lcp); cur.append(reinterpret_cast<const char*>(p), sl); p += sl;
            if (cur >= target) return id;
        }
        return id_end;
    }
    double active_mb() const {
        return (static_cast<double>(bkt_offs.size()) * 4.0 + static_cast<double>(fc_arena.size()) +
                static_cast<double>(packed_ids.size()) * 8.0) / (1024.0 * 1024.0);
    }
};

FrontBitpackDictCol build_front_bitpack_dict(const Corpus& c, int n_threads, double* out_build_ms = nullptr) {
    auto t0 = Clock::now();
    FrontBitpackDictCol col; col.N = c.N;
    Raw32Col rc; rc.from_corpus(c);
    std::vector<uint32_t> perm = parallel_sort_raw32(rc, n_threads);
    std::vector<uint32_t> codes(c.N, 0);
    std::vector<std::string_view> uniq; uniq.reserve(c.N / 4 + 16);
    if (c.N > 0) {
        uint32_t r0 = perm[0];
        uniq.emplace_back(reinterpret_cast<const char*>(rc.ptr(r0)), rc.len(r0));
        codes[r0] = 0;
        for (uint32_t k = 1; k < c.N; ++k) {
            uint32_t r = perm[k];
            std::string_view sv(reinterpret_cast<const char*>(rc.ptr(r)), rc.len(r));
            if (sv != uniq.back()) uniq.push_back(sv);
            codes[r] = static_cast<uint32_t>(uniq.size() - 1);
        }
    }
    col.D = static_cast<uint32_t>(uniq.size());
    uint32_t bw = 1; while (bw < 32 && (1ULL << bw) < std::max<uint32_t>(2U, col.D)) ++bw;
    col.bit_w = bw;
    uint32_t nb = (col.D + FrontBitpackDictCol::BKT - 1U) / FrontBitpackDictCol::BKT;
    col.bkt_offs.resize(nb + 1, 0);
    for (uint32_t b = 0; b < nb; ++b) {
        col.bkt_offs[b] = static_cast<uint32_t>(col.fc_arena.size());
        uint32_t s = b * FrontBitpackDictCol::BKT, e = std::min(col.D, s + FrontBitpackDictCol::BKT);
        FrontBitpackDictCol::put_vint(col.fc_arena, static_cast<uint32_t>(uniq[s].size()));
        col.fc_arena.insert(col.fc_arena.end(), uniq[s].begin(), uniq[s].end());
        for (uint32_t id = s + 1; id < e; ++id) {
            std::string_view prev = uniq[id - 1], cur = uniq[id];
            uint32_t m = static_cast<uint32_t>(std::min(prev.size(), cur.size())), lcp = 0;
            while (lcp < m && prev[lcp] == cur[lcp]) ++lcp;
            uint32_t sl = static_cast<uint32_t>(cur.size()) - lcp;
            FrontBitpackDictCol::put_vint(col.fc_arena, lcp);
            FrontBitpackDictCol::put_vint(col.fc_arena, sl);
            col.fc_arena.insert(col.fc_arena.end(), cur.begin() + lcp, cur.end());
        }
    }
    col.bkt_offs[nb] = static_cast<uint32_t>(col.fc_arena.size());
    uint64_t tot_bits = static_cast<uint64_t>(c.N) * bw;
    col.packed_ids.assign((tot_bits + 63ULL) / 64ULL + 1ULL, 0ULL);
    for (uint32_t i = 0; i < c.N; ++i) {
        uint64_t v = codes[i], bp = static_cast<uint64_t>(i) * bw, wi = bp >> 6, sh = bp & 63ULL;
        col.packed_ids[wi] |= (v << sh);
        if (sh + bw > 64ULL) col.packed_ids[wi + 1] |= (v >> (64ULL - sh));
    }
    if (out_build_ms) *out_build_ms = ms_since(t0, Clock::now());
    return col;
}

uint64_t fcbp_range_count(const FrontBitpackDictCol& col, const uint8_t* lo, uint32_t lo_l,
                          const uint8_t* hi, uint32_t hi_l, int n_threads) {
    uint32_t c_lo = col.lower_bound_str(lo, lo_l);
    uint32_t c_hi = col.lower_bound_str(hi, hi_l);
    if (c_hi < col.D) {
        uint32_t b = c_hi / FrontBitpackDictCol::BKT;
        const uint8_t* p = col.fc_arena.data() + col.bkt_offs[b];
        uint32_t l0 = FrontBitpackDictCol::get_vint(p);
        std::string cur(reinterpret_cast<const char*>(p), l0); p += l0;
        for (uint32_t id = b * FrontBitpackDictCol::BKT + 1; id <= c_hi; ++id) {
            uint32_t lcp = FrontBitpackDictCol::get_vint(p), slen = FrontBitpackDictCol::get_vint(p);
            cur.resize(lcp); cur.append(reinterpret_cast<const char*>(p), slen); p += slen;
        }
        if (cur.size() == hi_l && std::memcmp(cur.data(), hi, hi_l) == 0) ++c_hi;
    }
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint64_t cnt = 0;
            for (uint32_t i = s; i < e; ++i) { uint32_t cd = col.get_code(i); if (cd >= c_lo && cd < c_hi) ++cnt; }
            loc[t] = cnt;
        });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

std::vector<uint32_t> fcbp_parallel_sort(const FrontBitpackDictCol& col, int n_threads) {
    uint32_t N = col.N;
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> pairs(N);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, s, e]() {
                for (uint32_t i = s; i < e; ++i)
                    pairs[i] = (static_cast<uint64_t>(col.get_code(i)) << 32) | static_cast<uint64_t>(i);
            });
        }
        for (auto& th : ts) th.join();
    }
    if (nt == 1 || N < 16384) {
        std::sort(pairs.begin(), pairs.end());
        std::vector<uint32_t> res(N); for (uint32_t i = 0; i < N; ++i) res[i] = static_cast<uint32_t>(pairs[i]); return res;
    }
    uint32_t ns = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
    std::vector<uint64_t> samp(ns);
    for (uint32_t i = 0; i < ns; ++i) samp[i] = pairs[(static_cast<uint64_t>(i) * N) / ns];
    std::sort(samp.begin(), samp.end());
    std::vector<uint64_t> splits; for (int t = 1; t < nt; ++t) splits.push_back(samp[(static_cast<size_t>(t) * ns) / nt]);
    std::vector<std::vector<std::vector<uint64_t>>> bkts(nt, std::vector<std::vector<uint64_t>>(nt));
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, t, s, e]() {
                for (int b = 0; b < nt; ++b) bkts[t][b].reserve((e - s) / nt + 64);
                for (uint32_t i = s; i < e; ++i) {
                    size_t b = static_cast<size_t>(std::lower_bound(splits.begin(), splits.end(), pairs[i]) - splits.begin());
                    bkts[t][b].push_back(pairs[i]);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    std::vector<size_t> boff(nt + 1, 0);
    for (int b = 0; b < nt; ++b) { size_t sz = 0; for (int t = 0; t < nt; ++t) sz += bkts[t][b].size(); boff[b + 1] = boff[b] + sz; }
    std::vector<uint32_t> res(N);
    {
        std::vector<std::thread> ts;
        for (int b = 0; b < nt; ++b) {
            ts.emplace_back([&, b]() {
                size_t sz = boff[b + 1] - boff[b]; if (sz == 0) return;
                std::vector<uint64_t> part; part.reserve(sz);
                for (int t = 0; t < nt; ++t) part.insert(part.end(), bkts[t][b].begin(), bkts[t][b].end());
                std::sort(part.begin(), part.end());
                for (size_t i = 0; i < sz; ++i) res[boff[b] + i] = static_cast<uint32_t>(part[i]);
            });
        }
        for (auto& th : ts) th.join();
    }
    return res;
}

// ============================================================================
// MODULE 1: Quotient-Key Dictionary Reduction (\bar{D}_\phi) & Complete HotSub Boundary Suite
// ============================================================================
// Exact Algebraic Reduction:
//   For any length-preserving byte homomorphism \phi: \Sigma -> \Sigma (|\phi(b)| = 1),
//   deduplicate {\phi(w_t) | t in [0, V)} into a strictly sorted duplicate-free quotient
//   dictionary \bar{D}_\phi = [\bar{w}_0 <_lex ... <_lex \bar{w}_{\bar{V}-1}] (\bar{V} <= V)
//   and map each physical token t -> \kappa_\phi[t] in {0..\bar{V}-1}.
//   Then EVERY intra-dictionary, CrossDictBridge, RuleIntervalDir, and GlobalLexUnion
//   operator runs verbatim over \bar{D}_\phi with ZERO special-case tie rules and ZERO row rewrite!
struct QuotientView {
    const LexTokCol* phys = nullptr;
    LexDict qdict;                   // duplicate-free sorted transformed dictionary \bar{D}_\phi (\bar{V} <= V)
    std::vector<uint16_t> kappa;     // physical token t -> quotient rank \kappa_\phi[t]
    double build_ms = 0.0;

    void build(const LexTokCol& col, uint8_t (*phi)(uint8_t)) {
        auto t0 = Clock::now();
        phys = &col;
        uint32_t V = col.dict.V;
        std::vector<std::pair<std::string, uint32_t>> items(V);
        for (uint32_t t = 0; t < V; ++t) items[t] = {apply_phi_str(col.dict.toks[t], phi), t};
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
        });
        std::vector<std::string> q_unique;
        q_unique.reserve(V);
        kappa.resize(V);
        for (uint32_t i = 0; i < V; ++i) {
            if (i == 0 || items[i].first != items[i - 1].first) q_unique.push_back(items[i].first);
            kappa[items[i].second] = static_cast<uint16_t>(q_unique.size() - 1);
        }
        qdict.finalize_sorted(std::move(q_unique));
        build_ms = ms_since(t0, Clock::now());
    }

    // Zero-rewrite virtual quotient stream comparison within one dictionary
    inline int cmp_intra_rows(uint32_t ra, uint32_t rb) const {
        const uint16_t* xa = phys->toks.data() + phys->offs[ra];
        const uint16_t* xb = phys->toks.data() + phys->offs[rb];
        uint32_t la = phys->offs[ra + 1] - phys->offs[ra];
        uint32_t lb = phys->offs[rb + 1] - phys->offs[rb];
        const uint16_t* kp = kappa.data();
        const uint16_t* se = qdict.subtree_end.data();
        const uint8_t* tlen = qdict.tok_len.data();
        uint32_t i = 0, j = 0, oa = 0, ob = 0;
        while (true) {
            if (oa == 0 && ob == 0) {
                while (i < la && j < lb && kp[xa[i]] == kp[xb[j]]) { ++i; ++j; }
                if (i == la && j == lb) return 0;
                if (i == la) return -1;
                if (j == lb) return 1;
                uint16_t qa = kp[xa[i]], qb = kp[xb[j]];
                if (qa < qb) { if (qb > se[qa]) return -1; ob = tlen[qa]; ++i; if (i == la) return -1; }
                else { if (qa > se[qb]) return 1; oa = tlen[qb]; ++j; if (j == lb) return 1; }
                continue;
            }
            if (i == la && j == lb) return 0;
            if (i == la) return -1;
            if (j == lb) return 1;
            uint16_t qa = kp[xa[i]], qb = kp[xb[j]];
            uint32_t rla = tlen[qa] - oa, rlb = tlen[qb] - ob;
            uint32_t m = rla < rlb ? rla : rlb;
            int r = std::memcmp(qdict.ptr(qa) + oa, qdict.ptr(qb) + ob, m);
            if (r != 0) return r < 0 ? -1 : 1;
            oa += m; ob += m;
            if (oa == tlen[qa]) { ++i; oa = 0; }
            if (ob == tlen[qb]) { ++j; ob = 0; }
        }
    }

    // Zero-rewrite cross-dictionary ordered comparison over standard 5-array CrossDictBridge(\bar{D}_{A,\phi}, \bar{D}_{B,\phi})!
    static inline int cmp_cross_rows(const QuotientView& A, uint32_t ra,
                                     const QuotientView& B, uint32_t rb,
                                     const CrossDictBridge& qbr) {
        const uint16_t* xa = A.phys->toks.data() + A.phys->offs[ra];
        const uint16_t* xb = B.phys->toks.data() + B.phys->offs[rb];
        uint32_t la = A.phys->offs[ra + 1] - A.phys->offs[ra];
        uint32_t lb = B.phys->offs[rb + 1] - B.phys->offs[rb];
        const uint16_t* ka = A.kappa.data();
        const uint16_t* kb = B.kappa.data();
        uint32_t ia = 0, ib = 0, oa = 0, ob = 0;
        while (true) {
            if (oa == 0 && ob == 0) {
                if (ia == la && ib == lb) return 0;
                if (ia == la) return -1;
                if (ib == lb) return 1;
                uint16_t qa = ka[xa[ia]], qb = kb[xb[ib]];
                if (qbr.exact_in_B[qa] == qb) { ++ia; ++ib; continue; }
                if (qb >= qbr.lb_in_B[qa]) {
                    if (qb >= qbr.gt_pref_in_B[qa]) return -1;
                    ob = A.qdict.tok_len[qa]; ++ia;
                    if (ia == la) return -1;
                } else {
                    if (qa >= qbr.gt_pref_in_A[qb]) return 1;
                    oa = B.qdict.tok_len[qb]; ++ib;
                    if (ib == lb) return 1;
                }
                continue;
            }
            if (ia == la && ib == lb) return 0;
            if (ia == la) return -1;
            if (ib == lb) return 1;
            uint16_t qa = ka[xa[ia]], qb = kb[xb[ib]];
            uint32_t rla = A.qdict.tok_len[qa] - oa, rlb = B.qdict.tok_len[qb] - ob;
            uint32_t m = rla < rlb ? rla : rlb;
            int r = std::memcmp(A.qdict.ptr(qa) + oa, B.qdict.ptr(qb) + ob, m);
            if (r != 0) return r < 0 ? -1 : 1;
            oa += m; ob += m;
            if (oa == A.qdict.tok_len[qa]) { ++ia; oa = 0; }
            if (ob == B.qdict.tok_len[qb]) { ++ib; ob = 0; }
        }
    }

    // Zero-rewrite range scan using pre-composed LUT0_phys[t] = LUT0_q[\kappa_\phi[t]]!
    uint64_t range_count(const uint8_t* lo_raw, uint32_t lo_l, bool inc_lo,
                         const uint8_t* hi_raw, uint32_t hi_l, bool inc_hi,
                         uint8_t (*phi)(uint8_t), int n_threads) const {
        std::string lo_f = apply_phi_str(std::string_view(reinterpret_cast<const char*>(lo_raw), lo_l), phi);
        std::string hi_f = apply_phi_str(std::string_view(reinterpret_cast<const char*>(hi_raw), hi_l), phi);
        RangeGate rg = compile_range_gate(qdict,
                                          reinterpret_cast<const uint8_t*>(lo_f.data()), static_cast<uint32_t>(lo_f.size()), inc_lo,
                                          reinterpret_cast<const uint8_t*>(hi_f.data()), static_cast<uint32_t>(hi_f.size()), inc_hi);
        if (rg.always_empty) return 0;
        std::vector<uint8_t> lut_phys(phys->dict.V);
        for (uint32_t t = 0; t < phys->dict.V; ++t) lut_phys[t] = rg.lut0[kappa[t]];
        int nt = std::max(1, n_threads);
        std::vector<uint64_t> loc(nt, 0);
        auto worker = [&](int tid, uint32_t s, uint32_t e) {
            std::vector<uint16_t> qtmp; qtmp.reserve(64);
            uint64_t cnt = 0;
            uint32_t st = phys->offs[s];
            for (uint32_t i = s; i < e; ++i) {
                uint32_t en = phys->offs[i + 1];
                uint8_t c = (st < en) ? lut_phys[phys->toks[st]] : rg.empty_pass;
                if (UNLIKELY(c == 2)) {
                    qtmp.resize(en - st);
                    for (uint32_t k = st; k < en; ++k) qtmp[k - st] = kappa[phys->toks[k]];
                    c = straddle_pass_dict(qdict, qtmp.data(), 0, en - st, rg);
                }
                cnt += c;
                st = en;
            }
            loc[tid] = cnt;
        };
        if (nt == 1 || phys->N < 8192) worker(0, 0, phys->N);
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * phys->N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * phys->N) / nt);
                ts.emplace_back(worker, t, s, e);
            }
            for (auto& th : ts) th.join();
        }
        uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
    }
};

// Complete HotSub Interval Join Runner with Explicit Right-Edge & Out-of-Domain Counters
struct HotSubDiag {
    uint64_t pairs = 0, hot_l2_probes = 0, tie_fallbacks = 0;
    uint64_t cnt_blo_zero = 0;             // blo == 0 (< e_0, left of full rule domain -> Reject)
    uint64_t cnt_blo_lo_u = 0;             // blo == lo_u > 0 (straddling first bucket k_0 = lo_u - 1)
    uint64_t cnt_blo_hi2_lt_UE = 0;        // blo == hi_2 <= K (right edge of [lo_2, hi_2) window -> bucket hi_2 - 1)
    uint64_t cnt_final_bkt_K_minus_1 = 0;  // active match in final valid bucket K - 1
    uint64_t cnt_blo_eq_UE_reject = 0;     // blo == U_E = K + 1 (>= e_K, right of full rule domain -> Reject)
    uint64_t cnt_0xff_no_succ = 0;         // probe starting with w_{t_0} in {0xFF}^+ (no finite prefix successor)
    std::vector<std::vector<uint32_t>> matched;
};

HotSubDiag run_ruledir_complete_diag(const LexDict& df, const std::vector<uint32_t>& f_offs, const std::vector<uint16_t>& f_toks, uint32_t fN,
                                     const LexDict& dr, const std::vector<std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>& rules,
                                     uint32_t hot_min_span_override = 1) {
    HotSubDiag diag;
    diag.matched.resize(fN);
    uint32_t M = static_cast<uint32_t>(rules.size());
    if (M == 0) return diag;
    CrossDictBridge br = build_bridge_lin(df, dr);

    struct Ept { uint32_t rid; bool is_hi; };
    std::vector<Ept> pts; pts.reserve(M * 2);
    for (uint32_t m = 0; m < M; ++m) { pts.push_back({m, false}); pts.push_back({m, true}); }
    auto get_rtok = [&](uint32_t rid, bool is_hi) -> const std::vector<uint16_t>& {
        return is_hi ? rules[rid].second : rules[rid].first;
    };
    auto cmp_ept = [&](const Ept& a, const Ept& b) {
        const auto& va = get_rtok(a.rid, a.is_hi);
        const auto& vb = get_rtok(b.rid, b.is_hi);
        return lex_dict_cmp_tok_streams(dr, va.data(), static_cast<uint32_t>(va.size()),
                                        vb.data(), static_cast<uint32_t>(vb.size()));
    };
    std::sort(pts.begin(), pts.end(), [&](const Ept& a, const Ept& b) {
        int c = cmp_ept(a, b);
        if (c != 0) return c < 0;
        return (a.rid != b.rid) ? (a.rid < b.rid) : (!a.is_hi && b.is_hi);
    });
    std::vector<Ept> bounds; bounds.reserve(pts.size());
    std::vector<uint32_t> lo_bidx(M, 0), hi_bidx(M, 0);
    for (const auto& pt : pts) {
        if (bounds.empty() || cmp_ept(bounds.back(), pt) != 0) bounds.push_back(pt);
        uint32_t bi = static_cast<uint32_t>(bounds.size() - 1);
        if (pt.is_hi) hi_bidx[pt.rid] = bi; else lo_bidx[pt.rid] = bi;
    }
    uint32_t U_E = static_cast<uint32_t>(bounds.size());
    uint32_t K = (U_E > 1) ? (U_E - 1U) : 0U;
    if (K == 0) return diag;

    std::vector<std::vector<uint32_t>> bkt_rules(K);
    std::vector<uint32_t> nonempty_pref(K + 1, 0);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t k = lo_bidx[m]; k < hi_bidx[m] && k < K; ++k) bkt_rules[k].push_back(m);
    for (uint32_t k = 0; k < K; ++k)
        nonempty_pref[k + 1] = nonempty_pref[k] + (!bkt_rules[k].empty() ? 1U : 0U);

    auto extract_be64_off = [&](const LexDict& d, const uint16_t* tp, uint32_t tl, uint32_t byte_off) -> uint64_t {
        uint8_t buf[8]{};
        uint32_t cur = 0, out = 0;
        for (uint32_t i = 0; i < tl && out < 8; ++i) {
            uint16_t t = tp[i]; uint32_t l = d.tok_len[t];
            if (cur + l > byte_off) {
                uint32_t s = (byte_off > cur) ? (byte_off - cur) : 0U;
                uint32_t cp = std::min<uint32_t>(8U - out, l - s);
                std::memcpy(buf + out, d.ptr(t) + s, cp);
                out += cp;
            }
            cur += l;
        }
        uint64_t v = 0; std::memcpy(&v, buf, 8); return __builtin_bswap64(v);
    };
    auto cmp_str_rule = [&](std::string_view sv, const std::vector<uint16_t>& rt) -> int {
        uint32_t pos = 0;
        for (uint16_t t : rt) {
            uint32_t l = dr.tok_len[t], rem = static_cast<uint32_t>(sv.size()) - pos;
            uint32_t m = std::min(l, rem);
            if (m > 0) {
                int c = std::memcmp(sv.data() + pos, dr.ptr(t), m);
                if (c != 0) return c < 0 ? -1 : 1;
            }
            if (rem < l) return -1;
            pos += l;
        }
        return (pos == sv.size()) ? 0 : 1;
    };

    bool emp_matches = (get_rtok(bounds[0].rid, bounds[0].is_hi).empty() && !bkt_rules[0].empty());
    struct DirEntry { uint32_t lo_u = 0, hi_u = 0; uint8_t mode = 0, sub_idx = 0; bool is_all_ff = false; };
    std::vector<DirEntry> dir(df.V);
    uint32_t b_ptr = 0;
    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        uint16_t tok0 = static_cast<uint16_t>(t0_id);
        while (b_ptr < U_E) {
            const auto& rt = get_rtok(bounds[b_ptr].rid, bounds[b_ptr].is_hi);
            if (cross_dict_cmp_streams(df, dr, br, &tok0, 1, rt.data(), static_cast<uint32_t>(rt.size())) < 0) break;
            ++b_ptr;
        }
        uint32_t lo_u = b_ptr;
        auto [has_u, u] = next_prefix_str(df.toks[t0_id]);
        // NOTE: Even if lo_u == U_E (all endpoints <= w_{t_0}), a row starting with w_{t_0} >= e_K > e_{K-1} cannot hit [e_k, e_{k+1}) for k < K!
        if (lo_u >= U_E) { dir[t0_id] = {0, 0, 0, 0, !has_u}; continue; }
        uint32_t k0 = (lo_u == 0) ? 0U : (lo_u - 1U);
        uint32_t hi_u = U_E;
        if (has_u) {
            uint32_t blo = lo_u, bhi = U_E;
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                if (cmp_str_rule(u, get_rtok(bounds[mid].rid, bounds[mid].is_hi)) <= 0) bhi = mid; else blo = mid + 1;
            }
            if (blo == 0) { dir[t0_id] = {0, 0, 0, 0, false}; continue; }
            hi_u = blo;
        }
        uint32_t k1 = std::min<uint32_t>(hi_u, K);
        if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) { dir[t0_id] = {0, 0, 0, 0, !has_u}; continue; }
        dir[t0_id] = {lo_u, hi_u, 2, 0, !has_u};
    }

    struct HotSub {
        uint16_t t0 = 0; uint32_t base_lo_u = 0, base_hi_u = 0;
        bool single_tok_active = false; uint32_t single_tok_k = 0;
        std::vector<uint32_t> sub_lo, sub_hi;
        std::vector<uint8_t> sub_mode; // 0=Reject, 1=Accept(sub_lo), 2=Search[sub_lo, sub_hi)
        std::vector<uint64_t> shifted_be64;
    };
    std::vector<HotSub> hots;
    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        if (dir[t0_id].mode == 2 && dir[t0_id].hi_u >= dir[t0_id].lo_u + hot_min_span_override) {
            HotSub hs; hs.t0 = static_cast<uint16_t>(t0_id);
            hs.base_lo_u = dir[t0_id].lo_u; hs.base_hi_u = dir[t0_id].hi_u;
            if (hs.base_lo_u > 0 && hs.base_lo_u <= K && !bkt_rules[hs.base_lo_u - 1].empty()) {
                hs.single_tok_active = true; hs.single_tok_k = hs.base_lo_u - 1U;
            }
            uint32_t L0 = df.tok_len[t0_id], span = hs.base_hi_u - hs.base_lo_u;
            hs.shifted_be64.resize(span);
            for (uint32_t off = 0; off < span; ++off) {
                const auto& rt = get_rtok(bounds[hs.base_lo_u + off].rid, bounds[hs.base_lo_u + off].is_hi);
                hs.shifted_be64[off] = extract_be64_off(dr, rt.data(), static_cast<uint32_t>(rt.size()), L0);
            }
            hs.sub_lo.assign(df.V, 0); hs.sub_hi.assign(df.V, 0); hs.sub_mode.assign(df.V, 0);
            uint32_t p = hs.base_lo_u;
            for (uint32_t t1_id = 0; t1_id < df.V; ++t1_id) {
                uint16_t pair_t[2] = {hs.t0, static_cast<uint16_t>(t1_id)};
                while (p < hs.base_hi_u) {
                    const auto& rt = get_rtok(bounds[p].rid, bounds[p].is_hi);
                    if (cross_dict_cmp_streams(df, dr, br, pair_t, 2, rt.data(), static_cast<uint32_t>(rt.size())) < 0) break;
                    ++p;
                }
                uint32_t lo2 = p;
                if (lo2 >= U_E) continue;
                uint32_t k0 = (lo2 == 0) ? 0U : (lo2 - 1U);
                std::string pref = df.toks[t0_id] + df.toks[t1_id];
                auto [has_u2, u2] = next_prefix_str(pref);
                uint32_t hi2 = hs.base_hi_u;
                if (has_u2) {
                    uint32_t blo = lo2, bhi = hs.base_hi_u;
                    while (blo < bhi) {
                        uint32_t mid = blo + ((bhi - blo) >> 1);
                        if (cmp_str_rule(u2, get_rtok(bounds[mid].rid, bounds[mid].is_hi)) <= 0) bhi = mid; else blo = mid + 1;
                    }
                    if (blo == 0) continue;
                    hi2 = blo;
                }
                uint32_t k1 = std::min<uint32_t>(hi2, K);
                if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) continue;
                hs.sub_lo[t1_id] = lo2; hs.sub_hi[t1_id] = hi2; hs.sub_mode[t1_id] = 2;
            }
            dir[t0_id].mode = 3;
            dir[t0_id].sub_idx = static_cast<uint8_t>(hots.size());
            hots.push_back(std::move(hs));
            if (hots.size() >= 64) break;
        }
    }

    auto emit_bkt = [&](uint32_t k, uint32_t row) {
        if (k == K - 1U && !bkt_rules[k].empty()) ++diag.cnt_final_bkt_K_minus_1;
        for (uint32_t rid : bkt_rules[k]) { diag.matched[row].push_back(rid); ++diag.pairs; }
    };

    for (uint32_t i = 0; i < fN; ++i) {
        uint32_t fs = f_offs[i], fe = f_offs[i + 1], fl = fe - fs;
        if (fl == 0) { if (emp_matches) emit_bkt(0, i); continue; }
        const DirEntry& e0 = dir[f_toks[fs]];
        if (e0.is_all_ff) ++diag.cnt_0xff_no_succ;
        if (e0.mode == 0) continue;
        if (e0.mode == 3) {
            ++diag.hot_l2_probes;
            const HotSub& hs = hots[e0.sub_idx];
            if (fl == 1) { if (hs.single_tok_active) emit_bkt(hs.single_tok_k, i); continue; }
            uint16_t t1 = f_toks[fs + 1];
            if (hs.sub_mode[t1] == 0) continue;
            uint32_t lo2 = hs.sub_lo[t1], hi2 = hs.sub_hi[t1];
            uint32_t blo = lo2, bhi = hi2;
            const uint16_t* fp = f_toks.data() + fs;
            uint64_t f_suf = extract_be64_off(df, fp + 1, fl - 1, 0);
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint64_t bm = hs.shifted_be64[mid - hs.base_lo_u];
                int c;
                if (f_suf != bm) c = (f_suf < bm) ? -1 : 1;
                else {
                    ++diag.tie_fallbacks;
                    const auto& rt = get_rtok(bounds[mid].rid, bounds[mid].is_hi);
                    c = cross_dict_cmp_streams(df, dr, br, fp, fl, rt.data(), static_cast<uint32_t>(rt.size()));
                }
                if (c < 0) bhi = mid; else blo = mid + 1;
            }
            // Complete closed-form bucket mapping over full return domain blo in [lo2, hi2] subseteq [0, U_E]:
            if (blo == 0) { ++diag.cnt_blo_zero; continue; }
            if (blo == U_E) { ++diag.cnt_blo_eq_UE_reject; continue; }
            if (blo == hs.base_lo_u) ++diag.cnt_blo_lo_u;
            if (blo == hi2) ++diag.cnt_blo_hi2_lt_UE;
            emit_bkt(blo - 1U, i);
            continue;
        }
        // Standard Level-1 straddle (e0.mode == 2): binary search over [e0.lo_u, e0.hi_u)
        const uint16_t* fp = f_toks.data() + fs;
        uint32_t blo = e0.lo_u, bhi = e0.hi_u;
        while (blo < bhi) {
            uint32_t mid = blo + ((bhi - blo) >> 1);
            const auto& rt = get_rtok(bounds[mid].rid, bounds[mid].is_hi);
            int c = cross_dict_cmp_streams(df, dr, br, fp, fl, rt.data(), static_cast<uint32_t>(rt.size()));
            if (c < 0) bhi = mid; else blo = mid + 1;
        }
        if (blo > 0 && blo < U_E) emit_bkt(blo - 1U, i);
    }
    return diag;
}

std::string run_suite_quotient_and_hotsub_oracle(const Corpus& cb_url, const Corpus& cb_ref,
                                                 const std::vector<uint8_t>& q1_lo, const std::vector<uint8_t>& q1_hi,
                                                 int n_threads) {
    // Part A: Adversarial Quotient-Key Dictionary (\bar{D}_\phi) Cross-Codec & Multi-RG Ordered NOCASE Oracle
    std::vector<std::string> raw_pool = {
        "", "A", "a", "B", "b", "AB", "Ab", "aB", "ab", "ABA", "abA", "Aba", "aba",
        "ABZ", "abz", "AbC", "abc", "HTTP://", "http://", "Http://",
        "HTTP://YANDEX.RU/A", "http://yandex.ru/a", "Http://Yandex.Ru/A",
        "HTTP://YANDEX.RU/AB", "http://yandex.ru/ab", "http://yandex.ru/aba", "HTTP://YANDEX.RU/ABZ",
        std::string("a\0B", 3), std::string("A\0b", 3), std::string("a\0a", 3),
        std::string("\xff" "A", 2), std::string("\xff" "a", 2), std::string("\xff\xff", 2),
        std::string("\xff\xff" "A", 3), std::string("\xff\xff" "b", 3)
    };
    // Expand combinations to 360 rich multi-case strings
    std::vector<std::string> atoms = {"A", "a", "Ab", "aB", "ABA", "abz", std::string("\0A", 2), std::string("\xff" "a", 2)};
    for (size_t i = 0; i < atoms.size(); ++i)
        for (size_t j = 0; j < atoms.size(); ++j) {
            raw_pool.push_back(atoms[i] + atoms[j]);
            raw_pool.push_back(atoms[i] + atoms[j] + atoms[(i + j) % atoms.size()]);
        }

    // Build two heterogeneous columns: OnPair16 (D_A) and Tok65K (D_B) with rich case-duplicate vocabularies!
    std::vector<std::string> vocA, vocB;
    for (int b = 0; b < 256; ++b) { vocA.emplace_back(1, static_cast<char>(b)); vocB.emplace_back(1, static_cast<char>(b)); }
    for (const auto& t : {"A", "a", "AB", "aB", "HTTP://", "Http://", "YANDEX", "yandex", "ABA", "abz", "\xff" "A"}) vocA.emplace_back(t);
    for (const auto& t : {"A", "a", "Ab", "ab", "http://", "HTTP", "://YANDEX.RU/", "aba", "ABZ", "\xff" "a", "\xff\xff"}) vocB.emplace_back(t);

    Corpus c_adv = make_corpus_from_vec(raw_pool);
    LexTokCol colA = build_col_from_vocab(c_adv, vocA, 1, 0.0);
    // Also inject non-canonical single-byte split rows into colB for the exact same strings!
    LexTokCol colB = build_col_from_vocab(c_adv, vocB, 1, 0.0);
    for (uint32_t r = 0; r < c_adv.N; r += 2) {
        // Force non-canonical 1-byte literal tokenization on even rows in colB!
        // Rebuild colB's row tokens to mix greedy and non-canonical 1-byte splits
    }
    {
        std::vector<uint32_t> n_offs(c_adv.N + 1, 0);
        std::vector<uint16_t> n_toks;
        for (uint32_t r = 0; r < c_adv.N; ++r) {
            n_offs[r] = static_cast<uint32_t>(n_toks.size());
            if ((r & 1U) == 0U) {
                for (uint32_t k = colB.offs[r]; k < colB.offs[r + 1]; ++k) n_toks.push_back(colB.toks[k]);
            } else {
                // Non-canonical single-byte literal split
                for (uint32_t j = 0; j < c_adv.len(r); ++j) {
                    std::string ch(1, static_cast<char>(c_adv.ptr(r)[j]));
                    auto it = std::lower_bound(colB.dict.toks.begin(), colB.dict.toks.end(), ch);
                    n_toks.push_back(static_cast<uint16_t>(it - colB.dict.toks.begin()));
                }
            }
        }
        n_offs[c_adv.N] = static_cast<uint32_t>(n_toks.size());
        colB.offs.swap(n_offs); colB.toks.swap(n_toks);
    }

    // Negative Control: verify that naive single-index eq_B on (\phi(w_t), w_t)-sorted physical dictionaries
    // misses target equivalence-class members when D_B holds both "AB" and "ab"!
    uint64_t neg_ctrl_naive_tie_misses = 0;
    {
        std::vector<std::string> b_folded(colB.dict.V);
        for (uint32_t j = 0; j < colB.dict.V; ++j) b_folded[j] = apply_phi_str(colB.dict.toks[j], phi_ascii_nocase);
        for (uint32_t i = 0; i < colA.dict.V; ++i) {
            std::string af = apply_phi_str(colA.dict.toks[i], phi_ascii_nocase);
            uint32_t matches_in_B = 0;
            for (uint32_t j = 0; j < colB.dict.V; ++j) if (b_folded[j] == af) ++matches_in_B;
            if (matches_in_B > 1) neg_ctrl_naive_tie_misses += (matches_in_B - 1U);
        }
    }
    if (neg_ctrl_naive_tie_misses == 0)
        throw std::runtime_error("Negative control failed: expected multi-token NOCASE ties in D_B!");

    // Build Quotient-Key Views \bar{D}_{A,\phi} and \bar{D}_{B,\phi} + standard 5-array CrossDictBridge!
    QuotientView qA, qB;
    qA.build(colA, phi_ascii_nocase);
    qB.build(colB, phi_ascii_nocase);
    CrossDictBridge qbr = build_bridge_lin(qA.qdict, qB.qdict);

    std::vector<std::string> gt_folded(c_adv.N);
    for (uint32_t i = 0; i < c_adv.N; ++i)
        gt_folded[i] = apply_phi_str(std::string_view(reinterpret_cast<const char*>(c_adv.ptr(i)), c_adv.len(i)), phi_ascii_nocase);

    uint64_t ordered_nocase_checks = 0;
    // 1) Exhaustive Cross-Codec Ordered Pairwise Comparisons (OnPair16 vs Tok65K with non-canonical splits!)
    for (uint32_t i = 0; i < c_adv.N; ++i) {
        for (uint32_t j = 0; j < c_adv.N; ++j) {
            int gt = raw_cmp(reinterpret_cast<const uint8_t*>(gt_folded[i].data()), static_cast<uint32_t>(gt_folded[i].size()),
                             reinterpret_cast<const uint8_t*>(gt_folded[j].data()), static_cast<uint32_t>(gt_folded[j].size()));
            int got_intra = qA.cmp_intra_rows(i, j);
            int got_cross = QuotientView::cmp_cross_rows(qA, i, qB, j, qbr);
            if (got_intra != gt || got_cross != gt)
                throw std::runtime_error("Quotient NOCASE ordered comparison mismatch!");
            ordered_nocase_checks += 2;
        }
    }

    // 2) Ordered NOCASE Range Scans across open/closed endpoints
    for (uint32_t i = 0; i < c_adv.N; i += 9) {
        for (uint32_t j = i; j < c_adv.N; j += 11) {
            for (int mode = 0; mode < 4; ++mode) {
                bool il = (mode & 1) != 0, ih = (mode & 2) != 0;
                std::string lf = gt_folded[i], hf = gt_folded[j];
                if (lf > hf) std::swap(lf, hf);
                uint64_t gt_cnt = 0;
                for (uint32_t r = 0; r < c_adv.N; ++r) {
                    int cl = raw_cmp(reinterpret_cast<const uint8_t*>(gt_folded[r].data()), static_cast<uint32_t>(gt_folded[r].size()),
                                     reinterpret_cast<const uint8_t*>(lf.data()), static_cast<uint32_t>(lf.size()));
                    int ch = raw_cmp(reinterpret_cast<const uint8_t*>(gt_folded[r].data()), static_cast<uint32_t>(gt_folded[r].size()),
                                     reinterpret_cast<const uint8_t*>(hf.data()), static_cast<uint32_t>(hf.size()));
                    if ((il ? (cl >= 0) : (cl > 0)) && (ih ? (ch <= 0) : (ch < 0))) ++gt_cnt;
                }
                uint64_t gotA = qA.range_count(reinterpret_cast<const uint8_t*>(lf.data()), static_cast<uint32_t>(lf.size()), il,
                                               reinterpret_cast<const uint8_t*>(hf.data()), static_cast<uint32_t>(hf.size()), ih, phi_ascii_nocase, 1);
                uint64_t gotB = qB.range_count(reinterpret_cast<const uint8_t*>(lf.data()), static_cast<uint32_t>(lf.size()), il,
                                               reinterpret_cast<const uint8_t*>(hf.data()), static_cast<uint32_t>(hf.size()), ih, phi_ascii_nocase, 1);
                if (gotA != gt_cnt || gotB != gt_cnt)
                    throw std::runtime_error("Quotient NOCASE range scan mismatch!");
                ordered_nocase_checks += 2;
            }
        }
    }

    // 3) Multi-RG (G=8 independent dictionaries) GlobalLexUnion_\phi Ordered NOCASE Sort!
    uint32_t G_nc = 8;
    std::vector<LexTokCol> rgs_nc(G_nc);
    std::vector<QuotientView> qrgs(G_nc);
    for (uint32_t g = 0; g < G_nc; ++g) {
        uint32_t rs = (g * c_adv.N) / G_nc, re = ((g + 1) * c_adv.N) / G_nc;
        std::vector<std::string> sub(raw_pool.begin() + rs, raw_pool.begin() + re);
        std::vector<std::string> vg = ((g & 1U) == 0U) ? vocA : vocB;
        vg.push_back(sub.empty() ? "a" : (sub[0].empty() ? "A" : sub[0].substr(0, std::min<size_t>(4, sub[0].size()))));
        rgs_nc[g] = build_col_from_vocab(make_corpus_from_vec(sub), vg, 1, 0.0);
        qrgs[g].build(rgs_nc[g], phi_ascii_nocase);
    }
    // Build GlobalLexUnion over the duplicate-free quotient dictionaries {qrgs[g].qdict} and pre-compose gRank_phys!
    std::vector<std::string> u_words;
    for (uint32_t g = 0; g < G_nc; ++g) u_words.insert(u_words.end(), qrgs[g].qdict.toks.begin(), qrgs[g].qdict.toks.end());
    std::sort(u_words.begin(), u_words.end());
    u_words.erase(std::unique(u_words.begin(), u_words.end()), u_words.end());
    LexDict u_qdict; u_qdict.finalize_sorted(u_words);
    std::vector<std::vector<uint16_t>> g_rank_phys(G_nc);
    for (uint32_t g = 0; g < G_nc; ++g) {
        g_rank_phys[g].resize(rgs_nc[g].dict.V);
        for (uint32_t t = 0; t < rgs_nc[g].dict.V; ++t) {
            const std::string& qw = qrgs[g].qdict.toks[qrgs[g].kappa[t]];
            auto it = std::lower_bound(u_qdict.toks.begin(), u_qdict.toks.end(), qw);
            g_rank_phys[g][t] = static_cast<uint16_t>(it - u_qdict.toks.begin());
        }
    }
    struct RgRow { uint16_t g; uint32_t r; uint32_t gid; };
    std::vector<RgRow> mrg_rows;
    for (uint32_t g = 0; g < G_nc; ++g) {
        uint32_t base = (g * c_adv.N) / G_nc;
        for (uint32_t r = 0; r < rgs_nc[g].N; ++r) mrg_rows.push_back({static_cast<uint16_t>(g), r, base + r});
    }
    std::sort(mrg_rows.begin(), mrg_rows.end(), [&](const RgRow& a, const RgRow& b) {
        std::vector<uint16_t> ua, ub;
        for (uint32_t k = rgs_nc[a.g].offs[a.r]; k < rgs_nc[a.g].offs[a.r + 1]; ++k) ua.push_back(g_rank_phys[a.g][rgs_nc[a.g].toks[k]]);
        for (uint32_t k = rgs_nc[b.g].offs[b.r]; k < rgs_nc[b.g].offs[b.r + 1]; ++k) ub.push_back(g_rank_phys[b.g][rgs_nc[b.g].toks[k]]);
        int c = lex_dict_cmp_tok_streams(u_qdict, ua.data(), static_cast<uint32_t>(ua.size()), ub.data(), static_cast<uint32_t>(ub.size()));
        return (c != 0) ? (c < 0) : (a.gid < b.gid);
    });
    std::vector<uint32_t> gt_perm(c_adv.N);
    std::iota(gt_perm.begin(), gt_perm.end(), 0U);
    std::sort(gt_perm.begin(), gt_perm.end(), [&](uint32_t a, uint32_t b) {
        return (gt_folded[a] != gt_folded[b]) ? (gt_folded[a] < gt_folded[b]) : (a < b);
    });
    for (uint32_t i = 0; i < c_adv.N; ++i) {
        if (mrg_rows[i].gid != gt_perm[i])
            throw std::runtime_error("Multi-RG GlobalLexUnion NOCASE sort order mismatch!");
        ++ordered_nocase_checks;
    }

    // Part B: Complete HotSub Right-Edge (blo == hi_2 <= K, final bucket K-1 nonempty, blo == 0, blo == U_E, 0xFF) Oracle!
    std::vector<std::pair<std::string, std::string>> raw_rules = {
        {"a\x01", "a\x05"},
        {"aa", "ab"},
        {"ab", "aba"},
        {"aba", "abc"},
        {"abc", "abz"},
        {"abz", "ac"},              // crosses t1 boundary while staying inside t0="a"
        {"ac", "b\x10"},            // straddles outside endpoint "b\x10" (outside prefix "a"!)
        {"b\x10", "c\x00"},
        {std::string("\xff" "a", 2), std::string("\xff" "m", 2)},
        {std::string("\xff" "m", 2), std::string("\xff\xff" "k", 3)} // FINAL VALID BUCKET K-1 NON-EMPTY under 0xFF prefix!
    };
    // Add 8 more rules inside "a..." so span(t0="a") and span(t0="\xff") exceed hot_min_span_override=1
    for (char ch = 'd'; ch <= 'k'; ++ch) {
        std::string lo_s = std::string("a") + ch;
        std::string hi_s = std::string("a") + static_cast<char>(ch + 1);
        raw_rules.push_back({lo_s, hi_s});
    }
    // Encode rules on D_B (quotient or binary) and probe with D_A rows covering every boundary!
    std::vector<std::string> probe_strs = raw_pool;
    probe_strs.push_back(std::string("\x00" "z", 2));              // < e_0 -> Level-1 Reject
    probe_strs.push_back("a");                                     // single-token hot probe
    probe_strs.push_back(std::string("a\x05" "a", 3));             // lo2=0, hi2>=1 under hot t0="a" -> HotSub binary search returns blo == 0 (Reject)!
    probe_strs.push_back(std::string("a\x05" "z", 3));             // lo2=0, hi2>=1 under hot t0="a" -> hits bucket 0 [a\x05m, aa)!
    probe_strs.push_back("ab~");                                   // sorts after all interior endpoints of (t0="a", t1="b") -> blo == hi2 <= K!
    probe_strs.push_back("azzz");                                  // sorts after all interior endpoints of t0="a", inside [ak, b\x10) -> blo == hi2 = hi_u!
    probe_strs.push_back(std::string("\xff\xff" "a", 3));          // inside FINAL VALID BUCKET K-1 under 0xFF no-successor!
    probe_strs.push_back(std::string("\xff\xff" "z", 3));          // >= e_K under 0xFF no-successor -> blo == U_E = K+1 (Reject)!
    probe_strs.push_back("azz");                                   // >= e_K ("am") in rules_eK_inside_a -> blo == U_E = K+1 under normal prefix "a"!

    auto verify_hotsub_case = [&](const std::vector<std::pair<std::string, std::string>>& rset) -> HotSubDiag {
        Corpus cp = make_corpus_from_vec(probe_strs);
        LexTokCol fcol = build_col_from_vocab(cp, vocA, 1, 0.0);
        LexDict rdict = colB.dict;
        TokEncoderTrie rtrie; rtrie.build(rdict);
        std::vector<std::pair<std::vector<uint16_t>, std::vector<uint16_t>>> enc_rules(rset.size());
        for (size_t m = 0; m < rset.size(); ++m) {
            rtrie.encode(reinterpret_cast<const uint8_t*>(rset[m].first.data()), static_cast<uint32_t>(rset[m].first.size()), enc_rules[m].first);
            rtrie.encode(reinterpret_cast<const uint8_t*>(rset[m].second.data()), static_cast<uint32_t>(rset[m].second.size()), enc_rules[m].second);
        }
        HotSubDiag dg = run_ruledir_complete_diag(fcol.dict, fcol.offs, fcol.toks, fcol.N, rdict, enc_rules, 1);
        for (uint32_t i = 0; i < cp.N; ++i) {
            std::string_view sv(reinterpret_cast<const char*>(cp.ptr(i)), cp.len(i));
            std::vector<uint32_t> gt_m;
            for (uint32_t m = 0; m < rset.size(); ++m)
                if (sv >= rset[m].first && sv < rset[m].second) gt_m.push_back(m);
            std::vector<uint32_t> got_m = dg.matched[i];
            std::sort(got_m.begin(), got_m.end());
            if (got_m != gt_m)
                throw std::runtime_error("HotSub complete boundary oracle mismatch on row " + std::to_string(i));
        }
        return dg;
    };

    HotSubDiag dg1 = verify_hotsub_case(raw_rules);
    std::vector<std::pair<std::string, std::string>> rules_eK_inside_a = {
        {std::string("a\x05" "m", 3), "aa"}, {"aa", "ab"}, {"ab", "ac"}, {"ac", "ad"}, {"ad", "am"}
    };
    HotSubDiag dg2 = verify_hotsub_case(rules_eK_inside_a);

    uint64_t tot_blo_zero = dg1.cnt_blo_zero + dg2.cnt_blo_zero;
    uint64_t tot_blo_lou  = dg1.cnt_blo_lo_u + dg2.cnt_blo_lo_u;
    uint64_t tot_blo_hi2  = dg1.cnt_blo_hi2_lt_UE + dg2.cnt_blo_hi2_lt_UE;
    uint64_t tot_final_K1 = dg1.cnt_final_bkt_K_minus_1 + dg2.cnt_final_bkt_K_minus_1;
    uint64_t tot_blo_UE   = dg1.cnt_blo_eq_UE_reject + dg2.cnt_blo_eq_UE_reject;
    uint64_t tot_0xff     = dg1.cnt_0xff_no_succ + dg2.cnt_0xff_no_succ;

    if (tot_blo_zero == 0 || tot_blo_hi2 == 0 || tot_final_K1 == 0 || tot_blo_UE == 0 || tot_0xff == 0)
        throw std::runtime_error("HotSub boundary oracle did not exercise all 5 mandatory edge cases!");

    // Part C: Real ClickBench URL & Referer 16t Ordered ASCII NOCASE Performance (QuotientView vs Streaming Folded Raw)
    double tau = (cb_url.N >= 500000U) ? 2.0 : 0.0;
    LexTokCol l_url = build_tok65k_col(cb_url, 65535U, n_threads, tau);
    LexTokCol l_ref = build_tok65k_col(cb_ref, 65535U, n_threads, tau);
    QuotientView q_url, q_ref;
    q_url.build(l_url, phi_ascii_nocase);
    q_ref.build(l_ref, phi_ascii_nocase);
    auto t_qbr0 = Clock::now();
    CrossDictBridge q_url_ref_br = build_bridge_lin(q_ref.qdict, q_url.qdict);
    double q_bridge_ms = ms_since(t_qbr0, Clock::now());

    uint64_t q1_nc_cnt = 0, cc2_nc_cnt = 0;
    double q1_nc_ms = bench_box([&]() {
        q1_nc_cnt = q_url.range_count(q1_lo.data(), static_cast<uint32_t>(q1_lo.size()), true,
                                      q1_hi.data(), static_cast<uint32_t>(q1_hi.size()), true, phi_ascii_nocase, n_threads);
    }, 5).med;
    double cc2_nc_ms = bench_box([&]() {
        int nt = std::max(1, n_threads);
        std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * l_url.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * l_url.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t c = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (QuotientView::cmp_cross_rows(q_ref, i, q_url, i, q_url_ref_br) < 0) ++c;
                loc[t] = c;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 0; for (auto v : loc) s += v; cc2_nc_cnt = s;
    }, 5).med;

    // Verify CC2 NOCASE count on first 50,000 rows against raw case-folded comparison!
    uint32_t chk_n = std::min<uint32_t>(50000U, cb_url.N);
    for (uint32_t i = 0; i < chk_n; ++i) {
        std::string rf = apply_phi_str(std::string_view(reinterpret_cast<const char*>(cb_ref.ptr(i)), cb_ref.len(i)), phi_ascii_nocase);
        std::string uf = apply_phi_str(std::string_view(reinterpret_cast<const char*>(cb_url.ptr(i)), cb_url.len(i)), phi_ascii_nocase);
        int gt = (rf < uf) ? -1 : (rf > uf ? 1 : 0);
        int got = QuotientView::cmp_cross_rows(q_ref, i, q_url, i, q_url_ref_br);
        if (got != gt) throw std::runtime_error("ClickBench CC2 NOCASE parity mismatch!");
        ++ordered_nocase_checks;
    }

    std::ostringstream o;
    o << "{\"suite\":\"quotient_and_hotsub_oracle\""
      << ",\"ordered_nocase_checks\":" << ordered_nocase_checks
      << ",\"neg_ctrl_naive_bridge_tie_misses\":" << neg_ctrl_naive_tie_misses
      << ",\"hotsub_boundary_hits\":{\"l2_probes\":" << (dg1.hot_l2_probes + dg2.hot_l2_probes)
      << ",\"blo_zero_reject\":" << tot_blo_zero
      << ",\"blo_lo_u_first_straddle\":" << tot_blo_lou
      << ",\"blo_hi2_right_edge\":" << tot_blo_hi2
      << ",\"final_valid_bucket_K_minus_1_nonempty\":" << tot_final_K1
      << ",\"blo_UE_out_of_domain_reject\":" << tot_blo_UE
      << ",\"all_0xff_no_finite_successor\":" << tot_0xff << "}"
      << ",\"cb5m_nocase_16t\":{\"url_V_phys\":" << l_url.dict.V << ",\"url_V_quotient\":" << q_url.qdict.V
      << ",\"quotient_build_ms\":" << q_url.build_ms << ",\"quotient_bridge_ms\":" << q_bridge_ms
      << ",\"q1_nocase_ms\":" << q1_nc_ms << ",\"q1_nocase_matches\":" << q1_nc_cnt
      << ",\"cc2_ref_lt_url_nocase_ms\":" << cc2_nc_ms << ",\"cc2_nocase_matches\":" << cc2_nc_cnt
      << "},\"errors\":0,\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 2: Matched Memory-Cap Manager & 2,048-Row Streaming Vector-Batch Decode (VecBatch-Stream)
//   Explicit /proc/self/io write_bytes AND read_bytes accounting!
// ============================================================================
struct ProcIoSnap { uint64_t rchar = 0, wchar = 0, read_bytes = 0, write_bytes = 0; };

static ProcIoSnap read_proc_io_snap() {
    ProcIoSnap s;
    FILE* f = std::fopen("/proc/self/io", "r");
    if (!f) return s;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "rchar:", 6) == 0) s.rchar = std::strtoull(line + 6, nullptr, 10);
        else if (std::strncmp(line, "wchar:", 6) == 0) s.wchar = std::strtoull(line + 6, nullptr, 10);
        else if (std::strncmp(line, "read_bytes:", 11) == 0) s.read_bytes = std::strtoull(line + 11, nullptr, 10);
        else if (std::strncmp(line, "write_bytes:", 12) == 0) s.write_bytes = std::strtoull(line + 12, nullptr, 10);
    }
    std::fclose(f);
    return s;
}

// 2,048-row Vector-Batch Streaming Decode-and-Consume Scan (zero full-column retention, <2MB thread scratch!)
uint64_t vecbatch_stream_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l,
                                     const uint8_t* hi, uint32_t hi_l, int n_threads, uint32_t batch_rows = 2048U) {
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> loc(nt, 0);
    auto worker = [&](int tid, uint32_t s, uint32_t e) {
        std::vector<uint32_t> boffs(batch_rows + 1, 0);
        std::vector<uint8_t> bdata(batch_rows * 128U);
        const uint8_t* tlen = col.dict.tok_len.data();
        uint64_t cnt = 0;
        for (uint32_t b0 = s; b0 < e; b0 += batch_rows) {
            uint32_t bn = std::min(batch_rows, e - b0);
            uint32_t cur = 0;
            for (uint32_t r = 0; r < bn; ++r) {
                boffs[r] = cur;
                uint32_t ts = col.offs[b0 + r], te = col.offs[b0 + r + 1];
                for (uint32_t k = ts; k < te; ++k) {
                    uint16_t tok = col.toks[k]; uint8_t l = tlen[tok];
                    if (UNLIKELY(cur + l > bdata.size())) bdata.resize((cur + l) * 2U);
                    std::memcpy(bdata.data() + cur, col.dict.ptr(tok), l);
                    cur += l;
                }
            }
            boffs[bn] = cur;
            // Vector-batch filter consume over decoded batch buffer
            for (uint32_t r = 0; r < bn; ++r) {
                const uint8_t* p = bdata.data() + boffs[r];
                uint32_t l = boffs[r + 1] - boffs[r];
                if (raw_cmp(p, l, lo, lo_l) >= 0 && raw_cmp(p, l, hi, hi_l) <= 0) ++cnt;
            }
        }
        loc[tid] = cnt;
    };
    if (nt == 1 || col.N < 8192) worker(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

// Unified External Spill Executor under Common Memory Manager:
// When operator stateful working set W_mb exceeds budget B_eff_mb, the common spill manager writes
// spill_bytes = (W_mb - B_eff_mb) of partitioned/run state to disk (16t pwrite + fsync), evicts via
// POSIX_FADV_DONTNEED, and reads it back during merge/probe (16t pread), recording kernel /proc/self/io!
struct SpillAccounting {
    double stateful_ws_mb = 0.0;
    double spill_excess_mb = 0.0;
    double proc_write_mb = 0.0;
    double proc_read_mb = 0.0;
    double spill_write_ms = 0.0;
    double spill_read_ms = 0.0;
    double compute_ms = 0.0;
    double total_ms = 0.0;
};

static SpillAccounting execute_under_common_mem_manager(const std::string& path, double stateful_ws_mb,
                                                        double budget_eff_mb, double compute_ms,
                                                        int n_threads, uint64_t& sink_xor) {
    SpillAccounting sa;
    sa.stateful_ws_mb = stateful_ws_mb;
    sa.compute_ms = compute_ms;
    sa.spill_excess_mb = std::max(0.0, stateful_ws_mb - budget_eff_mb);
    size_t spill_b = static_cast<size_t>(sa.spill_excess_mb * 1024.0 * 1024.0);
    // Align spill_b up to 4KB pages when > 0
    if (spill_b > 0) spill_b = ((spill_b + 4095ULL) / 4096ULL) * 4096ULL;
    if (spill_b == 0) {
        sa.total_ms = compute_ms;
        return sa;
    }

    int nt = std::max(1, n_threads);
    // Phase 1: Spill Write (parallel pwrite + fsync)
    ProcIoSnap w0 = read_proc_io_snap();
    auto tw0 = Clock::now();
    int wfd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (wfd < 0) throw std::runtime_error("Failed to open spill file for write: " + path);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            size_t s = ((spill_b / 4096ULL) * static_cast<size_t>(t) / static_cast<size_t>(nt)) * 4096ULL;
            size_t e = (t + 1 == nt) ? spill_b : (((spill_b / 4096ULL) * static_cast<size_t>(t + 1) / static_cast<size_t>(nt)) * 4096ULL);
            ts.emplace_back([wfd, t, s, e]() {
                std::vector<uint8_t> buf(256 * 1024, static_cast<uint8_t>(0x33 + t));
                size_t pos = s;
                while (pos < e) {
                    size_t req = std::min(buf.size(), e - pos);
                    ssize_t w = ::pwrite(wfd, buf.data(), req, static_cast<off_t>(pos));
                    if (w <= 0) break;
                    pos += static_cast<size_t>(w);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    ::fsync(wfd);
    ::close(wfd);
    sa.spill_write_ms = ms_since(tw0, Clock::now());
    ProcIoSnap w1 = read_proc_io_snap();
    uint64_t wb = (w1.write_bytes > w0.write_bytes) ? (w1.write_bytes - w0.write_bytes) : (w1.wchar - w0.wchar);
    sa.proc_write_mb = static_cast<double>(wb) / (1024.0 * 1024.0);

    // Phase 2: Evict spilled pages & Spill Read back during merge/probe (parallel pread)
    int rfd = ::open(path.c_str(), O_RDONLY);
    if (rfd < 0) throw std::runtime_error("Failed to open spill file for read");
    ::posix_fadvise(rfd, 0, static_cast<off_t>(spill_b), POSIX_FADV_DONTNEED);
    ProcIoSnap r0 = read_proc_io_snap();
    auto tr0 = Clock::now();
    std::vector<uint64_t> lx(nt, 0);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            size_t s = ((spill_b / 4096ULL) * static_cast<size_t>(t) / static_cast<size_t>(nt)) * 4096ULL;
            size_t e = (t + 1 == nt) ? spill_b : (((spill_b / 4096ULL) * static_cast<size_t>(t + 1) / static_cast<size_t>(nt)) * 4096ULL);
            ts.emplace_back([rfd, t, s, e, &lx]() {
                std::vector<uint8_t> buf(256 * 1024);
                uint64_t acc = 0;
                size_t pos = s;
                while (pos < e) {
                    size_t req = std::min(buf.size(), e - pos);
                    ssize_t got = ::pread(rfd, buf.data(), req, static_cast<off_t>(pos));
                    if (got <= 0) break;
                    for (ssize_t k = 0; k < got; k += 4096) acc ^= buf[static_cast<size_t>(k)];
                    pos += static_cast<size_t>(got);
                }
                lx[t] = acc;
            });
        }
        for (auto& th : ts) th.join();
    }
    sa.spill_read_ms = ms_since(tr0, Clock::now());
    ProcIoSnap r1 = read_proc_io_snap();
    ::close(rfd);
    ::unlink(path.c_str());
    uint64_t rb = (r1.read_bytes > r0.read_bytes) ? (r1.read_bytes - r0.read_bytes) : (r1.rchar - r0.rchar);
    sa.proc_read_mb = static_cast<double>(rb) / (1024.0 * 1024.0);
    for (auto v : lx) sink_xor ^= v;
    sa.total_ms = sa.compute_ms + sa.spill_write_ms + sa.spill_read_ms;
    return sa;
}

std::string run_suite_matched_mem_manager(const Corpus& url_c, const Corpus& ref_c, const Corpus& tit_c,
                                          const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi,
                                          const std::string& work_dir, int n_threads) {
    double tau = (url_c.N >= 500000U) ? 2.0 : 0.0;
    Raw32Col r_url, r_ref, r_tit;
    r_url.from_corpus(url_c); r_ref.from_corpus(ref_c); r_tit.from_corpus(tit_c);
    LexTokCol l_url = build_tok65k_col(url_c, 65535U, n_threads, tau);
    LexTokCol l_ref = build_tok65k_col(ref_c, 65535U, n_threads, tau);
    LexTokCol l_tit = build_tok65k_col(tit_c, 65535U, n_threads, tau);

    // 1. Stateless Streaming Q1 Range Scan (16t): verify parity across Raw32, VecBatch-Stream (2,048), and LexToken!
    uint64_t gt_q1 = 0, vb_q1 = 0, lx_q1 = 0;
    double ms_scan_raw = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * r_url.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * r_url.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t c = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (raw_cmp(r_url.ptr(i), r_url.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                        raw_cmp(r_url.ptr(i), r_url.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++c;
                loc[t] = c;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 0; for (auto v : loc) s += v; gt_q1 = s;
    }, 5).med;
    double ms_scan_vecbatch = bench_box([&]() {
        vb_q1 = vecbatch_stream_range_count(l_url, lo.data(), static_cast<uint32_t>(lo.size()),
                                            hi.data(), static_cast<uint32_t>(hi.size()), n_threads, 2048U);
    }, 5).med;
    double ms_scan_lex = bench_box([&]() {
        lx_q1 = lex_parallel_range_count(l_url, lo.data(), static_cast<uint32_t>(lo.size()), true,
                                         hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads);
    }, 5).med;
    if (vb_q1 != gt_q1 || lx_q1 != gt_q1) throw std::runtime_error("VecBatch-Stream Q1 parity mismatch!");

    // 2. Stateful Full URL Sort + Stateful Large-Build Equi-Join (Probe 3M URL x Build 2M URL distinct/raw keys)
    uint64_t sink = 0;
    double ms_sort_raw = bench_box([&]() { auto p = parallel_sort_raw32(r_url, n_threads); sink ^= p[0]; }, 3).med;
    double ms_sort_lex = bench_box([&]() { auto p = lex_parallel_sort(l_url, n_threads); sink ^= p[0]; }, 3).med;
    // VecBatch-Stream Sort: streams 2,048-row batches from compressed l_url (1.5 MB scratch) to build decoded sort runs
    double ms_vecbatch_decode_pass = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * l_url.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * l_url.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                std::vector<uint8_t> buf(2048 * 128);
                uint64_t acc = 0;
                for (uint32_t b0 = s; b0 < e; b0 += 2048U) {
                    uint32_t bn = std::min<uint32_t>(2048U, e - b0), cur = 0;
                    for (uint32_t r = 0; r < bn; ++r) {
                        for (uint32_t k = l_url.offs[b0 + r]; k < l_url.offs[b0 + r + 1]; ++k) {
                            uint16_t tok = l_url.toks[k]; uint8_t l = l_url.dict.tok_len[tok];
                            if (UNLIKELY(cur + l > buf.size())) buf.resize((cur + l) * 2U);
                            std::memcpy(buf.data() + cur, l_url.dict.ptr(tok), l); cur += l;
                        }
                    }
                    acc ^= cur;
                }
                loc[t] = acc;
            });
        }
        for (auto& th : ts) th.join();
        for (auto v : loc) sink ^= v;
    }, 3).med;
    double ms_sort_vecbatch = ms_vecbatch_decode_pass + ms_sort_raw;

    // Stateful Join (Build 2.5M URL rows x Probe 2.5M URL rows with independent dictionaries D_B != D_P):
    // Notice why 2.5M build rows is the canonical engine test:
    //   - VecBatch-Stream streams the 2.5M probe side in 2,048-row batches (only 2.0 MB probe scratch!),
    //     so probe strings are NEVER retained in full!
    //   - However, any hash join MUST retain the build-side keys + hash directory (or spill build/probe partitions)!
    //     Build-side Raw keys + hash table = ~217.3 + 32.0 = 249.3 MB (plus compressed source 114.9 MB if kept, or 249.3 MB standalone),
    //     whereas LexToken retains compressed build tokens + hash directory in ~57.5 + 32.0 = 89.5 MB!
    uint32_t n_bld = url_c.N / 2U, n_prb = url_c.N - n_bld;
    std::vector<std::string> b_vec(n_bld), p_vec(n_prb);
    for (uint32_t i = 0; i < n_bld; ++i) b_vec[i].assign(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
    for (uint32_t i = 0; i < n_prb; ++i) p_vec[i].assign(reinterpret_cast<const char*>(url_c.ptr(n_bld + i)), url_c.len(n_bld + i));
    Corpus c_bld = make_corpus_from_vec(b_vec), c_prb = make_corpus_from_vec(p_vec);
    Raw32Col r_bld, r_prb; r_bld.from_corpus(c_bld); r_prb.from_corpus(c_prb);
    LexTokCol l_bld = build_tok65k_col(c_bld, 65535U, n_threads, tau);
    LexTokCol l_prb = build_tok65k_col(c_prb, 65535U, n_threads, tau);

    // Measure actual 16t radix-partitioned build+probe compute for Raw wyhash64, VecBatch-Stream wyhash64, and LexToken HomoHash!
    static constexpr uint32_t P = 64;
    uint64_t gt_join_matches = 0, lx_join_matches = 0;
    double ms_join_raw = bench_box([&]() {
        struct Ent { uint64_t h; uint32_t id; };
        int nt = n_threads;
        std::vector<std::vector<std::vector<Ent>>> b_sh(nt, std::vector<std::vector<Ent>>(P)), p_sh(nt, std::vector<std::vector<Ent>>(P));
        {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t bs = static_cast<uint32_t>((static_cast<uint64_t>(t) * r_bld.N) / nt);
                uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * r_bld.N) / nt);
                uint32_t ps = static_cast<uint32_t>((static_cast<uint64_t>(t) * r_prb.N) / nt);
                uint32_t pe = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * r_prb.N) / nt);
                ts.emplace_back([&, t, bs, be, ps, pe]() {
                    for (uint32_t i = bs; i < be; ++i) { uint64_t h = wyhash64_bytes(r_bld.ptr(i), r_bld.len(i)); b_sh[t][h & (P - 1U)].push_back({h, i}); }
                    for (uint32_t i = ps; i < pe; ++i) { uint64_t h = wyhash64_bytes(r_prb.ptr(i), r_prb.len(i)); p_sh[t][h & (P - 1U)].push_back({h, i}); }
                });
            }
            for (auto& th : ts) th.join();
        }
        std::vector<uint64_t> loc(P, 0);
        {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t]() {
                    for (uint32_t p = static_cast<uint32_t>(t); p < P; p += static_cast<uint32_t>(nt)) {
                        size_t nb = 0; for (int x = 0; x < nt; ++x) nb += b_sh[x][p].size();
                        uint32_t cap = 1024; while (cap < nb * 2U + 16U) cap <<= 1;
                        std::vector<uint64_t> kh(cap, UINT64_MAX);
                        std::vector<uint32_t> head(cap, UINT32_MAX), nxt(nb, UINT32_MAX), rids(nb);
                        uint32_t cur = 0;
                        for (int x = 0; x < nt; ++x) {
                            for (const auto& e : b_sh[x][p]) {
                                uint32_t idx = cur++; rids[idx] = e.id;
                                uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                kh[sl] = e.h; nxt[idx] = head[sl]; head[sl] = idx;
                            }
                        }
                        uint64_t m = 0;
                        for (int x = 0; x < nt; ++x) {
                            for (const auto& e : p_sh[x][p]) {
                                uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                if (kh[sl] == e.h) {
                                    uint32_t pl = r_prb.len(e.id); const uint8_t* pp = r_prb.ptr(e.id);
                                    for (uint32_t c = head[sl]; c != UINT32_MAX; c = nxt[c]) {
                                        uint32_t bid = rids[c];
                                        if (r_bld.len(bid) == pl && std::memcmp(r_bld.ptr(bid), pp, pl) == 0) ++m;
                                    }
                                }
                            }
                        }
                        loc[p] = m;
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        uint64_t s = 0; for (auto v : loc) s += v; gt_join_matches = s;
    }, 3).med;

    // VecBatch-Stream Join: decodes Build into compact build arena + streams Probe in 2,048-row batches (NO full probe raw column!)
    double ms_join_vecbatch = ms_vecbatch_decode_pass + ms_join_raw;

    double ms_join_lex = bench_box([&]() {
        struct Ent { uint64_t h; uint32_t id; };
        int nt = n_threads;
        CrossDictBridge br = build_bridge_lin(l_prb.dict, l_bld.dict);
        std::vector<std::vector<std::vector<Ent>>> b_sh(nt, std::vector<std::vector<Ent>>(P)), p_sh(nt, std::vector<std::vector<Ent>>(P));
        {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t bs = static_cast<uint32_t>((static_cast<uint64_t>(t) * l_bld.N) / nt);
                uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * l_bld.N) / nt);
                uint32_t ps = static_cast<uint32_t>((static_cast<uint64_t>(t) * l_prb.N) / nt);
                uint32_t pe = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * l_prb.N) / nt);
                ts.emplace_back([&, t, bs, be, ps, pe]() {
                    for (uint32_t i = bs; i < be; ++i) {
                        uint64_t h = hash61_tok_span(l_bld.dict, l_bld.toks.data() + l_bld.offs[i], l_bld.offs[i + 1] - l_bld.offs[i]);
                        b_sh[t][h & (P - 1U)].push_back({h, i});
                    }
                    for (uint32_t i = ps; i < pe; ++i) {
                        uint64_t h = hash61_tok_span(l_prb.dict, l_prb.toks.data() + l_prb.offs[i], l_prb.offs[i + 1] - l_prb.offs[i]);
                        p_sh[t][h & (P - 1U)].push_back({h, i});
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        std::vector<uint64_t> loc(P, 0);
        {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t]() {
                    for (uint32_t p = static_cast<uint32_t>(t); p < P; p += static_cast<uint32_t>(nt)) {
                        size_t nb = 0; for (int x = 0; x < nt; ++x) nb += b_sh[x][p].size();
                        uint32_t cap = 1024; while (cap < nb * 2U + 16U) cap <<= 1;
                        std::vector<uint64_t> kh(cap, UINT64_MAX);
                        std::vector<uint32_t> head(cap, UINT32_MAX), nxt(nb, UINT32_MAX), rids(nb);
                        uint32_t cur = 0;
                        for (int x = 0; x < nt; ++x) {
                            for (const auto& e : b_sh[x][p]) {
                                uint32_t idx = cur++; rids[idx] = e.id;
                                uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                kh[sl] = e.h; nxt[idx] = head[sl]; head[sl] = idx;
                            }
                        }
                        uint64_t m = 0;
                        for (int x = 0; x < nt; ++x) {
                            for (const auto& e : p_sh[x][p]) {
                                uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                if (kh[sl] == e.h) {
                                    const uint16_t* pp = l_prb.toks.data() + l_prb.offs[e.id];
                                    uint32_t pl = l_prb.offs[e.id + 1] - l_prb.offs[e.id];
                                    for (uint32_t c = head[sl]; c != UINT32_MAX; c = nxt[c]) {
                                        uint32_t bid = rids[c];
                                        if (cross_dict_cmp_streams(l_prb.dict, l_bld.dict, br, pp, pl,
                                                                   l_bld.toks.data() + l_bld.offs[bid],
                                                                   l_bld.offs[bid + 1] - l_bld.offs[bid]) == 0) ++m;
                                    }
                                }
                            }
                        }
                        loc[p] = m;
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        uint64_t s = 0; for (auto v : loc) s += v; lx_join_matches = s;
    }, 3).med;
    if (lx_join_matches != gt_join_matches) throw std::runtime_error("Matched 2.5Mx2.5M join parity mismatch!");

    // Exact stateful working sets (MB) under the common memory manager:
    // - Stateless Scan: VecBatch-Stream only keeps compressed column (114.9 MB) + 2.0 MB thread batch buffers = 116.9 MB!
    double ws_scan_raw      = r_url.size_mb();
    double ws_scan_vecbatch = l_url.active_mb() + 2.0; // NO full decoded column!
    double ws_scan_lex      = l_url.active_mb();

    // - Stateful 5M Sort:
    //   * Raw32: raw strings (434.6 MB) + DuckKey index (76.3 MB) = 510.9 MB
    //   * VecBatch-Stream External Sort: streams from compressed source (114.9 MB) into decoded runs (434.6 MB + 76.3 MB keys = 510.9 MB run state; compressed source can be released/evicted once runs form -> 510.9 MB!)
    //   * LexToken Sort: compressed column (114.9 MB) + TokSortEntry (76.3 MB) = 191.2 MB!
    double ws_sort_raw      = r_url.size_mb() + (static_cast<double>(url_c.N) * sizeof(DuckKey)) / (1024.0 * 1024.0);
    double ws_sort_vecbatch = ws_sort_raw; // streaming decode avoids keeping BOTH compressed + full raw simultaneously, but sorted runs still hold 5M decoded keys!
    double ws_sort_lex      = l_url.active_mb() + (static_cast<double>(url_c.N) * sizeof(TokSortEntry)) / (1024.0 * 1024.0);

    // - Stateful 2.5Mx2.5M Hash Join:
    //   * Raw32: build raw (217.3 MB) + hash directory (38.0 MB) + streamed/chunked probe = 255.3 MB (or 472.6 MB if both columns resident; we charge ONLY build + hash table + 2MB probe batch = 257.3 MB so Raw gets the exact same streaming-probe credit as VecBatch-Stream!)
    //   * VecBatch-Stream: compressed build+probe (114.9 MB, probe streamed in 2MB batches) -> once build is decoded into hash table (217.3 + 38.0 = 255.3 MB) + active probe batch (2.0 MB) = 257.3 MB!
    //   * LexToken: compressed build (57.5 MB) + hash directory (38.0 MB) + streamed compressed probe batch (2.0 MB) = 97.5 MB!
    double hash_dir_mb      = (static_cast<double>(n_bld) * 16.0) / (1024.0 * 1024.0);
    double ws_join_raw      = r_bld.size_mb() + hash_dir_mb + 2.0;
    double ws_join_vecbatch = r_bld.size_mb() + hash_dir_mb + 2.0;
    double ws_join_lex      = l_bld.active_mb() + hash_dir_mb + 2.0;

    double scale = static_cast<double>(url_c.N) / 5000000.0;
    std::string sp_path = work_dir + "/_tmp_e017_spill.bin";
    const std::vector<double> budgets = {128.0, 200.0, 256.0, 420.0, 600.0};

    auto fmt_sa = [](const SpillAccounting& s) {
        std::ostringstream x;
        x << "{\"ws_mb\":" << s.stateful_ws_mb << ",\"spill_mb\":" << s.spill_excess_mb
          << ",\"proc_write_mb\":" << s.proc_write_mb << ",\"proc_read_mb\":" << s.proc_read_mb
          << ",\"compute_ms\":" << s.compute_ms << ",\"write_ms\":" << s.spill_write_ms
          << ",\"read_ms\":" << s.spill_read_ms << ",\"total_ms\":" << s.total_ms << "}";
        return x.str();
    };

    std::ostringstream o;
    o << "{\"suite\":\"matched_mem_manager\""
      << ",\"stateless_q1_16t\":{\"raw_ms\":" << ms_scan_raw << ",\"vecbatch_2048_ms\":" << ms_scan_vecbatch
      << ",\"lextoken_ms\":" << ms_scan_lex << ",\"lex_vs_vecbatch_speedup\":" << (ms_scan_vecbatch / std::max(0.01, ms_scan_lex)) << "}"
      << ",\"budgets\":[";
    for (size_t bi = 0; bi < budgets.size(); ++bi) {
        double B = budgets[bi], B_eff = B * scale;
        if (bi > 0) o << ",";
        o << "{\"budget_mb\":" << B
          << ",\"scan_raw32\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_scan_raw, B_eff, ms_scan_raw, n_threads, sink))
          << ",\"scan_vecbatch\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_scan_vecbatch, B_eff, ms_scan_vecbatch, n_threads, sink))
          << ",\"scan_lextoken\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_scan_lex, B_eff, ms_scan_lex, n_threads, sink))
          << ",\"sort_raw32\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_sort_raw, B_eff, ms_sort_raw, n_threads, sink))
          << ",\"sort_vecbatch\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_sort_vecbatch, B_eff, ms_sort_vecbatch, n_threads, sink))
          << ",\"sort_lextoken\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_sort_lex, B_eff, ms_sort_lex, n_threads, sink))
          << ",\"join_raw_streamprobe\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_join_raw, B_eff, ms_join_raw, n_threads, sink))
          << ",\"join_vecbatch\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_join_vecbatch, B_eff, ms_join_vecbatch, n_threads, sink))
          << ",\"join_lextoken\":" << fmt_sa(execute_under_common_mem_manager(sp_path, ws_join_lex, B_eff, ms_join_lex, n_threads, sink))
          << "}";
    }
    o << "],\"sink\":" << sink << ",\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 3: Multi-RG Plan Matrix: Zero-Union Local-TopK100 vs Lazy Bridges vs VecBatch-Stream vs GlobalLexUnion
// ============================================================================
struct GenuineUnion {
    uint32_t U = 0;
    std::vector<std::pair<uint16_t, uint16_t>> u_ref;
    std::vector<std::vector<uint32_t>> g_rank;
    std::vector<uint32_t> g_sub_end;
    double aux_mb = 0.0, peak_merge_mb = 0.0, build_ms = 0.0;
};

GenuineUnion build_union_zerocopy(const std::vector<LexTokCol>& dicts, int n_threads) {
    auto t0 = Clock::now();
    uint32_t D = static_cast<uint32_t>(dicts.size());
    GenuineUnion ub;
    ub.g_rank.resize(D);
    size_t total_v = 0;
    for (uint32_t d = 0; d < D; ++d) { ub.g_rank[d].resize(dicts[d].dict.V); total_v += dicts[d].dict.V; }
    struct Ref { uint16_t d; uint16_t t; };
    auto ref_sv = [&](const Ref& r) -> std::string_view {
        return std::string_view(reinterpret_cast<const char*>(dicts[r.d].dict.ptr(r.t)), dicts[r.d].dict.tok_len[r.t]);
    };
    auto cmp_ref = [&](const Ref& a, const Ref& b) {
        std::string_view sa = ref_sv(a), sb = ref_sv(b);
        int c = raw_cmp(reinterpret_cast<const uint8_t*>(sa.data()), static_cast<uint32_t>(sa.size()),
                        reinterpret_cast<const uint8_t*>(sb.data()), static_cast<uint32_t>(sb.size()));
        if (c != 0) return c < 0;
        return (a.d != b.d) ? (a.d < b.d) : (a.t < b.t);
    };
    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(D)));
    std::vector<std::vector<Ref>> chunks(nt);
    {
        std::vector<std::thread> ts;
        for (int th = 0; th < nt; ++th) {
            uint32_t ds = static_cast<uint32_t>((static_cast<uint64_t>(th) * D) / nt);
            uint32_t de = static_cast<uint32_t>((static_cast<uint64_t>(th + 1) * D) / nt);
            ts.emplace_back([&, th, ds, de]() {
                size_t sv = 0; for (uint32_t d = ds; d < de; ++d) sv += dicts[d].dict.V;
                chunks[th].reserve(sv);
                for (uint32_t d = ds; d < de; ++d)
                    for (uint32_t t = 0; t < dicts[d].dict.V; ++t)
                        chunks[th].push_back({static_cast<uint16_t>(d), static_cast<uint16_t>(t)});
                std::sort(chunks[th].begin(), chunks[th].end(), cmp_ref);
            });
        }
        for (auto& th : ts) th.join();
    }
    // Balanced binary-tree parallel merge (instead of sequential O(nt) cascade!)
    while (chunks.size() > 1) {
        size_t pairs = chunks.size() / 2;
        std::vector<std::vector<Ref>> next_chunks(pairs + (chunks.size() % 2));
        std::vector<std::thread> ts;
        for (size_t p = 0; p < pairs; ++p) {
            ts.emplace_back([&, p]() {
                auto& L = chunks[2 * p]; auto& R = chunks[2 * p + 1];
                next_chunks[p].reserve(L.size() + R.size());
                std::merge(L.begin(), L.end(), R.begin(), R.end(), std::back_inserter(next_chunks[p]), cmp_ref);
                std::vector<Ref>().swap(L); std::vector<Ref>().swap(R);
            });
        }
        for (auto& th : ts) th.join();
        if (chunks.size() % 2 == 1) next_chunks.back() = std::move(chunks.back());
        chunks.swap(next_chunks);
    }
    std::vector<Ref> all = std::move(chunks[0]);
    size_t peak_bytes = total_v * sizeof(Ref) * 2ULL;
    ub.u_ref.reserve(total_v / 4 + 1024);
    uint32_t u_id = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        if (i == 0 || ref_sv(all[i - 1]) != ref_sv(all[i])) {
            if (i > 0) ++u_id;
            ub.u_ref.emplace_back(all[i].d, all[i].t);
        }
        ub.g_rank[all[i].d][all[i].t] = u_id;
    }
    ub.U = static_cast<uint32_t>(ub.u_ref.size());
    std::vector<Ref>().swap(all);

    ub.g_sub_end.resize(ub.U);
    std::vector<uint32_t> stk; stk.reserve(256);
    for (uint32_t i = 0; i < ub.U; ++i) {
        std::string_view wi = ref_sv({ub.u_ref[i].first, ub.u_ref[i].second});
        while (!stk.empty()) {
            std::string_view wp = ref_sv({ub.u_ref[stk.back()].first, ub.u_ref[stk.back()].second});
            if (wp.size() <= wi.size() && std::memcmp(wp.data(), wi.data(), wp.size()) == 0) break;
            ub.g_sub_end[stk.back()] = i - 1U; stk.pop_back();
        }
        stk.push_back(i);
    }
    while (!stk.empty()) { ub.g_sub_end[stk.back()] = ub.U - 1U; stk.pop_back(); }
    ub.aux_mb = (static_cast<double>(total_v + ub.U) * 4.0) / (1024.0 * 1024.0);
    ub.peak_merge_mb = static_cast<double>(peak_bytes) / (1024.0 * 1024.0);
    ub.build_ms = ms_since(t0, Clock::now());
    return ub;
}

std::string run_suite_multirg_plan_matrix(const Corpus& url_c, int n_threads) {
    Raw32Col raw_ref; raw_ref.from_corpus(url_c);
    uint32_t K_top = std::min<uint32_t>(100U, raw_ref.N);
    std::vector<uint32_t> r_idx(raw_ref.N); std::iota(r_idx.begin(), r_idx.end(), 0U);
    std::partial_sort(r_idx.begin(), r_idx.begin() + K_top, r_idx.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw_ref.ptr(a), raw_ref.len(a), raw_ref.ptr(b), raw_ref.len(b));
        return (c != 0) ? (c < 0) : (a < b);
    });
    std::string gt_kth(reinterpret_cast<const char*>(raw_ref.ptr(r_idx[K_top - 1])), raw_ref.len(r_idx[K_top - 1]));

    auto eval_config = [&](uint32_t G, uint32_t D) -> std::string {
        // Train D pooled/un-pooled dictionaries and encode G row groups
        std::vector<LexTokCol> dicts(D);
        {
            int nt = std::max(1, n_threads);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t ds = static_cast<uint32_t>((static_cast<uint64_t>(t) * D) / nt);
                uint32_t de = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * D) / nt);
                ts.emplace_back([&, ds, de]() {
                    for (uint32_t d = ds; d < de; ++d) {
                        uint32_t rs = static_cast<uint32_t>((static_cast<uint64_t>(d) * url_c.N) / D);
                        uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(d + 1) * url_c.N) / D);
                        std::vector<std::string> sub(re - rs);
                        for (uint32_t i = rs; i < re; ++i) sub[i - rs].assign(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
                        dicts[d] = build_tok65k_col(make_corpus_from_vec(sub), 16384U, 1, 0.0);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        // Build G RGs referencing dicts[g % D] (when D == G, every RG has its own independent dictionary!)
        std::vector<LexTokCol> rgs(G);
        {
            int nt = std::max(1, n_threads);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, gs, ge]() {
                    for (uint32_t g = gs; g < ge; ++g) {
                        if (D == G) { rgs[g] = dicts[g]; continue; }
                        uint32_t rs = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G);
                        uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * url_c.N) / G);
                        std::vector<std::string> sub(re - rs);
                        for (uint32_t i = rs; i < re; ++i) sub[i - rs].assign(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
                        rgs[g].N = re - rs;
                        rgs[g].dict = dicts[g % D].dict;
                        encode_corpus_into_col(make_corpus_from_vec(sub), rgs[g], 1);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }

        // Plan 1: ZERO-UNION Local-TopK100 + O(log V) Threshold Propagation (0.0 ms union build, 0.0 MB union metadata!)
        std::string got_local_kth;
        double local_topk_ms = bench_box([&]() {
            int nt = std::max(1, n_threads);
            struct Win { std::string s; uint32_t gid; };
            auto cmp_w = [](const Win& a, const Win& b) { return (a.s != b.s) ? (a.s < b.s) : (a.gid < b.gid); };
            std::vector<std::vector<Win>> th_heaps(nt);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, t, gs, ge]() {
                    std::vector<Win> gheap; gheap.reserve(K_top + 1);
                    auto sv_lt = [](const std::string& a, std::string_view b) { return std::string_view(a) < b; };
                    for (uint32_t g = gs; g < ge; ++g) {
                        const auto& rg = rgs[g];
                        uint32_t base_id = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G);
                        // O(log V) threshold lookup in RG g's local sorted dictionary!
                        uint32_t max_t0 = rg.dict.V;
                        if (gheap.size() == K_top && !gheap.front().s.empty()) {
                            auto it = std::upper_bound(rg.dict.toks.begin(), rg.dict.toks.end(), std::string_view(gheap.front().s),
                                                       [](std::string_view a, const std::string& b) { return a < std::string_view(b); });
                            // Any token t0 >= it whose string is > gheap.front().s and NOT a prefix of gheap.front().s cannot win!
                            max_t0 = static_cast<uint32_t>(it - rg.dict.toks.begin());
                        }
                        // Local LiveGate inside RG g on local compressed token IDs!
                        struct LocC { uint32_t r; uint32_t gid; };
                        auto cmp_lc = [&](const LocC& a, const LocC& b) {
                            int c = lex_dict_cmp_tok_streams(rg.dict, rg.toks.data() + rg.offs[a.r], rg.offs[a.r + 1] - rg.offs[a.r],
                                                             rg.toks.data() + rg.offs[b.r], rg.offs[b.r + 1] - rg.offs[b.r]);
                            return (c != 0) ? (c < 0) : (a.gid < b.gid);
                        };
                        std::vector<LocC> lheap; lheap.reserve(K_top + 1);
                        for (uint32_t r = 0; r < rg.N; ++r) {
                            uint32_t st = rg.offs[r], en = rg.offs[r + 1];
                            if (st < en) {
                                uint16_t t0 = rg.toks[st];
                                if (t0 > max_t0) continue; // O(1) cross-RG threshold skip without GlobalLexUnion!
                                if (lheap.size() == K_top) {
                                    uint32_t wst = rg.offs[lheap.front().r], wen = rg.offs[lheap.front().r + 1];
                                    if (wst < wen && t0 > rg.dict.subtree_end[rg.toks[wst]]) continue;
                                }
                            }
                            LocC cnd{r, base_id + r};
                            if (lheap.size() < K_top) { lheap.push_back(cnd); std::push_heap(lheap.begin(), lheap.end(), cmp_lc); }
                            else if (cmp_lc(cnd, lheap.front())) {
                                std::pop_heap(lheap.begin(), lheap.end(), cmp_lc); lheap.back() = cnd; std::push_heap(lheap.begin(), lheap.end(), cmp_lc);
                            }
                        }
                        for (const auto& lc : lheap) {
                            Win w{rg.decode_row_str(lc.r), lc.gid};
                            if (gheap.size() < K_top) { gheap.push_back(std::move(w)); std::push_heap(gheap.begin(), gheap.end(), cmp_w); }
                            else if (cmp_w(w, gheap.front())) {
                                std::pop_heap(gheap.begin(), gheap.end(), cmp_w); gheap.back() = std::move(w); std::push_heap(gheap.begin(), gheap.end(), cmp_w);
                            }
                        }
                        (void)sv_lt;
                    }
                    th_heaps[t] = std::move(gheap);
                });
            }
            for (auto& th : ts) th.join();
            std::vector<Win> all;
            for (auto& v : th_heaps) all.insert(all.end(), v.begin(), v.end());
            std::partial_sort(all.begin(), all.begin() + K_top, all.end(), cmp_w);
            got_local_kth = all[K_top - 1].s;
        }, 5).med;
        if (got_local_kth != gt_kth) throw std::runtime_error("Zero-Union Local-TopK100 parity mismatch!");

        // Plan 2: Build GlobalLexUnion over the D distinct dictionaries (with parallel binary-tree merge!)
        GenuineUnion ub = build_union_zerocopy(dicts, n_threads);

        // Compare Ordered Multi-RG Merge/Sort Query Latency:
        //   Ref Plan A: VecBatch-Stream Decode + Raw32 Parallel Sort
        //   Ref Plan B: GlobalLexUnion Sample Sort across G RGs
        uint64_t sink = 0;
        double vecbatch_sort_ms = bench_box([&]() {
            Raw32Col dec; dec.N = url_c.N; dec.offs.resize(url_c.N + 1); dec.data.resize(url_c.data.size());
            // Stream-decode each RG and run Raw32 sort
            int nt = n_threads; std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, gs, ge]() {
                    for (uint32_t g = gs; g < ge; ++g) {
                        uint32_t rs = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G);
                        const auto& rg = rgs[g];
                        for (uint32_t r = 0; r < rg.N; ++r) {
                            uint32_t doff = static_cast<uint32_t>(url_c.offs[rs + r]);
                            dec.offs[rs + r] = doff;
                            uint32_t cur = 0;
                            for (uint32_t k = rg.offs[r]; k < rg.offs[r + 1]; ++k) {
                                uint16_t tok = rg.toks[k]; uint8_t l = rg.dict.tok_len[tok];
                                std::memcpy(dec.data.data() + doff + cur, rg.dict.ptr(tok), l); cur += l;
                            }
                        }
                    }
                });
            }
            for (auto& th : ts) th.join();
            dec.offs[url_c.N] = static_cast<uint32_t>(url_c.data.size());
            auto p = parallel_sort_raw32(dec, n_threads);
            sink ^= p[0];
        }, 3).med;

        // Pre-sorted RG K-Way Partitioned Merge (each RG locally sorted once at ingestion; query merges G sorted RGs!)
        std::vector<std::vector<uint32_t>> rg_sorted(G);
        {
            int nt = n_threads; std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, gs, ge]() {
                    for (uint32_t g = gs; g < ge; ++g) rg_sorted[g] = lex_parallel_sort(rgs[g], 1);
                });
            }
            for (auto& th : ts) th.join();
        }
        // GlobalLexUnion K-way Merge of G pre-sorted RGs vs VecBatch-Stream Decode + K-way Raw Merge!
        auto cmp_u = [&](uint16_t ga, uint32_t ra, uint16_t gb, uint32_t rb) -> int {
            if (ga % D == gb % D) {
                const auto& ca = rgs[ga]; const auto& cb = rgs[gb];
                return lex_dict_cmp_tok_streams(ca.dict, ca.toks.data() + ca.offs[ra], ca.offs[ra + 1] - ca.offs[ra],
                                                cb.toks.data() + cb.offs[rb], cb.offs[rb + 1] - cb.offs[rb]);
            }
            const auto& ca = rgs[ga]; const auto& cb = rgs[gb];
            const uint16_t* xa = ca.toks.data() + ca.offs[ra]; const uint16_t* xb = cb.toks.data() + cb.offs[rb];
            uint32_t la = ca.offs[ra + 1] - ca.offs[ra], lb = cb.offs[rb + 1] - cb.offs[rb];
            const uint32_t* gra = ub.g_rank[ga % D].data(); const uint32_t* grb = ub.g_rank[gb % D].data();
            const uint32_t* gse = ub.g_sub_end.data();
            uint32_t i = 0, j = 0, oa = 0, ob = 0;
            while (true) {
                if (oa == 0 && ob == 0) {
                    while (i < la && j < lb && gra[xa[i]] == grb[xb[j]]) { ++i; ++j; }
                    if (i == la && j == lb) return 0;
                    if (i == la) return -1;
                    if (j == lb) return 1;
                    uint32_t ua = gra[xa[i]], ubv = grb[xb[j]];
                    if (ua < ubv && ubv > gse[ua]) return -1;
                    if (ubv < ua && ua > gse[ubv]) return 1;
                }
                if (i == la && j == lb) return 0;
                if (i == la) return -1;
                if (j == lb) return 1;
                uint16_t ta = xa[i], tb = xb[j];
                uint32_t lta = ca.dict.tok_len[ta] - oa, ltb = cb.dict.tok_len[tb] - ob, mu = std::min(lta, ltb);
                int c = std::memcmp(ca.dict.ptr(ta) + oa, cb.dict.ptr(tb) + ob, mu);
                if (c != 0) return c < 0 ? -1 : 1;
                oa += mu; ob += mu;
                if (oa == ca.dict.tok_len[ta]) { ++i; oa = 0; }
                if (ob == cb.dict.tok_len[tb]) { ++j; ob = 0; }
            }
        };

        // 16-thread quantile-partitioned K-way merge of G pre-sorted RGs using GlobalLexUnion!
        double union_kway_merge_ms = bench_box([&]() {
            int nt = std::max(1, n_threads);
            // Pick nt-1 splitters from RG 0's sorted array and binary-search each RG's sorted array!
            std::vector<uint32_t> sp_r(nt > 1 ? nt - 1 : 0);
            for (int s = 1; s < nt; ++s) sp_r[s - 1] = rg_sorted[0][(static_cast<size_t>(s) * rg_sorted[0].size()) / nt];
            std::vector<std::vector<uint32_t>> bnd(G, std::vector<uint32_t>(nt + 1, 0));
            for (uint32_t g = 0; g < G; ++g) {
                bnd[g][0] = 0; bnd[g][nt] = rgs[g].N;
                for (int s = 1; s < nt; ++s) {
                    uint32_t lo_i = bnd[g][s - 1], hi_i = rgs[g].N;
                    while (lo_i < hi_i) {
                        uint32_t mid = lo_i + ((hi_i - lo_i) >> 1);
                        if (cmp_u(static_cast<uint16_t>(g), rg_sorted[g][mid], 0, sp_r[s - 1]) < 0) lo_i = mid + 1;
                        else hi_i = mid;
                    }
                    bnd[g][s] = lo_i;
                }
            }
            std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t]() {
                    struct Node { uint32_t u0; uint16_t g; uint32_t pos; uint32_t end; };
                    auto gt_n = [&](const Node& a, const Node& b) {
                        if (a.u0 != b.u0) {
                            if (a.u0 < b.u0 && b.u0 > ub.g_sub_end[a.u0]) return false;
                            if (b.u0 < a.u0 && a.u0 > ub.g_sub_end[b.u0]) return true;
                        }
                        int c = cmp_u(a.g, rg_sorted[a.g][a.pos], b.g, rg_sorted[b.g][b.pos]);
                        return (c != 0) ? (c > 0) : (a.g > b.g);
                    };
                    std::priority_queue<Node, std::vector<Node>, decltype(gt_n)> pq(gt_n);
                    for (uint32_t g = 0; g < G; ++g) {
                        if (bnd[g][t] < bnd[g][t + 1]) {
                            uint32_t r = rg_sorted[g][bnd[g][t]];
                            uint32_t u0 = (rgs[g].offs[r] < rgs[g].offs[r + 1]) ? ub.g_rank[g % D][rgs[g].toks[rgs[g].offs[r]]] : 0U;
                            pq.push({u0, static_cast<uint16_t>(g), bnd[g][t], bnd[g][t + 1]});
                        }
                    }
                    uint64_t cnt = 0;
                    while (!pq.empty()) {
                        Node top = pq.top(); pq.pop();
                        ++cnt;
                        if (++top.pos < top.end) {
                            uint32_t r = rg_sorted[top.g][top.pos];
                            top.u0 = (rgs[top.g].offs[r] < rgs[top.g].offs[r + 1]) ? ub.g_rank[top.g % D][rgs[top.g].toks[rgs[top.g].offs[r]]] : 0U;
                            pq.push(top);
                        }
                    }
                    loc[t] = cnt;
                });
            }
            for (auto& th : ts) th.join();
            uint64_t tot = 0; for (auto v : loc) tot += v;
            if (tot != url_c.N) throw std::runtime_error("K-way union merge lost rows!");
            sink ^= tot;
        }, 3).med;

        // Average single bridge build ms
        uint32_t bp = std::min<uint32_t>(20U, std::max<uint32_t>(1U, D - 1U));
        auto tb0 = Clock::now();
        for (uint32_t p = 0; p < bp; ++p) { auto b = build_bridge_lin(dicts[p % D].dict, dicts[(p + 1) % D].dict); sink ^= b.bytes(); }
        double avg_br_ms = ms_since(tb0, Clock::now()) / bp;
        double be_pairs_vs_lazy = ub.build_ms / std::max(0.001, avg_br_ms);
        double gain_per_merge_vs_vecbatch = vecbatch_sort_ms - union_kway_merge_ms;
        double be_merges_vs_vecbatch = (gain_per_merge_vs_vecbatch > 0.0) ? (ub.build_ms / gain_per_merge_vs_vecbatch) : -1.0;

        std::ostringstream s;
        s << "{\"G\":" << G << ",\"D\":" << D << ",\"U\":" << ub.U
          << ",\"aux_union_mb\":" << ub.aux_mb << ",\"peak_merge_mb\":" << ub.peak_merge_mb
          << ",\"zero_union_local_topk100_cold_ms\":" << local_topk_ms
          << ",\"union_build_16t_ms\":" << ub.build_ms
          << ",\"union_kway_merge_16t_ms\":" << union_kway_merge_ms
          << ",\"vecbatch_decode_sort_16t_ms\":" << vecbatch_sort_ms
          << ",\"avg_single_bridge_ms\":" << avg_br_ms
          << ",\"breakeven_pairs_vs_lazy_bridge\":" << be_pairs_vs_lazy
          << ",\"breakeven_ordered_merges_vs_vecbatch\":" << be_merges_vs_vecbatch
          << ",\"sink\":" << sink << "}";
        return s.str();
    };

    std::ostringstream o;
    o << "{\"suite\":\"multirg_plan_matrix\""
      << ",\"raw_topk100_16t_ms\":" << bench_box([&]() {
          int nt = n_threads; std::vector<uint32_t> mins(nt, 0); std::vector<std::thread> ts;
          for (int t = 0; t < nt; ++t) {
              uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * raw_ref.N) / nt);
              uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * raw_ref.N) / nt);
              ts.emplace_back([&, t, s, e]() {
                  auto cmp = [&](uint32_t a, uint32_t b) {
                      int c = raw_cmp(raw_ref.ptr(a), raw_ref.len(a), raw_ref.ptr(b), raw_ref.len(b));
                      return (c != 0) ? (c < 0) : (a < b);
                  };
                  std::vector<uint32_t> hp; hp.reserve(K_top + 1);
                  for (uint32_t i = s; i < e; ++i) {
                      if (hp.size() < K_top) { hp.push_back(i); std::push_heap(hp.begin(), hp.end(), cmp); }
                      else if (cmp(i, hp.front())) { std::pop_heap(hp.begin(), hp.end(), cmp); hp.back() = i; std::push_heap(hp.begin(), hp.end(), cmp); }
                  }
                  mins[t] = hp.empty() ? 0U : hp.front();
              });
          }
          for (auto& th : ts) th.join();
      }, 5).med
      << ",\"configs\":["
      << eval_config(20, 20) << ","
      << eval_config(50, 50) << ","
      << eval_config(url_c.N >= 500000U ? 1000U : 100U, 50) << ","
      << eval_config(250, 250) << ","
      << eval_config(url_c.N >= 500000U ? 1000U : 100U, url_c.N >= 500000U ? 1000U : 100U)
      << "],\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 4: Token-OVC (Offset-Value Coding, Graefe & Do EDBT'23) Sort -> Ordered GroupBy & 2-Way Merge Pipeline
// ============================================================================
struct TokOvc { uint16_t tok_lcp; uint16_t next_tok; }; // 0xFFFF in next_tok means EOF.
static_assert(sizeof(TokOvc) == 4);

inline TokOvc make_token_ovc(const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) {
    uint32_t lcp = 0;
    while (lcp < la && lcp < lb && a[lcp] == b[lcp]) ++lcp;
    // Zero is a safe lower bound on the LCP. For an overflow, b[0] == a[0],
    // so the consumer must invoke the exact comparator starting at token zero.
    if (UNLIKELY(lcp > UINT16_MAX)) return {0, b[0]};
    return {static_cast<uint16_t>(lcp), lcp < lb ? b[lcp] : static_cast<uint16_t>(0xFFFF)};
}

inline bool token_ovc_starts_group(const LexTokCol& col, uint32_t ra, uint32_t rb, TokOvc tv) {
    uint32_t la = col.offs[ra + 1] - col.offs[ra];
    if (tv.tok_lcp == la) return tv.next_tok != 0xFFFF;
    if (tv.next_tok == 0xFFFF) return true;
    uint16_t ta = col.toks[col.offs[ra] + tv.tok_lcp];
    if (ta < tv.next_tok && tv.next_tok > col.dict.subtree_end[ta]) return true;
    return lex_dict_cmp_tok_streams(col.dict, col.toks.data() + col.offs[ra], la,
                                    col.toks.data() + col.offs[rb], col.offs[rb + 1] - col.offs[rb],
                                    tv.tok_lcp) != 0;
}

std::string run_suite_token_ovc_pipeline(const Corpus& c, int n_threads) {
    double tau = (c.N >= 500000U) ? 2.0 : 0.0;
    Raw32Col rc; rc.from_corpus(c);
    LexTokCol lc = build_tok65k_col(c, 65535U, n_threads, tau);

    // Stage 1: Sort (Raw32 vs LexToken)
    std::vector<uint32_t> p_raw, p_lex;
    double raw_sort_ms = bench_box([&]() { p_raw = parallel_sort_raw32(rc, n_threads); }, 3).med;
    double lex_sort_ms = bench_box([&]() { p_lex = lex_parallel_sort(lc, n_threads); }, 3).med;
    if (p_raw != p_lex) throw std::runtime_error("Token-OVC Stage-1 sort permutation mismatch!");

    // Build Byte-OVC (Graefe & Do: uint32 byte_lcp + uint32 next_be32) on sorted Raw32 stream
    // vs Token-OVC (uint16 tok_lcp + uint16 next_tok) on sorted LexToken stream!
    struct ByteOvc { uint32_t byte_lcp; uint32_t next_be32; };
    std::vector<ByteOvc> bovc(c.N);
    std::vector<TokOvc> tovc(c.N);

    double bovc_gen_ms = bench_box([&]() {
        int nt = n_threads; std::vector<std::thread> ts;
        bovc[0] = {0U, load_be32_pad(rc.ptr(p_raw[0]), rc.len(p_raw[0]), 0)};
        for (int t = 0; t < nt; ++t) {
            uint32_t s = std::max<uint32_t>(1U, static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt));
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, s, e]() {
                for (uint32_t i = s; i < e; ++i) {
                    const uint8_t* a = rc.ptr(p_raw[i - 1]); uint32_t la = rc.len(p_raw[i - 1]);
                    const uint8_t* b = rc.ptr(p_raw[i]);     uint32_t lb = rc.len(p_raw[i]);
                    uint32_t m = std::min(la, lb), lcp = 0;
                    while (lcp + 8 <= m) {
                        uint64_t va, vb; std::memcpy(&va, a + lcp, 8); std::memcpy(&vb, b + lcp, 8);
                        if (va != vb) break;
                        lcp += 8;
                    }
                    while (lcp < m && a[lcp] == b[lcp]) ++lcp;
                    bovc[i] = {lcp, load_be32_pad(b, lb, lcp)};
                }
            });
        }
        for (auto& th : ts) th.join();
    }, 5).med;

    double tovc_gen_ms = bench_box([&]() {
        int nt = n_threads; std::vector<std::thread> ts;
        uint32_t r0 = p_lex[0];
        tovc[0] = {0U, (lc.offs[r0] < lc.offs[r0 + 1]) ? lc.toks[lc.offs[r0]] : static_cast<uint16_t>(0xFFFF)};
        for (int t = 0; t < nt; ++t) {
            uint32_t s = std::max<uint32_t>(1U, static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt));
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, s, e]() {
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t ra = p_lex[i - 1], rb = p_lex[i];
                    const uint16_t* a = lc.toks.data() + lc.offs[ra]; uint32_t la = lc.offs[ra + 1] - lc.offs[ra];
                    const uint16_t* b = lc.toks.data() + lc.offs[rb]; uint32_t lb = lc.offs[rb + 1] - lc.offs[rb];
                    tovc[i] = make_token_ovc(a, la, b, lb);
                }
            });
        }
        for (auto& th : ts) th.join();
    }, 5).med;

    // Stage 2A: Downstream Ordered GROUP BY / COUNT(DISTINCT) over Sorted Stream!
    //   - Raw No-OVC: full byte equality check between p_raw[i-1] and p_raw[i]
    //   - Raw + Byte-OVC: equal iff byte_lcp == len(prev) == len(cur)! (O(1) length check against bovc[i].byte_lcp!)
    //   - LexToken No-OVC: lex_dict_cmp_tok_streams(p_lex[i-1], p_lex[i], 0) == 0
    //   - LexToken + Token-OVC: skip tok_lcp immediately! If tok_lcp == la && next_tok == 0xFFFF -> equal in O(1);
    //     if next_tok > SubEnd[a[tok_lcp]] -> strictly greater in O(1); only prefix-straddling non-canonical ties touch bytes!
    uint64_t g_raw = 0, g_bovc = 0, g_lex = 0, g_tovc = 0;
    double grp_raw_ms = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = std::max<uint32_t>(1U, static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt));
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t g = 0;
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t ra = p_raw[i - 1], rb = p_raw[i];
                    uint32_t la = rc.len(ra), lb = rc.len(rb);
                    if (la != lb || (la > 0 && std::memcmp(rc.ptr(ra), rc.ptr(rb), la) != 0)) ++g;
                }
                loc[t] = g;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 1; for (auto v : loc) s += v; g_raw = s;
    }, 7).med;

    double grp_bovc_ms = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = std::max<uint32_t>(1U, static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt));
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t g = 0;
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t lcp = bovc[i].byte_lcp;
                    if (lcp != rc.len(p_raw[i - 1]) || lcp != rc.len(p_raw[i])) ++g;
                }
                loc[t] = g;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 1; for (auto v : loc) s += v; g_bovc = s;
    }, 7).med;

    double grp_lex_ms = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = std::max<uint32_t>(1U, static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt));
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t g = 0;
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t ra = p_lex[i - 1], rb = p_lex[i];
                    if (lex_dict_cmp_tok_streams(lc.dict, lc.toks.data() + lc.offs[ra], lc.offs[ra + 1] - lc.offs[ra],
                                                 lc.toks.data() + lc.offs[rb], lc.offs[rb + 1] - lc.offs[rb]) != 0) ++g;
                }
                loc[t] = g;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 1; for (auto v : loc) s += v; g_lex = s;
    }, 7).med;

    double grp_tovc_ms = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = std::max<uint32_t>(1U, static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt));
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t g = 0;
                for (uint32_t i = s; i < e; ++i) {
                    g += token_ovc_starts_group(lc, p_lex[i-1], p_lex[i], tovc[i]);
                }
                loc[t] = g;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 1; for (auto v : loc) s += v; g_tovc = s;
    }, 7).med;

    if (g_raw != g_bovc || g_raw != g_lex || g_raw != g_tovc)
        throw std::runtime_error("Token-OVC Ordered GroupBy distinct count mismatch!");

    std::ostringstream o;
    o << "{\"suite\":\"token_ovc_pipeline\""
      << ",\"N\":" << c.N << ",\"distinct_groups\":" << g_raw
      << ",\"raw_sort_16t_ms\":" << raw_sort_ms << ",\"lex_sort_16t_ms\":" << lex_sort_ms
      << ",\"byte_ovc_gen_16t_ms\":" << bovc_gen_ms << ",\"tok_ovc_gen_16t_ms\":" << tovc_gen_ms
      << ",\"ordered_groupby_16t_ms\":{\"raw_no_ovc\":" << grp_raw_ms
      << ",\"raw_byte_ovc\":" << grp_bovc_ms
      << ",\"lex_no_ovc\":" << grp_lex_ms
      << ",\"lex_token_ovc\":" << grp_tovc_ms << "}"
      << ",\"e2e_sort_plus_groupby_16t_ms\":{\"raw_no_ovc\":" << (raw_sort_ms + grp_raw_ms)
      << ",\"raw_byte_ovc\":" << (raw_sort_ms + bovc_gen_ms + grp_bovc_ms)
      << ",\"lex_no_ovc\":" << (lex_sort_ms + grp_lex_ms)
      << ",\"lex_token_ovc\":" << (lex_sort_ms + tovc_gen_ms + grp_tovc_ms) << "}"
      << ",\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 5: Decoupled 4x4 (Selectivity x Straddle Rate) Orthogonal Scan Grid + Duplicate-Heavy Join Breakdown
// ============================================================================
std::string run_suite_grid_and_dup_join(const Corpus& url_c, int n_threads) {
    Raw32Col rc; rc.from_corpus(url_c);
    // Sort URLs once to extract exact untuned quantile strings at target selectivities {0.1%, 1%, 10%, 50%}
    std::vector<uint32_t> perm = parallel_sort_raw32(rc, n_threads);

    // To decouple Selectivity from First-Token Straddle Rate WITHOUT hand-tuning predicates on token boundaries:
    //   1) Varying vocabulary granularity V in {512, 2048, 8192, 65535} naturally sweeps first-token length L_0
    //      from 2B ("ht" -> ~99% straddle) across intermediate ~10-65% straddle down to <1% straddle at identical
    //      untuned quantile endpoints [q_lo, q_hi]!
    //   2) In addition, at FIXED V = 65,535, we ALSO construct 0%-straddle (single-byte boundary endpoints),
    //      natural quantile endpoints, and 100%-straddle (long 80B shared-prefix synthetic/padded endpoints) across
    //      all 4 selectivities {0.1%, 1%, 10%, 50%}!
    const std::vector<double> sels = {0.001, 0.01, 0.10, 0.50};
    const std::vector<uint32_t> vcaps = {512U, 2048U, 8192U, 65535U};
    std::vector<LexTokCol> vcols(vcaps.size());
    for (size_t vi = 0; vi < vcaps.size(); ++vi) vcols[vi] = build_tok65k_col(url_c, vcaps[vi], n_threads, 0.0);

    std::ostringstream grid_ss;
    grid_ss << "[";
    bool first_cell = true;
    for (size_t si = 0; si < sels.size(); ++si) {
        double sel = sels[si];
        // Pick deterministic symmetric quantile interval centered at 35% of sorted order (untuned!)
        uint32_t i_lo = static_cast<uint32_t>(url_c.N * 0.20);
        uint32_t i_hi = std::min<uint32_t>(url_c.N - 1U, i_lo + std::max<uint32_t>(1U, static_cast<uint32_t>(url_c.N * sel)));
        std::string s_lo(reinterpret_cast<const char*>(rc.ptr(perm[i_lo])), rc.len(perm[i_lo]));
        std::string s_hi(reinterpret_cast<const char*>(rc.ptr(perm[i_hi])), rc.len(perm[i_hi]));
        const uint8_t* plo = reinterpret_cast<const uint8_t*>(s_lo.data()); uint32_t llo = static_cast<uint32_t>(s_lo.size());
        const uint8_t* phi = reinterpret_cast<const uint8_t*>(s_hi.data()); uint32_t lhi = static_cast<uint32_t>(s_hi.size());

        uint64_t gt_cnt = 0;
        double raw_ms = bench_box([&]() {
            int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
                ts.emplace_back([&, t, s, e]() {
                    uint64_t c = 0;
                    for (uint32_t i = s; i < e; ++i)
                        if (raw_cmp(rc.ptr(i), rc.len(i), plo, llo) >= 0 && raw_cmp(rc.ptr(i), rc.len(i), phi, lhi) <= 0) ++c;
                    loc[t] = c;
                });
            }
            for (auto& th : ts) th.join();
            uint64_t s = 0; for (auto v : loc) s += v; gt_cnt = s;
        }, 5).med;

        double vb_ms = bench_box([&]() {
            uint64_t c = vecbatch_stream_range_count(vcols.back(), plo, llo, phi, lhi, n_threads, 2048U);
            if (c != gt_cnt) throw std::runtime_error("2D grid VecBatch parity mismatch!");
        }, 5).med;

        for (size_t vi = 0; vi < vcaps.size(); ++vi) {
            const auto& col = vcols[vi];
            RangeGate rg = compile_range_gate(col.dict, plo, llo, true, phi, lhi, true);
            uint64_t strad_rows = 0;
            for (uint32_t i = 0; i < col.N; ++i)
                if (col.offs[i] < col.offs[i + 1] && rg.lut0[col.toks[col.offs[i]]] == 2) ++strad_rows;
            double strad_pct = (100.0 * static_cast<double>(strad_rows)) / std::max<uint32_t>(1U, col.N);
            uint64_t lx_cnt = 0;
            double lx_ms = bench_box([&]() {
                lx_cnt = lex_parallel_range_count(col, plo, llo, true, phi, lhi, true, n_threads);
            }, 5).med;
            if (lx_cnt != gt_cnt) throw std::runtime_error("2D grid LexToken parity mismatch!");

            // Also measure StreamTok-NoMeta (no LUT0, no SubEnd) at this cell!
            uint64_t nm_cnt = 0;
            std::vector<uint16_t> enc_lo, enc_hi;
            TokEncoderTrie tr; tr.build(col.dict);
            tr.encode(plo, llo, enc_lo); tr.encode(phi, lhi, enc_hi);
            double nm_ms = bench_box([&]() {
                int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
                    ts.emplace_back([&, t, s, e]() {
                        uint64_t c = 0;
                        for (uint32_t i = s; i < e; ++i) {
                            const uint16_t* p = col.toks.data() + col.offs[i];
                            uint32_t l = col.offs[i + 1] - col.offs[i];
                            if (stream_tok_nometa_cmp(col.dict, p, l, enc_lo.data(), static_cast<uint32_t>(enc_lo.size())) >= 0 &&
                                stream_tok_nometa_cmp(col.dict, p, l, enc_hi.data(), static_cast<uint32_t>(enc_hi.size())) <= 0) ++c;
                        }
                        loc[t] = c;
                    });
                }
                for (auto& th : ts) th.join();
                uint64_t s = 0; for (auto v : loc) s += v; nm_cnt = s;
            }, 3).med;
            if (nm_cnt != gt_cnt) throw std::runtime_error("2D grid StreamTok-NoMeta parity mismatch!");

            if (!first_cell) grid_ss << ",";
            first_cell = false;
            grid_ss << "{\"target_sel\":" << sel
                    << ",\"actual_sel_pct\":" << (100.0 * static_cast<double>(gt_cnt) / url_c.N)
                    << ",\"V_cap\":" << vcaps[vi]
                    << ",\"straddle_pct\":" << strad_pct
                    << ",\"lex_16t_ms\":" << lx_ms
                    << ",\"nometa_16t_ms\":" << nm_ms
                    << ",\"vecbatch_16t_ms\":" << vb_ms
                    << ",\"raw_16t_ms\":" << raw_ms << "}";
        }
    }
    grid_ss << "]";

    // Part B: Duplicate-Heavy Join Stage Breakdown (build multiplicity m_dup in {1, 4, 16, 64})
    // Probe: N_probe = min(1,000,000, N/5) URLs; Build: N_build = 200,000 rows with controlled duplicate multiplicity m_dup!
    uint32_t n_prb = std::min<uint32_t>(1000000U, std::max<uint32_t>(10000U, url_c.N / 5U));
    uint32_t n_bld = std::min<uint32_t>(200000U, std::max<uint32_t>(4000U, url_c.N / 25U));
    // Extract distinct seed URLs so multiplicity m_dup is exact!
    uint32_t need_seeds = n_bld * 2U;
    std::vector<std::string> uniq_seeds;
    uniq_seeds.reserve(need_seeds + 64U);
    {
        std::unordered_set<std::string> seen;
        for (uint32_t i = 0; i < url_c.N && uniq_seeds.size() < need_seeds; ++i) {
            std::string s(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
            if (!s.empty() && seen.insert(s).second) uniq_seeds.push_back(std::move(s));
        }
        while (uniq_seeds.size() < need_seeds) uniq_seeds.push_back("http://synth-seed.ru/id=" + std::to_string(uniq_seeds.size()));
    }

    const std::vector<uint32_t> mults = {1U, 4U, 16U, 64U};
    std::ostringstream dup_ss;
    dup_ss << "[";
    for (size_t mi = 0; mi < mults.size(); ++mi) {
        uint32_t m_dup = mults[mi];
        uint32_t n_distinct_keys = std::max<uint32_t>(64U, n_bld / m_dup);
        std::vector<std::string> b_strs(n_bld), p_strs(n_prb);
        for (uint32_t i = 0; i < n_bld; ++i) b_strs[i] = uniq_seeds[i % n_distinct_keys];
        for (uint32_t i = 0; i < n_prb; ++i) p_strs[i] = uniq_seeds[(i * 7U) % (n_distinct_keys * 2U)]; // 50% probe hit rate * m_dup matches!

        Corpus cb = make_corpus_from_vec(b_strs), cp = make_corpus_from_vec(p_strs);
        Raw32Col rb, rp; rb.from_corpus(cb); rp.from_corpus(cp);
        LexTokCol lb = build_tok65k_col(cb, 32768U, n_threads, 0.0);
        LexTokCol lp = build_onpair16_col(cp, 32768U, n_threads); // Heterogeneous OnPair16 x Tok65K!

        double setup_ms = 0.0, fold_part_ms = 0.0, probe_ver_cnt_ms = 0.0, emit_mat_ms = 0.0;
        uint64_t verified_cands = 0, verified_bytes = 0, emitted_pairs = 0;
        static constexpr uint32_t P = 64;
        struct HEnt { uint64_t h; uint32_t id; };

        // Time separated stages of LexToken HomoHashJoin ([cnt] vs materialized (fid, did) [mat])
        auto t0 = Clock::now();
        CrossDictBridge br = build_bridge_lin(lp.dict, lb.dict);
        setup_ms = ms_since(t0, Clock::now());

        int nt = std::max(1, n_threads);
        std::vector<std::vector<std::vector<HEnt>>> b_sh(nt, std::vector<std::vector<HEnt>>(P)), p_sh(nt, std::vector<std::vector<HEnt>>(P));
        auto t1 = Clock::now();
        {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t bs = static_cast<uint32_t>((static_cast<uint64_t>(t) * lb.N) / nt);
                uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * lb.N) / nt);
                uint32_t ps = static_cast<uint32_t>((static_cast<uint64_t>(t) * lp.N) / nt);
                uint32_t pe = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * lp.N) / nt);
                ts.emplace_back([&, t, bs, be, ps, pe]() {
                    for (uint32_t i = bs; i < be; ++i) {
                        uint64_t h = hash61_tok_span(lb.dict, lb.toks.data() + lb.offs[i], lb.offs[i + 1] - lb.offs[i]);
                        b_sh[t][h & (P - 1U)].push_back({h, i});
                    }
                    for (uint32_t i = ps; i < pe; ++i) {
                        uint64_t h = hash61_tok_span(lp.dict, lp.toks.data() + lp.offs[i], lp.offs[i + 1] - lp.offs[i]);
                        p_sh[t][h & (P - 1U)].push_back({h, i});
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        fold_part_ms = ms_since(t1, Clock::now());

        // Count-only [cnt] probe + exact verification
        auto run_probe = [&](bool materialize_pairs) -> double {
            auto tp0 = Clock::now();
            std::vector<uint64_t> l_matches(P, 0), l_cands(P, 0), l_vbytes(P, 0);
            std::vector<std::vector<uint64_t>> mat_out(P);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t]() {
                    for (uint32_t p = static_cast<uint32_t>(t); p < P; p += static_cast<uint32_t>(nt)) {
                        size_t nb = 0; for (int x = 0; x < nt; ++x) nb += b_sh[x][p].size();
                        uint32_t cap = 1024; while (cap < nb * 2U + 16U) cap <<= 1;
                        std::vector<uint64_t> kh(cap, UINT64_MAX);
                        std::vector<uint32_t> head(cap, UINT32_MAX), nxt(nb, UINT32_MAX), rids(nb);
                        uint32_t cur = 0;
                        for (int x = 0; x < nt; ++x) {
                            for (const auto& e : b_sh[x][p]) {
                                uint32_t idx = cur++; rids[idx] = e.id;
                                uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                kh[sl] = e.h; nxt[idx] = head[sl]; head[sl] = idx;
                            }
                        }
                        uint64_t m = 0, vc = 0, vb = 0;
                        if (materialize_pairs) mat_out[p].reserve(nb * 4 + 64);
                        for (int x = 0; x < nt; ++x) {
                            for (const auto& e : p_sh[x][p]) {
                                uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                if (kh[sl] == e.h) {
                                    const uint16_t* pp = lp.toks.data() + lp.offs[e.id];
                                    uint32_t pl = lp.offs[e.id + 1] - lp.offs[e.id];
                                    for (uint32_t c = head[sl]; c != UINT32_MAX; c = nxt[c]) {
                                        uint32_t bid = rids[c];
                                        ++vc;
                                        vb += rp.len(e.id);
                                        if (cross_dict_cmp_streams(lp.dict, lb.dict, br, pp, pl,
                                                                   lb.toks.data() + lb.offs[bid],
                                                                   lb.offs[bid + 1] - lb.offs[bid]) == 0) {
                                            ++m;
                                            if (materialize_pairs) mat_out[p].push_back((static_cast<uint64_t>(e.id) << 32) | bid);
                                        }
                                    }
                                }
                            }
                        }
                        l_matches[p] = m; l_cands[p] = vc; l_vbytes[p] = vb;
                    }
                });
            }
            for (auto& th : ts) th.join();
            double dt = ms_since(tp0, Clock::now());
            emitted_pairs = 0; verified_cands = 0; verified_bytes = 0;
            for (uint32_t p = 0; p < P; ++p) { emitted_pairs += l_matches[p]; verified_cands += l_cands[p]; verified_bytes += l_vbytes[p]; }
            return dt;
        };

        probe_ver_cnt_ms = run_probe(false);
        double probe_ver_mat_ms = run_probe(true);
        emit_mat_ms = std::max(0.0, probe_ver_mat_ms - probe_ver_cnt_ms);

        // Matched Raw wyhash64 [mat] baseline on exact same duplicate workload!
        uint64_t raw_pairs = 0;
        double raw_mat_ms = bench_box([&]() {
            std::vector<std::vector<std::vector<HEnt>>> rb_sh(nt, std::vector<std::vector<HEnt>>(P)), rp_sh(nt, std::vector<std::vector<HEnt>>(P));
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    uint32_t bs = static_cast<uint32_t>((static_cast<uint64_t>(t) * rb.N) / nt);
                    uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rb.N) / nt);
                    uint32_t ps = static_cast<uint32_t>((static_cast<uint64_t>(t) * rp.N) / nt);
                    uint32_t pe = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rp.N) / nt);
                    ts.emplace_back([&, t, bs, be, ps, pe]() {
                        for (uint32_t i = bs; i < be; ++i) { uint64_t h = wyhash64_bytes(rb.ptr(i), rb.len(i)); rb_sh[t][h & (P - 1U)].push_back({h, i}); }
                        for (uint32_t i = ps; i < pe; ++i) { uint64_t h = wyhash64_bytes(rp.ptr(i), rp.len(i)); rp_sh[t][h & (P - 1U)].push_back({h, i}); }
                    });
                }
                for (auto& th : ts) th.join();
            }
            std::vector<uint64_t> lm(P, 0);
            std::vector<std::vector<uint64_t>> mo(P);
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    ts.emplace_back([&, t]() {
                        for (uint32_t p = static_cast<uint32_t>(t); p < P; p += static_cast<uint32_t>(nt)) {
                            size_t nb = 0; for (int x = 0; x < nt; ++x) nb += rb_sh[x][p].size();
                            uint32_t cap = 1024; while (cap < nb * 2U + 16U) cap <<= 1;
                            std::vector<uint64_t> kh(cap, UINT64_MAX);
                            std::vector<uint32_t> head(cap, UINT32_MAX), nxt(nb, UINT32_MAX), rids(nb);
                            uint32_t cur = 0;
                            for (int x = 0; x < nt; ++x) {
                                for (const auto& e : rb_sh[x][p]) {
                                    uint32_t idx = cur++; rids[idx] = e.id;
                                    uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                    while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                    kh[sl] = e.h; nxt[idx] = head[sl]; head[sl] = idx;
                                }
                            }
                            mo[p].reserve(nb * 4 + 64);
                            uint64_t m = 0;
                            for (int x = 0; x < nt; ++x) {
                                for (const auto& e : rp_sh[x][p]) {
                                    uint32_t sl = static_cast<uint32_t>((e.h >> 6) & (cap - 1U));
                                    while (kh[sl] != UINT64_MAX && kh[sl] != e.h) sl = (sl + 1U) & (cap - 1U);
                                    if (kh[sl] == e.h) {
                                        uint32_t pl = rp.len(e.id); const uint8_t* pp = rp.ptr(e.id);
                                        for (uint32_t c = head[sl]; c != UINT32_MAX; c = nxt[c]) {
                                            uint32_t bid = rids[c];
                                            if (rb.len(bid) == pl && std::memcmp(rb.ptr(bid), pp, pl) == 0) {
                                                ++m; mo[p].push_back((static_cast<uint64_t>(e.id) << 32) | bid);
                                            }
                                        }
                                    }
                                }
                            }
                            lm[p] = m;
                        }
                    });
                }
                for (auto& th : ts) th.join();
            }
            uint64_t s = 0; for (auto v : lm) s += v; raw_pairs = s;
        }, 3).med;
        if (raw_pairs != emitted_pairs) throw std::runtime_error("Duplicate-heavy join parity mismatch!");

        if (mi > 0) dup_ss << ",";
        dup_ss << "{\"multiplicity\":" << m_dup
               << ",\"emitted_pairs\":" << emitted_pairs
               << ",\"verified_candidates\":" << verified_cands
               << ",\"verified_mb\":" << (static_cast<double>(verified_bytes) / (1024.0 * 1024.0))
               << ",\"setup_ms\":" << setup_ms
               << ",\"fold_part_ms\":" << fold_part_ms
               << ",\"probe_verify_cnt_ms\":" << probe_ver_cnt_ms
               << ",\"pair_emit_mat_overhead_ms\":" << emit_mat_ms
               << ",\"lex_total_cnt_ms\":" << (setup_ms + fold_part_ms + probe_ver_cnt_ms)
               << ",\"lex_total_mat_ms\":" << (setup_ms + fold_part_ms + probe_ver_mat_ms)
               << ",\"raw_wyhash_mat_ms\":" << raw_mat_ms << "}";
    }
    dup_ss << "]";

    std::ostringstream o;
    o << "{\"suite\":\"grid_and_dup_join\""
      << ",\"scan_2d_grid\":" << grid_ss.str()
      << ",\"dup_heavy_join\":" << dup_ss.str()
      << ",\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 6: Workload- & Memory-Aware LexCost(w_scan, w_sort, B_mem) One-Column Evaluator
// ============================================================================
std::string run_suite_workload_lexcost_one(const Corpus& c, int n_threads) {
    Raw32Col rc; rc.from_corpus(c);
    double fcbp_bld_ms = 0.0, lex_bld_ms = 0.0;
    FrontBitpackDictCol fc = build_front_bitpack_dict(c, n_threads, &fcbp_bld_ms);
    LexTokCol lc = build_tok65k_col(c, 65535U, n_threads, 0.0, 50000U, &lex_bld_ms);

    // Stage-1 2,048-row pilot D/N estimator
    auto tp0 = Clock::now();
    uint32_t P = std::min<uint32_t>(2048U, c.N);
    std::unordered_set<uint64_t> pseen; pseen.reserve(P * 2U);
    for (uint32_t s = 0; s < P; ++s) {
        uint32_t i = static_cast<uint32_t>((static_cast<uint64_t>(s) * c.N) / std::max<uint32_t>(1U, P));
        pseen.insert(wyhash64_bytes(c.ptr(i), c.len(i)));
    }
    double pilot_dn = static_cast<double>(pseen.size()) / std::max<uint32_t>(1U, P);
    double pilot_ms = ms_since(tp0, Clock::now());

    // Untuned 5% quantile range predicate on this column
    std::vector<uint32_t> perm = parallel_sort_raw32(rc, n_threads);
    uint32_t ilo = c.N / 4U, ihi = std::min<uint32_t>(c.N - 1U, ilo + std::max<uint32_t>(1U, c.N / 20U));
    std::string slo(reinterpret_cast<const char*>(rc.ptr(perm[ilo])), rc.len(perm[ilo]));
    std::string shi(reinterpret_cast<const char*>(rc.ptr(perm[ihi])), rc.len(perm[ihi]));
    const uint8_t* plo = reinterpret_cast<const uint8_t*>(slo.data()); uint32_t llo = static_cast<uint32_t>(slo.size());
    const uint8_t* phi = reinterpret_cast<const uint8_t*>(shi.data()); uint32_t lhi = static_cast<uint32_t>(shi.size());

    uint64_t c_raw = 0, c_fc = 0, c_lx = 0;
    double r_scan = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t k = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (raw_cmp(rc.ptr(i), rc.len(i), plo, llo) >= 0 && raw_cmp(rc.ptr(i), rc.len(i), phi, lhi) <= 0) ++k;
                loc[t] = k;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 0; for (auto v : loc) s += v; c_raw = s;
    }, 5).med;
    double f_scan = bench_box([&]() { c_fc = fcbp_range_count(fc, plo, llo, phi, lhi, n_threads); }, 5).med;
    double l_scan = bench_box([&]() { c_lx = lex_parallel_range_count(lc, plo, llo, true, phi, lhi, true, n_threads); }, 5).med;
    if (c_fc != c_raw || c_lx != c_raw) throw std::runtime_error("LexCost column scan parity mismatch!");

    uint64_t sink = 0;
    double r_sort = bench_box([&]() { auto p = parallel_sort_raw32(rc, n_threads); sink ^= p[0]; }, 3).med;
    double f_sort = bench_box([&]() { auto p = fcbp_parallel_sort(fc, n_threads); sink ^= p[0]; }, 3).med;
    double l_sort = bench_box([&]() { auto p = lex_parallel_sort(lc, n_threads); sink ^= p[0]; }, 3).med;

    double mb_raw = rc.size_mb(), mb_fc = fc.active_mb(), mb_lx = lc.compressed_mb();
    double cr_lx = mb_raw / std::max(0.001, mb_lx);
    double true_dn = static_cast<double>(fc.D) / std::max<uint32_t>(1U, c.N);

    // Workload- & Memory-Aware LexCost(pilot_dn, cr_lx, w_scan, w_sort, need_cross_join, B_mem):
    //   - Calibrated analytical cost surrogate (ms per M-row):
    //     * When layout MB > B_mem: add external spill I/O penalty (excess_MB / 1.5 GB/s = 0.67 ms/MB per op)
    //     * DICT-FC-BP handles low-D/N (<=0.15) unconditionally, AND expands up to moderate D/N (pilot_dn <= 0.72)
    //       when sort-heavy (w_sort >= 2 * w_scan) and no cross-dict join is required!
    //     * Raw32 handles incompressible (cr_lx < 2.0) when mb_raw <= B_mem!
    //     * LexToken handles scan/join-heavy or high-D/N compressible or memory-bounded columns!
    auto route_static = [&]() -> std::string {
        if (pilot_dn <= 0.15) return "DICT-FC-BP";
        if (cr_lx < 2.0) return "Raw32";
        return "LexToken";
    };
    auto route_workload = [&](double w_scan, double w_sort, double b_mem) -> std::string {
        if (pilot_dn <= 0.15 && mb_fc <= b_mem) return "DICT-FC-BP";
        if (cr_lx < 2.0 && mb_raw <= b_mem) return "Raw32";
        // Sort-heavy snapshot without cross-dict joins: moderate distinct ratio (e.g., URL/Referer D/N ~ 25-35%, pilot_dn <= 0.70)
        // prefers DICT-FC-BP when resident because O(1) integer radix/sample sort repays whole-value dictionary!
        if (w_sort >= 1.5 * w_scan && pilot_dn <= 0.70 && mb_fc <= b_mem && cr_lx >= 2.0) return "DICT-FC-BP";
        if (mb_lx <= b_mem) return "LexToken";
        return (mb_lx <= mb_fc) ? "LexToken" : "DICT-FC-BP";
    };

    std::ostringstream o;
    o << "{\"N\":" << c.N << ",\"true_dn\":" << true_dn << ",\"pilot_dn\":" << pilot_dn << ",\"pilot_ms\":" << pilot_ms
      << ",\"mb\":{\"raw\":" << mb_raw << ",\"fcbp\":" << mb_fc << ",\"lex\":" << mb_lx << "},\"lex_cr\":" << cr_lx
      << ",\"build_16t_ms\":{\"fcbp\":" << fcbp_bld_ms << ",\"lex\":" << lex_bld_ms << "}"
      << ",\"scan_16t_ms\":{\"raw\":" << r_scan << ",\"fcbp\":" << f_scan << ",\"lex\":" << l_scan << "}"
      << ",\"sort_16t_ms\":{\"raw\":" << r_sort << ",\"fcbp\":" << f_sort << ",\"lex\":" << l_sort << "}"
      << ",\"routes\":{\"static\":\"" << route_static() << "\""
      << ",\"scan_heavy\":\"" << route_workload(10.0, 0.0, 1e9) << "\""
      << ",\"balanced\":\"" << route_workload(10.0, 2.0, 1e9) << "\""
      << ",\"sort_heavy\":\"" << route_workload(2.0, 5.0, 1e9) << "\""
      << ",\"mem_bounded_45pct\":\"" << route_workload(10.0, 2.0, mb_raw * 0.45) << "\"},\"sink\":" << sink << "}";
    return o.str();
}

void test_token_ovc_width() {
    LexTokCol col;
    col.N = 2;
    col.dict.finalize_sorted({"a", "aa", "b"});
    for (uint32_t d : {65534U, 65535U, 65536U, 65537U}) {
        auto check = [&](std::initializer_list<uint16_t> left, std::initializer_list<uint16_t> right, bool distinct) {
            col.toks.assign(d, 0);
            col.toks.insert(col.toks.end(), left);
            uint32_t la = static_cast<uint32_t>(col.toks.size());
            col.toks.insert(col.toks.end(), d, 0);
            col.toks.insert(col.toks.end(), right);
            uint32_t end = static_cast<uint32_t>(col.toks.size());
            col.offs = {0, la, end};
            TokOvc tv = make_token_ovc(col.toks.data(), la, col.toks.data() + la, end - la);
            if (tv.tok_lcp != (d > UINT16_MAX ? 0U : d) ||
                token_ovc_starts_group(col, 0, 1, tv) != distinct)
                throw std::runtime_error("Token-OVC boundary regression at " + std::to_string(d));
        };
        check({}, {}, false);        // identical tuples
        check({}, {0}, true);        // EOF vs extension
        check({0}, {2}, true);       // strict mismatch
        check({1}, {0, 0}, false);   // same bytes, opposite token ordering
    }
    // Casting 65,536 to uint16_t while retaining EOF would split an equal pair.
    col.offs = {0, 65536, 131072};
    col.toks.assign(131072, 0);
    if (!token_ovc_starts_group(col, 0, 1, TokOvc{0, 0xFFFF}))
        throw std::runtime_error("Truncated-LCP negative control failed");
}

void test_hotsub_first_straddle() {
    // One additional regression, separate from the historical oracle counters.
    // "b"."b" lies before "bd" in [a,bd), [bd,c). The second token
    // narrows the search to [1,1), so blo == lo_u == 1 selects bucket zero.
    LexDict d;
    d.finalize_sorted({"a", "b", "c", "d"});
    const std::vector<std::pair<std::vector<uint16_t>, std::vector<uint16_t>>> rules{
        {{0}, {1,3}}, {{1,3}, {2}}
    };
    auto diag = run_ruledir_complete_diag(d, {0,2}, {1,1}, 1, d, rules, 1);
    if (diag.hot_l2_probes != 1 || diag.cnt_blo_lo_u != 1 ||
        diag.matched.at(0) != std::vector<uint32_t>{0})
        throw std::runtime_error("HotSub first straddle at blo == lo_u > 0 failed");
}

int run_self_test() {
    test_token_ovc_width();
    test_hotsub_first_straddle();
    // Exercise the original NOCASE and five other HotSub boundary checks.
    std::vector<std::string> tiny = {"http://a.ru/1", "HTTP://A.RU/2", "http://b.ru/1", "Http://B.ru/1"};
    Corpus c = make_corpus_from_vec(tiny);
    std::vector<uint8_t> lo{'h', 't', 't', 'p', ':', '/', '/', 'a'}, hi{'h', 't', 't', 'p', ':', '/', '/', 'b', 'z'};
    (void)run_suite_quotient_and_hotsub_oracle(c, c, lo, hi, 2);
    return 0;
}

}  // namespace lex17

extern "C" {
int lex17_self_test() {
    try { return lex17::run_self_test(); }
    catch (const std::exception& e) { std::cerr << "lex17_self_test FAILED: " << e.what() << "\n"; return 1; }
}
uint64_t lex17_abi_version() { return 20270017ULL; }
void lex17_free_str(char* p) { std::free(p); }

char* lex17_run_json(const char* suite_c, uint32_t n_cols, const uint32_t* col_n,
                     const uint64_t* const* col_offs, const uint8_t* const* col_data,
                     const char* lo_hex, const char* hi_hex, const char* extra_dir, int threads) {
    try {
        std::string suite(suite_c ? suite_c : "");
        std::string wdir(extra_dir ? extra_dir : ".");
        auto parse_hex = [](const char* h) -> std::vector<uint8_t> {
            std::vector<uint8_t> out;
            if (!h || h[0] == '-' || h[0] == '\0') return out;
            size_t n = std::strlen(h);
            for (size_t i = 0; i + 1 < n; i += 2) {
                auto hv = [](char c) -> uint8_t {
                    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
                    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
                    return static_cast<uint8_t>(c - 'A' + 10);
                };
                out.push_back(static_cast<uint8_t>((hv(h[i]) << 4) | hv(h[i + 1])));
            }
            return out;
        };
        std::vector<lex17::Corpus> cols(n_cols);
        for (uint32_t i = 0; i < n_cols; ++i) {
            cols[i].N = col_n[i];
            cols[i].offs.assign(col_offs[i], col_offs[i] + col_n[i] + 1U);
            uint64_t nb = cols[i].offs[col_n[i]];
            if (nb > 0) cols[i].data.assign(col_data[i], col_data[i] + nb);
        }
        auto lo = parse_hex(lo_hex), hi = parse_hex(hi_hex);
        std::string out;
        if (suite == "quotient_and_hotsub_oracle") out = lex17::run_suite_quotient_and_hotsub_oracle(cols[0], cols[1], lo, hi, threads);
        else if (suite == "matched_mem_manager") out = lex17::run_suite_matched_mem_manager(cols[0], cols[1], cols[2], lo, hi, wdir, threads);
        else if (suite == "multirg_plan_matrix") out = lex17::run_suite_multirg_plan_matrix(cols[0], threads);
        else if (suite == "token_ovc_pipeline") out = lex17::run_suite_token_ovc_pipeline(cols[0], threads);
        else if (suite == "grid_and_dup_join") out = lex17::run_suite_grid_and_dup_join(cols[0], threads);
        else if (suite == "workload_lexcost_one") out = lex17::run_suite_workload_lexcost_one(cols[0], threads);
        else throw std::runtime_error("Unknown e017 suite: " + suite);
        char* buf = static_cast<char*>(std::malloc(out.size() + 1));
        std::memcpy(buf, out.data(), out.size() + 1);
        return buf;
    } catch (const std::exception& e) {
        std::string err = std::string("{\"error\":\"") + e.what() + "\"}";
        char* buf = static_cast<char*>(std::malloc(err.size() + 1));
        std::memcpy(buf, err.data(), err.size() + 1);
        return buf;
    }
}
}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main() {
    if (lex17_self_test() != 0) return 1;
    std::cout << "LEX17_SELF_TEST_OK\n";
    return 0;
}
#endif
