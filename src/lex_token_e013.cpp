// lex_token_e013.cpp — VLDB 2027 Best-Paper Systems & Algebraic Elevation Engine
// Standalone C++17 engine adding 5 unified capabilities on top of the LexToken core algebra:
//   Module A: Homomorphic Cross-Dictionary & Heterogeneous-Codec Hash Join (HomoHashJoin)
//             O(N + M) zero-decompression equi-join over D_A != D_B, FSST-255 x Tok65K, OnPair-16b x Tok65K.
//   Module B: Two-Level Prefix-Adaptive Compressed HINT Directory (RuleIntervalDir v2)
//             O(M log K) HINT covering lists + O(V + K) 2-level hot-token (t0, t1) dispatch + L0-shifted 64b keys.
//   Module C: Zero-Decompression Order-Sensitive GROUP BY Pushdown (RegionID, COUNT(*), MIN(Title))
//             Compressed LUT0 filter + per-group SubEnd LiveGate MIN(Title) + decode only final group winners.
//   Module D: 4-Codec Universality & PVLDB'26 Direct Comparison (Tok65K, OnPair-16b, FSST-255, Llama3-Tok65K)
//             Includes faithful single-pass OnPair-16b and external pretrained LLM token table plug-in.
//   Module E: Dict-Pool Multi-RG Deduplication (G=1000, D=50 -> O(D*V log D)) + Cold File I/O (POSIX_FADV_DONTNEED)
//             + UUID-36B guardrail parity at frozen tau_comp = 2.0.
//
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra -Werror lex_token_e013.cpp -o lex_token_e013
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra -Werror -DLEX_BUILD_SHARED lex_token_e013.cpp -o liblextoken_e013.so

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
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

namespace lex13 {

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

// ============================================================================
// 0. Affine Monoid Homomorphism over Mersenne Prime F_{2^61 - 1}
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
    for (uint32_t i = 0; i < len; ++i)
        h = add_mod61(mul_mod61(h, BASE61), static_cast<uint64_t>(p[i]) + 1ULL);
    return h;
}

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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
        if (c.offs.back() > static_cast<uint64_t>(UINT32_MAX))
            throw std::runtime_error("Raw32Col exceeds 4 GiB");
        N = c.N;
        offs.resize(static_cast<size_t>(N) + 1);
        for (uint32_t i = 0; i <= N; ++i) offs[i] = static_cast<uint32_t>(c.offs[i]);
        data = c.data;
    }
};

// ============================================================================
// 1. Core LexDict, BoundSpec, RangeGate, Encoder Trie & LexTokCol
// ============================================================================
struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 255;
    uint32_t V = 0;
    uint32_t max_len = 1;
    std::vector<std::string> toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint16_t> subtree_end;
    std::vector<uint64_t> tok_h61;
    std::vector<uint64_t> tok_pow61;
    uint16_t byte_rank[256]{};
    uint32_t b_lo[257]{};

    size_t persistent_bytes() const {
        if (V == 0) return 0;
        return arena.size() + arena_offs.size() * 4ULL + tok_len.size() * 1ULL +
               subtree_end.size() * 2ULL + sizeof(byte_rank) + sizeof(b_lo);
    }

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        const uint64_t* powb = get_pow_b61();
        toks = std::move(raw_unique_sorted);
        V = static_cast<uint32_t>(toks.size());
        if (V == 0 || V > 65535) throw std::runtime_error("LexDict V must be in 1..65535");
        tok_len.resize(V);
        arena_offs.resize(static_cast<size_t>(V) + 1, 0);
        subtree_end.resize(V);
        tok_h61.resize(V);
        tok_pow61.resize(V);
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
            tok_h61[i] = raw_hash61(p, tok_len[i]);
            tok_pow61[i] = powb[tok_len[i]];
            if (tok_len[i] == 1) byte_rank[static_cast<uint8_t>(toks[i][0])] = static_cast<uint16_t>(i);
        }
        std::vector<uint32_t> stk;
        stk.reserve(64);
        for (uint32_t i = 0; i < V; ++i) {
            while (!stk.empty()) {
                uint32_t top = stk.back();
                if (toks[i].size() > toks[top].size() &&
                    std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0)
                    break;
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

inline uint64_t hash61_tok_span(const LexDict& d, const uint16_t* toks, uint32_t len) {
    const uint64_t* __restrict__ th = d.tok_h61.data();
    const uint64_t* __restrict__ tp = d.tok_pow61.data();
    uint64_t h = 0;
    for (uint32_t i = 0; i < len; ++i) {
        uint16_t t = toks[i];
        h = add_mod61(mul_mod61(h, tp[t]), th[t]);
    }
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
    bool always_empty = false;
    bool inc_lo = true, inc_hi = true;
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
        int clo = raw_cmp(w, wl, lo, lo_l);
        int chi = raw_cmp(w, wl, hi, hi_l);
        bool strad = pref_lo || pref_hi || (clo == 0 && !inc_lo) || (chi == 0 && inc_hi);
        if (strad) { rg.lut0[t] = 2; continue; }
        bool pass_lo = inc_lo ? (clo >= 0) : (clo > 0);
        bool pass_hi = (chi < 0);
        rg.lut0[t] = (pass_lo && pass_hi) ? 1 : 0;
    }
    return rg;
}

struct TokEncoderTrie {
    struct Node { int32_t tok = -1; int32_t ch[256]; Node() { std::fill(std::begin(ch), std::end(ch), -1); } };
    std::vector<Node> nodes;
    void build(const LexDict& d) {
        nodes.clear();
        nodes.reserve(d.V * 2 + 16);
        nodes.emplace_back();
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
    inline uint32_t decode_row_into(uint32_t row, uint8_t* dst) const {
        if (bypassed) {
            uint32_t l = raw_fallback.len(row);
            if (l) std::memcpy(dst, raw_fallback.ptr(row), l);
            return l;
        }
        uint32_t s = offs[row], e = offs[row + 1], out = 0;
        for (uint32_t k = s; k < e; ++k) {
            uint16_t t = toks[k];
            uint8_t l = dict.tok_len[t];
            std::memcpy(dst + out, dict.ptr(t), l);
            out += l;
        }
        return out;
    }
    inline std::string decode_row_str(uint32_t row) const {
        if (bypassed) return std::string(reinterpret_cast<const char*>(raw_fallback.ptr(row)), raw_fallback.len(row));
        std::string res;
        uint32_t s = offs[row], e = offs[row + 1];
        for (uint32_t k = s; k < e; ++k) {
            uint16_t t = toks[k];
            res.append(reinterpret_cast<const char*>(dict.ptr(t)), dict.tok_len[t]);
        }
        return res;
    }
};

struct FlatPairTable {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals;
    std::vector<uint32_t> dirty;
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
        auto old_k = std::move(keys); auto old_v = std::move(vals); auto old_d = std::move(dirty);
        init_pow2(new_cap);
        for (uint32_t i : old_d) {
            uint64_t k = old_k[i]; uint32_t v = old_v[i];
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

// Tok65K subsampled greedy pair trainer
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
                uint64_t raw_key = counts.keys[idx] - 1ULL;
                uint32_t a = static_cast<uint32_t>(raw_key >> 32), b = static_cast<uint32_t>(raw_key & 0xFFFFFFFFULL);
                if (vocab[a].size() + vocab[b].size() <= 64) top.emplace_back(cnt, raw_key);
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

// Faithful Single-Pass OnPair-16b Trainer (Gargiulo & Venturini 2025 / Schmidt et al. PVLDB 2026)
// Builds up to 65,535 overlapping dictionary entries in a single streaming longest-prefix pass,
// merging adjacent matched tokens (prev, cur) whenever |prev| + |cur| <= max_tok_len (16B default).
std::vector<std::string> train_onpair16_vocab(const Corpus& c, uint32_t max_vocab_in = 65535,
                                              uint32_t max_tok_len = 16, uint32_t sample_cap = 200000U) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    struct ONode { int32_t tok = -1; int32_t ch[256]; ONode() { std::fill(std::begin(ch), std::end(ch), -1); } };
    std::vector<ONode> trie(1);
    trie.reserve(max_vocab * 3);
    std::vector<std::string> vocab; vocab.reserve(max_vocab);
    std::unordered_set<std::string> seen; seen.reserve(max_vocab * 2U);

    auto insert_tok = [&](std::string s) -> int32_t {
        if (!seen.insert(s).second) return -1;
        int32_t tid = static_cast<int32_t>(vocab.size());
        int32_t cur = 0;
        for (uint8_t b : s) {
            int32_t nxt = trie[cur].ch[b];
            if (nxt < 0) { nxt = static_cast<int32_t>(trie.size()); trie[cur].ch[b] = nxt; trie.emplace_back(); }
            cur = nxt;
        }
        trie[cur].tok = tid;
        vocab.push_back(std::move(s));
        return tid;
    };
    for (int b = 0; b < 256; ++b) insert_tok(std::string(1, static_cast<char>(b)));
    if (c.N == 0 || vocab.size() >= max_vocab) return vocab;

    uint32_t samp_n = std::min<uint32_t>(c.N, sample_cap);
    // OnPair thresholded streaming pass: require frequency >= 2 before admitting pairs so rare noise does not fill slots prematurely
    FlatPairTable pair_seen;
    pair_seen.init_pow2(1U << 19);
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
                    uint64_t pk = (static_cast<uint64_t>(static_cast<uint32_t>(prev_t)) << 32) |
                                  static_cast<uint32_t>(best_t);
                    pair_seen.add(pk, 1U);
                    if (pair_seen.find(pk) == 2U) {
                        insert_tok(vocab[prev_t] + vocab[best_t]);
                    }
                }
            }
            prev_t = best_t;
            i += best_l;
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

LexTokCol build_col_from_vocab(const Corpus& c, std::vector<std::string> vocab, int n_threads, double guardrail_thresh,
                               double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    auto t0 = Clock::now();
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    LexTokCol col;
    col.N = c.N;
    col.raw_bytes = c.offs[c.N];
    col.dict.finalize_sorted(std::move(vocab));
    auto t1 = Clock::now();
    encode_corpus_into_col(c, col, n_threads);
    auto t2 = Clock::now();
    if (out_renum_ms) *out_renum_ms = ms_since(t0, t1);
    if (out_enc_ms) *out_enc_ms = ms_since(t1, t2);
    double raw_total_bytes = c.size32_mb() * 1024.0 * 1024.0;
    double comp_bytes = col.compressed_mb() * 1024.0 * 1024.0;
    col.raw_comp_ratio = raw_total_bytes / std::max(1.0, comp_bytes);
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
                           uint32_t sample_cap = 50000U, double* out_train_ms = nullptr,
                           double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab_fast(c, max_vocab, sample_cap);
    auto t1 = Clock::now();
    if (out_train_ms) *out_train_ms = ms_since(t0, t1);
    return build_col_from_vocab(c, std::move(vocab), n_threads, guardrail_thresh, out_renum_ms, out_enc_ms);
}

LexTokCol build_onpair16_col(const Corpus& c, uint32_t max_vocab, int n_threads, double guardrail_thresh = 0.0,
                             uint32_t max_tok_len = 16, double* out_train_ms = nullptr,
                             double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_onpair16_vocab(c, max_vocab, max_tok_len);
    auto t1 = Clock::now();
    if (out_train_ms) *out_train_ms = ms_since(t0, t1);
    return build_col_from_vocab(c, std::move(vocab), n_threads, guardrail_thresh, out_renum_ms, out_enc_ms);
}

// ============================================================================
// 2. Intra-Dict & Cross-Dict Comparison + Parallel Sort + Range Scan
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

inline int cmp_any_rows(const LexTokCol& col, uint32_t a, uint32_t b) {
    if (col.bypassed)
        return raw_cmp(col.raw_fallback.ptr(a), col.raw_fallback.len(a),
                       col.raw_fallback.ptr(b), col.raw_fallback.len(b));
    return lex_dict_cmp_tok_streams(col.dict, col.toks.data() + col.offs[a], col.offs[a + 1] - col.offs[a],
                                    col.toks.data() + col.offs[b], col.offs[b + 1] - col.offs[b]);
}

inline int cmp_tok_bound(const LexTokCol& col, uint32_t idx, uint32_t end_idx, const BoundSpec& bs) {
    const LexDict& d = col.dict;
    const uint16_t* toks = col.toks.data();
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
        if (t >= st.gt_pref) return 1;
        return 1;
    }
    if (pos == plen) return (idx == end_idx) ? 0 : 1;
    return -1;
}

inline int cmp_raw_vs_lex_stream(const uint8_t* raw_p, uint32_t raw_l,
                                 const LexDict& B, const uint16_t* b, uint32_t lb) {
    uint32_t rp = 0, ib = 0;
    while (rp < raw_l && ib < lb) {
        uint16_t tb = b[ib]; uint32_t bl = B.tok_len[tb], rrem = raw_l - rp;
        uint32_t m = rrem < bl ? rrem : bl;
        int c = std::memcmp(raw_p + rp, B.ptr(tb), m);
        if (c != 0) return c < 0 ? -1 : 1;
        if (rrem < bl) return -1;
        rp += bl; ++ib;
    }
    if (rp == raw_l && ib == lb) return 0;
    return (rp == raw_l) ? -1 : 1;
}

inline uint8_t straddle_pass(const LexTokCol& col, uint32_t st, uint32_t en, const RangeGate& rg) {
    int lc = cmp_tok_bound(col, st, en, rg.lo_bs);
    if (!(rg.inc_lo ? (lc >= 0) : (lc > 0))) return 0;
    int uc = cmp_tok_bound(col, st, en, rg.hi_bs);
    return (rg.inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0;
}

inline uint64_t lex_parallel_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                         const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    if (col.bypassed) {
        auto w = [&](uint32_t s, uint32_t e) {
            uint64_t c = 0;
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
                }
            }
            return c;
        };
        if (nt == 1 || col.N < 8192) return w(0, col.N);
        std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back([&, t, s, e]() { loc[t] = w(s, e); });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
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
            if (UNLIKELY(c == 2)) c = straddle_pass(col, st, en, rg);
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
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

// Fast RegisterHead Parallel Sort on LexTokCol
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
    if (gt - lt > 1) {
        std::sort(a + lt, a + gt, [](const TokSortEntry& x, const TokSortEntry& y) { return x.row_id < y.row_id; });
    }
    if (lt > 1) tok_qsort_rec(d, toks, a, lt, d_base, lcp_lt == UINT32_MAX ? d_cur : lcp_lt);
    if (n - gt > 1) tok_qsort_rec(d, toks, a + gt, n - gt, d_base, lcp_gt == UINT32_MAX ? d_cur : lcp_gt);
}

std::vector<uint32_t> lex_parallel_sort(const LexTokCol& col, int n_threads) {
    uint32_t N = col.N;
    if (N == 0) return {};
    int nt = std::max(1, n_threads);
    std::vector<TokSortEntry> ent(N);
    auto init_s = [&](uint32_t s, uint32_t e) {
        const uint32_t* offs = col.offs.data();
        const uint16_t* toks = col.toks.data();
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = offs[i], ln = offs[i + 1] - st;
            ent[i] = {pack_head(toks, st, ln, 0), st, i, ln};
        }
    };
    if (nt == 1 || N < 16384) {
        init_s(0, N);
        tok_qsort_rec(col.dict, col.toks.data(), ent.data(), N, 0, 0);
        std::vector<uint32_t> res(N);
        for (uint32_t i = 0; i < N; ++i) res[i] = ent[i].row_id;
        return res;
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
                size_t sz = boff[b + 1] - boff[b];
                if (sz == 0) return;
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

// Fast Raw32 Parallel Sort (DuckDB 12B key) + Decode-First Sort for any LexTokCol (e.g., unordered OnPair / LLM Tok65K)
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
        init_k(0, N);
        std::sort(keys.begin(), keys.end(), cmp_dk);
        std::vector<uint32_t> res(N); for (uint32_t i = 0; i < N; ++i) res[i] = keys[i].row_id;
        return res;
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

Raw32Col materialize_lex_col_to_raw32(const LexTokCol& col, int n_threads) {
    if (col.bypassed) return col.raw_fallback;
    Raw32Col dec;
    dec.N = col.N;
    dec.offs.resize(static_cast<size_t>(col.N) + 1, 0);
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint8_t>> ldata(nt);
    std::vector<std::vector<uint32_t>> loffs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s;
            loffs[t].resize(rn + 1);
            ldata[t].reserve(static_cast<size_t>(col.offs[e] - col.offs[s]) * 4ULL + 256ULL);
            const uint8_t* tlen = col.dict.tok_len.data();
            for (uint32_t r = 0; r < rn; ++r) {
                loffs[t][r] = static_cast<uint32_t>(ldata[t].size());
                uint32_t ts0 = col.offs[s + r], te0 = col.offs[s + r + 1];
                for (uint32_t k = ts0; k < te0; ++k) {
                    uint16_t tok = col.toks[k];
                    const uint8_t* p = col.dict.ptr(tok);
                    ldata[t].insert(ldata[t].end(), p, p + tlen[tok]);
                }
            }
            loffs[t][rn] = static_cast<uint32_t>(ldata[t].size());
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> boff(nt + 1, 0);
    for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + ldata[t].size();
    dec.data.resize(boff[nt]);
    ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t bo = static_cast<uint32_t>(boff[t]);
            for (uint32_t r = 0; r < e - s; ++r) dec.offs[s + r] = bo + loffs[t][r];
            if (!ldata[t].empty()) std::memcpy(dec.data.data() + bo, ldata[t].data(), ldata[t].size());
        });
    }
    for (auto& th : ts) th.join();
    dec.offs[col.N] = static_cast<uint32_t>(boff[nt]);
    return dec;
}

uint64_t decode_first_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    auto eval_s = [&](uint32_t s, uint32_t e) {
        std::vector<uint8_t> buf(65536);
        uint64_t cnt = 0;
        const uint8_t* tlen = col.dict.tok_len.data();
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = col.offs[i], en = col.offs[i + 1], dl = 0;
            for (uint32_t k = st; k < en; ++k) {
                uint16_t t = col.toks[k]; uint8_t l = tlen[t];
                if (UNLIKELY(dl + l > buf.size())) buf.resize((dl + l) * 2);
                std::memcpy(buf.data() + dl, col.dict.ptr(t), l);
                dl += l;
            }
            int lc = raw_cmp(buf.data(), dl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(buf.data(), dl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++cnt;
            }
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
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

// ============================================================================
// 3. CrossDictBridge & Physical FSST-255 (with L1-Resident Homomorphic Hash!)
// ============================================================================
struct CrossDictBridge {
    std::vector<uint16_t> exact_in_B;
    std::vector<uint32_t> lb_in_B, gt_pref_in_B;
    std::vector<uint32_t> lb_in_A, gt_pref_in_A;
    double size_mb() const {
        return (exact_in_B.size() * 2.0 +
                (lb_in_B.size() + gt_pref_in_B.size() + lb_in_A.size() + gt_pref_in_A.size()) * 4.0) /
               (1024.0 * 1024.0);
    }
};

CrossDictBridge build_cross_dict_bridge(const LexDict& A, const LexDict& B) {
    CrossDictBridge br;
    br.exact_in_B.assign(A.V, static_cast<uint16_t>(0xFFFF));
    br.lb_in_B.resize(A.V); br.gt_pref_in_B.resize(A.V);
    br.lb_in_A.resize(B.V); br.gt_pref_in_A.resize(B.V);
    uint32_t ia = 0, ib = 0;
    while (ia < A.V && ib < B.V) {
        if (A.toks[ia] < B.toks[ib]) { br.lb_in_B[ia] = ib; ++ia; }
        else if (B.toks[ib] < A.toks[ia]) { br.lb_in_A[ib] = ia; ++ib; }
        else { br.lb_in_B[ia] = ib; br.exact_in_B[ia] = static_cast<uint16_t>(ib); br.lb_in_A[ib] = ia; ++ia; ++ib; }
    }
    while (ia < A.V) br.lb_in_B[ia++] = B.V;
    while (ib < B.V) br.lb_in_A[ib++] = A.V;
    auto sv_lt = [](const std::string& x, std::string_view y) { return std::string_view(x) < y; };
    for (uint32_t i = 0; i < A.V; ++i) {
        uint32_t alen = static_cast<uint32_t>(A.toks[i].size());
        uint32_t sj = br.lb_in_B[i] + (br.exact_in_B[i] != 0xFFFF ? 1U : 0U);
        if (sj >= B.V || B.toks[sj].size() <= alen || std::memcmp(B.toks[sj].data(), A.toks[i].data(), alen) != 0)
            br.gt_pref_in_B[i] = sj;
        else {
            auto [hu, u] = next_prefix_str(A.toks[i]);
            uint32_t hl = B.b_lo[static_cast<uint8_t>(A.toks[i][0]) + 1];
            br.gt_pref_in_B[i] = !hu ? hl : static_cast<uint32_t>(
                std::lower_bound(B.toks.begin() + sj + 1, B.toks.begin() + hl, std::string_view(u), sv_lt) - B.toks.begin());
        }
    }
    for (uint32_t j = 0; j < B.V; ++j) {
        uint32_t blen = static_cast<uint32_t>(B.toks[j].size());
        uint32_t si = br.lb_in_A[j];
        if (si < A.V && A.toks[si] == B.toks[j]) ++si;
        if (si >= A.V || A.toks[si].size() <= blen || std::memcmp(A.toks[si].data(), B.toks[j].data(), blen) != 0)
            br.gt_pref_in_A[j] = si;
        else {
            auto [hu, u] = next_prefix_str(B.toks[j]);
            uint32_t hl = A.b_lo[static_cast<uint8_t>(B.toks[j][0]) + 1];
            br.gt_pref_in_A[j] = !hu ? hl : static_cast<uint32_t>(
                std::lower_bound(A.toks.begin() + si + 1, A.toks.begin() + hl, std::string_view(u), sv_lt) - A.toks.begin());
        }
    }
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

struct FsstPhysCol {
    LexDict dict;
    uint16_t sym_to_lex[255]{};
    uint16_t esc_to_lex[256]{};
    uint64_t sym_word[255]{};
    uint8_t sym_len_fast[255]{};
    uint64_t sym_h61[255]{};
    uint64_t sym_pow61[255]{};
    uint32_t N = 0;
    uint32_t max_raw_len = 16;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> buf;

    double active_mb() const {
        double meta = static_cast<double>(dict.persistent_bytes()) + sizeof(sym_to_lex) + sizeof(esc_to_lex);
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(buf.size()) + meta) / (1024.0 * 1024.0);
    }
    inline uint32_t decode_row_fast(uint32_t row, uint8_t* dst) const {
        const uint8_t* p = buf.data() + offs[row];
        const uint8_t* end = buf.data() + offs[row + 1];
        uint32_t out = 0;
        while (p < end) {
            uint8_t c = *p++;
            if (LIKELY(c != 0xFF)) { std::memcpy(dst + out, &sym_word[c], 8); out += sym_len_fast[c]; }
            else dst[out++] = *p++;
        }
        return out;
    }
    inline uint64_t hash61_row(uint32_t row) const {
        const uint8_t* p = buf.data() + offs[row];
        const uint8_t* end = buf.data() + offs[row + 1];
        uint64_t h = 0;
        while (p < end) {
            uint8_t c = *p++;
            if (LIKELY(c != 0xFF)) h = add_mod61(mul_mod61(h, sym_pow61[c]), sym_h61[c]);
            else h = add_mod61(mul_mod61(h, BASE61), static_cast<uint64_t>(*p++) + 1ULL);
        }
        return h;
    }
};

FsstPhysCol build_fsst_phys_col(const Corpus& c, int n_threads) {
    const uint64_t* powb = get_pow_b61();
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
        if (tmp_d.tok_len[ord[i]] <= 8 || i < 255)
            phys_syms.push_back(tmp_d.toks[ord[i]].substr(0, std::min<size_t>(8, tmp_d.toks[ord[i]].size())));
    std::sort(phys_syms.begin(), phys_syms.end());
    phys_syms.erase(std::unique(phys_syms.begin(), phys_syms.end()), phys_syms.end());
    uint32_t n_phys = std::min<uint32_t>(255, static_cast<uint32_t>(phys_syms.size()));
    phys_syms.resize(n_phys);
    std::vector<std::string> all_dict = phys_syms;
    for (int b = 0; b < 256; ++b) all_dict.emplace_back(1, static_cast<char>(b));
    std::sort(all_dict.begin(), all_dict.end());
    all_dict.erase(std::unique(all_dict.begin(), all_dict.end()), all_dict.end());

    FsstPhysCol fc; fc.N = c.N; fc.dict.finalize_sorted(std::move(all_dict));
    for (uint32_t i = 0; i < c.N; ++i) if (c.len(i) > fc.max_raw_len) fc.max_raw_len = c.len(i);
    std::fill(std::begin(fc.sym_to_lex), std::end(fc.sym_to_lex), static_cast<uint16_t>(0xFFFF));
    for (uint32_t i = 0; i < n_phys; ++i) {
        fc.sym_to_lex[i] = static_cast<uint16_t>(std::lower_bound(fc.dict.toks.begin(), fc.dict.toks.end(), phys_syms[i]) - fc.dict.toks.begin());
        fc.sym_len_fast[i] = static_cast<uint8_t>(phys_syms[i].size());
        std::memcpy(&fc.sym_word[i], phys_syms[i].data(), fc.sym_len_fast[i]);
        fc.sym_h61[i] = raw_hash61(reinterpret_cast<const uint8_t*>(phys_syms[i].data()), fc.sym_len_fast[i]);
        fc.sym_pow61[i] = powb[fc.sym_len_fast[i]];
    }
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

// Zero-decompression exact stream equality: FsstPhysCol row vs LexTokCol row via CrossDictBridge(fc.dict, B)
inline bool fsst_vs_tok_equal_bridge(const FsstPhysCol& fc, uint32_t frow,
                                     const LexTokCol& colB, uint32_t brow, const CrossDictBridge& br) {
    const LexDict& A = fc.dict;
    const LexDict& B = colB.dict;
    uint32_t fp = fc.offs[frow], fe = fc.offs[frow + 1];
    const uint16_t* b = colB.toks.data() + colB.offs[brow];
    uint32_t lb = colB.offs[brow + 1] - colB.offs[brow];
    auto next_a = [&](uint16_t& out) -> bool {
        if (fp >= fe) return false;
        uint8_t c = fc.buf[fp++];
        out = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[fp++]];
        return true;
    };
    uint32_t ib = 0, oa = 0, ob = 0;
    uint16_t cur_a = 0;
    bool has_a = next_a(cur_a);
    while (true) {
        if (oa == 0 && ob == 0) {
            if (!has_a && ib == lb) return true;
            if (!has_a || ib == lb) return false;
            uint16_t ta = cur_a, tb = b[ib];
            if (br.exact_in_B[ta] == tb) { has_a = next_a(cur_a); ++ib; continue; }
            if (tb >= br.lb_in_B[ta]) {
                if (tb >= br.gt_pref_in_B[ta]) return false;
                ob = A.tok_len[ta]; has_a = next_a(cur_a);
                if (!has_a) return false;
            } else {
                if (ta >= br.gt_pref_in_A[tb]) return false;
                oa = B.tok_len[tb]; ++ib;
                if (ib == lb) return false;
            }
            continue;
        }
        if (!has_a || ib == lb) return false;
        uint16_t xa = cur_a, yb = b[ib];
        uint32_t rla = A.tok_len[xa] - oa, rlb = B.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        if (std::memcmp(A.ptr(xa) + oa, B.ptr(yb) + ob, m) != 0) return false;
        oa += m; ob += m;
        if (oa == A.tok_len[xa]) { has_a = next_a(cur_a); oa = 0; }
        if (ob == B.tok_len[yb]) { ++ib; ob = 0; }
    }
}

// ============================================================================
// MODULE A: Homomorphic Cross-Dictionary & Heterogeneous-Codec Hash Join
//   Unified 64-partition lock-free radix build (8B L3-resident slots + CSR chains)
//   + direct parallel probe (ZERO sorting, ZERO global dict, ZERO decompression!)
// ============================================================================
struct EquiJoinStats {
    uint64_t pairs = 0;
    uint64_t checksum = 0;  // sum((fact_rid + 1) * 1315423911ULL + dim_rid)
    double bridge_ms = 0;
    double build_ht_ms = 0;
    double probe_ms = 0;
    double total_ms = 0;
    uint64_t hash_hits = 0;
    uint64_t false_hash_collisions = 0;
};

struct PartitionedHashIndex {
    static constexpr uint32_t P = 64;
    struct Slot { uint32_t tag32; uint32_t head_plus1; };
    std::array<std::vector<Slot>, P> tables;
    std::array<uint32_t, P> masks{};
    std::vector<uint32_t> next_plus1;  // chained build rows sharing exact same slot

    template <typename HashFn>
    void build(uint32_t M, HashFn&& hash_row, int n_threads) {
        int nt = std::max(1, n_threads);
        struct BItem { uint64_t h; uint32_t rid; };
        std::vector<std::vector<std::vector<BItem>>> scatter(nt, std::vector<std::vector<BItem>>(P));
        auto scatter_w = [&](int t, uint32_t s, uint32_t e) {
            for (uint32_t p = 0; p < P; ++p) scatter[t][p].reserve((e - s) / P + 16);
            for (uint32_t j = s; j < e; ++j) {
                uint64_t h = mix64(hash_row(j));
                scatter[t][h & (P - 1)].push_back({h, j});
            }
        };
        if (nt == 1 || M < 4096) scatter_w(0, 0, M);
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * M) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * M) / nt);
                ts.emplace_back(scatter_w, t, s, e);
            }
            for (auto& th : ts) th.join();
        }
        next_plus1.assign(M, 0U);
        std::atomic<uint32_t> next_p{0};
        auto build_p = [&]() {
            while (true) {
                uint32_t p = next_p.fetch_add(1, std::memory_order_relaxed);
                if (p >= P) break;
                size_t tot = 0; for (int t = 0; t < nt; ++t) tot += scatter[t][p].size();
                uint32_t cap = 16;
                while (cap < tot * 2 + 8) cap <<= 1;
                tables[p].assign(cap, {0U, 0U});
                uint32_t mask = cap - 1U;
                masks[p] = mask;
                Slot* __restrict__ tab = tables[p].data();
                for (int t = 0; t < nt; ++t) {
                    for (const BItem& it : scatter[t][p]) {
                        uint32_t tag = static_cast<uint32_t>(it.h >> 32);
                        uint32_t idx = static_cast<uint32_t>(it.h >> 6) & mask;
                        while (true) {
                            if (tab[idx].head_plus1 == 0U) {
                                tab[idx] = {tag, it.rid + 1U};
                                break;
                            }
                            if (tab[idx].tag32 == tag) {
                                next_plus1[it.rid] = tab[idx].head_plus1;
                                tab[idx].head_plus1 = it.rid + 1U;
                                break;
                            }
                            idx = (idx + 1U) & mask;
                        }
                    }
                }
            }
        };
        if (nt == 1) build_p();
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) ts.emplace_back(build_p);
            for (auto& th : ts) th.join();
        }
    }

    template <typename ProbeHashFn, typename EqualFn, typename FilterFn>
    void probe(uint32_t N, ProbeHashFn&& probe_hash, EqualFn&& equal_fn, FilterFn&& filter_fn,
               int n_threads, EquiJoinStats& st) const {
        int nt = std::max(1, n_threads);
        struct TRes { uint64_t pairs = 0, chk = 0, hits = 0, false_col = 0; };
        std::vector<TRes> tres(nt);
        const uint32_t* __restrict__ nxt = next_plus1.data();
        auto probe_w = [&](int t, uint32_t s, uint32_t e) {
            TRes loc;
            for (uint32_t i = s; i < e; ++i) {
                if (!filter_fn(i)) continue;
                uint64_t h = mix64(probe_hash(i));
                uint32_t p = static_cast<uint32_t>(h & (P - 1));
                uint32_t tag = static_cast<uint32_t>(h >> 32);
                uint32_t mask = masks[p];
                const Slot* __restrict__ tab = tables[p].data();
                uint32_t idx = static_cast<uint32_t>(h >> 6) & mask;
                while (true) {
                    uint32_t hp1 = tab[idx].head_plus1;
                    if (hp1 == 0U) break;
                    if (tab[idx].tag32 == tag) {
                        uint32_t cur = hp1;
                        while (cur != 0U) {
                            uint32_t j = cur - 1U;
                            ++loc.hits;
                            if (LIKELY(equal_fn(i, j))) {
                                ++loc.pairs;
                                loc.chk += (static_cast<uint64_t>(i) + 1ULL) * 1315423911ULL + j;
                            } else {
                                ++loc.false_col;
                            }
                            cur = nxt[j];
                        }
                        break;
                    }
                    idx = (idx + 1U) & mask;
                }
            }
            tres[t] = loc;
        };
        if (nt == 1 || N < 4096) probe_w(0, 0, N);
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
                ts.emplace_back(probe_w, t, s, e);
            }
            for (auto& th : ts) th.join();
        }
        for (const auto& r : tres) {
            st.pairs += r.pairs; st.checksum += r.chk;
            st.hash_hits += r.hits; st.false_hash_collisions += r.false_col;
        }
    }
};

// Fast O(V_A + V_B) exact-match map for HomoHashJoin verification (skips gt_pref binary searches -> < 1 ms!)
inline std::vector<uint16_t> build_fast_eq_map(const LexDict& A, const LexDict& B) {
    std::vector<uint16_t> eq(A.V, static_cast<uint16_t>(0xFFFF));
    uint32_t ia = 0, ib = 0;
    while (ia < A.V && ib < B.V) {
        if (A.toks[ia] < B.toks[ib]) ++ia;
        else if (B.toks[ib] < A.toks[ia]) ++ib;
        else { eq[ia] = static_cast<uint16_t>(ib); ++ia; ++ib; }
    }
    return eq;
}

inline bool cross_dict_eq_streams_fast(const LexDict& A, const LexDict& B, const uint16_t* __restrict__ eq_in_B,
                                       const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) {
    uint32_t ia = 0, ib = 0, oa = 0, ob = 0;
    while (true) {
        if (oa == 0 && ob == 0) {
            while (ia < la && ib < lb && eq_in_B[a[ia]] == b[ib]) { ++ia; ++ib; }
            if (ia == la && ib == lb) return true;
            if (ia == la || ib == lb) return false;
        }
        if (ia == la && ib == lb) return true;
        if (ia == la || ib == lb) return false;
        uint16_t xa = a[ia], yb = b[ib];
        uint32_t rla = A.tok_len[xa] - oa, rlb = B.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        if (std::memcmp(A.ptr(xa) + oa, B.ptr(yb) + ob, m) != 0) return false;
        oa += m; ob += m;
        if (oa == A.tok_len[xa]) { ++ia; oa = 0; }
        if (ob == B.tok_len[yb]) { ++ib; ob = 0; }
    }
}

inline bool fsst_vs_tok_eq_fast(const FsstPhysCol& fc, uint32_t frow,
                                const LexTokCol& colB, uint32_t brow, const uint16_t* __restrict__ eq_in_B) {
    const LexDict& A = fc.dict;
    const LexDict& B = colB.dict;
    uint32_t fp = fc.offs[frow], fe = fc.offs[frow + 1];
    const uint16_t* b = colB.toks.data() + colB.offs[brow];
    uint32_t lb = colB.offs[brow + 1] - colB.offs[brow];
    auto next_a = [&](uint16_t& out) -> bool {
        if (fp >= fe) return false;
        uint8_t c = fc.buf[fp++];
        out = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[fp++]];
        return true;
    };
    uint32_t ib = 0, oa = 0, ob = 0;
    uint16_t cur_a = 0;
    bool has_a = next_a(cur_a);
    while (true) {
        if (oa == 0 && ob == 0) {
            while (has_a && ib < lb && eq_in_B[cur_a] == b[ib]) { has_a = next_a(cur_a); ++ib; }
            if (!has_a && ib == lb) return true;
            if (!has_a || ib == lb) return false;
        }
        if (!has_a && ib == lb) return true;
        if (!has_a || ib == lb) return false;
        uint16_t xa = cur_a, yb = b[ib];
        uint32_t rla = A.tok_len[xa] - oa, rlb = B.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        if (std::memcmp(A.ptr(xa) + oa, B.ptr(yb) + ob, m) != 0) return false;
        oa += m; ob += m;
        if (oa == A.tok_len[xa]) { has_a = next_a(cur_a); oa = 0; }
        if (ob == B.tok_len[yb]) { ++ib; ob = 0; }
    }
}

// 1. LexToken HomoHashJoin (D_F != D_D, optional range predicate on Fact via LUT0!)
EquiJoinStats lex_homo_hash_join(const LexTokCol& fact, const LexTokCol& dim,
                                 const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    EquiJoinStats st;
    auto t0 = Clock::now();
    std::vector<uint16_t> eq_map = build_fast_eq_map(fact.dict, dim.dict);
    bool has_range = (lo != nullptr && hi != nullptr);
    RangeGate rg;
    if (has_range) {
        rg = compile_range_gate(fact.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
        if (rg.always_empty) { st.bridge_ms = st.total_ms = ms_since(t0, Clock::now()); return st; }
    }
    auto t1 = Clock::now();
    st.bridge_ms = ms_since(t0, t1);

    PartitionedHashIndex ht;
    ht.build(dim.N, [&](uint32_t j) {
        return hash61_tok_span(dim.dict, dim.toks.data() + dim.offs[j], dim.offs[j + 1] - dim.offs[j]);
    }, n_threads);
    auto t2 = Clock::now();
    st.build_ht_ms = ms_since(t1, t2);

    const uint8_t* lut = has_range ? rg.lut0.data() : nullptr;
    const uint8_t emp = has_range ? rg.empty_pass : 1;
    const uint16_t* eq_ptr = eq_map.data();
    ht.probe(fact.N,
        [&](uint32_t i) {
            return hash61_tok_span(fact.dict, fact.toks.data() + fact.offs[i], fact.offs[i + 1] - fact.offs[i]);
        },
        [&](uint32_t i, uint32_t j) {
            return cross_dict_eq_streams_fast(fact.dict, dim.dict, eq_ptr,
                fact.toks.data() + fact.offs[i], fact.offs[i + 1] - fact.offs[i],
                dim.toks.data() + dim.offs[j], dim.offs[j + 1] - dim.offs[j]);
        },
        [&](uint32_t i) {
            if (!has_range) return true;
            uint32_t s = fact.offs[i], e = fact.offs[i + 1];
            uint8_t c = (s < e) ? lut[fact.toks[s]] : emp;
            if (UNLIKELY(c == 2)) c = straddle_pass(fact, s, e, rg);
            return c != 0;
        }, n_threads, st);
    auto t3 = Clock::now();
    st.probe_ms = ms_since(t2, t3);
    st.total_ms = ms_since(t0, t3);
    return st;
}

// 2. Heterogeneous FSST-255 x Tok65K HomoHashJoin (ZERO decompression, ZERO sorting!)
EquiJoinStats fsst_tok_homo_hash_join(const FsstPhysCol& fact_fsst, const LexTokCol& dim_tok, int n_threads) {
    EquiJoinStats st;
    auto t0 = Clock::now();
    std::vector<uint16_t> eq_map = build_fast_eq_map(fact_fsst.dict, dim_tok.dict);
    auto t1 = Clock::now();
    st.bridge_ms = ms_since(t0, t1);

    PartitionedHashIndex ht;
    ht.build(dim_tok.N, [&](uint32_t j) {
        return hash61_tok_span(dim_tok.dict, dim_tok.toks.data() + dim_tok.offs[j], dim_tok.offs[j + 1] - dim_tok.offs[j]);
    }, n_threads);
    auto t2 = Clock::now();
    st.build_ht_ms = ms_since(t1, t2);

    const uint16_t* eq_ptr = eq_map.data();
    ht.probe(fact_fsst.N,
        [&](uint32_t i) { return fact_fsst.hash61_row(i); },
        [&](uint32_t i, uint32_t j) { return fsst_vs_tok_eq_fast(fact_fsst, i, dim_tok, j, eq_ptr); },
        [](uint32_t) { return true; }, n_threads, st);
    auto t3 = Clock::now();
    st.probe_ms = ms_since(t2, t3);
    st.total_ms = ms_since(t0, t3);
    return st;
}

// 3. Same-Engine Cpp-Raw HashJoin (exact same 64-partition scaffold for 100% fair attribution!)
EquiJoinStats raw_hash_join(const Raw32Col& fact, const Raw32Col& dim,
                            const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                            const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    EquiJoinStats st;
    bool has_range = (lo != nullptr && hi != nullptr);
    auto t0 = Clock::now();
    PartitionedHashIndex ht;
    ht.build(dim.N, [&](uint32_t j) { return raw_hash61(dim.ptr(j), dim.len(j)); }, n_threads);
    auto t1 = Clock::now();
    st.build_ht_ms = ms_since(t0, t1);

    ht.probe(fact.N,
        [&](uint32_t i) { return raw_hash61(fact.ptr(i), fact.len(i)); },
        [&](uint32_t i, uint32_t j) {
            uint32_t la = fact.len(i), lb = dim.len(j);
            return la == lb && (la == 0 || std::memcmp(fact.ptr(i), dim.ptr(j), la) == 0);
        },
        [&](uint32_t i) {
            if (!has_range) return true;
            int lc = raw_cmp(fact.ptr(i), fact.len(i), lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) return false;
            int uc = raw_cmp(fact.ptr(i), fact.len(i), hi, hi_l);
            return inc_hi ? (uc <= 0) : (uc < 0);
        }, n_threads, st);
    auto t2 = Clock::now();
    st.probe_ms = ms_since(t1, t2);
    st.total_ms = ms_since(t0, t2);
    return st;
}

// 4. Same-Engine Cpp-FSST-FastDec HashJoin (decodes FSST-255 fact rows on the fly vs raw/tok dim)
EquiJoinStats fsst_fastdec_hash_join(const FsstPhysCol& fact_fsst, const Raw32Col& dim_raw, int n_threads) {
    EquiJoinStats st;
    auto t0 = Clock::now();
    PartitionedHashIndex ht;
    ht.build(dim_raw.N, [&](uint32_t j) { return raw_hash61(dim_raw.ptr(j), dim_raw.len(j)); }, n_threads);
    auto t1 = Clock::now();
    st.build_ht_ms = ms_since(t0, t1);

    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, chk = 0; };
    std::vector<TRes> tres(nt);
    const uint32_t* __restrict__ nxt = ht.next_plus1.data();
    auto probe_w = [&](int t, uint32_t s, uint32_t e) {
        TRes loc;
        std::vector<uint8_t> scratch(fact_fsst.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fact_fsst.decode_row_fast(i, scratch.data());
            uint64_t h = mix64(raw_hash61(scratch.data(), dl));
            uint32_t p = static_cast<uint32_t>(h & (PartitionedHashIndex::P - 1));
            uint32_t tag = static_cast<uint32_t>(h >> 32);
            uint32_t mask = ht.masks[p];
            const auto* tab = ht.tables[p].data();
            uint32_t idx = static_cast<uint32_t>(h >> 6) & mask;
            while (true) {
                uint32_t hp1 = tab[idx].head_plus1;
                if (hp1 == 0U) break;
                if (tab[idx].tag32 == tag) {
                    uint32_t cur = hp1;
                    while (cur != 0U) {
                        uint32_t j = cur - 1U;
                        if (dim_raw.len(j) == dl && (dl == 0 || std::memcmp(scratch.data(), dim_raw.ptr(j), dl) == 0)) {
                            ++loc.pairs;
                            loc.chk += (static_cast<uint64_t>(i) + 1ULL) * 1315423911ULL + j;
                        }
                        cur = nxt[j];
                    }
                    break;
                }
                idx = (idx + 1U) & mask;
            }
        }
        tres[t] = loc;
    };
    if (nt == 1 || fact_fsst.N < 4096) probe_w(0, 0, fact_fsst.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact_fsst.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact_fsst.N) / nt);
            ts.emplace_back(probe_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    auto t2 = Clock::now();
    st.probe_ms = ms_since(t1, t2);
    st.total_ms = ms_since(t0, t2);
    for (const auto& r : tres) { st.pairs += r.pairs; st.checksum += r.chk; }
    return st;
}


// ============================================================================
// e013 FAIRNESS CLOSURE MODULE:
//   1. Canonical 8B/48B-stride wyhash64 for Cpp-Raw & Cpp-FSST-FastDec HashJoin/GroupBy
//   2. Per-run randomized base B in [2^20, 2^61-2] for HomoHashJoin (included in bridge_ms)
//   3. True 16-thread Q5_LateMat across Cpp-Raw, Cpp-FSST-FastDec, Cpp-DICT, and LexToken
//   4. Pure-query 16-thread GroupByStr (zero verification checksum inside timed loop)
// ============================================================================

inline uint64_t wy_mix(uint64_t a, uint64_t b) {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
}
inline uint64_t wy_r8(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint64_t wy_r4(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

inline uint64_t wyhash64(const uint8_t* p, uint32_t len, uint64_t seed = 0x2d358dccaa6c78a5ULL) {
    static constexpr uint64_t s0 = 0xa0761d6478bd642fULL;
    static constexpr uint64_t s1 = 0xe7037ed1a0b428dbULL;
    static constexpr uint64_t s2 = 0x8ebc6af09c88c6e3ULL;
    static constexpr uint64_t s3 = 0x589965cc75374cc3ULL;
    seed ^= wy_mix(seed ^ s0, s1);
    uint64_t a = 0, b = 0;
    if (LIKELY(len <= 16)) {
        if (LIKELY(len >= 4)) {
            a = (wy_r4(p) << 32) | wy_r4(p + ((len >> 3) << 2));
            b = (wy_r4(p + len - 4) << 32) | wy_r4(p + len - 4 - ((len >> 3) << 2));
        } else if (LIKELY(len > 0)) {
            a = (static_cast<uint64_t>(p[0]) << 16) | (static_cast<uint64_t>(p[len >> 1]) << 8) | p[len - 1];
            b = 0;
        }
    } else {
        uint32_t i = len;
        const uint8_t* q = p;
        if (UNLIKELY(i > 48)) {
            uint64_t see1 = seed, see2 = seed;
            do {
                seed = wy_mix(wy_r8(q) ^ s1, wy_r8(q + 8) ^ seed);
                see1 = wy_mix(wy_r8(q + 16) ^ s2, wy_r8(q + 24) ^ see1);
                see2 = wy_mix(wy_r8(q + 32) ^ s3, wy_r8(q + 40) ^ see2);
                q += 48; i -= 48;
            } while (LIKELY(i > 48));
            seed ^= see1 ^ see2;
        }
        while (UNLIKELY(i > 16)) {
            seed = wy_mix(wy_r8(q) ^ s1, wy_r8(q + 8) ^ seed);
            q += 16; i -= 16;
        }
        a = wy_r8(q + i - 16);
        b = wy_r8(q + i - 8);
    }
    a ^= s1; b ^= seed;
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    a = static_cast<uint64_t>(r); b = static_cast<uint64_t>(r >> 64);
    return wy_mix(a ^ s0 ^ len, b ^ s1);
}

// Fast branchless 2-way unrolled affine monoid hash over F_{2^61-1} (breaks serial dependency chain!)
inline uint64_t reduce61_fast(unsigned __int128 x) {
    uint64_t r = static_cast<uint64_t>(x & M61) + static_cast<uint64_t>(x >> 61);
    return (r & M61) + (r >> 61); // strictly <= 2^61 + 1, zero branches!
}

inline uint64_t hash61_tok_span_2way(const uint64_t* __restrict__ th, const uint64_t* __restrict__ tp,
                                     const uint16_t* __restrict__ toks, uint32_t len) {
    uint64_t h = 0;
    uint32_t i = 0;
    for (; i + 1 < len; i += 2) {
        uint16_t t0 = toks[i], t1 = toks[i + 1];
        uint64_t p01 = reduce61_fast(static_cast<unsigned __int128>(tp[t0]) * tp[t1]);
        uint64_t a01 = reduce61_fast(static_cast<unsigned __int128>(th[t0]) * tp[t1] + th[t1]);
        h = reduce61_fast(static_cast<unsigned __int128>(h) * p01 + a01);
    }
    if (i < len) {
        uint16_t t = toks[i];
        h = reduce61_fast(static_cast<unsigned __int128>(h) * tp[t] + th[t]);
    }
    if (h >= M61) h -= M61;
    if (h >= M61) h -= M61;
    return h;
}

inline uint64_t raw_hash61_base(const uint8_t* p, uint32_t len, uint64_t base) {
    uint64_t h = 0;
    for (uint32_t i = 0; i < len; ++i)
        h = add_mod61(mul_mod61(h, base), static_cast<uint64_t>(p[i]) + 1ULL);
    return h;
}

struct RandHashTable {
    uint64_t base = BASE61;
    std::vector<uint64_t> tok_h;
    std::vector<uint64_t> tok_p;
    void init(const LexDict& d, uint64_t b) {
        base = b;
        std::array<uint64_t, 257> pows{};
        pows[0] = 1ULL;
        for (size_t i = 1; i < pows.size(); ++i) pows[i] = mul_mod61(pows[i - 1], base);
        tok_h.resize(d.V);
        tok_p.resize(d.V);
        for (uint32_t i = 0; i < d.V; ++i) {
            tok_h[i] = raw_hash61_base(d.ptr(static_cast<uint16_t>(i)), d.tok_len[i], base);
            tok_p[i] = pows[d.tok_len[i]];
        }
    }
    inline uint64_t hash_span(const uint16_t* toks, uint32_t len) const {
        return hash61_tok_span_2way(tok_h.data(), tok_p.data(), toks, len);
    }
};

struct FsstRandHash {
    uint64_t base = BASE61;
    uint64_t sym_h[255]{};
    uint64_t sym_p[255]{};
    void init(const FsstPhysCol& fc, uint64_t b) {
        base = b;
        std::array<uint64_t, 16> pows{};
        pows[0] = 1ULL;
        for (size_t i = 1; i < pows.size(); ++i) pows[i] = mul_mod61(pows[i - 1], base);
        for (uint32_t i = 0; i < 255; ++i) {
            uint8_t l = fc.sym_len_fast[i];
            if (l > 0) {
                uint8_t tmp[8];
                std::memcpy(tmp, &fc.sym_word[i], 8);
                sym_h[i] = raw_hash61_base(tmp, l, base);
                sym_p[i] = pows[l];
            }
        }
    }
    inline uint64_t hash_row(const FsstPhysCol& fc, uint32_t row) const {
        const uint8_t* p = fc.buf.data() + fc.offs[row];
        const uint8_t* end = fc.buf.data() + fc.offs[row + 1];
        uint64_t h = 0;
        while (p < end) {
            uint8_t c = *p++;
            if (LIKELY(c != 0xFF)) h = reduce61_fast(static_cast<unsigned __int128>(h) * sym_p[c] + sym_h[c]);
            else h = reduce61_fast(static_cast<unsigned __int128>(h) * base + (static_cast<uint64_t>(*p++) + 1ULL));
        }
        if (h >= M61) h -= M61;
        if (h >= M61) h -= M61;
        return h;
    }
};

// Fair 8B-stride wyhash64 Cpp-Raw HashJoin
EquiJoinStats raw_hash_join_wyhash(const Raw32Col& fact, const Raw32Col& dim,
                                   const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    EquiJoinStats st;
    bool has_range = (lo != nullptr && hi != nullptr);
    auto t0 = Clock::now();
    PartitionedHashIndex ht;
    ht.build(dim.N, [&](uint32_t j) { return wyhash64(dim.ptr(j), dim.len(j)); }, n_threads);
    auto t1 = Clock::now();
    st.build_ht_ms = ms_since(t0, t1);
    ht.probe(fact.N,
        [&](uint32_t i) { return wyhash64(fact.ptr(i), fact.len(i)); },
        [&](uint32_t i, uint32_t j) {
            uint32_t la = fact.len(i), lb = dim.len(j);
            return la == lb && (la == 0 || std::memcmp(fact.ptr(i), dim.ptr(j), la) == 0);
        },
        [&](uint32_t i) {
            if (!has_range) return true;
            int lc = raw_cmp(fact.ptr(i), fact.len(i), lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) return false;
            int uc = raw_cmp(fact.ptr(i), fact.len(i), hi, hi_l);
            return inc_hi ? (uc <= 0) : (uc < 0);
        }, n_threads, st);
    auto t2 = Clock::now();
    st.probe_ms = ms_since(t1, t2);
    st.total_ms = ms_since(t0, t2);
    return st;
}

// Fair 8B-stride wyhash64 Cpp-FSST-FastDec HashJoin
EquiJoinStats fsst_fastdec_hash_join_wyhash(const FsstPhysCol& fact_fsst, const Raw32Col& dim_raw, int n_threads) {
    EquiJoinStats st;
    auto t0 = Clock::now();
    PartitionedHashIndex ht;
    ht.build(dim_raw.N, [&](uint32_t j) { return wyhash64(dim_raw.ptr(j), dim_raw.len(j)); }, n_threads);
    auto t1 = Clock::now();
    st.build_ht_ms = ms_since(t0, t1);
    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, chk = 0; };
    std::vector<TRes> tres(nt);
    const uint32_t* __restrict__ nxt = ht.next_plus1.data();
    auto probe_w = [&](int t, uint32_t s, uint32_t e) {
        TRes loc;
        std::vector<uint8_t> scratch(fact_fsst.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fact_fsst.decode_row_fast(i, scratch.data());
            uint64_t h = mix64(wyhash64(scratch.data(), dl));
            uint32_t p = static_cast<uint32_t>(h & (PartitionedHashIndex::P - 1));
            uint32_t tag = static_cast<uint32_t>(h >> 32);
            uint32_t mask = ht.masks[p];
            const auto* tab = ht.tables[p].data();
            uint32_t idx = static_cast<uint32_t>(h >> 6) & mask;
            while (true) {
                uint32_t hp1 = tab[idx].head_plus1;
                if (hp1 == 0U) break;
                if (tab[idx].tag32 == tag) {
                    uint32_t cur = hp1;
                    while (cur != 0U) {
                        uint32_t j = cur - 1U;
                        if (dim_raw.len(j) == dl && (dl == 0 || std::memcmp(scratch.data(), dim_raw.ptr(j), dl) == 0)) {
                            ++loc.pairs;
                            loc.chk += (static_cast<uint64_t>(i) + 1ULL) * 1315423911ULL + j;
                        }
                        cur = nxt[j];
                    }
                    break;
                }
                idx = (idx + 1U) & mask;
            }
        }
        tres[t] = loc;
    };
    if (nt == 1 || fact_fsst.N < 4096) probe_w(0, 0, fact_fsst.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact_fsst.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact_fsst.N) / nt);
            ts.emplace_back(probe_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    auto t2 = Clock::now();
    st.probe_ms = ms_since(t1, t2);
    st.total_ms = ms_since(t0, t2);
    for (const auto& r : tres) { st.pairs += r.pairs; st.checksum += r.chk; }
    return st;
}

// Randomized-base HomoHashJoin (charges per-session random B init inside bridge_ms!)
EquiJoinStats lex_homo_hash_join_rand(const LexTokCol& fact, const LexTokCol& dim,
                                      const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                      const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                      uint64_t rand_base, int n_threads) {
    EquiJoinStats st;
    auto t0 = Clock::now();
    std::vector<uint16_t> eq_map = build_fast_eq_map(fact.dict, dim.dict);
    RandHashTable r_fact, r_dim;
    r_fact.init(fact.dict, rand_base);
    r_dim.init(dim.dict, rand_base);
    bool has_range = (lo != nullptr && hi != nullptr);
    RangeGate rg;
    if (has_range) {
        rg = compile_range_gate(fact.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
        if (rg.always_empty) { st.bridge_ms = st.total_ms = ms_since(t0, Clock::now()); return st; }
    }
    auto t1 = Clock::now();
    st.bridge_ms = ms_since(t0, t1);

    PartitionedHashIndex ht;
    ht.build(dim.N, [&](uint32_t j) {
        return r_dim.hash_span(dim.toks.data() + dim.offs[j], dim.offs[j + 1] - dim.offs[j]);
    }, n_threads);
    auto t2 = Clock::now();
    st.build_ht_ms = ms_since(t1, t2);

    const uint8_t* lut = has_range ? rg.lut0.data() : nullptr;
    const uint8_t emp = has_range ? rg.empty_pass : 1;
    const uint16_t* eq_ptr = eq_map.data();
    ht.probe(fact.N,
        [&](uint32_t i) {
            return r_fact.hash_span(fact.toks.data() + fact.offs[i], fact.offs[i + 1] - fact.offs[i]);
        },
        [&](uint32_t i, uint32_t j) {
            return cross_dict_eq_streams_fast(fact.dict, dim.dict, eq_ptr,
                fact.toks.data() + fact.offs[i], fact.offs[i + 1] - fact.offs[i],
                dim.toks.data() + dim.offs[j], dim.offs[j + 1] - dim.offs[j]);
        },
        [&](uint32_t i) {
            if (!has_range) return true;
            uint32_t s = fact.offs[i], e = fact.offs[i + 1];
            uint8_t c = (s < e) ? lut[fact.toks[s]] : emp;
            if (UNLIKELY(c == 2)) c = straddle_pass(fact, s, e, rg);
            return c != 0;
        }, n_threads, st);
    auto t3 = Clock::now();
    st.probe_ms = ms_since(t2, t3);
    st.total_ms = ms_since(t0, t3);
    return st;
}

EquiJoinStats fsst_tok_homo_hash_join_rand(const FsstPhysCol& fact_fsst, const LexTokCol& dim_tok,
                                           uint64_t rand_base, int n_threads) {
    EquiJoinStats st;
    auto t0 = Clock::now();
    std::vector<uint16_t> eq_map = build_fast_eq_map(fact_fsst.dict, dim_tok.dict);
    FsstRandHash r_fact; r_fact.init(fact_fsst, rand_base);
    RandHashTable r_dim; r_dim.init(dim_tok.dict, rand_base);
    auto t1 = Clock::now();
    st.bridge_ms = ms_since(t0, t1);

    PartitionedHashIndex ht;
    ht.build(dim_tok.N, [&](uint32_t j) {
        return r_dim.hash_span(dim_tok.toks.data() + dim_tok.offs[j], dim_tok.offs[j + 1] - dim_tok.offs[j]);
    }, n_threads);
    auto t2 = Clock::now();
    st.build_ht_ms = ms_since(t1, t2);

    const uint16_t* eq_ptr = eq_map.data();
    ht.probe(fact_fsst.N,
        [&](uint32_t i) { return r_fact.hash_row(fact_fsst, i); },
        [&](uint32_t i, uint32_t j) { return fsst_vs_tok_eq_fast(fact_fsst, i, dim_tok, j, eq_ptr); },
        [](uint32_t) { return true; }, n_threads, st);
    auto t3 = Clock::now();
    st.probe_ms = ms_since(t2, t3);
    st.total_ms = ms_since(t0, t3);
    return st;
}

// ============================================================================
// Whole-Value Sorted Dictionary (Cpp-DICT) built with wyhash64
// ============================================================================
struct WholeValueDictCol {
    uint32_t N = 0, D = 0;
    bool use_u16 = false;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint16_t> codes16;
    std::vector<uint32_t> codes32;
    inline uint32_t code_at(uint32_t row) const {
        return use_u16 ? static_cast<uint32_t>(codes16[row]) : codes32[row];
    }
    inline const uint8_t* ptr_code(uint32_t c) const { return arena.data() + arena_offs[c]; }
    inline uint32_t len_code(uint32_t c) const { return arena_offs[c + 1] - arena_offs[c]; }
    double active_mb() const {
        double cb = use_u16 ? codes16.size() * 2.0 : codes32.size() * 4.0;
        return (cb + arena.size() + arena_offs.size() * 4.0) / (1024.0 * 1024.0);
    }
};

WholeValueDictCol build_whole_dict_col(const Corpus& c, int n_threads) {
    WholeValueDictCol dc;
    dc.N = c.N;
    if (c.N == 0) return dc;
    int nt = std::max(1, n_threads);
    constexpr int P = 64;
    struct StrRef { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<StrRef>>> scatter(nt, std::vector<std::vector<StrRef>>(P));
    std::vector<uint64_t> row_h(c.N);
    auto hash_slice = [&](int t, uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint64_t h = wyhash64(c.ptr(i), c.len(i));
            row_h[i] = h;
            scatter[t][h & (P - 1)].push_back({h, i});
        }
    };
    if (nt == 1 || c.N < 8192) hash_slice(0, 0, c.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back(hash_slice, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    struct HTab {
        std::vector<uint64_t> hkeys;
        std::vector<uint32_t> vals;
        std::vector<uint8_t> used;
        size_t mask = 0;
        std::vector<uint32_t> uniq_rows;
    };
    std::vector<HTab> tabs(P);
    std::atomic<int> next_p{0};
    auto build_shards = [&]() {
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += scatter[t][p].size();
            HTab& tb = tabs[p];
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot / 2 + 16) cap <<= 1;
            tb.hkeys.assign(cap, 0ULL); tb.vals.assign(cap, 0U); tb.used.assign(cap, 0);
            size_t filled = 0;
            auto ins = [&](uint64_t h, uint32_t row) {
                if ((filled + 1) * 2 >= tb.used.size()) {
                    size_t ncap = tb.used.size() * 2;
                    std::vector<uint64_t> nh(ncap, 0ULL);
                    std::vector<uint32_t> nv(ncap, 0U);
                    std::vector<uint8_t> nu(ncap, 0);
                    size_t nm = ncap - 1;
                    for (size_t j = 0; j < tb.used.size(); ++j) if (tb.used[j]) {
                        size_t idx = (tb.hkeys[j] >> 6) & nm;
                        while (nu[idx]) idx = (idx + 1) & nm;
                        nu[idx] = 1; nh[idx] = tb.hkeys[j]; nv[idx] = tb.vals[j];
                    }
                    tb.hkeys.swap(nh); tb.vals.swap(nv); tb.used.swap(nu);
                }
                size_t m = tb.used.size() - 1;
                size_t idx = (h >> 6) & m;
                while (true) {
                    if (!tb.used[idx]) { tb.used[idx] = 1; tb.hkeys[idx] = h; tb.vals[idx] = row; ++filled; tb.uniq_rows.push_back(row); return; }
                    if (tb.hkeys[idx] == h) {
                        uint32_t r0 = tb.vals[idx];
                        if (c.len(r0) == c.len(row) && (c.len(r0) == 0 || std::memcmp(c.ptr(r0), c.ptr(row), c.len(r0)) == 0)) return;
                    }
                    idx = (idx + 1) & m;
                }
            };
            for (int t = 0; t < nt; ++t) for (const auto& sr : scatter[t][p]) ins(sr.h, sr.row);
            tb.mask = tb.used.size() - 1;
        }
    };
    if (nt == 1) build_shards();
    else { std::vector<std::thread> ts; for (int t = 0; t < nt; ++t) ts.emplace_back(build_shards); for (auto& th : ts) th.join(); }

    std::vector<uint32_t> uniq;
    for (int p = 0; p < P; ++p) uniq.insert(uniq.end(), tabs[p].uniq_rows.begin(), tabs[p].uniq_rows.end());
    dc.D = static_cast<uint32_t>(uniq.size());
    dc.use_u16 = (dc.D <= 65535U);
    std::sort(uniq.begin(), uniq.end(), [&](uint32_t a, uint32_t b) {
        return raw_cmp(c.ptr(a), c.len(a), c.ptr(b), c.len(b)) < 0;
    });
    dc.arena_offs.resize(static_cast<size_t>(dc.D) + 1, 0);
    size_t tb = 0;
    for (uint32_t code = 0; code < dc.D; ++code) { dc.arena_offs[code] = static_cast<uint32_t>(tb); tb += c.len(uniq[code]); }
    dc.arena_offs[dc.D] = static_cast<uint32_t>(tb);
    dc.arena.resize(tb);
    for (uint32_t code = 0; code < dc.D; ++code) {
        uint32_t r = uniq[code];
        if (c.len(r) > 0) std::memcpy(dc.arena.data() + dc.arena_offs[code], c.ptr(r), c.len(r));
    }
    // Map uniq back to sorted codes inside tabs
    for (uint32_t code = 0; code < dc.D; ++code) {
        uint32_t r = uniq[code];
        uint64_t h = row_h[r];
        HTab& tab = tabs[h & (P - 1)];
        size_t idx = (h >> 6) & tab.mask;
        while (true) {
            if (tab.hkeys[idx] == h && tab.vals[idx] == r) { tab.vals[idx] = code; break; }
            idx = (idx + 1) & tab.mask;
        }
    }
    if (dc.use_u16) dc.codes16.resize(c.N); else dc.codes32.resize(c.N);
    auto encode_slice = [&](uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint64_t h = row_h[i];
            const HTab& tab = tabs[h & (P - 1)];
            size_t idx = (h >> 6) & tab.mask;
            while (true) {
                if (tab.hkeys[idx] == h) {
                    uint32_t code = tab.vals[idx];
                    if (dc.len_code(code) == c.len(i) && (c.len(i) == 0 || std::memcmp(dc.ptr_code(code), c.ptr(i), c.len(i)) == 0)) {
                        if (dc.use_u16) dc.codes16[i] = static_cast<uint16_t>(code); else dc.codes32[i] = code;
                        break;
                    }
                }
                idx = (idx + 1) & tab.mask;
            }
        }
    };
    if (nt == 1 || c.N < 8192) encode_slice(0, c.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back(encode_slice, s, e);
        }
        for (auto& th : ts) th.join();
    }
    return dc;
}

std::pair<uint32_t, uint32_t> dict_bound_codes(const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                               const uint8_t* hi, uint32_t hi_l, bool inc_hi) {
    auto lb_fn = [&](const uint8_t* p, uint32_t l, bool strict) {
        uint32_t a = 0, b = dc.D;
        while (a < b) {
            uint32_t m = a + ((b - a) >> 1);
            int c = raw_cmp(dc.ptr_code(m), dc.len_code(m), p, l);
            if (strict ? (c <= 0) : (c < 0)) a = m + 1; else b = m;
        }
        return a;
    };
    uint32_t c_lo = lb_fn(lo, lo_l, !inc_lo);
    uint32_t c_hi = lb_fn(hi, hi_l, inc_hi);
    return {c_lo, c_hi};
}

// ============================================================================
// TRUE 16-THREAD Q5_LateMat (WHERE URL BETWEEN lo AND hi ORDER BY URL DESC, rid ASC LIMIT K, project Title)
// ============================================================================
std::vector<uint32_t> raw_parallel_latemat_c0(const Raw32Col& ucol, const Raw32Col& tcol,
                                              const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                              const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                              uint32_t K, int n_threads, uint64_t& pay_len_sum) {
    if (K == 0 || ucol.N == 0) { pay_len_sum = 0; return {}; }
    int nt = std::max(1, n_threads);
    auto better = [&](uint32_t a, uint32_t b) {
        int r = raw_cmp(ucol.ptr(a), ucol.len(a), ucol.ptr(b), ucol.len(b));
        return (r != 0) ? (r > 0) : (a < b);
    };
    std::vector<std::vector<uint32_t>> ltops(nt);
    auto worker = [&](int t, uint32_t s, uint32_t e) {
        auto& heap = ltops[t];
        heap.reserve(K);
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* p = ucol.ptr(i); uint32_t l = ucol.len(i);
            int lc = raw_cmp(p, l, lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
            int uc = raw_cmp(p, l, hi, hi_l);
            if (!(inc_hi ? (uc <= 0) : (uc < 0))) continue;
            if (heap.size() < K) { heap.push_back(i); std::push_heap(heap.begin(), heap.end(), better); }
            else if (better(i, heap.front())) { std::pop_heap(heap.begin(), heap.end(), better); heap.back() = i; std::push_heap(heap.begin(), heap.end(), better); }
        }
    };
    if (nt == 1 || ucol.N < 8192) worker(0, 0, ucol.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * ucol.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * ucol.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint32_t> merged;
    for (auto& h : ltops) merged.insert(merged.end(), h.begin(), h.end());
    if (merged.size() > K) { std::nth_element(merged.begin(), merged.begin() + K, merged.end(), better); merged.resize(K); }
    std::sort(merged.begin(), merged.end(), better);
    uint64_t sum = 0;
    for (uint32_t rid : merged) sum += tcol.len(rid);
    pay_len_sum = sum;
    return merged;
}

std::vector<uint32_t> fsst_fastdec_parallel_latemat_c0(const FsstPhysCol& ucol, const FsstPhysCol& tcol,
                                                       const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                       const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                                       uint32_t K, int n_threads, uint64_t& pay_len_sum) {
    if (K == 0 || ucol.N == 0) { pay_len_sum = 0; return {}; }
    int nt = std::max(1, n_threads);
    struct Item { uint32_t rid; std::string s; };
    auto better_item = [](const Item& a, const Item& b) {
        int r = raw_cmp(reinterpret_cast<const uint8_t*>(a.s.data()), static_cast<uint32_t>(a.s.size()),
                        reinterpret_cast<const uint8_t*>(b.s.data()), static_cast<uint32_t>(b.s.size()));
        return (r != 0) ? (r > 0) : (a.rid < b.rid);
    };
    std::vector<std::vector<Item>> ltops(nt);
    auto worker = [&](int t, uint32_t s, uint32_t e) {
        auto& heap = ltops[t];
        heap.reserve(K);
        std::vector<uint8_t> scratch(ucol.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t l = ucol.decode_row_fast(i, scratch.data());
            int lc = raw_cmp(scratch.data(), l, lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
            int uc = raw_cmp(scratch.data(), l, hi, hi_l);
            if (!(inc_hi ? (uc <= 0) : (uc < 0))) continue;
            if (heap.size() < K) {
                heap.push_back({i, std::string(reinterpret_cast<const char*>(scratch.data()), l)});
                std::push_heap(heap.begin(), heap.end(), better_item);
            } else {
                const Item& w = heap.front();
                int r = raw_cmp(scratch.data(), l, reinterpret_cast<const uint8_t*>(w.s.data()), static_cast<uint32_t>(w.s.size()));
                if (r > 0 || (r == 0 && i < w.rid)) {
                    std::pop_heap(heap.begin(), heap.end(), better_item);
                    heap.back().rid = i;
                    heap.back().s.assign(reinterpret_cast<const char*>(scratch.data()), l);
                    std::push_heap(heap.begin(), heap.end(), better_item);
                }
            }
        }
    };
    if (nt == 1 || ucol.N < 8192) worker(0, 0, ucol.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * ucol.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * ucol.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<Item> merged;
    for (auto& h : ltops) for (auto& it : h) merged.push_back(std::move(it));
    if (merged.size() > K) { std::nth_element(merged.begin(), merged.begin() + K, merged.end(), better_item); merged.resize(K); }
    std::sort(merged.begin(), merged.end(), better_item);
    std::vector<uint32_t> out; out.reserve(merged.size());
    std::vector<uint8_t> tbuf(tcol.max_raw_len + 16U, 0);
    uint64_t sum = 0;
    for (const auto& it : merged) {
        out.push_back(it.rid);
        sum += tcol.decode_row_fast(it.rid, tbuf.data());
    }
    pay_len_sum = sum;
    return out;
}

std::vector<uint32_t> dict_parallel_latemat_c0(const WholeValueDictCol& ucol, const WholeValueDictCol& tcol,
                                               const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                               const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                               uint32_t K, int n_threads, uint64_t& pay_len_sum) {
    if (K == 0 || ucol.N == 0) { pay_len_sum = 0; return {}; }
    auto [c_lo, c_hi] = dict_bound_codes(ucol, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (c_lo >= c_hi) { pay_len_sum = 0; return {}; }
    int nt = std::max(1, n_threads);
    struct Pair { uint32_t code, rid; };
    auto better = [](const Pair& a, const Pair& b) {
        return (a.code != b.code) ? (a.code > b.code) : (a.rid < b.rid);
    };
    std::vector<std::vector<Pair>> ltops(nt);
    auto worker = [&](int t, uint32_t s, uint32_t e) {
        auto& heap = ltops[t]; heap.reserve(K);
        uint32_t thresh = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t c = ucol.code_at(i);
            if (c < c_lo || c >= c_hi) continue;
            if (heap.size() < K) {
                heap.push_back({c, i}); std::push_heap(heap.begin(), heap.end(), better);
                if (heap.size() == K) thresh = heap.front().code;
            } else if (c > thresh || (c == thresh && i < heap.front().rid)) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = {c, i};
                std::push_heap(heap.begin(), heap.end(), better);
                thresh = heap.front().code;
            }
        }
    };
    if (nt == 1 || ucol.N < 8192) worker(0, 0, ucol.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * ucol.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * ucol.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<Pair> merged;
    for (auto& h : ltops) merged.insert(merged.end(), h.begin(), h.end());
    if (merged.size() > K) { std::nth_element(merged.begin(), merged.begin() + K, merged.end(), better); merged.resize(K); }
    std::sort(merged.begin(), merged.end(), better);
    std::vector<uint32_t> out; out.reserve(merged.size());
    uint64_t sum = 0;
    for (const auto& p : merged) { out.push_back(p.rid); sum += tcol.len_code(tcol.code_at(p.rid)); }
    pay_len_sum = sum;
    return out;
}

std::vector<uint32_t> lex_parallel_latemat_c0(const LexTokCol& ucol, const LexTokCol& tcol,
                                              const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                              const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                              uint32_t K, int n_threads, uint64_t& pay_len_sum) {
    if (K == 0 || ucol.N == 0) { pay_len_sum = 0; return {}; }
    RangeGate rg = compile_range_gate(ucol.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) { pay_len_sum = 0; return {}; }
    int nt = std::max(1, n_threads);
    auto better = [&](uint32_t a, uint32_t b) {
        int r = cmp_any_rows(ucol, a, b);
        return (r != 0) ? (r > 0) : (a < b);
    };
    std::vector<std::vector<uint32_t>> ltops(nt);
    const uint8_t* __restrict__ lut = rg.lut0.data();
    const uint16_t* __restrict__ toks = ucol.toks.data();
    const uint32_t* __restrict__ offs = ucol.offs.data();
    const uint16_t* __restrict__ sub = ucol.dict.subtree_end.data();
    const uint32_t* __restrict__ blo = ucol.dict.b_lo;
    const uint8_t emp = rg.empty_pass;

    auto worker = [&](int t, uint32_t s, uint32_t e) {
        auto& heap = ltops[t]; heap.reserve(K);
        bool full = false, w_empty = true;
        uint16_t w_t0 = 0, w_sub0 = 0, w_blo = 0;
        auto refresh = [&]() {
            uint32_t wr = heap.front();
            uint32_t ws = offs[wr], we = offs[wr + 1];
            w_empty = (ws == we);
            if (!w_empty) {
                w_t0 = toks[ws];
                w_sub0 = sub[w_t0];
                w_blo = static_cast<uint16_t>(blo[ucol.dict.ptr(w_t0)[0]]);
            }
        };
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            uint8_t c = (st < en) ? lut[toks[st]] : emp;
            if (UNLIKELY(c == 2)) c = straddle_pass(ucol, st, en, rg);
            if (c) {
                if (!full) {
                    heap.push_back(i); std::push_heap(heap.begin(), heap.end(), better);
                    if (heap.size() == K) { full = true; refresh(); }
                } else {
                    bool take = false;
                    if (st == en) {
                        take = w_empty && (i < heap.front());
                    } else if (w_empty) {
                        take = true;
                    } else {
                        uint16_t t0 = toks[st];
                        if (t0 < w_blo || (t0 < w_t0 && w_t0 > sub[t0])) {
                            take = false;
                        } else if (t0 > w_sub0) {
                            take = true;
                        } else {
                            take = better(i, heap.front());
                        }
                    }
                    if (take) {
                        std::pop_heap(heap.begin(), heap.end(), better);
                        heap.back() = i;
                        std::push_heap(heap.begin(), heap.end(), better);
                        refresh();
                    }
                }
            }
            st = en;
        }
    };
    if (nt == 1 || ucol.N < 8192) worker(0, 0, ucol.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * ucol.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * ucol.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint32_t> merged;
    for (auto& h : ltops) merged.insert(merged.end(), h.begin(), h.end());
    if (merged.size() > K) { std::nth_element(merged.begin(), merged.begin() + K, merged.end(), better); merged.resize(K); }
    std::sort(merged.begin(), merged.end(), better);
    uint64_t sum = 0;
    for (uint32_t rid : merged) sum += tcol.decode_row_str(rid).size();
    pay_len_sum = sum;
    return merged;
}

// ============================================================================
// PURE-QUERY 16-THREAD GroupByStr (ZERO string-checksum contamination in timer!)
// ============================================================================
struct GroupByPureRes {
    uint64_t distinct_groups = 0;
    uint64_t sum_cnt_sq = 0;
};

GroupByPureRes raw_groupby_wyhash(const Raw32Col& rc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_w = [&](int tid, uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* p = rc.ptr(i); uint32_t l = rc.len(i);
            int lc = raw_cmp(p, l, lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
            int uc = raw_cmp(p, l, hi, hi_l);
            if (!(inc_hi ? (uc <= 0) : (uc < 0))) continue;
            uint64_t h = wyhash64(p, l);
            buckets[tid][h & (P - 1)].push_back({h, i});
        }
    };
    if (nt == 1 || rc.N < 8192) collect_w(0, 0, rc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
            ts.emplace_back(collect_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<GroupByPureRes> sd(P);
    std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        struct Slot { uint64_t h, cnt; uint32_t row; };
        std::vector<Slot> keys; std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0ULL, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& it : buckets[t][p]) {
                    size_t idx = (it.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = {it.h, 1ULL, it.row}; ++uniq; break; }
                        if (keys[idx].h == it.h && rc.len(keys[idx].row) == rc.len(it.row) &&
                            (rc.len(it.row) == 0 || std::memcmp(rc.ptr(keys[idx].row), rc.ptr(it.row), rc.len(it.row)) == 0)) {
                            ++keys[idx].cnt; break;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t sq = 0;
            for (size_t i = 0; i < cap; ++i) if (used[i]) sq += keys[i].cnt * keys[i].cnt;
            sd[p] = {uniq, sq};
        }
    };
    if (nt == 1) dedup_w();
    else { std::vector<std::thread> ts; for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w); for (auto& th : ts) th.join(); }
    GroupByPureRes out;
    for (const auto& s : sd) { out.distinct_groups += s.distinct_groups; out.sum_cnt_sq += s.sum_cnt_sq; }
    return out;
}

GroupByPureRes fsst_fastdec_groupby_wyhash(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                           const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_w = [&](int tid, uint32_t s, uint32_t e) {
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t l = fc.decode_row_fast(i, scratch.data());
            int lc = raw_cmp(scratch.data(), l, lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
            int uc = raw_cmp(scratch.data(), l, hi, hi_l);
            if (!(inc_hi ? (uc <= 0) : (uc < 0))) continue;
            uint64_t h = wyhash64(scratch.data(), l);
            buckets[tid][h & (P - 1)].push_back({h, i});
        }
    };
    if (nt == 1 || fc.N < 8192) collect_w(0, 0, fc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
            ts.emplace_back(collect_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<GroupByPureRes> sd(P);
    std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        struct Slot { uint64_t h, cnt; uint32_t row; };
        std::vector<Slot> keys; std::vector<uint8_t> used;
        std::vector<uint8_t> ba(fc.max_raw_len + 16U), bb(fc.max_raw_len + 16U);
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0ULL, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& it : buckets[t][p]) {
                    size_t idx = (it.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = {it.h, 1ULL, it.row}; ++uniq; break; }
                        if (keys[idx].h == it.h) {
                            uint32_t la = fc.decode_row_fast(keys[idx].row, ba.data());
                            uint32_t lb = fc.decode_row_fast(it.row, bb.data());
                            if (la == lb && (la == 0 || std::memcmp(ba.data(), bb.data(), la) == 0)) { ++keys[idx].cnt; break; }
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t sq = 0;
            for (size_t i = 0; i < cap; ++i) if (used[i]) sq += keys[i].cnt * keys[i].cnt;
            sd[p] = {uniq, sq};
        }
    };
    if (nt == 1) dedup_w();
    else { std::vector<std::thread> ts; for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w); for (auto& th : ts) th.join(); }
    GroupByPureRes out;
    for (const auto& s : sd) { out.distinct_groups += s.distinct_groups; out.sum_cnt_sq += s.sum_cnt_sq; }
    return out;
}

GroupByPureRes dict_groupby_pure(const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    auto [c_lo, c_hi] = dict_bound_codes(dc, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (c_lo >= c_hi) return {};
    uint32_t span = c_hi - c_lo;
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint32_t>> lcnt(nt, std::vector<uint32_t>(span, 0));
    if (nt == 1 || dc.N < 8192) {
        for (uint32_t i = 0; i < dc.N; ++i) {
            uint32_t c = dc.code_at(i);
            if (c >= c_lo && c < c_hi) ++lcnt[0][c - c_lo];
        }
        nt = 1;
    } else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t* ptr = lcnt[t].data();
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t c = dc.code_at(i);
                    if (c >= c_lo && c < c_hi) ++ptr[c - c_lo];
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    // Parallel pure reduction (ZERO string hashing inside timer!)
    std::vector<GroupByPureRes> lres(nt);
    if (nt == 1 || span < 4096) {
        GroupByPureRes r;
        for (uint32_t k = 0; k < span; ++k) {
            uint64_t tot = 0;
            for (int t = 0; t < nt; ++t) tot += lcnt[t][k];
            if (tot > 0) { ++r.distinct_groups; r.sum_cnt_sq += tot * tot; }
        }
        return r;
    } else {
        std::vector<std::thread> ts;
        for (int w = 0; w < nt; ++w) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(w) * span) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(w + 1) * span) / nt);
            ts.emplace_back([&, w, s, e]() {
                GroupByPureRes r;
                for (uint32_t k = s; k < e; ++k) {
                    uint64_t tot = 0;
                    for (int t = 0; t < nt; ++t) tot += lcnt[t][k];
                    if (tot > 0) { ++r.distinct_groups; r.sum_cnt_sq += tot * tot; }
                }
                lres[w] = r;
            });
        }
        for (auto& th : ts) th.join();
    }
    GroupByPureRes out;
    for (const auto& r : lres) { out.distinct_groups += r.distinct_groups; out.sum_cnt_sq += r.sum_cnt_sq; }
    return out;
}

GroupByPureRes lex_groupby_pure(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    RangeGate rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return {};
    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_w = [&](int tid, uint32_t s, uint32_t e) {
        const uint8_t* __restrict__ lut = rg.lut0.data();
        const uint16_t* __restrict__ toks = col.toks.data();
        const uint32_t* __restrict__ offs = col.offs.data();
        const uint8_t emp = rg.empty_pass;
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            uint8_t c = (st < en) ? lut[toks[st]] : emp;
            if (UNLIKELY(c == 2)) c = straddle_pass(col, st, en, rg);
            if (c) {
                uint64_t h = wyhash64(reinterpret_cast<const uint8_t*>(toks + st), (en - st) * 2U);
                buckets[tid][h & (P - 1)].push_back({h, i});
            }
            st = en;
        }
    };
    if (nt == 1 || col.N < 8192) collect_w(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(collect_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<GroupByPureRes> sd(P);
    std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        struct Slot { uint64_t h, cnt; uint32_t row; };
        std::vector<Slot> keys; std::vector<uint8_t> used;
        const uint16_t* __restrict__ toks = col.toks.data();
        const uint32_t* __restrict__ offs = col.offs.data();
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0ULL, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& it : buckets[t][p]) {
                    size_t idx = (it.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = {it.h, 1ULL, it.row}; ++uniq; break; }
                        if (keys[idx].h == it.h) {
                            uint32_t sa = offs[keys[idx].row], la = offs[keys[idx].row + 1] - sa;
                            uint32_t sb = offs[it.row], lb = offs[it.row + 1] - sb;
                            if (la == lb && (la == 0 || std::memcmp(toks + sa, toks + sb, la * 2U) == 0)) {
                                ++keys[idx].cnt; break;
                            }
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t sq = 0;
            for (size_t i = 0; i < cap; ++i) if (used[i]) sq += keys[i].cnt * keys[i].cnt;
            sd[p] = {uniq, sq};
        }
    };
    if (nt == 1) dedup_w();
    else { std::vector<std::thread> ts; for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w); for (auto& th : ts) th.join(); }
    GroupByPureRes out;
    for (const auto& s : sd) { out.distinct_groups += s.distinct_groups; out.sum_cnt_sq += s.sum_cnt_sq; }
    return out;
}

struct Stat9 {
    double med = 0, iqr = 0, p25 = 0, p75 = 0, mn = 0, mx = 0;
    std::string to_json() const {
        std::ostringstream o;
        o << "{\"med\":" << med << ",\"iqr\":" << iqr << ",\"p25\":" << p25
          << ",\"p75\":" << p75 << ",\"min\":" << mn << ",\"max\":" << mx << "}";
        return o.str();
    }
};

template <typename Fn>
Stat9 bench_stat(Fn&& fn, int reps = 5) {
    fn(); // warmup
    std::vector<double> ts; ts.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        fn();
        ts.push_back(ms_since(t0, Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    Stat9 s;
    s.mn = ts.front(); s.mx = ts.back();
    s.med = ts[ts.size() / 2];
    s.p25 = ts[ts.size() / 4];
    s.p75 = ts[(ts.size() * 3) / 4];
    s.iqr = s.p75 - s.p25;
    return s;
}

std::string run_suite_fair_latemat_gb(const Corpus& url_c, const Corpus& title_c,
                                      const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col ru, rt; ru.from_corpus(url_c); rt.from_corpus(title_c);
    LexTokCol lu = build_tok65k_col(url_c, 65535, n_threads, 0.0);
    LexTokCol lt = build_tok65k_col(title_c, 65535, n_threads, 0.0);
    FsstPhysCol fu = build_fsst_phys_col(url_c, n_threads);
    FsstPhysCol ft = build_fsst_phys_col(title_c, n_threads);
    WholeValueDictCol du = build_whole_dict_col(url_c, n_threads);
    WholeValueDictCol dt = build_whole_dict_col(title_c, n_threads);

    uint64_t p_raw = 0, p_fsst = 0, p_dict = 0, p_lex = 0;
    std::vector<uint32_t> r_raw, r_fsst, r_dict, r_lex;
    int reps = (url_c.N >= 1000000U) ? 7 : 3;

    auto s_lm_raw  = bench_stat([&]() { r_raw  = raw_parallel_latemat_c0(ru, rt, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 100, n_threads, p_raw); }, reps);
    auto s_lm_fsst = bench_stat([&]() { r_fsst = fsst_fastdec_parallel_latemat_c0(fu, ft, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 100, n_threads, p_fsst); }, reps);
    auto s_lm_dict = bench_stat([&]() { r_dict = dict_parallel_latemat_c0(du, dt, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 100, n_threads, p_dict); }, reps);
    auto s_lm_lex  = bench_stat([&]() { r_lex  = lex_parallel_latemat_c0(lu, lt, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 100, n_threads, p_lex); }, reps);

    if (r_raw != r_fsst || r_raw != r_dict || r_raw != r_lex || p_raw != p_fsst || p_raw != p_dict || p_raw != p_lex)
        throw std::runtime_error("Fair LateMat parity mismatch!");

    GroupByPureRes g_raw, g_fsst, g_dict, g_lex;
    auto s_gb_raw  = bench_stat([&]() { g_raw  = raw_groupby_wyhash(ru, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, reps);
    auto s_gb_fsst = bench_stat([&]() { g_fsst = fsst_fastdec_groupby_wyhash(fu, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, reps);
    auto s_gb_dict = bench_stat([&]() { g_dict = dict_groupby_pure(du, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, reps);
    auto s_gb_lex  = bench_stat([&]() { g_lex  = lex_groupby_pure(lu, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, reps);

    if (g_raw.distinct_groups != g_fsst.distinct_groups || g_raw.distinct_groups != g_dict.distinct_groups ||
        g_raw.distinct_groups != g_lex.distinct_groups || g_raw.sum_cnt_sq != g_fsst.sum_cnt_sq ||
        g_raw.sum_cnt_sq != g_dict.sum_cnt_sq || g_raw.sum_cnt_sq != g_lex.sum_cnt_sq)
        throw std::runtime_error("Fair GroupByStr parity mismatch!");

    std::ostringstream o;
    o << "{\"suite\":\"fair_latemat_gb\",\"N\":" << url_c.N << ",\"threads\":" << n_threads
      << ",\"url_mb\":{\"raw\":" << ru.size_mb() << ",\"fsst\":" << fu.active_mb()
      << ",\"dict\":" << du.active_mb() << ",\"lex\":" << lu.active_mb() << "}"
      << ",\"latemat_16t\":{\"k\":" << r_raw.size() << ",\"pay_len_sum\":" << p_raw << ",\"parity\":true"
      << ",\"raw\":" << s_lm_raw.to_json() << ",\"fsst_fastdec\":" << s_lm_fsst.to_json()
      << ",\"dict\":" << s_lm_dict.to_json() << ",\"lex\":" << s_lm_lex.to_json() << "}"
      << ",\"groupby_16t\":{\"groups\":" << g_raw.distinct_groups << ",\"sum_cnt_sq\":" << g_raw.sum_cnt_sq << ",\"parity\":true"
      << ",\"raw_wyhash\":" << s_gb_raw.to_json() << ",\"fsst_fastdec_wyhash\":" << s_gb_fsst.to_json()
      << ",\"dict_pure\":" << s_gb_dict.to_json() << ",\"lex_pure\":" << s_gb_lex.to_json() << "}}";
    return o.str();
}

std::string run_suite_fair_wyhash_join(const Corpus& fact_c, const Corpus& dim_c,
                                       const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col rf, rd; rf.from_corpus(fact_c); rd.from_corpus(dim_c);
    LexTokCol lf = build_tok65k_col(fact_c, 65535, n_threads, 0.0);
    LexTokCol ld = build_tok65k_col(dim_c, 65535, n_threads, 0.0);
    uint32_t n1m = std::min<uint32_t>(fact_c.N, 1000000U);
    Corpus cf1m; cf1m.N = n1m;
    cf1m.offs.assign(fact_c.offs.begin(), fact_c.offs.begin() + n1m + 1U);
    cf1m.data.assign(fact_c.data.begin(), fact_c.data.begin() + fact_c.offs[n1m]);
    Raw32Col rf1m; rf1m.from_corpus(cf1m);
    FsstPhysCol fsst1m = build_fsst_phys_col(cf1m, n_threads);
    LexTokCol op1m = build_onpair16_col(cf1m, 65535, n_threads, 0.0, 16);

    std::mt19937_64 rng(20270519ULL);
    auto next_base = [&]() -> uint64_t {
        uint64_t b = (rng() % (M61 - (1ULL << 20) - 2ULL)) + (1ULL << 20);
        return b;
    };

    int reps = (fact_c.N >= 1000000U) ? 5 : 3;
    std::vector<int> ths = (n_threads > 1) ? std::vector<int>{1, n_threads} : std::vector<int>{1};
    std::ostringstream o;
    o << "{\"suite\":\"fair_wyhash_join\",\"fact_n\":" << fact_c.N << ",\"dim_n\":" << dim_c.N << ",\"runs\":{";
    for (size_t ti = 0; ti < ths.size(); ++ti) {
        int nt = ths[ti];
        if (ti > 0) o << ",";
        EquiJoinStats j1_wy, j1_p61, j1_lex, j1_rand;
        EquiJoinStats j2_wy, j2_p61, j2_lex, j2_rand;
        EquiJoinStats h_wy, h_fwy, h_flex, h_frand, h_op, h_oprand;

        auto s_j1_wy   = bench_stat([&]() { j1_wy   = raw_hash_join_wyhash(rf, rd, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, nt); }, reps);
        auto s_j1_p61  = bench_stat([&]() { j1_p61  = raw_hash_join(rf, rd, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, nt); }, reps);
        auto s_j1_lex  = bench_stat([&]() { j1_lex  = lex_homo_hash_join_rand(lf, ld, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, BASE61, nt); }, reps);
        auto s_j1_rand = bench_stat([&]() { j1_rand = lex_homo_hash_join_rand(lf, ld, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, next_base(), nt); }, reps);

        auto s_j2_wy   = bench_stat([&]() { j2_wy   = raw_hash_join_wyhash(rf, rd, nullptr, 0, true, nullptr, 0, true, nt); }, reps);
        auto s_j2_p61  = bench_stat([&]() { j2_p61  = raw_hash_join(rf, rd, nullptr, 0, true, nullptr, 0, true, nt); }, reps);
        auto s_j2_lex  = bench_stat([&]() { j2_lex  = lex_homo_hash_join_rand(lf, ld, nullptr, 0, true, nullptr, 0, true, BASE61, nt); }, reps);
        auto s_j2_rand = bench_stat([&]() { j2_rand = lex_homo_hash_join_rand(lf, ld, nullptr, 0, true, nullptr, 0, true, next_base(), nt); }, reps);

        auto s_h_wy     = bench_stat([&]() { h_wy     = raw_hash_join_wyhash(rf1m, rd, nullptr, 0, true, nullptr, 0, true, nt); }, reps);
        auto s_h_fwy    = bench_stat([&]() { h_fwy    = fsst_fastdec_hash_join_wyhash(fsst1m, rd, nt); }, reps);
        auto s_h_flex   = bench_stat([&]() { h_flex   = fsst_tok_homo_hash_join_rand(fsst1m, ld, BASE61, nt); }, reps);
        auto s_h_frand  = bench_stat([&]() { h_frand  = fsst_tok_homo_hash_join_rand(fsst1m, ld, next_base(), nt); }, reps);
        auto s_h_op     = bench_stat([&]() { h_op     = lex_homo_hash_join_rand(op1m, ld, nullptr, 0, true, nullptr, 0, true, BASE61, nt); }, reps);
        auto s_h_oprand = bench_stat([&]() { h_oprand = lex_homo_hash_join_rand(op1m, ld, nullptr, 0, true, nullptr, 0, true, next_base(), nt); }, reps);

        if (j1_wy.pairs != j1_p61.pairs || j1_wy.pairs != j1_lex.pairs || j1_wy.pairs != j1_rand.pairs ||
            j1_wy.checksum != j1_lex.checksum || j1_wy.checksum != j1_rand.checksum)
            throw std::runtime_error("JOIN1 parity mismatch!");
        if (j2_wy.pairs != j2_p61.pairs || j2_wy.pairs != j2_lex.pairs || j2_wy.pairs != j2_rand.pairs ||
            j2_wy.checksum != j2_lex.checksum || j2_wy.checksum != j2_rand.checksum)
            throw std::runtime_error("JOIN2 parity mismatch!");
        if (h_wy.pairs != h_fwy.pairs || h_wy.pairs != h_flex.pairs || h_wy.pairs != h_frand.pairs ||
            h_wy.pairs != h_op.pairs || h_wy.pairs != h_oprand.pairs ||
            h_wy.checksum != h_flex.checksum || h_wy.checksum != h_oprand.checksum)
            throw std::runtime_error("HetJoin parity mismatch!");

        o << "\"t" << nt << "\":{"
          << "\"join1_sel\":{\"pairs\":" << j1_wy.pairs << ",\"parity\":true"
          << ",\"raw_wyhash\":" << s_j1_wy.to_json() << ",\"raw_poly61\":" << s_j1_p61.to_json()
          << ",\"lex_fixed\":" << s_j1_lex.to_json() << ",\"lex_randB\":" << s_j1_rand.to_json() << "},"
          << "\"join2_full\":{\"pairs\":" << j2_wy.pairs << ",\"false_col_fixed\":" << j2_lex.false_hash_collisions
          << ",\"false_col_randB\":" << j2_rand.false_hash_collisions << ",\"parity\":true"
          << ",\"raw_wyhash\":" << s_j2_wy.to_json() << ",\"raw_poly61\":" << s_j2_p61.to_json()
          << ",\"lex_fixed\":" << s_j2_lex.to_json() << ",\"lex_randB\":" << s_j2_rand.to_json() << "},"
          << "\"het_1m\":{\"pairs\":" << h_wy.pairs << ",\"parity\":true"
          << ",\"raw_wyhash\":" << s_h_wy.to_json() << ",\"fsst_dec_wyhash\":" << s_h_fwy.to_json()
          << ",\"fsst_homo_fixed\":" << s_h_flex.to_json() << ",\"fsst_homo_randB\":" << s_h_frand.to_json()
          << ",\"onpair_homo_fixed\":" << s_h_op.to_json() << ",\"onpair_homo_randB\":" << s_h_oprand.to_json() << "}}";
    }
    o << "}}";
    return o.str();
}

Corpus make_corpus_from_vec(const std::vector<std::string>& v) {
    Corpus c; c.N = static_cast<uint32_t>(v.size());
    c.offs.resize(static_cast<size_t>(c.N) + 1, 0);
    size_t tot = 0; for (const auto& s : v) tot += s.size();
    c.data.reserve(tot);
    uint64_t pos = 0;
    for (uint32_t i = 0; i < c.N; ++i) {
        c.offs[i] = pos;
        c.data.insert(c.data.end(), v[i].begin(), v[i].end());
        pos += v[i].size();
    }
    c.offs[c.N] = pos;
    return c;
}

int run_self_test() {
    std::vector<std::string> urls, titles, dims;
    std::mt19937 rng(42);
    const char* hosts[] = {"http://a.ru/", "http://ab.ru/", "http://aba.ru/", "http://c.ru/", "http://z.ru/"};
    for (int i = 0; i < 4000; ++i) {
        std::string u = std::string(hosts[rng() % 5]) + "p" + std::to_string(rng() % 60);
        if (i % 17 == 0) u = "";
        urls.push_back(u);
        titles.push_back("Title_" + std::to_string(rng() % 100));
    }
    for (int i = 0; i < 800; ++i) dims.push_back(urls[rng() % urls.size()]);
    Corpus cu = make_corpus_from_vec(urls), ct = make_corpus_from_vec(titles), cd = make_corpus_from_vec(dims);
    std::string lo_s = "http://ab.ru/", hi_s = "http://c.ru/p9";
    std::vector<uint8_t> lo(lo_s.begin(), lo_s.end()), hi(hi_s.begin(), hi_s.end());
    (void)run_suite_fair_latemat_gb(cu, ct, lo, hi, 4);
    (void)run_suite_fair_wyhash_join(cu, cd, lo, hi, 4);
    return 0;
}

}  // namespace lex13

extern "C" {
int lex13_self_test() {
    try { return lex13::run_self_test(); }
    catch (const std::exception& e) { std::cerr << "self_test error: " << e.what() << "\n"; return 1; }
}
uint64_t lex13_abi_version() { return 20270013ULL; }
void lex13_free_str(char* p) { std::free(p); }

char* lex13_run_json(const char* suite_c, uint32_t n_cols, const uint32_t* col_n,
                     const uint64_t* const* col_offs, const uint8_t* const* col_data,
                     const char* lo_hex, const char* hi_hex, int threads) {
    try {
        std::string suite(suite_c ? suite_c : "");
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
        std::vector<lex13::Corpus> cols(n_cols);
        for (uint32_t i = 0; i < n_cols; ++i) {
            cols[i].N = col_n[i];
            cols[i].offs.assign(col_offs[i], col_offs[i] + col_n[i] + 1U);
            uint64_t nb = cols[i].offs[col_n[i]];
            if (nb > 0) cols[i].data.assign(col_data[i], col_data[i] + nb);
        }
        auto lo = parse_hex(lo_hex), hi = parse_hex(hi_hex);
        std::string out;
        if (suite == "fair_latemat_gb") out = lex13::run_suite_fair_latemat_gb(cols[0], cols[1], lo, hi, threads);
        else if (suite == "fair_wyhash_join") out = lex13::run_suite_fair_wyhash_join(cols[0], cols[1], lo, hi, threads);
        else throw std::runtime_error("Unknown suite: " + suite);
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
    if (lex13_self_test() != 0) return 1;
    std::cout << "LEX13_SELF_TEST_OK\n";
    return 0;
}
#endif
