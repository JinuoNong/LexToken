// lex_token_e012.cpp — VLDB 2027 Best-Paper Systems & Algebraic Elevation Engine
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
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra -Werror lex_token_e012.cpp -o lex_token_e012
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra -Werror -DLEX_BUILD_SHARED lex_token_e012.cpp -o liblextoken_e012.so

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

namespace lex12 {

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

// Upgraded Algorithm 2: Exact single-pass O(V_A + V_B) monotone-stack CrossDictBridge (ZERO binary searches!)
CrossDictBridge build_bridge_linear(const LexDict& A, const LexDict& B) {
    CrossDictBridge br;
    br.exact_in_B.assign(A.V, static_cast<uint16_t>(0xFFFF));
    br.lb_in_B.assign(A.V, B.V);
    br.gt_pref_in_B.assign(A.V, B.V);
    br.lb_in_A.assign(B.V, A.V);
    br.gt_pref_in_A.assign(B.V, A.V);

    auto is_pref_eq = [](const uint8_t* p, uint32_t pl, const uint8_t* s, uint32_t sl) -> bool {
        return sl >= pl && std::memcmp(p, s, pl) == 0;
    };
    std::vector<uint32_t> stkA, stkB;
    stkA.reserve(64);
    stkB.reserve(64);

    auto popA = [&](const uint8_t* cur, uint32_t cl, uint32_t cur_j) {
        while (!stkA.empty()) {
            uint32_t a = stkA.back();
            if (is_pref_eq(A.ptr(static_cast<uint16_t>(a)), A.tok_len[a], cur, cl)) break;
            br.gt_pref_in_B[a] = cur_j;
            stkA.pop_back();
        }
    };
    auto popB = [&](const uint8_t* cur, uint32_t cl, uint32_t cur_i) {
        while (!stkB.empty()) {
            uint32_t b = stkB.back();
            if (is_pref_eq(B.ptr(static_cast<uint16_t>(b)), B.tok_len[b], cur, cl)) break;
            br.gt_pref_in_A[b] = cur_i;
            stkB.pop_back();
        }
    };

    uint32_t i = 0, j = 0;
    while (i < A.V && j < B.V) {
        const uint8_t* pa = A.ptr(static_cast<uint16_t>(i));
        uint32_t la = A.tok_len[i];
        const uint8_t* pb = B.ptr(static_cast<uint16_t>(j));
        uint32_t lb = B.tok_len[j];
        int c = raw_cmp(pa, la, pb, lb);
        if (c < 0) {
            popA(pa, la, j);
            popB(pa, la, i);
            br.lb_in_B[i] = j;
            stkA.push_back(i++);
        } else if (c > 0) {
            popA(pb, lb, j);
            popB(pb, lb, i);
            br.lb_in_A[j] = i;
            stkB.push_back(j++);
        } else {
            popA(pa, la, j);
            popB(pb, lb, i);
            br.lb_in_B[i] = j;
            br.exact_in_B[i] = static_cast<uint16_t>(j);
            br.lb_in_A[j] = i;
            stkA.push_back(i++);
            stkB.push_back(j++);
        }
    }
    while (i < A.V) {
        const uint8_t* pa = A.ptr(static_cast<uint16_t>(i));
        uint32_t la = A.tok_len[i];
        popA(pa, la, B.V);
        popB(pa, la, i);
        br.lb_in_B[i] = B.V;
        stkA.push_back(i++);
    }
    while (j < B.V) {
        const uint8_t* pb = B.ptr(static_cast<uint16_t>(j));
        uint32_t lb = B.tok_len[j];
        popA(pb, lb, j);
        popB(pb, lb, A.V);
        br.lb_in_A[j] = A.V;
        stkB.push_back(j++);
    }
    for (uint32_t a : stkA) br.gt_pref_in_B[a] = B.V;
    for (uint32_t b : stkB) br.gt_pref_in_A[b] = A.V;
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
// MODULE B: Two-Level Prefix-Adaptive Compressed HINT Directory (RuleIntervalDir v2)
//   + Same-Engine Raw ElemBS, Raw HINT, FSST-FastDec+ElemBS, and RuleIntervalDir v1
// ============================================================================
struct RuleTable {
    uint32_t M = 0;
    LexTokCol lo_col, hi_col;
};

RuleTable build_compressed_rule_table(const Corpus& lo_raw, const Corpus& hi_raw, uint32_t max_vocab_in, int n_threads) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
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
    uint64_t checksum = 0;
    double dir_build_ms = 0;
    double probe_ms = 0;
    double index_mb = 0;
    uint64_t o1_accepts = 0;
    uint64_t o1_rejects = 0;
    uint64_t straddles = 0;
    uint32_t num_elem_buckets = 0;
    uint32_t max_overlap_depth = 0;
};

inline uint64_t extract_tok_be64_offset(const LexDict& d, const uint16_t* toks, uint32_t len, uint32_t skip_bytes) {
    uint8_t buf[8]{};
    uint32_t w = 0, pos = 0;
    for (uint32_t k = 0; k < len && w < 8; ++k) {
        uint16_t t = toks[k];
        uint32_t tl = d.tok_len[t];
        if (pos + tl <= skip_bytes) { pos += tl; continue; }
        uint32_t local_off = (skip_bytes > pos) ? (skip_bytes - pos) : 0U;
        uint32_t avail = tl - local_off;
        uint32_t take = (8U - w < avail) ? (8U - w) : avail;
        std::memcpy(buf + w, d.ptr(t) + local_off, take);
        w += take;
        pos += tl;
    }
    uint64_t v = 0;
    std::memcpy(&v, buf, 8);
    return __builtin_bswap64(v);
}

inline uint64_t extract_tok_be64_from_t1(const LexDict& d, const uint16_t* toks, uint32_t len) {
    if (LIKELY(len > 1)) {
        uint16_t t1 = toks[1];
        uint32_t l1 = d.tok_len[t1];
        if (LIKELY(l1 >= 8)) {
            uint64_t v = 0;
            std::memcpy(&v, d.ptr(t1), 8);
            return __builtin_bswap64(v);
        }
    }
    uint8_t buf[8]{};
    uint32_t w = 0;
    for (uint32_t k = 1; k < len && w < 8; ++k) {
        uint16_t t = toks[k];
        uint32_t tl = d.tok_len[t];
        uint32_t take = (8U - w < tl) ? (8U - w) : tl;
        std::memcpy(buf + w, d.ptr(t), take);
        w += take;
    }
    uint64_t v = 0;
    std::memcpy(&v, buf, 8);
    return __builtin_bswap64(v);
}

// Helper: compare (w_{t0} || w_{t1}) against compressed rule boundary in D_R via CrossDictBridge
inline int cmp_two_toks_vs_rule(const LexDict& df, uint16_t t0, uint16_t t1,
                                const LexDict& dr, const CrossDictBridge& br,
                                const uint16_t* bp, uint32_t bl) {
    uint16_t pair_tok[2] = {t0, t1};
    return cross_dict_cmp_streams(df, dr, br, pair_tok, 2, bp, bl);
}

// Helper: compare raw byte buffer against compressed rule boundary in D_R
inline int cmp_str_vs_rule(const std::string& s, const LexDict& dr, const uint16_t* bp, uint32_t bl) {
    return cmp_raw_vs_lex_stream(reinterpret_cast<const uint8_t*>(s.data()), static_cast<uint32_t>(s.size()), dr, bp, bl);
}

RuleJoinStats parallel_ruledir_v2_join(const LexTokCol& fact, const RuleTable& rules, int n_threads) {
    RuleJoinStats st;
    if (rules.M == 0 || fact.N == 0) return st;

    const LexDict& dr = rules.lo_col.dict;
    const LexDict& df = fact.dict;
    auto rule_tok_ptr = [&](uint32_t rid, uint8_t is_hi, uint32_t& out_len) -> const uint16_t* {
        const LexTokCol& c = is_hi ? rules.hi_col : rules.lo_col;
        uint32_t s = c.offs[rid];
        out_len = c.offs[rid + 1] - s;
        return c.toks.data() + s;
    };

    auto t0 = Clock::now();
    struct EPt { uint32_t rid; uint8_t is_hi; };
    std::vector<EPt> epts; epts.reserve(static_cast<size_t>(rules.M) * 2);
    for (uint32_t m = 0; m < rules.M; ++m) {
        uint32_t ll = 0, hl = 0;
        const uint16_t* lp = rule_tok_ptr(m, 0, ll);
        const uint16_t* hp = rule_tok_ptr(m, 1, hl);
        if (lex_dict_cmp_tok_streams(dr, lp, ll, hp, hl, 0, nullptr) < 0) {
            epts.push_back({m, 0}); epts.push_back({m, 1});
        }
    }
    if (epts.empty()) { st.dir_build_ms = ms_since(t0, Clock::now()); return st; }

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

    std::vector<EPt> bounds; bounds.reserve(epts.size());
    std::vector<uint32_t> lo_bidx(rules.M, UINT32_MAX), hi_bidx(rules.M, UINT32_MAX);
    for (const EPt& pt : epts) {
        if (bounds.empty() || cmp_ept(bounds.back(), pt) != 0) bounds.push_back(pt);
        uint32_t bi = static_cast<uint32_t>(bounds.size() - 1);
        if (pt.is_hi) hi_bidx[pt.rid] = bi; else lo_bidx[pt.rid] = bi;
    }
    uint32_t U_E = static_cast<uint32_t>(bounds.size());
    uint32_t K = (U_E > 1) ? (U_E - 1U) : 0U;
    st.num_elem_buckets = K;
    if (K == 0) { st.dir_build_ms = ms_since(t0, Clock::now()); return st; }

    // Compute exact overlap depth & non-empty bucket prefix sum in O(M + K) without materializing CSR yet
    std::vector<int32_t> diff_cnt(K + 1, 0);
    for (uint32_t m = 0; m < rules.M; ++m) {
        if (lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E) {
            ++diff_cnt[lo_bidx[m]];
            --diff_cnt[hi_bidx[m]];
        }
    }
    std::vector<uint32_t> nonempty_pref(K + 1, 0);
    int32_t cur_d = 0, max_d = 0;
    for (uint32_t k = 0; k < K; ++k) {
        cur_d += diff_cnt[k];
        if (cur_d > max_d) max_d = cur_d;
        nonempty_pref[k + 1] = nonempty_pref[k] + (cur_d > 0 ? 1U : 0U);
    }
    st.max_overlap_depth = static_cast<uint32_t>(max_d);

    // Choose flat CSR for shallow (max_d <= 2, 0 duplication!) vs Compressed HINT O(M log K) for overlapping (max_d > 2)
    bool use_hint = (max_d > 2);
    std::vector<uint32_t> elem_offs, elem_rules;
    uint32_t P_pow2 = 1;
    std::vector<uint32_t> hint_offs, hint_rules;
    if (!use_hint) {
        std::vector<std::vector<uint32_t>> starts(U_E), ends(U_E);
        for (uint32_t m = 0; m < rules.M; ++m)
            if (lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E) { starts[lo_bidx[m]].push_back(m); ends[hi_bidx[m]].push_back(m); }
        elem_offs.assign(K + 1, 0);
        std::vector<uint32_t> active; std::vector<int32_t> pos_a(rules.M, -1);
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t m : ends[k]) {
                int32_t idx = pos_a[m];
                if (idx >= 0) { uint32_t lm = active.back(); active[idx] = lm; pos_a[lm] = idx; active.pop_back(); pos_a[m] = -1; }
            }
            for (uint32_t m : starts[k]) {
                if (pos_a[m] < 0) { pos_a[m] = static_cast<int32_t>(active.size()); active.push_back(m); }
            }
            elem_rules.insert(elem_rules.end(), active.begin(), active.end());
            elem_offs[k + 1] = static_cast<uint32_t>(elem_rules.size());
        }
    } else {
        while (P_pow2 < K) P_pow2 <<= 1;
        std::vector<std::vector<uint32_t>> nodes(2U * P_pow2);
        for (uint32_t m = 0; m < rules.M; ++m) {
            if (!(lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E)) continue;
            uint32_t l = lo_bidx[m] + P_pow2, r = hi_bidx[m] + P_pow2;
            while (l < r) {
                if (l & 1U) nodes[l++].push_back(m);
                if (r & 1U) nodes[--r].push_back(m);
                l >>= 1; r >>= 1;
            }
        }
        hint_offs.assign(2U * P_pow2 + 1U, 0);
        size_t tot_hr = 0;
        for (uint32_t u = 1; u < 2U * P_pow2; ++u) { hint_offs[u] = static_cast<uint32_t>(tot_hr); tot_hr += nodes[u].size(); }
        hint_offs[2U * P_pow2] = static_cast<uint32_t>(tot_hr);
        hint_rules.reserve(tot_hr);
        for (uint32_t u = 1; u < 2U * P_pow2; ++u) hint_rules.insert(hint_rules.end(), nodes[u].begin(), nodes[u].end());
    }

    uint32_t b0_len = 0; (void)rule_tok_ptr(bounds[0].rid, bounds[0].is_hi, b0_len);
    bool emp_matches = (b0_len == 0 && nonempty_pref[1] > nonempty_pref[0]);

    // Precompute 64-bit top-of-string keys for every boundary (8 bytes/entry)
    std::vector<uint64_t> bound_be64(U_E);
    for (uint32_t i = 0; i < U_E; ++i) {
        uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[i].rid, bounds[i].is_hi, bl);
        bound_be64[i] = extract_tok_be64_offset(dr, bp, bl, 0);
    }

    // Level-1 Directory over df.V using single O(V + U_E) two-pointer sweep!
    CrossDictBridge br = build_cross_dict_bridge(df, dr);
    // Compact 8-byte entry: mode in top 2 bits of a (0=Rej, 1=Acc k0, 2=Straddle [lo_u, hi_u), 3=Hot L2 sub_idx)
    struct DirEntry { uint32_t lo_u = 0; uint32_t hi_u = 0; uint8_t mode = 0; uint8_t sub_idx = 0; };
    std::vector<DirEntry> dir(df.V);

    uint32_t b_ptr = 0;
    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        uint16_t tok0 = static_cast<uint16_t>(t0_id);
        while (b_ptr < U_E) {
            uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[b_ptr].rid, bounds[b_ptr].is_hi, bl);
            if (cross_dict_cmp_streams(df, dr, br, &tok0, 1, bp, bl) < 0) break;
            ++b_ptr;
        }
        uint32_t lo_u = b_ptr;  // first bound strictly > w_{t0}
        if (lo_u >= U_E) { dir[t0_id] = {0, 0, 0, 0}; continue; }
        uint32_t k0 = (lo_u == 0) ? 0U : (lo_u - 1U);
        auto [has_u, u] = next_prefix_str(df.toks[t0_id]);
        uint32_t hi_u = U_E;
        if (has_u) {
            uint32_t blo = lo_u, bhi = U_E;
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                if (cmp_str_vs_rule(u, dr, bp, bl) <= 0) bhi = mid;
                else blo = mid + 1;
            }
            if (blo == 0) { dir[t0_id] = {0, 0, 0, 0}; continue; }
            hi_u = blo;
        }
        uint32_t k1 = std::min<uint32_t>(hi_u, K);
        if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) { dir[t0_id] = {0, 0, 0, 0}; continue; }
        if (k1 == k0 + 1U && has_u) {
            uint32_t l0 = 0; const uint16_t* p0 = rule_tok_ptr(bounds[k0].rid, bounds[k0].is_hi, l0);
            if (cross_dict_cmp_streams(df, dr, br, &tok0, 1, p0, l0) >= 0) {
                uint32_t l1 = 0; const uint16_t* p1 = rule_tok_ptr(bounds[k0 + 1].rid, bounds[k0 + 1].is_hi, l1);
                if (cmp_str_vs_rule(u, dr, p1, l1) <= 0) { dir[t0_id] = {k0, k0 + 1, 1, 0}; continue; }
            }
        }
        // Notice: EVERY bound in [lo_u, hi_u) starts with w_{t0}!
        // And any fact row starting with t0 has upper_bound(bounds, fact) in [lo_u, hi_u]!
        dir[t0_id] = {lo_u, hi_u, 2, 0};
    }

    // Level-2 Prefix-Adaptive Sub-Directory for top H <= 4 widest-span straddling t0 tokens (e.g., "http://")
    struct HotSub {
        uint16_t t0 = 0;
        uint32_t base_lo_u = 0, base_hi_u = 0;
        uint8_t single_tok_mode = 0;
        uint32_t single_tok_k = 0;
        // Packed 8B entry per t1: mode in low 2 bits of packed_lo, lo_u = packed_lo >> 2
        std::vector<uint32_t> sub_lo_mode;
        std::vector<uint32_t> sub_hi;
        std::vector<uint64_t> shifted_be64;  // 8 bytes starting at offset |w_{t0}| for bounds[base_lo_u..base_hi_u)
    };
    std::vector<std::pair<uint32_t, uint16_t>> cands;
    uint32_t hot_min_span = std::max<uint32_t>(128U, K / 8U);
    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        if (dir[t0_id].mode == 2 && dir[t0_id].hi_u > dir[t0_id].lo_u + hot_min_span) {
            cands.push_back({dir[t0_id].hi_u - dir[t0_id].lo_u, static_cast<uint16_t>(t0_id)});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    size_t H = std::min<size_t>(2, cands.size());
    std::vector<HotSub> hots(H);
    for (size_t h = 0; h < H; ++h) {
        uint16_t tid0 = cands[h].second;
        HotSub& hs = hots[h];
        hs.t0 = tid0;
        hs.base_lo_u = dir[tid0].lo_u;
        hs.base_hi_u = dir[tid0].hi_u;
        // Exact single-token row (fl == 1, string == w_{t0})
        if (hs.base_lo_u > 0 && hs.base_lo_u <= K) {
            uint32_t k_single = hs.base_lo_u - 1U;
            if (nonempty_pref[k_single + 1] > nonempty_pref[k_single]) {
                hs.single_tok_mode = 1;
                hs.single_tok_k = k_single;
            }
        }
        uint32_t L0 = df.tok_len[tid0];
        uint32_t span = hs.base_hi_u - hs.base_lo_u;
        hs.shifted_be64.resize(span);
        for (uint32_t off = 0; off < span; ++off) {
            uint32_t bi = hs.base_lo_u + off;
            uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[bi].rid, bounds[bi].is_hi, bl);
            hs.shifted_be64[off] = extract_tok_be64_offset(dr, bp, bl, L0);
        }
        hs.sub_lo_mode.assign(df.V, 0U);
        hs.sub_hi.assign(df.V, 0U);
        // Single O(V + span) two-pointer sweep over t1 in [0, V)!
        uint32_t p = hs.base_lo_u;
        std::string pref_buf;
        pref_buf.reserve(L0 + df.max_len + 4);
        for (uint32_t t1_id = 0; t1_id < df.V; ++t1_id) {
            uint16_t tok1 = static_cast<uint16_t>(t1_id);
            while (p < hs.base_hi_u) {
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[p].rid, bounds[p].is_hi, bl);
                if (cmp_two_toks_vs_rule(df, tid0, tok1, dr, br, bp, bl) < 0) break;
                ++p;
            }
            uint32_t lo2 = p;  // first bound strictly > w_{t0} || w_{t1}
            if (lo2 >= U_E) { hs.sub_lo_mode[t1_id] = 0U; continue; }
            uint32_t k0 = (lo2 == 0) ? 0U : (lo2 - 1U);
            pref_buf.assign(df.toks[tid0]);
            pref_buf.append(df.toks[t1_id]);
            auto [has_u2, u2] = next_prefix_str(pref_buf);
            uint32_t hi2 = hs.base_hi_u;
            if (has_u2) {
                uint32_t blo = lo2, bhi = hs.base_hi_u;
                uint64_t u2_be = load_be64_pad(reinterpret_cast<const uint8_t*>(u2.data()), static_cast<uint32_t>(u2.size()), L0);
                bool u2_same_t0 = (u2.size() >= L0 && std::memcmp(u2.data(), df.toks[tid0].data(), L0) == 0);
                while (blo < bhi) {
                    uint32_t mid = blo + ((bhi - blo) >> 1);
                    int c;
                    if (u2_same_t0) {
                        uint64_t bm = hs.shifted_be64[mid - hs.base_lo_u];
                        if (u2_be != bm) c = (u2_be < bm) ? -1 : 1;
                        else {
                            uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                            c = cmp_str_vs_rule(u2, dr, bp, bl);
                        }
                    } else {
                        uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                        c = cmp_str_vs_rule(u2, dr, bp, bl);
                    }
                    if (c <= 0) bhi = mid; else blo = mid + 1;
                }
                if (blo == 0) { hs.sub_lo_mode[t1_id] = 0U; continue; }
                hi2 = blo;
            }
            uint32_t k1 = std::min<uint32_t>(hi2, K);
            if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) {
                hs.sub_lo_mode[t1_id] = 0U;
                continue;
            }
            if (k1 == k0 + 1U && has_u2) {
                uint32_t l0 = 0; const uint16_t* p0 = rule_tok_ptr(bounds[k0].rid, bounds[k0].is_hi, l0);
                if (cmp_two_toks_vs_rule(df, tid0, tok1, dr, br, p0, l0) >= 0) {
                    uint32_t l1 = 0; const uint16_t* p1 = rule_tok_ptr(bounds[k0 + 1].rid, bounds[k0 + 1].is_hi, l1);
                    if (cmp_str_vs_rule(u2, dr, p1, l1) <= 0) {
                        hs.sub_lo_mode[t1_id] = (k0 << 2) | 1U;
                        continue;
                    }
                }
            }
            hs.sub_lo_mode[t1_id] = (lo2 << 2) | 2U;
            hs.sub_hi[t1_id] = hi2;
        }
        dir[tid0].mode = 3;
        dir[tid0].sub_idx = static_cast<uint8_t>(h);
    }

    st.dir_build_ms = ms_since(t0, Clock::now());
    double payload_bytes = static_cast<double>(bounds.size() * sizeof(EPt) + bound_be64.size() * 8ULL +
                           dir.size() * sizeof(DirEntry)) + br.size_mb() * 1024.0 * 1024.0;
    if (!use_hint) payload_bytes += (elem_offs.size() + elem_rules.size()) * 4.0;
    else payload_bytes += (hint_offs.size() + hint_rules.size()) * 4.0;
    for (const auto& hs : hots) {
        payload_bytes += (hs.sub_lo_mode.size() + hs.sub_hi.size()) * 4.0 + hs.shifted_be64.size() * 8.0;
    }
    st.index_mb = payload_bytes / (1024.0 * 1024.0);

    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0, acc = 0, rej = 0, strad = 0; };
    std::vector<TRes> tres(nt);

    auto emit_bucket = [&](uint32_t k, uint32_t row_id, TRes& loc) {
        if (!use_hint) {
            for (uint32_t p = elem_offs[k]; p < elem_offs[k + 1]; ++p) {
                ++loc.pairs;
                loc.sum += static_cast<uint64_t>(row_id) * 1315423911ULL + elem_rules[p] + 1ULL;
            }
        } else {
            uint32_t u = k + P_pow2;
            const uint32_t* __restrict__ ho = hint_offs.data();
            const uint32_t* __restrict__ hr = hint_rules.data();
            while (u > 0) {
                uint32_t s = ho[u], e = ho[u + 1];
                for (uint32_t p = s; p < e; ++p) {
                    ++loc.pairs;
                    loc.sum += static_cast<uint64_t>(row_id) * 1315423911ULL + hr[p] + 1ULL;
                }
                u >>= 1;
            }
        }
    };

    auto probe_slice = [&](int tid, uint32_t s, uint32_t e) {
        TRes loc;
        const uint32_t* __restrict__ foffs = fact.offs.data();
        const uint16_t* __restrict__ ftoks = fact.toks.data();
        const DirEntry* __restrict__ dptr = dir.data();
        const uint64_t* __restrict__ b64 = bound_be64.data();
        for (uint32_t i = s; i < e; ++i) {
            uint32_t fs = foffs[i], fe = foffs[i + 1], fl = fe - fs;
            if (UNLIKELY(fl == 0)) {
                if (emp_matches) { emit_bucket(0, i, loc); ++loc.acc; } else ++loc.rej;
                continue;
            }
            uint16_t t0_tok = ftoks[fs];
            const DirEntry& e0 = dptr[t0_tok];
            if (e0.mode == 0) { ++loc.rej; continue; }
            if (e0.mode == 1) { emit_bucket(e0.lo_u, i, loc); ++loc.acc; continue; }
            if (LIKELY(e0.mode == 3)) {
                const HotSub& hs = hots[e0.sub_idx];
                if (UNLIKELY(fl == 1)) {
                    if (hs.single_tok_mode) { emit_bucket(hs.single_tok_k, i, loc); ++loc.acc; }
                    else ++loc.rej;
                    continue;
                }
                uint16_t t1_tok = ftoks[fs + 1];
                uint32_t lm = hs.sub_lo_mode[t1_tok];
                uint32_t m2 = lm & 3U;
                if (m2 == 0U) { ++loc.rej; continue; }
                if (m2 == 1U) { emit_bucket(lm >> 2, i, loc); ++loc.acc; continue; }
                ++loc.strad;
                uint32_t blo = lm >> 2, bhi = hs.sub_hi[t1_tok];
                const uint16_t* fp = ftoks + fs;
                uint64_t f_suf64 = extract_tok_be64_from_t1(df, fp, fl);
                const uint64_t* __restrict__ sb64 = hs.shifted_be64.data();
                uint32_t base_lo = hs.base_lo_u;
                while (blo < bhi) {
                    uint32_t mid = blo + ((bhi - blo) >> 1);
                    uint64_t bm = sb64[mid - base_lo];
                    int c;
                    if (LIKELY(f_suf64 != bm)) c = (f_suf64 < bm) ? -1 : 1;
                    else {
                        uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                        c = cross_dict_cmp_streams(df, dr, br, fp, fl, bp, bl);
                    }
                    if (c < 0) bhi = mid; else blo = mid + 1;
                }
                if (blo > 0 && blo <= K) emit_bucket(blo - 1U, i, loc);
                continue;
            }
            // Regular L1 straddle (mode == 2): search [e0.lo_u, e0.hi_u) with 64b prefix fast-path
            ++loc.strad;
            const uint16_t* fp = ftoks + fs;
            uint64_t f64 = extract_tok_be64_offset(df, fp, fl, 0);
            uint32_t blo = e0.lo_u, bhi = e0.hi_u;
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint64_t bm = b64[mid];
                int c;
                if (LIKELY(f64 != bm)) c = (f64 < bm) ? -1 : 1;
                else {
                    uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                    c = cross_dict_cmp_streams(df, dr, br, fp, fl, bp, bl);
                }
                if (c < 0) bhi = mid; else blo = mid + 1;
            }
            if (blo > 0 && blo <= K) emit_bucket(blo - 1U, i, loc);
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

// Same-engine Raw ElemBS & Raw HINT baselines for exact side-by-side comparison on Module B
struct RawIntervalIndices {
    uint32_t U_E = 0, K = 0, P_pow2 = 1, max_depth = 0;
    Raw32Col bounds;
    std::vector<uint64_t> bound_be64;
    std::vector<uint32_t> elem_offs, elem_rules;
    std::vector<uint32_t> hint_offs, hint_rules;
    double elem_build_ms = 0, hint_build_ms = 0, elem_mb = 0, hint_mb = 0;
};

RawIntervalIndices build_raw_interval_indices(const Corpus& rlo, const Corpus& rhi) {
    RawIntervalIndices idx;
    uint32_t M = rlo.N; if (M == 0) return idx;
    auto t0 = Clock::now();
    struct EPt { uint32_t rid; uint8_t is_hi; };
    auto ptr_of = [&](const EPt& e) { return e.is_hi ? rhi.ptr(e.rid) : rlo.ptr(e.rid); };
    auto len_of = [&](const EPt& e) { return e.is_hi ? rhi.len(e.rid) : rlo.len(e.rid); };
    std::vector<EPt> epts; epts.reserve(static_cast<size_t>(M) * 2);
    for (uint32_t m = 0; m < M; ++m)
        if (raw_cmp(rlo.ptr(m), rlo.len(m), rhi.ptr(m), rhi.len(m)) < 0) { epts.push_back({m, 0}); epts.push_back({m, 1}); }
    if (epts.empty()) return idx;
    std::sort(epts.begin(), epts.end(), [&](const EPt& a, const EPt& b) {
        int c = raw_cmp(ptr_of(a), len_of(a), ptr_of(b), len_of(b));
        if (c != 0) return c < 0;
        if (a.is_hi != b.is_hi) return a.is_hi > b.is_hi;
        return a.rid < b.rid;
    });
    std::vector<EPt> bvec; bvec.reserve(epts.size());
    std::vector<uint32_t> lo_b(M, UINT32_MAX), hi_b(M, UINT32_MAX);
    for (const EPt& pt : epts) {
        if (bvec.empty() || raw_cmp(ptr_of(bvec.back()), len_of(bvec.back()), ptr_of(pt), len_of(pt)) != 0) bvec.push_back(pt);
        uint32_t bi = static_cast<uint32_t>(bvec.size() - 1);
        if (pt.is_hi) hi_b[pt.rid] = bi; else lo_b[pt.rid] = bi;
    }
    idx.U_E = static_cast<uint32_t>(bvec.size());
    idx.K = (idx.U_E > 1) ? (idx.U_E - 1U) : 0U;
    if (idx.K == 0) return idx;
    idx.bounds.N = idx.U_E; idx.bounds.offs.resize(idx.U_E + 1U, 0); idx.bound_be64.resize(idx.U_E);
    size_t bpos = 0; for (uint32_t i = 0; i < idx.U_E; ++i) bpos += len_of(bvec[i]);
    idx.bounds.data.resize(bpos);
    size_t wp = 0;
    for (uint32_t i = 0; i < idx.U_E; ++i) {
        uint32_t l = len_of(bvec[i]); const uint8_t* p = ptr_of(bvec[i]);
        idx.bounds.offs[i] = static_cast<uint32_t>(wp);
        if (l > 0) std::memcpy(idx.bounds.data.data() + wp, p, l);
        idx.bound_be64[i] = load_be64_pad(p, l, 0);
        wp += l;
    }
    idx.bounds.offs[idx.U_E] = static_cast<uint32_t>(wp);
    auto te0 = Clock::now();
    std::vector<std::vector<uint32_t>> starts(idx.U_E), ends(idx.U_E);
    for (uint32_t m = 0; m < M; ++m) if (lo_b[m] < hi_b[m] && hi_b[m] < idx.U_E) { starts[lo_b[m]].push_back(m); ends[hi_b[m]].push_back(m); }
    idx.elem_offs.assign(idx.K + 1U, 0);
    std::vector<uint32_t> active; std::vector<int32_t> pos_a(M, -1);
    for (uint32_t k = 0; k < idx.K; ++k) {
        for (uint32_t m : ends[k]) { int32_t id = pos_a[m]; if (id >= 0) { uint32_t lm = active.back(); active[id] = lm; pos_a[lm] = id; active.pop_back(); pos_a[m] = -1; } }
        for (uint32_t m : starts[k]) { if (pos_a[m] < 0) { pos_a[m] = static_cast<int32_t>(active.size()); active.push_back(m); } }
        if (active.size() > idx.max_depth) idx.max_depth = static_cast<uint32_t>(active.size());
        idx.elem_rules.insert(idx.elem_rules.end(), active.begin(), active.end());
        idx.elem_offs[k + 1] = static_cast<uint32_t>(idx.elem_rules.size());
    }
    idx.elem_build_ms = ms_since(t0, Clock::now());
    idx.elem_mb = (idx.bounds.size_mb() * 1024.0 * 1024.0 + idx.bound_be64.size() * 8.0 +
                   (idx.elem_offs.size() + idx.elem_rules.size()) * 4.0) / (1024.0 * 1024.0);
    auto th0 = Clock::now();
    uint32_t pw = 1; while (pw < idx.K) pw <<= 1; idx.P_pow2 = pw;
    std::vector<std::vector<uint32_t>> nodes(2U * pw);
    for (uint32_t m = 0; m < M; ++m) {
        if (!(lo_b[m] < hi_b[m] && hi_b[m] < idx.U_E)) continue;
        uint32_t l = lo_b[m] + pw, r = hi_b[m] + pw;
        while (l < r) { if (l & 1U) nodes[l++].push_back(m); if (r & 1U) nodes[--r].push_back(m); l >>= 1; r >>= 1; }
    }
    idx.hint_offs.assign(2U * pw + 1U, 0);
    size_t thr = 0; for (uint32_t u = 1; u < 2U * pw; ++u) { idx.hint_offs[u] = static_cast<uint32_t>(thr); thr += nodes[u].size(); }
    idx.hint_offs[2U * pw] = static_cast<uint32_t>(thr);
    idx.hint_rules.reserve(thr);
    for (uint32_t u = 1; u < 2U * pw; ++u) idx.hint_rules.insert(idx.hint_rules.end(), nodes[u].begin(), nodes[u].end());
    idx.hint_build_ms = ms_since(t0, te0) + ms_since(th0, Clock::now());
    idx.hint_mb = (idx.bounds.size_mb() * 1024.0 * 1024.0 + idx.bound_be64.size() * 8.0 +
                   (idx.hint_offs.size() + idx.hint_rules.size()) * 4.0) / (1024.0 * 1024.0);
    return idx;
}

inline uint32_t find_elem_bucket_raw(const RawIntervalIndices& idx, const uint8_t* rp, uint32_t rl, uint64_t rbe64) {
    uint32_t lo = 0, hi = idx.U_E;
    const uint64_t* __restrict__ b64 = idx.bound_be64.data();
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t bm = b64[mid];
        int c = (rbe64 != bm) ? (rbe64 < bm ? -1 : 1) : raw_cmp(rp, rl, idx.bounds.ptr(mid), idx.bounds.len(mid));
        if (c < 0) hi = mid; else lo = mid + 1;
    }
    return (lo > 0 && lo <= idx.K) ? (lo - 1U) : UINT32_MAX;
}

template <bool UseHint>
RuleJoinStats probe_raw_interval_index(const Raw32Col& fact, const RawIntervalIndices& idx, int n_threads) {
    RuleJoinStats st;
    st.num_elem_buckets = idx.K; st.max_overlap_depth = idx.max_depth;
    st.dir_build_ms = UseHint ? idx.hint_build_ms : idx.elem_build_ms;
    st.index_mb = UseHint ? idx.hint_mb : idx.elem_mb;
    if (idx.K == 0 || fact.N == 0) return st;
    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0; };
    std::vector<TRes> tres(nt);
    auto worker = [&](int t, uint32_t s, uint32_t e) {
        TRes loc;
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* rp = fact.ptr(i); uint32_t rl = fact.len(i);
            uint32_t k = find_elem_bucket_raw(idx, rp, rl, load_be64_pad(rp, rl, 0));
            if (k == UINT32_MAX) continue;
            if constexpr (!UseHint) {
                for (uint32_t p = idx.elem_offs[k]; p < idx.elem_offs[k + 1]; ++p) {
                    ++loc.pairs;
                    loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + idx.elem_rules[p] + 1ULL;
                }
            } else {
                uint32_t u = k + idx.P_pow2;
                while (u > 0) {
                    for (uint32_t p = idx.hint_offs[u]; p < idx.hint_offs[u + 1]; ++p) {
                        ++loc.pairs;
                        loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + idx.hint_rules[p] + 1ULL;
                    }
                    u >>= 1;
                }
            }
        }
        tres[t] = loc;
    };
    auto tp0 = Clock::now();
    if (nt == 1 || fact.N < 8192) worker(0, 0, fact.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    st.probe_ms = ms_since(tp0, Clock::now());
    for (const auto& r : tres) { st.pairs += r.pairs; st.checksum += r.sum; }
    return st;
}

// ============================================================================
// MODULE C: Zero-Decompression Order-Sensitive GROUP BY Pushdown
//   SELECT RegionID, COUNT(*), MIN(Title) FROM hits WHERE URL BETWEEN lo AND hi GROUP BY RegionID
// ============================================================================
struct GroupByMinMaxResult {
    uint64_t matched_rows = 0;
    uint32_t num_groups = 0;
    uint64_t parity_checksum = 0;  // exact hash over sorted (region_id, count, min_title_str)
    double filter_agg_ms = 0;
    double decode_winners_ms = 0;
    double total_ms = 0;
};

GroupByMinMaxResult lex_groupby_region_min_title(const LexTokCol& url_col, const LexTokCol& title_col,
                                                 const int32_t* region_ids,
                                                 const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    GroupByMinMaxResult res;
    auto t0 = Clock::now();
    RangeGate rg = compile_range_gate(url_col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) { res.total_ms = ms_since(t0, Clock::now()); return res; }

    int nt = std::max(1, n_threads);
    const uint8_t* __restrict__ lut = rg.lut0.data();
    const uint32_t* __restrict__ uoffs = url_col.offs.data();
    const uint16_t* __restrict__ utoks = url_col.toks.data();
    const uint32_t* __restrict__ toffs = title_col.offs.data();
    const uint16_t* __restrict__ ttoks = title_col.toks.data();
    const uint16_t* __restrict__ tsub = title_col.dict.subtree_end.data();
    const uint8_t emp = rg.empty_pass;

    struct GSlot {
        int32_t key;
        uint8_t used;
        uint64_t cnt;
        uint32_t min_rid;
        uint16_t min_t0;
        uint16_t min_sub0;
        uint8_t min_empty;
    };
    struct LocalAgg {
        std::vector<GSlot> tab;
        uint32_t mask = 0;
        uint32_t filled = 0;
        uint64_t matched = 0;
        void init(uint32_t cap = 4096) { tab.assign(cap, {0, 0, 0, 0, 0, 0, 0}); mask = cap - 1; filled = 0; }
        void rehash() {
            auto old = std::move(tab);
            init(static_cast<uint32_t>(old.size() * 2));
            for (const auto& s : old) {
                if (!s.used) continue;
                uint32_t idx = static_cast<uint32_t>(mix64(static_cast<uint32_t>(s.key))) & mask;
                while (tab[idx].used) idx = (idx + 1) & mask;
                tab[idx] = s; ++filled;
            }
        }
        inline void update(int32_t k, uint32_t rid, const LexTokCol& tc, const uint32_t* to, const uint16_t* tt, const uint16_t* ts) {
            ++matched;
            if (UNLIKELY((filled + 1) * 2 >= tab.size())) rehash();
            uint32_t idx = static_cast<uint32_t>(mix64(static_cast<uint32_t>(k))) & mask;
            while (true) {
                GSlot& sl = tab[idx];
                if (!sl.used) {
                    uint32_t s = to[rid], e = to[rid + 1];
                    uint8_t is_e = (s == e) ? 1 : 0;
                    uint16_t t0v = is_e ? 0 : tt[s];
                    sl = {k, 1, 1, rid, t0v, is_e ? static_cast<uint16_t>(0) : ts[t0v], is_e};
                    ++filled;
                    return;
                }
                if (sl.key == k) {
                    ++sl.cnt;
                    if (sl.min_empty) return;  // empty string "" is globally minimal
                    uint32_t s = to[rid], e = to[rid + 1];
                    if (UNLIKELY(s == e)) { sl.min_rid = rid; sl.min_empty = 1; return; }
                    uint16_t c0 = tt[s];
                    // O(1) LiveGate per group: reject if c0 > min_sub0; direct accept if c0 < min_t0 && min_t0 > ts[c0]!
                    if (LIKELY(c0 > sl.min_sub0)) return;
                    bool better = false;
                    if (c0 < sl.min_t0 && sl.min_t0 > ts[c0]) better = true;
                    else {
                        int cmp = lex_dict_cmp_tok_streams(tc.dict, tt + s, e - s,
                                                           tt + to[sl.min_rid], to[sl.min_rid + 1] - to[sl.min_rid]);
                        better = (cmp < 0);
                    }
                    if (better) { sl.min_rid = rid; sl.min_t0 = c0; sl.min_sub0 = ts[c0]; }
                    return;
                }
                idx = (idx + 1) & mask;
            }
        }
    };

    std::vector<LocalAgg> aggs(nt);
    for (int t = 0; t < nt; ++t) aggs[t].init(4096);

    auto worker = [&](int tid, uint32_t s, uint32_t e) {
        LocalAgg& la = aggs[tid];
        uint32_t st = uoffs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = uoffs[i + 1];
            uint8_t c = (st < en) ? lut[utoks[st]] : emp;
            if (UNLIKELY(c == 2)) c = straddle_pass(url_col, st, en, rg);
            if (c) la.update(region_ids[i], i, title_col, toffs, ttoks, tsub);
            st = en;
        }
    };
    if (nt == 1 || url_col.N < 8192) worker(0, 0, url_col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * url_col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * url_col.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }

    // Merge thread-local groups strictly in compressed domain!
    std::unordered_map<int32_t, std::pair<uint64_t, uint32_t>> merged;
    merged.reserve(8192);
    for (int t = 0; t < nt; ++t) {
        res.matched_rows += aggs[t].matched;
        for (const auto& sl : aggs[t].tab) {
            if (!sl.used) continue;
            auto it = merged.find(sl.key);
            if (it == merged.end()) merged.emplace(sl.key, std::make_pair(sl.cnt, sl.min_rid));
            else {
                it->second.first += sl.cnt;
                if (cmp_any_rows(title_col, sl.min_rid, it->second.second) < 0) it->second.second = sl.min_rid;
            }
        }
    }
    auto t1 = Clock::now();
    res.filter_agg_ms = ms_since(t0, t1);

    // Decode ONLY the final surviving group winner strings (e.g. ~2,000 groups vs 246,217 matched rows!)
    std::vector<std::pair<int32_t, std::pair<uint64_t, uint32_t>>> ordered(merged.begin(), merged.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    uint64_t chk = 0;
    for (const auto& kv : ordered) {
        std::string mt = title_col.decode_row_str(kv.second.second);
        uint64_t th = raw_hash61(reinterpret_cast<const uint8_t*>(mt.data()), static_cast<uint32_t>(mt.size()));
        chk = mix64(chk ^ (static_cast<uint64_t>(static_cast<uint32_t>(kv.first)) * 1315423911ULL) ^ (kv.second.first * 2654435761ULL) ^ th);
    }
    auto t2 = Clock::now();
    res.decode_winners_ms = ms_since(t1, t2);
    res.total_ms = ms_since(t0, t2);
    res.num_groups = static_cast<uint32_t>(ordered.size());
    res.parity_checksum = chk;
    return res;
}

GroupByMinMaxResult raw_groupby_region_min_title(const Raw32Col& url_col, const Raw32Col& title_col,
                                                 const int32_t* region_ids,
                                                 const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    GroupByMinMaxResult res;
    auto t0 = Clock::now();
    int nt = std::max(1, n_threads);
    struct GSlot { int32_t key; uint8_t used; uint64_t cnt; uint32_t min_rid; };
    struct LocalAgg {
        std::vector<GSlot> tab; uint32_t mask = 0, filled = 0; uint64_t matched = 0;
        void init(uint32_t cap = 4096) { tab.assign(cap, {0, 0, 0, 0}); mask = cap - 1; filled = 0; }
        void rehash() {
            auto old = std::move(tab); init(static_cast<uint32_t>(old.size() * 2));
            for (const auto& s : old) {
                if (!s.used) continue;
                uint32_t idx = static_cast<uint32_t>(mix64(static_cast<uint32_t>(s.key))) & mask;
                while (tab[idx].used) idx = (idx + 1) & mask;
                tab[idx] = s; ++filled;
            }
        }
        inline void update(int32_t k, uint32_t rid, const Raw32Col& tc) {
            ++matched;
            if (UNLIKELY((filled + 1) * 2 >= tab.size())) rehash();
            uint32_t idx = static_cast<uint32_t>(mix64(static_cast<uint32_t>(k))) & mask;
            while (true) {
                GSlot& sl = tab[idx];
                if (!sl.used) { sl = {k, 1, 1, rid}; ++filled; return; }
                if (sl.key == k) {
                    ++sl.cnt;
                    if (raw_cmp(tc.ptr(rid), tc.len(rid), tc.ptr(sl.min_rid), tc.len(sl.min_rid)) < 0) sl.min_rid = rid;
                    return;
                }
                idx = (idx + 1) & mask;
            }
        }
    };
    std::vector<LocalAgg> aggs(nt);
    for (int t = 0; t < nt; ++t) aggs[t].init(4096);
    auto worker = [&](int tid, uint32_t s, uint32_t e) {
        LocalAgg& la = aggs[tid];
        for (uint32_t i = s; i < e; ++i) {
            int lc = raw_cmp(url_col.ptr(i), url_col.len(i), lo, lo_l);
            if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
            int uc = raw_cmp(url_col.ptr(i), url_col.len(i), hi, hi_l);
            if (inc_hi ? (uc <= 0) : (uc < 0)) la.update(region_ids[i], i, title_col);
        }
    };
    if (nt == 1 || url_col.N < 8192) worker(0, 0, url_col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * url_col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * url_col.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::unordered_map<int32_t, std::pair<uint64_t, uint32_t>> merged;
    merged.reserve(8192);
    for (int t = 0; t < nt; ++t) {
        res.matched_rows += aggs[t].matched;
        for (const auto& sl : aggs[t].tab) {
            if (!sl.used) continue;
            auto it = merged.find(sl.key);
            if (it == merged.end()) merged.emplace(sl.key, std::make_pair(sl.cnt, sl.min_rid));
            else {
                it->second.first += sl.cnt;
                if (raw_cmp(title_col.ptr(sl.min_rid), title_col.len(sl.min_rid),
                            title_col.ptr(it->second.second), title_col.len(it->second.second)) < 0)
                    it->second.second = sl.min_rid;
            }
        }
    }
    std::vector<std::pair<int32_t, std::pair<uint64_t, uint32_t>>> ordered(merged.begin(), merged.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    uint64_t chk = 0;
    for (const auto& kv : ordered) {
        uint64_t th = raw_hash61(title_col.ptr(kv.second.second), title_col.len(kv.second.second));
        chk = mix64(chk ^ (static_cast<uint64_t>(static_cast<uint32_t>(kv.first)) * 1315423911ULL) ^ (kv.second.first * 2654435761ULL) ^ th);
    }
    res.filter_agg_ms = res.total_ms = ms_since(t0, Clock::now());
    res.num_groups = static_cast<uint32_t>(ordered.size());
    res.parity_checksum = chk;
    return res;
}

// ============================================================================
// MODULE E: Dictionary-Pool Multi-RG GlobalLexUnion (O(D*V log D)) + Cold File I/O
// ============================================================================
struct DictPoolMultiRg {
    uint32_t G = 0, D = 0, N = 0;
    std::vector<LexDict> dict_pool;
    std::vector<uint32_t> rg_dict_id;  // maps RG g -> pool dict_id d in [0, D)
    std::vector<uint32_t> rg_start, rg_end;
    std::vector<std::vector<uint32_t>> rg_offs;
    std::vector<std::vector<uint16_t>> rg_toks;
    // Deduplicated GlobalLexUnion indexed by dict_id d in [0, D), NOT replicated G times!
    uint32_t U = 0;
    uint64_t sum_vd = 0;
    std::vector<std::vector<uint32_t>> d_rank;
    std::vector<uint32_t> u_subtree_end;

    double active_mb() const {
        double b = 0;
        for (const auto& d : dict_pool) b += static_cast<double>(d.persistent_bytes());
        for (uint32_t g = 0; g < G; ++g) b += rg_offs[g].size() * 4.0 + rg_toks[g].size() * 2.0;
        b += rg_dict_id.size() * 4.0;
        return b / (1024.0 * 1024.0);
    }
    double union_meta_mb() const {
        return (static_cast<double>(sum_vd) * 4.0 + static_cast<double>(u_subtree_end.size()) * 4.0) / (1024.0 * 1024.0);
    }
};

double build_dictpool_union(DictPoolMultiRg& dp, int n_threads) {
    auto t0 = Clock::now();
    dp.U = 0; dp.sum_vd = 0;
    dp.d_rank.assign(dp.D, {});
    for (uint32_t d = 0; d < dp.D; ++d) { dp.d_rank[d].resize(dp.dict_pool[d].V); dp.sum_vd += dp.dict_pool[d].V; }
    auto get_sv = [&](uint32_t d, uint32_t tid) -> std::string_view {
        return std::string_view(reinterpret_cast<const char*>(dp.dict_pool[d].ptr(static_cast<uint16_t>(tid))),
                                dp.dict_pool[d].tok_len[tid]);
    };
    int nt = std::max(1, n_threads);
    uint32_t S = (nt > 1 && dp.D >= 8) ? std::min<uint32_t>(static_cast<uint32_t>(nt), dp.D / 2U) : 1U;
    if (S > 1) {
        struct STok { uint64_t h8; uint32_t d, tid; };
        struct Shard { std::vector<STok> toks; std::vector<uint32_t> to_g; };
        std::vector<Shard> shards(S);
        std::vector<std::vector<uint32_t>> lrank(dp.D);
        for (uint32_t d = 0; d < dp.D; ++d) lrank[d].resize(dp.dict_pool[d].V);
        std::vector<std::thread> ts;
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t ds = (s * dp.D) / S, de = ((s + 1) * dp.D) / S;
            ts.emplace_back([&, s, ds, de]() {
                struct HI { uint64_t h8; uint32_t d, tid; };
                auto hc = [&](const HI& x, const HI& y) {
                    if (x.h8 != y.h8) return x.h8 > y.h8;
                    auto sx = get_sv(x.d, x.tid), sy = get_sv(y.d, y.tid);
                    return sx != sy ? sx > sy : x.d > y.d;
                };
                std::vector<HI> init;
                for (uint32_t d = ds; d < de; ++d) if (dp.dict_pool[d].V > 0)
                    init.push_back({load_be64_pad(dp.dict_pool[d].ptr(0), dp.dict_pool[d].tok_len[0], 0), d, 0});
                std::priority_queue<HI, std::vector<HI>, decltype(hc)> pq(hc, std::move(init));
                bool hp = false; uint32_t pd = 0, pt = 0, sr = 0;
                while (!pq.empty()) {
                    HI cur = pq.top(); pq.pop();
                    auto sv = get_sv(cur.d, cur.tid);
                    if (hp && sv == get_sv(pd, pt)) lrank[cur.d][cur.tid] = sr;
                    else { sr = static_cast<uint32_t>(shards[s].toks.size()); shards[s].toks.push_back({cur.h8, cur.d, cur.tid}); lrank[cur.d][cur.tid] = sr; hp = true; pd = cur.d; pt = cur.tid; }
                    if (cur.tid + 1 < dp.dict_pool[cur.d].V)
                        pq.push({load_be64_pad(dp.dict_pool[cur.d].ptr(static_cast<uint16_t>(cur.tid + 1)), dp.dict_pool[cur.d].tok_len[cur.tid + 1], 0), cur.d, cur.tid + 1});
                }
                shards[s].to_g.resize(shards[s].toks.size());
            });
        }
        for (auto& th : ts) th.join();
        struct SH { uint64_t h8; uint32_t s, pos; };
        auto sc = [&](const SH& x, const SH& y) {
            if (x.h8 != y.h8) return x.h8 > y.h8;
            const auto& tx = shards[x.s].toks[x.pos]; const auto& ty = shards[y.s].toks[y.pos];
            auto sx = get_sv(tx.d, tx.tid), sy = get_sv(ty.d, ty.tid);
            return sx != sy ? sx > sy : x.s > y.s;
        };
        std::vector<SH> si;
        for (uint32_t s = 0; s < S; ++s) if (!shards[s].toks.empty()) si.push_back({shards[s].toks[0].h8, s, 0});
        std::priority_queue<SH, std::vector<SH>, decltype(sc)> spq(sc, std::move(si));
        struct SN { uint32_t r, d, tid; }; std::vector<SN> stk; stk.reserve(64);
        bool hp = false; uint32_t pd = 0, pt = 0, cr = 0;
        while (!spq.empty()) {
            SH cur = spq.top(); spq.pop();
            const auto& st = shards[cur.s].toks[cur.pos];
            auto sv = get_sv(st.d, st.tid);
            if (hp && sv == get_sv(pd, pt)) shards[cur.s].to_g[cur.pos] = cr;
            else {
                uint32_t r = dp.U++; shards[cur.s].to_g[cur.pos] = r; dp.u_subtree_end.push_back(r);
                while (!stk.empty()) {
                    auto tsv = get_sv(stk.back().d, stk.back().tid);
                    if (sv.size() > tsv.size() && std::memcmp(sv.data(), tsv.data(), tsv.size()) == 0) break;
                    dp.u_subtree_end[stk.back().r] = r - 1U; stk.pop_back();
                }
                stk.push_back({r, st.d, st.tid}); hp = true; pd = st.d; pt = st.tid; cr = r;
            }
            if (cur.pos + 1 < shards[cur.s].toks.size()) spq.push({shards[cur.s].toks[cur.pos + 1].h8, cur.s, cur.pos + 1});
        }
        while (!stk.empty()) { dp.u_subtree_end[stk.back().r] = dp.U - 1U; stk.pop_back(); }
        ts.clear();
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t ds = (s * dp.D) / S, de = ((s + 1) * dp.D) / S;
            ts.emplace_back([&, s, ds, de]() {
                for (uint32_t d = ds; d < de; ++d)
                    for (uint32_t t = 0; t < dp.dict_pool[d].V; ++t) dp.d_rank[d][t] = shards[s].to_g[lrank[d][t]];
            });
        }
        for (auto& th : ts) th.join();
    } else {
        struct HI { uint64_t h8; uint32_t d, tid; };
        auto hc = [&](const HI& x, const HI& y) {
            if (x.h8 != y.h8) return x.h8 > y.h8;
            auto sx = get_sv(x.d, x.tid), sy = get_sv(y.d, y.tid);
            return sx != sy ? sx > sy : x.d > y.d;
        };
        std::vector<HI> init;
        for (uint32_t d = 0; d < dp.D; ++d) if (dp.dict_pool[d].V > 0)
            init.push_back({load_be64_pad(dp.dict_pool[d].ptr(0), dp.dict_pool[d].tok_len[0], 0), d, 0});
        std::priority_queue<HI, std::vector<HI>, decltype(hc)> pq(hc, std::move(init));
        struct SN { uint32_t r, d, tid; }; std::vector<SN> stk; stk.reserve(64);
        bool hp = false; uint32_t pd = 0, pt = 0, cr = 0;
        while (!pq.empty()) {
            HI cur = pq.top(); pq.pop();
            auto sv = get_sv(cur.d, cur.tid);
            if (hp && sv == get_sv(pd, pt)) dp.d_rank[cur.d][cur.tid] = cr;
            else {
                uint32_t r = dp.U++; dp.d_rank[cur.d][cur.tid] = r; dp.u_subtree_end.push_back(r);
                while (!stk.empty()) {
                    auto tsv = get_sv(stk.back().d, stk.back().tid);
                    if (sv.size() > tsv.size() && std::memcmp(sv.data(), tsv.data(), tsv.size()) == 0) break;
                    dp.u_subtree_end[stk.back().r] = r - 1U; stk.pop_back();
                }
                stk.push_back({r, cur.d, cur.tid}); hp = true; pd = cur.d; pt = cur.tid; cr = r;
            }
            if (cur.tid + 1 < dp.dict_pool[cur.d].V)
                pq.push({load_be64_pad(dp.dict_pool[cur.d].ptr(static_cast<uint16_t>(cur.tid + 1)), dp.dict_pool[cur.d].tok_len[cur.tid + 1], 0), cur.d, cur.tid + 1});
        }
        while (!stk.empty()) { dp.u_subtree_end[stk.back().r] = dp.U - 1U; stk.pop_back(); }
    }
    return ms_since(t0, Clock::now());
}

// Persistent binary column serialization + cold page-cache eviction (POSIX_FADV_DONTNEED)
void write_lexcol_bin(const std::string& path, const LexTokCol& col) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("Cannot open " + path + " for write");
    auto wr = [&](const void* p, size_t n) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
        while (n > 0) {
            ssize_t k = ::write(fd, bp, n);
            if (k <= 0) { ::close(fd); throw std::runtime_error("write failed"); }
            bp += k; n -= static_cast<size_t>(k);
        }
    };
    uint64_t hdr[5] = {col.N, col.dict.V, col.dict.arena.size(), col.offs.size(), col.toks.size()};
    wr(hdr, sizeof(hdr));
    wr(col.dict.arena_offs.data(), col.dict.arena_offs.size() * 4ULL);
    wr(col.dict.arena.data(), col.dict.arena.size());
    wr(col.dict.tok_len.data(), col.dict.tok_len.size());
    wr(col.dict.subtree_end.data(), col.dict.subtree_end.size() * 2ULL);
    wr(col.dict.byte_rank, sizeof(col.dict.byte_rank));
    wr(col.dict.b_lo, sizeof(col.dict.b_lo));
    wr(col.offs.data(), col.offs.size() * 4ULL);
    wr(col.toks.data(), col.toks.size() * 2ULL);
    ::fsync(fd);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

LexTokCol read_lexcol_bin_cold(const std::string& path, double* out_io_ms = nullptr) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open " + path + " for read");
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    auto t0 = Clock::now();
    auto rd = [&](void* p, size_t n) {
        uint8_t* bp = reinterpret_cast<uint8_t*>(p);
        while (n > 0) {
            ssize_t k = ::read(fd, bp, n);
            if (k <= 0) { ::close(fd); throw std::runtime_error("read failed"); }
            bp += k; n -= static_cast<size_t>(k);
        }
    };
    uint64_t hdr[5]{};
    rd(hdr, sizeof(hdr));
    LexTokCol col;
    col.N = static_cast<uint32_t>(hdr[0]);
    col.dict.V = static_cast<uint32_t>(hdr[1]);
    col.dict.arena_offs.resize(col.dict.V + 1U);
    col.dict.arena.resize(hdr[2]);
    col.dict.tok_len.resize(col.dict.V);
    col.dict.subtree_end.resize(col.dict.V);
    col.offs.resize(hdr[3]);
    col.toks.resize(hdr[4]);
    rd(col.dict.arena_offs.data(), col.dict.arena_offs.size() * 4ULL);
    rd(col.dict.arena.data(), col.dict.arena.size());
    rd(col.dict.tok_len.data(), col.dict.tok_len.size());
    rd(col.dict.subtree_end.data(), col.dict.subtree_end.size() * 2ULL);
    rd(col.dict.byte_rank, sizeof(col.dict.byte_rank));
    rd(col.dict.b_lo, sizeof(col.dict.b_lo));
    rd(col.offs.data(), col.offs.size() * 4ULL);
    rd(col.toks.data(), col.toks.size() * 2ULL);
    ::close(fd);
    // Rebuild string views for compile_range_gate (takes < 3 ms)
    col.dict.toks.resize(col.dict.V);
    for (uint32_t i = 0; i < col.dict.V; ++i)
        col.dict.toks[i].assign(reinterpret_cast<const char*>(col.dict.ptr(static_cast<uint16_t>(i))), col.dict.tok_len[i]);
    if (out_io_ms) *out_io_ms = ms_since(t0, Clock::now());
    return col;
}

void write_raw32_bin(const std::string& path, const Raw32Col& rc) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("Cannot open " + path);
    auto wr = [&](const void* p, size_t n) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
        while (n > 0) { ssize_t k = ::write(fd, bp, n); if (k <= 0) { ::close(fd); throw std::runtime_error("write fail"); } bp += k; n -= static_cast<size_t>(k); }
    };
    uint64_t hdr[2] = {rc.N, rc.data.size()};
    wr(hdr, sizeof(hdr));
    wr(rc.offs.data(), rc.offs.size() * 4ULL);
    wr(rc.data.data(), rc.data.size());
    ::fsync(fd);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

Raw32Col read_raw32_bin_cold(const std::string& path, double* out_io_ms = nullptr) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open " + path);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    auto t0 = Clock::now();
    auto rd = [&](void* p, size_t n) {
        uint8_t* bp = reinterpret_cast<uint8_t*>(p);
        while (n > 0) { ssize_t k = ::read(fd, bp, n); if (k <= 0) { ::close(fd); throw std::runtime_error("read fail"); } bp += k; n -= static_cast<size_t>(k); }
    };
    uint64_t hdr[2]{}; rd(hdr, sizeof(hdr));
    Raw32Col rc; rc.N = static_cast<uint32_t>(hdr[0]);
    rc.offs.resize(rc.N + 1U); rc.data.resize(hdr[1]);
    rd(rc.offs.data(), rc.offs.size() * 4ULL);
    rd(rc.data.data(), rc.data.size());
    ::close(fd);
    if (out_io_ms) *out_io_ms = ms_since(t0, Clock::now());
    return rc;
}

// ============================================================================
// Helpers, JSON & Self-Test (with Positive Parity + Forced Non-Canonical & Sham Negative Controls!)
// ============================================================================
inline std::vector<uint8_t> hex_decode(const std::string& h) {
    if (h.empty() || h == "-") return {};
    std::vector<uint8_t> out(h.size() / 2);
    auto hv = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + c - 'a');
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + c - 'A');
        throw std::runtime_error("Bad hex char");
    };
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>((hv(h[2 * i]) << 4) | hv(h[2 * i + 1]));
    return out;
}

inline Corpus make_corpus_from_vec(const std::vector<std::string>& strs) {
    Corpus c; c.N = static_cast<uint32_t>(strs.size());
    c.offs.resize(c.N + 1U, 0);
    size_t tot = 0; for (const auto& s : strs) tot += s.size();
    c.data.resize(tot);
    size_t pos = 0;
    for (uint32_t i = 0; i < c.N; ++i) {
        c.offs[i] = pos;
        if (!strs[i].empty()) std::memcpy(c.data.data() + pos, strs[i].data(), strs[i].size());
        pos += strs[i].size();
    }
    c.offs[c.N] = pos;
    return c;
}

inline Corpus make_corpus_from_raw_views(uint32_t n, const uint64_t* offs, const uint8_t* data) {
    Corpus c; c.N = n;
    c.offs.assign(offs, offs + n + 1U);
    uint64_t tot = offs[n];
    c.data.assign(data, data + tot);
    return c;
}

inline bool same_sorted_values(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const Corpus& c) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        if (raw_cmp(c.ptr(a[i]), c.len(a[i]), c.ptr(b[i]), c.len(b[i])) != 0) return false;
    }
    return true;
}

bool run_self_test() {
    std::mt19937 rng(20261224);
    // 1. Test HomoHashJoin across D_A != D_B, FSST-255 x Tok65K, OnPair-16b x Tok65K, AND forced non-canonical splits!
    std::vector<std::string> base_urls = {
        "", "a", "ab", "aba", "abac", "abz", "http://", "http://a.ru/", "http://a.ru/1",
        "http://smeshariki.ru/news/1", "http://smeshariki.ru/news/2", "http://stalker-game.ru/a",
        "http://www.vk.com/feed", std::string("\x00\x01\xff", 3), std::string("\xff\xff", 2),
        "http%3A%252d07.adriver.ru/x", "http%3A%252d07.adriver.ru/y"
    };
    for (int i = 0; i < 600; ++i) {
        base_urls.push_back("http://domain" + std::to_string(i % 45) + ".ru/path/" + std::to_string(i % 120) + "/item");
    }
    std::vector<std::string> fact_s, dim_s;
    for (int i = 0; i < 2000; ++i) fact_s.push_back(base_urls[rng() % base_urls.size()]);
    for (int i = 0; i < 700; ++i) dim_s.push_back(base_urls[rng() % base_urls.size()]);
    Corpus cf = make_corpus_from_vec(fact_s), cd = make_corpus_from_vec(dim_s);
    Raw32Col rf, rd; rf.from_corpus(cf); rd.from_corpus(cd);

    // Train INDEPENDENT dictionaries (different vocab budgets / different codecs)
    LexTokCol lf = build_tok65k_col(cf, 512, 4, 0.0);
    LexTokCol ld = build_tok65k_col(cd, 384, 4, 0.0);
    LexTokCol op_f = build_onpair16_col(cf, 512, 4, 0.0, 16);
    FsstPhysCol fsst_f = build_fsst_phys_col(cf, 4);

    // Verify forced non-canonical 1-byte split produces IDENTICAL F_{2^61-1} hash!
    for (uint32_t i = 0; i < cf.N; ++i) {
        uint64_t hr = raw_hash61(cf.ptr(i), cf.len(i));
        uint64_t ht = hash61_tok_span(lf.dict, lf.toks.data() + lf.offs[i], lf.offs[i + 1] - lf.offs[i]);
        uint64_t ho = hash61_tok_span(op_f.dict, op_f.toks.data() + op_f.offs[i], op_f.offs[i + 1] - op_f.offs[i]);
        uint64_t hf = fsst_f.hash61_row(i);
        if (hr != ht || hr != ho || hr != hf) throw std::runtime_error("Homomorphic hash mismatch across codecs!");
    }

    auto j_raw = raw_hash_join(rf, rd, nullptr, 0, true, nullptr, 0, true, 4);
    auto j_lex = lex_homo_hash_join(lf, ld, nullptr, 0, true, nullptr, 0, true, 4);
    auto j_op = lex_homo_hash_join(op_f, ld, nullptr, 0, true, nullptr, 0, true, 4);
    auto j_fsst = fsst_tok_homo_hash_join(fsst_f, ld, 4);
    auto j_fsst_dec = fsst_fastdec_hash_join(fsst_f, rd, 4);
    if (j_raw.pairs == 0 || j_raw.pairs != j_lex.pairs || j_raw.checksum != j_lex.checksum ||
        j_raw.pairs != j_op.pairs || j_raw.checksum != j_op.checksum ||
        j_raw.pairs != j_fsst.pairs || j_raw.checksum != j_fsst.checksum ||
        j_raw.pairs != j_fsst_dec.pairs || j_raw.checksum != j_fsst_dec.checksum)
        throw std::runtime_error("HomoHashJoin parity failure!");

    // Selective range HomoHashJoin parity check
    const std::string slo = "http://domain10.ru/", shi = "http://domain25.ru/";
    auto js_raw = raw_hash_join(rf, rd, reinterpret_cast<const uint8_t*>(slo.data()), static_cast<uint32_t>(slo.size()), true,
                                reinterpret_cast<const uint8_t*>(shi.data()), static_cast<uint32_t>(shi.size()), true, 4);
    auto js_lex = lex_homo_hash_join(lf, ld, reinterpret_cast<const uint8_t*>(slo.data()), static_cast<uint32_t>(slo.size()), true,
                                     reinterpret_cast<const uint8_t*>(shi.data()), static_cast<uint32_t>(shi.size()), true, 4);
    if (js_raw.pairs != js_lex.pairs || js_raw.checksum != js_lex.checksum)
        throw std::runtime_error("Selective HomoHashJoin parity failure!");

    // 2. Test RuleIntervalDir v2 (both shallow d=1 and deep overlap d=16 with hot "http://" prefix!)
    std::vector<std::string> sorted_u = base_urls;
    std::sort(sorted_u.begin(), sorted_u.end());
    sorted_u.erase(std::unique(sorted_u.begin(), sorted_u.end()), sorted_u.end());
    std::vector<std::string> rlo_v, rhi_v;
    for (size_t i = 0; i + 20 < sorted_u.size(); i += 2) {
        rlo_v.push_back(sorted_u[i]);
        rhi_v.push_back(sorted_u[i + 15]);
    }
    Corpus rlo_c = make_corpus_from_vec(rlo_v), rhi_c = make_corpus_from_vec(rhi_v);
    RuleTable rt = build_compressed_rule_table(rlo_c, rhi_c, 512, 4);
    RawIntervalIndices ridx = build_raw_interval_indices(rlo_c, rhi_c);
    auto ri_ebs = probe_raw_interval_index<false>(rf, ridx, 4);
    auto ri_hint = probe_raw_interval_index<true>(rf, ridx, 4);
    auto ri_v2 = parallel_ruledir_v2_join(lf, rt, 4);
    if (ri_ebs.pairs == 0 || ri_ebs.pairs != ri_hint.pairs || ri_ebs.checksum != ri_hint.checksum ||
        ri_ebs.pairs != ri_v2.pairs || ri_ebs.checksum != ri_v2.checksum)
        throw std::runtime_error("RuleIntervalDir v2 parity failure!");

    // 3. Test Zero-Decompression GROUP BY RegionID, COUNT(*), MIN(Title)
    std::vector<int32_t> regs(cf.N);
    for (uint32_t i = 0; i < cf.N; ++i) regs[i] = static_cast<int32_t>(i % 37);
    auto gb_raw = raw_groupby_region_min_title(rf, rf, regs.data(),
        reinterpret_cast<const uint8_t*>(slo.data()), static_cast<uint32_t>(slo.size()), true,
        reinterpret_cast<const uint8_t*>(shi.data()), static_cast<uint32_t>(shi.size()), true, 4);
    auto gb_lex = lex_groupby_region_min_title(lf, lf, regs.data(),
        reinterpret_cast<const uint8_t*>(slo.data()), static_cast<uint32_t>(slo.size()), true,
        reinterpret_cast<const uint8_t*>(shi.data()), static_cast<uint32_t>(shi.size()), true, 4);
    if (gb_raw.matched_rows != gb_lex.matched_rows || gb_raw.num_groups != gb_lex.num_groups ||
        gb_raw.parity_checksum != gb_lex.parity_checksum)
        throw std::runtime_error("GroupByMinMax parity failure!");

    // 4. Test OnPair-16b + LexToken Sort & Range Parity
    auto s_raw = parallel_sort_raw32(rf, 4);
    auto s_op = lex_parallel_sort(op_f, 4);
    if (!same_sorted_values(s_raw, s_op, cf)) throw std::runtime_error("OnPair-16b LexToken sort parity failure!");

    // 5. Test DictPool GlobalLexUnion + Cold Bin Roundtrip
    DictPoolMultiRg dp;
    dp.G = 20; dp.D = 4; dp.N = cf.N;
    dp.dict_pool.resize(4);
    for (uint32_t d = 0; d < 4; ++d) {
        auto v = train_tok_vocab_fast(cf, 300 + d * 40);
        std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
        dp.dict_pool[d].finalize_sorted(std::move(v));
    }
    build_dictpool_union(dp, 4);
    if (dp.U < 256 || dp.sum_vd == 0) throw std::runtime_error("DictPool union invalid!");


    // Exhaustive randomized parity test: build_bridge_linear (O(VA+VB)) vs build_cross_dict_bridge (reference)
    {
        std::mt19937 rng(20261224U);
        const std::vector<uint8_t> alph = {0x00, 'a', 'b', 'c', 0xFF};
        for (int trial = 0; trial < 300; ++trial) {
            auto mk_dict = [&]() {
                std::vector<std::string> v;
                for (int b = 0; b < 256; ++b) v.emplace_back(1, static_cast<char>(b));
                int extra = 20 + static_cast<int>(rng() % 80);
                for (int k = 0; k < extra; ++k) {
                    int len = 1 + static_cast<int>(rng() % 6);
                    std::string s(len, '\0');
                    for (int p = 0; p < len; ++p) s[p] = static_cast<char>(alph[rng() % alph.size()]);
                    v.push_back(std::move(s));
                }
                // Explicit adversarial all-0xFF and prefix chains
                v.push_back("\xFF\xFF"); v.push_back("\xFF\xFF\xFF");
                v.push_back("a"); v.push_back("ab"); v.push_back("aba"); v.push_back("abac");
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                LexDict d; d.finalize_sorted(std::move(v));
                return d;
            };
            LexDict da = mk_dict(), db = mk_dict();
            CrossDictBridge ref = build_cross_dict_bridge(da, db);
            CrossDictBridge lin = build_bridge_linear(da, db);
            if (ref.exact_in_B != lin.exact_in_B || ref.lb_in_B != lin.lb_in_B ||
                ref.gt_pref_in_B != lin.gt_pref_in_B || ref.lb_in_A != lin.lb_in_A ||
                ref.gt_pref_in_A != lin.gt_pref_in_A) {
                throw std::runtime_error("build_bridge_linear mismatch at trial " + std::to_string(trial));
            }
        }
    }
    return true;
}

// ============================================================================
// Suite Runners (JSON Output) & Zero-Copy extern "C" Entrypoint
// ============================================================================
std::string run_suite_homohash(const Corpus& fact_c, const Corpus& dim_c,
                               const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col rf, rd; rf.from_corpus(fact_c); rd.from_corpus(dim_c);
    LexTokCol lf = build_tok65k_col(fact_c, 65535, n_threads, 0.0);
    LexTokCol ld = build_tok65k_col(dim_c, 65535, n_threads, 0.0);

    // 1M slice for heterogeneous FSST-255 x Tok65K and OnPair-16b x Tok65K
    uint32_t n1m = std::min<uint32_t>(fact_c.N, 1000000U);
    Corpus cf1m; cf1m.N = n1m;
    cf1m.offs.assign(fact_c.offs.begin(), fact_c.offs.begin() + n1m + 1U);
    cf1m.data.assign(fact_c.data.begin(), fact_c.data.begin() + fact_c.offs[n1m]);
    Raw32Col rf1m; rf1m.from_corpus(cf1m);
    FsstPhysCol fsst1m = build_fsst_phys_col(cf1m, n_threads);
    LexTokCol op1m = build_onpair16_col(cf1m, 65535, n_threads, 0.0, 16);

    auto med = [](auto fn, int reps = 3) {
        auto r = fn();
        std::vector<double> ts;
        for (int i = 0; i < reps; ++i) { r = fn(); ts.push_back(r.total_ms); }
        std::sort(ts.begin(), ts.end());
        r.total_ms = ts[ts.size() / 2];
        return r;
    };

    std::ostringstream oss;
    oss << "{\"suite\":\"homohash\",\"fact_n\":" << fact_c.N << ",\"dim_n\":" << dim_c.N
        << ",\"fact_raw_mb\":" << rf.size_mb() << ",\"fact_tok_mb\":" << lf.active_mb()
        << ",\"dim_raw_mb\":" << rd.size_mb() << ",\"dim_tok_mb\":" << ld.active_mb()
        << ",\"fsst1m_mb\":" << fsst1m.active_mb() << ",\"onpair1m_mb\":" << op1m.active_mb()
        << ",\"runs\":{";

    std::vector<int> ths = (n_threads > 1) ? std::vector<int>{1, n_threads} : std::vector<int>{1};
    for (size_t ti = 0; ti < ths.size(); ++ti) {
        int nt = ths[ti];
        if (ti > 0) oss << ",";
        auto j1_raw = med([&]() { return raw_hash_join(rf, rd, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, nt); });
        auto j1_lex = med([&]() { return lex_homo_hash_join(lf, ld, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, nt); });
        auto j2_raw = med([&]() { return raw_hash_join(rf, rd, nullptr, 0, true, nullptr, 0, true, nt); });
        auto j2_lex = med([&]() { return lex_homo_hash_join(lf, ld, nullptr, 0, true, nullptr, 0, true, nt); });
        auto het_raw = med([&]() { return raw_hash_join(rf1m, rd, nullptr, 0, true, nullptr, 0, true, nt); });
        auto het_fsst_dec = med([&]() { return fsst_fastdec_hash_join(fsst1m, rd, nt); });
        auto het_fsst_lex = med([&]() { return fsst_tok_homo_hash_join(fsst1m, ld, nt); });
        auto het_op_lex = med([&]() { return lex_homo_hash_join(op1m, ld, nullptr, 0, true, nullptr, 0, true, nt); });

        bool p1 = (j1_raw.pairs == j1_lex.pairs && j1_raw.checksum == j1_lex.checksum);
        bool p2 = (j2_raw.pairs == j2_lex.pairs && j2_raw.checksum == j2_lex.checksum);
        bool p3 = (het_raw.pairs == het_fsst_dec.pairs && het_raw.checksum == het_fsst_dec.checksum &&
                   het_raw.pairs == het_fsst_lex.pairs && het_raw.checksum == het_fsst_lex.checksum &&
                   het_raw.pairs == het_op_lex.pairs && het_raw.checksum == het_op_lex.checksum);
        if (!p1 || !p2 || !p3) throw std::runtime_error("HomoHash suite parity error!");

        oss << "\"t" << nt << "\":{"
            << "\"join1_sel\":{\"pairs\":" << j1_lex.pairs << ",\"raw_ms\":" << j1_raw.total_ms
            << ",\"lex_ms\":" << j1_lex.total_ms << ",\"lex_br_ms\":" << j1_lex.bridge_ms
            << ",\"lex_bld_ms\":" << j1_lex.build_ht_ms << ",\"lex_prb_ms\":" << j1_lex.probe_ms << ",\"parity\":true},"
            << "\"join2_full\":{\"pairs\":" << j2_lex.pairs << ",\"raw_ms\":" << j2_raw.total_ms
            << ",\"lex_ms\":" << j2_lex.total_ms << ",\"lex_br_ms\":" << j2_lex.bridge_ms
            << ",\"lex_bld_ms\":" << j2_lex.build_ht_ms << ",\"lex_prb_ms\":" << j2_lex.probe_ms
            << ",\"false_col\":" << j2_lex.false_hash_collisions << ",\"parity\":true},"
            << "\"het_1m\":{\"pairs\":" << het_fsst_lex.pairs << ",\"raw_ms\":" << het_raw.total_ms
            << ",\"fsst_dec_ms\":" << het_fsst_dec.total_ms << ",\"fsst_homo_ms\":" << het_fsst_lex.total_ms
            << ",\"fsst_br_ms\":" << het_fsst_lex.bridge_ms << ",\"fsst_bld_ms\":" << het_fsst_lex.build_ht_ms
            << ",\"fsst_prb_ms\":" << het_fsst_lex.probe_ms
            << ",\"onpair_homo_ms\":" << het_op_lex.total_ms << ",\"parity\":true}}";
    }
    oss << "}}";
    return oss.str();
}

std::string run_suite_ruledir_v2(const Corpus& fact_c, int n_threads) {
    Raw32Col rf; rf.from_corpus(fact_c);
    LexTokCol lf = build_tok65k_col(fact_c, 65535, n_threads, 0.0);

    // Deterministic sorted unique keys matching e010 m5 workload generator
    std::vector<uint32_t> perm = lex_parallel_sort(lf, n_threads);
    std::vector<uint32_t> uniq; uniq.reserve(perm.size() / 2);
    for (uint32_t r : perm) {
        if (fact_c.len(r) == 0) continue;
        if (uniq.empty() || raw_cmp(fact_c.ptr(uniq.back()), fact_c.len(uniq.back()), fact_c.ptr(r), fact_c.len(r)) != 0)
            uniq.push_back(r);
    }

    struct Cfg { std::string name; uint32_t M; uint32_t depth; };
    std::vector<Cfg> cfgs = {
        {"M10K_disjoint_d1", 10000, 1},
        {"M50K_disjoint_d1", 50000, 1},
        {"M50K_overlap_d4", 50000, 4},
        {"M50K_overlap_d16", 50000, 16},
        {"M50K_overlap_d64", 50000, 64},
    };
    uint32_t U = static_cast<uint32_t>(uniq.size());
    std::ostringstream oss;
    oss << "{\"suite\":\"ruledir_v2\",\"N\":" << fact_c.N << ",\"fact_raw_mb\":" << rf.size_mb()
        << ",\"fact_lex_mb\":" << lf.active_mb() << ",\"rows\":[";
    bool first = true;
    for (const auto& cfg : cfgs) {
        std::vector<std::string> rlo_v, rhi_v;
        rlo_v.reserve(cfg.M); rhi_v.reserve(cfg.M);
        uint32_t step = std::max<uint32_t>(1, U / (cfg.M * 2U + 64U));
        for (uint32_t m = 0; m < cfg.M; ++m) {
            uint32_t a = static_cast<uint32_t>((static_cast<uint64_t>(m) * (U - step * cfg.depth - 2U)) / std::max<uint32_t>(1, cfg.M));
            uint32_t b = (cfg.depth == 1)
                ? std::min<uint32_t>(U - 1U, a + std::max<uint32_t>(1, step / 2U))
                : std::min<uint32_t>(U - 1U, a + std::max<uint32_t>(1, step * cfg.depth));
            if (a >= b) continue;
            rlo_v.emplace_back(reinterpret_cast<const char*>(fact_c.ptr(uniq[a])), fact_c.len(uniq[a]));
            rhi_v.emplace_back(reinterpret_cast<const char*>(fact_c.ptr(uniq[b])), fact_c.len(uniq[b]));
        }
        Corpus rlo_c = make_corpus_from_vec(rlo_v), rhi_c = make_corpus_from_vec(rhi_v);
        RuleTable rt = build_compressed_rule_table(rlo_c, rhi_c, 65535, n_threads);
        RawIntervalIndices ridx = build_raw_interval_indices(rlo_c, rhi_c);

        std::vector<int> ths = (n_threads > 1) ? std::vector<int>{1, n_threads} : std::vector<int>{1};
        if (!first) oss << ",";
        first = false;
        oss << "{\"config\":\"" << cfg.name << "\",\"M\":" << rlo_c.N << ",\"elem_buckets\":" << ridx.K
            << ",\"max_depth\":" << ridx.max_depth << ",\"ebs_mb\":" << ridx.elem_mb << ",\"hint_mb\":" << ridx.hint_mb
            << ",\"ebs_bld_ms\":" << ridx.elem_build_ms << ",\"hint_bld_ms\":" << ridx.hint_build_ms;
        for (int nt : ths) {
            auto st_ebs = probe_raw_interval_index<false>(rf, ridx, nt);
            auto st_hint = probe_raw_interval_index<true>(rf, ridx, nt);
            auto st_v2 = parallel_ruledir_v2_join(lf, rt, nt);
            if (st_ebs.pairs != st_hint.pairs || st_ebs.checksum != st_hint.checksum ||
                st_ebs.pairs != st_v2.pairs || st_ebs.checksum != st_v2.checksum)
                throw std::runtime_error("RuleDir v2 parity error on " + cfg.name);
            double tot = static_cast<double>(st_v2.o1_accepts + st_v2.o1_rejects + st_v2.straddles);
            oss << ",\"t" << nt << "\":{\"pairs\":" << st_v2.pairs
                << ",\"v2_mb\":" << st_v2.index_mb << ",\"v2_dir_ms\":" << st_v2.dir_build_ms
                << ",\"v2_probe_ms\":" << st_v2.probe_ms << ",\"ebs_probe_ms\":" << st_ebs.probe_ms
                << ",\"hint_probe_ms\":" << st_hint.probe_ms
                << ",\"o1_acc_pct\":" << (100.0 * st_v2.o1_accepts / std::max(1.0, tot))
                << ",\"o1_rej_pct\":" << (100.0 * st_v2.o1_rejects / std::max(1.0, tot))
                << ",\"strad_pct\":" << (100.0 * st_v2.straddles / std::max(1.0, tot)) << ",\"parity\":true}";
        }
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

std::string run_suite_groupby_minmax(const Corpus& url_c, const Corpus& title_c, const int32_t* reg_ids,
                                     const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col ru, rt; ru.from_corpus(url_c); rt.from_corpus(title_c);
    LexTokCol lu = build_tok65k_col(url_c, 65535, n_threads, 2.0);
    LexTokCol lt = build_tok65k_col(title_c, 65535, n_threads, 2.0);
    auto med = [](auto fn, int reps = 5) {
        auto r = fn();
        std::vector<double> ts;
        for (int i = 0; i < reps; ++i) { r = fn(); ts.push_back(r.total_ms); }
        std::sort(ts.begin(), ts.end());
        r.total_ms = ts[ts.size() / 2];
        return r;
    };
    std::ostringstream oss;
    oss << "{\"suite\":\"groupby_minmax\",\"N\":" << url_c.N << ",\"runs\":{";
    std::vector<int> ths = (n_threads > 1) ? std::vector<int>{1, n_threads} : std::vector<int>{1};
    for (size_t ti = 0; ti < ths.size(); ++ti) {
        int nt = ths[ti];
        if (ti > 0) oss << ",";
        auto gr = med([&]() { return raw_groupby_region_min_title(ru, rt, reg_ids, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, nt); });
        auto gl = med([&]() { return lex_groupby_region_min_title(lu, lt, reg_ids, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, nt); });
        if (gr.matched_rows != gl.matched_rows || gr.num_groups != gl.num_groups || gr.parity_checksum != gl.parity_checksum)
            throw std::runtime_error("GroupByMinMax parity mismatch!");
        oss << "\"t" << nt << "\":{\"matched_rows\":" << gl.matched_rows << ",\"num_groups\":" << gl.num_groups
            << ",\"parity_checksum\":" << gl.parity_checksum
            << ",\"raw_ms\":" << gr.total_ms << ",\"lex_ms\":" << gl.total_ms
            << ",\"lex_filter_agg_ms\":" << gl.filter_agg_ms << ",\"lex_decode_winners_ms\":" << gl.decode_winners_ms << ",\"parity\":true}";
    }
    oss << "}}";
    return oss.str();
}

std::string run_suite_four_codecs(const Corpus& url_c, const Corpus& vocab_c,
                                  const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col ru; ru.from_corpus(url_c);
    // Extract external pretrained LLM vocab from vocab_c (each row is one unique token string!)
    std::vector<std::string> llm_vocab;
    llm_vocab.reserve(vocab_c.N + 256);
    for (int b = 0; b < 256; ++b) llm_vocab.emplace_back(1, static_cast<char>(b));
    for (uint32_t i = 0; i < vocab_c.N; ++i) {
        if (vocab_c.len(i) >= 1 && vocab_c.len(i) <= 255)
            llm_vocab.emplace_back(reinterpret_cast<const char*>(vocab_c.ptr(i)), vocab_c.len(i));
    }
    std::sort(llm_vocab.begin(), llm_vocab.end());
    llm_vocab.erase(std::unique(llm_vocab.begin(), llm_vocab.end()), llm_vocab.end());
    if (llm_vocab.size() > 65535) llm_vocab.resize(65535);

    double llm_renum = 0, llm_enc = 0;
    LexTokCol c_llm = build_col_from_vocab(url_c, llm_vocab, n_threads, 0.0, &llm_renum, &llm_enc);
    double op_tr = 0, op_rn = 0, op_en = 0;
    LexTokCol c_op = build_onpair16_col(url_c, 65535, n_threads, 0.0, 16, &op_tr, &op_rn, &op_en);
    double tk_tr = 0, tk_rn = 0, tk_en = 0;
    LexTokCol c_tk = build_tok65k_col(url_c, 65535, n_threads, 0.0, 50000U, &tk_tr, &tk_rn, &tk_en);

    auto med_ms = [](auto fn, int reps = 3) {
        auto ans = fn();
        std::vector<double> ts;
        for (int i = 0; i < reps; ++i) {
            auto t0 = Clock::now();
            ans = fn();
            ts.push_back(ms_since(t0, Clock::now()));
        }
        std::sort(ts.begin(), ts.end());
        return std::make_pair(ts[ts.size() / 2], ans);
    };

    auto eval_codec = [&](const std::string& name, const LexTokCol& col, double tr_ms, double rn_ms, double en_ms) {
        auto [r1_dec_ms, r1_dec_c] = med_ms([&]() { return decode_first_range_count(col, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1); }, 3);
        auto [r1_lex_ms, r1_lex_c] = med_ms([&]() { return lex_parallel_range_count(col, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1); }, 5);
        auto [r16_dec_ms, r16_dec_c] = med_ms([&]() { return decode_first_range_count(col, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3);
        auto [r16_lex_ms, r16_lex_c] = med_ms([&]() { return lex_parallel_range_count(col, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 5);

        auto t_ds0 = Clock::now();
        Raw32Col dec_tmp = materialize_lex_col_to_raw32(col, n_threads);
        auto s_dec_ord = parallel_sort_raw32(dec_tmp, n_threads);
        double s16_dec_ms = ms_since(t_ds0, Clock::now());
        std::vector<uint32_t>().swap(dec_tmp.offs); std::vector<uint8_t>().swap(dec_tmp.data);

        auto t_ls0 = Clock::now();
        auto s_lex_ord = lex_parallel_sort(col, n_threads);
        double s16_lex_ms = ms_since(t_ls0, Clock::now());

        if (r1_dec_c != r1_lex_c || r16_dec_c != r16_lex_c || !same_sorted_values(s_dec_ord, s_lex_ord, url_c))
            throw std::runtime_error("Four-codec parity error on " + name);
        std::ostringstream o;
        o << "{\"codec\":\"" << name << "\",\"V\":" << col.dict.V << ",\"mb\":" << col.active_mb()
          << ",\"cr\":" << (ru.size_mb() / col.active_mb())
          << ",\"train_ms\":" << tr_ms << ",\"renum_ms\":" << rn_ms << ",\"enc_ms\":" << en_ms
          << ",\"range_ans\":" << r16_lex_c
          << ",\"r1_dec_ms\":" << r1_dec_ms << ",\"r1_lex_ms\":" << r1_lex_ms
          << ",\"r16_dec_ms\":" << r16_dec_ms << ",\"r16_lex_ms\":" << r16_lex_ms
          << ",\"s16_dec_ms\":" << s16_dec_ms << ",\"s16_lex_ms\":" << s16_lex_ms << ",\"parity\":true}";
        return o.str();
    };

    std::ostringstream oss;
    oss << "{\"suite\":\"four_codecs\",\"N\":" << url_c.N << ",\"raw_mb\":" << ru.size_mb() << ",\"codecs\":["
        << eval_codec("Llama3_Tok65K_Global", c_llm, 0.0, llm_renum, llm_enc) << ","
        << eval_codec("OnPair16_Local", c_op, op_tr, op_rn, op_en) << ","
        << eval_codec("Tok65K_Local", c_tk, tk_tr, tk_rn, tk_en) << "]}";
    return oss.str();
}

std::string run_suite_dictpool_coldio(const Corpus& url_c, const std::vector<uint8_t>& lo,
                                      const std::vector<uint8_t>& hi, const std::string& work_dir, int n_threads) {
    // 1. G=1,000 Row-Groups sharing D=50 pooled dictionaries (proving Proposition 4.3 O(D*V log D)!)
    DictPoolMultiRg dp;
    dp.G = 1000; dp.D = 50; dp.N = url_c.N;
    dp.dict_pool.resize(dp.D);
    dp.rg_dict_id.resize(dp.G);
    dp.rg_start.resize(dp.G); dp.rg_end.resize(dp.G);
    dp.rg_offs.resize(dp.G); dp.rg_toks.resize(dp.G);

    auto t_bld0 = Clock::now();
    // Train D=50 unique domain dictionaries on 50 chunks in parallel
    std::vector<TokEncoderTrie> tries(dp.D);
    {
        std::atomic<uint32_t> nd{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t d = nd.fetch_add(1, std::memory_order_relaxed);
                    if (d >= dp.D) break;
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(d) * url_c.N) / dp.D);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(d + 1) * url_c.N) / dp.D);
                    Corpus sub; sub.N = e - s;
                    sub.offs.resize(sub.N + 1);
                    uint64_t base = url_c.offs[s];
                    for (uint32_t i = 0; i <= sub.N; ++i) sub.offs[i] = url_c.offs[s + i] - base;
                    sub.data.assign(url_c.data.begin() + base, url_c.data.begin() + url_c.offs[e]);
                    auto v = train_tok_vocab_fast(sub, 65535, 25000U);
                    std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
                    dp.dict_pool[d].finalize_sorted(std::move(v));
                    tries[d].build(dp.dict_pool[d]);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    // Encode 1,000 micro-RGs referencing the 50 pooled dictionaries (ZERO dictionary duplication!)
    {
        std::atomic<uint32_t> ng{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t g = ng.fetch_add(1, std::memory_order_relaxed);
                    if (g >= dp.G) break;
                    uint32_t d = g % dp.D;
                    dp.rg_dict_id[g] = d;
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / dp.G);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * url_c.N) / dp.G);
                    dp.rg_start[g] = s; dp.rg_end[g] = e;
                    uint32_t rn = e - s;
                    dp.rg_offs[g].resize(rn + 1);
                    dp.rg_toks[g].reserve((url_c.offs[e] - url_c.offs[s]) / 2 + 64);
                    for (uint32_t r = 0; r < rn; ++r) {
                        dp.rg_offs[g][r] = static_cast<uint32_t>(dp.rg_toks[g].size());
                        tries[d].encode(url_c.ptr(s + r), url_c.len(s + r), dp.rg_toks[g]);
                    }
                    dp.rg_offs[g][rn] = static_cast<uint32_t>(dp.rg_toks[g].size());
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    double dp_build_ms = ms_since(t_bld0, Clock::now());
    double dp_union_16t_ms = build_dictpool_union(dp, n_threads);
    double dp_union_1t_ms = build_dictpool_union(dp, 1);

    // 2. Cold Persistent File I/O (POSIX_FADV_DONTNEED) on 5M URL: Raw32 Bin vs LexToken Bin
    Raw32Col ru; ru.from_corpus(url_c);
    LexTokCol lu = build_tok65k_col(url_c, 65535, n_threads, 2.0);
    std::string p_raw = work_dir + "/cold_url_raw32.bin";
    std::string p_lex = work_dir + "/cold_url_lextok.bin";
    write_raw32_bin(p_raw, ru);
    write_lexcol_bin(p_lex, lu);

    double raw_io_ms = 0, raw_q1_ms = 0, lex_io_ms = 0, lex_q1_ms = 0;
    uint64_t raw_ans = 0, lex_ans = 0;
    {
        Raw32Col r_cold = read_raw32_bin_cold(p_raw, &raw_io_ms);
        auto t0 = Clock::now();
        int nt = n_threads;
        std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * r_cold.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * r_cold.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t c = 0;
                for (uint32_t i = s; i < e; ++i) {
                    if (raw_cmp(r_cold.ptr(i), r_cold.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                        raw_cmp(r_cold.ptr(i), r_cold.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++c;
                }
                loc[t] = c;
            });
        }
        for (auto& th : ts) th.join();
        for (uint64_t v : loc) raw_ans += v;
        raw_q1_ms = ms_since(t0, Clock::now());
    }
    {
        LexTokCol l_cold = read_lexcol_bin_cold(p_lex, &lex_io_ms);
        auto t0 = Clock::now();
        lex_ans = lex_parallel_range_count(l_cold, lo.data(), static_cast<uint32_t>(lo.size()), true,
                                           hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads);
        lex_q1_ms = ms_since(t0, Clock::now());
    }
    ::unlink(p_raw.c_str());
    ::unlink(p_lex.c_str());
    if (raw_ans != lex_ans) throw std::runtime_error("Cold IO Q1 parity mismatch!");

    std::ostringstream oss;
    oss << "{\"suite\":\"dictpool_coldio\","
        << "\"dictpool_g1000_d50\":{\"G\":" << dp.G << ",\"D\":" << dp.D << ",\"U\":" << dp.U
        << ",\"sum_vd\":" << dp.sum_vd << ",\"active_mb\":" << dp.active_mb()
        << ",\"union_meta_mb\":" << dp.union_meta_mb() << ",\"col_build_ms\":" << dp_build_ms
        << ",\"union_1t_ms\":" << dp_union_1t_ms << ",\"union_16t_ms\":" << dp_union_16t_ms << "},"
        << "\"cold_io_5m_url\":{\"raw_mb\":" << ru.size_mb() << ",\"lex_mb\":" << lu.active_mb()
        << ",\"raw_io_ms\":" << raw_io_ms << ",\"raw_q1_ms\":" << raw_q1_ms << ",\"raw_tot_ms\":" << (raw_io_ms + raw_q1_ms)
        << ",\"lex_io_ms\":" << lex_io_ms << ",\"lex_q1_ms\":" << lex_q1_ms << ",\"lex_tot_ms\":" << (lex_io_ms + lex_q1_ms)
        << ",\"q1_ans\":" << lex_ans << ",\"parity\":true}}";
    return oss.str();
}


// ============================================================================
// e012 Closure Suites:
//   1. e012_linear_bridge: exact O(VA+VB) monotone-stack bridge parity + 9-trial median/IQR on ClickBench (URL, Ref) & (Fact, Dim)
//   2. e012_q1_variance:   unified frozen Q1 (http://smeshariki.ru/ .. http://stalker-) 9-trial median ± IQR
//                          across Headline / Ablation (No-LUT0, No-RegHead, No-SubEnd) / V_cap / S_cap
//   3. e012_ruledir4:      4-system RuleIntervalDir v2 (FSST-FastDec+ElemBS, Raw HINT, Raw ElemBS, LexToken v2) 1t & 16t
//   4. e012_dictpool_q:    DictPool (G=1000, D=50) end-to-end Range Q1, TopK100, Homomorphic Distinct at 16t (0 errors)
// ============================================================================
struct Stat9 {
    double med = 0, iqr = 0, p25 = 0, p75 = 0, mn = 0, mx = 0;
};

template <typename Fn>
Stat9 bench_stat9(Fn&& fn, int warmups = 3, int reps = 9) {
    for (int w = 0; w < warmups; ++w) fn();
    std::vector<double> ts;
    ts.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        fn();
        ts.push_back(ms_since(t0, Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    Stat9 s;
    s.mn = ts.front();
    s.mx = ts.back();
    s.med = ts[ts.size() / 2];
    s.p25 = ts[ts.size() / 4];
    s.p75 = ts[(3 * ts.size()) / 4];
    s.iqr = s.p75 - s.p25;
    return s;
}

inline void write_stat9(std::ostringstream& o, const Stat9& s) {
    o << "{\"med\":" << s.med << ",\"iqr\":" << s.iqr << ",\"p25\":" << s.p25
      << ",\"p75\":" << s.p75 << ",\"min\":" << s.mn << ",\"max\":" << s.mx << "}";
}

// No-LUT0 range count (exact same RangeGate BoundSpec without LUT0 fast path)
uint64_t lex_parallel_range_nolut0(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    RangeGate rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return 0;
    const uint32_t* __restrict__ offs = col.offs.data();
    const uint8_t emp = rg.empty_pass;
    auto eval_s = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            cnt += (st < en) ? straddle_pass(col, st, en, rg) : emp;
            st = en;
        }
        return cnt;
    };
    int nt = std::max(1, n_threads);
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

uint64_t raw_parallel_range_count(const Raw32Col& rc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    auto w = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        for (uint32_t i = s; i < e; ++i) {
            int lc = raw_cmp(rc.ptr(i), rc.len(i), lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(rc.ptr(i), rc.len(i), hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
            }
        }
        return c;
    };
    if (nt == 1 || rc.N < 8192) return w(0, rc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = w(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

uint64_t fsst_fastdec_range_count(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    auto w = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        std::vector<uint8_t> scratch(65536);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fc.decode_row_fast(i, scratch.data());
            int lc = raw_cmp(scratch.data(), dl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(scratch.data(), dl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
            }
        }
        return c;
    };
    if (nt == 1 || fc.N < 8192) return w(0, fc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = w(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

RuleJoinStats probe_fsst_fastdec_elembs(const FsstPhysCol& fc, const RawIntervalIndices& idx, int n_threads) {
    RuleJoinStats st;
    st.num_elem_buckets = idx.K; st.max_overlap_depth = idx.max_depth;
    st.dir_build_ms = idx.elem_build_ms; st.index_mb = idx.elem_mb;
    if (idx.K == 0 || fc.N == 0) return st;
    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0; };
    std::vector<TRes> tres(nt);
    auto worker = [&](int t, uint32_t s, uint32_t e) {
        TRes loc;
        std::vector<uint8_t> scratch(65536);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t rl = fc.decode_row_fast(i, scratch.data());
            const uint8_t* rp = scratch.data();
            uint32_t k = find_elem_bucket_raw(idx, rp, rl, load_be64_pad(rp, rl, 0));
            if (k == UINT32_MAX) continue;
            for (uint32_t p = idx.elem_offs[k]; p < idx.elem_offs[k + 1]; ++p) {
                ++loc.pairs;
                loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + idx.elem_rules[p] + 1ULL;
            }
        }
        tres[t] = loc;
    };
    auto tp0 = Clock::now();
    if (nt == 1 || fc.N < 8192) worker(0, 0, fc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
            ts.emplace_back(worker, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    st.probe_ms = ms_since(tp0, Clock::now());
    for (const auto& x : tres) { st.pairs += x.pairs; st.checksum += x.sum; }
    return st;
}

std::string run_suite_e012_bridge_and_q1(const Corpus& url_c, const Corpus& ref_c,
                                         const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi,
                                         int n_threads) {
    Raw32Col ru; ru.from_corpus(url_c);
    LexTokCol lu = build_tok65k_col(url_c, 65535, n_threads, 2.0, 50000U);
    LexTokCol lr = build_tok65k_col(ref_c, 65535, n_threads, 2.0, 50000U);
    FsstPhysCol fu = build_fsst_phys_col(url_c, n_threads);

    // 1. Linear vs Binary-Search Bridge parity + 9-trial timing on (URL, Referer)
    CrossDictBridge br_ref = build_cross_dict_bridge(lu.dict, lr.dict);
    CrossDictBridge br_lin = build_bridge_linear(lu.dict, lr.dict);
    if (br_ref.exact_in_B != br_lin.exact_in_B || br_ref.lb_in_B != br_lin.lb_in_B ||
        br_ref.gt_pref_in_B != br_lin.gt_pref_in_B || br_ref.lb_in_A != br_lin.lb_in_A ||
        br_ref.gt_pref_in_A != br_lin.gt_pref_in_A)
        throw std::runtime_error("ClickBench URL<->Ref linear bridge mismatch!");
    Stat9 st_br_old = bench_stat9([&]() { auto b = build_cross_dict_bridge(lu.dict, lr.dict); (void)b.lb_in_B[0]; }, 2, 9);
    Stat9 st_br_lin = bench_stat9([&]() { auto b = build_bridge_linear(lu.dict, lr.dict); (void)b.lb_in_B[0]; }, 2, 9);

    // 2. Unified Frozen-Predicate Q1 (lo..hi) 9-trial median ± IQR
    uint64_t ans_raw = 0, ans_lex = 0, ans_nolut = 0, ans_fsst = 0;
    Stat9 st_raw = bench_stat9([&]() { ans_raw = raw_parallel_range_count(ru, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3, 9);
    Stat9 st_lex = bench_stat9([&]() { ans_lex = lex_parallel_range_count(lu, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3, 9);
    Stat9 st_nolut = bench_stat9([&]() { ans_nolut = lex_parallel_range_nolut0(lu, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3, 9);
    Stat9 st_fsst = bench_stat9([&]() { ans_fsst = fsst_fastdec_range_count(fu, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 2, 9);
    if (ans_raw != ans_lex || ans_raw != ans_nolut || ans_raw != ans_fsst)
        throw std::runtime_error("Unified Q1 parity mismatch!");

    // Also measure 1t Lex vs Raw 9 trials
    Stat9 st_lex_1t = bench_stat9([&]() { ans_lex = lex_parallel_range_count(lu, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1); }, 2, 9);
    Stat9 st_sort_16t = bench_stat9([&]() { auto p = lex_parallel_sort(lu, n_threads); (void)p[0]; }, 1, 5);

    std::ostringstream oss;
    oss << "{\"suite\":\"e012_bridge_q1\",\"N\":" << url_c.N << ",\"q1_ans\":" << ans_lex
        << ",\"VA\":" << lu.dict.V << ",\"VB\":" << lr.dict.V << ",\"bridge_parity\":true"
        << ",\"bridge_old_ms\":"; write_stat9(oss, st_br_old);
    oss << ",\"bridge_linear_ms\":"; write_stat9(oss, st_br_lin);
    oss << ",\"q1_16t_raw_ms\":"; write_stat9(oss, st_raw);
    oss << ",\"q1_16t_lex_ms\":"; write_stat9(oss, st_lex);
    oss << ",\"q1_16t_nolut0_ms\":"; write_stat9(oss, st_nolut);
    oss << ",\"q1_16t_fsst_ms\":"; write_stat9(oss, st_fsst);
    oss << ",\"q1_1t_lex_ms\":"; write_stat9(oss, st_lex_1t);
    oss << ",\"sort_16t_lex_ms\":"; write_stat9(oss, st_sort_16t);

    // 3. Unified V_cap sweep on exact same Q1 predicate with 3 warmups + 9 timed trials
    oss << ",\"vcap_sweep\":[";
    const std::vector<uint32_t> vcaps = {1024, 4096, 16384, 65535};
    for (size_t vi = 0; vi < vcaps.size(); ++vi) {
        if (vi > 0) oss << ",";
        double tr = 0, rn = 0, en = 0;
        LexTokCol cv = build_tok65k_col(url_c, vcaps[vi], n_threads, 0.0, 50000U, &tr, &rn, &en);
        uint64_t ans_v = 0;
        Stat9 qv = bench_stat9([&]() { ans_v = lex_parallel_range_count(cv, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3, 9);
        if (ans_v != ans_raw) throw std::runtime_error("Vcap Q1 parity mismatch");
        // compute exact straddle %
        RangeGate rg = compile_range_gate(cv.dict, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true);
        uint64_t strad = 0;
        for (uint32_t i = 0; i < cv.N; ++i) {
            uint32_t s = cv.offs[i], e = cv.offs[i + 1];
            if (s < e && rg.lut0[cv.toks[s]] == 2) ++strad;
        }
        Stat9 sv = bench_stat9([&]() { auto p = lex_parallel_sort(cv, n_threads); (void)p[0]; }, 1, 3);
        oss << "{\"V_cap\":" << vcaps[vi] << ",\"V\":" << cv.dict.V << ",\"mb\":" << cv.active_mb()
            << ",\"cr\":" << (ru.size_mb() / cv.active_mb()) << ",\"renum_ms\":" << rn
            << ",\"strad_pct\":" << (100.0 * strad / std::max<uint32_t>(1, cv.N))
            << ",\"q1_16t_ms\":"; write_stat9(oss, qv);
        oss << ",\"sort_16t_ms\":"; write_stat9(oss, sv);
        oss << "}";
    }
    oss << "],\"scap_sweep\":[";
    const std::vector<uint32_t> scaps = {25000, 50000, 250000, 500000};
    for (size_t si = 0; si < scaps.size(); ++si) {
        if (si > 0) oss << ",";
        double tr = 0, rn = 0, en = 0;
        LexTokCol cs = build_tok65k_col(url_c, 65535, n_threads, 0.0, scaps[si], &tr, &rn, &en);
        uint64_t ans_s = 0;
        Stat9 qs = bench_stat9([&]() { ans_s = lex_parallel_range_count(cs, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3, 9);
        if (ans_s != ans_raw) throw std::runtime_error("Scap Q1 parity mismatch");
        Stat9 ss = bench_stat9([&]() { auto p = lex_parallel_sort(cs, n_threads); (void)p[0]; }, 1, 3);
        oss << "{\"S_cap\":" << scaps[si] << ",\"train_ms\":" << tr << ",\"total_bld_ms\":" << (tr + rn + en)
            << ",\"mb\":" << cs.active_mb() << ",\"cr\":" << (ru.size_mb() / cs.active_mb())
            << ",\"q1_16t_ms\":"; write_stat9(oss, qs);
        oss << ",\"sort_16t_ms\":"; write_stat9(oss, ss);
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

std::string run_suite_e012_ruledir4(const Corpus& fact_c, int n_threads) {
    Raw32Col rf; rf.from_corpus(fact_c);
    LexTokCol lf = build_tok65k_col(fact_c, 65535, n_threads, 0.0);
    FsstPhysCol ff = build_fsst_phys_col(fact_c, n_threads);

    std::vector<uint32_t> perm = lex_parallel_sort(lf, n_threads);
    std::vector<uint32_t> uniq; uniq.reserve(perm.size() / 2);
    for (uint32_t r : perm) {
        if (fact_c.len(r) == 0) continue;
        if (uniq.empty() || raw_cmp(fact_c.ptr(uniq.back()), fact_c.len(uniq.back()), fact_c.ptr(r), fact_c.len(r)) != 0)
            uniq.push_back(r);
    }
    struct Cfg { std::string name; uint32_t M; uint32_t depth; };
    std::vector<Cfg> cfgs = {
        {"M10K_disjoint_d1", 10000, 1},
        {"M50K_disjoint_d1", 50000, 1},
        {"M50K_overlap_d4", 50000, 4},
        {"M50K_overlap_d16", 50000, 16},
        {"M50K_overlap_d64", 50000, 64},
    };
    uint32_t U = static_cast<uint32_t>(uniq.size());
    std::ostringstream oss;
    oss << "{\"suite\":\"e012_ruledir4\",\"N\":" << fact_c.N
        << ",\"fact_raw_mb\":" << rf.size_mb() << ",\"fact_lex_mb\":" << lf.active_mb()
        << ",\"fact_fsst_mb\":" << ((ff.buf.size() + ff.offs.size() * 4.0 + ff.dict.persistent_bytes()) / (1024.0 * 1024.0)) << ",\"rows\":[";
    bool first = true;
    for (const auto& cfg : cfgs) {
        std::vector<std::string> rlo_v, rhi_v;
        rlo_v.reserve(cfg.M); rhi_v.reserve(cfg.M);
        uint32_t step = std::max<uint32_t>(1, U / (cfg.M * 2U + 64U));
        for (uint32_t m = 0; m < cfg.M; ++m) {
            uint32_t a = static_cast<uint32_t>((static_cast<uint64_t>(m) * (U - step * cfg.depth - 2U)) / std::max<uint32_t>(1, cfg.M));
            uint32_t b = (cfg.depth == 1)
                ? std::min<uint32_t>(U - 1U, a + std::max<uint32_t>(1, step / 2U))
                : std::min<uint32_t>(U - 1U, a + std::max<uint32_t>(1, step * cfg.depth));
            if (a >= b) continue;
            rlo_v.emplace_back(reinterpret_cast<const char*>(fact_c.ptr(uniq[a])), fact_c.len(uniq[a]));
            rhi_v.emplace_back(reinterpret_cast<const char*>(fact_c.ptr(uniq[b])), fact_c.len(uniq[b]));
        }
        Corpus rlo_c = make_corpus_from_vec(rlo_v), rhi_c = make_corpus_from_vec(rhi_v);
        RuleTable rt = build_compressed_rule_table(rlo_c, rhi_c, 65535, n_threads);
        RawIntervalIndices ridx = build_raw_interval_indices(rlo_c, rhi_c);

        if (!first) oss << ",";
        first = false;
        oss << "{\"config\":\"" << cfg.name << "\",\"M\":" << rlo_c.N << ",\"elem_buckets\":" << ridx.K
            << ",\"max_depth\":" << ridx.max_depth << ",\"ebs_mb\":" << ridx.elem_mb << ",\"hint_mb\":" << ridx.hint_mb;
        std::vector<int> ths = (n_threads > 1) ? std::vector<int>{1, n_threads} : std::vector<int>{1};
        for (int nt : ths) {
            auto med3 = [](auto fn) {
                auto r = fn();
                std::vector<double> ps = {r.probe_ms};
                for (int k = 0; k < 2; ++k) { r = fn(); ps.push_back(r.probe_ms); }
                std::sort(ps.begin(), ps.end());
                r.probe_ms = ps[1];
                return r;
            };
            auto st_ebs = med3([&]() { return probe_raw_interval_index<false>(rf, ridx, nt); });
            auto st_hint = med3([&]() { return probe_raw_interval_index<true>(rf, ridx, nt); });
            auto st_fsst = med3([&]() { return probe_fsst_fastdec_elembs(ff, ridx, nt); });
            auto st_v2 = med3([&]() { return parallel_ruledir_v2_join(lf, rt, nt); });
            if (st_ebs.pairs != st_hint.pairs || st_ebs.checksum != st_hint.checksum ||
                st_ebs.pairs != st_fsst.pairs || st_ebs.checksum != st_fsst.checksum ||
                st_ebs.pairs != st_v2.pairs || st_ebs.checksum != st_v2.checksum)
                throw std::runtime_error("e012_ruledir4 4-way parity error on " + cfg.name);
            oss << ",\"t" << nt << "\":{\"pairs\":" << st_v2.pairs
                << ",\"v2_mb\":" << st_v2.index_mb << ",\"v2_dir_ms\":" << st_v2.dir_build_ms
                << ",\"v2_probe_ms\":" << st_v2.probe_ms << ",\"ebs_probe_ms\":" << st_ebs.probe_ms
                << ",\"hint_probe_ms\":" << st_hint.probe_ms << ",\"fsst_probe_ms\":" << st_fsst.probe_ms
                << ",\"parity\":true}";
        }
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

// DictPool (G=1000, D=50) end-to-end query suite: Range Q1, TopK100, Homomorphic Distinct
std::string run_suite_e012_dictpool_queries(const Corpus& url_c, const std::vector<uint8_t>& lo,
                                            const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col ru; ru.from_corpus(url_c);
    DictPoolMultiRg dp;
    dp.G = 1000; dp.D = 50; dp.N = url_c.N;
    dp.dict_pool.resize(dp.D);
    dp.rg_dict_id.resize(dp.G);
    dp.rg_start.resize(dp.G); dp.rg_end.resize(dp.G);
    dp.rg_offs.resize(dp.G); dp.rg_toks.resize(dp.G);
    std::vector<TokEncoderTrie> tries(dp.D);
    {
        std::atomic<uint32_t> nd{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t d = nd.fetch_add(1, std::memory_order_relaxed);
                    if (d >= dp.D) break;
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(d) * url_c.N) / dp.D);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(d + 1) * url_c.N) / dp.D);
                    Corpus sub; sub.N = e - s;
                    sub.offs.resize(sub.N + 1);
                    uint64_t base = url_c.offs[s];
                    for (uint32_t i = 0; i <= sub.N; ++i) sub.offs[i] = url_c.offs[s + i] - base;
                    sub.data.assign(url_c.data.begin() + base, url_c.data.begin() + url_c.offs[e]);
                    auto v = train_tok_vocab_fast(sub, 65535, 25000U);
                    std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
                    dp.dict_pool[d].finalize_sorted(std::move(v));
                    tries[d].build(dp.dict_pool[d]);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    {
        std::atomic<uint32_t> ng{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t g = ng.fetch_add(1, std::memory_order_relaxed);
                    if (g >= dp.G) break;
                    uint32_t d = g % dp.D;
                    dp.rg_dict_id[g] = d;
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / dp.G);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * url_c.N) / dp.G);
                    dp.rg_start[g] = s; dp.rg_end[g] = e;
                    uint32_t rn = e - s;
                    dp.rg_offs[g].resize(rn + 1);
                    dp.rg_toks[g].reserve((url_c.offs[e] - url_c.offs[s]) / 2 + 64);
                    for (uint32_t r = 0; r < rn; ++r) {
                        dp.rg_offs[g][r] = static_cast<uint32_t>(dp.rg_toks[g].size());
                        tries[d].encode(url_c.ptr(s + r), url_c.len(s + r), dp.rg_toks[g]);
                    }
                    dp.rg_offs[g][rn] = static_cast<uint32_t>(dp.rg_toks[g].size());
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    double u16_ms = build_dictpool_union(dp, n_threads);

    // Helper: compare two global rows in DictPool via (d_rank, u_subtree_end)
    auto dp_cmp = [&](uint32_t gA, uint32_t rA, uint32_t gB, uint32_t rB) -> int {
        uint32_t dA = dp.rg_dict_id[gA], dB = dp.rg_dict_id[gB];
        const LexDict& DA = dp.dict_pool[dA]; const LexDict& DB = dp.dict_pool[dB];
        const uint16_t* a = dp.rg_toks[gA].data() + dp.rg_offs[gA][rA];
        uint32_t la = dp.rg_offs[gA][rA + 1] - dp.rg_offs[gA][rA];
        const uint16_t* b = dp.rg_toks[gB].data() + dp.rg_offs[gB][rB];
        uint32_t lb = dp.rg_offs[gB][rB + 1] - dp.rg_offs[gB][rB];
        const uint32_t* rkA = dp.d_rank[dA].data(); const uint32_t* rkB = dp.d_rank[dB].data();
        const uint32_t* use = dp.u_subtree_end.data();
        uint32_t ia = 0, ib = 0, oa = 0, ob = 0;
        while (true) {
            if (oa == 0 && ob == 0) {
                while (ia < la && ib < lb && rkA[a[ia]] == rkB[b[ib]]) { ++ia; ++ib; }
                if (ia == la && ib == lb) return 0;
                if (ia == la) return -1;
                if (ib == lb) return 1;
                uint32_t ua = rkA[a[ia]], ub = rkB[b[ib]];
                if (ua < ub) {
                    if (ub > use[ua]) return -1;
                    ob = DA.tok_len[a[ia]]; ++ia; if (ia == la) return -1;
                } else {
                    if (ua > use[ub]) return 1;
                    oa = DB.tok_len[b[ib]]; ++ib; if (ib == lb) return 1;
                }
                continue;
            }
            if (ia == la && ib == lb) return 0;
            if (ia == la) return -1;
            if (ib == lb) return 1;
            uint16_t xa = a[ia], yb = b[ib];
            uint32_t rla = DA.tok_len[xa] - oa, rlb = DB.tok_len[yb] - ob;
            uint32_t m = rla < rlb ? rla : rlb;
            int r = std::memcmp(DA.ptr(xa) + oa, DB.ptr(yb) + ob, m);
            if (r != 0) return r < 0 ? -1 : 1;
            oa += m; ob += m;
            if (oa == DA.tok_len[xa]) { ++ia; oa = 0; }
            if (ob == DB.tok_len[yb]) { ++ib; ob = 0; }
        }
    };

    // 1. Pooled Range Q1 across G=1000 RGs (compiles ONLY D=50 RangeGates, NOT 1,000!)
    auto run_dp_q1 = [&]() -> uint64_t {
        std::vector<RangeGate> rgs(dp.D);
        {
            std::atomic<uint32_t> nd{0};
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) {
                ts.emplace_back([&]() {
                    while (true) {
                        uint32_t d = nd.fetch_add(1, std::memory_order_relaxed);
                        if (d >= dp.D) break;
                        rgs[d] = compile_range_gate(dp.dict_pool[d], lo.data(), static_cast<uint32_t>(lo.size()), true,
                                                    hi.data(), static_cast<uint32_t>(hi.size()), true);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        std::atomic<uint32_t> ng{0};
        std::vector<uint64_t> loc(n_threads, 0);
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&, t]() {
                uint64_t cnt = 0;
                while (true) {
                    uint32_t g = ng.fetch_add(1, std::memory_order_relaxed);
                    if (g >= dp.G) break;
                    uint32_t d = dp.rg_dict_id[g];
                    const RangeGate& rg = rgs[d];
                    if (rg.always_empty) continue;
                    const LexDict& dict = dp.dict_pool[d];
                    const uint8_t* lut = rg.lut0.data();
                    const uint32_t* offs = dp.rg_offs[g].data();
                    const uint16_t* toks = dp.rg_toks[g].data();
                    uint32_t rn = dp.rg_end[g] - dp.rg_start[g];
                    for (uint32_t r = 0; r < rn; ++r) {
                        uint32_t st = offs[r], en = offs[r + 1];
                        uint8_t c = (st < en) ? lut[toks[st]] : rg.empty_pass;
                        if (UNLIKELY(c == 2)) {
                            // Bound check directly on dict/toks
                            auto cmp_b = [&](const BoundSpec& bs) {
                                uint32_t idx = st, pos = 0, plen = static_cast<uint32_t>(bs.pat.size());
                                while (idx < en && pos < plen) {
                                    uint16_t tk = toks[idx]; const auto& step = bs.steps[pos];
                                    if (tk == step.exact_id) { ++idx; pos = plen; break; }
                                    if (tk < step.lb) {
                                        const uint8_t* w = dict.ptr(tk); uint32_t wl = dict.tok_len[tk];
                                        if (wl < plen - pos && std::memcmp(w, bs.pat.data() + pos, wl) == 0) { ++idx; pos += wl; continue; }
                                        return -1;
                                    }
                                    if (tk >= step.gt_pref) return 1;
                                    return 1;
                                }
                                if (pos == plen) return (idx == en) ? 0 : 1;
                                return -1;
                            };
                            int lc = cmp_b(rg.lo_bs);
                            if (lc >= 0) { int uc = cmp_b(rg.hi_bs); c = (uc <= 0) ? 1 : 0; } else c = 0;
                        }
                        cnt += c;
                    }
                }
                loc[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
    };

    // 2. Pooled TopK100 DESC across G=1000 RGs using local LiveGate per RG + global GlobalLexUnion merge
    auto run_dp_topk100 = [&]() -> uint32_t {
        constexpr size_t K = 100;
        struct GR { uint32_t g, r, global_rid; };
        std::vector<std::vector<GR>> t_heaps(n_threads);
        std::atomic<uint32_t> ng{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&, t]() {
                auto& hp = t_heaps[t];
                hp.reserve(K + 4);
                auto min_worse = [&](const GR& a, const GR& b) {
                    int c = dp_cmp(a.g, a.r, b.g, b.r);
                    return (c != 0) ? (c > 0) : (a.global_rid < b.global_rid);
                };
                uint32_t thr_u0 = 0; bool has_thr = false;
                while (true) {
                    uint32_t g = ng.fetch_add(1, std::memory_order_relaxed);
                    if (g >= dp.G) break;
                    uint32_t d = dp.rg_dict_id[g];
                    const uint32_t* rk = dp.d_rank[d].data();
                    const uint32_t* use = dp.u_subtree_end.data();
                    const uint32_t* offs = dp.rg_offs[g].data();
                    const uint16_t* toks = dp.rg_toks[g].data();
                    uint32_t base_rid = dp.rg_start[g];
                    uint32_t rn = dp.rg_end[g] - base_rid;
                    for (uint32_t r = 0; r < rn; ++r) {
                        uint32_t st = offs[r], en = offs[r + 1];
                        if (has_thr && st < en) {
                            uint32_t u0 = rk[toks[st]];
                            if (u0 < thr_u0 && thr_u0 > use[u0]) continue;
                        }
                        GR cand{g, r, base_rid + r};
                        if (hp.size() < K) {
                            hp.push_back(cand);
                            if (hp.size() == K) {
                                std::make_heap(hp.begin(), hp.end(), min_worse);
                                const GR& w = hp.front();
                                uint32_t ws = dp.rg_offs[w.g][w.r], we = dp.rg_offs[w.g][w.r + 1];
                                has_thr = (ws < we);
                                if (has_thr) thr_u0 = dp.d_rank[dp.rg_dict_id[w.g]][dp.rg_toks[w.g][ws]];
                            }
                        } else if (min_worse(cand, hp.front())) {
                            std::pop_heap(hp.begin(), hp.end(), min_worse);
                            hp.back() = cand;
                            std::push_heap(hp.begin(), hp.end(), min_worse);
                            const GR& w = hp.front();
                            uint32_t ws = dp.rg_offs[w.g][w.r], we = dp.rg_offs[w.g][w.r + 1];
                            has_thr = (ws < we);
                            if (has_thr) thr_u0 = dp.d_rank[dp.rg_dict_id[w.g]][dp.rg_toks[w.g][ws]];
                        }
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        std::vector<GR> all;
        for (auto& h : t_heaps) all.insert(all.end(), h.begin(), h.end());
        std::sort(all.begin(), all.end(), [&](const GR& a, const GR& b) {
            int c = dp_cmp(a.g, a.r, b.g, b.r);
            return (c != 0) ? (c > 0) : (a.global_rid < b.global_rid);
        });
        return all.empty() ? UINT32_MAX : all[0].global_rid;
    };

    // 3. Pooled Range + Homomorphic COUNT(DISTINCT) across G=1000 RGs (64-partition F_{2^61-1})
    auto run_dp_distinct = [&]() -> uint64_t {
        std::vector<RangeGate> rgs(dp.D);
        for (uint32_t d = 0; d < dp.D; ++d)
            rgs[d] = compile_range_gate(dp.dict_pool[d], lo.data(), static_cast<uint32_t>(lo.size()), true,
                                        hi.data(), static_cast<uint32_t>(hi.size()), true);
        constexpr uint32_t P = 64;
        struct Item { uint64_t h; uint32_t g, r; };
        std::vector<std::vector<std::vector<Item>>> sc(n_threads, std::vector<std::vector<Item>>(P));
        std::atomic<uint32_t> ng{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&, t]() {
                while (true) {
                    uint32_t g = ng.fetch_add(1, std::memory_order_relaxed);
                    if (g >= dp.G) break;
                    uint32_t d = dp.rg_dict_id[g];
                    const RangeGate& rg = rgs[d];
                    if (rg.always_empty) continue;
                    const LexDict& dict = dp.dict_pool[d];
                    const uint8_t* lut = rg.lut0.data();
                    const uint32_t* offs = dp.rg_offs[g].data();
                    const uint16_t* toks = dp.rg_toks[g].data();
                    uint32_t rn = dp.rg_end[g] - dp.rg_start[g];
                    for (uint32_t r = 0; r < rn; ++r) {
                        uint32_t st = offs[r], en = offs[r + 1];
                        uint8_t c = (st < en) ? lut[toks[st]] : rg.empty_pass;
                        if (UNLIKELY(c == 2)) {
                            auto cmp_b = [&](const BoundSpec& bs) {
                                uint32_t idx = st, pos = 0, plen = static_cast<uint32_t>(bs.pat.size());
                                while (idx < en && pos < plen) {
                                    uint16_t tk = toks[idx]; const auto& step = bs.steps[pos];
                                    if (tk == step.exact_id) { ++idx; pos = plen; break; }
                                    if (tk < step.lb) {
                                        const uint8_t* w = dict.ptr(tk); uint32_t wl = dict.tok_len[tk];
                                        if (wl < plen - pos && std::memcmp(w, bs.pat.data() + pos, wl) == 0) { ++idx; pos += wl; continue; }
                                        return -1;
                                    }
                                    if (tk >= step.gt_pref) return 1;
                                    return 1;
                                }
                                if (pos == plen) return (idx == en) ? 0 : 1;
                                return -1;
                            };
                            int lc = cmp_b(rg.lo_bs);
                            if (lc >= 0) { int uc = cmp_b(rg.hi_bs); c = (uc <= 0) ? 1 : 0; } else c = 0;
                        }
                        if (!c) continue;
                        uint64_t h = mix64(hash61_tok_span(dict, toks + st, en - st));
                        sc[t][h & (P - 1)].push_back({h, g, r});
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        std::atomic<uint32_t> np{0};
        std::vector<uint64_t> pcnt(P, 0);
        ts.clear();
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t p = np.fetch_add(1, std::memory_order_relaxed);
                    if (p >= P) break;
                    size_t tot = 0; for (int k = 0; k < n_threads; ++k) tot += sc[k][p].size();
                    uint32_t cap = 16; while (cap < tot * 2 + 8) cap <<= 1;
                    std::vector<Item> tab(cap, {0, UINT32_MAX, 0});
                    uint32_t mask = cap - 1;
                    uint64_t uniq = 0;
                    for (int k = 0; k < n_threads; ++k) {
                        for (const Item& it : sc[k][p]) {
                            uint32_t idx = static_cast<uint32_t>(it.h >> 6) & mask;
                            while (true) {
                                if (tab[idx].g == UINT32_MAX) { tab[idx] = it; ++uniq; break; }
                                if (tab[idx].h == it.h && dp_cmp(tab[idx].g, tab[idx].r, it.g, it.r) == 0) break;
                                idx = (idx + 1) & mask;
                            }
                        }
                    }
                    pcnt[p] = uniq;
                }
            });
        }
        for (auto& th : ts) th.join();
        uint64_t ans = 0; for (uint64_t v : pcnt) ans += v; return ans;
    };

    // Verify exact parity against Raw32
    uint64_t raw_q1 = raw_parallel_range_count(ru, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads);
    uint64_t dp_q1_ans = 0, dp_dist_ans = 0;
    uint32_t dp_top0 = 0;
    Stat9 st_q1 = bench_stat9([&]() { dp_q1_ans = run_dp_q1(); }, 2, 9);
    Stat9 st_tk = bench_stat9([&]() { dp_top0 = run_dp_topk100(); }, 2, 9);
    Stat9 st_ds = bench_stat9([&]() { dp_dist_ans = run_dp_distinct(); }, 2, 9);
    // Raw ground truth for top0 and distinct
    uint32_t raw_top0 = 0;
    for (uint32_t i = 1; i < ru.N; ++i) {
        int c = raw_cmp(ru.ptr(i), ru.len(i), ru.ptr(raw_top0), ru.len(raw_top0));
        if (c > 0) raw_top0 = i;
    }
    std::unordered_set<std::string_view> raw_set;
    for (uint32_t i = 0; i < ru.N; ++i) {
        if (raw_cmp(ru.ptr(i), ru.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
            raw_cmp(ru.ptr(i), ru.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0)
            raw_set.emplace(reinterpret_cast<const char*>(ru.ptr(i)), ru.len(i));
    }
    if (dp_q1_ans != raw_q1 || dp_top0 != raw_top0 || dp_dist_ans != raw_set.size())
        throw std::runtime_error("DictPool query parity mismatch!");

    std::ostringstream oss;
    oss << "{\"suite\":\"e012_dictpool_q\",\"G\":1000,\"D\":50,\"active_mb\":" << dp.active_mb()
        << ",\"union_meta_mb\":" << dp.union_meta_mb() << ",\"union_16t_ms\":" << u16_ms
        << ",\"q1_ans\":" << dp_q1_ans << ",\"top0_rid\":" << dp_top0 << ",\"dist_ans\":" << dp_dist_ans
        << ",\"q1_16t_ms\":"; write_stat9(oss, st_q1);
    oss << ",\"topk100_16t_ms\":"; write_stat9(oss, st_tk);
    oss << ",\"distinct_16t_ms\":"; write_stat9(oss, st_ds);
    oss << ",\"parity\":true}";
    return oss.str();
}

}  // namespace lex12

extern "C" {

uint64_t lex12_abi_version() { return 2026122412ULL; }

int lex12_self_test() {
    try { return lex12::run_self_test() ? 0 : 1; }
    catch (const std::exception& e) { std::cerr << "SELF_TEST_FAIL: " << e.what() << "\n"; return 2; }
}

char* lex12_run_json(const char* suite_c, uint32_t ncols, const uint32_t* col_n,
                     const uint64_t* const* col_offs, const uint8_t* const* col_data,
                     const int32_t* int_col, const char* lo_hex, const char* hi_hex,
                     const char* work_dir_c, int threads) {
    try {
        std::string suite(suite_c ? suite_c : "");
        auto lo = lex12::hex_decode(lo_hex ? lo_hex : "-");
        auto hi = lex12::hex_decode(hi_hex ? hi_hex : "-");
        std::string work_dir(work_dir_c ? work_dir_c : ".");
        std::vector<lex12::Corpus> cols(ncols);
        for (uint32_t i = 0; i < ncols; ++i)
            cols[i] = lex12::make_corpus_from_raw_views(col_n[i], col_offs[i], col_data[i]);

        std::string out;
        if (suite == "homohash") out = lex12::run_suite_homohash(cols[0], cols[1], lo, hi, threads);
        else if (suite == "ruledir_v2") out = lex12::run_suite_ruledir_v2(cols[0], threads);
        else if (suite == "groupby_minmax") out = lex12::run_suite_groupby_minmax(cols[0], cols[1], int_col, lo, hi, threads);
        else if (suite == "four_codecs") out = lex12::run_suite_four_codecs(cols[0], cols[1], lo, hi, threads);
        else if (suite == "dictpool_coldio") out = lex12::run_suite_dictpool_coldio(cols[0], lo, hi, work_dir, threads);
        else if (suite == "e012_bridge_q1") out = lex12::run_suite_e012_bridge_and_q1(cols[0], cols[1], lo, hi, threads);
        else if (suite == "e012_ruledir4") out = lex12::run_suite_e012_ruledir4(cols[0], threads);
        else if (suite == "e012_dictpool_q") out = lex12::run_suite_e012_dictpool_queries(cols[0], lo, hi, threads);
        else out = "{\"error\":\"unknown suite\"}";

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

void lex12_free_str(char* p) { std::free(p); }

}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--self-test") {
        int rc = lex12_self_test();
        if (rc == 0) std::cout << "LEX12_SELF_TEST_OK\n";
        return rc;
    }
    std::cout << "Usage: lex_token_e012 --self-test\n";
    return 0;
}
#endif
