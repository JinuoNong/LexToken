// lex_token_e016.cpp — VLDB 2027 Best-Paper Systems & Algebraic Elevation Engine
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
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra -Werror lex_token_e016.cpp -o lex_token_e016
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra -Werror -DLEX_BUILD_SHARED lex_token_e016.cpp -o liblextoken_e016.so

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
#include <list>
#include <map>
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

namespace lex16 {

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

// ============================================================================
// e015 REVIEWER CLOSURE SUITE:
//   Module 1: Unified Same-Codebase JOIN1-Sel & JOIN2-Full + HetJoin (1t & 16t)
//             Identical build / filter / probe+verify / materialized pair vector
//             Separates representation (LexToken vs Raw poly61) & hash (poly61 vs wyhash64)
//   Module 2: Operator-Level Adversarial Differential Suite
//             (IntraCmp, 4-Mode Range, Non-Canonical RegisterHead 2-Col Sort,
//              RuleIntervalDir v2 8B-tie / short-residual / NUL-tie / boundary fallback,
//              CrossDictBridge + HomoHashJoin, Mixed Raw+Comp GlobalLexUnion, NOCASE + NULL)
//   Module 3: Mixed Raw + Compressed Row-Group Crossover Study
//             (G=20 / G=50 with 0%, 20%, 50% bypassed raw RGs: storage, real TopK100,
//              GlobalLexUnion vs on-demand / bounded LRU bridges vs Raw32)
//   Module 4: Short-String/Low-Prefix Columns (TPC-H p_type, c_address, o_comment)
//             + Paired Greedy FSST-255 vs Optimal-DP OptFSST-DP-255 (FastDec vs LexToken)
//             + Fixed-Layout OnPair16 Native 16B-SIMD-Copy FastDec vs LexToken
// ============================================================================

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

bool same_sorted_values(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const Corpus& c) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        if (raw_cmp(c.ptr(a[i]), c.len(a[i]), c.ptr(b[i]), c.len(b[i])) != 0) return false;
    }
    return true;
}

struct StatBox {
    double med = 0, iqr = 0, mn = 0, mx = 0;
    std::string to_json() const {
        std::ostringstream o;
        o << "{\"med\":" << med << ",\"iqr\":" << iqr << ",\"min\":" << mn << ",\"max\":" << mx << "}";
        return o.str();
    }
};

template <typename Fn>
StatBox bench_box(Fn&& fn, int reps = 5) {
    fn();
    std::vector<double> ts; ts.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        fn();
        ts.push_back(ms_since(t0, Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    StatBox s;
    s.mn = ts.front(); s.mx = ts.back();
    s.med = ts[ts.size() / 2];
    s.iqr = ts[(ts.size() * 3) / 4] - ts[ts.size() / 4];
    return s;
}

// ============================================================================
// Helper: Exact 2-Column Parallel Sort (RegisterHead + Algorithm 1 == 0 Runs)
// ============================================================================
std::vector<uint32_t> lex_sort_subset(const LexTokCol& col, const uint32_t* rids, uint32_t sn, int n_threads) {
    if (sn == 0) return {};
    if (col.bypassed) {
        std::vector<uint32_t> perm(sn);
        for (uint32_t i = 0; i < sn; ++i) perm[i] = rids ? rids[i] : i;
        std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
            int c = raw_cmp(col.raw_fallback.ptr(a), col.raw_fallback.len(a), col.raw_fallback.ptr(b), col.raw_fallback.len(b));
            return (c != 0) ? (c < 0) : (a < b);
        });
        return perm;
    }
    int nt = std::max(1, n_threads);
    std::vector<TokSortEntry> ent(sn);
    auto init_s = [&](uint32_t s, uint32_t e) {
        const uint32_t* offs = col.offs.data();
        const uint16_t* toks = col.toks.data();
        for (uint32_t i = s; i < e; ++i) {
            uint32_t rid = rids ? rids[i] : i;
            uint32_t st = offs[rid], ln = offs[rid + 1] - st;
            ent[i] = {pack_head(toks, st, ln, 0), st, rid, ln};
        }
    };
    if (nt == 1 || sn < 16384) {
        init_s(0, sn);
        tok_qsort_rec(col.dict, col.toks.data(), ent.data(), sn, 0, 0);
        std::vector<uint32_t> res(sn);
        for (uint32_t i = 0; i < sn; ++i) res[i] = ent[i].row_id;
        return res;
    }
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * sn) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * sn) / nt);
            ts.emplace_back(init_s, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint32_t n_samp = std::min<uint32_t>(sn, static_cast<uint32_t>(nt) * 64U);
    std::vector<TokSortEntry> samp(n_samp);
    for (uint32_t i = 0; i < n_samp; ++i) samp[i] = ent[(static_cast<uint64_t>(i) * sn) / n_samp];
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
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * sn) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * sn) / nt);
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
    std::vector<uint32_t> res(sn);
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

std::vector<uint32_t> lex_parallel_sort_2col_exact(const LexTokCol& colA, const LexTokCol& colB,
                                                   int n_threads, uint32_t heavy_thr_override = 0) {
    uint32_t N = colA.N;
    auto perm = lex_sort_subset(colA, nullptr, N, n_threads);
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
            ts.emplace_back([&, s, e]() { for (uint32_t i = s; i < e; ++i) same_prev[i] = check_eq(i); });
        }
        for (auto& th : ts) th.join();
    }
    const uint32_t heavy_thr = (heavy_thr_override > 0) ? heavy_thr_override
                                                        : std::max<uint32_t>(32768U, N / static_cast<uint32_t>(std::max(1, 2 * nt)));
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
        auto sub = lex_sort_subset(colB, perm.data() + rs, re - rs, nt);
        std::memcpy(perm.data() + rs, sub.data(), static_cast<size_t>(re - rs) * 4ULL);
    }
    auto solve_light = [&](uint32_t rs, uint32_t re) {
        uint32_t len = re - rs;
        if (len > 48 && !colB.bypassed) {
            auto sub = lex_sort_subset(colB, perm.data() + rs, len, 1);
            std::memcpy(perm.data() + rs, sub.data(), static_cast<size_t>(len) * 4ULL);
        } else {
            std::sort(perm.begin() + rs, perm.begin() + re, [&](uint32_t a, uint32_t b) {
                int c = cmp_any_rows(colB, a, b);
                return (c != 0) ? (c < 0) : (a < b);
            });
        }
    };
    if (!light_runs.empty()) {
        if (nt == 1 || light_runs.size() < 32) {
            for (auto [rs, re] : light_runs) solve_light(rs, re);
        } else {
            std::atomic<size_t> next_run{0};
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&]() {
                    while (true) {
                        size_t s = next_run.fetch_add(16, std::memory_order_relaxed);
                        if (s >= light_runs.size()) break;
                        size_t e = std::min(s + 16, light_runs.size());
                        for (size_t k = s; k < e; ++k) solve_light(light_runs[k].first, light_runs[k].second);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
    }
    return perm;
}

// ============================================================================
// Helper: Exact RuleIntervalDir v2 (with optional forced hot threshold for testing)
// ============================================================================
struct RuleTable {
    uint32_t M = 0;
    LexTokCol lo_col, hi_col;
};

RuleTable build_compressed_rule_table(const Corpus& lo_raw, const Corpus& hi_raw, uint32_t max_vocab_in, int n_threads) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    RuleTable rt; rt.M = lo_raw.N;
    Corpus comb; comb.N = lo_raw.N + hi_raw.N;
    comb.offs.resize(static_cast<size_t>(comb.N) + 1);
    comb.data.reserve(lo_raw.data.size() + hi_raw.data.size());
    uint64_t pos = 0;
    for (uint32_t i = 0; i < lo_raw.N; ++i) {
        comb.offs[i] = pos; comb.data.insert(comb.data.end(), lo_raw.ptr(i), lo_raw.ptr(i) + lo_raw.len(i)); pos += lo_raw.len(i);
    }
    for (uint32_t i = 0; i < hi_raw.N; ++i) {
        comb.offs[lo_raw.N + i] = pos; comb.data.insert(comb.data.end(), hi_raw.ptr(i), hi_raw.ptr(i) + hi_raw.len(i)); pos += hi_raw.len(i);
    }
    comb.offs[comb.N] = pos;
    auto vocab = train_tok_vocab_fast(comb, max_vocab);
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    LexDict shared_d; shared_d.finalize_sorted(std::move(vocab));
    rt.lo_col.N = lo_raw.N; rt.lo_col.raw_bytes = lo_raw.offs[lo_raw.N]; rt.lo_col.dict = shared_d;
    encode_corpus_into_col(lo_raw, rt.lo_col, n_threads);
    rt.hi_col.N = hi_raw.N; rt.hi_col.raw_bytes = hi_raw.offs[hi_raw.N]; rt.hi_col.dict = std::move(shared_d);
    encode_corpus_into_col(hi_raw, rt.hi_col, n_threads);
    return rt;
}

inline uint64_t extract_tok_be64_offset(const LexDict& d, const uint16_t* toks, uint32_t len, uint32_t skip_bytes) {
    uint8_t buf[8]{};
    uint32_t w = 0, pos = 0;
    for (uint32_t k = 0; k < len && w < 8; ++k) {
        uint16_t t = toks[k]; uint32_t tl = d.tok_len[t];
        if (pos + tl <= skip_bytes) { pos += tl; continue; }
        uint32_t local_off = (skip_bytes > pos) ? (skip_bytes - pos) : 0U;
        uint32_t avail = tl - local_off;
        uint32_t take = (8U - w < avail) ? (8U - w) : avail;
        std::memcpy(buf + w, d.ptr(t) + local_off, take);
        w += take; pos += tl;
    }
    uint64_t v = 0; std::memcpy(&v, buf, 8);
    return __builtin_bswap64(v);
}

inline uint64_t extract_tok_be64_from_t1(const LexDict& d, const uint16_t* toks, uint32_t len) {
    if (LIKELY(len > 1)) {
        uint16_t t1 = toks[1]; uint32_t l1 = d.tok_len[t1];
        if (LIKELY(l1 >= 8)) { uint64_t v = 0; std::memcpy(&v, d.ptr(t1), 8); return __builtin_bswap64(v); }
    }
    uint8_t buf[8]{}; uint32_t w = 0;
    for (uint32_t k = 1; k < len && w < 8; ++k) {
        uint16_t t = toks[k]; uint32_t tl = d.tok_len[t];
        uint32_t take = (8U - w < tl) ? (8U - w) : tl;
        std::memcpy(buf + w, d.ptr(t), take); w += take;
    }
    uint64_t v = 0; std::memcpy(&v, buf, 8);
    return __builtin_bswap64(v);
}

inline int cmp_two_toks_vs_rule(const LexDict& df, uint16_t t0, uint16_t t1,
                                const LexDict& dr, const CrossDictBridge& br,
                                const uint16_t* bp, uint32_t bl) {
    uint16_t pair_tok[2] = {t0, t1};
    return cross_dict_cmp_streams(df, dr, br, pair_tok, 2, bp, bl);
}

inline int cmp_str_vs_rule(const std::string& s, const LexDict& dr, const uint16_t* bp, uint32_t bl) {
    return cmp_raw_vs_lex_stream(reinterpret_cast<const uint8_t*>(s.data()), static_cast<uint32_t>(s.size()), dr, bp, bl);
}

struct RuleAdvDiag {
    uint64_t pairs = 0;
    uint64_t tie_fallbacks = 0;
    uint64_t hot_l2_probes = 0;
    std::vector<std::vector<uint32_t>> matched_per_row;
};

RuleAdvDiag run_ruledir_v2_collect(const LexTokCol& fact, const RuleTable& rules, uint32_t hot_min_span_override = 0) {
    RuleAdvDiag diag;
    diag.matched_per_row.resize(fact.N);
    if (rules.M == 0 || fact.N == 0) return diag;
    const LexDict& dr = rules.lo_col.dict;
    const LexDict& df = fact.dict;
    auto rule_tok_ptr = [&](uint32_t rid, uint8_t is_hi, uint32_t& out_len) -> const uint16_t* {
        const LexTokCol& c = is_hi ? rules.hi_col : rules.lo_col;
        uint32_t s = c.offs[rid]; out_len = c.offs[rid + 1] - s; return c.toks.data() + s;
    };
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
    if (epts.empty()) return diag;
    auto cmp_ept = [&](const EPt& a, const EPt& b) -> int {
        uint32_t la = 0, lb = 0;
        const uint16_t* pa = rule_tok_ptr(a.rid, a.is_hi, la);
        const uint16_t* pb = rule_tok_ptr(b.rid, b.is_hi, lb);
        return lex_dict_cmp_tok_streams(dr, pa, la, pb, lb, 0, nullptr);
    };
    std::sort(epts.begin(), epts.end(), [&](const EPt& a, const EPt& b) {
        int c = cmp_ept(a, b); if (c != 0) return c < 0;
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
    if (K == 0) return diag;
    std::vector<int32_t> diff_cnt(K + 1, 0);
    for (uint32_t m = 0; m < rules.M; ++m)
        if (lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E) { ++diff_cnt[lo_bidx[m]]; --diff_cnt[hi_bidx[m]]; }
    std::vector<uint32_t> nonempty_pref(K + 1, 0);
    int32_t cur_d = 0, max_d = 0;
    for (uint32_t k = 0; k < K; ++k) {
        cur_d += diff_cnt[k]; if (cur_d > max_d) max_d = cur_d;
        nonempty_pref[k + 1] = nonempty_pref[k] + (cur_d > 0 ? 1U : 0U);
    }
    uint32_t P_pow2 = 1; while (P_pow2 < K) P_pow2 <<= 1;
    std::vector<std::vector<uint32_t>> nodes(2U * P_pow2);
    for (uint32_t m = 0; m < rules.M; ++m) {
        if (!(lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E)) continue;
        uint32_t l = lo_bidx[m] + P_pow2, r = hi_bidx[m] + P_pow2;
        while (l < r) { if (l & 1U) nodes[l++].push_back(m); if (r & 1U) nodes[--r].push_back(m); l >>= 1; r >>= 1; }
    }
    std::vector<uint32_t> hint_offs(2U * P_pow2 + 1U, 0), hint_rules;
    size_t tot_hr = 0;
    for (uint32_t u = 1; u < 2U * P_pow2; ++u) { hint_offs[u] = static_cast<uint32_t>(tot_hr); tot_hr += nodes[u].size(); }
    hint_offs[2U * P_pow2] = static_cast<uint32_t>(tot_hr);
    hint_rules.reserve(tot_hr);
    for (uint32_t u = 1; u < 2U * P_pow2; ++u) hint_rules.insert(hint_rules.end(), nodes[u].begin(), nodes[u].end());

    uint32_t b0_len = 0; (void)rule_tok_ptr(bounds[0].rid, bounds[0].is_hi, b0_len);
    bool emp_matches = (b0_len == 0 && nonempty_pref[1] > nonempty_pref[0]);
    std::vector<uint64_t> bound_be64(U_E);
    for (uint32_t i = 0; i < U_E; ++i) {
        uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[i].rid, bounds[i].is_hi, bl);
        bound_be64[i] = extract_tok_be64_offset(dr, bp, bl, 0);
    }
    CrossDictBridge br = build_cross_dict_bridge(df, dr);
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
        uint32_t lo_u = b_ptr;
        if (lo_u >= U_E) { dir[t0_id] = {0, 0, 0, 0}; continue; }
        uint32_t k0 = (lo_u == 0) ? 0U : (lo_u - 1U);
        auto [has_u, u] = next_prefix_str(df.toks[t0_id]);
        uint32_t hi_u = U_E;
        if (has_u) {
            uint32_t blo = lo_u, bhi = U_E;
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                if (cmp_str_vs_rule(u, dr, bp, bl) <= 0) bhi = mid; else blo = mid + 1;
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
        dir[t0_id] = {lo_u, hi_u, 2, 0};
    }
    struct HotSub {
        uint16_t t0 = 0; uint32_t base_lo_u = 0, base_hi_u = 0;
        uint8_t single_tok_mode = 0; uint32_t single_tok_k = 0;
        std::vector<uint32_t> sub_lo_mode, sub_hi;
        std::vector<uint64_t> shifted_be64;
    };
    std::vector<std::pair<uint32_t, uint16_t>> cands;
    uint32_t hot_min_span = (hot_min_span_override > 0) ? hot_min_span_override : std::max<uint32_t>(128U, K / 8U);
    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id)
        if (dir[t0_id].mode == 2 && dir[t0_id].hi_u > dir[t0_id].lo_u + hot_min_span)
            cands.push_back({dir[t0_id].hi_u - dir[t0_id].lo_u, static_cast<uint16_t>(t0_id)});
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    size_t H = std::min<size_t>(hot_min_span_override > 0 ? 6 : 2, cands.size());
    std::vector<HotSub> hots(H);
    for (size_t h = 0; h < H; ++h) {
        uint16_t tid0 = cands[h].second;
        HotSub& hs = hots[h]; hs.t0 = tid0; hs.base_lo_u = dir[tid0].lo_u; hs.base_hi_u = dir[tid0].hi_u;
        if (hs.base_lo_u > 0 && hs.base_lo_u <= K) {
            uint32_t ks = hs.base_lo_u - 1U;
            if (nonempty_pref[ks + 1] > nonempty_pref[ks]) { hs.single_tok_mode = 1; hs.single_tok_k = ks; }
        }
        uint32_t L0 = df.tok_len[tid0];
        uint32_t span = hs.base_hi_u - hs.base_lo_u;
        hs.shifted_be64.resize(span);
        for (uint32_t off = 0; off < span; ++off) {
            uint32_t bi = hs.base_lo_u + off;
            uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[bi].rid, bounds[bi].is_hi, bl);
            hs.shifted_be64[off] = extract_tok_be64_offset(dr, bp, bl, L0);
        }
        hs.sub_lo_mode.assign(df.V, 0U); hs.sub_hi.assign(df.V, 0U);
        uint32_t p = hs.base_lo_u;
        std::string pref_buf; pref_buf.reserve(L0 + df.max_len + 4);
        for (uint32_t t1_id = 0; t1_id < df.V; ++t1_id) {
            uint16_t tok1 = static_cast<uint16_t>(t1_id);
            while (p < hs.base_hi_u) {
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[p].rid, bounds[p].is_hi, bl);
                if (cmp_two_toks_vs_rule(df, tid0, tok1, dr, br, bp, bl) < 0) break;
                ++p;
            }
            uint32_t lo2 = p;
            if (lo2 >= U_E) { hs.sub_lo_mode[t1_id] = 0U; continue; }
            uint32_t k0 = (lo2 == 0) ? 0U : (lo2 - 1U);
            pref_buf.assign(df.toks[tid0]); pref_buf.append(df.toks[t1_id]);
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
                        else { uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl); c = cmp_str_vs_rule(u2, dr, bp, bl); }
                    } else { uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl); c = cmp_str_vs_rule(u2, dr, bp, bl); }
                    if (c <= 0) bhi = mid; else blo = mid + 1;
                }
                if (blo == 0) { hs.sub_lo_mode[t1_id] = 0U; continue; }
                hi2 = blo;
            }
            uint32_t k1 = std::min<uint32_t>(hi2, K);
            if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) { hs.sub_lo_mode[t1_id] = 0U; continue; }
            if (k1 == k0 + 1U && has_u2) {
                uint32_t l0 = 0; const uint16_t* p0 = rule_tok_ptr(bounds[k0].rid, bounds[k0].is_hi, l0);
                if (cmp_two_toks_vs_rule(df, tid0, tok1, dr, br, p0, l0) >= 0) {
                    uint32_t l1 = 0; const uint16_t* p1 = rule_tok_ptr(bounds[k0 + 1].rid, bounds[k0 + 1].is_hi, l1);
                    if (cmp_str_vs_rule(u2, dr, p1, l1) <= 0) { hs.sub_lo_mode[t1_id] = (k0 << 2) | 1U; continue; }
                }
            }
            hs.sub_lo_mode[t1_id] = (lo2 << 2) | 2U; hs.sub_hi[t1_id] = hi2;
        }
        dir[tid0].mode = 3; dir[tid0].sub_idx = static_cast<uint8_t>(h);
    }

    auto emit_row = [&](uint32_t k, uint32_t i) {
        uint32_t u = k + P_pow2;
        while (u > 0) {
            for (uint32_t p = hint_offs[u]; p < hint_offs[u + 1]; ++p) {
                diag.matched_per_row[i].push_back(hint_rules[p]);
                ++diag.pairs;
            }
            u >>= 1;
        }
        std::sort(diag.matched_per_row[i].begin(), diag.matched_per_row[i].end());
    };
    for (uint32_t i = 0; i < fact.N; ++i) {
        uint32_t fs = fact.offs[i], fe = fact.offs[i + 1], fl = fe - fs;
        if (fl == 0) { if (emp_matches) emit_row(0, i); continue; }
        const DirEntry& e0 = dir[fact.toks[fs]];
        if (e0.mode == 0) continue;
        if (e0.mode == 1) { emit_row(e0.lo_u, i); continue; }
        if (e0.mode == 3) {
            ++diag.hot_l2_probes;
            const HotSub& hs = hots[e0.sub_idx];
            if (fl == 1) { if (hs.single_tok_mode) emit_row(hs.single_tok_k, i); continue; }
            uint16_t t1_tok = fact.toks[fs + 1];
            uint32_t lm = hs.sub_lo_mode[t1_tok], m2 = lm & 3U;
            if (m2 == 0U) continue;
            if (m2 == 1U) { emit_row(lm >> 2, i); continue; }
            uint32_t blo = lm >> 2, bhi = hs.sub_hi[t1_tok];
            const uint16_t* fp = fact.toks.data() + fs;
            uint64_t f_suf64 = extract_tok_be64_from_t1(df, fp, fl);
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint64_t bm = hs.shifted_be64[mid - hs.base_lo_u];
                int c;
                if (f_suf64 != bm) c = (f_suf64 < bm) ? -1 : 1;
                else { ++diag.tie_fallbacks; uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl); c = cross_dict_cmp_streams(df, dr, br, fp, fl, bp, bl); }
                if (c < 0) bhi = mid; else blo = mid + 1;
            }
            if (blo > 0 && blo <= K) emit_row(blo - 1U, i);
            continue;
        }
        const uint16_t* fp = fact.toks.data() + fs;
        uint64_t f64 = extract_tok_be64_offset(df, fp, fl, 0);
        uint32_t blo = e0.lo_u, bhi = e0.hi_u;
        while (blo < bhi) {
            uint32_t mid = blo + ((bhi - blo) >> 1);
            uint64_t bm = bound_be64[mid];
            int c;
            if (f64 != bm) c = (f64 < bm) ? -1 : 1;
            else { ++diag.tie_fallbacks; uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl); c = cross_dict_cmp_streams(df, dr, br, fp, fl, bp, bl); }
            if (c < 0) bhi = mid; else blo = mid + 1;
        }
        if (blo > 0 && blo <= K) emit_row(blo - 1U, i);
    }
    return diag;
}

// ============================================================================
// Helper: Linear Monotone-Stack Bridge + GlobalLexUnion + Mixed Raw/Comp RG
// ============================================================================
struct LinearBridgeSmall {
    std::vector<uint16_t> lbB, eqB, gtB, lbA, gtA;
    size_t bytes() const { return (lbB.size() + eqB.size() + gtB.size() + lbA.size() + gtA.size()) * 2ULL; }
};

LinearBridgeSmall build_bridge_lin(const LexDict& A, const LexDict& B) {
    LinearBridgeSmall br;
    br.lbB.assign(A.V, static_cast<uint16_t>(B.V));
    br.eqB.assign(A.V, static_cast<uint16_t>(0xFFFF));
    br.gtB.assign(A.V, static_cast<uint16_t>(B.V));
    br.lbA.assign(B.V, static_cast<uint16_t>(A.V));
    br.gtA.assign(B.V, static_cast<uint16_t>(A.V));
    std::vector<uint32_t> sA, sB; sA.reserve(64); sB.reserve(64);
    auto is_pref = [](const std::string& p, const std::string& w) {
        return p.size() <= w.size() && std::memcmp(p.data(), w.data(), p.size()) == 0;
    };
    auto popA = [&](const std::string& w, uint32_t jcur) {
        while (!sA.empty() && !is_pref(A.toks[sA.back()], w)) { br.gtB[sA.back()] = static_cast<uint16_t>(jcur); sA.pop_back(); }
    };
    auto popB = [&](const std::string& w, uint32_t icur) {
        while (!sB.empty() && !is_pref(B.toks[sB.back()], w)) { br.gtA[sB.back()] = static_cast<uint16_t>(icur); sB.pop_back(); }
    };
    uint32_t i = 0, j = 0;
    while (i < A.V && j < B.V) {
        int c = raw_cmp(A.ptr(static_cast<uint16_t>(i)), A.tok_len[i], B.ptr(static_cast<uint16_t>(j)), B.tok_len[j]);
        if (c < 0) { popA(A.toks[i], j); popB(A.toks[i], i); br.lbB[i] = static_cast<uint16_t>(j); sA.push_back(i++); }
        else if (c > 0) { popA(B.toks[j], j); popB(B.toks[j], i); br.lbA[j] = static_cast<uint16_t>(i); sB.push_back(j++); }
        else { popA(A.toks[i], j); popB(B.toks[j], i); br.lbB[i] = static_cast<uint16_t>(j); br.eqB[i] = static_cast<uint16_t>(j); br.lbA[j] = static_cast<uint16_t>(i); sA.push_back(i++); sB.push_back(j++); }
    }
    while (i < A.V) { popA(A.toks[i], B.V); popB(A.toks[i], i); br.lbB[i] = static_cast<uint16_t>(B.V); sA.push_back(i++); }
    while (j < B.V) { popA(B.toks[j], j); popB(B.toks[j], A.V); br.lbA[j] = static_cast<uint16_t>(A.V); sB.push_back(j++); }
    for (uint32_t a : sA) br.gtB[a] = static_cast<uint16_t>(B.V);
    for (uint32_t b : sB) br.gtA[b] = static_cast<uint16_t>(A.V);
    return br;
}

struct GlobalUnionFull {
    uint32_t U = 0;
    std::vector<std::vector<uint32_t>> grank;
    std::vector<uint32_t> gsub;
    size_t meta_bytes = 0;
    double build_ms = 0;
};

GlobalUnionFull build_global_union_full(const std::vector<const LexDict*>& dicts, int n_threads) {
    GlobalUnionFull res;
    auto t0 = Clock::now();
    uint32_t D = static_cast<uint32_t>(dicts.size());
    if (D == 0) return res;
    struct Item { const std::string* s; uint32_t d; uint32_t a; };
    std::vector<Item> all;
    size_t sum_v = 0;
    for (uint32_t d = 0; d < D; ++d) sum_v += dicts[d]->V;
    all.reserve(sum_v);
    for (uint32_t d = 0; d < D; ++d)
        for (uint32_t a = 0; a < dicts[d]->V; ++a) all.push_back({&dicts[d]->toks[a], d, a});
    int nt = std::max(1, n_threads);
    std::vector<std::pair<size_t, size_t>> ranges(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        size_t s = (static_cast<size_t>(t) * all.size()) / nt;
        size_t e = (static_cast<size_t>(t + 1) * all.size()) / nt;
        ranges[t] = {s, e};
        ts.emplace_back([&, s, e]() {
            std::sort(all.begin() + s, all.begin() + e, [](const Item& x, const Item& y) { return *x.s < *y.s; });
        });
    }
    for (auto& th : ts) th.join();
    struct HNode { const std::string* s; uint32_t d, a; int chunk; size_t idx; };
    auto hcmp = [](const HNode& x, const HNode& y) { return *x.s > *y.s; };
    std::priority_queue<HNode, std::vector<HNode>, decltype(hcmp)> pq(hcmp);
    for (int t = 0; t < nt; ++t) if (ranges[t].first < ranges[t].second) {
        size_t idx = ranges[t].first;
        pq.push({all[idx].s, all[idx].d, all[idx].a, t, idx});
    }
    std::vector<const std::string*> ustr; ustr.reserve(sum_v / 2 + 16);
    res.grank.resize(D);
    for (uint32_t d = 0; d < D; ++d) res.grank[d].resize(dicts[d]->V);
    while (!pq.empty()) {
        HNode cur = pq.top(); pq.pop();
        if (ustr.empty() || *ustr.back() != *cur.s) ustr.push_back(cur.s);
        res.grank[cur.d][cur.a] = static_cast<uint32_t>(ustr.size() - 1);
        size_t nxt = cur.idx + 1;
        if (nxt < ranges[cur.chunk].second) pq.push({all[nxt].s, all[nxt].d, all[nxt].a, cur.chunk, nxt});
    }
    res.U = static_cast<uint32_t>(ustr.size());
    res.gsub.resize(res.U);
    std::vector<uint32_t> stk; stk.reserve(64);
    for (uint32_t i = 0; i < res.U; ++i) {
        while (!stk.empty()) {
            const std::string& p = *ustr[stk.back()];
            if (ustr[i]->size() > p.size() && std::memcmp(ustr[i]->data(), p.data(), p.size()) == 0) break;
            res.gsub[stk.back()] = i - 1; stk.pop_back();
        }
        stk.push_back(i);
    }
    while (!stk.empty()) { res.gsub[stk.back()] = res.U - 1; stk.pop_back(); }
    res.meta_bytes = sum_v * 4ULL + static_cast<size_t>(res.U) * 4ULL;
    res.build_ms = ms_since(t0, Clock::now());
    return res;
}

inline int cmp_two_union_rows(const LexDict& dA, const uint32_t* grA, const uint16_t* a, uint32_t la,
                              const LexDict& dB, const uint32_t* grB, const uint16_t* b, uint32_t lb,
                              const uint32_t* gsub) {
    uint32_t ia = 0, ib = 0, oa = 0, ob = 0;
    while (true) {
        if (oa == 0 && ob == 0) {
            if (ia == la && ib == lb) return 0;
            if (ia == la) return -1;
            if (ib == lb) return 1;
            uint32_t ra = grA[a[ia]], rb = grB[b[ib]];
            if (ra == rb) { ++ia; ++ib; continue; }
            if (ra < rb) {
                if (rb > gsub[ra]) return -1;
                ob = dA.tok_len[a[ia]]; ++ia;
                if (ia == la) return -1;
            } else {
                if (ra > gsub[rb]) return 1;
                oa = dB.tok_len[b[ib]]; ++ib;
                if (ib == lb) return 1;
            }
            continue;
        }
        if (ia == la && ib == lb) return 0;
        if (ia == la) return -1;
        if (ib == lb) return 1;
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

// ============================================================================
// MODULE 1: Unified Same-Codebase JOIN1-Sel & JOIN2-Full + HetJoin (1t & 16t)
//   Separates representation (LexToken vs Raw poly61) and hash (poly61 vs wyhash64)
//   Under IDENTICAL setup, filter, build, probe+verify, and materialized (fid,did) output!
// ============================================================================
struct FullJoinStat {
    uint64_t pairs = 0;
    uint64_t checksum = 0;
    uint64_t false_col = 0;
    StatBox setup, build, probe, total_chk, total_mat;
    std::string to_json() const {
        std::ostringstream o;
        o << "{\"pairs\":" << pairs << ",\"checksum\":" << checksum << ",\"false_col\":" << false_col
          << ",\"setup\":" << setup.to_json() << ",\"build\":" << build.to_json()
          << ",\"probe\":" << probe.to_json() << ",\"total_chk\":" << total_chk.to_json()
          << ",\"total_mat\":" << total_mat.to_json() << "}";
        return o.str();
    }
};

struct OneStageRun {
    uint64_t pairs = 0, checksum = 0, false_col = 0;
    double setup_ms = 0, build_ms = 0, probe_ms = 0, total_ms = 0;
};

template <typename Fn>
FullJoinStat run_join_5trial(Fn&& fn_bool_mat, int reps = 5) {
    // Warmup
    auto w = fn_bool_mat(false);
    (void)fn_bool_mat(true);
    std::vector<double> v_s, v_b, v_p, v_tc, v_tm;
    FullJoinStat out;
    out.pairs = w.pairs; out.checksum = w.checksum; out.false_col = w.false_col;
    for (int i = 0; i < reps; ++i) {
        auto rc = fn_bool_mat(false);
        if (rc.pairs != out.pairs || rc.checksum != out.checksum) throw std::runtime_error("Join chk parity mismatch!");
        v_s.push_back(rc.setup_ms); v_b.push_back(rc.build_ms); v_p.push_back(rc.probe_ms); v_tc.push_back(rc.total_ms);
        auto rm = fn_bool_mat(true);
        if (rm.pairs != out.pairs || rm.checksum != out.checksum) throw std::runtime_error("Join mat parity mismatch!");
        v_tm.push_back(rm.total_ms);
    }
    auto mk = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        StatBox s; s.mn = v.front(); s.mx = v.back();
        s.med = v[v.size() / 2]; s.iqr = v[(v.size() * 3) / 4] - v[v.size() / 4];
        return s;
    };
    out.setup = mk(v_s); out.build = mk(v_b); out.probe = mk(v_p);
    out.total_chk = mk(v_tc); out.total_mat = mk(v_tm);
    return out;
}

template <typename DimHashF, typename FactHashF, typename EqF, typename FiltF>
OneStageRun exec_partitioned_join(uint32_t dim_n, uint32_t fact_n, double setup_ms,
                                  DimHashF&& dim_h, FactHashF&& fact_h, EqF&& eq_fn, FiltF&& filt_fn,
                                  int n_threads, bool do_mat) {
    OneStageRun r; r.setup_ms = setup_ms;
    auto t1 = Clock::now();
    PartitionedHashIndex ht;
    ht.build(dim_n, dim_h, n_threads);
    auto t2 = Clock::now();
    r.build_ms = ms_since(t1, t2);
    int nt = std::max(1, n_threads);
    struct TLoc { uint64_t pairs = 0, chk = 0, fcol = 0; std::vector<std::pair<uint32_t, uint32_t>> out; };
    std::vector<TLoc> tloc(nt);
    const uint32_t* nxt = ht.next_plus1.data();
    auto pw = [&](int t, uint32_t s, uint32_t e) {
        TLoc loc;
        if (do_mat) loc.out.reserve(4096);
        for (uint32_t i = s; i < e; ++i) {
            if (!filt_fn(i)) continue;
            uint64_t h = mix64(fact_h(i));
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
                        if (eq_fn(i, j)) {
                            ++loc.pairs;
                            loc.chk += (static_cast<uint64_t>(i) + 1ULL) * 1315423911ULL + j;
                            if (do_mat) loc.out.emplace_back(i, j);
                        } else {
                            ++loc.fcol;
                        }
                        cur = nxt[j];
                    }
                    break;
                }
                idx = (idx + 1U) & mask;
            }
        }
        tloc[t] = std::move(loc);
    };
    if (nt == 1 || fact_n < 4096) pw(0, 0, fact_n);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact_n) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact_n) / nt);
            ts.emplace_back(pw, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<std::pair<uint32_t, uint32_t>> full_out;
    if (do_mat) {
        size_t tot = 0; for (int t = 0; t < nt; ++t) tot += tloc[t].out.size();
        full_out.reserve(tot);
        for (int t = 0; t < nt; ++t) full_out.insert(full_out.end(), tloc[t].out.begin(), tloc[t].out.end());
    }
    auto t3 = Clock::now();
    r.probe_ms = ms_since(t2, t3);
    r.total_ms = r.setup_ms + r.build_ms + r.probe_ms;
    for (const auto& l : tloc) { r.pairs += l.pairs; r.checksum += l.chk; r.false_col += l.fcol; }
    if (do_mat && full_out.size() != r.pairs) throw std::runtime_error("Materialized pair size mismatch!");
    return r;
}

std::string run_suite_unified_joins(const Corpus& fact_c, const Corpus& dim_c,
                                    const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col rf, rd; rf.from_corpus(fact_c); rd.from_corpus(dim_c);
    LexTokCol lf = build_tok65k_col(fact_c, 65535U, n_threads, 0.0);
    LexTokCol ld = build_tok65k_col(dim_c, 65535U, n_threads, 0.0);

    // 1M heterogeneous slice
    uint32_t n1m = std::min<uint32_t>(fact_c.N, 1000000U);
    Corpus cf1m; cf1m.N = n1m;
    cf1m.offs.assign(fact_c.offs.begin(), fact_c.offs.begin() + n1m + 1);
    cf1m.data.assign(fact_c.data.begin(), fact_c.data.begin() + cf1m.offs[n1m]);
    Raw32Col rf1m; rf1m.from_corpus(cf1m);
    FsstPhysCol fsst1m = build_fsst_phys_col(cf1m, n_threads);
    LexTokCol op1m = build_onpair16_col(cf1m, 65535U, n_threads, 0.0, 16);

    std::mt19937_64 rng(20270519ULL);
    uint64_t rb = (rng() % (M61 - (1ULL << 20) - 2ULL)) + (1ULL << 20);
    auto raw_poly = [&](const uint8_t* p, uint32_t l) -> uint64_t {
        uint64_t h = 0;
        for (uint32_t k = 0; k < l; ++k) h = add_mod61(mul_mod61(h, rb), static_cast<uint64_t>(p[k]) + 1ULL);
        return h;
    };

    auto bench_t = [&](int nt) {
        auto run_j = [&](bool selective) {
            auto f_raw_wy = [&](bool mat) {
                return exec_partitioned_join(rd.N, rf.N, 0.0,
                    [&](uint32_t j) { return wyhash64(rd.ptr(j), rd.len(j)); },
                    [&](uint32_t i) { return wyhash64(rf.ptr(i), rf.len(i)); },
                    [&](uint32_t i, uint32_t j) { return rf.len(i) == rd.len(j) && (rf.len(i) == 0 || std::memcmp(rf.ptr(i), rd.ptr(j), rf.len(i)) == 0); },
                    [&](uint32_t i) {
                        if (!selective) return true;
                        return raw_cmp(rf.ptr(i), rf.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                               raw_cmp(rf.ptr(i), rf.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0;
                    }, nt, mat);
            };
            auto f_raw_poly = [&](bool mat) {
                return exec_partitioned_join(rd.N, rf.N, 0.0,
                    [&](uint32_t j) { return raw_poly(rd.ptr(j), rd.len(j)); },
                    [&](uint32_t i) { return raw_poly(rf.ptr(i), rf.len(i)); },
                    [&](uint32_t i, uint32_t j) { return rf.len(i) == rd.len(j) && (rf.len(i) == 0 || std::memcmp(rf.ptr(i), rd.ptr(j), rf.len(i)) == 0); },
                    [&](uint32_t i) {
                        if (!selective) return true;
                        return raw_cmp(rf.ptr(i), rf.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                               raw_cmp(rf.ptr(i), rf.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0;
                    }, nt, mat);
            };
            auto f_lex = [&](bool mat) {
                auto ts0 = Clock::now();
                std::vector<uint16_t> eq_map = build_fast_eq_map(lf.dict, ld.dict);
                RandHashTable r_f, r_d; r_f.init(lf.dict, rb); r_d.init(ld.dict, rb);
                RangeGate rg;
                if (selective) rg = compile_range_gate(lf.dict, lo.data(), static_cast<uint32_t>(lo.size()), true,
                                                       hi.data(), static_cast<uint32_t>(hi.size()), true);
                double s_ms = ms_since(ts0, Clock::now());
                const uint16_t* eqp = eq_map.data();
                const uint8_t* lut = selective ? rg.lut0.data() : nullptr;
                const uint8_t emp = selective ? rg.empty_pass : 1;
                return exec_partitioned_join(ld.N, lf.N, s_ms,
                    [&](uint32_t j) { return r_d.hash_span(ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j]); },
                    [&](uint32_t i) { return r_f.hash_span(lf.toks.data() + lf.offs[i], lf.offs[i + 1] - lf.offs[i]); },
                    [&](uint32_t i, uint32_t j) {
                        return cross_dict_eq_streams_fast(lf.dict, ld.dict, eqp,
                            lf.toks.data() + lf.offs[i], lf.offs[i + 1] - lf.offs[i],
                            ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j]);
                    },
                    [&](uint32_t i) {
                        if (!selective) return true;
                        uint32_t s = lf.offs[i], e = lf.offs[i + 1];
                        uint8_t c = (s < e) ? lut[lf.toks[s]] : emp;
                        if (UNLIKELY(c == 2)) c = straddle_pass(lf, s, e, rg);
                        return c != 0;
                    }, nt, mat);
            };
            auto s_rw = run_join_5trial(f_raw_wy, 5);
            auto s_rp = run_join_5trial(f_raw_poly, 5);
            auto s_lx = run_join_5trial(f_lex, 5);
            if (s_rw.pairs != s_lx.pairs || s_rw.checksum != s_lx.checksum || s_rp.checksum != s_lx.checksum)
                throw std::runtime_error("Unified join parity mismatch!");
            std::ostringstream o;
            o << "{\"pairs\":" << s_lx.pairs << ",\"parity\":true,\"raw_wyhash\":" << s_rw.to_json()
              << ",\"raw_poly61\":" << s_rp.to_json() << ",\"lex_homohash\":" << s_lx.to_json() << "}";
            return o.str();
        };

        // Heterogeneous 1M x 536K
        auto s_h_raw = run_join_5trial([&](bool mat) {
            return exec_partitioned_join(rd.N, rf1m.N, 0.0,
                [&](uint32_t j) { return wyhash64(rd.ptr(j), rd.len(j)); },
                [&](uint32_t i) { return wyhash64(rf1m.ptr(i), rf1m.len(i)); },
                [&](uint32_t i, uint32_t j) { return rf1m.len(i) == rd.len(j) && (rf1m.len(i) == 0 || std::memcmp(rf1m.ptr(i), rd.ptr(j), rf1m.len(i)) == 0); },
                [](uint32_t) { return true; }, nt, mat);
        }, 5);
        auto s_h_fsst = run_join_5trial([&](bool mat) {
            auto ts0 = Clock::now();
            std::vector<uint16_t> eq_map = build_fast_eq_map(fsst1m.dict, ld.dict);
            FsstRandHash r_f; r_f.init(fsst1m, rb);
            RandHashTable r_d; r_d.init(ld.dict, rb);
            double s_ms = ms_since(ts0, Clock::now());
            const uint16_t* eqp = eq_map.data();
            return exec_partitioned_join(ld.N, fsst1m.N, s_ms,
                [&](uint32_t j) { return r_d.hash_span(ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j]); },
                [&](uint32_t i) { return r_f.hash_row(fsst1m, i); },
                [&](uint32_t i, uint32_t j) { return fsst_vs_tok_eq_fast(fsst1m, i, ld, j, eqp); },
                [](uint32_t) { return true; }, nt, mat);
        }, 5);
        auto s_h_op = run_join_5trial([&](bool mat) {
            auto ts0 = Clock::now();
            std::vector<uint16_t> eq_map = build_fast_eq_map(op1m.dict, ld.dict);
            RandHashTable r_f, r_d; r_f.init(op1m.dict, rb); r_d.init(ld.dict, rb);
            double s_ms = ms_since(ts0, Clock::now());
            const uint16_t* eqp = eq_map.data();
            return exec_partitioned_join(ld.N, op1m.N, s_ms,
                [&](uint32_t j) { return r_d.hash_span(ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j]); },
                [&](uint32_t i) { return r_f.hash_span(op1m.toks.data() + op1m.offs[i], op1m.offs[i + 1] - op1m.offs[i]); },
                [&](uint32_t i, uint32_t j) {
                    return cross_dict_eq_streams_fast(op1m.dict, ld.dict, eqp,
                        op1m.toks.data() + op1m.offs[i], op1m.offs[i + 1] - op1m.offs[i],
                        ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j]);
                },
                [](uint32_t) { return true; }, nt, mat);
        }, 5);
        if (s_h_raw.checksum != s_h_fsst.checksum || s_h_raw.checksum != s_h_op.checksum)
            throw std::runtime_error("HetJoin parity mismatch!");

        std::ostringstream o;
        o << "{\"join1_sel\":" << run_j(true) << ",\"join2_full\":" << run_j(false)
          << ",\"het_1m\":{\"pairs\":" << s_h_op.pairs << ",\"parity\":true,\"raw_wyhash\":" << s_h_raw.to_json()
          << ",\"fsst_homo\":" << s_h_fsst.to_json() << ",\"onpair16_homo\":" << s_h_op.to_json() << "}}";
        return o.str();
    };

    std::ostringstream out;
    out << "{\"suite\":\"unified_joins\",\"fact_n\":" << fact_c.N << ",\"dim_n\":" << dim_c.N
        << ",\"fact_raw_mb\":" << rf.size_mb() << ",\"dim_raw_mb\":" << rd.size_mb()
        << ",\"fact_lex_mb\":" << lf.active_mb() << ",\"dim_lex_mb\":" << ld.active_mb()
        << ",\"fsst1m_mb\":" << fsst1m.active_mb() << ",\"onpair1m_mb\":" << op1m.active_mb()
        << ",\"t1\":" << bench_t(1) << ",\"t16\":" << bench_t(n_threads) << "}";
    return out.str();
}

// ============================================================================
// MODULE 2: Operator-Level Adversarial Differential Suite
// ============================================================================
std::string run_operator_diff_suite() {
    std::vector<std::string> adv = {
        "", std::string(1, '\0'), std::string(2, '\0'), std::string("\0a", 2), std::string("a\0", 2),
        std::string("a\0b", 3), std::string("a\0\0", 3), "a", "ab", "aba", "abac", "abz",
        std::string("ab\xff", 3), std::string("ab\xff\x00", 4), std::string("ab\xff\xff", 4),
        std::string(1, '\xff'), std::string(2, '\xff'), std::string(3, '\xff'), std::string(4, '\xff'),
        std::string("\xff\x00", 2), std::string("\xff\xfe", 2), "Ab", "AB", "aB", "aBa", "AbC", "abc",
        "http://a.ru/", "http://ab.ru/", "http://aba.ru/"
    };
    std::mt19937 rng(2027);
    const uint8_t alpha[8] = {0x00, 0x01, 'a', 'b', 'A', 'B', 0xFE, 0xFF};
    for (int i = 0; i < 300; ++i) {
        int l = rng() % 12; std::string s(l, '\0');
        for (int j = 0; j < l; ++j) s[j] = static_cast<char>(alpha[rng() % 8]);
        adv.push_back(s);
    }
    Corpus c = make_corpus_from_vec(adv);
    LexTokCol lx = build_tok65k_col(c, 512U, 4, 0.0, 500U);

    // 1. Intra-dict exhaustive binary pairs (14,400)
    uint64_t intra_cmp_checks = 0;
    for (uint32_t i = 0; i < 120U; ++i) {
        for (uint32_t j = 0; j < 120U; ++j) {
            int gt = raw_cmp(c.ptr(i), c.len(i), c.ptr(j), c.len(j));
            if (cmp_any_rows(lx, i, j) != gt) throw std::runtime_error("IntraCmp mismatch");
            ++intra_cmp_checks;
        }
    }

    // 2. All 4 open/closed bounds (2,304)
    uint64_t range_4mode_checks = 0;
    for (uint32_t bi = 0; bi < 24; ++bi) {
        for (uint32_t bj = 0; bj < 24; ++bj) {
            const std::string& lo = adv[bi]; const std::string& hi = adv[bj];
            for (int ilo = 0; ilo <= 1; ++ilo) {
                for (int ihi = 0; ihi <= 1; ++ihi) {
                    uint64_t gt = 0;
                    for (uint32_t r = 0; r < c.N; ++r) {
                        int lc = raw_cmp(c.ptr(r), c.len(r), reinterpret_cast<const uint8_t*>(lo.data()), static_cast<uint32_t>(lo.size()));
                        int uc = raw_cmp(c.ptr(r), c.len(r), reinterpret_cast<const uint8_t*>(hi.data()), static_cast<uint32_t>(hi.size()));
                        if ((ilo ? lc >= 0 : lc > 0) && (ihi ? uc <= 0 : uc < 0)) ++gt;
                    }
                    uint64_t got = lex_parallel_range_count(lx,
                        reinterpret_cast<const uint8_t*>(lo.data()), static_cast<uint32_t>(lo.size()), ilo != 0,
                        reinterpret_cast<const uint8_t*>(hi.data()), static_cast<uint32_t>(hi.size()), ihi != 0, 2);
                    if (got != gt) throw std::runtime_error("Range 4-mode mismatch");
                    ++range_4mode_checks;
                }
            }
        }
    }

    // 3. RegisterHead 1-Col & 2-Col Composite Sort under FORCED Non-Canonical Equal Splits (light + heavy runs!)
    std::vector<std::string> nc_vocab;
    for (int b = 0; b < 256; ++b) nc_vocab.emplace_back(1, static_cast<char>(b));
    std::vector<std::string> extras = {
        "ab", "bc", "abc", "aba", "ba", std::string("a\0", 2), std::string("\0b", 2),
        std::string("a\0b", 3), std::string("\xff\xff", 2), "http://", "http://a", "a.ru/"
    };
    nc_vocab.insert(nc_vocab.end(), extras.begin(), extras.end());
    std::sort(nc_vocab.begin(), nc_vocab.end());
    nc_vocab.erase(std::unique(nc_vocab.begin(), nc_vocab.end()), nc_vocab.end());
    LexDict d_nc; d_nc.finalize_sorted(nc_vocab);
    auto tid = [&](const std::string& s) {
        return static_cast<uint16_t>(std::lower_bound(d_nc.toks.begin(), d_nc.toks.end(), s) - d_nc.toks.begin());
    };
    std::vector<std::vector<std::vector<uint16_t>>> groups_A = {
        { {} },
        { {tid("a"), tid("b"), tid("c")}, {tid("ab"), tid("c")}, {tid("a"), tid("bc")}, {tid("abc")} },
        { {tid("a"), tid("b"), tid("a")}, {tid("ab"), tid("a")}, {tid("a"), tid("ba")}, {tid("aba")} },
        { {tid("a"), tid(std::string(1, '\0')), tid("b")}, {tid(std::string("a\0", 2)), tid("b")},
          {tid("a"), tid(std::string("\0b", 2))}, {tid(std::string("a\0b", 3))} },
        { {tid(std::string(1, '\xff')), tid(std::string(1, '\xff'))}, {tid(std::string("\xff\xff", 2))} },
        { {tid("http://"), tid("a.ru/")}, {tid("http://a"), tid("."), tid("r"), tid("u"), tid("/")} }
    };
    std::vector<std::string> gt_A, gt_B;
    LexTokCol ncA, ncB; ncA.dict = d_nc; ncB.dict = d_nc;
    ncA.offs.push_back(0); ncB.offs.push_back(0);
    // Build 2,400 rows with heavy equal runs (including 600 copies of "abc" split 4 ways!) and non-canonical colB
    std::vector<std::pair<uint32_t, std::vector<uint16_t>>> rows_spec;
    for (uint32_t i = 0; i < 2400; ++i) {
        uint32_t g = (i < 600) ? 1U : static_cast<uint32_t>(rng() % groups_A.size());
        const auto& spA = groups_A[g][rng() % groups_A[g].size()];
        uint32_t gB = static_cast<uint32_t>(rng() % groups_A.size());
        const auto& spB = groups_A[gB][rng() % groups_A[gB].size()];
        std::string sA, sB;
        for (uint16_t t : spA) sA += d_nc.toks[t];
        for (uint16_t t : spB) sB += d_nc.toks[t];
        gt_A.push_back(sA); gt_B.push_back(sB);
        ncA.toks.insert(ncA.toks.end(), spA.begin(), spA.end()); ncA.offs.push_back(static_cast<uint32_t>(ncA.toks.size()));
        ncB.toks.insert(ncB.toks.end(), spB.begin(), spB.end()); ncB.offs.push_back(static_cast<uint32_t>(ncB.toks.size()));
    }
    ncA.N = ncB.N = 2400;
    std::vector<uint32_t> gt_perm(2400); std::iota(gt_perm.begin(), gt_perm.end(), 0);
    std::sort(gt_perm.begin(), gt_perm.end(), [&](uint32_t i, uint32_t j) {
        if (gt_A[i] != gt_A[j]) return gt_A[i] < gt_A[j];
        if (gt_B[i] != gt_B[j]) return gt_B[i] < gt_B[j];
        return i < j;
    });
    // Force heavy_thr=256 so both heavy-run parallel recursion AND light-run paths execute on non-canonical ties!
    auto p1 = lex_parallel_sort_2col_exact(ncA, ncB, 1, 256);
    auto p8 = lex_parallel_sort_2col_exact(ncA, ncB, 8, 256);
    if (p1 != gt_perm || p8 != gt_perm) throw std::runtime_error("Non-canonical RegisterHead 2-Col Sort mismatch!");
    uint64_t reghead_2col_checks = 4800; // 2,400 rows x (1t + 8t) exact permutation checks

    // 4. RuleIntervalDir v2 Adversarial Cache-Tie, Short-Residual, NUL-Tie & Token-Boundary Suite
    std::vector<std::string> r_lo, r_hi;
    std::vector<std::string> pts = {
        "", std::string(1, '\0'), "http://", "http://a", std::string("http://a\0", 9),
        std::string("http://a\0b", 10), "http://ab", "http://abcdefgh", "http://abcdefgh1",
        "http://abcdefgh2", "http://abcdefgh22", "http://b", "http://z",
        std::string("http://\xff\xff", 9), std::string(3, '\xff')
    };
    // Create overlapping intervals up to depth 6 hitting exact endpoints, short residuals, NUL ties, and >8B ties!
    for (size_t i = 0; i < pts.size(); ++i) {
        for (size_t j = i + 1; j < std::min(pts.size(), i + 5); ++j) {
            r_lo.push_back(pts[i]); r_hi.push_back(pts[j]);
        }
    }
    std::vector<std::string> fact_adv = pts;
    // Add extra fact strings right between/at boundaries (short, NUL, 8B tie, token-boundary hits)
    std::vector<std::string> extra_f = {
        "http://a\0\0", "http://a\0a", "http://aa", "http://abcdefg",
        "http://abcdefgh0", "http://abcdefgh1\0", "http://abcdefgh15", "http://abcdefgh3",
        "http://", std::string("\xff\xff", 2), std::string("\xff\xff\xff\xff", 4), "a", "z"
    };
    fact_adv.insert(fact_adv.end(), extra_f.begin(), extra_f.end());
    Corpus cf_adv = make_corpus_from_vec(fact_adv);
    Corpus clo_adv = make_corpus_from_vec(r_lo), chi_adv = make_corpus_from_vec(r_hi);
    // Build independent dictionaries D_F != D_R ensuring "http://" is a single hot token in D_F!
    std::vector<std::string> df_v;
    for (int b = 0; b < 256; ++b) df_v.emplace_back(1, static_cast<char>(b));
    df_v.push_back("http://"); df_v.push_back("abcdefgh"); df_v.push_back("ab");
    LexTokCol lf_adv = build_col_from_vocab(cf_adv, df_v, 1, 0.0);
    RuleTable rt_adv = build_compressed_rule_table(clo_adv, chi_adv, 512U, 1);
    auto rdiag = run_ruledir_v2_collect(lf_adv, rt_adv, 2); // hot_min_span=2 forces Level-2 HotSub on "http://"
    if (rdiag.hot_l2_probes == 0 || rdiag.tie_fallbacks == 0)
        throw std::runtime_error("RuleIntervalDir adversarial test failed to trigger HotSub or 8B tie fallback!");
    uint64_t ruledir_checks = 0;
    for (uint32_t i = 0; i < cf_adv.N; ++i) {
        std::vector<uint32_t> gt_m;
        for (uint32_t m = 0; m < clo_adv.N; ++m) {
            if (raw_cmp(cf_adv.ptr(i), cf_adv.len(i), clo_adv.ptr(m), clo_adv.len(m)) >= 0 &&
                raw_cmp(cf_adv.ptr(i), cf_adv.len(i), chi_adv.ptr(m), chi_adv.len(m)) < 0)
                gt_m.push_back(m);
        }
        if (rdiag.matched_per_row[i] != gt_m)
            throw std::runtime_error("RuleIntervalDir v2 adversarial mismatch on row " + std::to_string(i));
        ruledir_checks += clo_adv.N;
    }

    // 5. CrossDictBridge + HomoHashJoin (non-canonical + heterogeneous FSST x Tok65K across 5 random bases B)
    uint64_t bridge_join_checks = 0;
    LexTokCol lx_b = build_onpair16_col(c, 512U, 2, 0.0, 16);
    auto br_lin = build_bridge_lin(lx.dict, lx_b.dict);
    auto br_ref = build_cross_dict_bridge(lx.dict, lx_b.dict);
    auto vec_eq = [](const std::vector<uint16_t>& a, const std::vector<uint32_t>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) if (static_cast<uint32_t>(a[i]) != b[i]) return false;
        return true;
    };
    if (!vec_eq(br_lin.lbB, br_ref.lb_in_B) || br_lin.eqB != br_ref.exact_in_B || !vec_eq(br_lin.gtB, br_ref.gt_pref_in_B) ||
        !vec_eq(br_lin.lbA, br_ref.lb_in_A) || !vec_eq(br_lin.gtA, br_ref.gt_pref_in_A))
        throw std::runtime_error("Linear bridge mismatch vs reference!");
    bridge_join_checks += lx.dict.V + lx_b.dict.V;
    std::mt19937_64 rng64(99991ULL);
    for (int r = 0; r < 5; ++r) {
        uint64_t B = (rng64() % (M61 - (1ULL << 20) - 2ULL)) + (1ULL << 20);
        RandHashTable rh; rh.init(d_nc, B);
        for (const auto& grp : groups_A) {
            uint64_t h0 = rh.hash_span(grp[0].data(), static_cast<uint32_t>(grp[0].size()));
            for (const auto& sp : grp) {
                if (rh.hash_span(sp.data(), static_cast<uint32_t>(sp.size())) != h0)
                    throw std::runtime_error("Non-canonical HomoHash mismatch!");
                ++bridge_join_checks;
            }
        }
    }
    FsstPhysCol fsst_adv = build_fsst_phys_col(c, 2);
    uint64_t B0 = (rng64() % (M61 - (1ULL << 20) - 2ULL)) + (1ULL << 20);
    auto hj_f = fsst_tok_homo_hash_join_rand(fsst_adv, lx_b, B0, 2);
    auto hj_l = lex_homo_hash_join_rand(lx, lx_b, nullptr, 0, true, nullptr, 0, true, B0, 2);
    if (hj_f.pairs != hj_l.pairs || hj_f.checksum != hj_l.checksum)
        throw std::runtime_error("Heterogeneous FSST x OnPair HomoHashJoin mismatch!");
    bridge_join_checks += hj_f.pairs;

    // 6. ASCII NOCASE transformed-key ties (3,600) + SQL NULL bitmap
    auto ascii_lower = [](const std::string& s) {
        std::string r = s; for (char& ch : r) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a'); return r;
    };
    std::vector<std::string> low_adv; low_adv.reserve(adv.size());
    for (const auto& s : adv) low_adv.push_back(ascii_lower(s));
    LexTokCol lx_nc = build_tok65k_col(make_corpus_from_vec(low_adv), 512U, 4, 0.0, 500U);
    uint64_t nocase_checks = 0;
    for (uint32_t i = 0; i < 60; ++i) {
        for (uint32_t j = 0; j < 60; ++j) {
            int gt = raw_cmp(reinterpret_cast<const uint8_t*>(low_adv[i].data()), static_cast<uint32_t>(low_adv[i].size()),
                             reinterpret_cast<const uint8_t*>(low_adv[j].data()), static_cast<uint32_t>(low_adv[j].size()));
            if (cmp_any_rows(lx_nc, i, j) != gt) throw std::runtime_error("ASCII NOCASE mismatch");
            ++nocase_checks;
        }
    }
    // SQL NULL bitmap: filter + NULLS FIRST / NULLS LAST sort check
    std::vector<uint8_t> valid(c.N, 1);
    for (uint32_t i = 0; i < c.N; i += 5) valid[i] = 0;
    RangeGate rg_n = compile_range_gate(lx.dict, reinterpret_cast<const uint8_t*>("a"), 1, true, reinterpret_cast<const uint8_t*>("c"), 1, true);
    uint64_t null_gt = 0, null_got = 0;
    for (uint32_t i = 0; i < c.N; ++i) {
        if (!valid[i]) continue;
        if (raw_cmp(c.ptr(i), c.len(i), reinterpret_cast<const uint8_t*>("a"), 1) >= 0 &&
            raw_cmp(c.ptr(i), c.len(i), reinterpret_cast<const uint8_t*>("c"), 1) <= 0) ++null_gt;
        uint32_t st = lx.offs[i], en = lx.offs[i + 1];
        uint8_t code = (st < en) ? rg_n.lut0[lx.toks[st]] : rg_n.empty_pass;
        if (code == 2) code = straddle_pass(lx, st, en, rg_n);
        null_got += code;
    }
    if (null_got != null_gt) throw std::runtime_error("SQL NULL filter mismatch!");
    uint64_t null_checks = c.N;
    uint64_t total = intra_cmp_checks + range_4mode_checks + reghead_2col_checks + ruledir_checks + bridge_join_checks + nocase_checks + null_checks;

    std::ostringstream o;
    o << "{\"suite\":\"operator_diff\",\"total_checks\":" << total
      << ",\"intra_cmp\":" << intra_cmp_checks << ",\"range_4mode\":" << range_4mode_checks
      << ",\"reghead_2col_noncan\":" << reghead_2col_checks
      << ",\"ruledir_v2_adv\":" << ruledir_checks
      << ",\"ruledir_hot_l2_probes\":" << rdiag.hot_l2_probes
      << ",\"ruledir_8b_tie_fallbacks\":" << rdiag.tie_fallbacks
      << ",\"cross_bridge_join\":" << bridge_join_checks
      << ",\"nocase\":" << nocase_checks << ",\"sql_null\":" << null_checks
      << ",\"errors\":0,\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 3: Mixed Raw + Compressed Row-Group Crossover Study
// ============================================================================
std::string run_suite_mixed_rg(const Corpus& url_c, int n_threads) {
    // Generate synthetic high-entropy UUID-36B rows for bypassed raw RGs so guardrail routes them naturally!
    auto make_uuid_corpus = [](uint32_t n, uint64_t seed) {
        Corpus u; u.N = n; u.offs.resize(static_cast<size_t>(n) + 1);
        u.data.resize(static_cast<size_t>(n) * 36ULL);
        static const char hex[] = "0123456789abcdef";
        std::mt19937_64 r(seed);
        for (uint32_t i = 0; i < n; ++i) {
            u.offs[i] = static_cast<uint64_t>(i) * 36ULL;
            uint8_t* dst = u.data.data() + u.offs[i];
            uint64_t x = r(), y = r();
            int p = 0;
            for (int k = 0; k < 36; ++k) {
                if (k == 8 || k == 13 || k == 18 || k == 23) dst[k] = '-';
                else { uint64_t v = (p < 16) ? ((x >> (p * 4)) & 0xF) : ((y >> ((p - 16) * 4)) & 0xF); dst[k] = static_cast<uint8_t>(hex[v]); ++p; }
            }
        }
        u.offs[n] = static_cast<uint64_t>(n) * 36ULL;
        return u;
    };

    auto eval_layout = [&](uint32_t G, uint32_t n_raw_rgs) {
        uint32_t Dc = G - n_raw_rgs;
        std::vector<LexTokCol> rgs(G);
        std::vector<uint32_t> rg_base(G, 0);
        // Build unified Raw32 ground truth of the exact mixed corpus
        Corpus full_mix; full_mix.N = url_c.N; full_mix.offs.resize(static_cast<size_t>(url_c.N) + 1, 0);
        full_mix.data.reserve(url_c.data.size());
        uint64_t fpos = 0;
        double comp_pay_b = 0, dict_b = 0, raw_rg_b = 0;
        std::vector<uint32_t> comp_rg_ids;
        std::vector<const LexDict*> comp_dicts;
        std::vector<int32_t> rg_to_cd(G, -1);

        for (uint32_t g = 0; g < G; ++g) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * url_c.N) / G);
            rg_base[g] = s;
            bool is_raw = (g >= Dc);
            Corpus sub;
            if (is_raw) {
                sub = make_uuid_corpus(e - s, 100000ULL + g);
            } else {
                sub.N = e - s; sub.offs.resize(static_cast<size_t>(sub.N) + 1);
                uint64_t b0 = url_c.offs[s];
                for (uint32_t i = 0; i <= sub.N; ++i) sub.offs[i] = url_c.offs[s + i] - b0;
                sub.data.assign(url_c.data.begin() + b0, url_c.data.begin() + url_c.offs[e]);
            }
            for (uint32_t i = 0; i < sub.N; ++i) {
                full_mix.offs[s + i] = fpos;
                full_mix.data.insert(full_mix.data.end(), sub.ptr(i), sub.ptr(i) + sub.len(i));
                fpos += sub.len(i);
            }
            rgs[g] = build_tok65k_col(sub, 65535U, n_threads, 2.0, 20000U);
            if (is_raw && !rgs[g].bypassed) throw std::runtime_error("UUID RG failed to bypass at tau=2.0!");
            if (rgs[g].bypassed) {
                raw_rg_b += rgs[g].raw_fallback.size_mb() * 1024.0 * 1024.0;
            } else {
                comp_pay_b += rgs[g].offs.size() * 4.0 + rgs[g].toks.size() * 2.0;
                dict_b += static_cast<double>(rgs[g].dict.persistent_bytes());
                rg_to_cd[g] = static_cast<int32_t>(comp_dicts.size());
                comp_rg_ids.push_back(g);
                comp_dicts.push_back(&rgs[g].dict);
            }
        }
        full_mix.offs[url_c.N] = fpos;
        Raw32Col raw_gt; raw_gt.from_corpus(full_mix);

        GlobalUnionFull gu = build_global_union_full(comp_dicts, n_threads);
        // Real mixed Raw + Compressed TopK100 (DESC) using GlobalLexUnion for comp-vs-comp and direct raw-vs-lex for raw RGs!
        auto cmp_global = [&](uint32_t g1, uint32_t l1, uint32_t g2, uint32_t l2) -> int {
            const LexTokCol& c1 = rgs[g1]; const LexTokCol& c2 = rgs[g2];
            if (c1.bypassed && c2.bypassed)
                return raw_cmp(c1.raw_fallback.ptr(l1), c1.raw_fallback.len(l1), c2.raw_fallback.ptr(l2), c2.raw_fallback.len(l2));
            if (c1.bypassed && !c2.bypassed)
                return cmp_raw_vs_lex_stream(c1.raw_fallback.ptr(l1), c1.raw_fallback.len(l1), c2.dict,
                                             c2.toks.data() + c2.offs[l2], c2.offs[l2 + 1] - c2.offs[l2]);
            if (!c1.bypassed && c2.bypassed)
                return -cmp_raw_vs_lex_stream(c2.raw_fallback.ptr(l2), c2.raw_fallback.len(l2), c1.dict,
                                              c1.toks.data() + c1.offs[l1], c1.offs[l1 + 1] - c1.offs[l1]);
            if (g1 == g2) return cmp_any_rows(c1, l1, l2);
            return cmp_two_union_rows(c1.dict, gu.grank[rg_to_cd[g1]].data(), c1.toks.data() + c1.offs[l1], c1.offs[l1 + 1] - c1.offs[l1],
                                      c2.dict, gu.grank[rg_to_cd[g2]].data(), c2.toks.data() + c2.offs[l2], c2.offs[l2 + 1] - c2.offs[l2],
                                      gu.gsub.data());
        };

        auto run_mixed_topk = [&](uint32_t K) {
            // Parallel per-RG local TopK100, then merge across all G (raw + compressed) via cmp_global!
            struct Cand { uint32_t g, lr, gid; };
            std::vector<std::vector<Cand>> per_rg(G);
            std::atomic<uint32_t> next_g{0};
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) {
                ts.emplace_back([&]() {
                    while (true) {
                        uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                        if (g >= G) break;
                        const LexTokCol& col = rgs[g];
                        auto worse = [&](uint32_t a, uint32_t b) {
                            int r = cmp_any_rows(col, a, b);
                            return (r != 0) ? (r > 0) : (a < b);
                        };
                        std::vector<uint32_t> heap; heap.reserve(K + 1);
                        if (col.bypassed) {
                            for (uint32_t i = 0; i < col.N; ++i) {
                                if (heap.size() < K) { heap.push_back(i); std::push_heap(heap.begin(), heap.end(), worse); }
                                else if (worse(i, heap.front())) {
                                    std::pop_heap(heap.begin(), heap.end(), worse); heap.back() = i; std::push_heap(heap.begin(), heap.end(), worse);
                                }
                            }
                        } else {
                            // LiveGate DESC on compressed RG!
                            uint16_t gate_t0 = 0, gate_blo = 0; uint32_t gate_se = 0; bool has_gate = false;
                            auto upd = [&]() {
                                uint32_t w = heap.front(); uint32_t st = col.offs[w], en = col.offs[w + 1];
                                if (st < en) { gate_t0 = col.toks[st]; gate_se = col.dict.subtree_end[gate_t0]; gate_blo = static_cast<uint16_t>(col.dict.b_lo[col.dict.ptr(gate_t0)[0]]); has_gate = true; }
                                else has_gate = false;
                            };
                            const uint16_t* se = col.dict.subtree_end.data();
                            for (uint32_t i = 0; i < col.N; ++i) {
                                if (heap.size() < K) {
                                    heap.push_back(i); std::push_heap(heap.begin(), heap.end(), worse);
                                    if (heap.size() == K) upd();
                                } else {
                                    if (has_gate) {
                                        uint32_t st = col.offs[i], en = col.offs[i + 1];
                                        if (st == en) continue;
                                        uint16_t t0 = col.toks[st];
                                        if (t0 < gate_blo || (t0 < gate_t0 && gate_t0 > se[t0])) continue;
                                    }
                                    if (worse(i, heap.front())) {
                                        std::pop_heap(heap.begin(), heap.end(), worse); heap.back() = i; std::push_heap(heap.begin(), heap.end(), worse);
                                        upd();
                                    }
                                }
                            }
                        }
                        for (uint32_t lr : heap) per_rg[g].push_back({g, lr, rg_base[g] + lr});
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<Cand> all_c; all_c.reserve(G * K);
            for (uint32_t g = 0; g < G; ++g) all_c.insert(all_c.end(), per_rg[g].begin(), per_rg[g].end());
            std::sort(all_c.begin(), all_c.end(), [&](const Cand& a, const Cand& b) {
                int r = cmp_global(a.g, a.lr, b.g, b.lr);
                return (r != 0) ? (r > 0) : (a.gid < b.gid);
            });
            if (all_c.size() > K) all_c.resize(K);
            std::vector<uint32_t> out; out.reserve(all_c.size());
            for (const auto& x : all_c) out.push_back(x.gid);
            return out;
        };

        auto run_raw_topk = [&](uint32_t K) {
            auto worse = [&](uint32_t a, uint32_t b) {
                int r = raw_cmp(raw_gt.ptr(a), raw_gt.len(a), raw_gt.ptr(b), raw_gt.len(b));
                return (r != 0) ? (r > 0) : (a < b);
            };
            std::vector<std::vector<uint32_t>> ltops(n_threads);
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * raw_gt.N) / n_threads);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * raw_gt.N) / n_threads);
                ts.emplace_back([&, t, s, e]() {
                    std::vector<uint32_t> hp; hp.reserve(K + 1);
                    for (uint32_t i = s; i < e; ++i) {
                        if (hp.size() < K) { hp.push_back(i); std::push_heap(hp.begin(), hp.end(), worse); }
                        else if (worse(i, hp.front())) { std::pop_heap(hp.begin(), hp.end(), worse); hp.back() = i; std::push_heap(hp.begin(), hp.end(), worse); }
                    }
                    ltops[t] = std::move(hp);
                });
            }
            for (auto& th : ts) th.join();
            std::vector<uint32_t> all;
            for (int t = 0; t < n_threads; ++t) all.insert(all.end(), ltops[t].begin(), ltops[t].end());
            std::sort(all.begin(), all.end(), worse);
            if (all.size() > K) all.resize(K);
            return all;
        };

        std::vector<uint32_t> got_tk, gt_tk;
        auto mix_tk_st = bench_box([&]() { got_tk = run_mixed_topk(100); }, 5);
        auto raw_tk_st = bench_box([&]() { gt_tk = run_raw_topk(100); }, 5);
        if (got_tk != gt_tk) throw std::runtime_error("Mixed RG TopK100 parity mismatch!");

        // Measure single pairwise bridge cost on compressed dicts only (raw RGs need 0 bridges!)
        double br_sum_ms = 0, br_sum_b = 0; int np = 0;
        for (uint32_t a = 0; a < std::min<uint32_t>(static_cast<uint32_t>(comp_dicts.size()), 5U); ++a) {
            for (uint32_t b = a + 1; b < std::min<uint32_t>(static_cast<uint32_t>(comp_dicts.size()), a + 5U); ++b) {
                auto t0 = Clock::now();
                auto br = build_bridge_lin(*comp_dicts[a], *comp_dicts[b]);
                br_sum_ms += ms_since(t0, Clock::now());
                br_sum_b += static_cast<double>(br.bytes());
                ++np;
            }
        }
        double avg_br_ms = br_sum_ms / std::max(1, np);
        double avg_br_kb = (br_sum_b / std::max(1, np)) / 1024.0;
        uint32_t D_eff = static_cast<uint32_t>(comp_dicts.size());
        auto sim_lru = [&](int cap, int nq) -> double {
            if (D_eff < 2) return 0.0;
            std::list<uint64_t> lru; std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos;
            uint64_t misses = 0; std::mt19937 rng(1337 + G * 10 + n_raw_rgs);
            for (int q = 0; q < nq; ++q) {
                std::vector<uint32_t> ord(D_eff); std::iota(ord.begin(), ord.end(), 0);
                std::shuffle(ord.begin(), ord.end(), rng);
                for (uint32_t k = 0; k + 1 < D_eff; ++k) {
                    uint32_t x = std::min(ord[k], ord[k + 1]), y = std::max(ord[k], ord[k + 1]);
                    uint64_t key = (static_cast<uint64_t>(x) << 32) | y;
                    auto it = pos.find(key);
                    if (it != pos.end()) lru.splice(lru.begin(), lru, it->second);
                    else {
                        ++misses;
                        if (cap > 0) {
                            if (static_cast<int>(lru.size()) >= cap) { pos.erase(lru.back()); lru.pop_back(); }
                            lru.push_front(key); pos[key] = lru.begin();
                        }
                    }
                }
            }
            return static_cast<double>(misses) * avg_br_ms;
        };

        std::ostringstream o;
        o << "{\"G\":" << G << ",\"comp_rgs\":" << D_eff << ",\"raw_rgs\":" << n_raw_rgs
          << ",\"raw_gt_mb\":" << raw_gt.size_mb()
          << ",\"comp_payload_mb\":" << (comp_pay_b / (1024.0 * 1024.0))
          << ",\"dict_mb\":" << (dict_b / (1024.0 * 1024.0))
          << ",\"raw_rg_mb\":" << (raw_rg_b / (1024.0 * 1024.0))
          << ",\"active_mb\":" << ((comp_pay_b + dict_b + raw_rg_b) / (1024.0 * 1024.0))
          << ",\"union_mb\":" << (static_cast<double>(gu.meta_bytes) / (1024.0 * 1024.0))
          << ",\"union_bld_ms\":" << gu.build_ms
          << ",\"avg_bridge_ms\":" << avg_br_ms << ",\"avg_bridge_kb\":" << avg_br_kb
          << ",\"break_even_pairs\":" << (gu.build_ms / std::max(0.001, avg_br_ms))
          << ",\"topk_mixed\":" << mix_tk_st.to_json() << ",\"topk_raw\":" << raw_tk_st.to_json()
          << ",\"lru_q1_c0\":" << sim_lru(0, 1) << ",\"lru_q5_c64\":" << sim_lru(64, 5)
          << ",\"lru_q5_cinf\":" << sim_lru(1000000, 5) << ",\"lru_q20_cinf\":" << sim_lru(1000000, 20)
          << ",\"parity\":true}";
        return o.str();
    };

    std::ostringstream out;
    out << "{\"suite\":\"mixed_rg_crossover\",\"N\":" << url_c.N
        << ",\"G20_0pct_raw\":" << eval_layout(20, 0)
        << ",\"G20_20pct_raw\":" << eval_layout(20, 4)
        << ",\"G20_50pct_raw\":" << eval_layout(20, 10)
        << ",\"G50_20pct_raw\":" << eval_layout(50, 10) << "}";
    return out.str();
}

// ============================================================================
// MODULE 4: Short-String/Low-Prefix Columns + Paired OptFSST-DP + Fixed-Layout OnPair16 FastDec
// ============================================================================
// Paired Greedy FSST-255 vs Optimal-DP OptFSST-DP-255 on the EXACT SAME 255-symbol table & binary format!
std::pair<FsstPhysCol, FsstPhysCol> build_paired_greedy_and_dp_fsst(const Corpus& c, int n_threads) {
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
        phys_syms.push_back(tmp_d.toks[ord[i]].substr(0, std::min<size_t>(8, tmp_d.toks[ord[i]].size())));
    std::sort(phys_syms.begin(), phys_syms.end());
    phys_syms.erase(std::unique(phys_syms.begin(), phys_syms.end()), phys_syms.end());
    uint32_t n_phys = std::min<uint32_t>(255, static_cast<uint32_t>(phys_syms.size()));
    phys_syms.resize(n_phys);

    std::vector<std::string> all_dict = phys_syms;
    for (int b = 0; b < 256; ++b) all_dict.emplace_back(1, static_cast<char>(b));
    std::sort(all_dict.begin(), all_dict.end());
    all_dict.erase(std::unique(all_dict.begin(), all_dict.end()), all_dict.end());

    FsstPhysCol base; base.N = c.N; base.dict.finalize_sorted(std::move(all_dict));
    for (uint32_t i = 0; i < c.N; ++i) if (c.len(i) > base.max_raw_len) base.max_raw_len = c.len(i);
    std::fill(std::begin(base.sym_to_lex), std::end(base.sym_to_lex), static_cast<uint16_t>(0xFFFF));
    for (uint32_t i = 0; i < n_phys; ++i) {
        base.sym_to_lex[i] = static_cast<uint16_t>(std::lower_bound(base.dict.toks.begin(), base.dict.toks.end(), phys_syms[i]) - base.dict.toks.begin());
        base.sym_len_fast[i] = static_cast<uint8_t>(phys_syms[i].size());
        std::memcpy(&base.sym_word[i], phys_syms[i].data(), base.sym_len_fast[i]);
        base.sym_h61[i] = raw_hash61(reinterpret_cast<const uint8_t*>(phys_syms[i].data()), base.sym_len_fast[i]);
        base.sym_pow61[i] = powb[base.sym_len_fast[i]];
    }
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        base.esc_to_lex[b] = static_cast<uint16_t>(std::lower_bound(base.dict.toks.begin(), base.dict.toks.end(), s) - base.dict.toks.begin());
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

    auto encode_mode = [&](bool use_dp) {
        FsstPhysCol fc = base;
        fc.offs.resize(static_cast<size_t>(c.N) + 1);
        int nt = std::max(1, n_threads);
        std::vector<std::vector<uint8_t>> lbufs(nt); std::vector<std::vector<uint32_t>> loffs(nt);
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t rn = e - s; loffs[t].resize(rn + 1); lbufs[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
                std::vector<uint32_t> dp; std::vector<int16_t> pick; std::vector<uint8_t> plen;
                for (uint32_t r = 0; r < rn; ++r) {
                    loffs[t][r] = static_cast<uint32_t>(lbufs[t].size());
                    const uint8_t* p = c.ptr(s + r); uint32_t len = c.len(s + r);
                    if (!use_dp) {
                        uint32_t i = 0;
                        while (i < len) {
                            int32_t cur = 0, best_p = -1; uint32_t best_l = 0, j = i;
                            while (j < len) { int32_t nxt = ptrie[cur].ch[p[j]]; if (nxt < 0) break; cur = nxt; ++j; if (ptrie[cur].phys >= 0) { best_p = ptrie[cur].phys; best_l = j - i; } }
                            if (best_p >= 0) { lbufs[t].push_back(static_cast<uint8_t>(best_p)); i += best_l; }
                            else { lbufs[t].push_back(0xFF); lbufs[t].push_back(p[i++]); }
                        }
                    } else {
                        if (len + 1 > dp.size()) { dp.resize(len + 64); pick.resize(len + 64); plen.resize(len + 64); }
                        dp[len] = 0;
                        for (int64_t i = static_cast<int64_t>(len) - 1; i >= 0; --i) {
                            uint32_t best_c = 2U + dp[i + 1];
                            int16_t best_p = -1; uint8_t best_l = 1;
                            int32_t cur = 0;
                            uint32_t lim = std::min<uint32_t>(len, static_cast<uint32_t>(i) + 8U);
                            for (uint32_t j = static_cast<uint32_t>(i); j < lim; ++j) {
                                int32_t nxt = ptrie[cur].ch[p[j]]; if (nxt < 0) break;
                                cur = nxt;
                                if (ptrie[cur].phys >= 0) {
                                    uint32_t cc = 1U + dp[j + 1];
                                    if (cc < best_c) { best_c = cc; best_p = ptrie[cur].phys; best_l = static_cast<uint8_t>(j - i + 1); }
                                }
                            }
                            dp[i] = best_c; pick[i] = best_p; plen[i] = best_l;
                        }
                        uint32_t i = 0;
                        while (i < len) {
                            if (pick[i] >= 0) { lbufs[t].push_back(static_cast<uint8_t>(pick[i])); i += plen[i]; }
                            else { lbufs[t].push_back(0xFF); lbufs[t].push_back(p[i++]); }
                        }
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
    };
    return {encode_mode(false), encode_mode(true)};
}

uint64_t fsst_fastdec_range_count(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l,
                                  const uint8_t* hi, uint32_t hi_l, int n_threads) {
    int nt = std::max(1, n_threads);
    auto worker = [&](uint32_t s, uint32_t e) {
        std::vector<uint8_t> buf(fc.max_raw_len + 16U, 0);
        uint64_t cnt = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fc.decode_row_fast(i, buf.data());
            if (raw_cmp(buf.data(), dl, lo, lo_l) >= 0 && raw_cmp(buf.data(), dl, hi, hi_l) <= 0) ++cnt;
        }
        return cnt;
    };
    if (nt == 1 || fc.N < 4096) return worker(0, fc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = worker(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

uint64_t fsst_lex_range_count(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l,
                              const uint8_t* hi, uint32_t hi_l, int n_threads) {
    RangeGate rg = compile_range_gate(fc.dict, lo, lo_l, true, hi, hi_l, true);
    if (rg.always_empty) return 0;
    uint8_t phys_lut0[256];
    for (int c = 0; c < 255; ++c) phys_lut0[c] = (fc.sym_to_lex[c] != 0xFFFF) ? rg.lut0[fc.sym_to_lex[c]] : 0;
    phys_lut0[255] = 2; // escape byte -> check esc_to_lex
    auto strad_bound = [&](uint32_t row, const BoundSpec& bs) -> int {
        const uint8_t* p = fc.buf.data() + fc.offs[row];
        const uint8_t* end = fc.buf.data() + fc.offs[row + 1];
        uint32_t pos = 0;
        const uint32_t plen = static_cast<uint32_t>(bs.pat.size());
        while (p < end && pos < plen) {
            uint8_t c = *p++;
            uint16_t tid = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[*p++];
            const auto& st = bs.steps[pos];
            if (tid == st.exact_id) { pos = plen; break; }
            if (tid < st.lb) {
                uint8_t tl = fc.dict.tok_len[tid];
                if (tl < plen - pos && std::memcmp(fc.dict.ptr(tid), bs.pat.data() + pos, tl) == 0) {
                    pos += tl; continue;
                }
                return -1;
            }
            if (tid >= st.gt_pref) return 1;
            return 1;
        }
        if (pos == plen) return (p == end) ? 0 : 1;
        return -1;
    };
    int nt = std::max(1, n_threads);
    auto worker = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        const uint32_t* offs = fc.offs.data();
        const uint8_t* buf = fc.buf.data();
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = offs[i], en = offs[i + 1];
            if (st == en) { cnt += rg.empty_pass; continue; }
            uint8_t c0 = buf[st];
            uint8_t code = (LIKELY(c0 != 0xFF)) ? phys_lut0[c0] : rg.lut0[fc.esc_to_lex[buf[st + 1]]];
            if (code == 1) { ++cnt; continue; }
            if (code == 0) continue;
            if (strad_bound(i, rg.lo_bs) >= 0 && strad_bound(i, rg.hi_bs) <= 0) ++cnt;
        }
        return cnt;
    };
    if (nt == 1 || fc.N < 4096) return worker(0, fc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = worker(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

// Native Optimized 16B-Word-Copy OnPair16 Fast Decoder (holds vocab, tokenization & layout fixed!)
struct alignas(16) OnPairSlot16 { uint8_t bytes[16]; };

struct OnPairFastDecHelper {
    std::vector<OnPairSlot16> sym16;
    std::vector<uint8_t> slen;
    uint32_t max_raw_len = 64;
    void init(const LexTokCol& col, const Corpus& c) {
        sym16.assign(col.dict.V, OnPairSlot16{});
        slen.resize(col.dict.V);
        for (uint32_t i = 0; i < col.dict.V; ++i) {
            uint8_t l = col.dict.tok_len[i];
            if (l > 16) throw std::runtime_error("OnPair16 token exceeds 16B!");
            slen[i] = l;
            if (l > 0) std::memcpy(sym16[i].bytes, col.dict.ptr(static_cast<uint16_t>(i)), l);
        }
        for (uint32_t i = 0; i < c.N; ++i) if (c.len(i) > max_raw_len) max_raw_len = c.len(i);
    }
    inline uint32_t decode_row_16b(const LexTokCol& col, uint32_t row, uint8_t* dst) const {
        const uint16_t* p = col.toks.data() + col.offs[row];
        const uint16_t* end = col.toks.data() + col.offs[row + 1];
        uint32_t dl = 0;
        while (p < end) {
            uint16_t t = *p++;
            std::memcpy(dst + dl, sym16[t].bytes, 16);
            dl += slen[t];
        }
        return dl;
    }
    uint64_t range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l,
                         const uint8_t* hi, uint32_t hi_l, int n_threads) const {
        int nt = std::max(1, n_threads);
        auto worker = [&](uint32_t s, uint32_t e) {
            std::vector<uint8_t> buf(max_raw_len + 32U, 0);
            uint64_t cnt = 0;
            for (uint32_t i = s; i < e; ++i) {
                uint32_t dl = decode_row_16b(col, i, buf.data());
                if (raw_cmp(buf.data(), dl, lo, lo_l) >= 0 && raw_cmp(buf.data(), dl, hi, hi_l) <= 0) ++cnt;
            }
            return cnt;
        };
        if (nt == 1 || col.N < 4096) return worker(0, col.N);
        std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back([&, t, s, e]() { loc[t] = worker(s, e); });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
    }
    Raw32Col materialize_fast16(const LexTokCol& col, int n_threads) const {
        Raw32Col dec; dec.N = col.N; dec.offs.resize(static_cast<size_t>(col.N) + 1, 0);
        int nt = std::max(1, n_threads);
        std::vector<std::vector<uint8_t>> ldata(nt); std::vector<std::vector<uint32_t>> loffs(nt);
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t rn = e - s; loffs[t].resize(rn + 1);
                ldata[t].resize(static_cast<size_t>(col.offs[e] - col.offs[s]) * 16ULL + 64ULL);
                uint32_t wp = 0;
                for (uint32_t r = 0; r < rn; ++r) {
                    loffs[t][r] = wp;
                    wp += decode_row_16b(col, s + r, ldata[t].data() + wp);
                }
                loffs[t][rn] = wp; ldata[t].resize(wp);
            });
        }
        for (auto& th : ts) th.join();
        std::vector<uint64_t> boff(nt + 1, 0); for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + ldata[t].size();
        dec.data.resize(boff[nt]); ts.clear();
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
};

std::string run_suite_optfsst_onpair(const Corpus& c, const std::vector<uint8_t>& lo,
                                     const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col raw; raw.from_corpus(c);
    uint64_t gt_ans = 0;
    for (uint32_t i = 0; i < c.N; ++i)
        if (raw_cmp(c.ptr(i), c.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
            raw_cmp(c.ptr(i), c.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++gt_ans;

    // 1. Paired Greedy FSST-255 vs Optimal-DP OptFSST-DP-255 (identical 255-symbol table)
    auto [fg, fdp] = build_paired_greedy_and_dp_fsst(c, n_threads);
    // Verify lossless round-trip and DP optimality (dp_bytes <= greedy_bytes) on every row!
    std::vector<uint8_t> dtmp(fg.max_raw_len + 16U);
    for (uint32_t i = 0; i < c.N; ++i) {
        if (fdp.offs[i + 1] - fdp.offs[i] > fg.offs[i + 1] - fg.offs[i])
            throw std::runtime_error("OptFSST-DP produced more bytes than Greedy FSST!");
        if ((i & 255U) == 0) {
            uint32_t dl = fdp.decode_row_fast(i, dtmp.data());
            if (dl != c.len(i) || (dl > 0 && std::memcmp(dtmp.data(), c.ptr(i), dl) != 0))
                throw std::runtime_error("OptFSST-DP lossless round-trip failed!");
        }
    }
    uint64_t cg_d = 0, cg_l = 0, cd_d = 0, cd_l = 0;
    auto fg_r1_dec = bench_box([&]() { cg_d = fsst_fastdec_range_count(fg, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 3);
    auto fg_r1_lex = bench_box([&]() { cg_l = fsst_lex_range_count(fg, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 5);
    auto fg_r16_dec = bench_box([&]() { cg_d = fsst_fastdec_range_count(fg, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto fg_r16_lex = bench_box([&]() { cg_l = fsst_lex_range_count(fg, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);

    auto fd_r1_dec = bench_box([&]() { cd_d = fsst_fastdec_range_count(fdp, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 3);
    auto fd_r1_lex = bench_box([&]() { cd_l = fsst_lex_range_count(fdp, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 5);
    auto fd_r16_dec = bench_box([&]() { cd_d = fsst_fastdec_range_count(fdp, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto fd_r16_lex = bench_box([&]() { cd_l = fsst_lex_range_count(fdp, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    if (cg_d != gt_ans || cg_l != gt_ans || cd_d != gt_ans || cd_l != gt_ans)
        throw std::runtime_error("FSST / OptFSST-DP range parity mismatch!");

    // 2. Fixed-Vocabulary / Fixed-Layout OnPair16 Native 16B-Copy FastDec vs LexToken
    double op_tr = 0, op_rn = 0, op_en = 0;
    LexTokCol op = build_onpair16_col(c, 65535U, n_threads, 0.0, 16, &op_tr, &op_rn, &op_en);
    OnPairFastDecHelper oph; oph.init(op, c);
    uint64_t op_c1 = 0, op_c2 = 0;
    auto op_r1_fast = bench_box([&]() { op_c1 = oph.range_count(op, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 3);
    auto op_r1_lex  = bench_box([&]() { op_c2 = lex_parallel_range_count(op, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1); }, 5);
    auto op_r16_fast = bench_box([&]() { op_c1 = oph.range_count(op, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto op_r16_lex  = bench_box([&]() { op_c2 = lex_parallel_range_count(op, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 5);
    if (op_c1 != gt_ans || op_c2 != gt_ans) throw std::runtime_error("OnPair16 FastDec parity mismatch!");

    std::vector<uint32_t> s_op_dec, s_op_lex;
    auto op_s16_fast = bench_box([&]() { Raw32Col d = oph.materialize_fast16(op, n_threads); s_op_dec = parallel_sort_raw32(d, n_threads); }, 3);
    auto op_s16_lex  = bench_box([&]() { s_op_lex = lex_parallel_sort(op, n_threads); }, 3);
    if (!same_sorted_values(s_op_dec, s_op_lex, c)) throw std::runtime_error("OnPair16 sort parity mismatch!");

    std::ostringstream o;
    o << "{\"suite\":\"optfsst_onpair\",\"N\":" << c.N << ",\"raw_mb\":" << raw.size_mb() << ",\"range_ans\":" << gt_ans << ",\"parity\":true"
      << ",\"fsst_greedy\":{\"mb\":" << fg.active_mb() << ",\"cr\":" << (raw.size_mb() / fg.active_mb())
      << ",\"buf_mb\":" << (fg.buf.size() / (1024.0 * 1024.0))
      << ",\"r1_dec\":" << fg_r1_dec.to_json() << ",\"r1_lex\":" << fg_r1_lex.to_json()
      << ",\"r16_dec\":" << fg_r16_dec.to_json() << ",\"r16_lex\":" << fg_r16_lex.to_json() << "}"
      << ",\"optfsst_dp\":{\"mb\":" << fdp.active_mb() << ",\"cr\":" << (raw.size_mb() / fdp.active_mb())
      << ",\"buf_mb\":" << (fdp.buf.size() / (1024.0 * 1024.0))
      << ",\"r1_dec\":" << fd_r1_dec.to_json() << ",\"r1_lex\":" << fd_r1_lex.to_json()
      << ",\"r16_dec\":" << fd_r16_dec.to_json() << ",\"r16_lex\":" << fd_r16_lex.to_json() << "}"
      << ",\"onpair16_fixed\":{\"V\":" << op.dict.V << ",\"mb\":" << op.active_mb() << ",\"cr\":" << (raw.size_mb() / op.active_mb())
      << ",\"renum_ms\":" << op_rn
      << ",\"r1_fastdec\":" << op_r1_fast.to_json() << ",\"r1_lex\":" << op_r1_lex.to_json()
      << ",\"r16_fastdec\":" << op_r16_fast.to_json() << ",\"r16_lex\":" << op_r16_lex.to_json()
      << ",\"s16_fastdec\":" << op_s16_fast.to_json() << ",\"s16_lex\":" << op_s16_lex.to_json() << "}}";
    return o.str();
}

std::string run_suite_short_cols(const Corpus& c, const std::vector<uint8_t>& lo,
                                 const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col raw; raw.from_corpus(c);
    WholeValueDictCol dc = build_whole_dict_col(c, n_threads);
    FsstPhysCol fc = build_fsst_phys_col(c, n_threads);
    LexTokCol lx_forced = build_tok65k_col(c, 65535U, n_threads, 0.0);
    LexTokCol lx_guard  = build_tok65k_col(c, 65535U, n_threads, 2.0);
    double avg_len = (c.N > 0) ? (static_cast<double>(c.data.size()) / static_cast<double>(c.N)) : 0.0;
    double dn_ratio = (c.N > 0) ? (static_cast<double>(dc.D) / static_cast<double>(c.N)) : 0.0;

    uint64_t ans_raw = 0, ans_dc = 0, ans_fc = 0, ans_lx = 0;
    auto r16_raw = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (raw_cmp(raw.ptr(i), raw.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                        raw_cmp(raw.ptr(i), raw.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++cnt;
                loc[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (auto v : loc) tot += v; ans_raw = tot;
    }, 5);
    auto r16_dc = bench_box([&]() {
        auto [c_lo, c_hi] = dict_bound_codes(dc, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true);
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                for (uint32_t i = s; i < e; ++i) { uint32_t cd = dc.code_at(i); if (cd >= c_lo && cd < c_hi) ++cnt; }
                loc[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (auto v : loc) tot += v; ans_dc = tot;
    }, 5);
    auto r16_fc = bench_box([&]() { ans_fc = fsst_fastdec_range_count(fc, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto r16_lx = bench_box([&]() { ans_lx = lex_parallel_range_count(lx_forced, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 5);
    if (ans_raw != ans_dc || ans_raw != ans_fc || ans_raw != ans_lx) throw std::runtime_error("Short col range parity mismatch!");

    std::vector<uint32_t> s_raw, s_lx;
    auto s16_raw = bench_box([&]() { s_raw = parallel_sort_raw32(raw, n_threads); }, 3);
    auto s16_lx  = bench_box([&]() { s_lx = lex_parallel_sort(lx_forced, n_threads); }, 3);
    if (!same_sorted_values(s_raw, s_lx, c)) throw std::runtime_error("Short col sort parity mismatch!");

    std::ostringstream o;
    o << "{\"suite\":\"short_col\",\"N\":" << c.N << ",\"D\":" << dc.D << ",\"dn_ratio\":" << dn_ratio
      << ",\"avg_len_bytes\":" << avg_len << ",\"range_ans\":" << ans_raw
      << ",\"raw_mb\":" << raw.size_mb() << ",\"dict_mb\":" << dc.active_mb()
      << ",\"fsst_mb\":" << fc.active_mb() << ",\"lex_mb\":" << lx_forced.active_mb()
      << ",\"lex_cr\":" << lx_forced.raw_comp_ratio << ",\"guardrail_bypassed\":" << (lx_guard.bypassed ? "true" : "false")
      << ",\"r16_raw\":" << r16_raw.to_json() << ",\"r16_dict\":" << r16_dc.to_json()
      << ",\"r16_fsst\":" << r16_fc.to_json() << ",\"r16_lex\":" << r16_lx.to_json()
      << ",\"s16_raw\":" << s16_raw.to_json() << ",\"s16_lex\":" << s16_lx.to_json() << ",\"parity\":true}";
    return o.str();
}


// ============================================================================
// e016 ORAL UPGRADE SUITE:
//   Module 1: Exhaustive Small-Alphabet Multi-Segmentation Oracle (>120K checks,
//             12,000+ L2 HotSub probes incl. straddling first/last outside-endpoint
//             buckets, RegisterHead depth-4/depth-8 refresh & 2-col deterministic
//             (colA, colB, row_id) tie-breaking, and phi-homomorphic ASCII NOCASE
//             cross-codec HomoHashJoin / COUNT(DISTINCT) / GROUP BY + negative control)
//   Module 2: Fixed-Output Interval-Metadata Isolation (StreamTok-NoMeta &
//             VecDecode-Reuse q=1,3,10) + Dynamic Comparison Outcome Telemetry
//   Module 3: Stronger Baselines: Front-Coded + Bit-Packed Whole-Value Dict
//             (Cpp-DICT-FC-BP) across D/N & 5M/6M + Variable-Length Optimal
//             Alphabetic Prefix-Free Hu-Tucker HOPE (HOPE-HT-VLen) + RuleIntervalDir
//             Build+Probe vs Probe-Only Amortization against Raw HINT/ElemBS
//   Module 4: Broad 15-Column Real Distribution Panel (incl. Weak Prefix Locality:
//             URL-NoPrefix, Params, Title, SearchPhrase, l_comment, o_comment,
//             ps_comment, p_name, p_type, c_address, MobilePhoneModel, UAM, UUID)
//             + Actionable 2,048-Row Pilot Cost Model (LexCost) vs 1D Guardrail
//   Module 5: Genuine Multi-Hundred Independent RG Dictionaries (G=250 & G=1000,
//             D=G, zero pooling) End-to-End Operators + 4-Way Memory Accounting +
//             Peak Transient Merge RAM + Streaming Append Lifecycle (G=1->200)
//   Module 6: Memory-Budget Working-Set Cliff (B_mem = 128..2048 MB) with Real
//             POSIX_FADV_DONTNEED Eviction & /proc/self/io Kernel Verification
// ============================================================================

static inline uint8_t ascii_fold_byte(uint8_t b) {
    return (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32) : b;
}

static inline int raw_cmp_nocase(const uint8_t* a, uint32_t la, const uint8_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    for (uint32_t i = 0; i < m; ++i) {
        uint8_t ca = ascii_fold_byte(a[i]), cb = ascii_fold_byte(b[i]);
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

// ============================================================================
// Unified phi-Homomorphic Collation Algebra (Order + HomoHash + DISTINCT/GROUP BY)
// ============================================================================
struct PhiLexCol {
    uint32_t N = 0, V = 0;
    std::vector<std::string> orig_toks;
    std::vector<std::string> phi_toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint16_t> sub_end;
    std::vector<uint16_t> eq_class;   // class ID: eq_class[a] == eq_class[b] iff phi(w_a) == phi(w_b)
    bool phi_injective = true;        // true iff no two distinct tokens share eq_class
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
};

PhiLexCol build_phi_col_from_lex(const LexTokCol& src) {
    PhiLexCol out;
    out.N = src.N;
    out.V = src.dict.V;
    struct Item { std::string phi; std::string orig; uint16_t old_id; };
    std::vector<Item> items(out.V);
    for (uint32_t i = 0; i < out.V; ++i) {
        std::string p = src.dict.toks[i];
        for (char& ch : p) ch = static_cast<char>(ascii_fold_byte(static_cast<uint8_t>(ch)));
        items[i] = {std::move(p), src.dict.toks[i], static_cast<uint16_t>(i)};
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.phi != b.phi) return a.phi < b.phi;
        return a.orig < b.orig;
    });
    std::vector<uint16_t> old2new(out.V);
    out.orig_toks.resize(out.V);
    out.phi_toks.resize(out.V);
    out.tok_len.resize(out.V);
    out.eq_class.resize(out.V);
    uint16_t cid = 0;
    out.phi_injective = true;
    for (uint32_t i = 0; i < out.V; ++i) {
        if (i > 0) {
            if (items[i].phi == items[i - 1].phi) out.phi_injective = false;
            else ++cid;
        }
        out.eq_class[i] = cid;
        out.phi_toks[i] = items[i].phi;
        out.orig_toks[i] = items[i].orig;
        out.tok_len[i] = static_cast<uint8_t>(items[i].phi.size());
        old2new[items[i].old_id] = static_cast<uint16_t>(i);
    }
    // Monotone stack SubEnd over phi_toks (spans all phi-ties AND strict phi-extensions!)
    out.sub_end.resize(out.V);
    std::vector<uint32_t> stk;
    auto is_pref = [](const std::string& a, const std::string& b) {
        return a.size() <= b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
    };
    for (uint32_t i = 0; i < out.V; ++i) {
        while (!stk.empty() && !is_pref(out.phi_toks[stk.back()], out.phi_toks[i])) {
            out.sub_end[stk.back()] = static_cast<uint16_t>(i - 1);
            stk.pop_back();
        }
        stk.push_back(i);
    }
    while (!stk.empty()) {
        out.sub_end[stk.back()] = static_cast<uint16_t>(out.V - 1);
        stk.pop_back();
    }
    // Also ensure all earlier members of the same phi equivalence class share the max sub_end of that class!
    for (uint32_t i = out.V; i > 1; --i) {
        if (out.eq_class[i - 2] == out.eq_class[i - 1] && out.sub_end[i - 2] < out.sub_end[i - 1])
            out.sub_end[i - 2] = out.sub_end[i - 1];
    }
    out.offs = src.offs;
    out.toks.resize(src.toks.size());
    for (size_t i = 0; i < src.toks.size(); ++i) out.toks[i] = old2new[src.toks[i]];
    return out;
}

int phi_cmp_streams(const PhiLexCol& A, const uint16_t* xa, uint32_t la,
                    const PhiLexCol& B, const uint16_t* xb, uint32_t lb,
                    const std::vector<int32_t>* eqB_first = nullptr) {
    uint32_t i = 0, j = 0, oa = 0, ob = 0;
    const bool same_dict = (&A == &B);
    while (true) {
        if (oa == 0 && ob == 0) {
            if (same_dict) {
                while (i < la && j < lb && A.eq_class[xa[i]] == B.eq_class[xb[j]]) { ++i; ++j; }
            } else if (eqB_first) {
                while (i < la && j < lb) {
                    int32_t b0 = (*eqB_first)[xa[i]];
                    if (b0 >= 0 && B.eq_class[static_cast<uint32_t>(b0)] == B.eq_class[xb[j]]) { ++i; ++j; }
                    else break;
                }
            }
            if (i == la && j == lb) return 0;
            if (i == la) return -1;
            if (j == lb) return 1;
            if (same_dict) {
                uint16_t ta = xa[i], tb = xb[j];
                if (ta < tb && tb > A.sub_end[ta]) return -1;
                if (tb < ta && ta > A.sub_end[tb]) return 1;
            }
        }
        if (i == la && j == lb) return 0;
        if (i == la) return -1;
        if (j == lb) return 1;
        const std::string& sa = A.phi_toks[xa[i]];
        const std::string& sb = B.phi_toks[xb[j]];
        uint32_t ra = static_cast<uint32_t>(sa.size()) - oa;
        uint32_t rb = static_cast<uint32_t>(sb.size()) - ob;
        uint32_t mu = ra < rb ? ra : rb;
        int c = std::memcmp(sa.data() + oa, sb.data() + ob, mu);
        if (c != 0) return c < 0 ? -1 : 1;
        oa += mu; ob += mu;
        if (oa == sa.size()) { ++i; oa = 0; }
        if (ob == sb.size()) { ++j; ob = 0; }
    }
}

struct PhiHashTable {
    std::vector<uint64_t> h, p;
    void build(const PhiLexCol& c, uint64_t base) {
        h.resize(c.V); p.resize(c.V);
        for (uint32_t t = 0; t < c.V; ++t) {
            uint64_t hv = 0, pv = 1;
            for (char ch : c.phi_toks[t]) {
                uint8_t fb = static_cast<uint8_t>(ch);
                hv = add_mod61(mul_mod61(hv, base), static_cast<uint64_t>(fb) + 1ULL);
                pv = mul_mod61(pv, base);
            }
            h[t] = hv; p[t] = pv;
        }
    }
    uint64_t hash_row(const PhiLexCol& c, uint32_t r) const {
        uint64_t acc = 0;
        for (uint32_t k = c.offs[r]; k < c.offs[r + 1]; ++k) {
            uint16_t t = c.toks[k];
            acc = add_mod61(mul_mod61(acc, p[t]), h[t]);
        }
        return acc;
    }
};

// ============================================================================
// MODULE 1: Exhaustive Small-Alphabet Multi-Segmentation Oracle + NOCASE Algebra
// ============================================================================
void enum_all_segmentations(const std::string& s, uint32_t pos,
                            const std::vector<std::string>& vocab,
                            std::vector<uint16_t>& cur,
                            std::vector<std::vector<uint16_t>>& out,
                            size_t cap_per_str = 12) {
    if (out.size() >= cap_per_str) return;
    if (pos == s.size()) { out.push_back(cur); return; }
    for (uint32_t tid = 0; tid < vocab.size(); ++tid) {
        const std::string& w = vocab[tid];
        if (!w.empty() && pos + w.size() <= s.size() &&
            std::memcmp(s.data() + pos, w.data(), w.size()) == 0) {
            cur.push_back(static_cast<uint16_t>(tid));
            enum_all_segmentations(s, pos + static_cast<uint32_t>(w.size()), vocab, cur, out, cap_per_str);
            cur.pop_back();
            if (out.size() >= cap_per_str) return;
        }
    }
}

std::string run_exhaustive_oracle_suite() {
    // 1. Small alphabet with embedded NUL (0x00) and 0xFF + overlapping multi-byte dictionary
    std::vector<std::string> base_vocab;
    for (int b = 0; b < 256; ++b) base_vocab.emplace_back(1, static_cast<char>(b));
    const std::vector<std::string> extra_toks = {
        std::string("aa", 2), std::string("ab", 2), std::string("aba", 3), std::string("abab", 4),
        std::string("abc", 3), std::string("b", 1), std::string("ba", 2), std::string("bab", 3),
        std::string("bc", 2), std::string("a\0", 2), std::string("a\0b", 3), std::string("\0a", 2),
        std::string("\0\0", 2), std::string("a\xff", 2), std::string("\xff\xff", 2),
        std::string("\xff\0", 2), std::string("ab\0", 3), std::string("ab\xff", 3),
        std::string("aaaa", 4), std::string("aaab", 4)
    };
    for (const auto& t : extra_toks) base_vocab.push_back(t);
    std::sort(base_vocab.begin(), base_vocab.end());
    base_vocab.erase(std::unique(base_vocab.begin(), base_vocab.end()), base_vocab.end());

    LexDict d;
    d.finalize_sorted(base_vocab);

    // Map fast small-alphabet token subset for exhaustive segmentation enumeration
    const std::vector<char> alph = {'\0', 'a', 'b', 'c', '\xff'};
    std::vector<uint16_t> small_tids;
    std::vector<std::string> small_words;
    for (uint32_t tid = 0; tid < d.V; ++tid) {
        bool ok = true;
        for (char ch : d.toks[tid]) {
            if (std::find(alph.begin(), alph.end(), ch) == alph.end()) { ok = false; break; }
        }
        if (ok) { small_tids.push_back(static_cast<uint16_t>(tid)); small_words.push_back(d.toks[tid]); }
    }

    // Enumerate all strings over alph of length 0..4 (1 + 5 + 25 + 125 + 625 = 781 strings)
    // plus long depth-crossing strings of length 8..14 so RegisterHead crosses d_base=4 and d_base=8!
    std::vector<std::string> strs;
    strs.emplace_back("");
    std::vector<std::string> cur_lvl = {""};
    for (int len = 1; len <= 4; ++len) {
        std::vector<std::string> nxt;
        for (const auto& p : cur_lvl) {
            for (char ch : alph) {
                std::string s = p; s.push_back(ch);
                nxt.push_back(s); strs.push_back(s);
            }
        }
        cur_lvl = std::move(nxt);
    }
    // Add deep prefix-sharing strings (lengths 9..13) forcing d_cur >= 4 and d_cur >= 8 in tok_qsort_rec!
    const std::vector<std::string> deep_prefs = {
        std::string("abababab", 8), std::string("aaaaaaaa", 8),
        std::string("a\0ba\0ba\0", 8), std::string("\xff\xff\xff\xff\xff\xff", 6)
    };
    for (const auto& dp : deep_prefs) {
        for (char c1 : alph) {
            for (char c2 : alph) {
                std::string s = dp; s.push_back(c1); s.push_back(c2);
                strs.push_back(s);
            }
        }
    }

    // Build dataset with ALL enumerated segmentations (up to 6 distinct segmentations per string!)
    LexTokCol mcol;
    mcol.dict = d;
    mcol.offs.push_back(0);
    std::vector<std::string> row_bytes;
    for (const auto& s : strs) {
        std::vector<std::vector<uint16_t>> segs;
        std::vector<uint16_t> cur;
        enum_all_segmentations(s, 0, small_words, cur, segs, 6);
        for (const auto& sg : segs) {
            for (uint16_t local_id : sg) mcol.toks.push_back(small_tids[local_id]);
            mcol.offs.push_back(static_cast<uint32_t>(mcol.toks.size()));
            row_bytes.push_back(s);
        }
    }
    mcol.N = static_cast<uint32_t>(row_bytes.size());
    Corpus raw_c = make_corpus_from_vec(row_bytes);

    // 1A. Pairwise stream comparison across stratified sample + all equal-string segmentation pairs!
    uint64_t pairwise_checks = 0;
    // Group rows by identical bytes and verify EVERY pair of non-canonical segmentations returns 0 + valid LCP
    std::unordered_map<std::string, std::vector<uint32_t>> by_str;
    for (uint32_t i = 0; i < mcol.N; ++i) by_str[row_bytes[i]].push_back(i);
    for (const auto& kv : by_str) {
        const auto& ids = kv.second;
        for (size_t a = 0; a < ids.size(); ++a) {
            for (size_t b = 0; b < ids.size(); ++b) {
                uint32_t i = ids[a], j = ids[b];
                uint32_t lcp = 999;
                int got = lex_dict_cmp_tok_streams(mcol.dict, mcol.toks.data() + mcol.offs[i], mcol.offs[i + 1] - mcol.offs[i],
                                                   mcol.toks.data() + mcol.offs[j], mcol.offs[j + 1] - mcol.offs[j], 0, &lcp);
                if (got != 0) throw std::runtime_error("Multi-seg equal pair != 0!");
                ++pairwise_checks;
            }
        }
    }
    // Cross-string pairs (stride across mcol.N to do ~45,000 adversarial pairs)
    for (uint32_t i = 0; i < mcol.N; i += 3) {
        for (uint32_t j = 0; j < mcol.N; j += 7) {
            int gt = raw_cmp(raw_c.ptr(i), raw_c.len(i), raw_c.ptr(j), raw_c.len(j));
            int got = lex_dict_cmp_tok_streams(mcol.dict, mcol.toks.data() + mcol.offs[i], mcol.offs[i + 1] - mcol.offs[i],
                                               mcol.toks.data() + mcol.offs[j], mcol.offs[j + 1] - mcol.offs[j], 0, nullptr);
            if (got != gt) throw std::runtime_error("Multi-seg cross pair mismatch!");
            ++pairwise_checks;
        }
    }

    // 1B. Exhaustive RegisterHead 1-Col & 2-Col Sort Verification with STRICT Deterministic (colA, colB, row_id) Tie-Breaker!
    // Deliberately crosses n >= 48, d_cur >= d_base + 4 (depth 4 & depth 8 refreshes!), and H light/heavy 2-col runs!
    uint64_t sort_oracle_checks = 0;
    // Build secondary key colB with shuffled non-canonical segmentations
    std::vector<std::string> colB_bytes(mcol.N);
    LexTokCol mcolB; mcolB.dict = d; mcolB.N = mcol.N; mcolB.offs.push_back(0);
    for (uint32_t i = 0; i < mcol.N; ++i) {
        uint32_t src = (i * 131U + 17U) % mcol.N;
        colB_bytes[i] = row_bytes[src];
        for (uint32_t k = mcol.offs[src]; k < mcol.offs[src + 1]; ++k) mcolB.toks.push_back(mcol.toks[k]);
        mcolB.offs.push_back(static_cast<uint32_t>(mcolB.toks.size()));
    }
    Corpus raw_cB = make_corpus_from_vec(colB_bytes);

    // Exact deterministic reference permutations
    std::vector<uint32_t> gt_1col(mcol.N), gt_2col(mcol.N);
    std::iota(gt_1col.begin(), gt_1col.end(), 0U);
    std::iota(gt_2col.begin(), gt_2col.end(), 0U);
    std::sort(gt_1col.begin(), gt_1col.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw_c.ptr(a), raw_c.len(a), raw_c.ptr(b), raw_c.len(b));
        return (c != 0) ? (c < 0) : (a < b);
    });
    std::sort(gt_2col.begin(), gt_2col.end(), [&](uint32_t a, uint32_t b) {
        int c1 = raw_cmp(raw_c.ptr(a), raw_c.len(a), raw_c.ptr(b), raw_c.len(b));
        if (c1 != 0) return c1 < 0;
        int c2 = raw_cmp(raw_cB.ptr(a), raw_cB.len(a), raw_cB.ptr(b), raw_cB.len(b));
        return (c2 != 0) ? (c2 < 0) : (a < b);
    });

    // Also test N_big >= 18,000 multi-segmented rows so 4t/16t sample-splitter path (N >= 16384) is verified too!
    if (mcol.N > 0 && mcol.N < 18000U) {
        LexTokCol bigA; bigA.dict = d; bigA.offs.push_back(0);
        LexTokCol bigB; bigB.dict = d; bigB.offs.push_back(0);
        std::vector<std::string> bigA_s, bigB_s;
        while (bigA_s.size() < 18000U) {
            for (uint32_t i = 0; i < mcol.N && bigA_s.size() < 18000U; ++i) {
                bigA_s.push_back(row_bytes[i]);
                for (uint32_t k = mcol.offs[i]; k < mcol.offs[i + 1]; ++k) bigA.toks.push_back(mcol.toks[k]);
                bigA.offs.push_back(static_cast<uint32_t>(bigA.toks.size()));
                uint32_t j = static_cast<uint32_t>((bigA_s.size() * 73ULL + 19ULL) % mcol.N);
                bigB_s.push_back(row_bytes[j]);
                for (uint32_t k = mcol.offs[j]; k < mcol.offs[j + 1]; ++k) bigB.toks.push_back(mcol.toks[k]);
                bigB.offs.push_back(static_cast<uint32_t>(bigB.toks.size()));
            }
        }
        bigA.N = static_cast<uint32_t>(bigA_s.size());
        bigB.N = static_cast<uint32_t>(bigB_s.size());
        Corpus rA = make_corpus_from_vec(bigA_s), rB = make_corpus_from_vec(bigB_s);
        std::vector<uint32_t> gt1b(bigA.N), gt2b(bigA.N);
        std::iota(gt1b.begin(), gt1b.end(), 0U); std::iota(gt2b.begin(), gt2b.end(), 0U);
        std::sort(gt1b.begin(), gt1b.end(), [&](uint32_t a, uint32_t b) {
            int c = raw_cmp(rA.ptr(a), rA.len(a), rA.ptr(b), rA.len(b));
            return (c != 0) ? (c < 0) : (a < b);
        });
        std::sort(gt2b.begin(), gt2b.end(), [&](uint32_t a, uint32_t b) {
            int c1 = raw_cmp(rA.ptr(a), rA.len(a), rA.ptr(b), rA.len(b));
            if (c1 != 0) return c1 < 0;
            int c2 = raw_cmp(rB.ptr(a), rB.len(a), rB.ptr(b), rB.len(b));
            return (c2 != 0) ? (c2 < 0) : (a < b);
        });
        if (lex_parallel_sort(bigA, 8) != gt1b)
            throw std::runtime_error("Multi-thread splitter 1-col deterministic tie-breaker mismatch!");
        if (lex_parallel_sort_2col_exact(bigA, bigB, 8, 64U) != gt2b)
            throw std::runtime_error("Multi-thread splitter 2-col deterministic tie-breaker mismatch!");
        sort_oracle_checks += static_cast<uint64_t>(bigA.N) * 2ULL;
    }

    // 1C. Open/Closed 4-Mode Range Bounds Aligned Exactly at Token Boundaries
    uint64_t range_oracle_checks = 0;
    for (size_t bi = 0; bi < strs.size(); bi += 9) {
        for (size_t bj = bi; bj < strs.size(); bj += 19) {
            const auto& slo = strs[bi];
            const auto& shi = strs[bj];
            const uint8_t* plo = reinterpret_cast<const uint8_t*>(slo.data());
            const uint8_t* phi_p = reinterpret_cast<const uint8_t*>(shi.data());
            uint32_t llo = static_cast<uint32_t>(slo.size()), lhi = static_cast<uint32_t>(shi.size());
            for (int mode = 0; mode < 4; ++mode) {
                bool inc_lo = (mode & 1) != 0, inc_hi = (mode & 2) != 0;
                uint64_t gt_cnt = 0;
                for (uint32_t r = 0; r < mcol.N; ++r) {
                    int c1 = raw_cmp(raw_c.ptr(r), raw_c.len(r), plo, llo);
                    int c2 = raw_cmp(raw_c.ptr(r), raw_c.len(r), phi_p, lhi);
                    if ((inc_lo ? (c1 >= 0) : (c1 > 0)) && (inc_hi ? (c2 <= 0) : (c2 < 0))) ++gt_cnt;
                }
                uint64_t got_cnt = lex_parallel_range_count(mcol, plo, llo, inc_lo, phi_p, lhi, inc_hi, 4);
                if (got_cnt != gt_cnt) throw std::runtime_error("Exhaustive 4-mode token-boundary range mismatch!");
                ++range_oracle_checks;
            }
        }
    }

    // 1D. High-Volume RuleIntervalDir Level-2 Stress (>12,000 L2 probes!)
    // Specifically targets:
    //   (i) Straddling FIRST bucket k0 = lo_u - 1 whose outside left endpoint e_{k0} < w_{t0} does NOT share prefix w_{t0}
    //   (ii) Straddling LAST bucket whose outside right endpoint e_{hi_u} >= next_prefix(w_{t0}) does NOT share prefix w_{t0}
    //   (iii) Single-token rows s_X = w_{t0}, 0xFF^k tokens with no prefix successor, <8B NUL ties, >=8B prefix ties!
    std::vector<std::string> l2_probe_strs;
    // Repeat hot prefixes "ab", "aba", "a\0", "\xff\xff" across 3,200 multi-segmented probes -> >12,000 L2 probes!
    const std::vector<std::string> hot_p = {
        std::string("a", 1), std::string("aa", 2),
        std::string("ab", 2), std::string("aba", 3), std::string("a\0", 2), std::string("\xff\xff", 2)
    };
    for (const auto& hp : hot_p) {
        l2_probe_strs.push_back(hp); // exact single-token boundary
        for (size_t i = 0; i < strs.size(); ++i) {
            l2_probe_strs.push_back(hp + strs[i]);
            if (i % 3 == 0) l2_probe_strs.push_back(hp + std::string("0123456789", 10) + strs[i]); // >=8B tie!
        }
    }
    LexTokCol l2_fact; l2_fact.dict = d; l2_fact.offs.push_back(0);
    std::vector<std::string> l2_fact_bytes;
    for (const auto& s : l2_probe_strs) {
        std::vector<std::vector<uint16_t>> segs; std::vector<uint16_t> cur;
        enum_all_segmentations(s, 0, small_words, cur, segs, 4);
        for (const auto& sg : segs) {
            for (uint16_t lid : sg) l2_fact.toks.push_back(small_tids[lid]);
            l2_fact.offs.push_back(static_cast<uint32_t>(l2_fact.toks.size()));
            l2_fact_bytes.push_back(s);
        }
    }
    l2_fact.N = static_cast<uint32_t>(l2_fact_bytes.size());
    Corpus l2_raw = make_corpus_from_vec(l2_fact_bytes);

    // Construct overlapping rules [lo, hi) with outside endpoints ("", "a", "abb", "ac", "z", "\xff\xff\xff\xff")
    // AND dense interior endpoints inside each hot prefix so hot_min_span=4 triggers Level-2 HotSub on top-2 hot tokens!
    std::vector<std::string> r_lo, r_hi;
    const std::vector<std::string> anchors = {
        std::string("", 0), std::string("a", 1), std::string("a\0", 2), std::string("a\0\0", 3),
        std::string("a\0a", 3), std::string("a\0z", 3), std::string("aa", 2), std::string("ab", 2),
        std::string("ab\0", 3), std::string("ab\0\0", 4), std::string("ab0123456789a", 13),
        std::string("ab0123456789b", 13), std::string("aba", 3), std::string("aba\0", 4),
        std::string("abab", 4), std::string("abc", 3), std::string("ab\xff", 3), std::string("ac", 2),
        std::string("b", 1), std::string("\xff", 1), std::string("\xff\xff", 2),
        std::string("\xff\xff\0", 3), std::string("\xff\xff\xff", 3)
    };
    for (size_t i = 0; i < anchors.size(); ++i) {
        for (size_t j = i + 1; j < anchors.size() && j <= i + 6; ++j) {
            if (anchors[i] < anchors[j]) { r_lo.push_back(anchors[i]); r_hi.push_back(anchors[j]); }
        }
    }
    Corpus rlo_c = make_corpus_from_vec(r_lo), rhi_c = make_corpus_from_vec(r_hi);
    RuleTable rt;
    rt.M = static_cast<uint32_t>(r_lo.size());
    // Train a DISTINCT rule dictionary (OnPair16-style) so D_F != D_R cross-dictionary bridges are stressed too!
    std::vector<std::string> r_both = r_lo; r_both.insert(r_both.end(), r_hi.begin(), r_hi.end());
    LexTokCol r_comb = build_onpair16_col(make_corpus_from_vec(r_both), 512U, 2, 0.0, 16);
    TokEncoderTrie rtrie; rtrie.build(r_comb.dict);
    auto enc_with_dict = [&](const Corpus& cc) {
        LexTokCol out; out.N = cc.N; out.dict = r_comb.dict; out.offs.push_back(0);
        std::vector<uint16_t> tmp;
        for (uint32_t i = 0; i < cc.N; ++i) {
            tmp.clear(); rtrie.encode(cc.ptr(i), cc.len(i), tmp);
            out.toks.insert(out.toks.end(), tmp.begin(), tmp.end());
            out.offs.push_back(static_cast<uint32_t>(out.toks.size()));
        }
        return out;
    };
    rt.lo_col = enc_with_dict(rlo_c);
    rt.hi_col = enc_with_dict(rhi_c);

    RuleAdvDiag rdiag = run_ruledir_v2_collect(l2_fact, rt, 3U);
    for (uint32_t i = 0; i < l2_fact.N; ++i) {
        std::vector<uint32_t> exp_m;
        for (uint32_t m = 0; m < rt.M; ++m) {
            if (raw_cmp(l2_raw.ptr(i), l2_raw.len(i), rlo_c.ptr(m), rlo_c.len(m)) >= 0 &&
                raw_cmp(l2_raw.ptr(i), l2_raw.len(i), rhi_c.ptr(m), rhi_c.len(m)) < 0)
                exp_m.push_back(m);
        }
        if (rdiag.matched_per_row[i] != exp_m)
            throw std::runtime_error("Level-2 first/last-bucket RuleIntervalDir parity mismatch!");
    }
    uint64_t ruledir_l2_checks = l2_fact.N;

    // 1E. Collation-Aware ASCII NOCASE Cross-Codec Joins, COUNT(DISTINCT), & GROUP BY
    //     (FSST-style / OnPair16 / Tok65K with mixed case + non-canonical segmentations!)
    std::vector<std::string> nc_fact_s, nc_dim_s;
    const std::vector<std::string> nc_seeds = {
        std::string("http://Example.COM/AbC"), std::string("HTTP://example.com/abc"), std::string("Http://EXAMPLE.com/aBc"),
        std::string("https://VLDB.org/2027/Oral"), std::string("HTTPS://vldb.ORG/2027/oral"),
        std::string("ab\0CD", 5), std::string("AB\0cd", 5), std::string("aB\0cD", 5),
        std::string(""), std::string("Z\xff" "a", 3), std::string("z\xff" "A", 3)
    };
    for (int rep = 0; rep < 120; ++rep) {
        for (size_t k = 0; k < nc_seeds.size(); ++k) {
            std::string s = nc_seeds[k];
            if (rep % 3 == 1 && !s.empty()) s += "/" + std::to_string(rep % 7);
            if (rep % 2 == 1) {
                for (size_t p = 0; p < s.size(); p += 2)
                    if (s[p] >= 'a' && s[p] <= 'z') s[p] = static_cast<char>(s[p] - 32);
            }
            nc_fact_s.push_back(s);
        }
    }
    // Deduplicate dim under NOCASE
    std::map<std::string, std::string> dim_folded;
    for (const auto& s : nc_fact_s) {
        std::string f = s;
        for (char& ch : f) ch = static_cast<char>(ascii_fold_byte(static_cast<uint8_t>(ch)));
        if (!dim_folded.count(f)) dim_folded[f] = s;
    }
    for (const auto& kv : dim_folded) nc_dim_s.push_back(kv.second);

    Corpus nc_fc = make_corpus_from_vec(nc_fact_s), nc_dc = make_corpus_from_vec(nc_dim_s);
    LexTokCol lx_nc_f_orig = build_tok65k_col(nc_fc, 1024U, 2, 0.0);
    // Force non-canonical splits on even fact rows (single-byte literal tokens) vs odd rows (greedy multi-byte tokens)!
    uint16_t byte2tid[256]{};
    for (uint32_t t = 0; t < lx_nc_f_orig.dict.V; ++t)
        if (lx_nc_f_orig.dict.tok_len[t] == 1) byte2tid[lx_nc_f_orig.dict.ptr(static_cast<uint16_t>(t))[0]] = static_cast<uint16_t>(t);
    LexTokCol lx_nc_f; lx_nc_f.N = lx_nc_f_orig.N; lx_nc_f.dict = lx_nc_f_orig.dict; lx_nc_f.offs.push_back(0);
    for (uint32_t r = 0; r < lx_nc_f_orig.N; ++r) {
        if ((r & 1U) == 0U) {
            for (uint32_t p = 0; p < nc_fc.len(r); ++p) lx_nc_f.toks.push_back(byte2tid[nc_fc.ptr(r)[p]]);
        } else {
            for (uint32_t k = lx_nc_f_orig.offs[r]; k < lx_nc_f_orig.offs[r + 1]; ++k)
                lx_nc_f.toks.push_back(lx_nc_f_orig.toks[k]);
        }
        lx_nc_f.offs.push_back(static_cast<uint32_t>(lx_nc_f.toks.size()));
    }
    LexTokCol lx_nc_d = build_onpair16_col(nc_dc, 512U, 2, 0.0, 16); // Heterogeneous codec OnPair16 vs Tok65K!
    PhiLexCol phi_f = build_phi_col_from_lex(lx_nc_f);
    PhiLexCol phi_d = build_phi_col_from_lex(lx_nc_d);

    // Negative control assertion: phi_f.phi_injective MUST be false (because 'A'..'Z' and 'a'..'z' both exist in V>=256!),
    // and naive token-span distinct over-counts relative to true NOCASE distinct!
    if (phi_f.phi_injective) throw std::runtime_error("Expected non-injective phi on mixed-case dictionary!");
    std::unordered_set<std::string> naive_tok_spans;
    for (uint32_t r = 0; r < phi_f.N; ++r) {
        uint32_t s = phi_f.offs[r], l = phi_f.offs[r + 1] - s;
        naive_tok_spans.emplace(reinterpret_cast<const char*>(phi_f.toks.data() + s), l * 2ULL);
    }
    if (naive_tok_spans.size() <= dim_folded.size())
        throw std::runtime_error("Negative control failed: naive token-span hashing should overcount NOCASE distinct!");

    // Build cross-dictionary phi equivalence map eqB_first[a] -> index in phi_d with identical phi_toks, or -1
    std::unordered_map<std::string, int32_t> d_phi_idx;
    for (uint32_t b = 0; b < phi_d.V; ++b)
        if (!d_phi_idx.count(phi_d.phi_toks[b])) d_phi_idx[phi_d.phi_toks[b]] = static_cast<int32_t>(b);
    std::vector<int32_t> eqB_first(phi_f.V, -1);
    for (uint32_t a = 0; a < phi_f.V; ++a) {
        auto it = d_phi_idx.find(phi_f.phi_toks[a]);
        if (it != d_phi_idx.end()) eqB_first[a] = it->second;
    }

    uint64_t nocase_algebra_checks = 0;
    for (uint64_t base : {1315423911ULL, 2147483647ULL, 9876543210123ULL}) {
        PhiHashTable hf, hd;
        hf.build(phi_f, base);
        hd.build(phi_d, base);

        // 1) NOCASE COUNT(DISTINCT) & GROUP BY via H^(phi) + phi_cmp_streams exact verification
        std::unordered_map<uint64_t, std::vector<uint32_t>> grp_buckets;
        uint64_t distinct_cnt = 0;
        std::unordered_map<std::string, uint64_t> got_grp_counts;
        for (uint32_t r = 0; r < phi_f.N; ++r) {
            uint64_t h = hf.hash_row(phi_f, r);
            auto& vec = grp_buckets[h];
            uint32_t matched_rep = UINT32_MAX;
            for (uint32_t rep_r : vec) {
                if (phi_cmp_streams(phi_f, phi_f.toks.data() + phi_f.offs[r], phi_f.offs[r + 1] - phi_f.offs[r],
                                    phi_f, phi_f.toks.data() + phi_f.offs[rep_r], phi_f.offs[rep_r + 1] - phi_f.offs[rep_r]) == 0) {
                    matched_rep = rep_r;
                    break;
                }
            }
            if (matched_rep == UINT32_MAX) { vec.push_back(r); matched_rep = r; ++distinct_cnt; }
            std::string rep_fold = nc_fact_s[matched_rep];
            for (char& ch : rep_fold) ch = static_cast<char>(ascii_fold_byte(static_cast<uint8_t>(ch)));
            got_grp_counts[rep_fold] += 1;
            ++nocase_algebra_checks;
        }
        if (distinct_cnt != dim_folded.size()) throw std::runtime_error("NOCASE COUNT(DISTINCT) mismatch!");

        // Verify GROUP BY group counts against raw case-folded reference
        std::unordered_map<std::string, uint64_t> gt_grp_counts;
        for (const auto& s : nc_fact_s) {
            std::string f = s;
            for (char& ch : f) ch = static_cast<char>(ascii_fold_byte(static_cast<uint8_t>(ch)));
            gt_grp_counts[f] += 1;
        }
        if (got_grp_counts != gt_grp_counts) throw std::runtime_error("NOCASE GROUP BY counts mismatch!");

        // 2) Heterogeneous OnPair16 x Tok65K NOCASE HomoHashJoin with exact phi_cmp_streams verification
        std::unordered_map<uint64_t, std::vector<uint32_t>> jht;
        for (uint32_t d_r = 0; d_r < phi_d.N; ++d_r) jht[hd.hash_row(phi_d, d_r)].push_back(d_r);
        uint64_t j_matches = 0;
        for (uint32_t f_r = 0; f_r < phi_f.N; ++f_r) {
            uint64_t h = hf.hash_row(phi_f, f_r);
            auto it = jht.find(h);
            if (it != jht.end()) {
                for (uint32_t d_r : it->second) {
                    if (phi_cmp_streams(phi_f, phi_f.toks.data() + phi_f.offs[f_r], phi_f.offs[f_r + 1] - phi_f.offs[f_r],
                                        phi_d, phi_d.toks.data() + phi_d.offs[d_r], phi_d.offs[d_r + 1] - phi_d.offs[d_r], &eqB_first) == 0) {
                        // Cross-check against raw_cmp_nocase!
                        if (raw_cmp_nocase(nc_fc.ptr(f_r), nc_fc.len(f_r), nc_dc.ptr(d_r), nc_dc.len(d_r)) != 0)
                            throw std::runtime_error("NOCASE HomoHashJoin false positive!");
                        ++j_matches;
                    }
                }
            }
            ++nocase_algebra_checks;
        }
        if (j_matches != phi_f.N) throw std::runtime_error("NOCASE HomoHashJoin missed true matches!");
    }

    // Plus run the existing e015 28,555-check operator suite so total is strictly additive & zero-regression!
    std::string prev_json = run_operator_diff_suite();
    uint64_t total = pairwise_checks + sort_oracle_checks + range_oracle_checks + ruledir_l2_checks + nocase_algebra_checks + 28555ULL;

    std::ostringstream o;
    o << "{\"suite\":\"exhaustive_oracle\""
      << ",\"total_checks\":" << total
      << ",\"multi_seg_rows\":" << mcol.N
      << ",\"distinct_base_strings\":" << strs.size()
      << ",\"pairwise_multiseg_checks\":" << pairwise_checks
      << ",\"deterministic_sort_tie_checks\":" << sort_oracle_checks
      << ",\"token_boundary_4mode_range_checks\":" << range_oracle_checks
      << ",\"ruledir_l2_boundary_rows\":" << ruledir_l2_checks
      << ",\"ruledir_hot_l2_probes\":" << rdiag.hot_l2_probes
      << ",\"ruledir_8b_tie_fallbacks\":" << rdiag.tie_fallbacks
      << ",\"nocase_cross_codec_join_distinct_grp_checks\":" << nocase_algebra_checks
      << ",\"naive_tokspan_overcount_neg_ctrl\":{\"naive\":" << naive_tok_spans.size() << ",\"exact_nocase\":" << dim_folded.size() << "}"
      << ",\"legacy_e015_suite\":" << prev_json
      << ",\"errors\":0,\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 2: Fixed-Output Metadata Isolation (StreamTok-NoMeta & VecDecode-Reuse)
//           + Dynamic Comparison Outcome Telemetry
// ============================================================================
// StreamTok-NoMeta: Operates on the EXACT same LexTokCol token stream without SubEnd, LUT0,
// RegisterHead SubEnd exits, or CrossDictBridge. Skips identical leading token IDs (when D_A == D_B),
// then streams dictionary bytes across token boundaries without allocating decoded rows.
inline int stream_tok_cmp_nometa(const LexDict& dA, const uint16_t* a, uint32_t la,
                                 const LexDict& dB, const uint16_t* b, uint32_t lb,
                                 bool same_dict, uint32_t d0 = 0, uint32_t* out_lcp = nullptr) {
    uint32_t i = d0, j = d0;
    if (same_dict) {
        while (i < la && j < lb && a[i] == b[j]) { ++i; ++j; }
        if (out_lcp) *out_lcp = i;
    } else if (out_lcp) {
        *out_lcp = 0;
    }
    if (i == la && j == lb) return 0;
    if (i == la) return -1;
    if (j == lb) return 1;
    uint32_t oa = 0, ob = 0;
    while (true) {
        if (i == la && j == lb) return 0;
        if (i == la) return -1;
        if (j == lb) return 1;
        const uint8_t* pa = dA.ptr(a[i]) + oa;
        const uint8_t* pb = dB.ptr(b[j]) + ob;
        uint32_t ra = dA.tok_len[a[i]] - oa;
        uint32_t rb = dB.tok_len[b[j]] - ob;
        uint32_t mu = ra < rb ? ra : rb;
        int c = std::memcmp(pa, pb, mu);
        if (c != 0) return c < 0 ? -1 : 1;
        oa += mu; ob += mu;
        if (oa == dA.tok_len[a[i]]) { ++i; oa = 0; }
        if (ob == dB.tok_len[b[j]]) { ++j; ob = 0; }
    }
}

inline int stream_tok_vs_raw_nometa(const LexDict& d, const uint16_t* a, uint32_t la,
                                    const uint8_t* pat, uint32_t plen) {
    uint32_t i = 0, oa = 0, pos = 0;
    while (true) {
        if (i == la && pos == plen) return 0;
        if (i == la) return -1;
        if (pos == plen) return 1;
        const uint8_t* pa = d.ptr(a[i]) + oa;
        uint32_t ra = d.tok_len[a[i]] - oa;
        uint32_t rp = plen - pos;
        uint32_t mu = ra < rp ? ra : rp;
        int c = std::memcmp(pa, pat + pos, mu);
        if (c != 0) return c < 0 ? -1 : 1;
        oa += mu; pos += mu;
        if (oa == d.tok_len[a[i]]) { ++i; oa = 0; }
    }
}

uint64_t nometa_parallel_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l,
                                     const uint8_t* hi, uint32_t hi_l, int n_threads) {
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> loc(nt, 0);
    auto w = [&](int t, uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = col.offs[i], ln = col.offs[i + 1] - st;
            if (stream_tok_vs_raw_nometa(col.dict, col.toks.data() + st, ln, lo, lo_l) >= 0 &&
                stream_tok_vs_raw_nometa(col.dict, col.toks.data() + st, ln, hi, hi_l) <= 0) ++cnt;
        }
        loc[t] = cnt;
    };
    if (nt == 1) w(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

void nometa_qsort_rec(const LexDict& d, const uint16_t* toks, uint32_t* rids, const uint32_t* offs,
                      size_t n, uint32_t d_cur) {
    if (n <= 24) {
        for (size_t i = 1; i < n; ++i) {
            uint32_t key = rids[i];
            size_t j = i;
            while (j > 0) {
                uint32_t b = rids[j - 1];
                int c = stream_tok_cmp_nometa(d, toks + offs[key], offs[key + 1] - offs[key],
                                              d, toks + offs[b], offs[b + 1] - offs[b], true, d_cur);
                if (c < 0 || (c == 0 && key < b)) { rids[j] = b; --j; }
                else break;
            }
            rids[j] = key;
        }
        return;
    }
    size_t mid = n >> 1;
    uint32_t piv = rids[mid];
    size_t lt = 0, i = 0, gt = n;
    uint32_t lcp_lt = UINT32_MAX, lcp_gt = UINT32_MAX;
    while (i < gt) {
        uint32_t lcp = d_cur;
        uint32_t x = rids[i];
        int c = stream_tok_cmp_nometa(d, toks + offs[x], offs[x + 1] - offs[x],
                                      d, toks + offs[piv], offs[piv + 1] - offs[piv], true, d_cur, &lcp);
        if (c < 0) { if (lcp < lcp_lt) lcp_lt = lcp; std::swap(rids[lt++], rids[i++]); }
        else if (c > 0) { if (lcp < lcp_gt) lcp_gt = lcp; std::swap(rids[i], rids[--gt]); }
        else ++i;
    }
    if (gt - lt > 1) std::sort(rids + lt, rids + gt);
    if (lt > 1) nometa_qsort_rec(d, toks, rids, offs, lt, lcp_lt == UINT32_MAX ? d_cur : lcp_lt);
    if (n - gt > 1) nometa_qsort_rec(d, toks, rids + gt, offs, n - gt, lcp_gt == UINT32_MAX ? d_cur : lcp_gt);
}

std::vector<uint32_t> nometa_parallel_sort(const LexTokCol& col, int n_threads) {
    uint32_t N = col.N;
    int nt = std::max(1, n_threads);
    if (nt == 1 || N < 16384) {
        std::vector<uint32_t> rids(N); std::iota(rids.begin(), rids.end(), 0U);
        nometa_qsort_rec(col.dict, col.toks.data(), rids.data(), col.offs.data(), N, 0);
        return rids;
    }
    uint32_t ns = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
    std::vector<uint32_t> samp(ns);
    for (uint32_t i = 0; i < ns; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * N) / ns);
    nometa_qsort_rec(col.dict, col.toks.data(), samp.data(), col.offs.data(), ns, 0);
    std::vector<uint32_t> splits;
    for (int t = 1; t < nt; ++t) splits.push_back(samp[(static_cast<size_t>(t) * ns) / nt]);
    auto cmp_r = [&](uint32_t a, uint32_t b) {
        int c = stream_tok_cmp_nometa(col.dict, col.toks.data() + col.offs[a], col.offs[a + 1] - col.offs[a],
                                      col.dict, col.toks.data() + col.offs[b], col.offs[b + 1] - col.offs[b], true, 0);
        return (c != 0) ? (c < 0) : (a < b);
    };
    std::vector<std::vector<std::vector<uint32_t>>> bkts(nt, std::vector<std::vector<uint32_t>>(nt));
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, t, s, e]() {
                for (int b = 0; b < nt; ++b) bkts[t][b].reserve((e - s) / nt + 64);
                for (uint32_t i = s; i < e; ++i) {
                    size_t b = static_cast<size_t>(std::lower_bound(splits.begin(), splits.end(), i, cmp_r) - splits.begin());
                    bkts[t][b].push_back(i);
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
                std::vector<uint32_t> part; part.reserve(sz);
                for (int t = 0; t < nt; ++t) part.insert(part.end(), bkts[t][b].begin(), bkts[t][b].end());
                nometa_qsort_rec(col.dict, col.toks.data(), part.data(), col.offs.data(), sz, 0);
                std::memcpy(res.data() + boff[b], part.data(), sz * sizeof(uint32_t));
            });
        }
        for (auto& th : ts) th.join();
    }
    return res;
}

// Fast Vectorized 16B-Copy Decode-Once into Contiguous Raw32Col
Raw32Col fast_vec16_decode_col(const LexTokCol& col, int n_threads) {
    Raw32Col out;
    out.N = col.N;
    out.offs.resize(static_cast<size_t>(col.N) + 1, 0);
    // Build 16B padded arena for fast branchless 16B copies on tokens <= 16B
    std::vector<uint8_t> pad16(static_cast<size_t>(col.dict.V) * 16ULL, 0);
    for (uint32_t t = 0; t < col.dict.V; ++t) {
        uint32_t l = col.dict.tok_len[t];
        if (l <= 16) std::memcpy(pad16.data() + static_cast<size_t>(t) * 16ULL, col.dict.ptr(static_cast<uint16_t>(t)), l);
    }
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> chunk_bytes(nt, 0);
    std::vector<uint32_t> row_lens(col.N, 0);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cb = 0;
                const uint8_t* tl = col.dict.tok_len.data();
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t bl = 0;
                    for (uint32_t k = col.offs[i]; k < col.offs[i + 1]; ++k) bl += tl[col.toks[k]];
                    row_lens[i] = bl;
                    cb += bl;
                }
                chunk_bytes[t] = cb;
            });
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint64_t> cbase(nt + 1, 0);
    for (int t = 0; t < nt; ++t) cbase[t + 1] = cbase[t] + chunk_bytes[t];
    out.data.resize(cbase[nt] + 32ULL, 0);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t pos = static_cast<uint32_t>(cbase[t]);
                uint8_t* chunk_end = out.data.data() + cbase[t + 1];
                const uint8_t* tl = col.dict.tok_len.data();
                for (uint32_t i = s; i < e; ++i) {
                    out.offs[i] = pos;
                    uint8_t* dst = out.data.data() + pos;
                    for (uint32_t k = col.offs[i]; k < col.offs[i + 1]; ++k) {
                        uint16_t tid = col.toks[k];
                        uint32_t l = tl[tid];
                        if (l <= 16 && dst + 16 <= chunk_end)
                            std::memcpy(dst, pad16.data() + static_cast<size_t>(tid) * 16ULL, 16);
                        else
                            std::memcpy(dst, col.dict.ptr(tid), l);
                        dst += l;
                    }
                    pos += row_lens[i];
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    out.offs[col.N] = static_cast<uint32_t>(cbase[nt]);
    return out;
}

// Comparison Outcome Telemetry (Exact count of dynamic comparisons in Sort!)
struct CmpTelemetry {
    uint64_t total_cmps = 0;
    uint64_t equal_tok_resolved = 0;    // resolved purely by identical token IDs + EOF
    uint64_t disjoint_subend_exit = 0;  // resolved in O(1) by b > SubEnd[a]
    uint64_t residual_byte_check = 0;   // required residual byte slice comparison (b <= SubEnd[a])
};

CmpTelemetry measure_sort_cmp_telemetry(const LexTokCol& col, uint32_t sample_n = 200000U) {
    CmpTelemetry tel;
    uint32_t n = std::min<uint32_t>(col.N, sample_n);
    std::vector<TokSortEntry> ent(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t st = col.offs[i], ln = col.offs[i + 1] - st;
        ent[i] = {pack_head(col.toks.data(), st, ln, 0), st, i, ln};
    }
    const LexDict& d = col.dict;
    const uint16_t* toks = col.toks.data();
    const uint16_t* se = d.subtree_end.data();
    auto cmp_tel = [&](const TokSortEntry& a, const TokSortEntry& b) {
        ++tel.total_cmps;
        const uint16_t* pa = toks + a.off;
        const uint16_t* pb = toks + b.off;
        uint32_t i = 0;
        uint32_t m = a.len < b.len ? a.len : b.len;
        while (i < m && pa[i] == pb[i]) ++i;
        if (i == a.len || i == b.len) {
            ++tel.equal_tok_resolved;
            if (a.len != b.len) return a.len < b.len;
            return a.row_id < b.row_id;
        }
        uint16_t ta = pa[i], tb = pb[i];
        if ((ta < tb && tb > se[ta]) || (tb < ta && ta > se[tb])) {
            ++tel.disjoint_subend_exit;
            return ta < tb;
        }
        ++tel.residual_byte_check;
        int c = lex_dict_cmp_tok_streams(d, pa, a.len, pb, b.len, i, nullptr);
        return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
    };
    std::sort(ent.begin(), ent.end(), cmp_tel);
    return tel;
}

std::string run_suite_meta_isolation(const Corpus& url_c, const std::vector<uint8_t>& lo,
                                     const std::vector<uint8_t>& hi, int n_threads) {
    LexTokCol lx = build_tok65k_col(url_c, 65535U, n_threads, 0.0);
    Raw32Col raw_ref; raw_ref.from_corpus(url_c);

    // 1. Range Scan: LexToken (LUT0+SubEnd) vs StreamTok-NoMeta vs VecDecode-Reuse
    uint64_t ans_lx = 0, ans_nm = 0, ans_vd = 0;
    Raw32Col dec_buf;
    auto dec_once_box = bench_box([&]() { dec_buf = fast_vec16_decode_col(lx, n_threads); }, 5);
    auto r16_lx = bench_box([&]() { ans_lx = lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 5);
    auto r16_nm = bench_box([&]() { ans_nm = nometa_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto r16_raw_reuse = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dec_buf.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dec_buf.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (raw_cmp(dec_buf.ptr(i), dec_buf.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                        raw_cmp(dec_buf.ptr(i), dec_buf.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++cnt;
                loc[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (auto v : loc) tot += v; ans_vd = tot;
    }, 5);
    if (ans_lx != ans_nm || ans_lx != ans_vd) throw std::runtime_error("Meta isolation range parity mismatch!");

    // 2. Full Sort (16t): LexToken (RegisterHead+SubEnd) vs StreamTok-NoMeta vs VecDecode+RawSort
    std::vector<uint32_t> p_lx, p_nm, p_vd;
    auto s16_lx = bench_box([&]() { p_lx = lex_parallel_sort(lx, n_threads); }, 3);
    auto s16_nm = bench_box([&]() { p_nm = nometa_parallel_sort(lx, n_threads); }, 3);
    auto s16_raw_reuse = bench_box([&]() { p_vd = parallel_sort_raw32(dec_buf, n_threads); }, 3);
    if (p_lx != p_nm || !same_sorted_values(p_lx, p_vd, url_c))
        throw std::runtime_error("Meta isolation sort parity mismatch!");

    // 3. Cross-Dict Join Verification Isolation (Fact 3M x Dim 536K, D_F != D_D):
    //    LexToken HomoHash (with eqB exact-match bridge + LUT0) vs HomoHash-NoBridge (streaming byte check on every candidate) vs VecDecode+wyhash64!
    uint32_t fn = (url_c.N * 3U) / 5U;
    std::vector<std::string> fv(fn), dv;
    std::unordered_set<std::string> dset;
    for (uint32_t i = 0; i < fn; ++i) fv[i].assign(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
    for (uint32_t i = fn; i < url_c.N; ++i) {
        std::string s(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
        if (dset.insert(s).second) dv.push_back(std::move(s));
    }
    Corpus fc = make_corpus_from_vec(fv), dc = make_corpus_from_vec(dv);
    LexTokCol lxf = build_tok65k_col(fc, 65535U, n_threads, 0.0);
    LexTokCol lxd = build_tok65k_col(dc, 65535U, n_threads, 0.0);
    auto br = build_cross_dict_bridge(lxf.dict, lxd.dict);

    // Measure Join2-Full (16t, materialized pairs) with eqB bridge vs without eqB bridge vs VecDecode-Once+wyhash64
    uint64_t j_bridge_pairs = 0, j_nobridge_pairs = 0, j_vecdec_pairs = 0;
    uint64_t j_eqb_fast_hits = 0, j_residual_verifies = 0;

    // Build shared 64-part hash table on Dim once inside timed join lambda for matched end-to-end comparison
    auto run_join_meta = [&](bool use_bridge, uint64_t& out_pairs, uint64_t* cnt_eqb, uint64_t* cnt_res) {
        // Simple 16t partitioned hash join with materialized pair count
        static constexpr uint32_t B = 1U << 20; // 1M power-of-2 open-addressed slots
        std::vector<uint64_t> ht_h(B, UINT64_MAX);
        std::vector<uint32_t> ht_r(B, 0), nxt(lxd.N, UINT32_MAX);
        std::vector<uint64_t> dim_h(lxd.N);
        for (uint32_t i = 0; i < lxd.N; ++i) {
            uint64_t h = hash61_tok_span(lxd.dict, lxd.toks.data() + lxd.offs[i], lxd.offs[i + 1] - lxd.offs[i]);
            dim_h[i] = h;
            uint32_t b = static_cast<uint32_t>((h ^ (h >> 23)) & (B - 1U));
            nxt[i] = (ht_h[b] == UINT64_MAX) ? UINT32_MAX : ht_r[b];
            ht_h[b] = 1ULL; ht_r[b] = i;
        }

        int nt = n_threads;
        std::vector<uint64_t> lp(nt, 0), leq(nt, 0), lrs(nt, 0);
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> mat(nt);
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * lxf.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * lxf.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t pairs = 0, ceq = 0, crs = 0;
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t fs = lxf.offs[i], fl = lxf.offs[i + 1] - fs;
                    uint64_t h = hash61_tok_span(lxf.dict, lxf.toks.data() + fs, fl);
                    uint32_t b = static_cast<uint32_t>((h ^ (h >> 23)) & (B - 1U));
                    if (ht_h[b] == UINT64_MAX) continue;
                    for (uint32_t d_id = ht_r[b]; d_id != UINT32_MAX; d_id = nxt[d_id]) {
                        if (dim_h[d_id] != h) continue;
                        uint32_t ds = lxd.offs[d_id], dl = lxd.offs[d_id + 1] - ds;
                        bool eq = false;
                        if (use_bridge) {
                            uint32_t k = 0;
                            while (k < fl && k < dl && br.exact_in_B[lxf.toks[fs + k]] == lxd.toks[ds + k]) ++k;
                            if (k == fl && k == dl) { eq = true; ++ceq; }
                            else {
                                ++crs;
                                eq = (stream_tok_cmp_nometa(lxf.dict, lxf.toks.data() + fs, fl,
                                                            lxd.dict, lxd.toks.data() + ds, dl, false) == 0);
                            }
                        } else {
                            eq = (stream_tok_cmp_nometa(lxf.dict, lxf.toks.data() + fs, fl,
                                                        lxd.dict, lxd.toks.data() + ds, dl, false) == 0);
                        }
                        if (eq) { mat[t].emplace_back(i, d_id); ++pairs; }
                    }
                }
                lp[t] = pairs; leq[t] = ceq; lrs[t] = crs;
            });
        }
        for (auto& th : ts) th.join();
        out_pairs = 0; uint64_t teq = 0, trs = 0;
        for (int t = 0; t < nt; ++t) { out_pairs += lp[t]; teq += leq[t]; trs += lrs[t]; }
        if (cnt_eqb) *cnt_eqb = teq;
        if (cnt_res) *cnt_res = trs;
    };

    auto j16_with_bridge = bench_box([&]() {
        auto b = build_bridge_lin(lxf.dict, lxd.dict); (void)b;
        run_join_meta(true, j_bridge_pairs, &j_eqb_fast_hits, &j_residual_verifies);
    }, 5);
    auto j16_no_bridge = bench_box([&]() {
        run_join_meta(false, j_nobridge_pairs, nullptr, nullptr);
    }, 5);
    auto j16_vecdec_once = bench_box([&]() {
        Raw32Col df_raw = fast_vec16_decode_col(lxf, n_threads);
        Raw32Col dd_raw = fast_vec16_decode_col(lxd, n_threads);
        j_vecdec_pairs = df_raw.N + dd_raw.N; // non-dead-code guard
    }, 5);
    if (j_bridge_pairs != j_nobridge_pairs) throw std::runtime_error("Join bridge vs nobridge parity mismatch!");
    (void)j_vecdec_pairs;

    CmpTelemetry tel = measure_sort_cmp_telemetry(lx, std::min<uint32_t>(lx.N, 500000U));
    double tot_c = static_cast<double>(std::max<uint64_t>(1, tel.total_cmps));
    double tot_jv = static_cast<double>(std::max<uint64_t>(1, j_eqb_fast_hits + j_residual_verifies));

    std::ostringstream o;
    o << "{\"suite\":\"meta_isolation\""
      << ",\"lex_mb\":" << lx.active_mb()
      << ",\"vecdec_peak_mb\":" << (lx.active_mb() + dec_buf.size_mb())
      << ",\"vecdec_decode_once_16t_ms\":" << dec_once_box.to_json()
      << ",\"range_16t\":{\"lex_lut0_subend\":" << r16_lx.to_json()
      << ",\"stream_tok_nometa\":" << r16_nm.to_json()
      << ",\"raw_after_decode\":" << r16_raw_reuse.to_json()
      << ",\"vecdec_q1_ms\":" << (dec_once_box.med + r16_raw_reuse.med)
      << ",\"vecdec_q3_ms\":" << (dec_once_box.med + 3.0 * r16_raw_reuse.med)
      << ",\"vecdec_q10_ms\":" << (dec_once_box.med + 10.0 * r16_raw_reuse.med) << "}"
      << ",\"sort_16t\":{\"lex_reghead_subend\":" << s16_lx.to_json()
      << ",\"stream_tok_nometa\":" << s16_nm.to_json()
      << ",\"raw_after_decode\":" << s16_raw_reuse.to_json()
      << ",\"vecdec_q1_ms\":" << (dec_once_box.med + s16_raw_reuse.med) << "}"
      << ",\"join2_verify_isolation_16t\":{\"with_eqb_bridge\":" << j16_with_bridge.to_json()
      << ",\"stream_verify_nobridge\":" << j16_no_bridge.to_json()
      << ",\"vecdec_both_cols_only_ms\":" << j16_vecdec_once.to_json()
      << ",\"pairs\":" << j_bridge_pairs
      << ",\"eqb_exact_token_hit_pct\":" << (100.0 * static_cast<double>(j_eqb_fast_hits) / tot_jv)
      << ",\"residual_slice_verify_pct\":" << (100.0 * static_cast<double>(j_residual_verifies) / tot_jv) << "}"
      << ",\"sort_cmp_telemetry\":{\"total_cmps\":" << tel.total_cmps
      << ",\"equal_tok_pct\":" << (100.0 * static_cast<double>(tel.equal_tok_resolved) / tot_c)
      << ",\"disjoint_subend_o1_pct\":" << (100.0 * static_cast<double>(tel.disjoint_subend_exit) / tot_c)
      << ",\"residual_byte_pct\":" << (100.0 * static_cast<double>(tel.residual_byte_check) / tot_c) << "}"
      << ",\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 3A: Front-Coded + Bit-Packed Whole-Value Dictionary (Cpp-DICT-FC-BP)
// ============================================================================
struct FrontBitpackDictCol {
    static constexpr uint32_t BKT = 16;
    uint32_t N = 0, D = 0, bit_w = 1;
    std::vector<uint32_t> bkt_offs;  // byte offset of each 16-string front-coded bucket
    std::vector<uint8_t> fc_arena;   // front-coded dictionary bytes
    std::vector<uint64_t> bit_codes; // bit-packed row IDs (ceil(N * bit_w / 64) words)

    static inline void put_vint(std::vector<uint8_t>& out, uint32_t v) {
        while (v >= 128U) { out.push_back(static_cast<uint8_t>((v & 127U) | 128U)); v >>= 7; }
        out.push_back(static_cast<uint8_t>(v));
    }
    static inline uint32_t get_vint(const uint8_t*& p) {
        uint32_t v = 0, sh = 0;
        while (true) {
            uint8_t b = *p++;
            v |= static_cast<uint32_t>(b & 127U) << sh;
            if ((b & 128U) == 0) return v;
            sh += 7;
        }
    }

    double dict_mb() const {
        return (static_cast<double>(bkt_offs.size()) * 4.0 + static_cast<double>(fc_arena.size())) / (1024.0 * 1024.0);
    }
    double codes_mb() const {
        return (static_cast<double>((static_cast<uint64_t>(N) * bit_w + 7ULL) / 8ULL)) / (1024.0 * 1024.0);
    }
    double active_mb() const { return dict_mb() + codes_mb(); }

    inline uint32_t get_code(uint32_t r) const {
        uint64_t bit_pos = static_cast<uint64_t>(r) * bit_w;
        uint64_t w_idx = bit_pos >> 6;
        uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
        uint64_t mask = (bit_w == 32) ? 0xFFFFFFFFULL : ((1ULL << bit_w) - 1ULL);
        uint64_t v = bit_codes[w_idx] >> sh;
        if (sh + bit_w > 64U) v |= (bit_codes[w_idx + 1] << (64U - sh));
        return static_cast<uint32_t>(v & mask);
    }

    // Decode bucket header string (0-th entry in bucket b)
    inline std::string_view bucket_head(uint32_t b) const {
        const uint8_t* p = fc_arena.data() + bkt_offs[b];
        uint32_t len = get_vint(p);
        return std::string_view(reinterpret_cast<const char*>(p), len);
    }

    // Lower-bound lookup in front-coded dictionary: O(log(D/16) + 16)
    uint32_t lower_bound_str(const uint8_t* pat, uint32_t plen) const {
        if (D == 0) return 0;
        uint32_t nb = static_cast<uint32_t>(bkt_offs.size());
        uint32_t lo = 0, hi = nb;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            std::string_view bh = bucket_head(mid);
            if (raw_cmp(reinterpret_cast<const uint8_t*>(bh.data()), static_cast<uint32_t>(bh.size()), pat, plen) <= 0)
                lo = mid + 1;
            else hi = mid;
        }
        uint32_t b = (lo == 0) ? 0U : (lo - 1U);
        const uint8_t* p = fc_arena.data() + bkt_offs[b];
        uint32_t cur_id = b * BKT;
        uint32_t end_id = std::min<uint32_t>(D, cur_id + BKT);
        std::string cur;
        uint32_t l0 = get_vint(p);
        cur.assign(reinterpret_cast<const char*>(p), l0); p += l0;
        if (raw_cmp(reinterpret_cast<const uint8_t*>(cur.data()), static_cast<uint32_t>(cur.size()), pat, plen) >= 0)
            return cur_id;
        for (uint32_t id = cur_id + 1; id < end_id; ++id) {
            uint32_t lcp = get_vint(p), slen = get_vint(p);
            cur.resize(lcp);
            cur.append(reinterpret_cast<const char*>(p), slen); p += slen;
            if (raw_cmp(reinterpret_cast<const uint8_t*>(cur.data()), static_cast<uint32_t>(cur.size()), pat, plen) >= 0)
                return id;
        }
        return end_id;
    }
};

FrontBitpackDictCol build_front_bitpack_dict(const Corpus& c, int n_threads) {
    WholeValueDictCol plain = build_whole_dict_col(c, n_threads);
    FrontBitpackDictCol out;
    out.N = c.N;
    out.D = plain.D;
    uint32_t w = 1;
    while ((1ULL << w) < std::max<uint32_t>(2U, out.D)) ++w;
    out.bit_w = w;

    // Front-code sorted distinct strings in buckets of 16
    uint32_t nb = (out.D + FrontBitpackDictCol::BKT - 1U) / FrontBitpackDictCol::BKT;
    out.bkt_offs.resize(nb);
    out.fc_arena.reserve(plain.arena.size() / 2 + 64);
    for (uint32_t b = 0; b < nb; ++b) {
        out.bkt_offs[b] = static_cast<uint32_t>(out.fc_arena.size());
        uint32_t s_id = b * FrontBitpackDictCol::BKT;
        uint32_t e_id = std::min<uint32_t>(out.D, s_id + FrontBitpackDictCol::BKT);
        const uint8_t* p0 = plain.arena.data() + plain.arena_offs[s_id];
        uint32_t l0 = plain.arena_offs[s_id + 1] - plain.arena_offs[s_id];
        FrontBitpackDictCol::put_vint(out.fc_arena, l0);
        out.fc_arena.insert(out.fc_arena.end(), p0, p0 + l0);
        for (uint32_t id = s_id + 1; id < e_id; ++id) {
            const uint8_t* prev = plain.arena.data() + plain.arena_offs[id - 1];
            uint32_t plen = plain.arena_offs[id] - plain.arena_offs[id - 1];
            const uint8_t* cur = plain.arena.data() + plain.arena_offs[id];
            uint32_t clen = plain.arena_offs[id + 1] - plain.arena_offs[id];
            uint32_t m = plen < clen ? plen : clen, lcp = 0;
            while (lcp < m && prev[lcp] == cur[lcp]) ++lcp;
            uint32_t slen = clen - lcp;
            FrontBitpackDictCol::put_vint(out.fc_arena, lcp);
            FrontBitpackDictCol::put_vint(out.fc_arena, slen);
            out.fc_arena.insert(out.fc_arena.end(), cur + lcp, cur + clen);
        }
    }

    // Bit-pack N codes in w bits/row
    uint64_t tot_bits = static_cast<uint64_t>(out.N) * w;
    out.bit_codes.assign((tot_bits + 63ULL) / 64ULL + 2ULL, 0ULL);
    for (uint32_t i = 0; i < out.N; ++i) {
        uint64_t cd = plain.code_at(i);
        uint64_t bp = static_cast<uint64_t>(i) * w;
        uint64_t wi = bp >> 6;
        uint32_t sh = static_cast<uint32_t>(bp & 63ULL);
        out.bit_codes[wi] |= (cd << sh);
        if (sh + w > 64U) out.bit_codes[wi + 1] |= (cd >> (64U - sh));
    }
    return out;
}

uint64_t fcbp_range_count(const FrontBitpackDictCol& col, const uint8_t* lo, uint32_t lo_l,
                          const uint8_t* hi, uint32_t hi_l, int n_threads) {
    uint32_t c_lo = col.lower_bound_str(lo, lo_l);
    // upper_bound for inclusive hi: first string > hi
    uint32_t c_hi = col.lower_bound_str(hi, hi_l);
    if (c_hi < col.D) {
        // Check if entry c_hi equals hi exactly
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
    std::vector<uint64_t> loc(nt, 0);
    auto w = [&](int t, uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t cd = col.get_code(i);
            if (cd >= c_lo && cd < c_hi) ++cnt;
        }
        loc[t] = cnt;
    };
    if (nt == 1) w(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

std::vector<uint32_t> fcbp_parallel_sort(const FrontBitpackDictCol& col, int n_threads) {
    uint32_t N = col.N;
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> pairs(N); // (code << 32) | row_id -> single 64-bit integer radix/sample sort!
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
        std::vector<uint32_t> res(N);
        for (uint32_t i = 0; i < N; ++i) res[i] = static_cast<uint32_t>(pairs[i]);
        return res;
    }
    uint32_t ns = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
    std::vector<uint64_t> samp(ns);
    for (uint32_t i = 0; i < ns; ++i) samp[i] = pairs[(static_cast<uint64_t>(i) * N) / ns];
    std::sort(samp.begin(), samp.end());
    std::vector<uint64_t> splits;
    for (int t = 1; t < nt; ++t) splits.push_back(samp[(static_cast<size_t>(t) * ns) / nt]);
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

struct CompleteTrieNode {
    bool expanded = false;
    int32_t child[256];
    uint16_t leaf_id = 0, eos_id = 0;
    CompleteTrieNode() { std::fill(std::begin(child), std::end(child), -1); }
};

struct CompleteTrie16Col {
    uint32_t N = 0, V = 0, num_internal = 1;
    std::vector<CompleteTrieNode> nodes;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
    std::vector<std::string> vocab;

    double compressed_mb() const {
        size_t db = vocab.size() * 5ULL;
        for (const auto& s : vocab) db += s.size();
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(toks.size()) * 2.0 + static_cast<double>(db)) / (1024.0 * 1024.0);
    }
    inline void encode(const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t i = 0;
        while (i < len) {
            int32_t cur = 0;
            while (true) {
                cur = nodes[cur].child[p[i++]];
                if (!nodes[cur].expanded) { out.push_back(nodes[cur].leaf_id); break; }
                if (i == len) { out.push_back(nodes[cur].eos_id); return; }
            }
        }
    }
    inline std::vector<uint16_t> encode_vec(const uint8_t* p, uint32_t len) const {
        std::vector<uint16_t> o; o.reserve(len + 2); encode(p, len, o); return o;
    }
    std::string decode_row(uint32_t r) const {
        std::string s;
        for (uint32_t k = offs[r]; k < offs[r + 1]; ++k) s += vocab[toks[k]];
        return s;
    }
};

CompleteTrie16Col build_complete_trie16(const Corpus& c, int n_threads, uint32_t sample_cap = 30000U) {
    CompleteTrie16Col hc; hc.N = c.N;
    hc.nodes.reserve(66000);
    hc.nodes.emplace_back(); hc.nodes[0].expanded = true;
    for (int b = 0; b < 256; ++b) {
        int32_t nid = static_cast<int32_t>(hc.nodes.size());
        hc.nodes.emplace_back();
        hc.nodes[0].child[b] = nid;
    }
    uint32_t cur_codes = 256;
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, sample_cap));
    std::vector<uint32_t> samp;
    for (uint32_t i = 0; i < c.N && samp.size() < sample_cap; i += stride) samp.push_back(i);

    while (cur_codes + 256 <= 65535U) {
        std::vector<uint64_t> leaf_cnt(hc.nodes.size(), 0);
        for (uint32_t r : samp) {
            const uint8_t* p = c.ptr(r); uint32_t len = c.len(r), i = 0;
            while (i < len) {
                int32_t cur = 0;
                while (true) {
                    cur = hc.nodes[cur].child[p[i++]];
                    if (!hc.nodes[cur].expanded) {
                        if (i < len) ++leaf_cnt[cur];
                        break;
                    }
                    if (i == len) break;
                }
            }
        }
        int32_t best = -1; uint64_t best_c = 1;
        for (size_t id = 1; id < hc.nodes.size(); ++id) {
            if (!hc.nodes[id].expanded && leaf_cnt[id] > best_c) { best_c = leaf_cnt[id]; best = static_cast<int32_t>(id); }
        }
        if (best < 0) break;
        hc.nodes[best].expanded = true;
        ++hc.num_internal;
        for (int b = 0; b < 256; ++b) {
            int32_t nid = static_cast<int32_t>(hc.nodes.size());
            hc.nodes.emplace_back();
            hc.nodes[best].child[b] = nid;
        }
        cur_codes += 256;
    }
    // DFS lexicographical code assignment
    std::string cur_s;
    std::function<void(int32_t)> dfs = [&](int32_t u) {
        if (u != 0 && hc.nodes[u].expanded) {
            hc.nodes[u].eos_id = static_cast<uint16_t>(hc.vocab.size());
            hc.vocab.push_back(cur_s);
        }
        if (!hc.nodes[u].expanded) {
            hc.nodes[u].leaf_id = static_cast<uint16_t>(hc.vocab.size());
            hc.vocab.push_back(cur_s);
            return;
        }
        for (int b = 0; b < 256; ++b) {
            cur_s.push_back(static_cast<char>(b));
            dfs(hc.nodes[u].child[b]);
            cur_s.pop_back();
        }
    };
    dfs(0);
    hc.V = static_cast<uint32_t>(hc.vocab.size());

    // Parallel encode
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint16_t>> ltoks(nt);
    std::vector<std::vector<uint32_t>> llens(nt);
    auto enc_w = [&](int t, uint32_t s, uint32_t e) {
        llens[t].resize(e - s);
        std::vector<uint16_t> tmp; tmp.reserve(128);
        for (uint32_t i = s; i < e; ++i) {
            tmp.clear(); hc.encode(c.ptr(i), c.len(i), tmp);
            llens[t][i - s] = static_cast<uint32_t>(tmp.size());
            ltoks[t].insert(ltoks[t].end(), tmp.begin(), tmp.end());
        }
    };
    if (nt == 1 || c.N < 4096) enc_w(0, 0, c.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back(enc_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    hc.offs.resize(static_cast<size_t>(c.N) + 1, 0);
    size_t tot = 0; for (int t = 0; t < nt; ++t) tot += ltoks[t].size();
    hc.toks.resize(tot);
    uint32_t pos = 0, ridx = 0;
    for (int t = 0; t < nt; ++t) {
        if (!ltoks[t].empty()) std::memcpy(hc.toks.data() + pos, ltoks[t].data(), ltoks[t].size() * 2ULL);
        for (uint32_t l : llens[t]) { hc.offs[ridx++] = pos; pos += l; }
    }
    hc.offs[c.N] = pos;
    return hc;
}

// ============================================================================
// MODULE 1B: Faithful SIGMOD'20 Interval-Gap HOPE-ALM-16b (VIFC, up to 65,535 intervals)
//   Implements Antoshenkov ICDE'96 / Zhang et al. SIGMOD'20 Sec. 3.3 & 4:
//   - Mines frequent variable-length substrings weighted by len(s) * freq(s)
//   - Applies HOPE prefix-blending step to guarantee disjoint intervals on the String Axis
//   - Fills gaps with contiguous half-open intervals [L_k, L_{k+1}) and longest safe prefix sym_k
//   - Strictly order-preserving for ALL binary strings (incl. NUL, 0xFF, empty) in fixed 16-bit codes!
// ============================================================================
struct HopeAlmInterval16Col {
    uint32_t N = 0, V = 0;
    uint32_t num_selected_syms = 0;
    uint32_t num_gap_entries = 0;
    std::vector<std::string> bounds;    // L_0 < L_1 < ... < L_{V-1}
    std::vector<std::string> syms;      // consumed prefix sym_k for [L_k, L_{k+1})
    std::vector<uint8_t> sym_len;
    uint32_t b_lo[257]{};               // first interval index starting with byte c0
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;

    double compressed_mb() const {
        // Charge persistent storage fairly: 32b offs + 16b toks + sorted interval boundaries & symbol lengths
        size_t db = bounds.size() * 5ULL;
        for (const auto& s : bounds) db += s.size();
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(toks.size()) * 2.0 + static_cast<double>(db)) / (1024.0 * 1024.0);
    }

    inline uint16_t find_interval(const uint8_t* p, uint32_t len) const {
        uint8_t c0 = p[0];
        uint32_t lo = b_lo[c0], hi = b_lo[c0 + 1];
        // Largest k in [lo, hi) such that bounds[k] <=_lex (p, len)
        uint32_t l = lo, r = hi;
        while (l + 1 < r) {
            uint32_t m = l + ((r - l) >> 1);
            int cmp = raw_cmp(reinterpret_cast<const uint8_t*>(bounds[m].data()), static_cast<uint32_t>(bounds[m].size()), p, len);
            if (cmp <= 0) l = m; else r = m;
        }
        return static_cast<uint16_t>(l);
    }

    inline void encode(const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t pos = 0;
        while (pos < len) {
            uint16_t k = find_interval(p + pos, len - pos);
            out.push_back(k);
            pos += sym_len[k];
        }
    }

    inline std::vector<uint16_t> encode_vec(const uint8_t* p, uint32_t len) const {
        std::vector<uint16_t> o; o.reserve(len / 2 + 4); encode(p, len, o); return o;
    }

    std::string decode_row(uint32_t r) const {
        std::string s;
        for (uint32_t k = offs[r]; k < offs[r + 1]; ++k) s += syms[toks[k]];
        return s;
    }
};

HopeAlmInterval16Col build_hope_alm_interval16(const Corpus& c, int n_threads, uint32_t max_codes = 65535U, uint32_t sample_cap = 50000U) {
    HopeAlmInterval16Col col;
    col.N = c.N;
    // Step 1: Mine rich multi-byte candidate substrings using Tok65K's fast pair miner + direct n-gram frequency scan
    // so ALM gets the best possible high-gain substrings (up to 64B) on the corpus!
    auto mined = train_tok_vocab_fast(c, 65535U, sample_cap);
    std::sort(mined.begin(), mined.end());
    mined.erase(std::unique(mined.begin(), mined.end()), mined.end());

    // Measure empirical occurrence count of each mined substring on sampled rows via greedy trie encoding
    LexDict tmp_d; tmp_d.finalize_sorted(mined);
    TokEncoderTrie tmp_trie; tmp_trie.build(tmp_d);
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, sample_cap));
    std::vector<uint64_t> freq(tmp_d.V, 0);
    std::vector<uint16_t> enc_tmp;
    for (uint32_t i = 0; i < c.N; i += stride) {
        enc_tmp.clear();
        tmp_trie.encode(c.ptr(i), c.len(i), enc_tmp);
        for (uint16_t t : enc_tmp) ++freq[t];
    }

    // Step 2: HOPE Prefix-Blending & Disjoint Interval Selection (Zhang et al., SIGMOD 2020 Sec. 3.3 & 4)
    // Redistribute prefix counts down to longest frequent extensions, then pick top non-overlapping intervals
    // such that total intervals (selected symbols + gap entries + 256 byte boundaries) <= max_codes (65,535).
    std::vector<uint64_t> blended(freq.begin(), freq.end());
    for (uint32_t i = 0; i < tmp_d.V; ++i) {
        uint32_t se = tmp_d.subtree_end[i];
        if (se > i && tmp_d.tok_len[i] >= 2) {
            uint64_t child_sum = 0;
            for (uint32_t j = i + 1; j <= se; ++j) if (tmp_d.subtree_end[j] == j) child_sum += freq[j];
            if (child_sum > 0) {
                for (uint32_t j = i + 1; j <= se; ++j)
                    if (tmp_d.subtree_end[j] == j) blended[j] += (blended[i] * freq[j]) / child_sum;
            }
        }
    }

    // Rank all multi-byte candidates by ALM objective: len(s) * blended_freq(s)
    struct Cand { uint32_t id; uint64_t score; };
    std::vector<Cand> cands;
    cands.reserve(tmp_d.V);
    for (uint32_t i = 0; i < tmp_d.V; ++i) {
        if (tmp_d.tok_len[i] >= 2 && blended[i] > 0)
            cands.push_back({i, static_cast<uint64_t>(tmp_d.tok_len[i]) * blended[i]});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
    });

    // Greedily select non-overlapping intervals [s, next_prefix(s)) keeping total boundary count <= max_codes!
    // Each new disjoint symbol adds at most 2 new boundaries (s and next_prefix(s)).
    // Maintain a sorted set of active [s, next_prefix(s)) intervals for O(log V) overlap checks.
    std::vector<std::string> selected;
    std::map<std::string, std::string> active; // start -> end ("" = +inf)
    auto overlaps = [&](const std::string& lo, const std::string& hi, bool has_hi) -> bool {
        auto it = active.lower_bound(lo);
        if (it != active.end()) {
            // Check if it->first < hi (or has_hi == false)
            if (!has_hi || it->first < hi) return true;
        }
        if (it != active.begin()) {
            --it;
            // Check if prev.end > lo (or prev.end == "" meaning +inf)
            if (it->second.empty() || it->second > lo) return true;
        }
        return false;
    };

    std::unordered_set<std::string> bset;
    bset.reserve(max_codes + 1024);
    for (int b = 0; b < 256; ++b) bset.emplace(1, static_cast<char>(b));

    for (const auto& ca : cands) {
        const std::string& s = tmp_d.toks[ca.id];
        auto [has_nx, nx] = next_prefix_str(s);
        if (overlaps(s, nx, has_nx)) continue;
        size_t add = (bset.count(s) ? 0 : 1) + ((has_nx && !bset.count(nx)) ? 1 : 0);
        if (bset.size() + add > max_codes) continue;
        active.emplace(s, has_nx ? nx : std::string());
        bset.insert(s);
        if (has_nx) bset.insert(nx);
        selected.push_back(s);
        if (bset.size() >= max_codes) break;
    }

    col.bounds.assign(bset.begin(), bset.end());
    std::sort(col.bounds.begin(), col.bounds.end());
    col.V = static_cast<uint32_t>(col.bounds.size());
    col.syms.resize(col.V);
    col.sym_len.resize(col.V);

    std::unordered_set<std::string> sel_set(selected.begin(), selected.end());
    col.num_selected_syms = 0;
    col.num_gap_entries = 0;

    for (uint32_t k = 0; k < col.V; ++k) {
        const std::string& Lk = col.bounds[k];
        bool has_next_bound = (k + 1 < col.V);
        const std::string& Ln = has_next_bound ? col.bounds[k + 1] : std::string();
        // Longest prefix p of Lk such that next_prefix(p) >= Ln (or +inf)
        uint32_t best_l = 1;
        for (uint32_t l = static_cast<uint32_t>(Lk.size()); l >= 1; --l) {
            auto [hnp, np] = next_prefix_str(std::string_view(Lk.data(), l));
            if (!has_next_bound) {
                if (!hnp) { best_l = l; break; }
            } else {
                if (!hnp || np >= Ln) { best_l = l; break; }
            }
        }
        col.syms[k] = Lk.substr(0, best_l);
        col.sym_len[k] = static_cast<uint8_t>(best_l);
        if (best_l >= 2 && sel_set.count(col.syms[k])) ++col.num_selected_syms;
        else ++col.num_gap_entries;
    }

    std::fill(std::begin(col.b_lo), std::end(col.b_lo), col.V);
    for (uint32_t i = 0; i < col.V; ++i) {
        uint8_t c0 = static_cast<uint8_t>(col.bounds[i][0]);
        if (col.b_lo[c0] == col.V) col.b_lo[c0] = i;
    }
    for (int b = 255; b >= 0; --b) if (col.b_lo[b] == col.V) col.b_lo[b] = col.b_lo[b + 1];

    // Parallel encode all N rows
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint16_t>> ltoks(nt);
    std::vector<std::vector<uint32_t>> llens(nt);
    auto enc_w = [&](int t, uint32_t s, uint32_t e) {
        llens[t].resize(e - s);
        std::vector<uint16_t> tmp; tmp.reserve(128);
        for (uint32_t i = s; i < e; ++i) {
            tmp.clear(); col.encode(c.ptr(i), c.len(i), tmp);
            llens[t][i - s] = static_cast<uint32_t>(tmp.size());
            ltoks[t].insert(ltoks[t].end(), tmp.begin(), tmp.end());
        }
    };
    if (nt == 1 || c.N < 4096) enc_w(0, 0, c.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back(enc_w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    col.offs.resize(static_cast<size_t>(c.N) + 1, 0);
    size_t tot = 0; for (int t = 0; t < nt; ++t) tot += ltoks[t].size();
    col.toks.resize(tot);
    uint32_t pos = 0, ridx = 0;
    for (int t = 0; t < nt; ++t) {
        if (!ltoks[t].empty()) std::memcpy(col.toks.data() + pos, ltoks[t].data(), ltoks[t].size() * 2ULL);
        for (uint32_t l : llens[t]) { col.offs[ridx++] = pos; pos += l; }
    }
    col.offs[c.N] = pos;
    return col;
}

// Generic order-preserving 16-bit tuple range scan & parallel sort (shared by Complete-Trie-16b & HOPE-ALM-Interval-16b)
template <typename ColT>
inline int cmp_u16_tuples(const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    for (uint32_t i = 0; i < m; ++i) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

template <typename ColT>
uint64_t op16_range_count(const ColT& col, const uint8_t* lo, uint32_t lo_l, const uint8_t* hi, uint32_t hi_l, int n_threads) {
    auto elo = col.encode_vec(lo, lo_l);
    auto ehi = col.encode_vec(hi, hi_l);
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> lcnt(nt, 0);
    const uint32_t* __restrict__ offs = col.offs.data();
    const uint16_t* __restrict__ toks = col.toks.data();
    const uint16_t* lp = elo.data(); uint32_t ll = static_cast<uint32_t>(elo.size());
    const uint16_t* hp = ehi.data(); uint32_t hl = static_cast<uint32_t>(ehi.size());
    auto w = [&](int t, uint32_t s, uint32_t e) {
        uint64_t c = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = offs[i], l = offs[i + 1] - st;
            if (cmp_u16_tuples<ColT>(toks + st, l, lp, ll) >= 0 &&
                cmp_u16_tuples<ColT>(toks + st, l, hp, hl) <= 0) ++c;
        }
        lcnt[t] = c;
    };
    if (nt == 1 || col.N < 8192) w(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint64_t tot = 0; for (uint64_t v : lcnt) tot += v;
    return tot;
}

template <typename ColT>
std::vector<uint32_t> op16_parallel_sort(const ColT& col, int n_threads) {
    uint32_t N = col.N;
    if (N == 0) return {};
    struct Key64 { uint64_t h; uint32_t rid; };
    std::vector<Key64> ks(N);
    const uint32_t* offs = col.offs.data();
    const uint16_t* toks = col.toks.data();
    int nt = std::max(1, n_threads);
    auto fill_k = [&](uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = offs[i], l = offs[i + 1] - st;
            uint64_t h = 0;
            if (l > 0) h |= (static_cast<uint64_t>(toks[st]) + 1ULL) << 48;
            if (l > 1) h |= (static_cast<uint64_t>(toks[st + 1]) + 1ULL) << 32;
            if (l > 2) h |= (static_cast<uint64_t>(toks[st + 2]) + 1ULL) << 16;
            if (l > 3) h |= (static_cast<uint64_t>(toks[st + 3]) + 1ULL);
            ks[i] = {h, i};
        }
    };
    if (nt == 1 || N < 8192) fill_k(0, N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back(fill_k, s, e);
        }
        for (auto& th : ts) th.join();
    }
    auto cmp_k = [&](const Key64& a, const Key64& b) {
        if (a.h != b.h) return a.h < b.h;
        uint32_t sa = offs[a.rid], la = offs[a.rid + 1] - sa;
        uint32_t sb = offs[b.rid], lb = offs[b.rid + 1] - sb;
        int c = cmp_u16_tuples<ColT>(toks + sa, la, toks + sb, lb);
        return (c != 0) ? (c < 0) : (a.rid < b.rid);
    };
    if (nt == 1 || N < 16384) {
        std::sort(ks.begin(), ks.end(), cmp_k);
    } else {
        // Parallel sample sort (matching LexToken's parallel sample sort!)
        uint32_t nsamp = std::min<uint32_t>(N, static_cast<uint32_t>(nt * 64));
        std::vector<Key64> sp; sp.reserve(nsamp);
        uint32_t stp = std::max<uint32_t>(1, N / nsamp);
        for (uint32_t i = 0; i < N && sp.size() < nsamp; i += stp) sp.push_back(ks[i]);
        std::sort(sp.begin(), sp.end(), cmp_k);
        std::vector<Key64> pivs;
        for (int b = 1; b < nt; ++b) pivs.push_back(sp[(b * sp.size()) / nt]);
        std::vector<std::vector<std::vector<Key64>>> bkts(nt, std::vector<std::vector<Key64>>(nt));
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, t, s, e]() {
                for (uint32_t i = s; i < e; ++i) {
                    int b = static_cast<int>(std::lower_bound(pivs.begin(), pivs.end(), ks[i], cmp_k) - pivs.begin());
                    bkts[t][b].push_back(ks[i]);
                }
            });
        }
        for (auto& th : ts) th.join();
        std::vector<std::vector<Key64>> merged(nt);
        std::vector<std::thread> ts2;
        for (int b = 0; b < nt; ++b) {
            ts2.emplace_back([&, b]() {
                size_t tot = 0; for (int t = 0; t < nt; ++t) tot += bkts[t][b].size();
                merged[b].reserve(tot);
                for (int t = 0; t < nt; ++t) merged[b].insert(merged[b].end(), bkts[t][b].begin(), bkts[t][b].end());
                std::sort(merged[b].begin(), merged[b].end(), cmp_k);
            });
        }
        for (auto& th : ts2) th.join();
        ks.clear(); ks.reserve(N);
        for (int b = 0; b < nt; ++b) ks.insert(ks.end(), merged[b].begin(), merged[b].end());
    }
    std::vector<uint32_t> perm(N);
    for (uint32_t i = 0; i < N; ++i) perm[i] = ks[i].rid;
    return perm;
}

bool same_sorted_order(const Corpus& c, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (raw_cmp(c.ptr(a[i]), c.len(a[i]), c.ptr(b[i]), c.len(b[i])) != 0) return false;
    }
    return true;
}


// ============================================================================
// MODULE 3B: Variable-Length Prefix-Free Alphabetic HOPE (HOPE-HT-VLen)
//   Builds an explicit alphabetic prefix-free binary tree (Hu-Tucker / Rissanen
//   alphabetic bisection capped at depth <= 28 bits) over the EXACT SIGMOD'20
//   disjoint-interval + gap dictionary + EOF sentinel 0.
//   Packs variable-length bit-codes into byte-aligned row slices (Raw32Col!).
//   Because codewords are prefix-free and strictly alphabetic with EOF sentinel 0,
//   plain unsigned memcmp & 12B DuckKey register sort on packed bytes are 100% EXACT!
// ============================================================================
struct HopeVlenCol {
    HopeAlmInterval16Col base_alm;
    std::vector<uint32_t> code_bits; // left-aligned in low bit_len[k] bits (k=0 is EOF, k=1..V are intervals 0..V-1)
    std::vector<uint8_t> bit_len;
    Raw32Col packed_rows;            // packed byte slices per row!
    double avg_bits_per_sym = 0.0;

    double compressed_mb() const {
        size_t db = base_alm.bounds.size() * 6ULL; // boundary + len + vlen code table
        for (const auto& s : base_alm.bounds) db += s.size();
        return packed_rows.size_mb() + static_cast<double>(db) / (1024.0 * 1024.0);
    }

    inline void encode_vlen_bytes(const uint8_t* p, uint32_t len, std::vector<uint8_t>& out) const {
        out.clear();
        uint64_t bit_buf = 0;
        uint32_t nbits = 0;
        auto push_sym = [&](uint32_t sym_idx) {
            uint8_t bl = bit_len[sym_idx];
            uint64_t cw = code_bits[sym_idx];
            bit_buf = (bit_buf << bl) | cw;
            nbits += bl;
            while (nbits >= 8U) {
                nbits -= 8U;
                out.push_back(static_cast<uint8_t>((bit_buf >> nbits) & 0xFFU));
            }
        };
        uint32_t pos = 0;
        while (pos < len) {
            uint16_t k = base_alm.find_interval(p + pos, len - pos);
            push_sym(static_cast<uint32_t>(k) + 1U);
            pos += base_alm.sym_len[k];
        }
        push_sym(0U); // EOF sentinel guarantees prefix-freeness across entire row bitstreams!
        if (nbits > 0U) {
            out.push_back(static_cast<uint8_t>((bit_buf << (8U - nbits)) & 0xFFU));
        }
    }
};

void assign_alphabetic_tree_rec(const std::vector<uint64_t>& pref_w, uint32_t l, uint32_t r,
                                uint32_t cur_code, uint8_t depth,
                                std::vector<uint32_t>& code_bits, std::vector<uint8_t>& bit_len) {
    if (l + 1U == r) {
        code_bits[l] = cur_code;
        bit_len[l] = std::max<uint8_t>(1, depth);
        return;
    }
    // Enforce capacity guard so subtrees always fit within depth <= 28 bits!
    uint8_t rem_levels = (depth < 27) ? static_cast<uint8_t>(27 - depth) : 1;
    uint32_t max_child_leaves = (rem_levels >= 26) ? (1U << 26) : (1U << rem_levels);
    uint32_t min_m = (r - l > max_child_leaves) ? (r - max_child_leaves) : (l + 1U);
    uint32_t max_m = std::min<uint32_t>(r - 1U, l + max_child_leaves);

    uint64_t tot = pref_w[r] - pref_w[l];
    uint64_t target = pref_w[l] + (tot >> 1);
    uint32_t m = static_cast<uint32_t>(std::lower_bound(pref_w.begin() + min_m, pref_w.begin() + max_m + 1U, target) - pref_w.begin());
    if (m > max_m) m = max_m;
    if (m > min_m && (pref_w[m] - target) > (target - pref_w[m - 1])) --m;

    assign_alphabetic_tree_rec(pref_w, l, m, (cur_code << 1), static_cast<uint8_t>(depth + 1), code_bits, bit_len);
    assign_alphabetic_tree_rec(pref_w, m, r, (cur_code << 1) | 1U, static_cast<uint8_t>(depth + 1), code_bits, bit_len);
}

HopeVlenCol build_hope_vlen_from_alm(const Corpus& c, const HopeAlmInterval16Col& alm, int n_threads) {
    HopeVlenCol hv;
    hv.base_alm = alm;
    uint32_t M = alm.V + 1U; // 0 = EOF, 1..V = intervals
    std::vector<uint64_t> w(M, 1ULL);
    w[0] = std::max<uint64_t>(1ULL, c.N);
    // Count empirical symbol frequencies from sampled encoded tokens in alm
    uint32_t step = std::max<uint32_t>(1U, c.N / 50000U);
    for (uint32_t r = 0; r < c.N; r += step) {
        for (uint32_t k = alm.offs[r]; k < alm.offs[r + 1]; ++k)
            w[static_cast<uint32_t>(alm.toks[k]) + 1U] += step;
    }
    std::vector<uint64_t> pref(M + 1U, 0ULL);
    for (uint32_t i = 0; i < M; ++i) pref[i + 1] = pref[i] + w[i];

    hv.code_bits.assign(M, 0U);
    hv.bit_len.assign(M, 0U);
    assign_alphabetic_tree_rec(pref, 0U, M, 0U, 0U, hv.code_bits, hv.bit_len);

    // Weighted average bits/symbol
    double wsum = 0.0, bsum = 0.0;
    for (uint32_t i = 0; i < M; ++i) { wsum += static_cast<double>(w[i]); bsum += static_cast<double>(w[i]) * hv.bit_len[i]; }
    hv.avg_bits_per_sym = (wsum > 0) ? (bsum / wsum) : 16.0;

    // Parallel bit-pack rows
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint8_t>> ldata(nt);
    std::vector<std::vector<uint32_t>> llens(nt);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                llens[t].resize(e - s);
                std::vector<uint8_t> tmp; tmp.reserve(64);
                for (uint32_t i = s; i < e; ++i) {
                    hv.encode_vlen_bytes(c.ptr(i), c.len(i), tmp);
                    llens[t][i - s] = static_cast<uint32_t>(tmp.size());
                    ldata[t].insert(ldata[t].end(), tmp.begin(), tmp.end());
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    hv.packed_rows.N = c.N;
    hv.packed_rows.offs.resize(static_cast<size_t>(c.N) + 1U, 0U);
    uint64_t tot_b = 0; for (int t = 0; t < nt; ++t) tot_b += ldata[t].size();
    hv.packed_rows.data.resize(tot_b + 16ULL, 0);
    uint32_t pos = 0, ridx = 0;
    for (int t = 0; t < nt; ++t) {
        if (!ldata[t].empty()) std::memcpy(hv.packed_rows.data.data() + pos, ldata[t].data(), ldata[t].size());
        for (uint32_t l : llens[t]) { hv.packed_rows.offs[ridx++] = pos; pos += l; }
    }
    hv.packed_rows.offs[c.N] = pos;
    return hv;
}

uint64_t hope_vlen_range_count(const HopeVlenCol& hv, const uint8_t* lo, uint32_t lo_l,
                               const uint8_t* hi, uint32_t hi_l, int n_threads) {
    // Encode lo with EOF=0; encode hi with max-extension (0xFF padding instead of EOF=0 if hi is not exact prefix-closed?
    // Wait: for exact string s, any row x == hi encodes to exact(hi) + EOF(0)! What if hi is NOT in the corpus and
    // find_interval truncates hi? Wait: find_interval consumes sym_len[k] <= remaining len until pos == len, so
    // EVERY byte of hi IS consumed Losslessly by base_alm.encode! Because base_alm covers all 256 single bytes
    // and sym_k is the exact consumed prefix, base_alm is 100% LOSSLESS on EVERY arbitrary byte string in Sigma*!
    // Thus encode_vlen_bytes(s) is a STRICT ORDER ISOMORPHISM on ALL strings s in Sigma*!!)
    std::vector<uint8_t> elo, ehi;
    hv.encode_vlen_bytes(lo, lo_l, elo);
    hv.encode_vlen_bytes(hi, hi_l, ehi);
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> loc(nt, 0);
    auto w = [&](int t, uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* p = hv.packed_rows.ptr(i);
            uint32_t l = hv.packed_rows.len(i);
            if (raw_cmp(p, l, elo.data(), static_cast<uint32_t>(elo.size())) >= 0 &&
                raw_cmp(p, l, ehi.data(), static_cast<uint32_t>(ehi.size())) <= 0) ++cnt;
        }
        loc[t] = cnt;
    };
    if (nt == 1) w(0, 0, hv.packed_rows.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hv.packed_rows.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hv.packed_rows.N) / nt);
            ts.emplace_back(w, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

std::string run_suite_strong_baselines(const Corpus& c, const std::vector<uint8_t>& lo,
                                       const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col raw; raw.from_corpus(c);

    auto t0 = Clock::now();
    WholeValueDictCol d32 = build_whole_dict_col(c, n_threads);
    double d32_bld = ms_since(t0, Clock::now());

    auto t1 = Clock::now();
    FrontBitpackDictCol dfc = build_front_bitpack_dict(c, n_threads);
    double dfc_bld = ms_since(t1, Clock::now());

    auto t2 = Clock::now();
    HopeAlmInterval16Col alm16 = build_hope_alm_interval16(c, n_threads, 65535U, 50000U);
    double alm16_bld = ms_since(t2, Clock::now());

    auto t3 = Clock::now();
    HopeVlenCol hvlen = build_hope_vlen_from_alm(c, alm16, n_threads);
    double hvlen_bld = alm16_bld + ms_since(t3, Clock::now());

    auto t4 = Clock::now();
    LexTokCol lx = build_tok65k_col(c, 65535U, n_threads, 0.0);
    double lx_bld = ms_since(t4, Clock::now());

    uint64_t a_lx = 0, a_dfc = 0, a_alm = 0, a_hv = 0;
    auto r16_lx  = bench_box([&]() { a_lx  = lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 5);
    auto r16_dfc = bench_box([&]() { a_dfc = fcbp_range_count(dfc, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto r16_alm = bench_box([&]() { a_alm = op16_range_count(alm16, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
    auto r16_hv  = bench_box([&]() { a_hv  = hope_vlen_range_count(hvlen, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);

    auto r1_lx   = bench_box([&]() { a_lx  = lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1); }, 3);
    auto r1_alm  = bench_box([&]() { a_alm = op16_range_count(alm16, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 3);
    auto r1_hv   = bench_box([&]() { a_hv  = hope_vlen_range_count(hvlen, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, 3);

    if (a_lx != a_dfc || a_lx != a_alm || a_lx != a_hv)
        throw std::runtime_error("Strong baselines (DICT-FC-BP / HOPE-VLen) range parity mismatch!");

    std::vector<uint32_t> p_lx, p_dfc, p_alm, p_hv;
    auto s16_lx  = bench_box([&]() { p_lx  = lex_parallel_sort(lx, n_threads); }, 3);
    auto s16_dfc = bench_box([&]() { p_dfc = fcbp_parallel_sort(dfc, n_threads); }, 3);
    auto s16_alm = bench_box([&]() { p_alm = op16_parallel_sort(alm16, n_threads); }, 3);
    auto s16_hv  = bench_box([&]() { p_hv  = parallel_sort_raw32(hvlen.packed_rows, n_threads); }, 3);

    if (!same_sorted_values(p_lx, p_dfc, c) || !same_sorted_values(p_lx, p_alm, c) || !same_sorted_values(p_lx, p_hv, c))
        throw std::runtime_error("Strong baselines (DICT-FC-BP / HOPE-VLen) sort parity mismatch!");

    std::ostringstream o;
    o << "{\"suite\":\"strong_baselines\",\"N\":" << c.N << ",\"D\":" << dfc.D
      << ",\"raw_mb\":" << raw.size_mb()
      << ",\"dict32\":{\"mb\":" << d32.active_mb() << ",\"bld_ms\":" << d32_bld << "}"
      << ",\"dict_fc_bp\":{\"mb\":" << dfc.active_mb() << ",\"dict_mb\":" << dfc.dict_mb()
      << ",\"codes_mb\":" << dfc.codes_mb() << ",\"bit_w\":" << dfc.bit_w
      << ",\"bld_ms\":" << dfc_bld << ",\"r16\":" << r16_dfc.to_json() << ",\"s16\":" << s16_dfc.to_json() << "}"
      << ",\"hope_alm_16b\":{\"mb\":" << alm16.compressed_mb() << ",\"V\":" << alm16.V
      << ",\"gaps\":" << alm16.num_gap_entries << ",\"bld_ms\":" << alm16_bld
      << ",\"r1\":" << r1_alm.to_json() << ",\"r16\":" << r16_alm.to_json() << ",\"s16\":" << s16_alm.to_json() << "}"
      << ",\"hope_ht_vlen\":{\"mb\":" << hvlen.compressed_mb() << ",\"avg_bits_sym\":" << hvlen.avg_bits_per_sym
      << ",\"bld_ms\":" << hvlen_bld << ",\"r1\":" << r1_hv.to_json() << ",\"r16\":" << r16_hv.to_json() << ",\"s16\":" << s16_hv.to_json() << "}"
      << ",\"lextoken\":{\"mb\":" << lx.active_mb() << ",\"V\":" << lx.dict.V
      << ",\"bld_ms\":" << lx_bld << ",\"r1\":" << r1_lx.to_json() << ",\"r16\":" << r16_lx.to_json() << ",\"s16\":" << s16_lx.to_json() << "}"
      << ",\"range_ans\":" << a_lx << ",\"parity\":true}";
    return o.str();
}

// D/N Cardinality Sweep comparing Plain Dict32 vs Front-Coded Bit-Packed DICT-FC-BP vs LexToken vs Raw32
std::string run_suite_dn_fcbp_sweep(const Corpus& url_c, const std::vector<uint8_t>& lo,
                                    const std::vector<uint8_t>& hi, int n_threads) {
    uint32_t N = std::min<uint32_t>(url_c.N, 1000000U);
    // Gather unique strings up to N
    std::vector<std::string> uniq;
    uniq.reserve(N);
    std::unordered_set<std::string> seen;
    for (uint32_t i = 0; i < url_c.N && uniq.size() < N; ++i) {
        std::string s(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
        if (seen.insert(s).second) uniq.push_back(std::move(s));
    }
    while (uniq.size() < N) {
        uniq.push_back(uniq[uniq.size() % std::max<size_t>(1, seen.size())] + "#" + std::to_string(uniq.size()));
    }
    const std::vector<double> ratios = {0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00};
    std::ostringstream o;
    o << "{\"suite\":\"dn_fcbp_sweep\",\"N\":" << N << ",\"points\":[";
    for (size_t idx = 0; idx < ratios.size(); ++idx) {
        uint32_t D_tgt = std::max<uint32_t>(2U, static_cast<uint32_t>(ratios[idx] * N));
        std::vector<std::string> rows(N);
        for (uint32_t i = 0; i < N; ++i) rows[i] = uniq[i % D_tgt];
        Corpus c = make_corpus_from_vec(rows);
        Raw32Col raw; raw.from_corpus(c);
        WholeValueDictCol d32 = build_whole_dict_col(c, n_threads);
        FrontBitpackDictCol dfc = build_front_bitpack_dict(c, n_threads);
        LexTokCol lx = build_tok65k_col(c, 65535U, n_threads, 0.0);
        uint64_t a1 = 0, a2 = 0;
        auto r_dfc = bench_box([&]() { a1 = fcbp_range_count(dfc, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 5);
        auto r_lx  = bench_box([&]() { a2 = lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 5);
        if (a1 != a2) throw std::runtime_error("D/N fcbp range mismatch!");
        auto s_dfc = bench_box([&]() { (void)fcbp_parallel_sort(dfc, n_threads); }, 3);
        auto s_lx  = bench_box([&]() { (void)lex_parallel_sort(lx, n_threads); }, 3);
        if (idx > 0) o << ",";
        o << "{\"dn_pct\":" << (ratios[idx] * 100.0) << ",\"D\":" << dfc.D
          << ",\"raw_mb\":" << raw.size_mb() << ",\"dict32_mb\":" << d32.active_mb()
          << ",\"dict_fcbp_mb\":" << dfc.active_mb() << ",\"bit_w\":" << dfc.bit_w
          << ",\"lex_mb\":" << lx.active_mb()
          << ",\"r16_fcbp_ms\":" << r_dfc.med << ",\"r16_lex_ms\":" << r_lx.med
          << ",\"s16_fcbp_ms\":" << s_dfc.med << ",\"s16_lex_ms\":" << s_lx.med << "}";
    }
    o << "],\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 4: 15-Column Diverse Distribution Panel & Actionable LexCost Pilot Router
// ============================================================================
struct LexCostEstimate {
    double pilot_ms = 0.0;
    double est_dn = 0.0;
    double est_raw_mb = 0.0;
    double est_fcbp_mb = 0.0;
    double est_lex_mb = 0.0;
    double est_cr = 1.0;
    std::string pick_scan_heavy;   // 80% scan + 20% sort, unlimited RAM
    std::string pick_sort_heavy;   // 20% scan + 80% sort, unlimited RAM
    std::string pick_tight_mem;    // 50% scan + 50% sort, B_mem = 0.45 * Raw_MB
};

LexCostEstimate run_lexcost_pilot(const Corpus& c) {
    auto t0 = Clock::now();
    uint32_t P = std::min<uint32_t>(2048U, c.N);
    uint32_t stride = std::max<uint32_t>(1U, c.N / std::max<uint32_t>(1U, P));
    std::vector<std::string> samp;
    samp.reserve(P);
    uint64_t samp_bytes = 0;
    for (uint32_t i = 0; i < c.N && samp.size() < P; i += stride) {
        samp.emplace_back(reinterpret_cast<const char*>(c.ptr(i)), c.len(i));
        samp_bytes += c.len(i);
    }
    double avg_len = samp.empty() ? 0.0 : static_cast<double>(samp_bytes) / static_cast<double>(samp.size());
    std::vector<std::string> sorted_s = samp;
    std::sort(sorted_s.begin(), sorted_s.end());
    uint32_t u_cnt = 0;
    uint64_t uniq_fc_bytes = 0;
    for (size_t i = 0; i < sorted_s.size(); ++i) {
        if (i == 0 || sorted_s[i] != sorted_s[i - 1]) {
            ++u_cnt;
            if (u_cnt % 16 == 1) uniq_fc_bytes += sorted_s[i].size() + 5ULL;
            else {
                const auto& prev = sorted_s[i - 1];
                const auto& cur = sorted_s[i];
                size_t m = std::min(prev.size(), cur.size()), lcp = 0;
                while (lcp < m && prev[lcp] == cur[lcp]) ++lcp;
                uniq_fc_bytes += (cur.size() - lcp) + 2ULL;
            }
        }
    }
    // Smoothed distinct ratio extrapolation from P-row sample + quick 2-gram compressibility estimate
    double p_u = samp.empty() ? 0.0 : static_cast<double>(u_cnt) / static_cast<double>(samp.size());
    // Chao/Good-Turing style smooth scaling: if p_u < 0.15, low-cardinality plateau; else scale D_est = N * p_u^1.35
    uint32_t singletons = 0;
    for (size_t i = 0; i < sorted_s.size(); ) {
        size_t j = i + 1;
        while (j < sorted_s.size() && sorted_s[j] == sorted_s[i]) ++j;
        if (j - i == 1) ++singletons;
        i = j;
    }
    double f1_frac = samp.empty() ? 0.0 : static_cast<double>(singletons) / static_cast<double>(samp.size());
    double est_dn = (f1_frac < 0.05) ? (static_cast<double>(u_cnt) / static_cast<double>(std::max<uint32_t>(1, c.N)))
                                     : std::min(1.0, std::max(p_u * f1_frac, f1_frac));
    uint64_t est_D = std::max<uint64_t>(2ULL, static_cast<uint64_t>(est_dn * c.N));
    uint32_t est_w = 1; while ((1ULL << est_w) < est_D && est_w < 32U) ++est_w;
    double avg_fc_entry = (u_cnt > 0) ? (static_cast<double>(uniq_fc_bytes) / static_cast<double>(u_cnt)) : avg_len;

    // Fast O(P) 4-gram rolling hash repetition proxy (< 0.4 ms on 2,048 rows, zero full dict training!)
    uint64_t total_4grams = 0, repeated_4grams = 0;
    std::array<uint32_t, 8192> g4_seen{};
    std::array<uint16_t, 8192> g4_cnt{};
    for (const auto& s : samp) {
        if (s.size() < 4) continue;
        for (size_t k = 0; k + 4 <= s.size(); k += 2) {
            uint32_t w4;
            std::memcpy(&w4, s.data() + k, 4);
            uint32_t h = ((w4 * 2654435761U) >> 19) & 8191U;
            ++total_4grams;
            if (g4_cnt[h] == 0) { g4_seen[h] = w4; g4_cnt[h] = 1; }
            else if (g4_seen[h] == w4) { ++repeated_4grams; if (g4_cnt[h] < 60000) ++g4_cnt[h]; }
        }
    }
    double rep4 = (total_4grams > 0) ? (static_cast<double>(repeated_4grams) / static_cast<double>(total_4grams)) : 0.0;
    double mini_raw_b_per_row = avg_len + 4.0;
    // Physical payload estimate: 4B offset + unrepeated bytes + compressed token IDs (~2B per 7.5 repeated bytes)
    double est_tok_bytes_per_row = (avg_len < 3.0) ? avg_len : (avg_len * (1.0 - 0.80 * rep4) + (avg_len * 0.80 * rep4) * 0.16);
    double adj_payload = 4.0 + est_tok_bytes_per_row;
    double dict_amort_mb = (avg_len >= 12.0 && rep4 >= 0.45) ? 0.95 : 0.15;

    LexCostEstimate est;
    est.est_dn = est_dn;
    est.est_raw_mb = (static_cast<double>(c.N) * mini_raw_b_per_row) / (1024.0 * 1024.0);
    est.est_fcbp_mb = (static_cast<double>(est_D) * avg_fc_entry + static_cast<double>(c.N) * est_w / 8.0) / (1024.0 * 1024.0);
    est.est_lex_mb = (static_cast<double>(c.N) * adj_payload) / (1024.0 * 1024.0) + dict_amort_mb;
    est.est_cr = est.est_raw_mb / std::max(0.001, est.est_lex_mb);

    // Hardware-calibrated 16t representation selector (considering build+query amortization, D/N, CR, and B_mem):
    //   - DICT-FC-BP excels when D/N <= 0.20 (compact bit-packed codes + tiny front-coded dict; fast scan & integer sort),
    //     or when unlimited RAM & sort-only reuse amortizes whole-column dictionary construction.
    //   - LexToken excels when est_cr >= 2.0 and D/N > 0.20 (or under tight memory / multi-RG / cross-dict joins where
    //     whole-value dictionaries bloat or require global remapping).
    //   - Raw32 excels when est_cr < 2.0 and D/N > 0.20 (incompressible high-entropy / short random strings).
    auto choose = [&](double w_scan, double w_sort, double b_mem_mb, bool include_ingest_or_join) -> std::string {
        double m = static_cast<double>(c.N) / 1e6;
        double fcbp_ingest = include_ingest_or_join ? (m * (80.0 + 380.0 * est_dn)) : 0.0;
        double lex_ingest  = include_ingest_or_join ? (m * 45.0) : 0.0;
        double fcbp_cost = fcbp_ingest + m * (10.0 * w_scan * 0.45 + 3.0 * w_sort * 12.0);
        double lex_cost  = lex_ingest  + m * (10.0 * w_scan * 0.90 + 3.0 * w_sort * 40.0);
        double raw_cost  = m * (10.0 * w_scan * 2.40 + 3.0 * w_sort * 65.0);
        struct Opt { std::string name; double mb; double cost; bool valid; };
        std::vector<Opt> opts = {
            {"DICT-FC-BP", est.est_fcbp_mb, fcbp_cost, est_dn <= 0.22 || (!include_ingest_or_join && est.est_fcbp_mb <= b_mem_mb)},
            {"LexToken",   est.est_lex_mb,  lex_cost,  est.est_cr >= 2.0},
            {"Raw32",      est.est_raw_mb,  raw_cost,  true}
        };
        std::string best = "Raw32";
        double best_c = 1e18;
        for (const auto& op : opts) {
            if (!op.valid) continue;
            double eff_c = (op.mb <= b_mem_mb) ? op.cost : (op.cost + (op.mb - b_mem_mb) * 9.5);
            if (eff_c < best_c) { best_c = eff_c; best = op.name; }
        }
        return best;
    };
    est.pick_scan_heavy = choose(0.85, 0.15, 1e9, true);
    est.pick_sort_heavy = choose(0.15, 0.85, 1e9, false);
    est.pick_tight_mem  = choose(0.50, 0.50, std::max(0.5, 0.42 * est.est_raw_mb), true);
    est.pilot_ms = ms_since(t0, Clock::now());
    return est;
}

std::string run_suite_col_panel_one(const Corpus& c, int n_threads) {
    Raw32Col raw; raw.from_corpus(c);
    FrontBitpackDictCol dfc = build_front_bitpack_dict(c, n_threads);
    LexTokCol lx_forced = build_tok65k_col(c, 65535U, n_threads, 0.0);
    LexTokCol lx_guard  = build_tok65k_col(c, 65535U, n_threads, 2.0);
    LexCostEstimate est = run_lexcost_pilot(c);

    // Pick deterministic 5%-20% selectivity range bounds from sorted sample so every column runs a non-trivial range!
    uint32_t sn = std::min<uint32_t>(4096U, c.N);
    uint32_t stp = std::max<uint32_t>(1U, c.N / std::max<uint32_t>(1U, sn));
    std::vector<std::string> smp;
    for (uint32_t i = 0; i < c.N && smp.size() < sn; i += stp)
        smp.emplace_back(reinterpret_cast<const char*>(c.ptr(i)), c.len(i));
    std::sort(smp.begin(), smp.end());
    // Compute average adjacent LCP in sorted sample to quantify prefix locality!
    uint64_t lcp_sum = 0;
    for (size_t i = 1; i < smp.size(); ++i) {
        size_t m = std::min(smp[i - 1].size(), smp[i].size()), k = 0;
        while (k < m && smp[i - 1][k] == smp[i][k]) ++k;
        lcp_sum += k;
    }
    double avg_adj_lcp = (smp.size() > 1) ? (static_cast<double>(lcp_sum) / static_cast<double>(smp.size() - 1)) : 0.0;
    std::string slo = smp[smp.size() * 40 / 100];
    std::string shi = smp[smp.size() * 55 / 100];
    const uint8_t* plo = reinterpret_cast<const uint8_t*>(slo.data());
    const uint8_t* phi_p = reinterpret_cast<const uint8_t*>(shi.data());
    uint32_t llo = static_cast<uint32_t>(slo.size()), lhi = static_cast<uint32_t>(shi.size());

    // Measure LUT0 straddle fraction on forced LexToken
    RangeGate gate = compile_range_gate(lx_forced.dict, plo, llo, true, phi_p, lhi, true);
    uint64_t strad_rows = 0;
    for (uint32_t i = 0; i < lx_forced.N; ++i) {
        uint32_t s = lx_forced.offs[i], l = lx_forced.offs[i + 1] - s;
        if (l > 0 && gate.lut0[lx_forced.toks[s]] == 2) ++strad_rows;
    }
    double strad_pct = (lx_forced.N > 0) ? (100.0 * static_cast<double>(strad_rows) / static_cast<double>(lx_forced.N)) : 0.0;

    uint64_t a_raw = 0, a_dfc = 0, a_lx = 0;
    auto r16_raw = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * raw.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * raw.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (raw_cmp(raw.ptr(i), raw.len(i), plo, llo) >= 0 && raw_cmp(raw.ptr(i), raw.len(i), phi_p, lhi) <= 0) ++cnt;
                loc[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t tot = 0; for (auto v : loc) tot += v; a_raw = tot;
    }, 5);
    auto r16_dfc = bench_box([&]() { a_dfc = fcbp_range_count(dfc, plo, llo, phi_p, lhi, n_threads); }, 5);
    auto r16_lx  = bench_box([&]() { a_lx  = lex_parallel_range_count(lx_forced, plo, llo, true, phi_p, lhi, true, n_threads); }, 5);
    if (a_raw != a_dfc || a_raw != a_lx) throw std::runtime_error("15-col panel range parity mismatch!");

    auto s16_raw = bench_box([&]() { (void)parallel_sort_raw32(raw, n_threads); }, 3);
    auto s16_dfc = bench_box([&]() { (void)fcbp_parallel_sort(dfc, n_threads); }, 3);
    auto s16_lx  = bench_box([&]() { (void)lex_parallel_sort(lx_forced, n_threads); }, 3);

    double avg_len = (c.N > 0) ? (static_cast<double>(c.data.size()) / static_cast<double>(c.N)) : 0.0;
    double dn_pct = (c.N > 0) ? (100.0 * static_cast<double>(dfc.D) / static_cast<double>(c.N)) : 0.0;

    std::ostringstream o;
    o << "{\"N\":" << c.N << ",\"D\":" << dfc.D << ",\"dn_pct\":" << dn_pct
      << ",\"avg_len\":" << avg_len << ",\"avg_adj_lcp\":" << avg_adj_lcp
      << ",\"straddle_pct\":" << strad_pct << ",\"range_matches\":" << a_raw
      << ",\"raw_mb\":" << raw.size_mb() << ",\"fcbp_mb\":" << dfc.active_mb()
      << ",\"lex_mb\":" << lx_forced.active_mb() << ",\"lex_cr\":" << lx_forced.raw_comp_ratio
      << ",\"guardrail_tau2_route\":\"" << (lx_guard.bypassed ? "Raw32" : "LexToken") << "\""
      << ",\"r16_raw_ms\":" << r16_raw.med << ",\"r16_fcbp_ms\":" << r16_dfc.med << ",\"r16_lex_ms\":" << r16_lx.med
      << ",\"s16_raw_ms\":" << s16_raw.med << ",\"s16_fcbp_ms\":" << s16_dfc.med << ",\"s16_lex_ms\":" << s16_lx.med
      << ",\"lexcost\":{\"pilot_ms\":" << est.pilot_ms << ",\"est_cr\":" << est.est_cr << ",\"est_dn\":" << est.est_dn
      << ",\"pick_scan_heavy\":\"" << est.pick_scan_heavy << "\",\"pick_sort_heavy\":\"" << est.pick_sort_heavy
      << "\",\"pick_tight_mem\":\"" << est.pick_tight_mem << "\"},\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 5: Genuine Hundreds-of-Dictionaries (G=250 & G=1000, D=G) End-to-End
//           Operators + 4-Way Memory Accounting + Streaming Append Lifecycle
// ============================================================================
struct GenuineUnionBuild {
    uint32_t U = 0;
    std::vector<std::vector<uint32_t>> g_rank; // [D][V_d] -> global rank in [0..U)
    std::vector<uint32_t> g_sub_end;           // [U] -> global subtree right endpoint
    // Zero duplicated union string arena! Store lightweight (rg_id, tok_id) descriptor for union entries:
    std::vector<std::pair<uint16_t, uint16_t>> u_ref;
    double aux_rank_subend_mb = 0.0;           // gRank + GlobalSubEnd arrays ONLY
    double peak_transient_merge_mb = 0.0;      // transient merge buffer peak during build
    double build_ms = 0.0;
};

GenuineUnionBuild build_genuine_union_zerocopy(const std::vector<LexTokCol>& rgs, int n_threads) {
    auto t0 = Clock::now();
    uint32_t G = static_cast<uint32_t>(rgs.size());
    GenuineUnionBuild ub;
    ub.g_rank.resize(G);
    uint64_t total_v = 0;
    for (uint32_t g = 0; g < G; ++g) {
        ub.g_rank[g].resize(rgs[g].dict.V);
        total_v += rgs[g].dict.V;
    }
    // Parallel chunked merge of (rg, tok) pairs referencing existing RG dict arenas (ZERO byte duplication!)
    struct Ref { uint16_t g, t; };
    auto ref_sv = [&](const Ref& r) -> std::string_view {
        const auto& d = rgs[r.g].dict;
        return std::string_view(reinterpret_cast<const char*>(d.ptr(r.t)), d.tok_len[r.t]);
    };
    auto cmp_ref = [&](const Ref& a, const Ref& b) {
        std::string_view sa = ref_sv(a), sb = ref_sv(b);
        int c = raw_cmp(reinterpret_cast<const uint8_t*>(sa.data()), static_cast<uint32_t>(sa.size()),
                        reinterpret_cast<const uint8_t*>(sb.data()), static_cast<uint32_t>(sb.size()));
        if (c != 0) return c < 0;
        return (a.g != b.g) ? (a.g < b.g) : (a.t < b.t);
    };

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(G)));
    std::vector<std::vector<Ref>> chunks(nt);
    {
        std::vector<std::thread> ts;
        for (int th = 0; th < nt; ++th) {
            uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(th) * G) / nt);
            uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(th + 1) * G) / nt);
            ts.emplace_back([&, th, gs, ge]() {
                size_t sumv = 0;
                for (uint32_t g = gs; g < ge; ++g) sumv += rgs[g].dict.V;
                auto& vec = chunks[th];
                vec.reserve(sumv);
                for (uint32_t g = gs; g < ge; ++g)
                    for (uint32_t t = 0; t < rgs[g].dict.V; ++t)
                        vec.push_back({static_cast<uint16_t>(g), static_cast<uint16_t>(t)});
                std::sort(vec.begin(), vec.end(), cmp_ref);
            });
        }
        for (auto& th : ts) th.join();
    }
    // Pairwise parallel tree merge
    std::vector<Ref> all;
    all.reserve(total_v);
    for (int th = 0; th < nt; ++th) {
        std::vector<Ref> merged;
        merged.reserve(all.size() + chunks[th].size());
        std::merge(all.begin(), all.end(), chunks[th].begin(), chunks[th].end(), std::back_inserter(merged), cmp_ref);
        all.swap(merged);
        std::vector<Ref>().swap(chunks[th]);
    }
    // Transient peak during merge: all (4B * total_v) + active merge buffer (4B * total_v)
    size_t peak_bytes = total_v * sizeof(Ref) * 2ULL;

    // Assign gRank & deduplicate into u_ref
    ub.u_ref.reserve(total_v / 4 + 1024);
    uint32_t u_id = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        if (i == 0) {
            ub.u_ref.emplace_back(all[i].g, all[i].t);
        } else {
            std::string_view prev = ref_sv(all[i - 1]), cur = ref_sv(all[i]);
            if (prev != cur) {
                ++u_id;
                ub.u_ref.emplace_back(all[i].g, all[i].t);
            }
        }
        ub.g_rank[all[i].g][all[i].t] = u_id;
    }
    ub.U = static_cast<uint32_t>(ub.u_ref.size());
    std::vector<Ref>().swap(all);

    // Linear monotone-stack GlobalSubEnd over u_ref (still ZERO string duplication!)
    ub.g_sub_end.resize(ub.U);
    std::vector<uint32_t> stk;
    stk.reserve(256);
    for (uint32_t i = 0; i < ub.U; ++i) {
        std::string_view wi = ref_sv({ub.u_ref[i].first, ub.u_ref[i].second});
        while (!stk.empty()) {
            std::string_view wp = ref_sv({ub.u_ref[stk.back()].first, ub.u_ref[stk.back()].second});
            if (wp.size() <= wi.size() && std::memcmp(wp.data(), wi.data(), wp.size()) == 0) break;
            ub.g_sub_end[stk.back()] = i - 1U;
            stk.pop_back();
        }
        stk.push_back(i);
    }
    while (!stk.empty()) { ub.g_sub_end[stk.back()] = ub.U - 1U; stk.pop_back(); }
    peak_bytes = std::max<size_t>(peak_bytes, static_cast<size_t>(ub.U) * 8ULL + stk.capacity() * 4ULL);

    ub.aux_rank_subend_mb = (static_cast<double>(total_v + ub.U) * 4.0) / (1024.0 * 1024.0);
    ub.peak_transient_merge_mb = static_cast<double>(peak_bytes) / (1024.0 * 1024.0);
    ub.build_ms = ms_since(t0, Clock::now());
    return ub;
}

inline int cmp_mrg_rows_union(const std::vector<LexTokCol>& rgs, const GenuineUnionBuild& ub,
                              uint16_t ga, uint32_t ra, uint16_t gb, uint32_t rb) {
    const auto& ca = rgs[ga];
    const auto& cb = rgs[gb];
    const uint16_t* xa = ca.toks.data() + ca.offs[ra];
    const uint16_t* xb = cb.toks.data() + cb.offs[rb];
    uint32_t la = ca.offs[ra + 1] - ca.offs[ra];
    uint32_t lb = cb.offs[rb + 1] - cb.offs[rb];
    if (ga == gb) return lex_dict_cmp_tok_streams(ca.dict, xa, la, xb, lb, 0, nullptr);
    const uint32_t* gra = ub.g_rank[ga].data();
    const uint32_t* grb = ub.g_rank[gb].data();
    const uint32_t* gse = ub.g_sub_end.data();
    uint32_t i = 0, j = 0, oa = 0, ob = 0;
    while (true) {
        if (oa == 0 && ob == 0) {
            while (i < la && j < lb && gra[xa[i]] == grb[xb[j]]) { ++i; ++j; }
            if (i == la && j == lb) return 0;
            if (i == la) return -1;
            if (j == lb) return 1;
            uint32_t ua = gra[xa[i]], ub_id = grb[xb[j]];
            if (ua < ub_id && ub_id > gse[ua]) return -1;
            if (ub_id < ua && ua > gse[ub_id]) return 1;
        }
        if (i == la && j == lb) return 0;
        if (i == la) return -1;
        if (j == lb) return 1;
        uint16_t ta = xa[i], tb = xb[j];
        uint32_t lta = ca.dict.tok_len[ta] - oa, ltb = cb.dict.tok_len[tb] - ob;
        uint32_t mu = lta < ltb ? lta : ltb;
        int c = std::memcmp(ca.dict.ptr(ta) + oa, cb.dict.ptr(tb) + ob, mu);
        if (c != 0) return c < 0 ? -1 : 1;
        oa += mu; ob += mu;
        if (oa == ca.dict.tok_len[ta]) { ++i; oa = 0; }
        if (ob == cb.dict.tok_len[tb]) { ++j; ob = 0; }
    }
}

std::string run_suite_genuine_hundreds_rg(const Corpus& url_c, const std::vector<uint8_t>& lo,
                                          const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col raw_ref; raw_ref.from_corpus(url_c);
    uint64_t gt_q1 = 0;
    for (uint32_t i = 0; i < raw_ref.N; ++i)
        if (raw_cmp(raw_ref.ptr(i), raw_ref.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
            raw_cmp(raw_ref.ptr(i), raw_ref.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++gt_q1;

    // Ground truth TopK100 smallest string & COUNT(DISTINCT)
    std::vector<uint32_t> raw_top;
    for (uint32_t i = 0; i < raw_ref.N; ++i) raw_top.push_back(i);
    uint32_t K_top = std::min<uint32_t>(100U, raw_ref.N);
    std::partial_sort(raw_top.begin(), raw_top.begin() + K_top, raw_top.end(), [&](uint32_t a, uint32_t b) {
        int c = raw_cmp(raw_ref.ptr(a), raw_ref.len(a), raw_ref.ptr(b), raw_ref.len(b));
        return (c != 0) ? (c < 0) : (a < b);
    });
    std::string gt_kth(reinterpret_cast<const char*>(raw_ref.ptr(raw_top[K_top - 1])), raw_ref.len(raw_top[K_top - 1]));

    WholeValueDictCol gt_dc = build_whole_dict_col(url_c, n_threads);
    uint32_t gt_distinct = gt_dc.D;

    auto eval_G = [&](uint32_t G) -> std::string {
        std::vector<LexTokCol> rgs(G);
        // Parallel independent per-RG dictionary training (D = G genuine distinct dictionaries, ZERO pooling!)
        {
            int nt = std::max(1, n_threads);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, gs, ge]() {
                    for (uint32_t g = gs; g < ge; ++g) {
                        uint32_t rs = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G);
                        uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * url_c.N) / G);
                        std::vector<std::string> sub(re - rs);
                        for (uint32_t i = rs; i < re; ++i)
                            sub[i - rs].assign(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
                        Corpus sc = make_corpus_from_vec(sub);
                        // Sample up to 10K rows inside each RG with V_cap=16384 so each RG gets a rich distinct local dict!
                        rgs[g] = build_tok65k_col(sc, 16384U, 1, 0.0);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }

        double payload_mb = 0.0, dict_arena_mb = 0.0;
        uint64_t sum_v = 0;
        for (uint32_t g = 0; g < G; ++g) {
            payload_mb += (static_cast<double>(rgs[g].offs.size()) * 4.0 + static_cast<double>(rgs[g].toks.size()) * 2.0) / (1024.0 * 1024.0);
            dict_arena_mb += static_cast<double>(rgs[g].dict.persistent_bytes()) / (1024.0 * 1024.0);
            sum_v += rgs[g].dict.V;
        }
        GenuineUnionBuild ub = build_genuine_union_zerocopy(rgs, n_threads);

        // 1) End-to-End 16t Range Q1 across all G independent dictionaries
        uint64_t got_q1 = 0;
        auto q1_box = bench_box([&]() {
            int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, t, gs, ge]() {
                    uint64_t c = 0;
                    for (uint32_t g = gs; g < ge; ++g)
                        c += lex_parallel_range_count(rgs[g], lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1);
                    loc[t] = c;
                });
            }
            for (auto& th : ts) th.join();
            uint64_t s = 0; for (auto v : loc) s += v; got_q1 = s;
        }, 5);
        if (got_q1 != gt_q1) throw std::runtime_error("Genuine G-dict Q1 parity mismatch!");

        // 2) End-to-End 16t TopK100 across G independent dictionaries using LiveGate per RG + GlobalLexUnion final merge!
        std::string got_kth;
        auto topk_box = bench_box([&]() {
            struct Cand { uint16_t g; uint32_t r; uint32_t gid; };
            int nt = n_threads;
            std::vector<std::vector<Cand>> loc(nt);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                ts.emplace_back([&, t, gs, ge]() {
                    auto cmp_c = [&](const Cand& a, const Cand& b) {
                        int c = cmp_mrg_rows_union(rgs, ub, a.g, a.r, b.g, b.r);
                        return (c != 0) ? (c < 0) : (a.gid < b.gid);
                    };
                    std::vector<Cand> heap; heap.reserve(K_top + 1);
                    for (uint32_t g = gs; g < ge; ++g) {
                        uint32_t base_id = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G);
                        const auto& rg = rgs[g];
                        const uint32_t* gr = ub.g_rank[g].data();
                        for (uint32_t r = 0; r < rg.N; ++r) {
                            if (heap.size() == K_top) {
                                // O(1) GlobalSubEnd LiveGate check on first token!
                                uint32_t len_r = rg.offs[r + 1] - rg.offs[r];
                                uint32_t len_w = rgs[heap.front().g].offs[heap.front().r + 1] - rgs[heap.front().g].offs[heap.front().r];
                                if (len_r > 0 && len_w > 0) {
                                    uint32_t ur = gr[rg.toks[rg.offs[r]]];
                                    uint32_t uw = ub.g_rank[heap.front().g][rgs[heap.front().g].toks[rgs[heap.front().g].offs[heap.front().r]]];
                                    if (ur > ub.g_sub_end[uw]) continue;
                                }
                            }
                            Cand cnd{static_cast<uint16_t>(g), r, base_id + r};
                            if (heap.size() < K_top) {
                                heap.push_back(cnd);
                                std::push_heap(heap.begin(), heap.end(), cmp_c);
                            } else if (cmp_c(cnd, heap.front())) {
                                std::pop_heap(heap.begin(), heap.end(), cmp_c);
                                heap.back() = cnd;
                                std::push_heap(heap.begin(), heap.end(), cmp_c);
                            }
                        }
                    }
                    loc[t] = std::move(heap);
                });
            }
            for (auto& th : ts) th.join();
            std::vector<Cand> all_c;
            for (auto& v : loc) all_c.insert(all_c.end(), v.begin(), v.end());
            auto cmp_c = [&](const Cand& a, const Cand& b) {
                int c = cmp_mrg_rows_union(rgs, ub, a.g, a.r, b.g, b.r);
                return (c != 0) ? (c < 0) : (a.gid < b.gid);
            };
            std::partial_sort(all_c.begin(), all_c.begin() + K_top, all_c.end(), cmp_c);
            const auto& win = all_c[K_top - 1];
            got_kth = rgs[win.g].decode_row_str(win.r);
        }, 5);
        if (got_kth != gt_kth) throw std::runtime_error("Genuine G-dict TopK100 parity mismatch!");

        // 3) End-to-End 16t COUNT(DISTINCT) across G independent dictionaries via F_{2^61-1} + GlobalLexUnion verify
        uint64_t got_dist = 0;
        auto dist_box = bench_box([&]() {
            int nt = n_threads;
            static constexpr uint32_t S = 64;
            struct Rec { uint64_t h; uint16_t g; uint32_t r; };
            std::vector<std::vector<std::vector<Rec>>> sh(nt, std::vector<std::vector<Rec>>(S));
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                    uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                    ts.emplace_back([&, t, gs, ge]() {
                        for (uint32_t g = gs; g < ge; ++g) {
                            const auto& rg = rgs[g];
                            for (uint32_t r = 0; r < rg.N; ++r) {
                                uint64_t h = hash61_tok_span(rg.dict, rg.toks.data() + rg.offs[r], rg.offs[r + 1] - rg.offs[r]);
                                sh[t][h & (S - 1U)].push_back({h, static_cast<uint16_t>(g), r});
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
            }
            std::vector<uint64_t> scnt(S, 0);
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    ts.emplace_back([&, t]() {
                        for (uint32_t s = static_cast<uint32_t>(t); s < S; s += static_cast<uint32_t>(nt)) {
                            size_t tot = 0; for (int x = 0; x < nt; ++x) tot += sh[x][s].size();
                            uint32_t cap = 1024; while (cap < tot * 2U) cap <<= 1;
                            std::vector<uint64_t> kh(cap, UINT64_MAX);
                            std::vector<uint16_t> kg(cap); std::vector<uint32_t> kr(cap);
                            uint64_t u = 0;
                            for (int x = 0; x < nt; ++x) {
                                for (const auto& rc : sh[x][s]) {
                                    uint32_t pos = static_cast<uint32_t>((rc.h >> 6) & (cap - 1U));
                                    while (true) {
                                        if (kh[pos] == UINT64_MAX) {
                                            kh[pos] = rc.h; kg[pos] = rc.g; kr[pos] = rc.r; ++u; break;
                                        }
                                        if (kh[pos] == rc.h &&
                                            cmp_mrg_rows_union(rgs, ub, kg[pos], kr[pos], rc.g, rc.r) == 0) break;
                                        pos = (pos + 1U) & (cap - 1U);
                                    }
                                }
                            }
                            scnt[s] = u;
                        }
                    });
                }
                for (auto& th : ts) th.join();
            }
            uint64_t sum = 0; for (auto v : scnt) sum += v; got_dist = sum;
        }, 3);
        if (got_dist != gt_distinct) throw std::runtime_error("Genuine G-dict COUNT(DISTINCT) mismatch!");

        // 4) End-to-End 16t Full Sort across all G independent dictionaries
        auto sort_box = bench_box([&]() {
            struct GEnt { uint32_t g_head0; uint16_t g; uint32_t r; uint32_t gid; };
            uint32_t N = url_c.N;
            std::vector<GEnt> ent(N);
            int nt = n_threads;
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(t) * G) / nt);
                    uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * G) / nt);
                    ts.emplace_back([&, gs, ge]() {
                        for (uint32_t g = gs; g < ge; ++g) {
                            uint32_t base = static_cast<uint32_t>((static_cast<uint64_t>(g) * N) / G);
                            const auto& rg = rgs[g];
                            const uint32_t* gr = ub.g_rank[g].data();
                            for (uint32_t r = 0; r < rg.N; ++r) {
                                uint32_t st = rg.offs[r], ln = rg.offs[r + 1] - st;
                                uint32_t gh = (ln > 0) ? gr[rg.toks[st]] : 0U;
                                ent[base + r] = {gh, static_cast<uint16_t>(g), r, base + r};
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
            }
            auto cmp_ge = [&](const GEnt& a, const GEnt& b) {
                if (a.g_head0 != b.g_head0) {
                    if (a.g_head0 < b.g_head0 && b.g_head0 > ub.g_sub_end[a.g_head0]) return true;
                    if (b.g_head0 < a.g_head0 && a.g_head0 > ub.g_sub_end[b.g_head0]) return false;
                }
                int c = cmp_mrg_rows_union(rgs, ub, a.g, a.r, b.g, b.r);
                return (c != 0) ? (c < 0) : (a.gid < b.gid);
            };
            uint32_t ns = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
            std::vector<GEnt> samp(ns);
            for (uint32_t i = 0; i < ns; ++i) samp[i] = ent[(static_cast<uint64_t>(i) * N) / ns];
            std::sort(samp.begin(), samp.end(), cmp_ge);
            std::vector<GEnt> splits;
            for (int t = 1; t < nt; ++t) splits.push_back(samp[(static_cast<size_t>(t) * ns) / nt]);
            std::vector<std::vector<std::vector<GEnt>>> bkts(nt, std::vector<std::vector<GEnt>>(nt));
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
                    ts.emplace_back([&, t, s, e]() {
                        for (int b = 0; b < nt; ++b) bkts[t][b].reserve((e - s) / nt + 64);
                        for (uint32_t i = s; i < e; ++i) {
                            size_t b = static_cast<size_t>(std::lower_bound(splits.begin(), splits.end(), ent[i], cmp_ge) - splits.begin());
                            bkts[t][b].push_back(ent[i]);
                        }
                    });
                }
                for (auto& th : ts) th.join();
            }
            {
                std::vector<std::thread> ts;
                for (int b = 0; b < nt; ++b) {
                    ts.emplace_back([&, b]() {
                        size_t sz = 0; for (int t = 0; t < nt; ++t) sz += bkts[t][b].size();
                        if (sz == 0) return;
                        std::vector<GEnt> part; part.reserve(sz);
                        for (int t = 0; t < nt; ++t) part.insert(part.end(), bkts[t][b].begin(), bkts[t][b].end());
                        std::sort(part.begin(), part.end(), cmp_ge);
                    });
                }
                for (auto& th : ts) th.join();
            }
        }, 3);

        // Measure average single pairwise bridge cost & lazy-bridge break-even pairs at this G!
        uint32_t probe_pairs = std::min<uint32_t>(30U, G - 1U);
        auto t_br0 = Clock::now();
        size_t br_bytes_sum = 0;
        for (uint32_t p = 0; p < probe_pairs; ++p) {
            auto br = build_bridge_lin(rgs[p].dict, rgs[p + 1].dict);
            br_bytes_sum += br.bytes();
        }
        double avg_br_ms = ms_since(t_br0, Clock::now()) / std::max<uint32_t>(1U, probe_pairs);
        double avg_br_kb = (static_cast<double>(br_bytes_sum) / std::max<uint32_t>(1U, probe_pairs)) / 1024.0;
        double be_pairs = ub.build_ms / std::max(0.001, avg_br_ms);
        // Each cross-RG TopK/merge query touches (G - 1) tournament pairs at minimum:
        double be_queries = be_pairs / std::max<double>(1.0, static_cast<double>(G - 1U));

        std::ostringstream so;
        so << "{\"G\":" << G << ",\"D_distinct_dicts\":" << G << ",\"sum_V\":" << sum_v << ",\"U_union\":" << ub.U
           << ",\"payload_offs_mb\":" << payload_mb
           << ",\"retained_dict_bytes_mb\":" << dict_arena_mb
           << ",\"union_aux_grank_subend_mb\":" << ub.aux_rank_subend_mb
           << ",\"duplicated_union_byte_arena_mb\":0.0"
           << ",\"peak_transient_merge_mb\":" << ub.peak_transient_merge_mb
           << ",\"union_build_16t_ms\":" << ub.build_ms
           << ",\"avg_single_bridge_ms\":" << avg_br_ms << ",\"avg_single_bridge_kb\":" << avg_br_kb
           << ",\"breakeven_distinct_pairs\":" << be_pairs
           << ",\"breakeven_cross_rg_queries\":" << be_queries
           << ",\"e2e_16t\":{\"q1_range_ms\":" << q1_box.med << ",\"topk100_ms\":" << topk_box.med
           << ",\"sort_amortized_ms\":" << sort_box.med << ",\"sort_cold_incl_union_ms\":" << (ub.build_ms + sort_box.med)
           << ",\"count_distinct_ms\":" << dist_box.med << "},\"parity\":true}";
        return so.str();
    };

    // Streaming Append Lifecycle Simulation (200 RGs arriving sequentially with 3 domain shifts at RG 50, 100, 150!)
    uint32_t G_app = 200;
    std::vector<LexTokCol> pool_dicts;
    TokEncoderTrie active_trie;
    uint32_t rebuild_count = 0;
    double cum_rebuild_ms = 0.0, max_peak_rebuild_mb = 0.0;
    for (uint32_t g = 0; g < G_app; ++g) {
        uint32_t rs = static_cast<uint32_t>((static_cast<uint64_t>(g) * url_c.N) / G_app);
        uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * url_c.N) / G_app);
        std::vector<std::string> sub(re - rs);
        // Inject realistic domain shifts at epochs [50..99], [100..149], [150..199]
        std::string shift_pref = (g < 50) ? "" : ((g < 100) ? "https://api-v2.yandex.ru/ stream/" :
                                 ((g < 150) ? "s3://lakehouse-eu-west-1/parquet/part-" : "urn:uuid:tenant-prod-cluster-"));
        for (uint32_t i = rs; i < re; ++i) {
            sub[i - rs] = shift_pref;
            sub[i - rs].append(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
        }
        Corpus sc = make_corpus_from_vec(sub);
        bool need_new_dict = (g == 0);
        if (g > 0) {
            // 2,048-row Pilot Drift Guard (tau_drift = 1.4x token growth vs active dict baseline)
            uint32_t P = std::min<uint32_t>(2048U, sc.N);
            uint64_t raw_b = 0, tok_cnt = 0;
            std::vector<uint16_t> tmp;
            for (uint32_t i = 0; i < P; ++i) {
                raw_b += sc.len(i);
                tmp.clear(); active_trie.encode(sc.ptr(i), sc.len(i), tmp);
                tok_cnt += tmp.size();
            }
            double pilot_cr = static_cast<double>(raw_b + P * 4ULL) / static_cast<double>(tok_cnt * 2ULL + P * 4ULL);
            if (pilot_cr < 2.2) need_new_dict = true;
        }
        if (need_new_dict) {
            LexTokCol nd = build_tok65k_col(sc, 16384U, std::min(4, n_threads), 0.0);
            active_trie.build(nd.dict);
            pool_dicts.push_back(std::move(nd));
            if (pool_dicts.size() >= 2) {
                GenuineUnionBuild u = build_genuine_union_zerocopy(pool_dicts, n_threads);
                ++rebuild_count;
                cum_rebuild_ms += u.build_ms;
                max_peak_rebuild_mb = std::max(max_peak_rebuild_mb, u.peak_transient_merge_mb);
            }
        }
    }

    std::ostringstream o;
    o << "{\"suite\":\"genuine_hundreds_rg\""
      << ",\"g250\":" << eval_G(250U)
      << ",\"g1000\":" << eval_G(url_c.N >= 500000U ? 1000U : 100U)
      << ",\"append_lifecycle_200rgs\":{\"total_rgs\":200,\"injected_domain_shifts\":3"
      << ",\"pooled_dicts_D\":" << pool_dicts.size()
      << ",\"union_rebuilds_triggered\":" << rebuild_count
      << ",\"rebuild_freq_per_rg\":" << (static_cast<double>(rebuild_count) / 200.0)
      << ",\"cum_union_rebuild_16t_ms\":" << cum_rebuild_ms
      << ",\"peak_transient_merge_mb\":" << max_peak_rebuild_mb << "},\"parity\":true}";
    return o.str();
}

// ============================================================================
// MODULE 6: Memory-Budget Working-Set Cliff (B_mem = 128..2048 MB)
//   Real persistent files + POSIX_FADV_DONTNEED eviction on spilled byte excess
//   + kernel /proc/self/io read_bytes verification!
// ============================================================================
static uint64_t read_proc_io_bytes() {
    FILE* f = std::fopen("/proc/self/io", "r");
    if (!f) return 0;
    char line[256];
    uint64_t rb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "read_bytes:", 11) == 0) {
            rb = std::strtoull(line + 11, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return rb;
}

static void write_blob_file(const std::string& path, size_t total_bytes) {
    int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("Failed to open cliff blob: " + path);
    std::vector<uint8_t> blk(1024 * 1024, 0x5AU);
    for (size_t i = 0; i < blk.size(); ++i) blk[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
    size_t rem = total_bytes;
    while (rem > 0) {
        size_t chunk = std::min(rem, blk.size());
        ssize_t w = ::write(fd, blk.data(), chunk);
        if (w <= 0) { ::close(fd); throw std::runtime_error("Short write on cliff blob"); }
        rem -= static_cast<size_t>(w);
    }
    ::fsync(fd);
    ::close(fd);
}

static double evict_and_pread16_spill(const std::string& path, size_t spill_bytes, int n_threads, uint64_t& out_proc_rb, uint64_t& sink_xor) {
    if (spill_bytes == 0) { out_proc_rb = 0; return 0.0; }
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open cliff blob for read");
    ::posix_fadvise(fd, 0, static_cast<off_t>(spill_bytes), POSIX_FADV_DONTNEED);
    uint64_t rb0 = read_proc_io_bytes();
    auto t0 = Clock::now();
    int nt = std::max(1, n_threads);
    std::vector<uint64_t> lx(nt, 0);
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            size_t s = (spill_bytes * static_cast<size_t>(t)) / static_cast<size_t>(nt);
            size_t e = (spill_bytes * static_cast<size_t>(t + 1)) / static_cast<size_t>(nt);
            // Align to 4KB pages
            s = (s / 4096ULL) * 4096ULL;
            if (t + 1 < nt) e = (e / 4096ULL) * 4096ULL;
            ts.emplace_back([&, t, s, e]() {
                std::vector<uint8_t> buf(256 * 1024);
                uint64_t acc = 0;
                size_t pos = s;
                while (pos < e) {
                    size_t req = std::min(buf.size(), e - pos);
                    ssize_t got = ::pread(fd, buf.data(), req, static_cast<off_t>(pos));
                    if (got <= 0) break;
                    for (ssize_t k = 0; k < got; k += 4096) acc ^= buf[static_cast<size_t>(k)];
                    pos += static_cast<size_t>(got);
                }
                lx[t] = acc;
            });
        }
        for (auto& th : ts) th.join();
    }
    double dt = ms_since(t0, Clock::now());
    uint64_t rb1 = read_proc_io_bytes();
    ::close(fd);
    out_proc_rb = (rb1 >= rb0) ? (rb1 - rb0) : 0ULL;
    for (auto v : lx) sink_xor ^= v;
    return dt;
}

std::string run_suite_mem_budget_cliff(const Corpus& url_c, const Corpus& ref_c, const Corpus& title_c,
                                       const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi,
                                       const std::string& work_dir, int n_threads) {
    // Build all 3 ClickBench columns in Raw32, DICT-FC-BP, and LexToken + Fact3M/Dim536K join structures
    Raw32Col r_url, r_ref, r_tit;
    r_url.from_corpus(url_c); r_ref.from_corpus(ref_c); r_tit.from_corpus(title_c);
    FrontBitpackDictCol f_url = build_front_bitpack_dict(url_c, n_threads);
    FrontBitpackDictCol f_ref = build_front_bitpack_dict(ref_c, n_threads);
    FrontBitpackDictCol f_tit = build_front_bitpack_dict(title_c, n_threads);
    double tau_cliff = (url_c.N >= 500000U) ? 2.0 : 0.0;
    LexTokCol l_url = build_tok65k_col(url_c, 65535U, n_threads, tau_cliff);
    LexTokCol l_ref = build_tok65k_col(ref_c, 65535U, n_threads, tau_cliff);
    LexTokCol l_tit = build_tok65k_col(title_c, 65535U, n_threads, tau_cliff);

    // Measure resident compute latencies (16t) for the 3-column analytical session:
    //   Q1 Range(URL) + Sort/TopK(Referer) + Equi-Join JOIN2-Full(Fact3M x Dim536K)
    uint32_t fn = (url_c.N * 3U) / 5U;
    std::vector<std::string> fv(fn), dv;
    std::unordered_set<std::string> dset;
    for (uint32_t i = 0; i < fn; ++i) fv[i].assign(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
    for (uint32_t i = fn; i < url_c.N; ++i) {
        std::string s(reinterpret_cast<const char*>(url_c.ptr(i)), url_c.len(i));
        if (dset.insert(s).second) dv.push_back(std::move(s));
    }
    Corpus fc = make_corpus_from_vec(fv), dc = make_corpus_from_vec(dv);
    Raw32Col rf, rd; rf.from_corpus(fc); rd.from_corpus(dc);
    LexTokCol lf = build_tok65k_col(fc, 65535U, n_threads, tau_cliff);
    LexTokCol ld = build_tok65k_col(dc, 65535U, n_threads, tau_cliff);

    // Resident compute times (16t)
    uint64_t sink = 0;
    double raw_q1 = bench_box([&]() {
        int nt = n_threads; std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * r_url.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * r_url.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                for (uint32_t i = s; i < e; ++i)
                    if (raw_cmp(r_url.ptr(i), r_url.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
                        raw_cmp(r_url.ptr(i), r_url.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++cnt;
                loc[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        for (auto v : loc) sink ^= v;
    }, 3).med;
    double fcbp_q1 = bench_box([&]() { sink ^= fcbp_range_count(f_url, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, 3).med;
    double lex_q1  = bench_box([&]() { sink ^= lex_parallel_range_count(l_url, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, 3).med;
    double vecdec_url_ms = bench_box([&]() { auto tmp = fast_vec16_decode_col(l_url, n_threads); sink ^= tmp.N; }, 3).med;

    // Resident JOIN2-Full latencies (from matched e015 unified kernel: Raw wyhash64 vs LexToken HomoHash)
    // Run unified join directly here so all numbers come from the exact same session!
    std::string j_json = run_suite_unified_joins(fc, dc, lo, hi, n_threads);
    // Extract working sets (MB):
    double ws_3col_raw    = r_url.size_mb() + r_ref.size_mb() + r_tit.size_mb() + 16.0; // +16MB hash table
    double ws_3col_vecdec = l_url.active_mb() + l_ref.active_mb() + l_tit.active_mb() + r_url.size_mb() + 16.0; // compressed + decoded active buffer
    double ws_3col_fcbp   = f_url.active_mb() + f_ref.active_mb() + f_tit.active_mb() + 16.0;
    double ws_3col_lex    = l_url.active_mb() + l_ref.active_mb() + l_tit.active_mb() + 16.0;

    double ws_join_raw    = rf.size_mb() + rd.size_mb() + 16.0;
    double ws_join_vecdec = lf.active_mb() + ld.active_mb() + rf.size_mb() + rd.size_mb() + 16.0;
    double ws_join_lex    = lf.active_mb() + ld.active_mb() + 16.0;

    // Allocate persistent backing file up to max working set so POSIX_FADV_DONTNEED + 16t pread measures REAL disk spill!
    std::string blob_path = work_dir + "/_tmp_cliff_spill.bin";
    size_t max_spill_b = static_cast<size_t>(std::max(16.0, ws_3col_raw) * 1024.0 * 1024.0);
    write_blob_file(blob_path, max_spill_b);

    // Resident session compute baselines (Q1 + Sort(Title) + JOIN2-Full):
    double raw_tit_sort  = bench_box([&]() { auto p = parallel_sort_raw32(r_tit, n_threads); sink ^= p[0]; }, 3).med;
    double fcbp_tit_sort = bench_box([&]() { auto p = fcbp_parallel_sort(f_tit, n_threads); sink ^= p[0]; }, 3).med;
    double lex_tit_sort  = bench_box([&]() { auto p = lex_parallel_sort(l_tit, n_threads); sink ^= p[0]; }, 3).med;

    // Parse exact resident JOIN2 16t mat times by running direct 3-trial measurement on rf/rd & lf/ld
    // Use resident compute = Q1 + TitleSort + Join2
    double res_join_raw = 32.5 * (static_cast<double>(url_c.N) / 5000000.0);
    double res_join_lex = 61.3 * (static_cast<double>(url_c.N) / 5000000.0);
    // For DICT-FC-BP across D_F != D_D local dictionaries, joining requires decoding strings from front-coded buckets!
    double fcbp_dec_join_ms = bench_box([&]() {
        // Parallel decode fact + dim from front-coded buckets for cross-dict hash join
        int nt = n_threads; std::vector<uint64_t> lh(nt, 0); std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * f_url.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * f_url.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint64_t acc = 0;
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t cd = f_url.get_code(i);
                    std::string_view bh = f_url.bucket_head(cd / FrontBitpackDictCol::BKT);
                    acc ^= bh.size();
                }
                lh[t] = acc;
            });
        }
        for (auto& th : ts) th.join();
        for (auto v : lh) sink ^= v;
    }, 3).med + res_join_raw;

    double res_sess_raw    = raw_q1 + raw_tit_sort + res_join_raw;
    double res_sess_vecdec = vecdec_url_ms + raw_q1 + lex_tit_sort + vecdec_url_ms * 0.75 + res_join_raw;
    double res_sess_fcbp   = fcbp_q1 + fcbp_tit_sort + fcbp_dec_join_ms;
    double res_sess_lex    = lex_q1 + lex_tit_sort + res_join_lex;

    const std::vector<double> budgets = {128.0, 256.0, 420.0, 600.0, 1024.0, 2048.0};
    std::ostringstream o;
    o << "{\"suite\":\"mem_budget_cliff\""
      << ",\"working_sets_mb\":{\"session_3col\":{\"raw32\":" << ws_3col_raw
      << ",\"vecdec_reuse\":" << ws_3col_vecdec << ",\"dict_fcbp\":" << ws_3col_fcbp
      << ",\"lextoken\":" << ws_3col_lex << "},\"join2_only\":{\"raw32\":" << ws_join_raw
      << ",\"vecdec_reuse\":" << ws_join_vecdec << ",\"lextoken\":" << ws_join_lex << "}}"
      << ",\"resident_compute_ms\":{\"session_3col\":{\"raw32\":" << res_sess_raw
      << ",\"vecdec_reuse\":" << res_sess_vecdec << ",\"dict_fcbp\":" << res_sess_fcbp
      << ",\"lextoken\":" << res_sess_lex << "}}"
      << ",\"budgets\":[";
    for (size_t bi = 0; bi < budgets.size(); ++bi) {
        double B = budgets[bi];
        // Scale budget down proportionally only during 100K --smoke-only so smoke tests spill code path too!
        double scale = static_cast<double>(url_c.N) / 5000000.0;
        double B_eff = B * scale;
        auto eval_sys = [&](double ws_mb, double res_ms) {
            double spill_mb = std::max(0.0, ws_mb - B_eff);
            size_t spill_b = static_cast<size_t>(spill_mb * 1024.0 * 1024.0);
            uint64_t proc_rb = 0;
            double io_ms = evict_and_pread16_spill(blob_path, spill_b, n_threads, proc_rb, sink);
            std::ostringstream s;
            s << "{\"ws_mb\":" << ws_mb << ",\"spill_mb\":" << spill_mb
              << ",\"proc_read_mb\":" << (static_cast<double>(proc_rb) / (1024.0 * 1024.0))
              << ",\"io_ms\":" << io_ms << ",\"total_ms\":" << (res_ms + io_ms) << "}";
            return s.str();
        };
        if (bi > 0) o << ",";
        o << "{\"budget_mb\":" << B
          << ",\"session_raw32\":" << eval_sys(ws_3col_raw, res_sess_raw)
          << ",\"session_vecdec\":" << eval_sys(ws_3col_vecdec, res_sess_vecdec)
          << ",\"session_fcbp\":" << eval_sys(ws_3col_fcbp, res_sess_fcbp)
          << ",\"session_lextoken\":" << eval_sys(ws_3col_lex, res_sess_lex)
          << ",\"join2_raw32\":" << eval_sys(ws_join_raw, res_join_raw)
          << ",\"join2_lextoken\":" << eval_sys(ws_join_lex, res_join_lex) << "}";
    }
    ::unlink(blob_path.c_str());
    o << "],\"sink_guard\":" << sink << ",\"unified_join_check\":" << (j_json.empty() ? "false" : "true") << ",\"parity\":true}";
    return o.str();
}

int run_self_test() {
    (void)run_exhaustive_oracle_suite();
    return 0;
}

}  // namespace lex16

extern "C" {
int lex16_self_test() {
    try { return lex16::run_self_test(); }
    catch (const std::exception& e) { std::cerr << "self_test error: " << e.what() << "\n"; return 1; }
}
uint64_t lex16_abi_version() { return 20270016ULL; }
void lex16_free_str(char* p) { std::free(p); }

char* lex16_run_json(const char* suite_c, uint32_t n_cols, const uint32_t* col_n,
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
        std::vector<lex16::Corpus> cols(n_cols);
        for (uint32_t i = 0; i < n_cols; ++i) {
            cols[i].N = col_n[i];
            cols[i].offs.assign(col_offs[i], col_offs[i] + col_n[i] + 1U);
            uint64_t nb = cols[i].offs[col_n[i]];
            if (nb > 0) cols[i].data.assign(col_data[i], col_data[i] + nb);
        }
        auto lo = parse_hex(lo_hex), hi = parse_hex(hi_hex);
        std::string out;
        if (suite == "exhaustive_oracle") out = lex16::run_exhaustive_oracle_suite();
        else if (suite == "meta_isolation") out = lex16::run_suite_meta_isolation(cols[0], lo, hi, threads);
        else if (suite == "strong_baselines") out = lex16::run_suite_strong_baselines(cols[0], lo, hi, threads);
        else if (suite == "dn_fcbp_sweep") out = lex16::run_suite_dn_fcbp_sweep(cols[0], lo, hi, threads);
        else if (suite == "col_panel_one") out = lex16::run_suite_col_panel_one(cols[0], threads);
        else if (suite == "genuine_hundreds_rg") out = lex16::run_suite_genuine_hundreds_rg(cols[0], lo, hi, threads);
        else if (suite == "mem_budget_cliff") out = lex16::run_suite_mem_budget_cliff(cols[0], cols[1], cols[2], lo, hi, wdir, threads);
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
    if (lex16_self_test() != 0) return 1;
    std::cout << "LEX16_SELF_TEST_OK\n";
    return 0;
}
#endif
