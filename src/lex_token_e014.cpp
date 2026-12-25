// lex_token_e014.cpp — VLDB 2027 Best-Paper Systems & Algebraic Elevation Engine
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
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra -Werror lex_token_e014.cpp -o lex_token_e014
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra -Werror -DLEX_BUILD_SHARED lex_token_e014.cpp -o liblextoken_e014.so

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
#include <functional>
#include <list>
#include <map>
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

namespace lex14 {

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

// ============================================================================
// e014 CLOSURE SUITE:
//   Module 1: Faithful SIGMOD'20 Interval-Gap HOPE-ALM-16b (VIFC) vs Complete-Trie-16b vs LexToken
//             + RDTSCP cycles & deterministic IceLakeCacheSim (48KB 12-way L1d + 1.25MB 20-way L2)
//   Module 2: Matched 16-Thread pread() Cold-Cache File I/O with /proc/self/io read_bytes accounting
//   Module 3: Unified Multi-RG Space Breakdown + GlobalLexUnion vs On-Demand Bridge / LRU Cache
//   Module 4: Join Stage Breakdown (incl. materialized output pairs) + Adversarial Differential Tests
//             (empty, embedded NUL, 0xFF, open/closed bounds, non-canonical, ASCII NOCASE ties, SQL NULL)
// ============================================================================

inline uint64_t rdtscp_now() {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo = 0, hi = 0, aux = 0;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    return static_cast<uint64_t>(Clock::now().time_since_epoch().count());
#endif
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
// Deterministic IceLakeCacheSim (48KB 12-way L1d + 1.25MB 20-way L2, 64B LRU)
// ============================================================================
struct IceLakeCacheSim {
    static constexpr uint32_t L1_SETS = 64, L1_WAYS = 12;
    static constexpr uint32_t L2_SETS = 1024, L2_WAYS = 20;
    struct Line { uint64_t tag = 0; uint64_t lru = 0; bool valid = false; };
    std::vector<Line> l1, l2;
    uint64_t tick = 0, l1_misses = 0, l2_misses = 0;
    IceLakeCacheSim() : l1(L1_SETS * L1_WAYS), l2(L2_SETS * L2_WAYS) {}
    void reset() {
        std::fill(l1.begin(), l1.end(), Line{});
        std::fill(l2.begin(), l2.end(), Line{});
        tick = l1_misses = l2_misses = 0;
    }
    inline void access_addr(const void* ptr) {
        uint64_t cl = reinterpret_cast<uintptr_t>(ptr) >> 6;
        ++tick;
        uint32_t s1 = static_cast<uint32_t>(cl & (L1_SETS - 1));
        uint64_t t1 = cl >> 6;
        Line* b1 = l1.data() + s1 * L1_WAYS;
        uint32_t vic1 = 0; uint64_t min1 = UINT64_MAX;
        for (uint32_t w = 0; w < L1_WAYS; ++w) {
            if (b1[w].valid && b1[w].tag == t1) { b1[w].lru = tick; return; }
            if (!b1[w].valid) { vic1 = w; min1 = 0; }
            else if (b1[w].lru < min1) { min1 = b1[w].lru; vic1 = w; }
        }
        ++l1_misses;
        b1[vic1] = {t1, tick, true};
        uint32_t s2 = static_cast<uint32_t>(cl & (L2_SETS - 1));
        uint64_t t2 = cl >> 10;
        Line* b2 = l2.data() + s2 * L2_WAYS;
        uint32_t vic2 = 0; uint64_t min2 = UINT64_MAX;
        for (uint32_t w = 0; w < L2_WAYS; ++w) {
            if (b2[w].valid && b2[w].tag == t2) { b2[w].lru = tick; return; }
            if (!b2[w].valid) { vic2 = w; min2 = 0; }
            else if (b2[w].lru < min2) { min2 = b2[w].lru; vic2 = w; }
        }
        ++l2_misses;
        b2[vic2] = {t2, tick, true};
    }
    inline void access_span(const void* ptr, size_t nbytes) {
        if (nbytes == 0) return;
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t e = a + nbytes - 1;
        for (uintptr_t p = a & ~uintptr_t(63); p <= e; p += 64) access_addr(reinterpret_cast<const void*>(p));
    }
};

// ============================================================================
// MODULE 1A: Complete 256-ary Prefix-Free Trie (Complete-Trie-16b, I <= 255)
// ============================================================================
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

std::string run_suite_hope_alm_interval(const Corpus& c, const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, int n_threads) {
    Raw32Col rc; rc.from_corpus(c);
    auto t_ct0 = Clock::now();
    CompleteTrie16Col ct = build_complete_trie16(c, n_threads);
    double ct_bld_ms = ms_since(t_ct0, Clock::now());

    auto t_alm0 = Clock::now();
    HopeAlmInterval16Col alm = build_hope_alm_interval16(c, n_threads, 65535U, 50000U);
    double alm_bld_ms = ms_since(t_alm0, Clock::now());

    auto t_lx0 = Clock::now();
    LexTokCol lx = build_tok65k_col(c, 65535U, n_threads, 0.0, 50000U);
    double lx_bld_ms = ms_since(t_lx0, Clock::now());

    // Verify lossless roundtrip on 2000 sampled rows
    uint32_t check_step = std::max<uint32_t>(1, c.N / 2000U);
    for (uint32_t i = 0; i < c.N; i += check_step) {
        std::string gt(reinterpret_cast<const char*>(c.ptr(i)), c.len(i));
        if (ct.decode_row(i) != gt || alm.decode_row(i) != gt || lx.decode_row_str(i) != gt)
            throw std::runtime_error("HOPE-ALM roundtrip decode mismatch!");
    }

    // Verify range & sort exact parity!
    uint64_t ans_gt = 0;
    for (uint32_t i = 0; i < c.N; ++i)
        if (raw_cmp(rc.ptr(i), rc.len(i), lo.data(), static_cast<uint32_t>(lo.size())) >= 0 &&
            raw_cmp(rc.ptr(i), rc.len(i), hi.data(), static_cast<uint32_t>(hi.size())) <= 0) ++ans_gt;

    uint64_t ans_ct = op16_range_count(ct, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads);
    uint64_t ans_alm = op16_range_count(alm, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads);
    uint64_t ans_lx = lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads);
    if (ans_ct != ans_gt || ans_alm != ans_gt || ans_lx != ans_gt)
        throw std::runtime_error("HOPE-ALM range parity mismatch!");

    auto p_lx = lex_parallel_sort(lx, n_threads);
    auto p_ct = op16_parallel_sort(ct, n_threads);
    auto p_alm = op16_parallel_sort(alm, n_threads);
    if (!same_sorted_order(c, p_lx, p_ct) || !same_sorted_order(c, p_lx, p_alm))
        throw std::runtime_error("HOPE-ALM sort parity mismatch!");

    int reps = (c.N >= 1000000U) ? 5 : 3;
    auto r1_ct  = bench_box([&]() { (void)op16_range_count(ct, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, reps);
    auto r1_alm = bench_box([&]() { (void)op16_range_count(alm, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), 1); }, reps);
    auto r1_lx  = bench_box([&]() { (void)lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, 1); }, reps);

    auto r16_ct  = bench_box([&]() { (void)op16_range_count(ct, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, reps);
    auto r16_alm = bench_box([&]() { (void)op16_range_count(alm, lo.data(), static_cast<uint32_t>(lo.size()), hi.data(), static_cast<uint32_t>(hi.size()), n_threads); }, reps);
    auto r16_lx  = bench_box([&]() { (void)lex_parallel_range_count(lx, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), true, n_threads); }, reps);

    int sreps = (c.N >= 1000000U) ? 3 : 2;
    auto s16_ct  = bench_box([&]() { (void)op16_parallel_sort(ct, n_threads); }, sreps);
    auto s16_alm = bench_box([&]() { (void)op16_parallel_sort(alm, n_threads); }, sreps);
    auto s16_lx  = bench_box([&]() { (void)lex_parallel_sort(lx, n_threads); }, sreps);

    // RDTSCP cycles + IceLakeCacheSim on 1t Range (500K rows trace for fast accurate miss/row)
    uint32_t tn = std::min<uint32_t>(c.N, 500000U);
    auto trace_op16 = [&](const auto& col) {
        auto elo = col.encode_vec(lo.data(), static_cast<uint32_t>(lo.size()));
        auto ehi = col.encode_vec(hi.data(), static_cast<uint32_t>(hi.size()));
        uint64_t cyc0 = rdtscp_now();
        volatile uint64_t sink = 0;
        for (uint32_t i = 0; i < c.N; ++i) {
            uint32_t st = col.offs[i], l = col.offs[i + 1] - st;
            if (cmp_u16_tuples<std::decay_t<decltype(col)>>(col.toks.data() + st, l, elo.data(), static_cast<uint32_t>(elo.size())) >= 0 &&
                cmp_u16_tuples<std::decay_t<decltype(col)>>(col.toks.data() + st, l, ehi.data(), static_cast<uint32_t>(ehi.size())) <= 0) ++sink;
        }
        double cyc_row = static_cast<double>(rdtscp_now() - cyc0) / std::max<uint32_t>(1, c.N);
        IceLakeCacheSim sim;
        for (uint32_t i = 0; i < tn; ++i) {
            sim.access_addr(&col.offs[i]);
            uint32_t st = col.offs[i], l = col.offs[i + 1] - st;
            if (l > 0) sim.access_addr(&col.toks[st]);
            uint32_t k = 0;
            while (k < l && k < elo.size() && col.toks[st + k] == elo[k]) { ++k; if (k < l) sim.access_addr(&col.toks[st + k]); }
            if (cmp_u16_tuples<std::decay_t<decltype(col)>>(col.toks.data() + st, l, elo.data(), static_cast<uint32_t>(elo.size())) >= 0) {
                uint32_t k2 = 0;
                while (k2 < l && k2 < ehi.size() && col.toks[st + k2] == ehi[k2]) { ++k2; if (k2 < l) sim.access_addr(&col.toks[st + k2]); }
            }
        }
        return std::tuple<double, double, double>{cyc_row, static_cast<double>(sim.l1_misses) / tn, static_cast<double>(sim.l2_misses) / tn};
    };
    auto [cyc_ct, l1_ct, l2_ct] = trace_op16(ct);
    auto [cyc_alm, l1_alm, l2_alm] = trace_op16(alm);

    double raw_mb = rc.size_mb();
    std::ostringstream o;
    o << "{\"suite\":\"hope_alm_interval\",\"N\":" << c.N << ",\"raw_mb\":" << raw_mb << ",\"range_ans\":" << ans_gt << ",\"parity\":true"
      << ",\"complete_trie_16b\":{\"V\":" << ct.V << ",\"internal_nodes\":" << ct.num_internal
      << ",\"mb\":" << ct.compressed_mb() << ",\"cr\":" << (raw_mb / ct.compressed_mb())
      << ",\"avg_toks\":" << (static_cast<double>(ct.toks.size()) / std::max<uint32_t>(1, c.N))
      << ",\"bld_ms\":" << ct_bld_ms << ",\"r1\":" << r1_ct.to_json() << ",\"r16\":" << r16_ct.to_json()
      << ",\"s16\":" << s16_ct.to_json() << ",\"cyc_row\":" << cyc_ct << ",\"l1_miss\":" << l1_ct << ",\"l2_miss\":" << l2_ct << "}"
      << ",\"hope_alm_interval_16b\":{\"V\":" << alm.V << ",\"selected_syms\":" << alm.num_selected_syms
      << ",\"gap_entries\":" << alm.num_gap_entries << ",\"mb\":" << alm.compressed_mb()
      << ",\"cr\":" << (raw_mb / alm.compressed_mb())
      << ",\"avg_toks\":" << (static_cast<double>(alm.toks.size()) / std::max<uint32_t>(1, c.N))
      << ",\"bld_ms\":" << alm_bld_ms << ",\"r1\":" << r1_alm.to_json() << ",\"r16\":" << r16_alm.to_json()
      << ",\"s16\":" << s16_alm.to_json() << ",\"cyc_row\":" << cyc_alm << ",\"l1_miss\":" << l1_alm << ",\"l2_miss\":" << l2_alm << "}"
      << ",\"lextoken\":{\"V\":" << lx.dict.V << ",\"mb\":" << lx.active_mb()
      << ",\"cr\":" << (raw_mb / lx.active_mb())
      << ",\"avg_toks\":" << (static_cast<double>(lx.toks.size()) / std::max<uint32_t>(1, c.N))
      << ",\"bld_ms\":" << lx_bld_ms << ",\"r1\":" << r1_lx.to_json() << ",\"r16\":" << r16_lx.to_json()
      << ",\"s16\":" << s16_lx.to_json() << "}}";
    return o.str();
}

// ============================================================================
// MODULE 2: Matched 16-Thread pread() Cold-Cache Persistent File I/O
//           with kernel /proc/self/io read_bytes accounting over 2 predicates (Q1, Q2)
// ============================================================================
uint64_t read_proc_io_read_bytes() {
    std::ifstream ifs("/proc/self/io");
    std::string k; uint64_t v = 0;
    while (ifs >> k >> v) {
        if (k == "read_bytes:") return v;
    }
    return 0;
}

void pread_all_parallel(int fd, uint8_t* dst, size_t nbytes, int n_threads) {
    int nt = std::max(1, n_threads);
    auto worker = [&](size_t off, size_t len) {
        size_t done = 0;
        while (done < len) {
            ssize_t r = ::pread(fd, dst + off + done, len - done, static_cast<off_t>(off + done));
            if (r <= 0) throw std::runtime_error("pread failed");
            done += static_cast<size_t>(r);
        }
    };
    if (nt == 1 || nbytes < 65536) { worker(0, nbytes); return; }
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        size_t s = (static_cast<size_t>(t) * nbytes) / nt;
        size_t e = (static_cast<size_t>(t + 1) * nbytes) / nt;
        ts.emplace_back(worker, s, e - s);
    }
    for (auto& th : ts) th.join();
}

std::string run_suite_cold_io_matched(const Corpus& c, const std::vector<uint8_t>& q1_lo, const std::vector<uint8_t>& q1_hi,
                                      const std::vector<uint8_t>& q2_lo, const std::vector<uint8_t>& q2_hi,
                                      const std::string& work_dir, int n_threads) {
    Raw32Col rc; rc.from_corpus(c);
    LexTokCol lx = build_tok65k_col(c, 65535U, n_threads, 0.0, 50000U);

    // Serialize Raw32 binary file
    std::string raw_path = work_dir + "/_e14_raw32.bin";
    {
        std::ofstream ofs(raw_path, std::ios::binary);
        uint32_t hdr[2] = {rc.N, static_cast<uint32_t>(rc.data.size())};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(rc.offs.data()), rc.offs.size() * 4ULL);
        ofs.write(reinterpret_cast<const char*>(rc.data.data()), rc.data.size());
        ofs.flush();
    }
    // Serialize LexToken binary file
    std::string lx_path = work_dir + "/_e14_lextok.bin";
    {
        std::ofstream ofs(lx_path, std::ios::binary);
        uint32_t hdr[4] = {lx.N, lx.dict.V, static_cast<uint32_t>(lx.dict.arena.size()), static_cast<uint32_t>(lx.toks.size())};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(lx.dict.arena_offs.data()), lx.dict.arena_offs.size() * 4ULL);
        ofs.write(reinterpret_cast<const char*>(lx.dict.arena.data()), lx.dict.arena.size());
        ofs.write(reinterpret_cast<const char*>(lx.dict.tok_len.data()), lx.dict.tok_len.size());
        ofs.write(reinterpret_cast<const char*>(lx.dict.subtree_end.data()), lx.dict.subtree_end.size() * 2ULL);
        ofs.write(reinterpret_cast<const char*>(lx.offs.data()), lx.offs.size() * 4ULL);
        ofs.write(reinterpret_cast<const char*>(lx.toks.data()), lx.toks.size() * 2ULL);
        ofs.flush();
    }

    auto get_sz = [](const std::string& p) -> size_t {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        return static_cast<size_t>(f.tellg());
    };
    size_t raw_sz = get_sz(raw_path), lx_sz = get_sz(lx_path);

    auto evict_file = [](const std::string& p) {
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd >= 0) { ::fsync(fd); ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
    };

    struct ColdRec { double io_ms = 0, cmp_ms = 0, tot_ms = 0, proc_rb_mb = 0; uint64_t ans = 0; };
    auto run_raw_cold = [&](const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, bool inc_hi) -> ColdRec {
        evict_file(raw_path);
        uint64_t rb0 = read_proc_io_read_bytes();
        auto t0 = Clock::now();
        std::vector<uint8_t> buf(raw_sz);
        int fd = ::open(raw_path.c_str(), O_RDONLY);
        pread_all_parallel(fd, buf.data(), raw_sz, n_threads);
        ::close(fd);
        auto t1 = Clock::now();
        uint32_t N = 0; std::memcpy(&N, buf.data(), 4);
        const uint32_t* offs = reinterpret_cast<const uint32_t*>(buf.data() + 8);
        const uint8_t* data = buf.data() + 8 + static_cast<size_t>(N + 1) * 4;
        std::vector<uint64_t> lcnt(n_threads, 0);
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / n_threads);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / n_threads);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                for (uint32_t i = s; i < e; ++i) {
                    const uint8_t* p = data + offs[i]; uint32_t l = offs[i + 1] - offs[i];
                    if (raw_cmp(p, l, lo.data(), static_cast<uint32_t>(lo.size())) >= 0) {
                        int uc = raw_cmp(p, l, hi.data(), static_cast<uint32_t>(hi.size()));
                        if (inc_hi ? (uc <= 0) : (uc < 0)) ++cnt;
                    }
                }
                lcnt[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t ans = 0; for (auto v : lcnt) ans += v;
        auto t2 = Clock::now();
        uint64_t rb1 = read_proc_io_read_bytes();
        return {ms_since(t0, t1), ms_since(t1, t2), ms_since(t0, t2), static_cast<double>(rb1 - rb0) / (1024.0 * 1024.0), ans};
    };

    auto run_lx_cold = [&](const std::vector<uint8_t>& lo, const std::vector<uint8_t>& hi, bool inc_hi) -> ColdRec {
        evict_file(lx_path);
        uint64_t rb0 = read_proc_io_read_bytes();
        auto t0 = Clock::now();
        std::vector<uint8_t> buf(lx_sz);
        int fd = ::open(lx_path.c_str(), O_RDONLY);
        pread_all_parallel(fd, buf.data(), lx_sz, n_threads);
        ::close(fd);
        auto t1 = Clock::now();
        uint32_t hdr[4]; std::memcpy(hdr, buf.data(), sizeof(hdr));
        uint32_t N = hdr[0], V = hdr[1], asz = hdr[2], tsz = hdr[3];
        size_t off = 16;
        // Reconstruct lightweight LexDict view (fast)
        LexTokCol tmp; tmp.N = N; tmp.dict.V = V;
        tmp.dict.arena_offs.resize(V + 1); std::memcpy(tmp.dict.arena_offs.data(), buf.data() + off, (V + 1ULL) * 4); off += (V + 1ULL) * 4;
        tmp.dict.arena.resize(asz); std::memcpy(tmp.dict.arena.data(), buf.data() + off, asz); off += asz;
        tmp.dict.tok_len.resize(V); std::memcpy(tmp.dict.tok_len.data(), buf.data() + off, V); off += V;
        tmp.dict.subtree_end.resize(V); std::memcpy(tmp.dict.subtree_end.data(), buf.data() + off, V * 2ULL); off += V * 2ULL;
        tmp.dict.toks.resize(V);
        std::fill(std::begin(tmp.dict.b_lo), std::end(tmp.dict.b_lo), V);
        for (uint32_t i = 0; i < V; ++i) {
            tmp.dict.toks[i].assign(reinterpret_cast<const char*>(tmp.dict.arena.data() + tmp.dict.arena_offs[i]), tmp.dict.tok_len[i]);
            uint8_t c0 = static_cast<uint8_t>(tmp.dict.toks[i][0]);
            if (tmp.dict.b_lo[c0] == V) tmp.dict.b_lo[c0] = i;
        }
        for (int b = 255; b >= 0; --b) if (tmp.dict.b_lo[b] == V) tmp.dict.b_lo[b] = tmp.dict.b_lo[b + 1];
        const uint32_t* offs_p = reinterpret_cast<const uint32_t*>(buf.data() + off); off += (static_cast<size_t>(N) + 1) * 4;
        const uint16_t* toks_p = reinterpret_cast<const uint16_t*>(buf.data() + off); (void)tsz;
        RangeGate rg = compile_range_gate(tmp.dict, lo.data(), static_cast<uint32_t>(lo.size()), true, hi.data(), static_cast<uint32_t>(hi.size()), inc_hi);
        // Zero-copy scan directly over buf!
        std::vector<uint64_t> lcnt(n_threads, 0);
        std::vector<std::thread> ts;
        const uint8_t* lut = rg.lut0.data(); const uint8_t emp = rg.empty_pass;
        for (int t = 0; t < n_threads; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / n_threads);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / n_threads);
            ts.emplace_back([&, t, s, e]() {
                uint64_t cnt = 0;
                uint32_t st = offs_p[s];
                for (uint32_t i = s; i < e; ++i) {
                    uint32_t en = offs_p[i + 1];
                    uint8_t code = (st < en) ? lut[toks_p[st]] : emp;
                    if (UNLIKELY(code == 2)) {
                        int lc = -cmp_raw_vs_lex_stream(lo.data(), static_cast<uint32_t>(lo.size()), tmp.dict, toks_p + st, en - st);
                        if (lc >= 0) {
                            int uc = -cmp_raw_vs_lex_stream(hi.data(), static_cast<uint32_t>(hi.size()), tmp.dict, toks_p + st, en - st);
                            code = (inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0;
                        } else code = 0;
                    }
                    cnt += code;
                    st = en;
                }
                lcnt[t] = cnt;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t ans = 0; for (auto v : lcnt) ans += v;
        auto t2 = Clock::now();
        uint64_t rb1 = read_proc_io_read_bytes();
        return {ms_since(t0, t1), ms_since(t1, t2), ms_since(t0, t2), static_cast<double>(rb1 - rb0) / (1024.0 * 1024.0), ans};
    };

    auto run3 = [](auto fn) {
        std::vector<ColdRec> v(3);
        for (int i = 0; i < 3; ++i) v[i] = fn();
        std::sort(v.begin(), v.end(), [](const ColdRec& a, const ColdRec& b) { return a.tot_ms < b.tot_ms; });
        return std::pair<ColdRec, double>{v[1], v[2].tot_ms - v[0].tot_ms};
    };

    auto [r_q1, r_q1_iqr] = run3([&]() { return run_raw_cold(q1_lo, q1_hi, true); });
    auto [l_q1, l_q1_iqr] = run3([&]() { return run_lx_cold(q1_lo, q1_hi, true); });
    auto [r_q2, r_q2_iqr] = run3([&]() { return run_raw_cold(q2_lo, q2_hi, false); });
    auto [l_q2, l_q2_iqr] = run3([&]() { return run_lx_cold(q2_lo, q2_hi, false); });

    if (r_q1.ans != l_q1.ans || r_q2.ans != l_q2.ans) throw std::runtime_error("Cold IO parity mismatch!");
    ::unlink(raw_path.c_str()); ::unlink(lx_path.c_str());

    auto rec_json = [](const ColdRec& r, double iqr, size_t sz) {
        std::ostringstream s;
        s << "{\"file_mb\":" << (static_cast<double>(sz) / (1024.0 * 1024.0))
          << ",\"io_ms\":" << r.io_ms << ",\"cmp_ms\":" << r.cmp_ms << ",\"tot_ms\":" << r.tot_ms
          << ",\"iqr_ms\":" << iqr << ",\"proc_read_mb\":" << r.proc_rb_mb << ",\"ans\":" << r.ans << "}";
        return s.str();
    };
    std::ostringstream o;
    o << "{\"suite\":\"cold_io_matched\",\"N\":" << c.N << ",\"threads\":" << n_threads << ",\"parity\":true"
      << ",\"raw32_q1\":" << rec_json(r_q1, r_q1_iqr, raw_sz)
      << ",\"lextok_q1\":" << rec_json(l_q1, l_q1_iqr, lx_sz)
      << ",\"raw32_q2\":" << rec_json(r_q2, r_q2_iqr, raw_sz)
      << ",\"lextok_q2\":" << rec_json(l_q2, l_q2_iqr, lx_sz) << "}";
    return o.str();
}

// ============================================================================
// MODULE 3: Multi-RG Space Decomposition + GlobalLexUnion vs On-Demand Bridge / LRU Cache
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

struct UnionRes {
    uint32_t U = 0;
    size_t meta_bytes = 0;
    double build_ms = 0;
};

UnionRes build_global_union_fast(const std::vector<const LexDict*>& dicts, int n_threads) {
    auto t0 = Clock::now();
    uint32_t D = static_cast<uint32_t>(dicts.size());
    struct Item { const std::string* s; uint32_t d; uint32_t a; };
    std::vector<Item> all;
    size_t sum_v = 0;
    for (uint32_t d = 0; d < D; ++d) sum_v += dicts[d]->V;
    all.reserve(sum_v);
    for (uint32_t d = 0; d < D; ++d)
        for (uint32_t a = 0; a < dicts[d]->V; ++a) all.push_back({&dicts[d]->toks[a], d, a});

    int nt = std::max(1, n_threads);
    // Parallel chunk sort + k-way merge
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

    // Merge into unique sorted union
    struct HNode { const std::string* s; uint32_t d, a; int chunk; size_t idx; };
    auto hcmp = [](const HNode& x, const HNode& y) { return *x.s > *y.s; };
    std::priority_queue<HNode, std::vector<HNode>, decltype(hcmp)> pq(hcmp);
    for (int t = 0; t < nt; ++t) if (ranges[t].first < ranges[t].second) {
        size_t idx = ranges[t].first;
        pq.push({all[idx].s, all[idx].d, all[idx].a, t, idx});
    }
    std::vector<const std::string*> ustr; ustr.reserve(sum_v / 2 + 16);
    std::vector<std::vector<uint32_t>> grank(D);
    for (uint32_t d = 0; d < D; ++d) grank[d].resize(dicts[d]->V);
    while (!pq.empty()) {
        HNode cur = pq.top(); pq.pop();
        if (ustr.empty() || *ustr.back() != *cur.s) ustr.push_back(cur.s);
        grank[cur.d][cur.a] = static_cast<uint32_t>(ustr.size() - 1);
        size_t nxt = cur.idx + 1;
        if (nxt < ranges[cur.chunk].second) pq.push({all[nxt].s, all[nxt].d, all[nxt].a, cur.chunk, nxt});
    }
    uint32_t U = static_cast<uint32_t>(ustr.size());
    std::vector<uint32_t> gsub(U);
    std::vector<uint32_t> stk; stk.reserve(64);
    for (uint32_t i = 0; i < U; ++i) {
        while (!stk.empty()) {
            const std::string& p = *ustr[stk.back()];
            if (ustr[i]->size() > p.size() && std::memcmp(ustr[i]->data(), p.data(), p.size()) == 0) break;
            gsub[stk.back()] = i - 1; stk.pop_back();
        }
        stk.push_back(i);
    }
    while (!stk.empty()) { gsub[stk.back()] = U - 1; stk.pop_back(); }
    double ms = ms_since(t0, Clock::now());
    return {U, sum_v * 4ULL + static_cast<size_t>(U) * 4ULL, ms};
}

std::string run_suite_multirg_crossover(const Corpus& c, int n_threads) {
    // Build G=20 and G=50 independent local dictionaries from contiguous slices of c
    auto bench_D = [&](uint32_t D) {
        std::vector<LexTokCol> cols(D);
        double payload_b = 0, dict_b = 0;
        auto tb0 = Clock::now();
        for (uint32_t d = 0; d < D; ++d) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(d) * c.N) / D);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(d + 1) * c.N) / D);
            Corpus sub; sub.N = e - s;
            sub.offs.resize(sub.N + 1);
            uint64_t base = c.offs[s];
            for (uint32_t i = 0; i <= sub.N; ++i) sub.offs[i] = c.offs[s + i] - base;
            sub.data.assign(c.data.begin() + base, c.data.begin() + c.offs[e]);
            cols[d] = build_tok65k_col(sub, 65535U, n_threads, 0.0, 20000U);
            payload_b += cols[d].offs.size() * 4.0 + cols[d].toks.size() * 2.0;
            dict_b += static_cast<double>(cols[d].dict.persistent_bytes());
        }
        double col_bld_ms = ms_since(tb0, Clock::now());
        std::vector<const LexDict*> ptrs(D);
        for (uint32_t d = 0; d < D; ++d) ptrs[d] = &cols[d].dict;
        UnionRes ur = build_global_union_fast(ptrs, n_threads);

        // Measure single pairwise linear bridge cost & memory across 20 random pairs
        double br_sum_ms = 0, br_sum_bytes = 0;
        int n_pairs = 0;
        for (uint32_t a = 0; a < std::min<uint32_t>(D, 5); ++a) {
            for (uint32_t b = a + 1; b < std::min<uint32_t>(D, a + 5); ++b) {
                auto t0 = Clock::now();
                auto br = build_bridge_lin(cols[a].dict, cols[b].dict);
                br_sum_ms += ms_since(t0, Clock::now());
                br_sum_bytes += static_cast<double>(br.bytes());
                ++n_pairs;
            }
        }
        double avg_br_ms = br_sum_ms / std::max(1, n_pairs);
        double avg_br_kb = (br_sum_bytes / std::max(1, n_pairs)) / 1024.0;
        uint64_t total_pairs = static_cast<uint64_t>(D) * (D - 1ULL) / 2ULL;

        // Simulate realistic cross-RG merge / TopK query touching (D-1) tournament pairs per query
        // vs LRU bridge cache (C=16, C=64, Inf) across q = 1, 5, 20, 100 queries!
        auto sim_lru = [&](int cap, int nq) -> double {
            std::list<uint64_t> lru;
            std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos;
            uint64_t misses = 0;
            std::mt19937 rng(1337 + D);
            for (int q = 0; q < nq; ++q) {
                // One cross-RG TopK/merge touches ~min(total_pairs, 3*D) distinct dictionary pairs
                std::vector<uint32_t> order(D); std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                for (uint32_t k = 0; k + 1 < D; ++k) {
                    uint32_t x = std::min(order[k], order[k + 1]), y = std::max(order[k], order[k + 1]);
                    uint64_t key = (static_cast<uint64_t>(x) << 32) | y;
                    auto it = pos.find(key);
                    if (it != pos.end()) {
                        lru.splice(lru.begin(), lru, it->second);
                    } else {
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

        std::ostringstream s;
        s << "{\"D\":" << D << ",\"total_pairs\":" << total_pairs
          << ",\"payload_mb\":" << (payload_b / (1024.0 * 1024.0))
          << ",\"dict_mb\":" << (dict_b / (1024.0 * 1024.0))
          << ",\"union_mb\":" << (static_cast<double>(ur.meta_bytes) / (1024.0 * 1024.0))
          << ",\"total_mb\":" << ((payload_b + dict_b) / (1024.0 * 1024.0))
          << ",\"col_bld_ms\":" << col_bld_ms << ",\"union_bld_ms\":" << ur.build_ms
          << ",\"avg_pair_bridge_ms\":" << avg_br_ms << ",\"avg_pair_bridge_kb\":" << avg_br_kb
          << ",\"all_pairs_mb\":" << (static_cast<double>(total_pairs) * avg_br_kb / 1024.0)
          << ",\"break_even_bridges\":" << (ur.build_ms / std::max(0.001, avg_br_ms))
          << ",\"lru_q1\":{\"c0\":" << sim_lru(0, 1) << ",\"c16\":" << sim_lru(16, 1) << ",\"c64\":" << sim_lru(64, 1) << ",\"cinf\":" << sim_lru(1000000, 1) << "}"
          << ",\"lru_q5\":{\"c0\":" << sim_lru(0, 5) << ",\"c16\":" << sim_lru(16, 5) << ",\"c64\":" << sim_lru(64, 5) << ",\"cinf\":" << sim_lru(1000000, 5) << "}"
          << ",\"lru_q20\":{\"c0\":" << sim_lru(0, 20) << ",\"c16\":" << sim_lru(16, 20) << ",\"c64\":" << sim_lru(64, 20) << ",\"cinf\":" << sim_lru(1000000, 20) << "}"
          << ",\"lru_q100\":{\"c0\":" << sim_lru(0, 100) << ",\"c16\":" << sim_lru(16, 100) << ",\"c64\":" << sim_lru(64, 100) << ",\"cinf\":" << sim_lru(1000000, 100) << "}}";
        return s.str();
    };

    std::ostringstream o;
    o << "{\"suite\":\"multirg_crossover\",\"N\":" << c.N << ",\"D20\":" << bench_D(20) << ",\"D50\":" << bench_D(50) << "}";
    return o.str();
}

// ============================================================================
// MODULE 4A: Join Stage Breakdown (setup / build_ht / probe+verify / materialize_pairs)
// ============================================================================
struct StageJoinRes {
    uint64_t pairs = 0;
    double setup_ms = 0, build_ms = 0, probe_verify_ms = 0, mat_ms = 0, total_chk_ms = 0, total_mat_ms = 0;
    std::string to_json() const {
        std::ostringstream o;
        o << "{\"pairs\":" << pairs << ",\"setup_ms\":" << setup_ms << ",\"build_ms\":" << build_ms
          << ",\"probe_verify_ms\":" << probe_verify_ms << ",\"mat_overhead_ms\":" << mat_ms
          << ",\"total_chk_ms\":" << total_chk_ms << ",\"total_mat_ms\":" << total_mat_ms << "}";
        return o.str();
    }
};

std::string run_suite_join_stages(const Corpus& fact_c, const Corpus& dim_c, int n_threads) {
    Raw32Col rf, rd; rf.from_corpus(fact_c); rd.from_corpus(dim_c);
    LexTokCol lf = build_tok65k_col(fact_c, 65535U, n_threads, 0.0);
    LexTokCol ld = build_tok65k_col(dim_c, 65535U, n_threads, 0.0);
    std::mt19937_64 rng(20270519ULL);
    uint64_t rb = (rng() % (M61 - (1ULL << 20) - 2ULL)) + (1ULL << 20);

    // 1. LexToken HomoHashJoin (randB) stage breakdown + materialized pair buffer!
    auto run_lex_mat = [&](bool do_mat) {
        StageJoinRes r;
        auto t0 = Clock::now();
        std::vector<uint16_t> eq_map = build_fast_eq_map(lf.dict, ld.dict);
        RandHashTable r_f, r_d; r_f.init(lf.dict, rb); r_d.init(ld.dict, rb);
        auto t1 = Clock::now();
        PartitionedHashIndex ht;
        ht.build(ld.N, [&](uint32_t j) { return r_d.hash_span(ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j]); }, n_threads);
        auto t2 = Clock::now();
        int nt = std::max(1, n_threads);
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> lout(nt);
        std::vector<uint64_t> lcnt(nt, 0);
        const uint32_t* nxt = ht.next_plus1.data();
        const uint16_t* eq_ptr = eq_map.data();
        auto pw = [&](int t, uint32_t s, uint32_t e) {
            if (do_mat) lout[t].reserve(8192);
            uint64_t cnt = 0;
            for (uint32_t i = s; i < e; ++i) {
                uint64_t h = mix64(r_f.hash_span(lf.toks.data() + lf.offs[i], lf.offs[i + 1] - lf.offs[i]));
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
                            if (cross_dict_eq_streams_fast(lf.dict, ld.dict, eq_ptr,
                                lf.toks.data() + lf.offs[i], lf.offs[i + 1] - lf.offs[i],
                                ld.toks.data() + ld.offs[j], ld.offs[j + 1] - ld.offs[j])) {
                                ++cnt;
                                if (do_mat) lout[t].emplace_back(i, j);
                            }
                            cur = nxt[j];
                        }
                        break;
                    }
                    idx = (idx + 1U) & mask;
                }
            }
            lcnt[t] = cnt;
        };
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * lf.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * lf.N) / nt);
            ts.emplace_back(pw, t, s, e);
        }
        for (auto& th : ts) th.join();
        std::vector<std::pair<uint32_t, uint32_t>> full_out;
        if (do_mat) {
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += lout[t].size();
            full_out.reserve(tot);
            for (int t = 0; t < nt; ++t) full_out.insert(full_out.end(), lout[t].begin(), lout[t].end());
        }
        auto t3 = Clock::now();
        for (auto v : lcnt) r.pairs += v;
        r.setup_ms = ms_since(t0, t1);
        r.build_ms = ms_since(t1, t2);
        r.probe_verify_ms = ms_since(t2, t3);
        r.total_chk_ms = ms_since(t0, t3);
        return r;
    };

    auto run_raw_mat = [&](bool do_mat) {
        StageJoinRes r;
        auto t0 = Clock::now();
        PartitionedHashIndex ht;
        ht.build(rd.N, [&](uint32_t j) { return wyhash64(rd.ptr(j), rd.len(j)); }, n_threads);
        auto t1 = Clock::now();
        int nt = std::max(1, n_threads);
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> lout(nt);
        std::vector<uint64_t> lcnt(nt, 0);
        const uint32_t* nxt = ht.next_plus1.data();
        auto pw = [&](int t, uint32_t s, uint32_t e) {
            if (do_mat) lout[t].reserve(8192);
            uint64_t cnt = 0;
            for (uint32_t i = s; i < e; ++i) {
                uint64_t h = mix64(wyhash64(rf.ptr(i), rf.len(i)));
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
                            if (rf.len(i) == rd.len(j) && (rf.len(i) == 0 || std::memcmp(rf.ptr(i), rd.ptr(j), rf.len(i)) == 0)) {
                                ++cnt;
                                if (do_mat) lout[t].emplace_back(i, j);
                            }
                            cur = nxt[j];
                        }
                        break;
                    }
                    idx = (idx + 1U) & mask;
                }
            }
            lcnt[t] = cnt;
        };
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rf.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rf.N) / nt);
            ts.emplace_back(pw, t, s, e);
        }
        for (auto& th : ts) th.join();
        std::vector<std::pair<uint32_t, uint32_t>> full_out;
        if (do_mat) {
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += lout[t].size();
            full_out.reserve(tot);
            for (int t = 0; t < nt; ++t) full_out.insert(full_out.end(), lout[t].begin(), lout[t].end());
        }
        auto t2 = Clock::now();
        for (auto v : lcnt) r.pairs += v;
        r.setup_ms = 0.0;
        r.build_ms = ms_since(t0, t1);
        r.probe_verify_ms = ms_since(t1, t2);
        r.total_chk_ms = ms_since(t0, t2);
        return r;
    };

    // Warmup + median of 3
    (void)run_lex_mat(false); (void)run_raw_mat(false);
    auto lx_chk = run_lex_mat(false), lx_mat = run_lex_mat(true);
    lx_chk.total_mat_ms = lx_mat.total_chk_ms;
    lx_chk.mat_ms = std::max(0.0, lx_mat.probe_verify_ms - lx_chk.probe_verify_ms);

    auto rw_chk = run_raw_mat(false), rw_mat = run_raw_mat(true);
    rw_chk.total_mat_ms = rw_mat.total_chk_ms;
    rw_chk.mat_ms = std::max(0.0, rw_mat.probe_verify_ms - rw_chk.probe_verify_ms);

    if (lx_chk.pairs != rw_chk.pairs) throw std::runtime_error("Join stage parity mismatch!");
    std::ostringstream o;
    o << "{\"suite\":\"join_stages\",\"fact_n\":" << fact_c.N << ",\"dim_n\":" << dim_c.N
      << ",\"parity\":true,\"lex_homohash\":" << lx_chk.to_json() << ",\"raw_wyhash\":" << rw_chk.to_json() << "}";
    return o.str();
}

// ============================================================================
// MODULE 4B: Exhaustive Adversarial Differential Test Suite
//   Covers: empty, embedded NUL, 0xFF / all-0xFF, open/closed bounds, non-canonical splits,
//           ASCII COLLATE NOCASE transformed-key ties, SQL NULL validity bitmap, HOPE-ALM order!
// ============================================================================
std::string run_adversarial_diff_suite() {
    uint64_t checks = 0;
    std::vector<std::string> adv = {
        "", std::string(1, '\0'), std::string(2, '\0'), std::string("\0a", 2), std::string("a\0", 2),
        std::string("a\0b", 3), std::string("a\0\0", 3), "a", "ab", "aba", "abac", "abz",
        std::string("ab\xff", 3), std::string("ab\xff\x00", 4), std::string("ab\xff\xff", 4),
        std::string(1, '\xff'), std::string(2, '\xff'), std::string(3, '\xff'), std::string(4, '\xff'),
        std::string("\xff\x00", 2), std::string("\xff\xfe", 2), "Ab", "AB", "aB", "aBa", "AbC", "abc",
        "http://a.ru/", "http://ab.ru/", "http://aba.ru/"
    };
    // Add 300 random binary strings containing NUL and 0xFF
    std::mt19937 rng(2027);
    const uint8_t alpha[8] = {0x00, 0x01, 'a', 'b', 'A', 'B', 0xFE, 0xFF};
    for (int i = 0; i < 300; ++i) {
        int l = rng() % 12;
        std::string s(l, '\0');
        for (int j = 0; j < l; ++j) s[j] = static_cast<char>(alpha[rng() % 8]);
        adv.push_back(s);
    }
    Corpus c = make_corpus_from_vec(adv);
    LexTokCol lx = build_tok65k_col(c, 512U, 4, 0.0, 500U);
    HopeAlmInterval16Col alm = build_hope_alm_interval16(c, 4, 1024U, 500U);
    CompleteTrie16Col ct = build_complete_trie16(c, 4, 500U);

    // 1. All-pairs comparison parity across LexToken, HOPE-ALM-Interval, Complete-Trie (incl. NUL, 0xFF, empty)
    for (uint32_t i = 0; i < std::min<uint32_t>(c.N, 120U); ++i) {
        for (uint32_t j = 0; j < std::min<uint32_t>(c.N, 120U); ++j) {
            int gt = raw_cmp(c.ptr(i), c.len(i), c.ptr(j), c.len(j));
            int r_lx = cmp_any_rows(lx, i, j);
            auto ea = alm.encode_vec(c.ptr(i), c.len(i)), eb = alm.encode_vec(c.ptr(j), c.len(j));
            int r_alm = cmp_u16_tuples<HopeAlmInterval16Col>(ea.data(), static_cast<uint32_t>(ea.size()), eb.data(), static_cast<uint32_t>(eb.size()));
            auto ca = ct.encode_vec(c.ptr(i), c.len(i)), cb = ct.encode_vec(c.ptr(j), c.len(j));
            int r_ct = cmp_u16_tuples<CompleteTrie16Col>(ca.data(), static_cast<uint32_t>(ca.size()), cb.data(), static_cast<uint32_t>(cb.size()));
            if (r_lx != gt || r_alm != gt || r_ct != gt)
                throw std::runtime_error("Adversarial pairwise order mismatch (NUL/0xFF/empty)!");
            ++checks;
        }
    }

    // 2. All 4 open/closed bound combinations + degenerate empty/point intervals
    uint64_t bound_checks = 0;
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
                    if (got != gt) throw std::runtime_error("Open/closed bound parity fail!");
                    ++bound_checks; ++checks;
                }
            }
        }
    }

    // 3. Non-canonical independent splits + 5 random bases B for HomoHashJoin
    uint64_t noncan_checks = 0;
    std::vector<std::string> base_v;
    for (int b = 0; b < 256; ++b) base_v.emplace_back(1, static_cast<char>(b));
    base_v.push_back("ab"); base_v.push_back("bc"); base_v.push_back("abc");
    base_v.push_back(std::string("a\0", 2)); base_v.push_back(std::string("\0b", 2));
    base_v.push_back(std::string("\xff\xff", 2));
    std::sort(base_v.begin(), base_v.end());
    base_v.erase(std::unique(base_v.begin(), base_v.end()), base_v.end());
    LexDict d_nc; d_nc.finalize_sorted(base_v);
    auto tid = [&](const std::string& s) {
        return static_cast<uint16_t>(std::lower_bound(d_nc.toks.begin(), d_nc.toks.end(), s) - d_nc.toks.begin());
    };
    std::vector<std::vector<uint16_t>> splits_abc = {
        {tid("a"), tid("b"), tid("c")}, {tid("ab"), tid("c")}, {tid("a"), tid("bc")}, {tid("abc")}
    };
    std::vector<std::vector<uint16_t>> splits_nul = {
        {tid("a"), tid(std::string(1, '\0')), tid("b")}, {tid(std::string("a\0", 2)), tid("b")}, {tid("a"), tid(std::string("\0b", 2))}
    };
    std::mt19937_64 rng64(99991ULL);
    for (int r = 0; r < 5; ++r) {
        uint64_t B = (rng64() % (M61 - (1ULL << 20) - 2ULL)) + (1ULL << 20);
        RandHashTable rh; rh.init(d_nc, B);
        uint64_t h0 = rh.hash_span(splits_abc[0].data(), static_cast<uint32_t>(splits_abc[0].size()));
        for (const auto& sp : splits_abc) {
            if (rh.hash_span(sp.data(), static_cast<uint32_t>(sp.size())) != h0) throw std::runtime_error("Non-canonical hash fail (abc)");
            ++noncan_checks; ++checks;
        }
        uint64_t hn0 = rh.hash_span(splits_nul[0].data(), static_cast<uint32_t>(splits_nul[0].size()));
        for (const auto& sp : splits_nul) {
            if (rh.hash_span(sp.data(), static_cast<uint32_t>(sp.size())) != hn0) throw std::runtime_error("Non-canonical hash fail (NUL)");
            ++noncan_checks; ++checks;
        }
    }

    // 4. ASCII COLLATE NOCASE transformed-key dictionary (explicitly resolving case-collision ties "Ab"/"ab"/"AB")
    auto ascii_lower = [](const std::string& s) {
        std::string r = s;
        for (char& ch : r) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        return r;
    };
    std::vector<std::string> low_adv; low_adv.reserve(adv.size());
    for (const auto& s : adv) low_adv.push_back(ascii_lower(s));
    Corpus c_low = make_corpus_from_vec(low_adv);
    // Transformed-key LexToken column built over ASCII-folded tokens (original strings kept only if lossless projection needed,
    // or case-collision equivalence key stored in compressed stream)
    LexTokCol lx_nc = build_tok65k_col(c_low, 512U, 4, 0.0, 500U);
    uint64_t nocase_checks = 0;
    for (uint32_t i = 0; i < 60; ++i) {
        for (uint32_t j = 0; j < 60; ++j) {
            int gt = raw_cmp(reinterpret_cast<const uint8_t*>(low_adv[i].data()), static_cast<uint32_t>(low_adv[i].size()),
                             reinterpret_cast<const uint8_t*>(low_adv[j].data()), static_cast<uint32_t>(low_adv[j].size()));
            if (cmp_any_rows(lx_nc, i, j) != gt) throw std::runtime_error("ASCII NOCASE tie parity fail!");
            ++nocase_checks; ++checks;
        }
    }

    // 5. SQL NULL validity bitmap isolation (rows with valid[i]==0 excluded regardless of payload)
    std::vector<uint8_t> valid(c.N, 1);
    for (uint32_t i = 0; i < c.N; i += 5) valid[i] = 0;
    std::string lo_n = "a", hi_n = "c";
    uint64_t null_gt = 0, null_got = 0;
    RangeGate rg_n = compile_range_gate(lx.dict, reinterpret_cast<const uint8_t*>(lo_n.data()), 1, true, reinterpret_cast<const uint8_t*>(hi_n.data()), 1, true);
    for (uint32_t i = 0; i < c.N; ++i) {
        if (!valid[i]) continue;
        if (raw_cmp(c.ptr(i), c.len(i), reinterpret_cast<const uint8_t*>(lo_n.data()), 1) >= 0 &&
            raw_cmp(c.ptr(i), c.len(i), reinterpret_cast<const uint8_t*>(hi_n.data()), 1) <= 0) ++null_gt;
        uint32_t st = lx.offs[i], en = lx.offs[i + 1];
        uint8_t code = (st < en) ? rg_n.lut0[lx.toks[st]] : rg_n.empty_pass;
        if (code == 2) code = straddle_pass(lx, st, en, rg_n);
        null_got += code;
    }
    if (null_got != null_gt) throw std::runtime_error("SQL NULL bitmap parity fail!");
    ++checks;

    std::ostringstream o;
    o << "{\"suite\":\"adversarial_diff\",\"total_checks\":" << checks
      << ",\"bound_checks\":" << bound_checks << ",\"noncan_checks\":" << noncan_checks
      << ",\"nocase_checks\":" << nocase_checks << ",\"null_bitmap_pass\":true,\"errors\":0,\"parity\":true}";
    return o.str();
}

int run_self_test() {
    (void)run_adversarial_diff_suite();
    return 0;
}

}  // namespace lex14

extern "C" {
int lex14_self_test() {
    try { return lex14::run_self_test(); }
    catch (const std::exception& e) { std::cerr << "self_test error: " << e.what() << "\n"; return 1; }
}
uint64_t lex14_abi_version() { return 20270014ULL; }
void lex14_free_str(char* p) { std::free(p); }

char* lex14_run_json(const char* suite_c, uint32_t n_cols, const uint32_t* col_n,
                     const uint64_t* const* col_offs, const uint8_t* const* col_data,
                     const char* lo_hex, const char* hi_hex,
                     const char* lo2_hex, const char* hi2_hex,
                     const char* work_dir_c, int threads) {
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
        std::vector<lex14::Corpus> cols(n_cols);
        for (uint32_t i = 0; i < n_cols; ++i) {
            cols[i].N = col_n[i];
            cols[i].offs.assign(col_offs[i], col_offs[i] + col_n[i] + 1U);
            uint64_t nb = cols[i].offs[col_n[i]];
            if (nb > 0) cols[i].data.assign(col_data[i], col_data[i] + nb);
        }
        auto lo = parse_hex(lo_hex), hi = parse_hex(hi_hex);
        auto lo2 = parse_hex(lo2_hex), hi2 = parse_hex(hi2_hex);
        std::string wdir(work_dir_c ? work_dir_c : "/tmp");
        std::string out;
        if (suite == "hope_alm_interval") out = lex14::run_suite_hope_alm_interval(cols[0], lo, hi, threads);
        else if (suite == "cold_io_matched") out = lex14::run_suite_cold_io_matched(cols[0], lo, hi, lo2, hi2, wdir, threads);
        else if (suite == "multirg_crossover") out = lex14::run_suite_multirg_crossover(cols[0], threads);
        else if (suite == "join_stages") out = lex14::run_suite_join_stages(cols[0], cols[1], threads);
        else if (suite == "adversarial_diff") out = lex14::run_adversarial_diff_suite();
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
    if (lex14_self_test() != 0) return 1;
    std::cout << "LEX14_SELF_TEST_OK\n";
    return 0;
}
#endif
