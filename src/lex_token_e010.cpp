// lex_token_e010.cpp — PVLDB Revision & Complete Systems Remediation Engine
// Fixes all Reviewer #1 & #2 code/accounting issues and adds Modules 1-7:
//   - Code Fixes: max_vocab>=256 clamp, deterministic dedup vocab trainer, K==0 topk guard,
//                 uint16_t subtree_end + full persistent metadata accounting, bypassed 32b offsets,
//                 64b full-head equality skip, tiled Multi-RG Distinct & String GROUP BY,
//                 2-level parallel GlobalLexUnion.
//   - Module 1: Same-scaffolding C++17 (Cpp_Raw, Cpp_FSST_FastDec [8B word table],
//               Cpp_FSST_LexToken, Cpp_DICT, LexToken_Tok65K) on ClickBench 5M & TPC-H SF=1.
//   - Module 2: Whole-value sorted dictionary (Cpp_DICT) D/N crossover sweep (0.1%..100%).
//   - Module 3: Real virtual-address-traced Ice Lake LRU cache sim (48KB 12w L1d + 1.25MB 20w L2)
//               paired with uninstrumented RDTSCP cycles/row and dynamic slow-path counts.
//   - Module 4: LUT0 selectivity sweep (0.01%..90%) & adversarial >64B 100%-straddle stress.
//   - Module 5: Dedicated C++17 1D interval baselines (Cpp_Raw_ElemBS, Cpp_Raw_HINT,
//               Cpp_FSST_FastDec_ElemBS) vs RuleIntervalDir across overlap depth 1, 4, 16, 64.
//   - Module 6: Genuine 1,000-distinct-dict GlobalLexUnion (1t & 16t), G=50 (100K/RG) &
//               Shared-Dict 1K micro-RGs, and Multi-RG Homomorphic String GROUP BY.
//   - Module 7: Single-binary HOPE/Ablation/Guardrail/Sweeps + Script-Shift Frozen Append + Per-RG Guard.
//
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra -Werror lex_token_e010.cpp -o lex_token_e010
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -Wall -Wextra -Werror -DLEX_BUILD_SHARED lex_token_e010.cpp -o liblextoken_e010.so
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
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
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
#define NOINLINE __attribute__((noinline))
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#define NOINLINE
#endif

namespace lex10 {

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

// ============================================================================
// Ice Lake-SP Deterministic Set-Associative LRU Cache Simulator
//   L1d: 48 KB  (64 sets x 12 ways x 64 B lines = 49,152 B)
//   L2 : 1.25 MB (1,024 sets x 20 ways x 64 B lines = 1,310,720 B)
// ============================================================================
struct IceLakeCacheSim {
    static constexpr uint32_t L1_SETS = 64;
    static constexpr uint32_t L1_WAYS = 12;
    static constexpr uint32_t L2_SETS = 1024;
    static constexpr uint32_t L2_WAYS = 20;

    std::array<std::array<uint64_t, L1_WAYS>, L1_SETS> l1_tag{};
    std::array<std::array<uint64_t, L1_WAYS>, L1_SETS> l1_age{};
    std::array<std::array<uint64_t, L2_WAYS>, L2_SETS> l2_tag{};
    std::array<std::array<uint64_t, L2_WAYS>, L2_SETS> l2_age{};
    uint64_t clock = 1;
    uint64_t logical_bytes = 0;
    uint64_t line_accesses = 0;
    uint64_t l1_misses = 0;
    uint64_t l2_misses = 0;

    void reset() {
        for (auto& s : l1_tag) s.fill(UINT64_MAX);
        for (auto& s : l1_age) s.fill(0);
        for (auto& s : l2_tag) s.fill(UINT64_MAX);
        for (auto& s : l2_age) s.fill(0);
        clock = 1;
        logical_bytes = 0;
        line_accesses = 0;
        l1_misses = 0;
        l2_misses = 0;
    }

    IceLakeCacheSim() { reset(); }

    inline void access_line(uintptr_t line_addr) {
        ++line_accesses;
        uint64_t c = ++clock;
        uint32_t s1 = static_cast<uint32_t>(line_addr & (L1_SETS - 1));
        uint64_t t1 = static_cast<uint64_t>(line_addr >> 6);
        uint32_t lru1 = 0;
        uint64_t min_a1 = UINT64_MAX;
        for (uint32_t w = 0; w < L1_WAYS; ++w) {
            if (l1_tag[s1][w] == t1) {
                l1_age[s1][w] = c;
                return;
            }
            if (l1_age[s1][w] < min_a1) { min_a1 = l1_age[s1][w]; lru1 = w; }
        }
        ++l1_misses;
        l1_tag[s1][lru1] = t1;
        l1_age[s1][lru1] = c;

        uint32_t s2 = static_cast<uint32_t>(line_addr & (L2_SETS - 1));
        uint64_t t2 = static_cast<uint64_t>(line_addr >> 10);
        uint32_t lru2 = 0;
        uint64_t min_a2 = UINT64_MAX;
        for (uint32_t w = 0; w < L2_WAYS; ++w) {
            if (l2_tag[s2][w] == t2) {
                l2_age[s2][w] = c;
                return;
            }
            if (l2_age[s2][w] < min_a2) { min_a2 = l2_age[s2][w]; lru2 = w; }
        }
        ++l2_misses;
        l2_tag[s2][lru2] = t2;
        l2_age[s2][lru2] = c;
    }

    inline void access_span(const void* ptr, size_t len) {
        if (len == 0) return;
        logical_bytes += len;
        uintptr_t st = reinterpret_cast<uintptr_t>(ptr) >> 6;
        uintptr_t en = (reinterpret_cast<uintptr_t>(ptr) + len - 1) >> 6;
        for (uintptr_t ln = st; ln <= en; ++ln) access_line(ln);
    }
};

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
    double size32_mb() const {
        return (static_cast<double>(N + 1ULL) * 4.0 + static_cast<double>(data.size())) / (1024.0 * 1024.0);
    }
    double size64_mb() const {
        return (static_cast<double>(N + 1ULL) * 8.0 + static_cast<double>(data.size())) / (1024.0 * 1024.0);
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

// Real 32-bit offset raw column (for bypassed low-compression columns/RGs <= 4GB)
struct Raw32Col {
    uint32_t N = 0;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> data;

    void from_corpus(const Corpus& c) {
        if (c.data.size() > static_cast<uint64_t>(UINT32_MAX))
            throw std::runtime_error("Raw32Col exceeds 4GB row-group offset limit");
        N = c.N;
        offs.resize(static_cast<size_t>(N) + 1);
        for (uint32_t i = 0; i <= N; ++i) offs[i] = static_cast<uint32_t>(c.offs[i]);
        data = c.data;
    }
    inline const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    inline uint32_t len(uint32_t i) const { return offs[i + 1] - offs[i]; }
    inline std::string_view view(uint32_t i) const {
        return std::string_view(reinterpret_cast<const char*>(ptr(i)), len(i));
    }
    double size_mb() const {
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(data.size())) / (1024.0 * 1024.0);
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

template <typename StrSrc>
std::vector<uint32_t> sort_duck12b_slice_src(const StrSrc& c, const uint32_t* rids, uint32_t n) {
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

template <typename StrSrc>
std::vector<uint32_t> parallel_sort_duck12b_src(const StrSrc& c, const uint32_t* rids, uint32_t n, int n_threads) {
    return parallel_sample_sort_rids(
        rids, n, n_threads,
        [&](const uint32_t* sub, uint32_t sn) { return sort_duck12b_slice_src(c, sub, sn); },
        [&](uint32_t a, uint32_t b) { return raw_cmp(c.ptr(a), c.len(a), c.ptr(b), c.len(b)); });
}

// ============================================================================
// 1. Core LexDict (uint16_t SubEnd + Complete Persistent Byte Accounting)
// ============================================================================
struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 255;
    uint32_t V = 0;
    uint32_t max_len = 1;
    std::vector<std::string> toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint16_t> subtree_end;  // 2 bytes/entry for V <= 65535
    uint16_t byte_rank[256]{};
    uint32_t b_lo[257]{};

    size_t persistent_bytes() const {
        if (V == 0) return 0;
        return arena.size() + arena_offs.size() * 4ULL + tok_len.size() * 1ULL +
               subtree_end.size() * 2ULL + sizeof(byte_rank) + sizeof(b_lo);
    }

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        (void)get_pow_b61();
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
            const uint8_t* p = reinterpret_cast<const uint8_t*>(toks[i].data());
            std::memcpy(arena.data() + arena_offs[i], p, tok_len[i]);
            if (tok_len[i] == 1) byte_rank[static_cast<uint8_t>(toks[i][0])] = static_cast<uint16_t>(i);
        }
        std::vector<uint32_t> stk;
        stk.reserve(64);
        for (uint32_t i = 0; i < V; ++i) {
            while (!stk.empty()) {
                uint32_t top = stk.back();
                if (toks[i].size() > toks[top].size() && std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0)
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

inline std::vector<uint64_t> compute_tok_hash61(const LexDict& d) {
    (void)get_pow_b61();
    std::vector<uint64_t> h(d.V);
    for (uint32_t i = 0; i < d.V; ++i) h[i] = raw_hash61(d.ptr(static_cast<uint16_t>(i)), d.tok_len[i]);
    return h;
}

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
    Raw32Col raw_fallback;

    double compressed_mb() const {
        return (static_cast<double>(offs.size()) * 4.0 +
                static_cast<double>(toks.size()) * 2.0 +
                static_cast<double>(dict.persistent_bytes())) / (1024.0 * 1024.0);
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

struct FlatPairTable {
    std::vector<uint64_t> keys;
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

// Deterministic deduplicated subsampled greedy pair trainer (always >= 256 byte seeds!)
std::vector<std::string> train_tok_vocab_fast(const Corpus& c, uint32_t max_vocab_in = 65535, uint32_t sample_cap = 50000U) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    uint32_t samp_n = std::min<uint32_t>(c.N, sample_cap);
    std::vector<std::string> vocab;
    vocab.reserve(max_vocab);
    std::unordered_set<std::string> seen;
    seen.reserve(max_vocab * 2U);
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        vocab.push_back(s);
        seen.insert(std::move(s));
    }
    if (samp_n == 0 || vocab.size() >= max_vocab) return vocab;

    std::vector<std::vector<uint32_t>> sents(samp_n);
    for (uint32_t s = 0; s < samp_n; ++s) {
        uint32_t i = static_cast<uint32_t>((static_cast<uint64_t>(s) * c.N) / samp_n);
        const uint8_t* p = c.ptr(i);
        uint32_t l = std::min<uint32_t>(c.len(i), 256);
        sents[s].resize(l);
        for (uint32_t j = 0; j < l; ++j) sents[s][j] = p[j];
    }

    FlatPairTable counts, merges;
    counts.init_pow2(1U << 18);
    merges.init_pow2(1U << 14);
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
        size_t need = std::min<size_t>(4096, max_vocab - vocab.size());
        size_t sort_k = std::min<size_t>(top.size(), need * 2U + 64U);
        auto cmp_det = [](const std::pair<uint32_t, uint64_t>& x, const std::pair<uint32_t, uint64_t>& y) {
            return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
        };
        std::partial_sort(top.begin(), top.begin() + sort_k, top.end(), cmp_det);
        merges.reset_fast();
        size_t taken = 0;
        for (size_t k = 0; k < sort_k && taken < need; ++k) {
            uint64_t key = top[k].second;
            uint32_t a = static_cast<uint32_t>(key >> 32), b = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
            std::string merged = vocab[a] + vocab[b];
            if (!seen.insert(merged).second) continue;  // skip duplicate string produced via alternate merge tree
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

LexTokCol build_col_with_threshold(const Corpus& c, uint32_t max_vocab_in, int n_threads, double guardrail_thresh,
                                   uint32_t sample_cap = 50000U,
                                   double* out_train_ms = nullptr, double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab_fast(c, max_vocab, sample_cap);
    auto t1 = Clock::now();
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());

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

struct RangeStats {
    uint64_t count = 0;
    uint64_t lut_acc = 0;
    uint64_t lut_rej = 0;
    uint64_t lut_strad = 0;
};

uint64_t parallel_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                              const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads,
                              RangeStats* out_stats = nullptr) {
    int nt = std::max(1, n_threads);
    RangeGate rg;
    if (!col.bypassed) rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!col.bypassed && rg.always_empty) {
        if (out_stats) *out_stats = {0, 0, col.N, 0};
        return 0;
    }

    auto eval_slice = [&](uint32_t s, uint32_t e) {
        RangeStats st_loc;
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) ++st_loc.count;
                }
            }
        } else if (out_stats) {
            const uint8_t* __restrict__ lut = rg.lut0.data();
            const uint16_t* __restrict__ toks = col.toks.data();
            const uint32_t* __restrict__ offs = col.offs.data();
            const uint8_t emp = rg.empty_pass;
            uint32_t st = offs[s];
            for (uint32_t i = s; i < e; ++i) {
                uint32_t en = offs[i + 1];
                uint8_t code = (st < en) ? lut[toks[st]] : emp;
                if (code == 1) ++st_loc.lut_acc;
                else if (code == 0) ++st_loc.lut_rej;
                else {
                    ++st_loc.lut_strad;
                    code = straddle_pass(col, st, en, rg);
                }
                st_loc.count += code;
                st = en;
            }
        } else {
            const uint8_t* __restrict__ lut = rg.lut0.data();
            const uint16_t* __restrict__ toks = col.toks.data();
            const uint32_t* __restrict__ offs = col.offs.data();
            const uint8_t emp = rg.empty_pass;
            uint32_t st = offs[s];
            uint64_t c = 0;
            for (uint32_t i = s; i < e; ++i) {
                uint32_t en = offs[i + 1];
                uint8_t code = (st < en) ? lut[toks[st]] : emp;
                if (UNLIKELY(code == 2)) code = straddle_pass(col, st, en, rg);
                c += code;
                st = en;
            }
            st_loc.count = c;
        }
        return st_loc;
    };
    if (nt == 1 || col.N < 8192) {
        RangeStats r = eval_slice(0, col.N);
        if (out_stats) *out_stats = r;
        return r.count;
    }
    std::vector<RangeStats> parts(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { parts[t] = eval_slice(s, e); });
    }
    for (auto& th : ts) th.join();
    RangeStats tot;
    for (const auto& p : parts) {
        tot.count += p.count;
        tot.lut_acc += p.lut_acc;
        tot.lut_rej += p.lut_rej;
        tot.lut_strad += p.lut_strad;
    }
    if (out_stats) *out_stats = tot;
    return tot.count;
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
                mn_sub = col.dict.subtree_end[t0];
                mx_lo_b0 = col.dict.byte_rank[col.dict.ptr(t0)[0]];
                if (mx_lo_b0 == 0xFFFF) mx_lo_b0 = static_cast<uint16_t>(col.dict.b_lo[col.dict.ptr(t0)[0]]);
                continue;
            }
            if (t0 <= mn_sub) {
                int r = (t0 < mn_t0 && mn_t0 > col.dict.subtree_end[t0]) ? -1
                      : lex_dict_cmp_tok_streams(col.dict, col.toks.data() + st, l, col.toks.data() + mn_off, mn_len, 0, nullptr);
                if (r < 0 || (r == 0 && i < mn)) {
                    mn = i; mn_off = st; mn_len = l; mn_t0 = t0; mn_sub = col.dict.subtree_end[t0];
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
    if (K == 0 || lo >= hi) return {};
    auto better = [&](uint32_t a, uint32_t b) {
        int r = cmp_any_rows(col, a, b);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap;
    heap.reserve(K);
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
            thr_t0 = col.toks[thr_off]; thr_sub_end0 = col.dict.subtree_end[thr_t0];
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
    if (K == 0) return {};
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
        const bool piv_no_eof = ((piv.head >> 48) != 0xFFFFULL);
        const uint16_t* p_toks = col.toks.data() + piv.off; uint32_t p_len = piv.len; uint32_t local_d = known_d - head_base;
        uint32_t lt = lo, gt = hi, i = lo + 1, min_lcp_lt = UINT32_MAX, min_lcp_gt = UINT32_MAX;
        while (i < gt) {
            uint32_t m_tok = known_d; int cmp = 0;
            if (local_d < 4) {
                // Single 64-bit register equality skip when remaining packed tokens match and lack EOF sentinel
                if (piv_no_eof && (((arr[i].head ^ piv.head) >> (local_d * 16)) == 0)) {
                    cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, head_base + 4, &m_tok);
                } else {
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
                }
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
    if (col.bypassed) return sort_duck12b_slice_src(col.raw_fallback, rids, n);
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
    if (col.bypassed) return parallel_sort_duck12b_src(col.raw_fallback, rids, n, n_threads);
    return parallel_sample_sort_rids(
        rids, n, n_threads,
        [&](const uint32_t* sub, uint32_t sn) { return sort_lex_slice(col, sub, sn); },
        [&](uint32_t a, uint32_t b) { return cmp_any_rows(col, a, b); });
}

inline std::vector<uint32_t> parallel_sort(const LexTokCol& col, int n_threads) {
    return parallel_sort_subset(col, nullptr, col.N, n_threads);
}

// ============================================================================
// 2. Pairwise CrossDictBridge & Parallel GlobalLexUnion + Tiled Distinct / GROUP BY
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
        if (A.toks[ia] < B.toks[ib]) { br.lb_in_B[ia] = ib; ++ia; }
        else if (B.toks[ib] < A.toks[ia]) { br.lb_in_A[ib] = ia; ++ib; }
        else { br.lb_in_B[ia] = ib; br.exact_in_B[ia] = static_cast<uint16_t>(ib); br.lb_in_A[ib] = ia; ++ia; ++ib; }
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
};

struct GlobalLexUnion {
    uint32_t G = 0;
    uint32_t U = 0;
    uint64_t sum_vg = 0;
    std::vector<std::vector<uint32_t>> g_rank;
    std::vector<uint32_t> u_subtree_end;

    double meta_mb() const {
        return (static_cast<double>(sum_vg) * 4.0 + static_cast<double>(u_subtree_end.size()) * 4.0) /
               (1024.0 * 1024.0);
    }
};

// Parallel 2-level K-way merge + single monotone stack for GlobalLexUnion
template <typename DictPtrVec>
GlobalLexUnion build_global_lex_union_from_dicts(const DictPtrVec& dict_ptrs, int n_threads = 1) {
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

    auto get_sv = [&](uint32_t g, uint32_t tid) -> std::string_view {
        const LexDict* d = dict_ptrs[g];
        return std::string_view(reinterpret_cast<const char*>(d->ptr(static_cast<uint16_t>(tid))), d->tok_len[tid]);
    };

    int nt = std::max(1, n_threads);
    if (nt > 1 && gu.G >= 32) {
        uint32_t S = std::min<uint32_t>(static_cast<uint32_t>(nt), gu.G / 4U);
        S = std::max<uint32_t>(2U, S);
        struct ShardTok { uint64_t head8; uint32_t g, tid; };
        struct Shard {
            std::vector<ShardTok> toks;
            std::vector<uint32_t> to_global;
        };
        std::vector<Shard> shards(S);
        std::vector<std::vector<uint32_t>> local_rank(gu.G);
        for (uint32_t g = 0; g < gu.G; ++g) {
            if (dict_ptrs[g]) local_rank[g].resize(dict_ptrs[g]->V);
        }
        {
            std::vector<std::thread> ts;
            for (uint32_t s = 0; s < S; ++s) {
                uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(s) * gu.G) / S);
                uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(s + 1) * gu.G) / S);
                ts.emplace_back([&, s, gs, ge]() {
                    struct HI { uint64_t head8; uint32_t g, tid; };
                    auto hcmp = [&](const HI& x, const HI& y) {
                        if (x.head8 != y.head8) return x.head8 > y.head8;
                        std::string_view sx = get_sv(x.g, x.tid), sy = get_sv(y.g, y.tid);
                        if (sx != sy) return sx > sy;
                        return x.g > y.g;
                    };
                    std::vector<HI> init; init.reserve(ge - gs);
                    uint64_t shard_cap = 0;
                    for (uint32_t g = gs; g < ge; ++g) {
                        const LexDict* d = dict_ptrs[g];
                        if (d && d->V > 0) {
                            init.push_back({load_be64_pad(d->ptr(0), d->tok_len[0], 0), g, 0U});
                            shard_cap += d->V;
                        }
                    }
                    shards[s].toks.reserve(shard_cap);
                    std::priority_queue<HI, std::vector<HI>, decltype(hcmp)> pq(hcmp, std::move(init));
                    bool hp = false; uint32_t pg = 0, pt = 0, sr = 0;
                    while (!pq.empty()) {
                        HI cur = pq.top(); pq.pop();
                        const LexDict* d = dict_ptrs[cur.g];
                        std::string_view sv = get_sv(cur.g, cur.tid);
                        if (hp && sv == get_sv(pg, pt)) {
                            local_rank[cur.g][cur.tid] = sr;
                        } else {
                            sr = static_cast<uint32_t>(shards[s].toks.size());
                            shards[s].toks.push_back({cur.head8, cur.g, cur.tid});
                            local_rank[cur.g][cur.tid] = sr;
                            hp = true; pg = cur.g; pt = cur.tid;
                        }
                        uint32_t nxt = cur.tid + 1U;
                        if (nxt < d->V) pq.push({load_be64_pad(d->ptr(static_cast<uint16_t>(nxt)), d->tok_len[nxt], 0), cur.g, nxt});
                    }
                    shards[s].to_global.resize(shards[s].toks.size());
                });
            }
            for (auto& th : ts) th.join();
        }
        // Fast S-way merge (S <= 16) + global monotone stack!
        struct SH { uint64_t head8; uint32_t s, pos; };
        auto scmp = [&](const SH& x, const SH& y) {
            if (x.head8 != y.head8) return x.head8 > y.head8;
            const ShardTok& tx = shards[x.s].toks[x.pos];
            const ShardTok& ty = shards[y.s].toks[y.pos];
            std::string_view sx = get_sv(tx.g, tx.tid), sy = get_sv(ty.g, ty.tid);
            if (sx != sy) return sx > sy;
            return x.s > y.s;
        };
        std::vector<SH> sinit; sinit.reserve(S);
        for (uint32_t s = 0; s < S; ++s) {
            if (!shards[s].toks.empty()) sinit.push_back({shards[s].toks[0].head8, s, 0U});
        }
        std::priority_queue<SH, std::vector<SH>, decltype(scmp)> spq(scmp, std::move(sinit));
        gu.u_subtree_end.reserve(std::min<uint64_t>(max_u, 1ULL << 23));
        struct StkNode { uint32_t rank, g, tid; };
        std::vector<StkNode> stk; stk.reserve(64);
        bool hp = false; uint32_t pg = 0, pt = 0, cur_r = 0;
        while (!spq.empty()) {
            SH cur = spq.top(); spq.pop();
            const ShardTok& st = shards[cur.s].toks[cur.pos];
            std::string_view sv = get_sv(st.g, st.tid);
            if (hp && sv == get_sv(pg, pt)) {
                shards[cur.s].to_global[cur.pos] = cur_r;
            } else {
                uint32_t r = gu.U++;
                shards[cur.s].to_global[cur.pos] = r;
                gu.u_subtree_end.push_back(r);
                while (!stk.empty()) {
                    const StkNode& top = stk.back();
                    std::string_view tsv = get_sv(top.g, top.tid);
                    if (sv.size() > tsv.size() && std::memcmp(sv.data(), tsv.data(), tsv.size()) == 0) break;
                    gu.u_subtree_end[top.rank] = r - 1U;
                    stk.pop_back();
                }
                stk.push_back({r, st.g, st.tid});
                hp = true; pg = st.g; pt = st.tid; cur_r = r;
            }
            uint32_t np = cur.pos + 1U;
            if (np < shards[cur.s].toks.size()) spq.push({shards[cur.s].toks[np].head8, cur.s, np});
        }
        while (!stk.empty()) { gu.u_subtree_end[stk.back().rank] = gu.U - 1U; stk.pop_back(); }

        // Parallel rank remap per shard
        std::vector<std::thread> rts;
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t gs = static_cast<uint32_t>((static_cast<uint64_t>(s) * gu.G) / S);
            uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(s + 1) * gu.G) / S);
            rts.emplace_back([&, s, gs, ge]() {
                const uint32_t* map_g = shards[s].to_global.data();
                for (uint32_t g = gs; g < ge; ++g) {
                    if (!dict_ptrs[g]) continue;
                    uint32_t Vg = dict_ptrs[g]->V;
                    const uint32_t* lr = local_rank[g].data();
                    uint32_t* gr = gu.g_rank[g].data();
                    for (uint32_t t = 0; t < Vg; ++t) gr[t] = map_g[lr[t]];
                }
            });
        }
        for (auto& th : rts) th.join();
        return gu;
    }

    struct HeapItem { uint64_t head8; uint32_t g, tid; };
    auto hcmp = [&](const HeapItem& x, const HeapItem& y) -> bool {
        if (x.head8 != y.head8) return x.head8 > y.head8;
        std::string_view sx = get_sv(x.g, x.tid), sy = get_sv(y.g, y.tid);
        if (sx != sy) return sx > sy;
        return x.g > y.g;
    };
    std::vector<HeapItem> init; init.reserve(gu.G);
    for (uint32_t g = 0; g < gu.G; ++g) {
        const LexDict* d = dict_ptrs[g];
        if (d && d->V > 0) init.push_back({load_be64_pad(d->ptr(0), d->tok_len[0], 0), g, 0U});
    }
    std::priority_queue<HeapItem, std::vector<HeapItem>, decltype(hcmp)> pq(hcmp, std::move(init));
    gu.u_subtree_end.reserve(std::min<uint64_t>(max_u, 1ULL << 23));
    struct StkNode { uint32_t rank, g, tid; };
    std::vector<StkNode> stk; stk.reserve(64);
    bool has_prev = false; uint32_t prev_g = 0, prev_tid = 0, cur_rank = 0;

    while (!pq.empty()) {
        HeapItem cur = pq.top(); pq.pop();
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
    while (!stk.empty()) { gu.u_subtree_end[stk.back().rank] = gu.U - 1U; stk.pop_back(); }
    return gu;
}

inline GlobalLexUnion build_global_lex_union(const MultiRgCol& mc, int n_threads = 1) {
    std::vector<const LexDict*> ptrs(mc.G, nullptr);
    for (uint32_t g = 0; g < mc.G; ++g) if (!mc.rgs[g].bypassed) ptrs[g] = &mc.rgs[g].dict;
    return build_global_lex_union_from_dicts(ptrs, n_threads);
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

MultiRgCol build_multi_rg_col(const Corpus& c, uint32_t G, uint32_t max_vocab, int n_threads, double guardrail_thresh = 2.0,
                              uint32_t shared_dict_groups = 0) {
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
    if (shared_dict_groups > 0 && shared_dict_groups < mc.G) {
        uint32_t D = std::min<uint32_t>(shared_dict_groups, mc.G);
        std::vector<LexDict> page_dicts(D);
        std::vector<TokEncoderTrie> page_tries(D);
        {
            std::atomic<uint32_t> next_d{0};
            auto train_w = [&]() {
                while (true) {
                    uint32_t d = next_d.fetch_add(1, std::memory_order_relaxed);
                    if (d >= D) break;
                    uint32_t g0 = static_cast<uint32_t>((static_cast<uint64_t>(d) * mc.G) / D);
                    uint32_t g1 = static_cast<uint32_t>((static_cast<uint64_t>(d + 1) * mc.G) / D);
                    Corpus psub = c.slice_copy(mc.rg_start[g0], mc.rg_end[g1 - 1]);
                    auto vocab = train_tok_vocab_fast(psub, max_vocab, 50000U);
                    std::sort(vocab.begin(), vocab.end());
                    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
                    page_dicts[d].finalize_sorted(std::move(vocab));
                    page_tries[d].build(page_dicts[d]);
                }
            };
            if (nt == 1) train_w();
            else {
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) ts.emplace_back(train_w);
                for (auto& th : ts) th.join();
            }
        }
        std::atomic<uint32_t> next_g{0};
        auto enc_w = [&]() {
            while (true) {
                uint32_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                if (g >= mc.G) break;
                uint32_t d = static_cast<uint32_t>((static_cast<uint64_t>(g) * D) / mc.G);
                Corpus sub = c.slice_copy(mc.rg_start[g], mc.rg_end[g]);
                for (uint32_t i = 0; i < sub.N; ++i) if (sub.len(i) == 0) { mc.has_empty[g] = 1; break; }
                LexTokCol& col = mc.rgs[g];
                col.N = sub.N; col.raw_bytes = sub.offs[sub.N];
                col.dict = page_dicts[d];
                col.offs.resize(static_cast<size_t>(sub.N) + 1);
                col.toks.reserve(sub.data.size() / 2 + 64);
                for (uint32_t i = 0; i < sub.N; ++i) {
                    col.offs[i] = static_cast<uint32_t>(col.toks.size());
                    page_tries[d].encode(sub.ptr(i), sub.len(i), col.toks);
                }
                col.offs[sub.N] = static_cast<uint32_t>(col.toks.size());
                double raw_b = sub.size32_mb() * 1024.0 * 1024.0;
                double cmp_b = (col.offs.size() * 4.0 + col.toks.size() * 2.0 +
                                static_cast<double>(col.dict.persistent_bytes()) * D / mc.G);
                col.raw_comp_ratio = raw_b / std::max(1.0, cmp_b);
                if (guardrail_thresh > 0.0 && col.raw_comp_ratio < guardrail_thresh) {
                    col.bypassed = true;
                    col.raw_fallback.from_corpus(sub);
                    std::vector<uint32_t>().swap(col.offs);
                    std::vector<uint16_t>().swap(col.toks);
                    col.dict = LexDict{};
                }
                auto mm = parallel_minmax_nonempty(col, 1);
                if (mm.first != UINT32_MAX) { mc.has_nonempty[g] = 1; mc.min_rid[g] = mm.first; mc.max_rid[g] = mm.second; }
            }
        };
        if (nt == 1) enc_w();
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) ts.emplace_back(enc_w);
            for (auto& th : ts) th.join();
        }
        return mc;
    }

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

std::vector<uint32_t> multi_rg_topk_union_desc(const MultiRgCol& mc, const GlobalLexUnion& gu, uint32_t K, int n_threads) {
    if (K == 0) return {};
    uint32_t G = mc.G;
    std::vector<std::vector<uint32_t>> per_rg(G);
    int nt = std::max(1, n_threads);
    if (nt == 1) {
        for (uint32_t g = 0; g < G; ++g) per_rg[g] = topk_slice<true>(mc.rgs[g], nullptr, 0, mc.rgs[g].N, K);
    } else if (G >= static_cast<uint32_t>(nt)) {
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
    } else {
        for (uint32_t g = 0; g < G; ++g) per_rg[g] = parallel_topk<true>(mc.rgs[g], K, nt);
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

std::vector<uint32_t> multi_rg_sort_union(const MultiRgCol& mc, int n_threads, const GlobalLexUnion* prebuilt_gu = nullptr,
                                          double* out_union_ms = nullptr, double* out_sort_ms = nullptr, double* out_merge_ms = nullptr) {
    uint32_t G = mc.G, N = mc.N;
    int nt = std::max(1, n_threads);

    auto t0 = Clock::now();
    GlobalLexUnion local_gu;
    if (!prebuilt_gu) local_gu = build_global_lex_union(mc, nt);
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

// Single-RG COUNT(DISTINCT)
template <bool UseHomomorphic>
uint64_t parallel_range_count_distinct(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                       const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    const uint64_t* powb = get_pow_b61();
    RangeGate rg;
    if (!col.bypassed) rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!col.bypassed && rg.always_empty) return 0;

    std::vector<uint64_t> thash_vec;
    if constexpr (UseHomomorphic) {
        if (!col.bypassed) thash_vec = compute_tok_hash61(col.dict);
    }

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
        const uint64_t* __restrict__ thash = thash_vec.data();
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

// Intra-RG tiled parallel Multi-RG Homomorphic COUNT(DISTINCT) AND String GROUP BY!
struct MultiRgGroupByRes {
    uint64_t distinct_groups = 0;
    uint64_t count_sq_checksum = 0;  // sum_groups (count^2 * 1315423911 + poly_key) for parity
};

template <bool DoCounts>
MultiRgGroupByRes multi_rg_homomorphic_agg(const MultiRgCol& mc, const GlobalLexUnion& gu,
                                           const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                           const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    const uint64_t* powb = get_pow_b61();
    bool has_range = (lo != nullptr && hi != nullptr);
    if (has_range) {
        int lu = raw_cmp(lo, lo_l, hi, hi_l);
        if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) return {0, 0};
    }
    int nt = std::max(1, n_threads);

    // Precompute per-RG RangeGates + per-RG token hashes in parallel
    std::vector<RangeGate> rg_gates(mc.G);
    std::vector<uint8_t> rg_skip(mc.G, 0);
    std::vector<std::vector<uint64_t>> rg_hashes(mc.G);
    {
        std::atomic<uint32_t> ng{0};
        auto prep_w = [&]() {
            while (true) {
                uint32_t g = ng.fetch_add(1, std::memory_order_relaxed);
                if (g >= mc.G) break;
                const LexTokCol& col = mc.rgs[g];
                if (col.bypassed) continue;
                if (has_range) {
                    rg_gates[g] = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
                    if (rg_gates[g].always_empty) { rg_skip[g] = 1; continue; }
                }
                rg_hashes[g] = compute_tok_hash61(col.dict);
            }
        };
        if (nt == 1 || mc.G == 1) prep_w();
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) ts.emplace_back(prep_w);
            for (auto& th : ts) th.join();
        }
    }

    // Tile rows into chunks <= 65536 across all active RGs so even G=2 saturates 16 threads!
    struct Tile { uint32_t g, s, e; };
    std::vector<Tile> tiles;
    constexpr uint32_t TILE_ROWS = 65536U;
    for (uint32_t g = 0; g < mc.G; ++g) {
        if (rg_skip[g]) continue;
        uint32_t n_rg = mc.rgs[g].N;
        for (uint32_t s = 0; s < n_rg; s += TILE_ROWS) {
            tiles.push_back({g, s, std::min(n_rg, s + TILE_ROWS)});
        }
    }

    struct Hit { uint64_t h; uint64_t poly; uint32_t g; uint32_t lrow; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));

    std::atomic<size_t> next_tile{0};
    auto collect_worker = [&](int tid) {
        while (true) {
            size_t ti = next_tile.fetch_add(1, std::memory_order_relaxed);
            if (ti >= tiles.size()) break;
            const Tile tl = tiles[ti];
            uint32_t g = tl.g;
            const LexTokCol& col = mc.rgs[g];
            if (col.bypassed) {
                for (uint32_t i = tl.s; i < tl.e; ++i) {
                    if (has_range) {
                        int lc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l);
                        if (!(inc_lo ? (lc >= 0) : (lc > 0))) continue;
                        int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                        if (!(inc_hi ? (uc <= 0) : (uc < 0))) continue;
                    }
                    uint64_t poly = raw_hash61(col.raw_fallback.ptr(i), col.raw_fallback.len(i));
                    uint64_t h = mix64(poly);
                    buckets[tid][h & (P - 1)].push_back({h, poly, g, i});
                }
                continue;
            }
            const RangeGate& rg = rg_gates[g];
            const uint8_t* __restrict__ lut = has_range ? rg.lut0.data() : nullptr;
            const uint8_t emp = has_range ? rg.empty_pass : 1;
            const uint16_t* __restrict__ toks = col.toks.data();
            const uint32_t* __restrict__ offs = col.offs.data();
            const uint8_t* __restrict__ tlen = col.dict.tok_len.data();
            const uint64_t* __restrict__ thash = rg_hashes[g].data();
            uint32_t st = offs[tl.s];
            for (uint32_t i = tl.s; i < tl.e; ++i) {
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
                    buckets[tid][h & (P - 1)].push_back({h, poly, g, i});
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

    struct Slot { uint64_t h, poly, cnt; uint32_t g, lrow; };
    std::vector<MultiRgGroupByRes> shard_res(P);
    std::atomic<int> next_p{0};
    auto dedup_worker = [&]() {
        std::vector<Slot> keys;
        std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0ULL, 0ULL, 0U, 0U});
            used.assign(cap, 0);
            size_t mask = cap - 1;
            uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& item : buckets[t][p]) {
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) {
                            used[idx] = 1;
                            keys[idx] = {item.h, item.poly, 1ULL, item.g, item.lrow};
                            ++uniq;
                            break;
                        }
                        if (keys[idx].h == item.h &&
                            cmp_multirg_union_rows(mc, gu, keys[idx].g, keys[idx].lrow, item.g, item.lrow) == 0) {
                            if constexpr (DoCounts) ++keys[idx].cnt;
                            break;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t chk = 0;
            if constexpr (DoCounts) {
                for (size_t i = 0; i < cap; ++i) {
                    if (used[i]) {
                        chk += keys[i].cnt * keys[i].cnt * 1315423911ULL + keys[i].poly;
                    }
                }
            }
            shard_res[p] = {uniq, chk};
        }
    };
    if (nt == 1) dedup_worker();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_worker);
        for (auto& th : ts) th.join();
    }
    MultiRgGroupByRes out;
    for (const auto& sr : shard_res) {
        out.distinct_groups += sr.distinct_groups;
        out.count_sq_checksum += sr.count_sq_checksum;
    }
    return out;
}

inline uint64_t multi_rg_homomorphic_distinct(const MultiRgCol& mc, const GlobalLexUnion& gu,
                                              const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                              const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    return multi_rg_homomorphic_agg<false>(mc, gu, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads).distinct_groups;
}

inline MultiRgGroupByRes multi_rg_homomorphic_groupby_count(const MultiRgCol& mc, const GlobalLexUnion& gu,
                                                            const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                            const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    return multi_rg_homomorphic_agg<true>(mc, gu, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads);
}

// ============================================================================
// 3. Whole-Value Sorted Dictionary (Cpp_DICT) & Fast/Algebraic FSST-255 Rivals
// ============================================================================
struct WholeValueDictCol {
    uint32_t N = 0;
    uint32_t D = 0;
    bool use_u16 = false;
    uint32_t empty_code = UINT32_MAX;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint16_t> codes16;
    std::vector<uint32_t> codes32;

    inline uint32_t code_at(uint32_t row) const {
        return use_u16 ? static_cast<uint32_t>(codes16[row]) : codes32[row];
    }
    inline std::string_view str_of_code(uint32_t c) const {
        return std::string_view(reinterpret_cast<const char*>(arena.data() + arena_offs[c]),
                                arena_offs[c + 1] - arena_offs[c]);
    }
    double active_mb() const {
        double c_bytes = use_u16 ? (codes16.size() * 2.0) : (codes32.size() * 4.0);
        return (c_bytes + arena.size() + arena_offs.size() * 4.0) / (1024.0 * 1024.0);
    }
};

WholeValueDictCol build_whole_dict_col(const Corpus& c, int n_threads) {
    WholeValueDictCol dc;
    dc.N = c.N;
    if (c.N == 0) return dc;
    int nt = std::max(1, n_threads);

    // Parallel sharded deduplication (64 shards) -> fast O(N) build
    constexpr int P = 64;
    struct StrRef { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<StrRef>>> scatter(nt, std::vector<std::vector<StrRef>>(P));
    std::vector<uint64_t> row_h(c.N);

    auto hash_slice = [&](int t, uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint64_t h = mix64(raw_hash61(c.ptr(i), c.len(i)));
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
        std::vector<uint32_t> vals;  // sample row OR sorted code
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
            size_t tot = 0;
            for (int t = 0; t < nt; ++t) tot += scatter[t][p].size();
            HTab& tb = tabs[p];
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot / 2 + 16) cap <<= 1;  // initial size, grow if needed
            tb.hkeys.assign(cap, 0ULL); tb.vals.assign(cap, 0U); tb.used.assign(cap, 0);
            size_t filled = 0;
            auto insert_item = [&](uint64_t h, uint32_t row) {
                if ((filled + 1) * 2 >= tb.used.size()) {
                    size_t ncap = tb.used.size() * 2;
                    std::vector<uint64_t> nh(ncap, 0ULL);
                    std::vector<uint32_t> nv(ncap, 0U);
                    std::vector<uint8_t> nu(ncap, 0);
                    size_t nmask = ncap - 1;
                    for (size_t j = 0; j < tb.used.size(); ++j) {
                        if (tb.used[j]) {
                            size_t idx = (tb.hkeys[j] >> 6) & nmask;
                            while (nu[idx]) idx = (idx + 1) & nmask;
                            nu[idx] = 1; nh[idx] = tb.hkeys[j]; nv[idx] = tb.vals[j];
                        }
                    }
                    tb.hkeys.swap(nh); tb.vals.swap(nv); tb.used.swap(nu);
                }
                size_t mask = tb.used.size() - 1;
                size_t idx = (h >> 6) & mask;
                while (true) {
                    if (!tb.used[idx]) {
                        tb.used[idx] = 1; tb.hkeys[idx] = h; tb.vals[idx] = row; ++filled;
                        tb.uniq_rows.push_back(row);
                        return;
                    }
                    if (tb.hkeys[idx] == h) {
                        uint32_t r0 = tb.vals[idx];
                        if (c.len(r0) == c.len(row) && (c.len(r0) == 0 || std::memcmp(c.ptr(r0), c.ptr(row), c.len(r0)) == 0))
                            return;
                    }
                    idx = (idx + 1) & mask;
                }
            };
            for (int t = 0; t < nt; ++t) {
                for (const StrRef& sr : scatter[t][p]) insert_item(sr.h, sr.row);
            }
            tb.mask = tb.used.size() - 1;
        }
    };
    if (nt == 1) build_shards();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(build_shards);
        for (auto& th : ts) th.join();
    }

    std::vector<uint32_t> uniq_rids;
    for (int p = 0; p < P; ++p) uniq_rids.insert(uniq_rids.end(), tabs[p].uniq_rows.begin(), tabs[p].uniq_rows.end());
    dc.D = static_cast<uint32_t>(uniq_rids.size());
    dc.use_u16 = (dc.D <= 65535U);

    // Parallel lexicographical sort of the D unique rows
    auto sorted_uniq_rids = parallel_sort_duck12b_src(c, uniq_rids.data(), dc.D, nt);

    dc.arena_offs.resize(static_cast<size_t>(dc.D) + 1, 0);
    size_t tot_bytes = 0;
    for (uint32_t code = 0; code < dc.D; ++code) {
        uint32_t r = sorted_uniq_rids[code];
        uint32_t l = c.len(r);
        if (l == 0) dc.empty_code = code;
        dc.arena_offs[code] = static_cast<uint32_t>(tot_bytes);
        tot_bytes += l;
    }
    dc.arena_offs[dc.D] = static_cast<uint32_t>(tot_bytes);
    dc.arena.resize(tot_bytes);
    for (uint32_t code = 0; code < dc.D; ++code) {
        uint32_t r = sorted_uniq_rids[code];
        uint32_t l = c.len(r);
        if (l > 0) std::memcpy(dc.arena.data() + dc.arena_offs[code], c.ptr(r), l);
    }

    // Update hash table vals from sample row -> assigned sorted dict code
    std::atomic<int> next_upd{0};
    auto upd_w = [&]() {
        while (true) {
            int p = next_upd.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            HTab& tb = tabs[p];
            if (tb.used.empty()) continue;
            for (size_t j = 0; j < tb.used.size(); ++j) {
                if (!tb.used[j]) continue;
                uint32_t sr = tb.vals[j];
                std::string_view sv = c.view(sr);
                uint32_t lo = 0, hi = dc.D;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (dc.str_of_code(mid) < sv) lo = mid + 1;
                    else hi = mid;
                }
                tb.vals[j] = lo;
            }
        }
    };
    if (nt == 1) upd_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(upd_w);
        for (auto& th : ts) th.join();
    }

    if (dc.use_u16) dc.codes16.resize(c.N); else dc.codes32.resize(c.N);
    auto enc_slice = [&](uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint64_t h = row_h[i];
            const HTab& tb = tabs[h & (P - 1)];
            size_t idx = (h >> 6) & tb.mask;
            uint32_t code = 0;
            const uint8_t* rp = c.ptr(i);
            uint32_t rl = c.len(i);
            while (true) {
                if (tb.hkeys[idx] == h) {
                    uint32_t cd = tb.vals[idx];
                    uint32_t dl = dc.arena_offs[cd + 1] - dc.arena_offs[cd];
                    if (dl == rl && (dl == 0 || std::memcmp(dc.arena.data() + dc.arena_offs[cd], rp, rl) == 0)) {
                        code = cd; break;
                    }
                }
                idx = (idx + 1) & tb.mask;
            }
            if (dc.use_u16) dc.codes16[i] = static_cast<uint16_t>(code);
            else dc.codes32[i] = code;
        }
    };
    if (nt == 1 || c.N < 8192) enc_slice(0, c.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back(enc_slice, s, e);
        }
        for (auto& th : ts) th.join();
    }
    return dc;
}

std::pair<uint32_t, uint32_t> dict_bound_codes(const WholeValueDictCol& dc,
                                               const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                               const uint8_t* hi, uint32_t hi_l, bool inc_hi) {
    int lu = raw_cmp(lo, lo_l, hi, hi_l);
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi)) || dc.D == 0) return {1U, 0U};
    std::string_view sv_lo(reinterpret_cast<const char*>(lo), lo_l);
    std::string_view sv_hi(reinterpret_cast<const char*>(hi), hi_l);
    uint32_t l = 0, r = dc.D;
    while (l < r) {
        uint32_t m = l + ((r - l) >> 1);
        std::string_view sm = dc.str_of_code(m);
        bool ok = inc_lo ? (sm >= sv_lo) : (sm > sv_lo);
        if (ok) r = m; else l = m + 1;
    }
    uint32_t c_lo = l;
    l = c_lo; r = dc.D;
    while (l < r) {
        uint32_t m = l + ((r - l) >> 1);
        std::string_view sm = dc.str_of_code(m);
        bool ok = inc_hi ? (sm <= sv_hi) : (sm < sv_hi);
        if (ok) l = m + 1; else r = m;
    }
    return {c_lo, l};  // half-open [c_lo, c_hi)
}

uint64_t dict_parallel_range(const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                             const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    auto [c_lo, c_hi] = dict_bound_codes(dc, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (c_lo >= c_hi) return 0;
    int nt = std::max(1, n_threads);
    auto slice_fn = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        if (dc.use_u16) {
            const uint16_t* p = dc.codes16.data();
            uint16_t cl = static_cast<uint16_t>(c_lo), ch = static_cast<uint16_t>(c_hi);
            for (uint32_t i = s; i < e; ++i) cnt += (p[i] >= cl && p[i] < ch);
        } else {
            const uint32_t* p = dc.codes32.data();
            for (uint32_t i = s; i < e; ++i) cnt += (p[i] >= c_lo && p[i] < c_hi);
        }
        return cnt;
    };
    if (nt == 1 || dc.N < 8192) return slice_fn(0, dc.N);
    std::vector<uint64_t> loc(nt, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_fn(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

std::pair<uint32_t, uint32_t> dict_parallel_minmax(const WholeValueDictCol& dc, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
        uint32_t mn_c = UINT32_MAX, mx_c = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t c = dc.code_at(i);
            if (c == dc.empty_code) continue;
            if (mn == UINT32_MAX || c < mn_c) { mn_c = c; mn = i; }
            if (mx == UINT32_MAX || c > mx_c) { mx_c = c; mx = i; }
        }
        return std::make_pair(mn, mx);
    };
    if (nt == 1 || dc.N < 8192) return slice_mm(0, dc.N);
    std::vector<std::pair<uint32_t, uint32_t>> loc(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_mm(s, e); });
    }
    for (auto& th : ts) th.join();
    uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
    for (auto [lmn, lmx] : loc) {
        if (lmn != UINT32_MAX && (mn == UINT32_MAX || dc.code_at(lmn) < dc.code_at(mn) || (dc.code_at(lmn) == dc.code_at(mn) && lmn < mn))) mn = lmn;
        if (lmx != UINT32_MAX && (mx == UINT32_MAX || dc.code_at(lmx) > dc.code_at(mx) || (dc.code_at(lmx) == dc.code_at(mx) && lmx < mx))) mx = lmx;
    }
    return {mn, mx};
}

std::vector<uint32_t> dict_parallel_topk_desc(const WholeValueDictCol& dc, uint32_t K, int n_threads) {
    if (K == 0 || dc.N == 0) return {};
    int nt = std::max(1, n_threads);
    auto slice_tk = [&](const uint32_t* sub, uint32_t sn) {
        struct Item { uint32_t c, r; };
        auto worse = [](const Item& a, const Item& b) {
            return (a.c != b.c) ? (a.c > b.c) : (a.r < b.r);  // min-heap root = worst top-K
        };
        std::vector<Item> hp; hp.reserve(K);
        for (uint32_t pos = 0; pos < sn; ++pos) {
            uint32_t r = sub ? sub[pos] : pos;
            uint32_t c = dc.code_at(r);
            if (hp.size() < K) { hp.push_back({c, r}); std::push_heap(hp.begin(), hp.end(), worse); }
            else if (c > hp.front().c || (c == hp.front().c && r < hp.front().r)) {
                std::pop_heap(hp.begin(), hp.end(), worse); hp.back() = {c, r}; std::push_heap(hp.begin(), hp.end(), worse);
            }
        }
        std::sort(hp.begin(), hp.end(), worse);
        std::vector<uint32_t> out(hp.size());
        for (size_t i = 0; i < hp.size(); ++i) out[i] = hp[i].r;
        return out;
    };
    if (nt == 1 || dc.N < 8192) return slice_tk(nullptr, dc.N);
    std::vector<std::vector<uint32_t>> locs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            struct Item { uint32_t c, r; };
            auto worse = [](const Item& a, const Item& b) { return (a.c != b.c) ? (a.c > b.c) : (a.r < b.r); };
            std::vector<Item> hp; hp.reserve(K);
            for (uint32_t i = s; i < e; ++i) {
                uint32_t c = dc.code_at(i);
                if (hp.size() < K) { hp.push_back({c, i}); std::push_heap(hp.begin(), hp.end(), worse); }
                else if (c > hp.front().c || (c == hp.front().c && i < hp.front().r)) {
                    std::pop_heap(hp.begin(), hp.end(), worse); hp.back() = {c, i}; std::push_heap(hp.begin(), hp.end(), worse);
                }
            }
            std::sort(hp.begin(), hp.end(), worse);
            locs[t].resize(hp.size());
            for (size_t k = 0; k < hp.size(); ++k) locs[t][k] = hp[k].r;
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cands; cands.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : locs) cands.insert(cands.end(), v.begin(), v.end());
    return slice_tk(cands.data(), static_cast<uint32_t>(cands.size()));
}

std::vector<uint32_t> dict_parallel_sort(const WholeValueDictCol& dc, int n_threads) {
    struct Entry { uint32_t c, r; };
    auto sort_sub = [&](const uint32_t* sub, uint32_t sn) {
        std::vector<Entry> arr(sn);
        for (uint32_t i = 0; i < sn; ++i) {
            uint32_t r = sub ? sub[i] : i;
            arr[i] = {dc.code_at(r), r};
        }
        std::sort(arr.begin(), arr.end(), [](const Entry& a, const Entry& b) {
            return (a.c != b.c) ? (a.c < b.c) : (a.r < b.r);
        });
        std::vector<uint32_t> perm(sn);
        for (uint32_t i = 0; i < sn; ++i) perm[i] = arr[i].r;
        return perm;
    };
    return parallel_sample_sort_rids(
        nullptr, dc.N, n_threads,
        sort_sub,
        [&](uint32_t a, uint32_t b) {
            uint32_t ca = dc.code_at(a), cb = dc.code_at(b);
            return (ca < cb) ? -1 : (ca > cb ? 1 : 0);
        });
}

uint64_t dict_parallel_range_distinct(const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                      const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    auto [c_lo, c_hi] = dict_bound_codes(dc, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (c_lo >= c_hi) return 0;
    uint32_t span = c_hi - c_lo;
    int nt = std::max(1, n_threads);
    if (nt == 1 || dc.N < 8192) {
        std::vector<uint8_t> seen(span, 0);
        for (uint32_t i = 0; i < dc.N; ++i) {
            uint32_t c = dc.code_at(i);
            if (c >= c_lo && c < c_hi) seen[c - c_lo] = 1;
        }
        uint64_t u = 0; for (uint8_t b : seen) u += b; return u;
    }
    std::vector<std::vector<uint8_t>> lseen(nt, std::vector<uint8_t>(span, 0));
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint8_t* ptr = lseen[t].data();
            for (uint32_t i = s; i < e; ++i) {
                uint32_t c = dc.code_at(i);
                if (c >= c_lo && c < c_hi) ptr[c - c_lo] = 1;
            }
        });
    }
    for (auto& th : ts) th.join();
    uint64_t u = 0;
    for (uint32_t k = 0; k < span; ++k) {
        uint8_t hit = 0;
        for (int t = 0; t < nt; ++t) hit |= lseen[t][k];
        u += hit;
    }
    return u;
}

// Fast Word-Table FSST-255 (supports BOTH FastDec libfsst-style decoding AND LexToken zero-decode algebra!)
struct FsstPhysCol {
    LexDict dict;
    uint16_t sym_to_lex[255]{};
    uint16_t esc_to_lex[256]{};
    uint64_t sym_word[255]{};
    uint8_t sym_len_fast[255]{};
    uint32_t N = 0;
    uint32_t max_raw_len = 16;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> buf;

    double active_mb(bool include_lex_meta = true) const {
        double meta = include_lex_meta
            ? (static_cast<double>(dict.persistent_bytes()) + sizeof(sym_to_lex) + sizeof(esc_to_lex))
            : (static_cast<double>(sizeof(sym_word)) + sizeof(sym_len_fast));
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(buf.size()) + meta) / (1024.0 * 1024.0);
    }

    inline uint32_t decode_row_fast(uint32_t row, uint8_t* dst) const {
        const uint8_t* p = buf.data() + offs[row];
        const uint8_t* end = buf.data() + offs[row + 1];
        uint32_t out = 0;
        while (p < end) {
            uint8_t c = *p++;
            if (LIKELY(c != 0xFF)) {
                std::memcpy(dst + out, &sym_word[c], 8);
                out += sym_len_fast[c];
            } else {
                dst[out++] = *p++;
            }
        }
        return out;
    }

    inline void decode_row_into(uint32_t row, std::string& out) const {
        out.resize(max_raw_len + 16U);
        uint32_t l = decode_row_fast(row, reinterpret_cast<uint8_t*>(out.data()));
        out.resize(l);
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
    std::fill(std::begin(fc.sym_word), std::end(fc.sym_word), 0ULL);
    std::fill(std::begin(fc.sym_len_fast), std::end(fc.sym_len_fast), static_cast<uint8_t>(0));
    for (uint32_t i = 0; i < n_phys; ++i) {
        fc.sym_to_lex[i] = static_cast<uint16_t>(std::lower_bound(fc.dict.toks.begin(), fc.dict.toks.end(), phys_syms[i]) - fc.dict.toks.begin());
        fc.sym_len_fast[i] = static_cast<uint8_t>(phys_syms[i].size());
        std::memcpy(&fc.sym_word[i], phys_syms[i].data(), fc.sym_len_fast[i]);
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

// Fast-dec FSST-255 operators (same C++17 parallel scaffolding as LexToken!)
uint64_t fsst_fastdec_range(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                            const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    auto eval_s = [&](uint32_t s, uint32_t e) {
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U, 0);
        uint8_t* dp = scratch.data();
        uint64_t c = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fc.decode_row_fast(i, dp);
            int lc = raw_cmp(dp, dl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(dp, dl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
            }
        }
        return c;
    };
    if (nt == 1 || fc.N < 8192) return eval_s(0, fc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = eval_s(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

std::pair<uint32_t, uint32_t> fsst_fastdec_minmax(const FsstPhysCol& fc, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        std::vector<uint8_t> tmp(fc.max_raw_len + 16U, 0), mn_b(fc.max_raw_len + 16U, 0), mx_b(fc.max_raw_len + 16U, 0);
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX, mn_l = 0, mx_l = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t l = fc.decode_row_fast(i, tmp.data());
            if (l == 0) continue;
            if (mn == UINT32_MAX) {
                mn = mx = i; mn_l = mx_l = l;
                std::memcpy(mn_b.data(), tmp.data(), l);
                std::memcpy(mx_b.data(), tmp.data(), l);
                continue;
            }
            int r1 = raw_cmp(tmp.data(), l, mn_b.data(), mn_l);
            if (r1 < 0 || (r1 == 0 && i < mn)) { mn = i; mn_l = l; std::memcpy(mn_b.data(), tmp.data(), l); }
            int r2 = raw_cmp(tmp.data(), l, mx_b.data(), mx_l);
            if (r2 > 0 || (r2 == 0 && i < mx)) { mx = i; mx_l = l; std::memcpy(mx_b.data(), tmp.data(), l); }
        }
        return std::make_pair(mn, mx);
    };
    if (nt == 1 || fc.N < 8192) return slice_mm(0, fc.N);
    std::vector<std::pair<uint32_t, uint32_t>> loc(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_mm(s, e); });
    }
    for (auto& th : ts) th.join();
    std::string sa, sb;
    uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
    for (auto [lmn, lmx] : loc) {
        if (lmn != UINT32_MAX) {
            if (mn == UINT32_MAX) mn = lmn;
            else { fc.decode_row_into(lmn, sa); fc.decode_row_into(mn, sb); if (sa < sb || (sa == sb && lmn < mn)) mn = lmn; }
        }
        if (lmx != UINT32_MAX) {
            if (mx == UINT32_MAX) mx = lmx;
            else { fc.decode_row_into(lmx, sa); fc.decode_row_into(mx, sb); if (sa > sb || (sa == sb && lmx < mx)) mx = lmx; }
        }
    }
    return {mn, mx};
}

std::vector<uint32_t> fsst_fastdec_topk_desc(const FsstPhysCol& fc, uint32_t K, int n_threads) {
    if (K == 0 || fc.N == 0) return {};
    int nt = std::max(1, n_threads);
    auto slice_tk = [&](uint32_t s, uint32_t e) {
        struct Item { std::string str; uint32_t row; };
        auto worse = [](const Item& a, const Item& b) {
            return (a.str != b.str) ? (a.str > b.str) : (a.row < b.row);
        };
        std::vector<Item> hp; hp.reserve(K);
        std::vector<uint8_t> tmp(fc.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t l = fc.decode_row_fast(i, tmp.data());
            std::string_view sv(reinterpret_cast<const char*>(tmp.data()), l);
            if (hp.size() < K) {
                hp.push_back({std::string(sv), i});
                std::push_heap(hp.begin(), hp.end(), worse);
            } else if (sv > hp.front().str || (sv == hp.front().str && i < hp.front().row)) {
                std::pop_heap(hp.begin(), hp.end(), worse);
                hp.back().str.assign(sv.data(), sv.size()); hp.back().row = i;
                std::push_heap(hp.begin(), hp.end(), worse);
            }
        }
        std::sort(hp.begin(), hp.end(), worse);
        std::vector<uint32_t> out(hp.size());
        for (size_t k = 0; k < hp.size(); ++k) out[k] = hp[k].row;
        return out;
    };
    if (nt == 1 || fc.N < 8192) return slice_tk(0, fc.N);
    std::vector<std::vector<uint32_t>> locs(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { locs[t] = slice_tk(s, e); });
    }
    for (auto& th : ts) th.join();
    struct CItem { std::string str; uint32_t row; };
    std::vector<CItem> cands; cands.reserve(static_cast<size_t>(nt) * K);
    std::string tmp;
    for (int t = 0; t < nt; ++t) {
        for (uint32_t r : locs[t]) { fc.decode_row_into(r, tmp); cands.push_back({tmp, r}); }
    }
    uint32_t keep = std::min<uint32_t>(K, static_cast<uint32_t>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(), [](const CItem& a, const CItem& b) {
        return (a.str != b.str) ? (a.str > b.str) : (a.row < b.row);
    });
    std::vector<uint32_t> out(keep);
    for (uint32_t k = 0; k < keep; ++k) out[k] = cands[k].row;
    return out;
}

Raw32Col fsst_fastdec_materialize_all(const FsstPhysCol& fc, int n_threads) {
    Raw32Col dec;
    dec.N = fc.N;
    dec.offs.resize(static_cast<size_t>(fc.N) + 1, 0);
    int nt = std::max(1, n_threads);
    if (nt == 1 || fc.N < 4096) {
        dec.data.resize(static_cast<size_t>(fc.buf.size()) * 3ULL + 1024ULL);
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U);
        size_t pos = 0;
        for (uint32_t i = 0; i < fc.N; ++i) {
            uint32_t l = fc.decode_row_fast(i, scratch.data());
            if (pos + l + 16 > dec.data.size()) dec.data.resize(dec.data.size() * 2 + l + 1024);
            std::memcpy(dec.data.data() + pos, scratch.data(), l);
            dec.offs[i] = static_cast<uint32_t>(pos);
            pos += l;
        }
        dec.offs[fc.N] = static_cast<uint32_t>(pos);
        dec.data.resize(pos);
        return dec;
    }
    std::vector<std::vector<uint8_t>> ldata(nt);
    std::vector<std::vector<uint32_t>> loffs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s;
            loffs[t].resize(static_cast<size_t>(rn) + 1);
            size_t cap = static_cast<size_t>(fc.offs[e] - fc.offs[s]) * 3ULL + fc.max_raw_len + 256ULL;
            ldata[t].resize(cap);
            size_t pos = 0;
            for (uint32_t i = 0; i < rn; ++i) {
                if (pos + fc.max_raw_len + 32 > ldata[t].size()) ldata[t].resize(ldata[t].size() * 2 + fc.max_raw_len + 256);
                loffs[t][i] = static_cast<uint32_t>(pos);
                pos += fc.decode_row_fast(s + i, ldata[t].data() + pos);
            }
            loffs[t][rn] = static_cast<uint32_t>(pos);
            ldata[t].resize(pos);
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> boff(nt + 1, 0);
    for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + ldata[t].size();
    dec.data.resize(boff[nt]);
    ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t bo = static_cast<uint32_t>(boff[t]);
            for (uint32_t i = 0; i < e - s; ++i) dec.offs[s + i] = bo + loffs[t][i];
            if (!ldata[t].empty()) std::memcpy(dec.data.data() + bo, ldata[t].data(), ldata[t].size());
        });
    }
    for (auto& th : ts) th.join();
    dec.offs[fc.N] = static_cast<uint32_t>(boff[nt]);
    return dec;
}

std::vector<uint32_t> fsst_fastdec_sort(const FsstPhysCol& fc, int n_threads) {
    Raw32Col dec = fsst_fastdec_materialize_all(fc, n_threads);
    return parallel_sort_duck12b_src(dec, nullptr, dec.N, n_threads);
}

uint64_t fsst_fastdec_range_distinct(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                     const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h; std::string val; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int t, uint32_t s, uint32_t e) {
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fc.decode_row_fast(i, scratch.data());
            int lc = raw_cmp(scratch.data(), dl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(scratch.data(), dl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) {
                    uint64_t h = mix64(raw_hash61(scratch.data(), dl));
                    buckets[t][h & (P - 1)].push_back({h, std::string(reinterpret_cast<const char*>(scratch.data()), dl)});
                }
            }
        }
    };
    if (nt == 1 || fc.N < 8192) collect_s(0, 0, fc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint64_t> sd(P, 0); std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            std::unordered_set<std::string> set;
            for (int t = 0; t < nt; ++t) for (auto& x : buckets[t][p]) set.insert(std::move(x.val));
            sd[p] = set.size();
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    uint64_t ans = 0; for (uint64_t v : sd) ans += v; return ans;
}

// Pure Algebraic LexToken operators on the IDENTICAL compressed FsstPhysCol stream (zero decoding!)
struct FsstLexRowIter {
    const FsstPhysCol& fc;
    uint32_t pos, en;
    inline bool next_lex(uint16_t& out_tok) {
        if (pos >= en) return false;
        uint8_t c = fc.buf[pos++];
        out_tok = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pos++]];
        return true;
    }
};

inline int fsst_lex_cmp_bound(const FsstPhysCol& fc, uint32_t st, uint32_t en, const BoundSpec& bs) {
    uint32_t pos = st, d = 0, plen = static_cast<uint32_t>(bs.pat.size());
    while (true) {
        if (pos == en) return (d == plen) ? 0 : -1;
        if (d == plen) return 1;
        const BoundSpec::Step& step = bs.steps[d];
        uint8_t c = fc.buf[pos++];
        uint16_t t = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pos++]];
        if (t < step.lo_b) return -1;
        if (t >= step.r_gt) return 1;
        if (t == step.r_eq) return (pos == en) ? 0 : 1;
        uint8_t L = fc.dict.tok_len[t];
        if (L < plen - d && bs.pref_row(d)[L] == t) { d += L; continue; }
        return -1;
    }
}

uint64_t fsst_lex_range(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                        const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    RangeGate rg = compile_range_gate(fc.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return 0;
    std::array<uint8_t, 255> sym_lut{};
    std::array<uint8_t, 256> esc_lut{};
    for (int i = 0; i < 255; ++i) sym_lut[i] = (fc.sym_to_lex[i] != 0xFFFF) ? rg.lut0[fc.sym_to_lex[i]] : 0;
    for (int b = 0; b < 256; ++b) esc_lut[b] = rg.lut0[fc.esc_to_lex[b]];
    auto eval_s = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        const uint8_t emp = rg.empty_pass;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            uint8_t code = emp;
            if (LIKELY(st < en)) {
                uint8_t c0 = fc.buf[st];
                code = LIKELY(c0 != 0xFF) ? sym_lut[c0] : esc_lut[fc.buf[st + 1]];
                if (UNLIKELY(code == 2)) {
                    int lc = fsst_lex_cmp_bound(fc, st, en, rg.bsL);
                    if (!(inc_lo ? (lc >= 0) : (lc > 0))) code = 0;
                    else {
                        int uc = fsst_lex_cmp_bound(fc, st, en, rg.bsU);
                        code = (inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0;
                    }
                }
            }
            cnt += code;
        }
        return cnt;
    };
    int nt = std::max(1, n_threads);
    if (nt == 1 || fc.N < 8192) return eval_s(0, fc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = eval_s(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

inline int fsst_lex_cmp_rows(const FsstPhysCol& fc, uint32_t ra, uint32_t rb) {
    uint32_t pa = fc.offs[ra], ea = fc.offs[ra + 1];
    uint32_t pb = fc.offs[rb], eb = fc.offs[rb + 1];
    uint32_t oa = 0, ob = 0;
    uint16_t xa = 0, yb = 0;
    auto fetch_a = [&]() -> bool {
        if (pa >= ea) return false;
        uint8_t c = fc.buf[pa++];
        xa = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pa++]];
        return true;
    };
    auto fetch_b = [&]() -> bool {
        if (pb >= eb) return false;
        uint8_t c = fc.buf[pb++];
        yb = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pb++]];
        return true;
    };
    while (true) {
        if (oa == 0 && ob == 0) {
            bool ha = fetch_a(), hb = fetch_b();
            while (ha && hb && xa == yb) { ha = fetch_a(); hb = fetch_b(); }
            if (!ha && !hb) return 0;
            if (!ha) return -1;
            if (!hb) return 1;
            if (xa < yb) { if (yb > fc.dict.subtree_end[xa]) return -1; ob = fc.dict.tok_len[xa]; if (!fetch_a()) return -1; }
            else { if (xa > fc.dict.subtree_end[yb]) return 1; oa = fc.dict.tok_len[yb]; if (!fetch_b()) return 1; }
            continue;
        }
        uint32_t rla = fc.dict.tok_len[xa] - oa, rlb = fc.dict.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(fc.dict.ptr(xa) + oa, fc.dict.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        bool need_a = (oa == fc.dict.tok_len[xa]), need_b = (ob == fc.dict.tok_len[yb]);
        if (need_a && need_b) { oa = 0; ob = 0; continue; }
        if (need_a) { oa = 0; if (!fetch_a()) return -1; }
        if (need_b) { ob = 0; if (!fetch_b()) return 1; }
    }
}

std::pair<uint32_t, uint32_t> fsst_lex_minmax(const FsstPhysCol& fc, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
        uint16_t mn_t0 = 0, mn_sub = 0, mx_t0 = 0, mx_lo_b0 = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            if (st == en) continue;
            uint8_t c0 = fc.buf[st];
            uint16_t t0 = LIKELY(c0 != 0xFF) ? fc.sym_to_lex[c0] : fc.esc_to_lex[fc.buf[st + 1]];
            if (mn == UINT32_MAX) {
                mn = mx = i; mn_t0 = mx_t0 = t0; mn_sub = fc.dict.subtree_end[t0];
                mx_lo_b0 = fc.dict.byte_rank[fc.dict.ptr(t0)[0]];
                if (mx_lo_b0 == 0xFFFF) mx_lo_b0 = static_cast<uint16_t>(fc.dict.b_lo[fc.dict.ptr(t0)[0]]);
                continue;
            }
            if (t0 <= mn_sub) {
                int r = (t0 < mn_t0 && mn_t0 > fc.dict.subtree_end[t0]) ? -1 : fsst_lex_cmp_rows(fc, i, mn);
                if (r < 0 || (r == 0 && i < mn)) { mn = i; mn_t0 = t0; mn_sub = fc.dict.subtree_end[t0]; }
            }
            if (t0 >= mx_lo_b0) {
                int r = (t0 < mx_t0 && mx_t0 > fc.dict.subtree_end[t0]) ? -1
                      : ((mx_t0 < t0 && t0 > fc.dict.subtree_end[mx_t0]) ? 1 : fsst_lex_cmp_rows(fc, i, mx));
                if (r > 0 || (r == 0 && i < mx)) {
                    mx = i; mx_t0 = t0;
                    mx_lo_b0 = fc.dict.byte_rank[fc.dict.ptr(t0)[0]];
                    if (mx_lo_b0 == 0xFFFF) mx_lo_b0 = static_cast<uint16_t>(fc.dict.b_lo[fc.dict.ptr(t0)[0]]);
                }
            }
        }
        return std::make_pair(mn, mx);
    };
    if (nt == 1 || fc.N < 8192) return slice_mm(0, fc.N);
    std::vector<std::pair<uint32_t, uint32_t>> loc(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_mm(s, e); });
    }
    for (auto& th : ts) th.join();
    uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
    for (auto [lmn, lmx] : loc) {
        if (lmn != UINT32_MAX && (mn == UINT32_MAX || fsst_lex_cmp_rows(fc, lmn, mn) < 0 || (fsst_lex_cmp_rows(fc, lmn, mn) == 0 && lmn < mn))) mn = lmn;
        if (lmx != UINT32_MAX && (mx == UINT32_MAX || fsst_lex_cmp_rows(fc, lmx, mx) > 0 || (fsst_lex_cmp_rows(fc, lmx, mx) == 0 && lmx < mx))) mx = lmx;
    }
    return {mn, mx};
}

std::vector<uint32_t> fsst_lex_topk_desc(const FsstPhysCol& fc, uint32_t K, int n_threads) {
    if (K == 0 || fc.N == 0) return {};
    auto slice_tk = [&](const uint32_t* sub, uint32_t sn) {
        auto better = [&](uint32_t a, uint32_t b) {
            int r = fsst_lex_cmp_rows(fc, a, b);
            return (r != 0) ? (r > 0) : (a < b);
        };
        std::vector<uint32_t> hp; hp.reserve(K);
        uint32_t thr_id = 0, thr_st = 0, thr_en = 0;
        uint16_t thr_t0 = 0, thr_sub_end0 = 0, thr_lo_b0 = 0;
        auto ref_gate = [&]() {
            thr_id = hp.front(); thr_st = fc.offs[thr_id]; thr_en = fc.offs[thr_id + 1];
            if (thr_st < thr_en) {
                uint8_t c0 = fc.buf[thr_st];
                thr_t0 = LIKELY(c0 != 0xFF) ? fc.sym_to_lex[c0] : fc.esc_to_lex[fc.buf[thr_st + 1]];
                thr_sub_end0 = fc.dict.subtree_end[thr_t0];
                uint8_t b0 = fc.dict.ptr(thr_t0)[0];
                thr_lo_b0 = fc.dict.byte_rank[b0];
                if (thr_lo_b0 == 0xFFFF) thr_lo_b0 = static_cast<uint16_t>(fc.dict.b_lo[b0]);
            } else { thr_t0 = thr_sub_end0 = thr_lo_b0 = 0; }
        };
        for (uint32_t pos = 0; pos < sn; ++pos) {
            uint32_t row = sub ? sub[pos] : pos;
            if (hp.size() < K) {
                hp.push_back(row); std::push_heap(hp.begin(), hp.end(), better);
                if (hp.size() == K) ref_gate();
                continue;
            }
            uint32_t st = fc.offs[row], en = fc.offs[row + 1];
            if (thr_st < thr_en && st < en) {
                uint8_t c0 = fc.buf[st];
                uint16_t t0 = LIKELY(c0 != 0xFF) ? fc.sym_to_lex[c0] : fc.esc_to_lex[fc.buf[st + 1]];
                if (t0 < thr_lo_b0) continue;
                if (t0 < thr_t0 && thr_t0 > fc.dict.subtree_end[t0]) continue;
                if (t0 > thr_sub_end0) goto acc_fl;
            }
            {
                int r = fsst_lex_cmp_rows(fc, row, thr_id);
                if (!(r > 0 || (r == 0 && row < thr_id))) continue;
            }
        acc_fl:
            std::pop_heap(hp.begin(), hp.end(), better); hp.back() = row; std::push_heap(hp.begin(), hp.end(), better); ref_gate();
        }
        std::sort(hp.begin(), hp.end(), better);
        return hp;
    };
    int nt = std::max(1, n_threads);
    if (nt == 1 || fc.N < 8192) return slice_tk(nullptr, fc.N);
    std::vector<std::vector<uint32_t>> locs(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            std::vector<uint32_t> tmp(e - s); std::iota(tmp.begin(), tmp.end(), s);
            locs[t] = slice_tk(tmp.data(), e - s);
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cands; cands.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : locs) cands.insert(cands.end(), v.begin(), v.end());
    return slice_tk(cands.data(), static_cast<uint32_t>(cands.size()));
}

std::vector<uint32_t> fsst_lex_sort(const FsstPhysCol& fc, int n_threads) {
    struct Entry { uint64_t head; uint32_t rid; };
    auto pack_fhead = [&](uint32_t rid) -> uint64_t {
        uint16_t h[4];
        uint32_t pos = fc.offs[rid], en = fc.offs[rid + 1];
        for (int k = 0; k < 4; ++k) {
            if (pos < en) {
                uint8_t c = fc.buf[pos++];
                h[k] = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pos++]];
            } else h[k] = 0xFFFF;
        }
        uint64_t v; std::memcpy(&v, h, 8); return v;
    };
    auto sort_sub = [&](const uint32_t* sub, uint32_t sn) {
        std::vector<Entry> arr(sn);
        for (uint32_t i = 0; i < sn; ++i) { uint32_t r = sub ? sub[i] : i; arr[i] = {pack_fhead(r), r}; }
        std::sort(arr.begin(), arr.end(), [&](const Entry& a, const Entry& b) {
            if (a.head != b.head) {
                uint16_t ha[4], hb[4]; std::memcpy(ha, &a.head, 8); std::memcpy(hb, &b.head, 8);
                for (int k = 0; k < 4; ++k) {
                    if (ha[k] != hb[k]) {
                        if (ha[k] == 0xFFFF) return true;
                        if (hb[k] == 0xFFFF) return false;
                        if (ha[k] < hb[k] && hb[k] > fc.dict.subtree_end[ha[k]]) return true;
                        if (hb[k] < ha[k] && ha[k] > fc.dict.subtree_end[hb[k]]) return false;
                        break;
                    }
                }
            }
            int c = fsst_lex_cmp_rows(fc, a.rid, b.rid);
            return (c != 0) ? (c < 0) : (a.rid < b.rid);
        });
        std::vector<uint32_t> perm(sn);
        for (uint32_t i = 0; i < sn; ++i) perm[i] = arr[i].rid;
        return perm;
    };
    return parallel_sample_sort_rids(
        nullptr, fc.N, n_threads, sort_sub,
        [&](uint32_t a, uint32_t b) { return fsst_lex_cmp_rows(fc, a, b); });
}

uint64_t fsst_lex_range_distinct(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    const uint64_t* powb = get_pow_b61();
    RangeGate rg = compile_range_gate(fc.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return 0;
    std::vector<uint64_t> thash = compute_tok_hash61(fc.dict);
    std::array<uint8_t, 255> sym_lut{}; std::array<uint8_t, 256> esc_lut{};
    for (int i = 0; i < 255; ++i) sym_lut[i] = (fc.sym_to_lex[i] != 0xFFFF) ? rg.lut0[fc.sym_to_lex[i]] : 0;
    for (int b = 0; b < 256; ++b) esc_lut[b] = rg.lut0[fc.esc_to_lex[b]];
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int t, uint32_t s, uint32_t e) {
        const uint8_t emp = rg.empty_pass;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            uint8_t code = emp;
            if (LIKELY(st < en)) {
                uint8_t c0 = fc.buf[st];
                code = LIKELY(c0 != 0xFF) ? sym_lut[c0] : esc_lut[fc.buf[st + 1]];
                if (UNLIKELY(code == 2)) {
                    int lc = fsst_lex_cmp_bound(fc, st, en, rg.bsL);
                    if (!(inc_lo ? (lc >= 0) : (lc > 0))) code = 0;
                    else { int uc = fsst_lex_cmp_bound(fc, st, en, rg.bsU); code = (inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0; }
                }
            }
            if (code) {
                uint64_t poly = 0;
                uint32_t pos = st;
                while (pos < en) {
                    uint8_t c = fc.buf[pos++];
                    uint16_t tok = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pos++]];
                    poly = add_mod61(mul_mod61(poly, powb[fc.dict.tok_len[tok]]), thash[tok]);
                }
                uint64_t h = mix64(poly);
                buckets[t][h & (P - 1)].push_back({h, i});
            }
        }
    };
    if (nt == 1 || fc.N < 8192) collect_s(0, 0, fc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint64_t> sd(P, 0); std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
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
                        if (keys[idx].h == item.h && fsst_lex_cmp_rows(fc, keys[idx].row, item.row) == 0) break;
                        idx = (idx + 1) & mask;
                    }
                }
            }
            sd[p] = uniq;
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    uint64_t ans = 0; for (uint64_t v : sd) ans += v; return ans;
}

// ============================================================================
// 4. Dedicated C++17 1D Interval-Index Rivals (ElemBS & HINT) vs RuleIntervalDir
// ============================================================================
struct RuleTable {
    uint32_t M = 0;
    LexTokCol lo_col, hi_col;
};

RuleTable build_compressed_rule_table(const Corpus& lo_raw, const Corpus& hi_raw, uint32_t max_vocab_in, int n_threads) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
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
    double bridge_dir_ms = 0;
    double probe_ms = 0;
    double index_mb = 0;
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
    if (K == 0) { st.bridge_dir_ms = ms_since(t0, Clock::now()); return st; }

    std::vector<std::vector<uint32_t>> starts(U_E), ends(U_E);
    for (uint32_t m = 0; m < rules.M; ++m) {
        if (lo_bidx[m] < hi_bidx[m] && hi_bidx[m] < U_E) {
            starts[lo_bidx[m]].push_back(m); ends[hi_bidx[m]].push_back(m);
        }
    }
    std::vector<uint32_t> elem_offs(K + 1, 0), elem_rules, nonempty_pref(K + 1, 0), active;
    std::vector<int32_t> pos_in_active(rules.M, -1);
    uint32_t max_d = 0;
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t m : ends[k]) {
            int32_t idx = pos_in_active[m];
            if (idx >= 0) {
                uint32_t last_m = active.back();
                active[idx] = last_m; pos_in_active[last_m] = idx; active.pop_back(); pos_in_active[m] = -1;
            }
        }
        for (uint32_t m : starts[k]) {
            if (pos_in_active[m] < 0) { pos_in_active[m] = static_cast<int32_t>(active.size()); active.push_back(m); }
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
        st.index_mb = (elem_offs.size() * 4.0 + elem_rules.size() * 4.0 + bounds.size() * sizeof(EPt)) / (1024.0 * 1024.0);
        int nt = std::max(1, n_threads);
        struct TRes { uint64_t pairs = 0, sum = 0; };
        std::vector<TRes> tres(nt);
        auto raw_probe = [&](int tid, uint32_t s, uint32_t e) {
            TRes loc;
            for (uint32_t i = s; i < e; ++i) {
                const uint8_t* rp = fact.raw_fallback.ptr(i); uint32_t rl = fact.raw_fallback.len(i);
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

    CrossDictBridge br = build_cross_dict_bridge(fact.dict, dr);
    const LexDict& df = fact.dict;
    struct RuleDirEntry { uint8_t mode = 0; uint32_t k0 = 0; uint32_t k1 = 0; };
    std::vector<RuleDirEntry> dir(df.V);

    for (uint32_t t0_id = 0; t0_id < df.V; ++t0_id) {
        uint16_t tok0 = static_cast<uint16_t>(t0_id);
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
            dir[t0_id] = (elem_offs[k0 + 1] > elem_offs[k0]) ? RuleDirEntry{1, k0, k0 + 1} : RuleDirEntry{0, 0, 0};
            continue;
        }

        auto [has_u, u] = next_prefix_str(df.toks[t0_id]);
        uint32_t k1 = K;
        if (has_u) {
            const uint8_t* up = reinterpret_cast<const uint8_t*>(u.data());
            uint32_t ul = static_cast<uint32_t>(u.size());
            uint32_t blo = lo_u, bhi = U_E;
            while (blo < bhi) {
                uint32_t mid = blo + ((bhi - blo) >> 1);
                uint32_t bl = 0; const uint16_t* bp = rule_tok_ptr(bounds[mid].rid, bounds[mid].is_hi, bl);
                if (cmp_raw_vs_lex_stream(up, ul, dr, bp, bl) <= 0) bhi = mid;
                else blo = mid + 1;
            }
            if (blo == 0) { dir[t0_id] = {0, 0, 0}; continue; }
            k1 = std::min<uint32_t>(blo, K);
        }
        if (k1 <= k0 || nonempty_pref[k1] == nonempty_pref[k0]) { dir[t0_id] = {0, 0, 0}; continue; }
        if (k1 == k0 + 1U && has_u) {
            uint32_t l0 = 0; const uint16_t* p0 = rule_tok_ptr(bounds[k0].rid, bounds[k0].is_hi, l0);
            if (cross_dict_cmp_streams(df, dr, br, &tok0, 1, p0, l0) >= 0) {
                uint32_t l1 = 0; const uint16_t* p1 = rule_tok_ptr(bounds[k0 + 1].rid, bounds[k0 + 1].is_hi, l1);
                const uint8_t* up = reinterpret_cast<const uint8_t*>(u.data());
                uint32_t ul = static_cast<uint32_t>(u.size());
                if (cmp_raw_vs_lex_stream(up, ul, dr, p1, l1) <= 0) { dir[t0_id] = {1, k0, k0 + 1}; continue; }
            }
        }
        dir[t0_id] = {2, k0, k1};
    }
    st.bridge_dir_ms = ms_since(t0, Clock::now());
    st.index_mb = (elem_offs.size() * 4.0 + elem_rules.size() * 4.0 + bounds.size() * sizeof(EPt) +
                   dir.size() * sizeof(RuleDirEntry) + br.exact_in_B.size() * 2.0 +
                   (br.lb_in_B.size() + br.gt_pref_in_B.size()) * 8.0 +
                   (br.lb_in_A.size() + br.gt_pref_in_A.size()) * 8.0) / (1024.0 * 1024.0);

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

// Same-scaffolding C++17 Raw 1D Interval-Index Baselines:
//   1. Cpp_Raw_ElemBS (sorted uncompressed endpoints + CSR elementary active rule lists)
//   2. Cpp_Raw_HINT (hierarchical binary segment index [HINT-style covering partitions] over sorted domain [0, K), O(M log K) space, zero CSR depth blowup!)
//   3. Cpp_FSST_FastDec_ElemBS (word-table fast decoded FSST-255 + ElemBS)
struct RawIntervalIndices {
    uint32_t U_E = 0, K = 0, P_pow2 = 1;
    uint32_t max_depth = 0;
    Raw32Col bounds;
    std::vector<uint64_t> bound_be64;
    std::vector<uint32_t> elem_offs, elem_rules;
    std::vector<uint32_t> hint_offs, hint_rules;
    double elem_build_ms = 0, hint_build_ms = 0;
    double elem_mb = 0, hint_mb = 0;
};

RawIntervalIndices build_raw_interval_indices(const Corpus& rlo, const Corpus& rhi) {
    RawIntervalIndices idx;
    uint32_t M = rlo.N;
    if (M == 0) return idx;

    auto t0 = Clock::now();
    struct EPt { uint32_t rid; uint8_t is_hi; };
    auto ptr_of = [&](const EPt& e) { return e.is_hi ? rhi.ptr(e.rid) : rlo.ptr(e.rid); };
    auto len_of = [&](const EPt& e) { return e.is_hi ? rhi.len(e.rid) : rlo.len(e.rid); };

    std::vector<EPt> epts; epts.reserve(static_cast<size_t>(M) * 2);
    for (uint32_t m = 0; m < M; ++m) {
        if (raw_cmp(rlo.ptr(m), rlo.len(m), rhi.ptr(m), rhi.len(m)) < 0) {
            epts.push_back({m, 0}); epts.push_back({m, 1});
        }
    }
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

    idx.bounds.N = idx.U_E;
    idx.bounds.offs.resize(idx.U_E + 1U, 0);
    idx.bound_be64.resize(idx.U_E);
    size_t bpos = 0;
    for (uint32_t i = 0; i < idx.U_E; ++i) bpos += len_of(bvec[i]);
    idx.bounds.data.resize(bpos);
    size_t wp = 0;
    for (uint32_t i = 0; i < idx.U_E; ++i) {
        uint32_t l = len_of(bvec[i]);
        const uint8_t* p = ptr_of(bvec[i]);
        idx.bounds.offs[i] = static_cast<uint32_t>(wp);
        if (l > 0) std::memcpy(idx.bounds.data.data() + wp, p, l);
        idx.bound_be64[i] = load_be64_pad(p, l, 0);
        wp += l;
    }
    idx.bounds.offs[idx.U_E] = static_cast<uint32_t>(wp);

    // 1. ElemBS CSR build
    std::vector<std::vector<uint32_t>> starts(idx.U_E), ends(idx.U_E);
    for (uint32_t m = 0; m < M; ++m) {
        if (lo_b[m] < hi_b[m] && hi_b[m] < idx.U_E) { starts[lo_b[m]].push_back(m); ends[hi_b[m]].push_back(m); }
    }
    idx.elem_offs.assign(idx.K + 1U, 0);
    std::vector<uint32_t> active; std::vector<int32_t> pos_in_active(M, -1);
    for (uint32_t k = 0; k < idx.K; ++k) {
        for (uint32_t m : ends[k]) {
            int32_t id = pos_in_active[m];
            if (id >= 0) { uint32_t lm = active.back(); active[id] = lm; pos_in_active[lm] = id; active.pop_back(); pos_in_active[m] = -1; }
        }
        for (uint32_t m : starts[k]) {
            if (pos_in_active[m] < 0) { pos_in_active[m] = static_cast<int32_t>(active.size()); active.push_back(m); }
        }
        if (active.size() > idx.max_depth) idx.max_depth = static_cast<uint32_t>(active.size());
        idx.elem_rules.insert(idx.elem_rules.end(), active.begin(), active.end());
        idx.elem_offs[k + 1] = static_cast<uint32_t>(idx.elem_rules.size());
    }
    auto t1 = Clock::now();
    idx.elem_build_ms = ms_since(t0, t1);
    idx.elem_mb = (idx.bounds.size_mb() * 1024.0 * 1024.0 + idx.bound_be64.size() * 8.0 +
                   idx.elem_offs.size() * 4.0 + idx.elem_rules.size() * 4.0) / (1024.0 * 1024.0);

    // 2. HINT-style 1D Binary Hierarchical Index build over [0, K)
    auto th0 = Clock::now();
    uint32_t pw = 1; while (pw < idx.K) pw <<= 1;
    idx.P_pow2 = pw;
    std::vector<std::vector<uint32_t>> nodes(2U * pw);
    for (uint32_t m = 0; m < M; ++m) {
        if (!(lo_b[m] < hi_b[m] && hi_b[m] < idx.U_E)) continue;
        uint32_t l = lo_b[m] + pw, r = hi_b[m] + pw;
        while (l < r) {
            if (l & 1U) nodes[l++].push_back(m);
            if (r & 1U) nodes[--r].push_back(m);
            l >>= 1; r >>= 1;
        }
    }
    idx.hint_offs.assign(2U * pw + 1U, 0);
    size_t tot_hr = 0;
    for (uint32_t u = 1; u < 2U * pw; ++u) {
        idx.hint_offs[u] = static_cast<uint32_t>(tot_hr);
        tot_hr += nodes[u].size();
    }
    idx.hint_offs[2U * pw] = static_cast<uint32_t>(tot_hr);
    idx.hint_rules.reserve(tot_hr);
    for (uint32_t u = 1; u < 2U * pw; ++u) {
        idx.hint_rules.insert(idx.hint_rules.end(), nodes[u].begin(), nodes[u].end());
    }
    auto th1 = Clock::now();
    idx.hint_build_ms = idx.elem_build_ms + ms_since(th0, th1);  // endpoint sort/dedup + hierarchy build
    idx.hint_mb = (idx.bounds.size_mb() * 1024.0 * 1024.0 + idx.bound_be64.size() * 8.0 +
                   idx.hint_offs.size() * 4.0 + idx.hint_rules.size() * 4.0) / (1024.0 * 1024.0);
    return idx;
}

inline uint32_t find_elem_bucket_raw(const RawIntervalIndices& idx, const uint8_t* rp, uint32_t rl, uint64_t rbe64) {
    uint32_t lo_u = 0, hi_u = idx.U_E;
    while (lo_u < hi_u) {
        uint32_t mid = lo_u + ((hi_u - lo_u) >> 1);
        uint64_t bbe = idx.bound_be64[mid];
        bool lt = (rbe64 != bbe) ? (rbe64 < bbe) : (raw_cmp(rp, rl, idx.bounds.ptr(mid), idx.bounds.len(mid)) < 0);
        if (lt) hi_u = mid;
        else lo_u = mid + 1;
    }
    return lo_u;  // in [1, K] iff covered
}

RuleJoinStats run_raw_elembs_join(const Raw32Col& fact, const RawIntervalIndices& idx, int n_threads) {
    RuleJoinStats st; st.bridge_dir_ms = idx.elem_build_ms; st.index_mb = idx.elem_mb;
    st.num_elem_buckets = idx.K; st.max_overlap_depth = idx.max_depth;
    if (idx.K == 0 || fact.N == 0) return st;
    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0; };
    std::vector<TRes> tres(nt);
    auto probe_s = [&](int tid, uint32_t s, uint32_t e) {
        TRes loc;
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* rp = fact.ptr(i); uint32_t rl = fact.len(i);
            uint32_t pos = find_elem_bucket_raw(idx, rp, rl, load_be64_pad(rp, rl, 0));
            if (pos > 0 && pos <= idx.K) {
                uint32_t bkt = pos - 1U;
                for (uint32_t p = idx.elem_offs[bkt]; p < idx.elem_offs[bkt + 1]; ++p) {
                    ++loc.pairs;
                    loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + idx.elem_rules[p] + 1ULL;
                }
            }
        }
        tres[tid] = loc;
    };
    auto tp0 = Clock::now();
    if (nt == 1 || fact.N < 8192) probe_s(0, 0, fact.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact.N) / nt);
            ts.emplace_back(probe_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    st.probe_ms = ms_since(tp0, Clock::now());
    for (const auto& x : tres) { st.pairs += x.pairs; st.checksum += x.sum; }
    return st;
}

RuleJoinStats run_raw_hint_join(const Raw32Col& fact, const RawIntervalIndices& idx, int n_threads) {
    RuleJoinStats st; st.bridge_dir_ms = idx.hint_build_ms; st.index_mb = idx.hint_mb;
    st.num_elem_buckets = idx.K; st.max_overlap_depth = idx.max_depth;
    if (idx.K == 0 || fact.N == 0) return st;
    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0; };
    std::vector<TRes> tres(nt);
    const uint32_t* hoffs = idx.hint_offs.data();
    const uint32_t* hrules = idx.hint_rules.data();
    const uint32_t P2 = idx.P_pow2;
    auto probe_s = [&](int tid, uint32_t s, uint32_t e) {
        TRes loc;
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* rp = fact.ptr(i); uint32_t rl = fact.len(i);
            uint32_t pos = find_elem_bucket_raw(idx, rp, rl, load_be64_pad(rp, rl, 0));
            if (pos > 0 && pos <= idx.K) {
                uint32_t u = (pos - 1U) + P2;
                while (u >= 1U) {
                    for (uint32_t p = hoffs[u]; p < hoffs[u + 1]; ++p) {
                        ++loc.pairs;
                        loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + hrules[p] + 1ULL;
                    }
                    u >>= 1;
                }
            }
        }
        tres[tid] = loc;
    };
    auto tp0 = Clock::now();
    if (nt == 1 || fact.N < 8192) probe_s(0, 0, fact.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact.N) / nt);
            ts.emplace_back(probe_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    st.probe_ms = ms_since(tp0, Clock::now());
    for (const auto& x : tres) { st.pairs += x.pairs; st.checksum += x.sum; }
    return st;
}

RuleJoinStats run_fsst_fastdec_elembs_join(const FsstPhysCol& fact, const RawIntervalIndices& idx, int n_threads) {
    RuleJoinStats st; st.bridge_dir_ms = idx.elem_build_ms; st.index_mb = idx.elem_mb;
    st.num_elem_buckets = idx.K; st.max_overlap_depth = idx.max_depth;
    if (idx.K == 0 || fact.N == 0) return st;
    int nt = std::max(1, n_threads);
    struct TRes { uint64_t pairs = 0, sum = 0; };
    std::vector<TRes> tres(nt);
    auto probe_s = [&](int tid, uint32_t s, uint32_t e) {
        std::vector<uint8_t> scratch(fact.max_raw_len + 16U, 0);
        uint8_t* dp = scratch.data();
        TRes loc;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t rl = fact.decode_row_fast(i, dp);
            uint32_t pos = find_elem_bucket_raw(idx, dp, rl, load_be64_pad(dp, rl, 0));
            if (pos > 0 && pos <= idx.K) {
                uint32_t bkt = pos - 1U;
                for (uint32_t p = idx.elem_offs[bkt]; p < idx.elem_offs[bkt + 1]; ++p) {
                    ++loc.pairs;
                    loc.sum += static_cast<uint64_t>(i) * 1315423911ULL + idx.elem_rules[p] + 1ULL;
                }
            }
        }
        tres[tid] = loc;
    };
    auto tp0 = Clock::now();
    if (nt == 1 || fact.N < 8192) probe_s(0, 0, fact.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fact.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fact.N) / nt);
            ts.emplace_back(probe_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    st.probe_ms = ms_since(tp0, Clock::now());
    for (const auto& x : tres) { st.pairs += x.pairs; st.checksum += x.sum; }
    return st;
}


// ============================================================================
// 5. Same-Scaffolding Raw32Col & LexToken GroupBy / 2-Col Sort / LateMat / Ablations
// ============================================================================
uint64_t raw_parallel_range(const Raw32Col& rc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                            const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    int nt = std::max(1, n_threads);
    auto eval_s = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* rp = rc.ptr(i); uint32_t rl = rc.len(i);
            int lc = raw_cmp(rp, rl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(rp, rl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
            }
        }
        return c;
    };
    if (nt == 1 || rc.N < 8192) return eval_s(0, rc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = eval_s(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

std::pair<uint32_t, uint32_t> raw_parallel_minmax(const Raw32Col& rc, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
        for (uint32_t i = s; i < e; ++i) {
            if (rc.len(i) == 0) continue;
            if (mn == UINT32_MAX) { mn = mx = i; continue; }
            if (raw_cmp(rc.ptr(i), rc.len(i), rc.ptr(mn), rc.len(mn)) < 0) mn = i;
            if (raw_cmp(rc.ptr(i), rc.len(i), rc.ptr(mx), rc.len(mx)) > 0) mx = i;
        }
        return std::make_pair(mn, mx);
    };
    if (nt == 1 || rc.N < 8192) return slice_mm(0, rc.N);
    std::vector<std::pair<uint32_t, uint32_t>> loc(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_mm(s, e); });
    }
    for (auto& th : ts) th.join();
    uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
    for (auto [lmn, lmx] : loc) {
        if (lmn != UINT32_MAX) {
            if (mn == UINT32_MAX) mn = lmn;
            else { int r = raw_cmp(rc.ptr(lmn), rc.len(lmn), rc.ptr(mn), rc.len(mn)); if (r < 0 || (r == 0 && lmn < mn)) mn = lmn; }
        }
        if (lmx != UINT32_MAX) {
            if (mx == UINT32_MAX) mx = lmx;
            else { int r = raw_cmp(rc.ptr(lmx), rc.len(lmx), rc.ptr(mx), rc.len(mx)); if (r > 0 || (r == 0 && lmx < mx)) mx = lmx; }
        }
    }
    return {mn, mx};
}

std::vector<uint32_t> raw_parallel_topk_desc(const Raw32Col& rc, uint32_t K, int n_threads) {
    if (K == 0 || rc.N == 0) return {};
    int nt = std::max(1, n_threads);
    auto slice_tk = [&](uint32_t s, uint32_t e) {
        auto better = [&](uint32_t a, uint32_t b) {
            int r = raw_cmp(rc.ptr(a), rc.len(a), rc.ptr(b), rc.len(b));
            return (r != 0) ? (r > 0) : (a < b);
        };
        std::vector<uint32_t> heap; heap.reserve(K);
        for (uint32_t i = s; i < e; ++i) {
            if (heap.size() < K) { heap.push_back(i); std::push_heap(heap.begin(), heap.end(), better); }
            else if (better(i, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better); heap.back() = i; std::push_heap(heap.begin(), heap.end(), better);
            }
        }
        std::sort(heap.begin(), heap.end(), better);
        return heap;
    };
    if (nt == 1 || rc.N < 8192) return slice_tk(0, rc.N);
    std::vector<std::vector<uint32_t>> loc(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_tk(s, e); });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> all; all.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : loc) all.insert(all.end(), v.begin(), v.end());
    auto better = [&](uint32_t a, uint32_t b) {
        int r = raw_cmp(rc.ptr(a), rc.len(a), rc.ptr(b), rc.len(b));
        return (r != 0) ? (r > 0) : (a < b);
    };
    std::sort(all.begin(), all.end(), better);
    if (all.size() > K) all.resize(K);
    return all;
}

template <bool DoCounts>
MultiRgGroupByRes raw_parallel_agg(const Raw32Col& rc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int t, uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            const uint8_t* rp = rc.ptr(i); uint32_t rl = rc.len(i);
            int lc = raw_cmp(rp, rl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(rp, rl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) {
                    uint64_t h = mix64(raw_hash61(rp, rl));
                    buckets[t][h & (P - 1)].push_back({h, i});
                }
            }
        }
    };
    if (nt == 1 || rc.N < 8192) collect_s(0, 0, rc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * rc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * rc.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<MultiRgGroupByRes> sd(P); std::atomic<int> next_p{0};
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
                for (const Hit& item : buckets[t][p]) {
                    const uint8_t* ip = rc.ptr(item.row); uint32_t il = rc.len(item.row);
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = {item.h, 1ULL, item.row}; ++uniq; break; }
                        if (keys[idx].h == item.h) {
                            uint32_t kl = rc.len(keys[idx].row);
                            if (kl == il && (il == 0 || std::memcmp(rc.ptr(keys[idx].row), ip, il) == 0)) {
                                if constexpr (DoCounts) ++keys[idx].cnt;
                                break;
                            }
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t chk = 0;
            if constexpr (DoCounts) {
                for (size_t i = 0; i < cap; ++i) {
                    if (used[i]) {
                        uint64_t poly = raw_hash61(rc.ptr(keys[i].row), rc.len(keys[i].row));
                        chk += keys[i].cnt * keys[i].cnt * 1315423911ULL + poly;
                    }
                }
            }
            sd[p] = {uniq, chk};
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    MultiRgGroupByRes out;
    for (const auto& sr : sd) { out.distinct_groups += sr.distinct_groups; out.count_sq_checksum += sr.count_sq_checksum; }
    return out;
}

inline uint64_t raw_parallel_range_distinct(const Raw32Col& rc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                            const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    return raw_parallel_agg<false>(rc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads).distinct_groups;
}

inline MultiRgGroupByRes raw_parallel_groupby_count(const Raw32Col& rc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                    const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    return raw_parallel_agg<true>(rc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads);
}

template <bool UseHomomorphic>
MultiRgGroupByRes lex_parallel_groupby_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                             const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    if (col.bypassed) return raw_parallel_groupby_count(col.raw_fallback, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads);
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    const uint64_t* powb = get_pow_b61();
    RangeGate rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return {};
    std::vector<uint64_t> thash_vec;
    if constexpr (UseHomomorphic) thash_vec = compute_tok_hash61(col.dict);

    struct Hit { uint64_t h, poly; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int tid, uint32_t s, uint32_t e) {
        const uint8_t* __restrict__ lut = rg.lut0.data();
        const uint16_t* __restrict__ toks = col.toks.data();
        const uint32_t* __restrict__ offs = col.offs.data();
        const uint8_t* __restrict__ tlen = col.dict.tok_len.data();
        const uint8_t emp = rg.empty_pass;
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1];
            uint8_t code = (st < en) ? lut[toks[st]] : emp;
            if (UNLIKELY(code == 2)) code = straddle_pass(col, st, en, rg);
            if (code) {
                uint64_t poly = 0;
                if constexpr (UseHomomorphic) {
                    for (uint32_t k = st; k < en; ++k) {
                        uint16_t tok = toks[k];
                        poly = add_mod61(mul_mod61(poly, powb[tlen[tok]]), thash_vec[tok]);
                    }
                } else {
                    for (uint32_t k = st; k < en; ++k) {
                        uint16_t tok = toks[k];
                        const uint8_t* wp = col.dict.ptr(tok); uint8_t wl = tlen[tok];
                        for (uint8_t q = 0; q < wl; ++q) poly = add_mod61(mul_mod61(poly, BASE61), wp[q] + 1ULL);
                    }
                }
                uint64_t h = mix64(poly);
                buckets[tid][h & (P - 1)].push_back({h, poly, i});
            }
            st = en;
        }
    };
    if (nt == 1 || col.N < 8192) collect_s(0, 0, col.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<MultiRgGroupByRes> sd(P); std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        struct Slot { uint64_t h, poly, cnt; uint32_t row; };
        std::vector<Slot> keys; std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0ULL, 0ULL, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& item : buckets[t][p]) {
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = {item.h, item.poly, 1ULL, item.row}; ++uniq; break; }
                        if (keys[idx].h == item.h) {
                            if constexpr (UseHomomorphic) {
                                uint32_t sa = col.offs[keys[idx].row], la = col.offs[keys[idx].row + 1] - sa;
                                uint32_t sb = col.offs[item.row], lb = col.offs[item.row + 1] - sb;
                                if (la == lb && (la == 0 || std::memcmp(col.toks.data() + sa, col.toks.data() + sb, la * 2) == 0)) {
                                    ++keys[idx].cnt; break;
                                }
                            } else {
                                if (cmp_any_rows(col, keys[idx].row, item.row) == 0) { ++keys[idx].cnt; break; }
                            }
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t chk = 0;
            for (size_t i = 0; i < cap; ++i) {
                if (used[i]) chk += keys[i].cnt * keys[i].cnt * 1315423911ULL + keys[i].poly;
            }
            sd[p] = {uniq, chk};
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    MultiRgGroupByRes out;
    for (const auto& sr : sd) { out.distinct_groups += sr.distinct_groups; out.count_sq_checksum += sr.count_sq_checksum; }
    return out;
}

MultiRgGroupByRes fsst_fastdec_groupby_count(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                             const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h, poly; std::string val; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int t, uint32_t s, uint32_t e) {
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U, 0);
        for (uint32_t i = s; i < e; ++i) {
            uint32_t dl = fc.decode_row_fast(i, scratch.data());
            int lc = raw_cmp(scratch.data(), dl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(scratch.data(), dl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) {
                    uint64_t poly = raw_hash61(scratch.data(), dl);
                    uint64_t h = mix64(poly);
                    buckets[t][h & (P - 1)].push_back({h, poly, std::string(reinterpret_cast<const char*>(scratch.data()), dl)});
                }
            }
        }
    };
    if (nt == 1 || fc.N < 8192) collect_s(0, 0, fc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<MultiRgGroupByRes> sd(P); std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> mp;
            for (int t = 0; t < nt; ++t) {
                for (auto& x : buckets[t][p]) {
                    auto it = mp.find(x.val);
                    if (it == mp.end()) mp.emplace(std::move(x.val), std::make_pair(1ULL, x.poly));
                    else ++it->second.first;
                }
            }
            uint64_t chk = 0;
            for (const auto& kv : mp) chk += kv.second.first * kv.second.first * 1315423911ULL + kv.second.second;
            sd[p] = {mp.size(), chk};
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    MultiRgGroupByRes out;
    for (const auto& sr : sd) { out.distinct_groups += sr.distinct_groups; out.count_sq_checksum += sr.count_sq_checksum; }
    return out;
}

MultiRgGroupByRes fsst_lex_groupby_count(const FsstPhysCol& fc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                         const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    const uint64_t* powb = get_pow_b61();
    RangeGate rg = compile_range_gate(fc.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return {};
    std::vector<uint64_t> thash = compute_tok_hash61(fc.dict);
    std::array<uint8_t, 255> sym_lut{}; std::array<uint8_t, 256> esc_lut{};
    for (int i = 0; i < 255; ++i) sym_lut[i] = (fc.sym_to_lex[i] != 0xFFFF) ? rg.lut0[fc.sym_to_lex[i]] : 0;
    for (int b = 0; b < 256; ++b) esc_lut[b] = rg.lut0[fc.esc_to_lex[b]];
    int nt = std::max(1, n_threads);
    struct Hit { uint64_t h, poly; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int t, uint32_t s, uint32_t e) {
        const uint8_t emp = rg.empty_pass;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            uint8_t code = emp;
            if (LIKELY(st < en)) {
                uint8_t c0 = fc.buf[st];
                code = LIKELY(c0 != 0xFF) ? sym_lut[c0] : esc_lut[fc.buf[st + 1]];
                if (UNLIKELY(code == 2)) {
                    int lc = fsst_lex_cmp_bound(fc, st, en, rg.bsL);
                    if (!(inc_lo ? (lc >= 0) : (lc > 0))) code = 0;
                    else { int uc = fsst_lex_cmp_bound(fc, st, en, rg.bsU); code = (inc_hi ? (uc <= 0) : (uc < 0)) ? 1 : 0; }
                }
            }
            if (code) {
                uint64_t poly = 0;
                uint32_t pos = st;
                while (pos < en) {
                    uint8_t c = fc.buf[pos++];
                    uint16_t tok = LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pos++]];
                    poly = add_mod61(mul_mod61(poly, powb[fc.dict.tok_len[tok]]), thash[tok]);
                }
                uint64_t h = mix64(poly);
                buckets[t][h & (P - 1)].push_back({h, poly, i});
            }
        }
    };
    if (nt == 1 || fc.N < 8192) collect_s(0, 0, fc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fc.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<MultiRgGroupByRes> sd(P); std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
        struct Slot { uint64_t h, poly, cnt; uint32_t row; };
        std::vector<Slot> keys; std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0; for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16; while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0ULL, 0ULL, 0U}); used.assign(cap, 0);
            size_t mask = cap - 1; uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& item : buckets[t][p]) {
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) { used[idx] = 1; keys[idx] = {item.h, item.poly, 1ULL, item.row}; ++uniq; break; }
                        if (keys[idx].h == item.h && fsst_lex_cmp_rows(fc, keys[idx].row, item.row) == 0) { ++keys[idx].cnt; break; }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            uint64_t chk = 0;
            for (size_t i = 0; i < cap; ++i) {
                if (used[i]) chk += keys[i].cnt * keys[i].cnt * 1315423911ULL + keys[i].poly;
            }
            sd[p] = {uniq, chk};
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    MultiRgGroupByRes out;
    for (const auto& sr : sd) { out.distinct_groups += sr.distinct_groups; out.count_sq_checksum += sr.count_sq_checksum; }
    return out;
}

MultiRgGroupByRes dict_parallel_groupby_count(const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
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
    MultiRgGroupByRes out;
    for (uint32_t k = 0; k < span; ++k) {
        uint64_t tot = 0;
        for (int t = 0; t < nt; ++t) tot += lcnt[t][k];
        if (tot > 0) {
            ++out.distinct_groups;
            uint32_t code = c_lo + k;
            const uint8_t* p = dc.arena.data() + dc.arena_offs[code];
            uint32_t l = dc.arena_offs[code + 1] - dc.arena_offs[code];
            uint64_t poly = raw_hash61(p, l);
            out.count_sq_checksum += tot * tot * 1315423911ULL + poly;
        }
    }
    return out;
}

// 2-Column Composite Sort (e.g. TPC-H Q6a: p_type ASC, p_brand ASC)
std::vector<uint32_t> lex_parallel_sort_2col(const LexTokCol& colA, const LexTokCol& colB, int n_threads) {
    uint32_t N = colA.N;
    if (N == 0) return {};
    auto cmp2 = [&](uint32_t i, uint32_t j) -> int {
        int r1 = cmp_any_rows(colA, i, j);
        if (r1 != 0) return r1;
        return cmp_any_rows(colB, i, j);
    };
    auto slice_s = [&](const uint32_t* rids, uint32_t sn) {
        if (colA.bypassed) {
            std::vector<uint32_t> perm(sn);
            for (uint32_t i = 0; i < sn; ++i) perm[i] = rids ? rids[i] : i;
            std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                int c = cmp2(a, b); return (c != 0) ? (c < 0) : (a < b);
            });
            return perm;
        }
        std::vector<TokSortEntry> arr(sn);
        for (uint32_t i = 0; i < sn; ++i) {
            uint32_t rid = rids ? rids[i] : i;
            uint32_t st = colA.offs[rid], rlen = colA.offs[rid + 1] - st;
            arr[i] = {pack_head(colA.toks.data(), st, rlen, 0), st, rid, rlen};
        }
        std::sort(arr.begin(), arr.end(), [&](const TokSortEntry& a, const TokSortEntry& b) {
            if (a.head != b.head) {
                uint16_t ha[4], hb[4]; std::memcpy(ha, &a.head, 8); std::memcpy(hb, &b.head, 8);
                for (int k = 0; k < 4; ++k) {
                    if (ha[k] != hb[k]) {
                        if (ha[k] == 0xFFFF) return true;
                        if (hb[k] == 0xFFFF) return false;
                        if (ha[k] < hb[k] && hb[k] > colA.dict.subtree_end[ha[k]]) return true;
                        if (hb[k] < ha[k] && ha[k] > colA.dict.subtree_end[hb[k]]) return false;
                        int c = cmp2(a.row_id, b.row_id); return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
                    }
                }
            }
            int c = cmp2(a.row_id, b.row_id); return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
        });
        std::vector<uint32_t> perm(sn);
        for (uint32_t i = 0; i < sn; ++i) perm[i] = arr[i].row_id;
        return perm;
    };
    return parallel_sample_sort_rids(nullptr, N, n_threads, slice_s, cmp2);
}

std::vector<uint32_t> raw_parallel_sort_2col(const Raw32Col& cA, const Raw32Col& cB, int n_threads) {
    uint32_t N = cA.N;
    if (N == 0) return {};
    auto cmp2 = [&](uint32_t a, uint32_t b) -> int {
        int r1 = raw_cmp(cA.ptr(a), cA.len(a), cA.ptr(b), cA.len(b));
        if (r1 != 0) return r1;
        return raw_cmp(cB.ptr(a), cB.len(a), cB.ptr(b), cB.len(b));
    };
    auto slice_s = [&](const uint32_t* rids, uint32_t sn) {
        std::vector<DuckKey> keys(sn);
        for (uint32_t i = 0; i < sn; ++i) {
            uint32_t rid = rids ? rids[i] : i;
            keys[i] = {load_be64_pad(cA.ptr(rid), cA.len(rid), 0), load_be32_pad(cA.ptr(rid), cA.len(rid), 8), rid};
        }
        std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
            if (a.k0 != b.k0) return a.k0 < b.k0;
            if (a.k1 != b.k1) return a.k1 < b.k1;
            int c = cmp2(a.row_id, b.row_id);
            return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
        });
        std::vector<uint32_t> perm(sn);
        for (uint32_t i = 0; i < sn; ++i) perm[i] = keys[i].row_id;
        return perm;
    };
    return parallel_sample_sort_rids(nullptr, N, n_threads, slice_s, cmp2);
}

// Late-Materialization Range-TopK (WHERE filter on fcol, ORDER BY scol DESC LIMIT K)
std::vector<uint32_t> parallel_latemat_range_topk(const LexTokCol& fcol, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                                  const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                                  const LexTokCol& scol, uint32_t K, int n_threads) {
    if (K == 0 || fcol.N == 0) return {};
    int nt = std::max(1, n_threads);
    RangeGate rg;
    if (!fcol.bypassed) rg = compile_range_gate(fcol.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!fcol.bypassed && rg.always_empty) return {};

    auto better_s = [&](uint32_t a, uint32_t b) {
        int r = cmp_any_rows(scol, a, b);
        return (r != 0) ? (r > 0) : (a < b);
    };
    auto slice_fn = [&](uint32_t s, uint32_t e) {
        std::vector<uint32_t> cand;
        if (fcol.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                int lc = raw_cmp(fcol.raw_fallback.ptr(i), fcol.raw_fallback.len(i), lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(fcol.raw_fallback.ptr(i), fcol.raw_fallback.len(i), hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) cand.push_back(i);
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
                if (code) cand.push_back(i);
                st = en;
            }
        }
        return topk_slice<true>(scol, cand.data(), 0, static_cast<uint32_t>(cand.size()), K);
    };
    if (nt == 1 || fcol.N < 8192) return slice_fn(0, fcol.N);
    std::vector<std::vector<uint32_t>> locs(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * fcol.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * fcol.N) / nt);
        ts.emplace_back([&, t, s, e]() { locs[t] = slice_fn(s, e); });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> merged; merged.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : locs) merged.insert(merged.end(), v.begin(), v.end());
    std::sort(merged.begin(), merged.end(), better_s);
    if (merged.size() > K) merged.resize(K);
    return merged;
}

// Ablation kernels
uint64_t parallel_range_count_nolut0(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                     const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    if (col.bypassed) return raw_parallel_range(col.raw_fallback, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads);
    RangeGate rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (rg.always_empty) return 0;
    int nt = std::max(1, n_threads);
    auto eval_s = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        const uint32_t* offs = col.offs.data();
        for (uint32_t i = s; i < e; ++i) c += straddle_pass(col, offs[i], offs[i + 1], rg);
        return c;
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

inline int cmp_nosubend_rows(const LexTokCol& col, uint32_t a, uint32_t b) {
    const LexDict& dict = col.dict;
    const uint16_t* pa = col.toks.data() + col.offs[a];
    const uint16_t* pb = col.toks.data() + col.offs[b];
    uint32_t la = col.offs[a + 1] - col.offs[a], lb = col.offs[b + 1] - col.offs[b];
    uint32_t i = 0;
    while (i < la && i < lb && pa[i] == pb[i]) ++i;
    uint32_t ja = i, jb = i, oa = 0, ob = 0;
    while (ja < la && jb < lb) {
        uint16_t ta = pa[ja], tb = pb[jb];
        if (ta == tb && oa == ob) { ++ja; ++jb; oa = 0; ob = 0; continue; }
        const uint8_t* wa = dict.ptr(ta); uint8_t wla = dict.tok_len[ta];
        const uint8_t* wb = dict.ptr(tb); uint8_t wlb = dict.tok_len[tb];
        uint32_t m = std::min(wla - oa, wlb - ob);
        int c = std::memcmp(wa + oa, wb + ob, m);
        if (c != 0) return (c < 0) ? -1 : 1;
        oa += m; ob += m;
        if (oa == wla) { ++ja; oa = 0U; }
        if (ob == wlb) { ++jb; ob = 0U; }
    }
    return (ja == la && jb == lb) ? 0 : ((ja == la) ? -1 : 1);
}

std::vector<uint32_t> parallel_sort_nohead(const LexTokCol& col, int n_threads) {
    if (col.bypassed) return parallel_sort_duck12b_src(col.raw_fallback, nullptr, col.N, n_threads);
    auto sort_sub = [&](const uint32_t* rids, uint32_t n) {
        std::vector<uint32_t> perm(n);
        for (uint32_t i = 0; i < n; ++i) perm[i] = rids ? rids[i] : i;
        std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
            int c = cmp_any_rows(col, a, b); return (c != 0) ? (c < 0) : (a < b);
        });
        return perm;
    };
    return parallel_sample_sort_rids(nullptr, col.N, n_threads, sort_sub,
                                     [&](uint32_t a, uint32_t b) { return cmp_any_rows(col, a, b); });
}

std::vector<uint32_t> parallel_sort_nosubend(const LexTokCol& col, int n_threads) {
    if (col.bypassed) return parallel_sort_duck12b_src(col.raw_fallback, nullptr, col.N, n_threads);
    auto sort_sub = [&](const uint32_t* rids, uint32_t n) {
        std::vector<uint32_t> perm(n);
        for (uint32_t i = 0; i < n; ++i) perm[i] = rids ? rids[i] : i;
        std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
            int c = cmp_nosubend_rows(col, a, b); return (c != 0) ? (c < 0) : (a < b);
        });
        return perm;
    };
    return parallel_sample_sort_rids(nullptr, col.N, n_threads, sort_sub,
                                     [&](uint32_t a, uint32_t b) { return cmp_nosubend_rows(col, a, b); });
}

// ============================================================================
// 6. Prefix-Free Complete Trie HOPE-16 (ALM-16) Baseline
// ============================================================================
struct HopeNode {
    std::array<int32_t, 256> child;
    int32_t eos_id = -1;
    int32_t leaf_id = -1;
    bool expanded = false;
    HopeNode() { child.fill(-1); }
};

struct HopeCol {
    uint32_t N = 0;
    uint32_t V = 0;
    uint32_t root = 0;
    std::vector<HopeNode> nodes;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
    std::vector<std::string> vocab;
    std::vector<uint8_t> vocab_eos;

    double compressed_mb() const {
        size_t db = vocab.size() * 4ULL + vocab_eos.size();
        for (const auto& s : vocab) db += s.size();
        return (static_cast<double>(offs.size()) * 4.0 + static_cast<double>(toks.size()) * 2.0 +
                static_cast<double>(db)) / (1024.0 * 1024.0);
    }

    inline void encode(const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t i = 0;
        while (i < len) {
            int32_t cur = static_cast<int32_t>(root);
            while (true) {
                cur = nodes[cur].child[p[i++]];
                if (!nodes[cur].expanded) {
                    out.push_back(static_cast<uint16_t>(nodes[cur].leaf_id));
                    break;
                }
                if (i == len) {
                    out.push_back(static_cast<uint16_t>(nodes[cur].eos_id));
                    return;
                }
            }
        }
    }

    inline std::vector<uint16_t> encode_vec(const uint8_t* p, uint32_t len) const {
        std::vector<uint16_t> out; out.reserve(len + 2);
        encode(p, len, out);
        return out;
    }

    std::string decode_row(uint32_t row) const {
        std::string s;
        for (uint32_t k = offs[row]; k < offs[row + 1]; ++k) s.append(vocab[toks[k]]);
        return s;
    }
};

HopeCol build_hope_alm16_col(const Corpus& c, int n_threads, uint32_t max_vocab = 65280U, uint32_t sample_cap = 30000U) {
    HopeCol hc;
    hc.N = c.N;
    hc.nodes.reserve(512);
    hc.nodes.emplace_back(); // root 0
    for (int b = 0; b < 256; ++b) {
        int32_t nid = static_cast<int32_t>(hc.nodes.size());
        hc.nodes.emplace_back();
        hc.nodes[0].child[b] = nid;
    }
    hc.nodes[0].expanded = true;
    uint32_t cur_leaves = 256U;

    uint32_t sn = std::min<uint32_t>(c.N, sample_cap);
    uint32_t stride = std::max<uint32_t>(1U, c.N / std::max<uint32_t>(1U, sn));

    // Batch-expand highest continuation-frequency leaves while cur_leaves + 256 <= max_vocab
    while (cur_leaves + 256U <= max_vocab) {
        std::unordered_map<int32_t, uint64_t> lfreq;
        lfreq.reserve(512);
        for (uint32_t r = 0; r < c.N; r += stride) {
            const uint8_t* p = c.ptr(r); uint32_t l = c.len(r);
            uint32_t i = 0;
            while (i < l) {
                int32_t cur = 0;
                while (true) {
                    cur = hc.nodes[cur].child[p[i++]];
                    if (!hc.nodes[cur].expanded) {
                        if (i < l) ++lfreq[cur];
                        break;
                    }
                    if (i == l) break;
                }
            }
        }
        if (lfreq.empty()) break;
        std::vector<std::pair<uint64_t, int32_t>> cand;
        cand.reserve(lfreq.size());
        for (const auto& kv : lfreq) if (kv.second >= 8) cand.emplace_back(kv.second, kv.first);
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        uint32_t room = (max_vocab - cur_leaves) / 256U;
        uint32_t ktake = std::min<uint32_t>(room, std::min<uint32_t>(static_cast<uint32_t>(cand.size()), 16U));
        if (ktake == 0) break;
        for (uint32_t q = 0; q < ktake; ++q) {
            int32_t nid = cand[q].second;
            if (hc.nodes[nid].expanded) continue;
            hc.nodes[nid].expanded = true;
            for (int b = 0; b < 256; ++b) {
                int32_t cid = static_cast<int32_t>(hc.nodes.size());
                hc.nodes.emplace_back();
                hc.nodes[nid].child[b] = cid;
            }
            cur_leaves += 256U; // replaces 1 leaf with 1 eos leaf + 256 char leaves => +256
        }
    }

    // Assign strict lexicographical in-order DFS uint16_t IDs!
    std::string cur_s;
    auto dfs = [&](auto& self, int32_t nid) -> void {
        if (nid != 0) {
            if (hc.nodes[nid].expanded) {
                uint32_t id = hc.V++;
                hc.nodes[nid].eos_id = static_cast<int32_t>(id);
                hc.vocab.push_back(cur_s);
                hc.vocab_eos.push_back(1);
            } else {
                uint32_t id = hc.V++;
                hc.nodes[nid].leaf_id = static_cast<int32_t>(id);
                hc.vocab.push_back(cur_s);
                hc.vocab_eos.push_back(0);
                return;
            }
        }
        for (int b = 0; b < 256; ++b) {
            int32_t cid = hc.nodes[nid].child[b];
            if (cid >= 0) {
                cur_s.push_back(static_cast<char>(static_cast<uint8_t>(b)));
                self(self, cid);
                cur_s.pop_back();
            }
        }
    };
    dfs(dfs, 0);
    if (hc.V > 65535U) throw std::runtime_error("HOPE-16 vocab overflow");

    int nt = std::max(1, n_threads);
    hc.offs.resize(static_cast<size_t>(c.N) + 1, 0);
    if (nt == 1 || c.N < 4096) {
        hc.toks.reserve(c.data.size() / 2 + 256);
        for (uint32_t i = 0; i < c.N; ++i) {
            hc.offs[i] = static_cast<uint32_t>(hc.toks.size());
            hc.encode(c.ptr(i), c.len(i), hc.toks);
        }
        hc.offs[c.N] = static_cast<uint32_t>(hc.toks.size());
        return hc;
    }
    std::vector<std::vector<uint32_t>> loffs(nt);
    std::vector<std::vector<uint16_t>> ltoks(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s;
            loffs[t].resize(static_cast<size_t>(rn) + 1);
            ltoks[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
            for (uint32_t i = 0; i < rn; ++i) {
                loffs[t][i] = static_cast<uint32_t>(ltoks[t].size());
                hc.encode(c.ptr(s + i), c.len(s + i), ltoks[t]);
            }
            loffs[t][rn] = static_cast<uint32_t>(ltoks[t].size());
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> boff(nt + 1, 0);
    for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + ltoks[t].size();
    hc.toks.resize(boff[nt]);
    ts.clear();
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

inline int hope_cmp_vec(const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    for (uint32_t i = 0; i < m; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
}

inline int hope_cmp_rows(const HopeCol& hc, uint32_t a, uint32_t b) {
    uint32_t sa = hc.offs[a], la = hc.offs[a + 1] - sa;
    uint32_t sb = hc.offs[b], lb = hc.offs[b + 1] - sb;
    return hope_cmp_vec(hc.toks.data() + sa, la, hc.toks.data() + sb, lb);
}

uint64_t hope_range_count(const HopeCol& hc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                          const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    auto blo = hc.encode_vec(lo, lo_l);
    auto bhi = hc.encode_vec(hi, hi_l);
    int lu = hope_cmp_vec(blo.data(), static_cast<uint32_t>(blo.size()), bhi.data(), static_cast<uint32_t>(bhi.size()));
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) return 0;
    int nt = std::max(1, n_threads);
    const uint16_t* bpL = blo.data(); uint32_t nL = static_cast<uint32_t>(blo.size());
    const uint16_t* bpU = bhi.data(); uint32_t nU = static_cast<uint32_t>(bhi.size());
    auto eval_s = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        const uint16_t* toks = hc.toks.data();
        const uint32_t* offs = hc.offs.data();
        uint32_t st = offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = offs[i + 1], rl = en - st;
            int lc = hope_cmp_vec(toks + st, rl, bpL, nL);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = hope_cmp_vec(toks + st, rl, bpU, nU);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++c;
            }
            st = en;
        }
        return c;
    };
    if (nt == 1 || hc.N < 8192) return eval_s(0, hc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = eval_s(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : loc) tot += v; return tot;
}

std::pair<uint32_t, uint32_t> hope_minmax(const HopeCol& hc, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
        for (uint32_t i = s; i < e; ++i) {
            if (hc.offs[i + 1] == hc.offs[i]) continue;
            if (mn == UINT32_MAX) { mn = mx = i; continue; }
            if (hope_cmp_rows(hc, i, mn) < 0) mn = i;
            if (hope_cmp_rows(hc, i, mx) > 0) mx = i;
        }
        return std::make_pair(mn, mx);
    };
    if (nt == 1 || hc.N < 8192) return slice_mm(0, hc.N);
    std::vector<std::pair<uint32_t, uint32_t>> loc(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_mm(s, e); });
    }
    for (auto& th : ts) th.join();
    uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
    for (auto [lmn, lmx] : loc) {
        if (lmn != UINT32_MAX) {
            if (mn == UINT32_MAX) mn = lmn;
            else { int r = hope_cmp_rows(hc, lmn, mn); if (r < 0 || (r == 0 && lmn < mn)) mn = lmn; }
        }
        if (lmx != UINT32_MAX) {
            if (mx == UINT32_MAX) mx = lmx;
            else { int r = hope_cmp_rows(hc, lmx, mx); if (r > 0 || (r == 0 && lmx < mx)) mx = lmx; }
        }
    }
    return {mn, mx};
}

std::vector<uint32_t> hope_topk_desc(const HopeCol& hc, uint32_t K, int n_threads) {
    if (K == 0 || hc.N == 0) return {};
    int nt = std::max(1, n_threads);
    auto slice_tk = [&](uint32_t s, uint32_t e) {
        auto better = [&](uint32_t a, uint32_t b) {
            int r = hope_cmp_rows(hc, a, b); return (r != 0) ? (r > 0) : (a < b);
        };
        std::vector<uint32_t> heap; heap.reserve(K);
        for (uint32_t i = s; i < e; ++i) {
            if (heap.size() < K) { heap.push_back(i); std::push_heap(heap.begin(), heap.end(), better); }
            else if (better(i, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better); heap.back() = i; std::push_heap(heap.begin(), heap.end(), better);
            }
        }
        std::sort(heap.begin(), heap.end(), better);
        return heap;
    };
    if (nt == 1 || hc.N < 8192) return slice_tk(0, hc.N);
    std::vector<std::vector<uint32_t>> loc(nt); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = slice_tk(s, e); });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> all; all.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : loc) all.insert(all.end(), v.begin(), v.end());
    auto better = [&](uint32_t a, uint32_t b) {
        int r = hope_cmp_rows(hc, a, b); return (r != 0) ? (r > 0) : (a < b);
    };
    std::sort(all.begin(), all.end(), better);
    if (all.size() > K) all.resize(K);
    return all;
}

std::vector<uint32_t> hope_sort(const HopeCol& hc, int n_threads) {
    struct HKey { uint64_t head; uint32_t rid; };
    auto sort_sub = [&](const uint32_t* rids, uint32_t sn) {
        std::vector<HKey> keys(sn);
        for (uint32_t i = 0; i < sn; ++i) {
            uint32_t rid = rids ? rids[i] : i;
            uint32_t st = hc.offs[rid], l = hc.offs[rid + 1] - st;
            uint16_t h[4]{0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};
            for (uint32_t k = 0; k < 4 && k < l; ++k) h[k] = hc.toks[st + k];
            // Reverse order in uint64_t little-endian so h[0] is MSB if packed big-endian
            uint64_t pack = (static_cast<uint64_t>(h[0]) << 48) | (static_cast<uint64_t>(h[1]) << 32) |
                            (static_cast<uint64_t>(h[2]) << 16) | static_cast<uint64_t>(h[3]);
            // Note: valid IDs < 0xFFFF! Empty sentinel 0xFFFF could be larger than id, wait: empty is SMALLEST (< any token)!
            // Map 0xFFFF -> 0 and valid token t -> t + 1!
            uint64_t m0 = (h[0] == 0xFFFF) ? 0ULL : (static_cast<uint64_t>(h[0]) + 1ULL);
            uint64_t m1 = (h[1] == 0xFFFF) ? 0ULL : (static_cast<uint64_t>(h[1]) + 1ULL);
            uint64_t m2 = (h[2] == 0xFFFF) ? 0ULL : (static_cast<uint64_t>(h[2]) + 1ULL);
            uint64_t m3 = (h[3] == 0xFFFF) ? 0ULL : (static_cast<uint64_t>(h[3]) + 1ULL);
            pack = (m0 << 48) | (m1 << 32) | (m2 << 16) | m3;
            keys[i] = {pack, rid};
        }
        std::sort(keys.begin(), keys.end(), [&](const HKey& a, const HKey& b) {
            if (a.head != b.head) return a.head < b.head;
            int r = hope_cmp_rows(hc, a.rid, b.rid);
            return (r != 0) ? (r < 0) : (a.rid < b.rid);
        });
        std::vector<uint32_t> perm(sn);
        for (uint32_t i = 0; i < sn; ++i) perm[i] = keys[i].rid;
        return perm;
    };
    return parallel_sample_sort_rids(nullptr, hc.N, n_threads, sort_sub,
                                     [&](uint32_t a, uint32_t b) { return hope_cmp_rows(hc, a, b); });
}

uint64_t hope_range_distinct(const HopeCol& hc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                             const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    auto blo = hc.encode_vec(lo, lo_l);
    auto bhi = hc.encode_vec(hi, hi_l);
    int lu = hope_cmp_vec(blo.data(), static_cast<uint32_t>(blo.size()), bhi.data(), static_cast<uint32_t>(bhi.size()));
    if (lu > 0 || (lu == 0 && (!inc_lo || !inc_hi))) return 0;
    constexpr int P = 64;
    const uint64_t* powb = get_pow_b61();
    std::vector<uint64_t> thash(hc.V, 0);
    std::vector<uint8_t> tlen(hc.V, 0);
    for (uint32_t t = 0; t < hc.V; ++t) {
        const auto& s = hc.vocab[t];
        tlen[t] = static_cast<uint8_t>(std::min<size_t>(s.size(), 255));
        uint64_t poly = 0;
        for (size_t k = 0; k < s.size(); ++k) poly = add_mod61(mul_mod61(poly, BASE61), static_cast<uint8_t>(s[k]) + 1ULL);
        thash[t] = poly;
    }
    int nt = std::max(1, n_threads);
    const uint16_t* bpL = blo.data(); uint32_t nL = static_cast<uint32_t>(blo.size());
    const uint16_t* bpU = bhi.data(); uint32_t nU = static_cast<uint32_t>(bhi.size());
    struct Hit { uint64_t h; uint32_t row; };
    std::vector<std::vector<std::vector<Hit>>> buckets(nt, std::vector<std::vector<Hit>>(P));
    auto collect_s = [&](int tid, uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = hc.offs[i], en = hc.offs[i + 1], rl = en - st;
            int lc = hope_cmp_vec(hc.toks.data() + st, rl, bpL, nL);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = hope_cmp_vec(hc.toks.data() + st, rl, bpU, nU);
                if (inc_hi ? (uc <= 0) : (uc < 0)) {
                    uint64_t poly = 0;
                    for (uint32_t k = st; k < en; ++k) {
                        uint16_t tok = hc.toks[k];
                        uint8_t tl = static_cast<uint8_t>(hc.vocab[tok].size()); // note <= ~16 in ALM
                        if (hc.vocab[tok].size() < 256)
                            poly = add_mod61(mul_mod61(poly, powb[tl]), thash[tok]);
                        else {
                            for (char ch : hc.vocab[tok]) poly = add_mod61(mul_mod61(poly, BASE61), static_cast<uint8_t>(ch) + 1ULL);
                        }
                    }
                    uint64_t h = mix64(poly);
                    buckets[tid][h & (P - 1)].push_back({h, i});
                }
            }
        }
    };
    if (nt == 1 || hc.N < 8192) collect_s(0, 0, hc.N);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hc.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hc.N) / nt);
            ts.emplace_back(collect_s, t, s, e);
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint64_t> sd(P, 0); std::atomic<int> next_p{0};
    auto dedup_w = [&]() {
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
                        if (keys[idx].h == item.h) {
                            uint32_t sa = hc.offs[keys[idx].row], la = hc.offs[keys[idx].row + 1] - sa;
                            uint32_t sb = hc.offs[item.row], lb = hc.offs[item.row + 1] - sb;
                            if (la == lb && (la == 0 || std::memcmp(hc.toks.data() + sa, hc.toks.data() + sb, la * 2) == 0)) break;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            }
            sd[p] = uniq;
        }
    };
    if (nt == 1) dedup_w();
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(dedup_w);
        for (auto& th : ts) th.join();
    }
    uint64_t ans = 0; for (uint64_t v : sd) ans += v; return ans;
}

// ============================================================================
// 7. Module 3: Real Virtual-Address-Traced IceLakeCacheSim + Uninstrumented RDTSCP
// ============================================================================
struct MicroArchRow {
    std::string backend;
    double wall_ms = 0;
    double cycles_per_row = 0;
    double logical_b_per_row = 0;
    double l1_misses_per_row = 0;
    double l2_misses_per_row = 0;
    double o1_fast_pct = 0;
    double straddle_or_fallback_pct = 0;
    uint64_t result_check = 0;
};

template <typename Fn>
std::pair<double, double> bench_1t_wall_and_rdtsc(uint32_t N, Fn&& fn, uint64_t* out_chk = nullptr, int reps = 5) {
    uint64_t chk = fn(); // warmup
    if (out_chk) *out_chk = chk;
    std::vector<double> ms_v(reps), cyc_v(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        uint64_t c0 = rdtsc_begin();
        volatile uint64_t x = fn();
        (void)x;
        uint64_t c1 = rdtsc_end();
        auto t1 = Clock::now();
        ms_v[r] = ms_since(t0, t1);
        cyc_v[r] = static_cast<double>(c1 - c0) / std::max<uint32_t>(1, N);
    }
    std::sort(ms_v.begin(), ms_v.end());
    std::sort(cyc_v.begin(), cyc_v.end());
    return {ms_v[reps / 2], cyc_v[reps / 2]};
}

std::vector<MicroArchRow> profile_range_sim_and_rdtsc(
    const Raw32Col& rc, const LexTokCol& col, const HopeCol& hc, const FsstPhysCol& fc,
    const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
    const uint8_t* hi, uint32_t hi_l, bool inc_hi) {
    std::vector<MicroArchRow> out;
    uint32_t N = rc.N;

    // 1. Cpp_Raw
    {
        MicroArchRow row; row.backend = "Cpp_Raw";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            return raw_parallel_range(rc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
        }, &chk);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        uint64_t cnt = 0;
        for (uint32_t i = 0; i < N; ++i) {
            sim.access_span(&rc.offs[i], 8);
            const uint8_t* rp = rc.ptr(i); uint32_t rl = rc.len(i);
            if (rl > 0) sim.access_span(rp, rl);
            int lc = raw_cmp(rp, rl, lo, lo_l);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(rp, rl, hi, hi_l);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++cnt;
            }
        }
        (void)cnt;
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / N;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / N;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / N;
        row.o1_fast_pct = 0.0; row.straddle_or_fallback_pct = 100.0;
        out.push_back(std::move(row));
    }

    // 2. LexToken
    {
        MicroArchRow row; row.backend = "LexToken";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            return parallel_range_count(col, lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1, nullptr);
        }, &chk);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        uint64_t o1 = 0, strad = 0;
        if (col.bypassed) {
            for (uint32_t i = 0; i < N; ++i) {
                sim.access_span(&col.raw_fallback.offs[i], 8);
                uint32_t rl = col.raw_fallback.len(i);
                if (rl > 0) sim.access_span(col.raw_fallback.ptr(i), rl);
                ++strad;
            }
        } else {
            RangeGate rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
            if (!rg.always_empty) {
                const uint8_t* lut = rg.lut0.data();
                const uint16_t* toks = col.toks.data();
                const uint32_t* offs = col.offs.data();
                for (uint32_t i = 0; i < N; ++i) {
                    sim.access_span(&offs[i], 8);
                    uint32_t st = offs[i], en = offs[i + 1];
                    if (st < en) {
                        sim.access_span(&toks[st], 2);
                        uint16_t t0 = toks[st];
                        sim.access_span(&lut[t0], 1);
                        uint8_t code = lut[t0];
                        if (code != 2) ++o1;
                        else {
                            ++strad;
                            sim.access_span(&toks[st], static_cast<size_t>(en - st) * 2);
                            for (uint32_t k = st; k < en; ++k) {
                                uint16_t tk = toks[k];
                                sim.access_span(&col.dict.subtree_end[tk], 2);
                                sim.access_span(&col.dict.tok_len[tk], 1);
                                sim.access_span(col.dict.ptr(tk), col.dict.tok_len[tk]);
                            }
                        }
                    } else ++o1;
                }
            } else {
                o1 = N;
            }
        }
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / N;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / N;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / N;
        row.o1_fast_pct = 100.0 * static_cast<double>(o1) / N;
        row.straddle_or_fallback_pct = 100.0 * static_cast<double>(strad) / N;
        out.push_back(std::move(row));
    }

    // 3. HOPE_ALM16
    {
        MicroArchRow row; row.backend = "HOPE_ALM16";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            return hope_range_count(hc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
        }, &chk);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto blo = hc.encode_vec(lo, lo_l);
        auto bhi = hc.encode_vec(hi, hi_l);
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        const uint16_t* toks = hc.toks.data();
        const uint32_t* offs = hc.offs.data();
        for (uint32_t i = 0; i < N; ++i) {
            sim.access_span(&offs[i], 8);
            uint32_t st = offs[i], en = offs[i + 1], rl = en - st;
            if (rl > 0) {
                uint32_t k = 0;
                while (k < rl && k < blo.size() && toks[st + k] == blo[k]) { sim.access_span(&toks[st + k], 2); ++k; }
                if (k < rl) sim.access_span(&toks[st + k], 2);
                if (hope_cmp_vec(toks + st, rl, blo.data(), static_cast<uint32_t>(blo.size())) >= 0) {
                    uint32_t ku = 0;
                    while (ku < rl && ku < bhi.size() && toks[st + ku] == bhi[ku]) { sim.access_span(&toks[st + ku], 2); ++ku; }
                    if (ku < rl) sim.access_span(&toks[st + ku], 2);
                }
            }
        }
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / N;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / N;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / N;
        row.o1_fast_pct = 0.0; row.straddle_or_fallback_pct = 0.0;
        out.push_back(std::move(row));
    }

    // 4. Cpp_FSST_FastDec
    {
        MicroArchRow row; row.backend = "Cpp_FSST_FastDec";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            return fsst_fastdec_range(fc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
        }, &chk);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U, 0);
        for (uint32_t i = 0; i < N; ++i) {
            sim.access_span(&fc.offs[i], 8);
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            if (en > st) {
                sim.access_span(&fc.buf[st], en - st);
                uint32_t p = st, o = 0;
                while (p < en) {
                    uint8_t c = fc.buf[p++];
                    if (c != 0xFF) {
                        sim.access_span(&fc.sym_word[c], 8);
                        sim.access_span(&fc.sym_len_fast[c], 1);
                        o += fc.sym_len_fast[c];
                    } else { ++p; ++o; }
                }
                if (o > 0) sim.access_span(scratch.data(), o);
            }
        }
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / N;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / N;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / N;
        row.o1_fast_pct = 0.0; row.straddle_or_fallback_pct = 100.0;
        out.push_back(std::move(row));
    }

    // 5. Cpp_FSST_LexToken
    {
        MicroArchRow row; row.backend = "Cpp_FSST_LexToken";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            return fsst_lex_range(fc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
        }, &chk);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        RangeGate rg = compile_range_gate(fc.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
        std::array<uint8_t, 255> sym_lut{}; std::array<uint8_t, 256> esc_lut{};
        for (int i = 0; i < 255; ++i) sym_lut[i] = (fc.sym_to_lex[i] != 0xFFFF) ? rg.lut0[fc.sym_to_lex[i]] : 0;
        for (int b = 0; b < 256; ++b) esc_lut[b] = rg.lut0[fc.esc_to_lex[b]];
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        uint64_t o1 = 0, strad = 0;
        for (uint32_t i = 0; i < N; ++i) {
            sim.access_span(&fc.offs[i], 8);
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            if (st < en) {
                sim.access_span(&fc.buf[st], 1);
                uint8_t c0 = fc.buf[st];
                uint8_t code = 0;
                if (c0 != 0xFF) { sim.access_span(&sym_lut[c0], 1); code = sym_lut[c0]; }
                else { sim.access_span(&fc.buf[st + 1], 1); sim.access_span(&esc_lut[fc.buf[st + 1]], 1); code = esc_lut[fc.buf[st + 1]]; }
                if (code != 2) ++o1;
                else { ++strad; sim.access_span(&fc.buf[st], en - st); }
            } else ++o1;
        }
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / N;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / N;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / N;
        row.o1_fast_pct = 100.0 * static_cast<double>(o1) / N;
        row.straddle_or_fallback_pct = 100.0 * static_cast<double>(strad) / N;
        out.push_back(std::move(row));
    }

    // 6. Cpp_DICT
    {
        MicroArchRow row; row.backend = "Cpp_DICT";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            return dict_parallel_range(dc, lo, lo_l, inc_lo, hi, hi_l, inc_hi, 1);
        }, &chk);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        size_t cw = dc.use_u16 ? 2 : 4;
        for (uint32_t i = 0; i < N; ++i) {
            const void* p = dc.use_u16 ? static_cast<const void*>(&dc.codes16[i]) : static_cast<const void*>(&dc.codes32[i]);
            sim.access_span(p, cw);
        }
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / N;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / N;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / N;
        row.o1_fast_pct = 100.0; row.straddle_or_fallback_pct = 0.0;
        out.push_back(std::move(row));
    }
    return out;
}

std::vector<MicroArchRow> profile_sort_sim_and_rdtsc(
    const Raw32Col& rc, const LexTokCol& col, const HopeCol& hc, const FsstPhysCol& fc,
    const WholeValueDictCol& dc, uint32_t trace_n) {
    std::vector<MicroArchRow> out;
    uint32_t N = rc.N;
    uint32_t tn = std::min(N, trace_n);

    // 1. Cpp_Raw 12B prefix sort + Duck12B
    {
        MicroArchRow row; row.backend = "Cpp_Raw";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            auto p = parallel_sort_duck12b_src(rc, nullptr, N, 1);
            return p.empty() ? 0ULL : static_cast<uint64_t>(p[0]) + p.back();
        }, &chk, 3);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        std::vector<DuckKey> keys(tn);
        for (uint32_t i = 0; i < tn; ++i) {
            sim.access_span(&rc.offs[i], 8);
            uint32_t rlen = rc.len(i);
            if (rlen > 0) sim.access_span(rc.ptr(i), std::min<uint32_t>(12U, rlen));
            keys[i] = {load_be64_pad(rc.ptr(i), rlen, 0), load_be32_pad(rc.ptr(i), rlen, 8), i};
        }
        uint64_t full_cmps = 0, byte_cmps = 0;
        std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
            ++full_cmps;
            if (a.k0 != b.k0) return a.k0 < b.k0;
            if (a.k1 != b.k1) return a.k1 < b.k1;
            ++byte_cmps;
            if (rc.len(a.row_id) > 0) sim.access_span(rc.ptr(a.row_id), rc.len(a.row_id));
            if (rc.len(b.row_id) > 0) sim.access_span(rc.ptr(b.row_id), rc.len(b.row_id));
            int c = raw_cmp(rc.ptr(a.row_id), rc.len(a.row_id), rc.ptr(b.row_id), rc.len(b.row_id));
            return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
        });
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / tn;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / tn;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / tn;
        row.o1_fast_pct = 100.0 * static_cast<double>(full_cmps - byte_cmps) / std::max<uint64_t>(1, full_cmps);
        row.straddle_or_fallback_pct = 100.0 * static_cast<double>(byte_cmps) / std::max<uint64_t>(1, full_cmps);
        out.push_back(std::move(row));
    }

    // 2. LexToken (RegisterHead + SubtreeEnd + LCP)
    {
        MicroArchRow row; row.backend = "LexToken";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            auto p = parallel_sort(col, 1);
            return p.empty() ? 0ULL : static_cast<uint64_t>(p[0]) + p.back();
        }, &chk, 3);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        uint64_t tot_cmps = 0, byte_fallbacks = 0;
        if (col.bypassed) {
            std::vector<DuckKey> keys(tn);
            for (uint32_t i = 0; i < tn; ++i) {
                sim.access_span(&col.raw_fallback.offs[i], 8);
                uint32_t rlen = col.raw_fallback.len(i);
                if (rlen > 0) sim.access_span(col.raw_fallback.ptr(i), std::min<uint32_t>(12U, rlen));
                keys[i] = {load_be64_pad(col.raw_fallback.ptr(i), rlen, 0), load_be32_pad(col.raw_fallback.ptr(i), rlen, 8), i};
            }
            std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
                ++tot_cmps;
                if (a.k0 != b.k0) return a.k0 < b.k0;
                if (a.k1 != b.k1) return a.k1 < b.k1;
                ++byte_fallbacks;
                if (col.raw_fallback.len(a.row_id) > 0) sim.access_span(col.raw_fallback.ptr(a.row_id), col.raw_fallback.len(a.row_id));
                if (col.raw_fallback.len(b.row_id) > 0) sim.access_span(col.raw_fallback.ptr(b.row_id), col.raw_fallback.len(b.row_id));
                int c = raw_cmp(col.raw_fallback.ptr(a.row_id), col.raw_fallback.len(a.row_id),
                                col.raw_fallback.ptr(b.row_id), col.raw_fallback.len(b.row_id));
                return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
            });
        } else {
            std::vector<TokSortEntry> arr(tn);
            for (uint32_t i = 0; i < tn; ++i) {
                sim.access_span(&col.offs[i], 8);
                uint32_t st = col.offs[i], rlen = col.offs[i + 1] - st;
                if (rlen > 0) sim.access_span(col.toks.data() + st, std::min<uint32_t>(4U, rlen) * 2);
                arr[i] = {pack_head(col.toks.data(), st, rlen, 0), st, i, rlen};
            }
            if (tn > 1) {
                auto traced_qsort = [&](auto& self, uint32_t lo, uint32_t hi, uint32_t known_d, uint32_t head_base) -> void {
                    while (hi - lo > 1) {
                        if (known_d >= head_base + 4) {
                            for (uint32_t q = lo; q < hi; ++q) {
                                arr[q].head = pack_head(col.toks.data(), arr[q].off, arr[q].len, known_d);
                                uint32_t rem = (arr[q].len > known_d) ? std::min<uint32_t>(4U, arr[q].len - known_d) : 0U;
                                if (rem > 0) sim.access_span(col.toks.data() + arr[q].off + known_d, rem * 2);
                            }
                            head_base = known_d;
                        }
                        uint32_t local_d = known_d - head_base;
                        uint32_t mid = lo + ((hi - lo) >> 1);
                        std::swap(arr[lo], arr[mid]);
                        const TokSortEntry piv = arr[lo];
                        uint16_t piv_h[4]; std::memcpy(piv_h, &piv.head, 8);
                        bool piv_no_eof = (piv_h[3] != 0xFFFF);
                        uint32_t lt = lo, gt = hi, i = lo + 1, min_lt = UINT32_MAX, min_gt = UINT32_MAX;
                        while (i < gt) {
                            ++tot_cmps;
                            sim.access_span(&arr[i], sizeof(TokSortEntry));
                            sim.access_span(&piv, sizeof(TokSortEntry));
                            uint32_t m_tok = known_d; int cmp = 0;
                            if (local_d < 4 && piv_no_eof && (((arr[i].head ^ piv.head) >> (local_d * 16)) == 0)) {
                                if (arr[i].len > 0) sim.access_span(col.toks.data() + arr[i].off, arr[i].len * 2);
                                cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len,
                                                               col.toks.data() + piv.off, piv.len, head_base + 4, &m_tok);
                            } else if (local_d < 4) {
                                uint16_t ah[4]; std::memcpy(ah, &arr[i].head, 8); uint32_t k = local_d;
                                while (k < 4 && ah[k] == piv_h[k] && ah[k] != 0xFFFF) ++k;
                                if (k < 4) {
                                    uint16_t ta = ah[k], tb = piv_h[k]; m_tok = head_base + k;
                                    if (ta == 0xFFFF && tb == 0xFFFF) cmp = 0;
                                    else if (ta == 0xFFFF) cmp = -1;
                                    else if (tb == 0xFFFF) cmp = 1;
                                    else {
                                        sim.access_span(&col.dict.subtree_end[std::min(ta, tb)], 2);
                                        if (ta < tb && tb > col.dict.subtree_end[ta]) cmp = -1;
                                        else if (tb < ta && ta > col.dict.subtree_end[tb]) cmp = 1;
                                        else {
                                            ++byte_fallbacks;
                                            sim.access_span(col.dict.ptr(ta), col.dict.tok_len[ta]);
                                            sim.access_span(col.dict.ptr(tb), col.dict.tok_len[tb]);
                                            cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len,
                                                                           col.toks.data() + piv.off, piv.len, m_tok, nullptr);
                                        }
                                    }
                                } else {
                                    if (arr[i].len > 0) sim.access_span(col.toks.data() + arr[i].off, arr[i].len * 2);
                                    cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len,
                                                                   col.toks.data() + piv.off, piv.len, head_base + 4, &m_tok);
                                }
                            } else {
                                if (arr[i].len > 0) sim.access_span(col.toks.data() + arr[i].off, arr[i].len * 2);
                                cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len,
                                                               col.toks.data() + piv.off, piv.len, known_d, &m_tok);
                            }
                            if (cmp < 0) { if (m_tok < min_lt) min_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
                            else if (cmp > 0) { if (m_tok < min_gt) min_gt = m_tok; std::swap(arr[i], arr[--gt]); }
                            else ++i;
                        }
                        uint32_t ndl = (min_lt == UINT32_MAX) ? known_d : min_lt, ndg = (min_gt == UINT32_MAX) ? known_d : min_gt;
                        if (lt - lo < hi - gt) { if (lt - lo > 1) self(self, lo, lt, ndl, head_base); lo = gt; known_d = ndg; }
                        else { if (hi - gt > 1) self(self, gt, hi, ndg, head_base); hi = lt; known_d = ndl; }
                    }
                };
                traced_qsort(traced_qsort, 0, tn, 0, 0);
            }
        }
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / tn;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / tn;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / tn;
        row.o1_fast_pct = 100.0 * static_cast<double>(tot_cmps - byte_fallbacks) / std::max<uint64_t>(1, tot_cmps);
        row.straddle_or_fallback_pct = 100.0 * static_cast<double>(byte_fallbacks) / std::max<uint64_t>(1, tot_cmps);
        out.push_back(std::move(row));
    }

    // 3. HOPE_ALM16
    {
        MicroArchRow row; row.backend = "HOPE_ALM16";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            auto p = hope_sort(hc, 1);
            return p.empty() ? 0ULL : static_cast<uint64_t>(p[0]) + p.back();
        }, &chk, 3);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        std::vector<uint32_t> perm(tn); std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
            sim.access_span(&hc.offs[a], 8);
            sim.access_span(&hc.offs[b], 8);
            uint32_t sa = hc.offs[a], la = hc.offs[a + 1] - sa;
            uint32_t sb = hc.offs[b], lb = hc.offs[b + 1] - sb;
            uint32_t m = std::min(la, lb), k = 0;
            while (k < m) {
                sim.access_span(&hc.toks[sa + k], 2); sim.access_span(&hc.toks[sb + k], 2);
                if (hc.toks[sa + k] != hc.toks[sb + k]) return hc.toks[sa + k] < hc.toks[sb + k];
                ++k;
            }
            return (la != lb) ? (la < lb) : (a < b);
        });
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / tn;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / tn;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / tn;
        row.o1_fast_pct = 100.0; row.straddle_or_fallback_pct = 0.0;
        out.push_back(std::move(row));
    }

    // 4. Cpp_FSST_FastDec (materializes Raw32Col + Duck12B sort)
    {
        MicroArchRow row; row.backend = "Cpp_FSST_FastDec";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            auto p = fsst_fastdec_sort(fc, 1);
            return p.empty() ? 0ULL : static_cast<uint64_t>(p[0]) + p.back();
        }, &chk, 3);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        std::vector<DuckKey> keys(tn);
        std::vector<uint8_t> scratch(fc.max_raw_len + 16U, 0);
        for (uint32_t i = 0; i < tn; ++i) {
            sim.access_span(&fc.offs[i], 8);
            uint32_t st = fc.offs[i], en = fc.offs[i + 1];
            if (en > st) sim.access_span(&fc.buf[st], en - st);
            uint32_t l = fc.decode_row_fast(i, scratch.data());
            if (l > 0) sim.access_span(scratch.data(), l);
            keys[i] = {load_be64_pad(scratch.data(), l, 0), load_be32_pad(scratch.data(), l, 8), i};
        }
        std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
            if (a.k0 != b.k0) return a.k0 < b.k0;
            if (a.k1 != b.k1) return a.k1 < b.k1;
            int c = raw_cmp(rc.ptr(a.row_id), rc.len(a.row_id), rc.ptr(b.row_id), rc.len(b.row_id));
            return (c != 0) ? (c < 0) : (a.row_id < b.row_id);
        });
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / tn;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / tn;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / tn;
        row.o1_fast_pct = 0.0; row.straddle_or_fallback_pct = 100.0;
        out.push_back(std::move(row));
    }

    // 5. Cpp_DICT
    {
        MicroArchRow row; row.backend = "Cpp_DICT";
        uint64_t chk = 0;
        auto [ms, cyc] = bench_1t_wall_and_rdtsc(N, [&]() {
            auto p = dict_parallel_sort(dc, 1);
            return p.empty() ? 0ULL : static_cast<uint64_t>(p[0]) + p.back();
        }, &chk, 3);
        row.wall_ms = ms; row.cycles_per_row = cyc; row.result_check = chk;
        auto sim_ptr = std::make_unique<IceLakeCacheSim>();
        IceLakeCacheSim& sim = *sim_ptr;
        struct DK { uint32_t code, rid; };
        std::vector<DK> arr(tn);
        size_t cw = dc.use_u16 ? 2 : 4;
        for (uint32_t i = 0; i < tn; ++i) {
            const void* p = dc.use_u16 ? static_cast<const void*>(&dc.codes16[i]) : static_cast<const void*>(&dc.codes32[i]);
            sim.access_span(p, cw);
            arr[i] = {dc.code_at(i), i};
        }
        std::sort(arr.begin(), arr.end(), [&](const DK& a, const DK& b) {
            sim.access_span(&a, sizeof(DK)); sim.access_span(&b, sizeof(DK));
            return (a.code != b.code) ? (a.code < b.code) : (a.rid < b.rid);
        });
        row.logical_b_per_row = static_cast<double>(sim.logical_bytes) / tn;
        row.l1_misses_per_row = static_cast<double>(sim.l1_misses) / tn;
        row.l2_misses_per_row = static_cast<double>(sim.l2_misses) / tn;
        row.o1_fast_pct = 100.0; row.straddle_or_fallback_pct = 0.0;
        out.push_back(std::move(row));
    }
    return out;
}

// ============================================================================
// 8. Module 7: Frozen-Dictionary Append & Per-RG 2,048-Row Pilot Drift Guard
// ============================================================================
struct FrozenAppendReport {
    std::string mode;
    uint32_t total_rows = 0;
    uint32_t G = 0;
    double raw_mb = 0;
    double oracle_mb = 0, oracle_cr = 0, oracle_build_ms = 0, oracle_q1_ms = 0, oracle_sort_ms = 0;
    double naive_mb = 0, naive_cr = 0, naive_q1_ms = 0, naive_sort_ms = 0;
    double guarded_mb = 0, guarded_cr = 0, guarded_adapt_ms = 0, guarded_q1_ms = 0, guarded_sort_ms = 0;
    uint32_t drift_alerts = 0;
    bool parity_ok = false;
};

FrozenAppendReport bench_frozen_append_with_drift_guard(const Corpus& full_c, uint32_t G, double tau_comp,
                                                        bool inject_script_shift, uint32_t max_vocab,
                                                        int n_threads, const std::string& mode_name) {
    FrozenAppendReport rep;
    rep.mode = mode_name;
    rep.G = G;

    // Build possibly shifted append corpus on copy of full_c
    Corpus work = full_c;
    uint32_t rg0_end = std::max<uint32_t>(1, work.N / G);
    if (inject_script_shift && work.N > rg0_end) {
        // Shift RGs >= G/2 into disjoint non-Latin UTF-8 high-byte domain preserving clean structure (simulates CJK/Cyrillic region launch)
        Corpus shifted;
        shifted.N = work.N;
        shifted.offs.resize(static_cast<size_t>(work.N) + 1);
        shifted.data.reserve(work.data.size() + work.data.size() / 2);
        uint32_t cut = work.N / 2;
        uint64_t pos = 0;
        for (uint32_t i = 0; i < work.N; ++i) {
            shifted.offs[i] = pos;
            const uint8_t* p = work.ptr(i); uint32_t l = work.len(i);
            if (i < cut) {
                shifted.data.insert(shifted.data.end(), p, p + l);
                pos += l;
            } else {
                // Transcode ASCII letters into 2-byte UTF-8 Cyrillic block (D0 xx / D1 xx) -> completely out-of-vocab BPE tokens!
                for (uint32_t k = 0; k < l; ++k) {
                    uint8_t b = p[k];
                    if (b >= 'a' && b <= 'z') {
                        shifted.data.push_back(0xD0); shifted.data.push_back(static_cast<uint8_t>(0x90 + (b - 'a')));
                        pos += 2;
                    } else if (b >= 'A' && b <= 'Z') {
                        shifted.data.push_back(0xD1); shifted.data.push_back(static_cast<uint8_t>(0x80 + (b - 'A')));
                        pos += 2;
                    } else {
                        shifted.data.push_back(b);
                        ++pos;
                    }
                }
            }
        }
        shifted.offs[work.N] = pos;
        work = std::move(shifted);
    }
    rep.total_rows = work.N;
    rep.raw_mb = work.size32_mb();

    // Sample query range from mid-sorted RG0
    uint32_t q_step = std::max<uint32_t>(1U, work.N / 10000U);
    std::vector<std::string> samp_q;
    for (uint32_t i = 0; i < work.N; i += q_step) samp_q.emplace_back(work.view(i));
    std::sort(samp_q.begin(), samp_q.end());
    std::string lo_s = samp_q[samp_q.size() * 20 / 100];
    std::string hi_s = samp_q[samp_q.size() * 21 / 100];
    if (lo_s >= hi_s && samp_q.size() > 10) { lo_s = samp_q[0]; hi_s = samp_q[samp_q.size() / 4]; }
    const uint8_t* lo_p = reinterpret_cast<const uint8_t*>(lo_s.data()); uint32_t lo_l = static_cast<uint32_t>(lo_s.size());
    const uint8_t* hi_p = reinterpret_cast<const uint8_t*>(hi_s.data()); uint32_t hi_l = static_cast<uint32_t>(hi_s.size());

    // 1) Oracle Per-RG + GlobalLexUnion
    auto t_o0 = Clock::now();
    MultiRgCol oracle_mc = build_multi_rg_col(work, G, max_vocab, n_threads, 0.0, 0);
    GlobalLexUnion oracle_gu = build_global_lex_union(oracle_mc, n_threads);
    rep.oracle_build_ms = ms_since(t_o0, Clock::now());
    rep.oracle_mb = oracle_mc.active_mb() + oracle_gu.meta_mb();
    rep.oracle_cr = rep.raw_mb / std::max(1e-9, rep.oracle_mb);
    auto t_oq0 = Clock::now();
    uint64_t ans_oracle = multi_rg_range_count(oracle_mc, lo_p, lo_l, true, hi_p, hi_l, true, true, n_threads);
    rep.oracle_q1_ms = ms_since(t_oq0, Clock::now());
    auto t_os0 = Clock::now();
    auto perm_oracle = multi_rg_sort_union(oracle_mc, n_threads, &oracle_gu);
    rep.oracle_sort_ms = ms_since(t_os0, Clock::now());

    // 2) Naive Frozen RG0 Encoder across all RGs (single frozen dict!)
    Corpus rg0_sub = work.slice_copy(0, rg0_end);
    LexTokCol rg0_col = build_col_with_threshold(rg0_sub, max_vocab, n_threads, 0.0);
    TokEncoderTrie frozen_trie; frozen_trie.build(rg0_col.dict);
    LexTokCol naive_col;
    naive_col.N = work.N; naive_col.raw_bytes = work.offs[work.N]; naive_col.dict = rg0_col.dict;
    naive_col.offs.resize(static_cast<size_t>(work.N) + 1);
    {
        int nt = std::max(1, n_threads);
        std::vector<std::vector<uint32_t>> loffs(nt); std::vector<std::vector<uint16_t>> ltoks(nt);
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * work.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * work.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t rn = e - s; loffs[t].resize(static_cast<size_t>(rn) + 1);
                ltoks[t].reserve((work.offs[e] - work.offs[s]) + 64);
                for (uint32_t i = 0; i < rn; ++i) {
                    loffs[t][i] = static_cast<uint32_t>(ltoks[t].size());
                    frozen_trie.encode(work.ptr(s + i), work.len(s + i), ltoks[t]);
                }
                loffs[t][rn] = static_cast<uint32_t>(ltoks[t].size());
            });
        }
        for (auto& th : ts) th.join();
        std::vector<uint64_t> bo(nt + 1, 0);
        for (int t = 0; t < nt; ++t) bo[t + 1] = bo[t] + ltoks[t].size();
        naive_col.toks.resize(bo[nt]); ts.clear();
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * work.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * work.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t b = static_cast<uint32_t>(bo[t]);
                for (uint32_t i = 0; i < e - s; ++i) naive_col.offs[s + i] = b + loffs[t][i];
                if (!ltoks[t].empty()) std::memcpy(naive_col.toks.data() + b, ltoks[t].data(), ltoks[t].size() * 2);
            });
        }
        for (auto& th : ts) th.join();
        naive_col.offs[work.N] = static_cast<uint32_t>(bo[nt]);
    }
    rep.naive_mb = naive_col.compressed_mb();
    rep.naive_cr = rep.raw_mb / std::max(1e-9, rep.naive_mb);
    auto t_nq0 = Clock::now();
    uint64_t ans_naive = parallel_range_count(naive_col, lo_p, lo_l, true, hi_p, hi_l, true, n_threads);
    rep.naive_q1_ms = ms_since(t_nq0, Clock::now());
    auto t_ns0 = Clock::now();
    auto perm_naive = parallel_sort(naive_col, n_threads);
    rep.naive_sort_ms = ms_since(t_ns0, Clock::now());

    // 3) Per-RG 2,048-Row Pilot Drift Guard (falls back to per-RG dict re-train + GlobalLexUnion when drifted!)
    auto t_g0 = Clock::now();
    MultiRgCol guarded_mc;
    guarded_mc.N = work.N; guarded_mc.G = G;
    guarded_mc.rgs.resize(G); guarded_mc.rg_start.resize(G); guarded_mc.rg_end.resize(G);
    guarded_mc.min_rid.assign(G, UINT32_MAX); guarded_mc.max_rid.assign(G, UINT32_MAX);
    guarded_mc.has_nonempty.assign(G, 0); guarded_mc.has_empty.assign(G, 0);
    guarded_mc.rgs[0] = std::move(rg0_col);
    guarded_mc.rg_start[0] = 0; guarded_mc.rg_end[0] = rg0_end;
    {
        for (uint32_t i = 0; i < rg0_end; ++i) if (work.len(i) == 0) { guarded_mc.has_empty[0] = 1; break; }
        auto mm = parallel_minmax_nonempty(guarded_mc.rgs[0], n_threads);
        if (mm.first != UINT32_MAX) { guarded_mc.has_nonempty[0] = 1; guarded_mc.min_rid[0] = mm.first; guarded_mc.max_rid[0] = mm.second; }
    }
    uint32_t alerts = 0;
    for (uint32_t g = 1; g < G; ++g) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(g) * work.N) / G);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * work.N) / G);
        guarded_mc.rg_start[g] = s; guarded_mc.rg_end[g] = e;
        Corpus sub = work.slice_copy(s, e);
        for (uint32_t i = 0; i < sub.N; ++i) if (sub.len(i) == 0) { guarded_mc.has_empty[g] = 1; break; }
        // Pilot probe on <= 2,048 evenly strided rows from incoming RG
        uint32_t pn = std::min<uint32_t>(2048U, sub.N);
        uint32_t pstride = std::max<uint32_t>(1U, sub.N / std::max<uint32_t>(1U, pn));
        uint64_t p_raw_b = 0, p_tok_b = 0;
        std::vector<uint16_t> ptmp;
        for (uint32_t i = 0; i < sub.N; i += pstride) {
            p_raw_b += 4ULL + sub.len(i);
            ptmp.clear(); frozen_trie.encode(sub.ptr(i), sub.len(i), ptmp);
            p_tok_b += 4ULL + ptmp.size() * 2ULL;
        }
        double pilot_cr = static_cast<double>(p_raw_b) / std::max(1.0, static_cast<double>(p_tok_b));
        if (pilot_cr < tau_comp) {
            ++alerts;
            guarded_mc.rgs[g] = build_col_with_threshold(sub, max_vocab, n_threads, 1.3);
        } else {
            // Append with frozen RG0 dictionary (zero retraining!)
            LexTokCol& gc = guarded_mc.rgs[g];
            gc.N = sub.N; gc.raw_bytes = sub.offs[sub.N]; gc.dict = guarded_mc.rgs[0].dict;
            gc.offs.resize(static_cast<size_t>(sub.N) + 1);
            gc.toks.reserve(sub.data.size() / 2 + 64);
            for (uint32_t i = 0; i < sub.N; ++i) {
                gc.offs[i] = static_cast<uint32_t>(gc.toks.size());
                frozen_trie.encode(sub.ptr(i), sub.len(i), gc.toks);
            }
            gc.offs[sub.N] = static_cast<uint32_t>(gc.toks.size());
            gc.raw_comp_ratio = sub.size32_mb() / std::max(1e-9, gc.compressed_mb());
        }
        auto mm = parallel_minmax_nonempty(guarded_mc.rgs[g], n_threads);
        if (mm.first != UINT32_MAX) { guarded_mc.has_nonempty[g] = 1; guarded_mc.min_rid[g] = mm.first; guarded_mc.max_rid[g] = mm.second; }
    }
    GlobalLexUnion guarded_gu = build_global_lex_union(guarded_mc, n_threads);
    rep.guarded_adapt_ms = ms_since(t_g0, Clock::now());
    rep.drift_alerts = alerts;
    rep.guarded_mb = guarded_mc.active_mb() + guarded_gu.meta_mb();
    rep.guarded_cr = rep.raw_mb / std::max(1e-9, rep.guarded_mb);
    auto t_gq0 = Clock::now();
    uint64_t ans_guarded = multi_rg_range_count(guarded_mc, lo_p, lo_l, true, hi_p, hi_l, true, true, n_threads);
    rep.guarded_q1_ms = ms_since(t_gq0, Clock::now());
    auto t_gs0 = Clock::now();
    auto perm_guarded = multi_rg_sort_union(guarded_mc, n_threads, &guarded_gu);
    rep.guarded_sort_ms = ms_since(t_gs0, Clock::now());

    // Parity check against Raw32Col ground truth
    Raw32Col r32; r32.from_corpus(work);
    uint64_t ans_gt = raw_parallel_range(r32, lo_p, lo_l, true, hi_p, hi_l, true, n_threads);
    bool sort_ok = (perm_oracle == perm_naive) && (perm_guarded == perm_naive);
    if (sort_ok) {
        for (uint32_t k = 1; k < work.N; ++k) {
            if (raw_cmp(work.ptr(perm_guarded[k - 1]), work.len(perm_guarded[k - 1]),
                        work.ptr(perm_guarded[k]), work.len(perm_guarded[k])) > 0) { sort_ok = false; break; }
        }
    }
    rep.parity_ok = sort_ok && (ans_oracle == ans_gt) && (ans_naive == ans_gt) && (ans_guarded == ans_gt);
    return rep;
}
} // namespace lex10


namespace lex10 {

// ============================================================================
// 9. Flat Binary Corpus I/O & JSON Helpers
// ============================================================================
inline std::vector<Corpus> load_corpus_pack_bin(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Cannot open binary corpus pack: " + path);
    uint32_t magic = 0, ncols = 0;
    if (std::fread(&magic, 4, 1, f) != 1 || magic != 0x314E424CUL ||
        std::fread(&ncols, 4, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error("Invalid LEXBIN header in " + path);
    }
    std::vector<Corpus> cols(ncols);
    for (uint32_t c = 0; c < ncols; ++c) {
        uint32_t n = 0;
        if (std::fread(&n, 4, 1, f) != 1) { std::fclose(f); throw std::runtime_error("Truncated N"); }
        cols[c].N = n;
        cols[c].offs.resize(static_cast<size_t>(n) + 1);
        if (std::fread(cols[c].offs.data(), 8, static_cast<size_t>(n) + 1, f) != static_cast<size_t>(n) + 1) {
            std::fclose(f); throw std::runtime_error("Truncated offs");
        }
        uint64_t db = 0;
        if (std::fread(&db, 8, 1, f) != 1) { std::fclose(f); throw std::runtime_error("Truncated db"); }
        if (db != cols[c].offs[n]) { std::fclose(f); throw std::runtime_error("offs[N] != data_bytes"); }
        cols[c].data.resize(db);
        if (db > 0 && std::fread(cols[c].data.data(), 1, db, f) != db) {
            std::fclose(f); throw std::runtime_error("Truncated data");
        }
    }
    std::fclose(f);
    return cols;
}

inline std::vector<uint8_t> hex_decode(const std::string& h) {
    if (h == "-") return {};
    if (h.size() % 2 != 0) throw std::runtime_error("Odd hex length");
    std::vector<uint8_t> out(h.size() / 2);
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + (c - 'a'));
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + (c - 'A'));
        throw std::runtime_error("Invalid hex char");
    };
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>((nibble(h[2 * i]) << 4) | nibble(h[2 * i + 1]));
    return out;
}

inline std::string json_esc(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; }
        else o.push_back(static_cast<char>(c));
    }
    o.push_back('"');
    return o;
}

inline uint64_t hash_u32_vec(const std::vector<uint32_t>& v, const Corpus& c) {
    // Normalize order checksum by comparing raw strings (so tie-breaks across duplicate values never mask mismatches!)
    // Actually our tie-break everywhere on identical row values is rid ASC, so row IDs match identically too!
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (uint32_t idx : v) {
        h ^= mix64(raw_hash61(c.ptr(idx), c.len(idx)) ^ (static_cast<uint64_t>(idx) << 1));
        h = (h << 13) | (h >> 51);
    }
    return h;
}

inline bool same_sorted_values(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const Corpus& c) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        if (c.len(a[i]) != c.len(b[i]) ||
            (c.len(a[i]) > 0 && std::memcmp(c.ptr(a[i]), c.ptr(b[i]), c.len(a[i])) != 0)) {
            return false;
        }
    }
    return true;
}

template <typename Fn>
double med_ms(Fn&& fn, int reps = 5) {
    fn(); // warmup
    std::vector<double> ts(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        fn();
        ts[r] = ms_since(t0, Clock::now());
    }
    std::sort(ts.begin(), ts.end());
    return ts[reps / 2];
}

inline Corpus make_corpus_from_vec(const std::vector<std::string>& strs) {
    Corpus c;
    c.N = static_cast<uint32_t>(strs.size());
    c.offs.resize(static_cast<size_t>(c.N) + 1);
    uint64_t p = 0;
    for (uint32_t i = 0; i < c.N; ++i) {
        c.offs[i] = p;
        c.data.insert(c.data.end(), strs[i].begin(), strs[i].end());
        p += strs[i].size();
    }
    c.offs[c.N] = p;
    return c;
}

// ============================================================================
// 10. Exhaustive Runtime Self-Test (Throws std::runtime_error on ANY failure)
// ============================================================================
void run_self_test() {
    auto req = [](bool cond, const char* msg) {
        if (!cond) throw std::runtime_error(std::string("SELF_TEST_FAIL: ") + msg);
    };

    // Test 1: max_vocab < 256 clamp & 0xFF encoding completeness
    {
        std::vector<std::string> s = {"", "\xFF", "\xFF\xFF", "a\xFF", "abc", "\x00\xFF"};
        Corpus c = make_corpus_from_vec(s);
        LexTokCol col = build_col_with_threshold(c, 10, 2, 0.0);
        req(col.dict.V >= 256, "max_vocab clamp < 256 failed");
        for (uint32_t i = 0; i < c.N; ++i) req(col.decode_row(i) == s[i], "roundtrip 0xFF decode mismatch");
    }

    // Test 2: Canonical equivalence ("a","b")==("ab") AND Algorithm 1 residual re-entry ("a","b","z") vs ("ab","a")
    {
        std::vector<std::string> vocab;
        for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
        vocab.emplace_back("ab");
        std::sort(vocab.begin(), vocab.end());
        vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
        LexDict d; d.finalize_sorted(vocab);
        uint16_t t_a = d.byte_rank[static_cast<uint8_t>('a')];
        uint16_t t_b = d.byte_rank[static_cast<uint8_t>('b')];
        uint16_t t_z = d.byte_rank[static_cast<uint8_t>('z')];
        uint16_t t_ab = 0;
        for (uint32_t i = 0; i < d.V; ++i) if (d.toks[i] == "ab") t_ab = static_cast<uint16_t>(i);
        req(t_ab != 0, "t_ab missing");

        uint16_t s1[2] = {t_a, t_b};
        uint16_t s2[1] = {t_ab};
        req(lex_dict_cmp_tok_streams(d, s1, 2, s2, 1, 0, nullptr) == 0, "canonical ('a','b')==('ab') failed");

        uint16_t r1[3] = {t_a, t_b, t_z}; // "abz"
        uint16_t r2[2] = {t_ab, t_a};     // "aba"
        req(lex_dict_cmp_tok_streams(d, r1, 3, r2, 2, 0, nullptr) == 1, "Alg 1 residual re-entry ('abz'>'aba') failed");
        uint16_t r3[2] = {t_a, t_b};      // "ab"
        req(lex_dict_cmp_tok_streams(d, r3, 2, r2, 2, 0, nullptr) == -1, "Alg 1 prefix ('ab'<'aba') failed");
    }

    // Test 3: K == 0 guard on all TopK operators
    {
        Corpus c = make_corpus_from_vec({"a", "b", "c"});
        LexTokCol lcol = build_col_with_threshold(c, 512, 2, 0.0);
        Raw32Col rcol; rcol.from_corpus(c);
        HopeCol hcol = build_hope_alm16_col(c, 2);
        FsstPhysCol fcol = build_fsst_phys_col(c, 2);
        WholeValueDictCol dcol = build_whole_dict_col(c, 2);
        req(parallel_topk<true>(lcol, 0, 4).empty(), "Lex K=0");
        req(raw_parallel_topk_desc(rcol, 0, 4).empty(), "Raw K=0");
        req(hope_topk_desc(hcol, 0, 4).empty(), "HOPE K=0");
        req(fsst_fastdec_topk_desc(fcol, 0, 4).empty(), "FSST FastDec K=0");
        req(fsst_lex_topk_desc(fcol, 0, 4).empty(), "FSST Lex K=0");
        req(dict_parallel_topk_desc(dcol, 0, 4).empty(), "Dict K=0");
    }

    // Test 4: 6-way Parity on mixed adversarial + URL corpus (Range, MinMax, TopK, Sort, Distinct, GroupBy)
    {
        std::mt19937_64 rng(42);
        std::vector<std::string> rows;
        rows.reserve(10000);
        rows.push_back("");
        rows.push_back("a"); rows.push_back("ab"); rows.push_back("aba"); rows.push_back("abz");
        rows.push_back("\xFF"); rows.push_back("\xFF\x00");
        const char* domains[4] = {"https://example.com/", "https://example.org/app/", "http://a/", "https://ab/"};
        for (size_t i = rows.size(); i < 10000; ++i) {
            std::string s = domains[i % 4];
            if (i % 7 == 0) s += "cat/" + std::to_string((i / 7) % 120) + "/item_" + std::to_string(rng() % 50);
            else s += "u" + std::to_string(i % 900);
            if (i % 31 == 0) s.push_back(static_cast<char>(0xD0 + (i % 2)));
            rows.push_back(std::move(s));
        }
        Corpus c = make_corpus_from_vec(rows);
        Raw32Col rcol; rcol.from_corpus(c);
        LexTokCol lcol = build_col_with_threshold(c, 2048, 4, 0.0);
        HopeCol hcol = build_hope_alm16_col(c, 4);
        FsstPhysCol fcol = build_fsst_phys_col(c, 4);
        WholeValueDictCol dcol = build_whole_dict_col(c, 4);

        const uint8_t* lo = reinterpret_cast<const uint8_t*>("http://ab"); uint32_t ll = 9;
        const uint8_t* hi = reinterpret_cast<const uint8_t*>("https://example.com/u5"); uint32_t hl = 22;

        uint64_t r_gt = raw_parallel_range(rcol, lo, ll, true, hi, hl, true, 4);
        req(parallel_range_count(lcol, lo, ll, true, hi, hl, true, 4) == r_gt, "6-way Range Lex mismatch");
        req(parallel_range_count_nolut0(lcol, lo, ll, true, hi, hl, true, 4) == r_gt, "6-way Range NoLUT0 mismatch");
        req(hope_range_count(hcol, lo, ll, true, hi, hl, true, 4) == r_gt, "6-way Range HOPE mismatch");
        req(fsst_fastdec_range(fcol, lo, ll, true, hi, hl, true, 4) == r_gt, "6-way Range FSST_Fast mismatch");
        req(fsst_lex_range(fcol, lo, ll, true, hi, hl, true, 4) == r_gt, "6-way Range FSST_Lex mismatch");
        req(dict_parallel_range(dcol, lo, ll, true, hi, hl, true, 4) == r_gt, "6-way Range Dict mismatch");

        auto mm_gt = raw_parallel_minmax(rcol, 4);
        auto chk_mm = [&](std::pair<uint32_t, uint32_t> mm, const char* tag) {
            req(c.view(mm.first) == c.view(mm_gt.first) && c.view(mm.second) == c.view(mm_gt.second), tag);
        };
        chk_mm(parallel_minmax_nonempty(lcol, 4), "MinMax Lex mismatch");
        chk_mm(hope_minmax(hcol, 4), "MinMax HOPE mismatch");
        chk_mm(fsst_fastdec_minmax(fcol, 4), "MinMax FSST_Fast mismatch");
        chk_mm(fsst_lex_minmax(fcol, 4), "MinMax FSST_Lex mismatch");
        chk_mm(dict_parallel_minmax(dcol, 4), "MinMax Dict mismatch");

        auto tk_gt = raw_parallel_topk_desc(rcol, 25, 4);
        req(same_sorted_values(parallel_topk<true>(lcol, 25, 4), tk_gt, c), "TopK Lex mismatch");
        req(same_sorted_values(hope_topk_desc(hcol, 25, 4), tk_gt, c), "TopK HOPE mismatch");
        req(same_sorted_values(fsst_fastdec_topk_desc(fcol, 25, 4), tk_gt, c), "TopK FSST_Fast mismatch");
        req(same_sorted_values(fsst_lex_topk_desc(fcol, 25, 4), tk_gt, c), "TopK FSST_Lex mismatch");
        req(same_sorted_values(dict_parallel_topk_desc(dcol, 25, 4), tk_gt, c), "TopK Dict mismatch");

        auto s_gt = parallel_sort_duck12b_src(rcol, nullptr, rcol.N, 4);
        req(same_sorted_values(parallel_sort(lcol, 4), s_gt, c), "Sort Lex mismatch");
        req(same_sorted_values(parallel_sort_nohead(lcol, 4), s_gt, c), "Sort NoHead mismatch");
        req(same_sorted_values(parallel_sort_nosubend(lcol, 4), s_gt, c), "Sort NoSubEnd mismatch");
        req(same_sorted_values(hope_sort(hcol, 4), s_gt, c), "Sort HOPE mismatch");
        req(same_sorted_values(fsst_fastdec_sort(fcol, 4), s_gt, c), "Sort FSST_Fast mismatch");
        req(same_sorted_values(fsst_lex_sort(fcol, 4), s_gt, c), "Sort FSST_Lex mismatch");
        req(same_sorted_values(dict_parallel_sort(dcol, 4), s_gt, c), "Sort Dict mismatch");

        uint64_t dist_gt = raw_parallel_range_distinct(rcol, lo, ll, true, hi, hl, true, 4);
        req(parallel_range_count_distinct<true>(lcol, lo, ll, true, hi, hl, true, 4) == dist_gt, "Distinct Lex mismatch");
        req(hope_range_distinct(hcol, lo, ll, true, hi, hl, true, 4) == dist_gt, "Distinct HOPE mismatch");
        req(fsst_fastdec_range_distinct(fcol, lo, ll, true, hi, hl, true, 4) == dist_gt, "Distinct FSST_Fast mismatch");
        req(fsst_lex_range_distinct(fcol, lo, ll, true, hi, hl, true, 4) == dist_gt, "Distinct FSST_Lex mismatch");
        req(dict_parallel_range_distinct(dcol, lo, ll, true, hi, hl, true, 4) == dist_gt, "Distinct Dict mismatch");

        auto gb_gt = raw_parallel_groupby_count(rcol, lo, ll, true, hi, hl, true, 4);
        auto gb_lex = lex_parallel_groupby_count<true>(lcol, lo, ll, true, hi, hl, true, 4);
        auto gb_f1 = fsst_fastdec_groupby_count(fcol, lo, ll, true, hi, hl, true, 4);
        auto gb_f2 = fsst_lex_groupby_count(fcol, lo, ll, true, hi, hl, true, 4);
        auto gb_d = dict_parallel_groupby_count(dcol, lo, ll, true, hi, hl, true, 4);
        req(gb_lex.distinct_groups == gb_gt.distinct_groups && gb_lex.count_sq_checksum == gb_gt.count_sq_checksum, "GroupBy Lex mismatch");
        req(gb_f1.distinct_groups == gb_gt.distinct_groups && gb_f1.count_sq_checksum == gb_gt.count_sq_checksum, "GroupBy FSST_Fast mismatch");
        req(gb_f2.distinct_groups == gb_gt.distinct_groups && gb_f2.count_sq_checksum == gb_gt.count_sq_checksum, "GroupBy FSST_Lex mismatch");
        req(gb_d.distinct_groups == gb_gt.distinct_groups && gb_d.count_sq_checksum == gb_gt.count_sq_checksum, "GroupBy Dict mismatch");

        // Multi-RG G=25 parity + negative ShamIgnoreSubtree check
        MultiRgCol mc = build_multi_rg_col(c, 25, 1024, 4, 0.0, 0);
        GlobalLexUnion gu = build_global_lex_union(mc, 4);
        req(multi_rg_range_count(mc, lo, ll, true, hi, hl, true, true, 4) == r_gt, "MultiRG Range mismatch");
        req(same_sorted_values(multi_rg_topk_union_desc(mc, gu, 25, 4), tk_gt, c), "MultiRG TopK mismatch");
        req(same_sorted_values(multi_rg_sort_union(mc, 4, &gu), s_gt, c), "MultiRG Sort mismatch");
        req(multi_rg_homomorphic_distinct(mc, gu, lo, ll, true, hi, hl, true, 4) == dist_gt, "MultiRG Distinct mismatch");
        auto mgb = multi_rg_homomorphic_groupby_count(mc, gu, lo, ll, true, hi, hl, true, 4);
        req(mgb.distinct_groups == gb_gt.distinct_groups && mgb.count_sq_checksum == gb_gt.count_sq_checksum, "MultiRG GroupBy mismatch");

        // Negative control 1: ShamIgnoreSubtree in MultiRG on explicit ("ab") vs ("az")
        Corpus c_neg = make_corpus_from_vec({"ab", "az"});
        MultiRgCol mc_neg = build_multi_rg_col(c_neg, 2, 256, 1, 0.0, 0);
        // Ensure RG0 has token "ab", RG1 has token "a", so rank(a) < rank(ab) < rank(az)
        std::vector<std::string> v0, v1;
        for (int b = 0; b < 256; ++b) { v0.emplace_back(1, static_cast<char>(b)); v1.emplace_back(1, static_cast<char>(b)); }
        v0.emplace_back("ab"); v0.emplace_back("az"); std::sort(v0.begin(), v0.end());
        mc_neg.rgs[0].dict.finalize_sorted(v0); mc_neg.rgs[1].dict.finalize_sorted(v1);
        TokEncoderTrie tr0, tr1; tr0.build(mc_neg.rgs[0].dict); tr1.build(mc_neg.rgs[1].dict);
        mc_neg.rgs[0].toks.clear(); tr0.encode(reinterpret_cast<const uint8_t*>("ab"), 2, mc_neg.rgs[0].toks);
        mc_neg.rgs[0].offs = {0, static_cast<uint32_t>(mc_neg.rgs[0].toks.size())};
        mc_neg.rgs[1].toks.clear(); tr1.encode(reinterpret_cast<const uint8_t*>("az"), 2, mc_neg.rgs[1].toks);
        mc_neg.rgs[1].offs = {0, static_cast<uint32_t>(mc_neg.rgs[1].toks.size())};
        GlobalLexUnion gu_neg = build_global_lex_union(mc_neg, 1);
        req(cmp_multirg_union_rows<false>(mc_neg, gu_neg, 0, 0, 1, 0) == -1, "Exact union ('ab' < 'az') failed");
        req(cmp_multirg_union_rows<true>(mc_neg, gu_neg, 0, 0, 1, 0) == 1, "ShamIgnoreSubtree did NOT fail as negative control");

        // Test 5: 4-way Interval Join Parity at depth >= 16 + negative sham
        std::vector<std::string> rlos, rhis;
        for (int m = 0; m < 120; ++m) {
            std::string lo_r = "https://example.com/u" + std::to_string((m % 30) * 10);
            std::string hi_r = "https://example.com/u" + std::to_string((m % 30) * 10 + 180);
            rlos.push_back(lo_r); rhis.push_back(hi_r);
        }
        // Add boundary-crossing straddling intervals to trigger Mode 2 vs Sham Mode 1 error!
        rlos.push_back("http://a0"); rhis.push_back("http://a5");
        rlos.push_back("http://a5"); rhis.push_back("http://abz");
        Corpus crlo = make_corpus_from_vec(rlos), crhi = make_corpus_from_vec(rhis);
        RuleTable rt = build_compressed_rule_table(crlo, crhi, 512, 4);
        RawIntervalIndices ridx = build_raw_interval_indices(crlo, crhi);
        req(ridx.max_depth >= 16, "Self-test depth < 16");
        auto j_ebs = run_raw_elembs_join(rcol, ridx, 4);
        auto j_hnt = run_raw_hint_join(rcol, ridx, 4);
        auto j_fed = run_fsst_fastdec_elembs_join(fcol, ridx, 4);
        auto j_lex = parallel_overlapping_range_join<false>(lcol, rt, 4);
        req(j_lex.pairs == j_ebs.pairs && j_lex.checksum == j_ebs.checksum, "Join Lex vs Raw ElemBS mismatch");
        req(j_hnt.pairs == j_ebs.pairs && j_hnt.checksum == j_ebs.checksum, "Join Raw HINT mismatch");
        req(j_fed.pairs == j_ebs.pairs && j_fed.checksum == j_ebs.checksum, "Join FSST_FastDec mismatch");
        auto j_sham = parallel_overlapping_range_join<true>(lcol, rt, 4);
        req(j_sham.pairs != j_ebs.pairs, "ShamDisablePrefixBounds failed to diverge on straddling rule");
    }

    // Test 6: Genuine 1,000-distinct-dict parallel GlobalLexUnion + uniqueness assert
    {
        std::vector<LexDict> dicts(1000);
        std::vector<const LexDict*> ptrs(1000);
        for (int g = 0; g < 1000; ++g) {
            std::vector<std::string> v;
            for (int b = 0; b < 256; ++b) v.emplace_back(1, static_cast<char>(b));
            v.push_back("pre");
            v.push_back("prefix_" + std::to_string(g));
            v.push_back("zz_" + std::to_string(g * 7 + 3));
            std::sort(v.begin(), v.end());
            dicts[g].finalize_sorted(v);
            ptrs[g] = &dicts[g];
        }
        GlobalLexUnion g1 = build_global_lex_union_from_dicts(ptrs, 1);
        GlobalLexUnion g8 = build_global_lex_union_from_dicts(ptrs, 8);
        req(g1.U == g8.U && g1.U > 2000, "Genuine 1000-dict GlobalLexUnion U mismatch");
        req(g1.u_subtree_end == g8.u_subtree_end && g1.g_rank == g8.g_rank, "1t vs 8t GlobalLexUnion parity mismatch");
    }

    // Test 7: IceLakeCacheSim bounds & Drift Guard detection
    {
        IceLakeCacheSim sim;
        std::vector<uint8_t> buf(4096, 1);
        sim.access_span(buf.data(), buf.size());
        req(sim.line_accesses >= 64 && sim.l1_misses <= sim.line_accesses && sim.l2_misses <= sim.l1_misses, "CacheSim bounds");
        std::vector<std::string> drows;
        for (int i = 0; i < 6000; ++i) drows.push_back("https://news.example.com/article/" + std::to_string(i % 200));
        Corpus dc = make_corpus_from_vec(drows);
        FrozenAppendReport fap = bench_frozen_append_with_drift_guard(dc, 4, 1.4, true, 1024, 2, "self_test_shift");
        req(fap.parity_ok && fap.drift_alerts >= 1, "Drift guard failed to catch script shift or parity");
    }
    std::cout << "SELF_TEST_OK\n";
}

inline std::string read_text_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Cannot open text file: " + path);
    std::string out;
    char buf[8192];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) out.append(buf, n);
    std::fclose(f);
    return out;
}

// ============================================================================
// 11. Suites M1..M7 Zero-Copy In-Memory & CLI Runners
// ============================================================================
void run_suite_m1(const std::vector<Corpus>& cols, const std::string& qspec_text, int threads, std::ostream& os) {
    std::vector<Raw32Col> rcols(cols.size());
    std::vector<LexTokCol> lcols(cols.size());
    std::vector<FsstPhysCol> fcols(cols.size());
    std::vector<WholeValueDictCol> dcols(cols.size());

    os << "{\n  \"suite\": \"m1\", \"threads\": " << threads << ", \"columns\": [\n";
    for (size_t ci = 0; ci < cols.size(); ++ci) {
        rcols[ci].from_corpus(cols[ci]);
        double tr = 0, rn = 0, en = 0;
        auto t_l0 = Clock::now();
        lcols[ci] = build_col_with_threshold(cols[ci], 65535, threads, 1.3, 50000U, &tr, &rn, &en);
        double l_tot = ms_since(t_l0, Clock::now());

        auto t_f0 = Clock::now();
        fcols[ci] = build_fsst_phys_col(cols[ci], threads);
        double f_tot = ms_since(t_f0, Clock::now());

        auto t_d0 = Clock::now();
        dcols[ci] = build_whole_dict_col(cols[ci], threads);
        double d_tot = ms_since(t_d0, Clock::now());

        if (ci > 0) os << ",\n";
        os << "    {\"col\": " << ci
           << ", \"N\": " << cols[ci].N
           << ", \"raw_mb\": " << rcols[ci].size_mb()
           << ", \"lex_mb\": " << lcols[ci].active_mb()
           << ", \"lex_bypassed\": " << (lcols[ci].bypassed ? "true" : "false")
           << ", \"lex_V\": " << lcols[ci].dict.V
           << ", \"lex_build_ms\": " << l_tot
           << ", \"lex_train_ms\": " << tr << ", \"lex_renum_ms\": " << rn << ", \"lex_enc_ms\": " << en
           << ", \"fsst_fast_mb\": " << fcols[ci].active_mb(false)
           << ", \"fsst_lex_mb\": " << fcols[ci].active_mb(true)
           << ", \"fsst_build_ms\": " << f_tot
           << ", \"dict_mb\": " << dcols[ci].active_mb()
           << ", \"dict_D\": " << dcols[ci].D
           << ", \"dict_build_ms\": " << d_tot << "}";
    }
    os << "\n  ],\n  \"queries\": [\n";

    std::istringstream qiss(qspec_text);
    std::string line;
    bool first_q = true;
    while (std::getline(qiss, line)) {
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        // Format: NAME|TYPE|COL0|COL1|HEX_LO|INC_LO|HEX_HI|INC_HI|K
        std::vector<std::string> parts;
        size_t p = 0;
        while (true) {
            size_t q = line.find('|', p);
            if (q == std::string::npos) { parts.push_back(line.substr(p)); break; }
            parts.push_back(line.substr(p, q - p));
            p = q + 1;
        }
        if (parts.size() < 9) throw std::runtime_error("Bad qfile line: " + line);
        std::string qname = parts[0], qtype = parts[1];
        int c0 = std::stoi(parts[2]), c1 = std::stoi(parts[3]);
        auto blo = hex_decode(parts[4]), bhi = hex_decode(parts[6]);
        bool ilo = (parts[5] == "1"), ihi = (parts[7] == "1");
        uint32_t K = static_cast<uint32_t>(std::stoul(parts[8]));
        const uint8_t* lp = blo.empty() ? reinterpret_cast<const uint8_t*>("") : blo.data();
        const uint8_t* hp = bhi.empty() ? reinterpret_cast<const uint8_t*>("") : bhi.data();
        uint32_t ll = static_cast<uint32_t>(blo.size()), hl = static_cast<uint32_t>(bhi.size());

        double raw_ms = 0, lex_ms = 0, fsst_f_ms = 0, fsst_l_ms = 0, dict_ms = 0;
        uint64_t ans_gt = 0;
        bool parity_ok = true;

        if (qtype == "RANGE") {
            raw_ms = med_ms([&]() { ans_gt = raw_parallel_range(rcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            uint64_t a_lex = 0, a_ff = 0, a_fl = 0, a_dc = 0;
            lex_ms = med_ms([&]() { a_lex = parallel_range_count(lcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            fsst_f_ms = med_ms([&]() { a_ff = fsst_fastdec_range(fcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            fsst_l_ms = med_ms([&]() { a_fl = fsst_lex_range(fcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            dict_ms = med_ms([&]() { a_dc = dict_parallel_range(dcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            parity_ok = (a_lex == ans_gt && a_ff == ans_gt && a_fl == ans_gt && a_dc == ans_gt);
        } else if (qtype == "MINMAX") {
            std::pair<uint32_t, uint32_t> mm_gt{}, mm_lx{}, mm_ff{}, mm_fl{}, mm_dc{};
            raw_ms = med_ms([&]() { mm_gt = raw_parallel_minmax(rcols[c0], threads); });
            lex_ms = med_ms([&]() { mm_lx = parallel_minmax_nonempty(lcols[c0], threads); });
            fsst_f_ms = med_ms([&]() { mm_ff = fsst_fastdec_minmax(fcols[c0], threads); });
            fsst_l_ms = med_ms([&]() { mm_fl = fsst_lex_minmax(fcols[c0], threads); });
            dict_ms = med_ms([&]() { mm_dc = dict_parallel_minmax(dcols[c0], threads); });
            auto same_mm = [&](std::pair<uint32_t, uint32_t> m) {
                return cols[c0].view(m.first) == cols[c0].view(mm_gt.first) && cols[c0].view(m.second) == cols[c0].view(mm_gt.second);
            };
            parity_ok = same_mm(mm_lx) && same_mm(mm_ff) && same_mm(mm_fl) && same_mm(mm_dc);
            ans_gt = mm_gt.first;
        } else if (qtype == "TOPK") {
            std::vector<uint32_t> v_gt, v_lx, v_ff, v_fl, v_dc;
            raw_ms = med_ms([&]() { v_gt = raw_parallel_topk_desc(rcols[c0], K, threads); });
            lex_ms = med_ms([&]() { v_lx = parallel_topk<true>(lcols[c0], K, threads); });
            fsst_f_ms = med_ms([&]() { v_ff = fsst_fastdec_topk_desc(fcols[c0], K, threads); });
            fsst_l_ms = med_ms([&]() { v_fl = fsst_lex_topk_desc(fcols[c0], K, threads); });
            dict_ms = med_ms([&]() { v_dc = dict_parallel_topk_desc(dcols[c0], K, threads); });
            parity_ok = same_sorted_values(v_lx, v_gt, cols[c0]) && same_sorted_values(v_ff, v_gt, cols[c0]) &&
                        same_sorted_values(v_fl, v_gt, cols[c0]) && same_sorted_values(v_dc, v_gt, cols[c0]);
            ans_gt = v_gt.size();
        } else if (qtype == "SORT") {
            std::vector<uint32_t> v_gt, v_lx, v_ff, v_fl, v_dc;
            raw_ms = med_ms([&]() { v_gt = parallel_sort_duck12b_src(rcols[c0], nullptr, rcols[c0].N, threads); }, 3);
            lex_ms = med_ms([&]() { v_lx = parallel_sort(lcols[c0], threads); }, 3);
            fsst_f_ms = med_ms([&]() { v_ff = fsst_fastdec_sort(fcols[c0], threads); }, 3);
            fsst_l_ms = med_ms([&]() { v_fl = fsst_lex_sort(fcols[c0], threads); }, 3);
            dict_ms = med_ms([&]() { v_dc = dict_parallel_sort(dcols[c0], threads); }, 3);
            parity_ok = same_sorted_values(v_lx, v_gt, cols[c0]) && same_sorted_values(v_ff, v_gt, cols[c0]) &&
                        same_sorted_values(v_fl, v_gt, cols[c0]) && same_sorted_values(v_dc, v_gt, cols[c0]);
            ans_gt = hash_u32_vec(v_gt, cols[c0]);
        } else if (qtype == "DISTINCT") {
            raw_ms = med_ms([&]() { ans_gt = raw_parallel_range_distinct(rcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            uint64_t a_lex = 0, a_ff = 0, a_fl = 0, a_dc = 0;
            lex_ms = med_ms([&]() { a_lex = parallel_range_count_distinct<true>(lcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            fsst_f_ms = med_ms([&]() { a_ff = fsst_fastdec_range_distinct(fcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            fsst_l_ms = med_ms([&]() { a_fl = fsst_lex_range_distinct(fcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            dict_ms = med_ms([&]() { a_dc = dict_parallel_range_distinct(dcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            parity_ok = (a_lex == ans_gt && a_ff == ans_gt && a_fl == ans_gt && a_dc == ans_gt);
        } else if (qtype == "GROUPBY") {
            MultiRgGroupByRes g_gt, g_lx, g_ff, g_fl, g_dc;
            raw_ms = med_ms([&]() { g_gt = raw_parallel_groupby_count(rcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            lex_ms = med_ms([&]() { g_lx = lex_parallel_groupby_count<true>(lcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            fsst_f_ms = med_ms([&]() { g_ff = fsst_fastdec_groupby_count(fcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            fsst_l_ms = med_ms([&]() { g_fl = fsst_lex_groupby_count(fcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            dict_ms = med_ms([&]() { g_dc = dict_parallel_groupby_count(dcols[c0], lp, ll, ilo, hp, hl, ihi, threads); });
            parity_ok = (g_lx.distinct_groups == g_gt.distinct_groups && g_lx.count_sq_checksum == g_gt.count_sq_checksum &&
                         g_ff.distinct_groups == g_gt.distinct_groups && g_ff.count_sq_checksum == g_gt.count_sq_checksum &&
                         g_fl.distinct_groups == g_gt.distinct_groups && g_fl.count_sq_checksum == g_gt.count_sq_checksum &&
                         g_dc.distinct_groups == g_gt.distinct_groups && g_dc.count_sq_checksum == g_gt.count_sq_checksum);
            ans_gt = g_gt.distinct_groups;
        } else if (qtype == "SORT2") {
            std::vector<uint32_t> v_gt, v_lx, v_ff;
            raw_ms = med_ms([&]() { v_gt = raw_parallel_sort_2col(rcols[c0], rcols[c1], threads); }, 3);
            lex_ms = med_ms([&]() { v_lx = lex_parallel_sort_2col(lcols[c0], lcols[c1], threads); }, 3);
            fsst_f_ms = med_ms([&]() {
                Raw32Col d0 = fsst_fastdec_materialize_all(fcols[c0], threads);
                Raw32Col d1 = fsst_fastdec_materialize_all(fcols[c1], threads);
                v_ff = raw_parallel_sort_2col(d0, d1, threads);
            }, 3);
            parity_ok = same_sorted_values(v_lx, v_gt, cols[c0]) && same_sorted_values(v_ff, v_gt, cols[c0]) &&
                        same_sorted_values(v_lx, v_gt, cols[c1]) && same_sorted_values(v_ff, v_gt, cols[c1]);
            ans_gt = hash_u32_vec(v_gt, cols[c0]);
        } else if (qtype == "LATEMAT") {
            std::vector<uint32_t> v_gt, v_lx, v_ff;
            auto raw_lm = [&]() {
                std::vector<uint32_t> cand;
                for (uint32_t i = 0; i < rcols[c0].N; ++i) {
                    int lc = raw_cmp(rcols[c0].ptr(i), rcols[c0].len(i), lp, ll);
                    if (ilo ? (lc >= 0) : (lc > 0)) {
                        int uc = raw_cmp(rcols[c0].ptr(i), rcols[c0].len(i), hp, hl);
                        if (ihi ? (uc <= 0) : (uc < 0)) cand.push_back(i);
                    }
                }
                std::vector<uint32_t> top; top.reserve(K);
                auto bt = [&](uint32_t a, uint32_t b) {
                    int r = raw_cmp(rcols[c1].ptr(a), rcols[c1].len(a), rcols[c1].ptr(b), rcols[c1].len(b));
                    return (r != 0) ? (r > 0) : (a < b);
                };
                for (uint32_t rid : cand) {
                    if (top.size() < K) { top.push_back(rid); std::push_heap(top.begin(), top.end(), bt); }
                    else if (bt(rid, top.front())) { std::pop_heap(top.begin(), top.end(), bt); top.back() = rid; std::push_heap(top.begin(), top.end(), bt); }
                }
                std::sort(top.begin(), top.end(), bt);
                return top;
            };
            raw_ms = med_ms([&]() { v_gt = raw_lm(); });
            lex_ms = med_ms([&]() { v_lx = parallel_latemat_range_topk(lcols[c0], lp, ll, ilo, hp, hl, ihi, lcols[c1], K, threads); });
            fsst_f_ms = med_ms([&]() {
                Raw32Col d0 = fsst_fastdec_materialize_all(fcols[c0], threads);
                Raw32Col d1 = fsst_fastdec_materialize_all(fcols[c1], threads);
                std::vector<uint32_t> cand;
                for (uint32_t i = 0; i < d0.N; ++i) {
                    int lc = raw_cmp(d0.ptr(i), d0.len(i), lp, ll);
                    if (ilo ? (lc >= 0) : (lc > 0)) {
                        int uc = raw_cmp(d0.ptr(i), d0.len(i), hp, hl);
                        if (ihi ? (uc <= 0) : (uc < 0)) cand.push_back(i);
                    }
                }
                std::vector<uint32_t> top; top.reserve(K);
                auto bt = [&](uint32_t a, uint32_t b) {
                    int r = raw_cmp(d1.ptr(a), d1.len(a), d1.ptr(b), d1.len(b));
                    return (r != 0) ? (r > 0) : (a < b);
                };
                for (uint32_t rid : cand) {
                    if (top.size() < K) { top.push_back(rid); std::push_heap(top.begin(), top.end(), bt); }
                    else if (bt(rid, top.front())) { std::pop_heap(top.begin(), top.end(), bt); top.back() = rid; std::push_heap(top.begin(), top.end(), bt); }
                }
                std::sort(top.begin(), top.end(), bt);
                v_ff = std::move(top);
            });
            parity_ok = same_sorted_values(v_lx, v_gt, cols[c1]) && same_sorted_values(v_ff, v_gt, cols[c1]);
            ans_gt = v_gt.size();
        } else if (qtype == "LATEMAT_C0") {
            // Match e009 Q5: WHERE col[c0] BETWEEN lo AND hi ORDER BY col[c0] DESC, row_id ASC LIMIT K, projecting payload col[c1]!
            std::vector<uint32_t> v_gt, v_lx, v_ff;
            auto raw_lm0 = [&]() {
                std::vector<uint32_t> cand;
                for (uint32_t i = 0; i < rcols[c0].N; ++i) {
                    int lc = raw_cmp(rcols[c0].ptr(i), rcols[c0].len(i), lp, ll);
                    if (ilo ? (lc >= 0) : (lc > 0)) {
                        int uc = raw_cmp(rcols[c0].ptr(i), rcols[c0].len(i), hp, hl);
                        if (ihi ? (uc <= 0) : (uc < 0)) cand.push_back(i);
                    }
                }
                std::vector<uint32_t> top; top.reserve(K);
                auto bt = [&](uint32_t a, uint32_t b) {
                    int r = raw_cmp(rcols[c0].ptr(a), rcols[c0].len(a), rcols[c0].ptr(b), rcols[c0].len(b));
                    return (r != 0) ? (r > 0) : (a < b);
                };
                for (uint32_t rid : cand) {
                    if (top.size() < K) { top.push_back(rid); std::push_heap(top.begin(), top.end(), bt); }
                    else if (bt(rid, top.front())) { std::pop_heap(top.begin(), top.end(), bt); top.back() = rid; std::push_heap(top.begin(), top.end(), bt); }
                }
                std::sort(top.begin(), top.end(), bt);
                volatile size_t pay_chk = 0;
                for (uint32_t rid : top) pay_chk += rcols[c1].len(rid);
                (void)pay_chk;
                return top;
            };
            raw_ms = med_ms([&]() { v_gt = raw_lm0(); });
            lex_ms = med_ms([&]() {
                v_lx = parallel_latemat_range_topk(lcols[c0], lp, ll, ilo, hp, hl, ihi, lcols[c0], K, threads);
                volatile size_t pay_chk = 0;
                for (uint32_t rid : v_lx) pay_chk += lcols[c1].decode_row(rid).size();
                (void)pay_chk;
            });
            fsst_f_ms = med_ms([&]() {
                Raw32Col d0 = fsst_fastdec_materialize_all(fcols[c0], threads);
                std::vector<uint32_t> cand;
                for (uint32_t i = 0; i < d0.N; ++i) {
                    int lc = raw_cmp(d0.ptr(i), d0.len(i), lp, ll);
                    if (ilo ? (lc >= 0) : (lc > 0)) {
                        int uc = raw_cmp(d0.ptr(i), d0.len(i), hp, hl);
                        if (ihi ? (uc <= 0) : (uc < 0)) cand.push_back(i);
                    }
                }
                std::vector<uint32_t> top; top.reserve(K);
                auto bt = [&](uint32_t a, uint32_t b) {
                    int r = raw_cmp(d0.ptr(a), d0.len(a), d0.ptr(b), d0.len(b));
                    return (r != 0) ? (r > 0) : (a < b);
                };
                for (uint32_t rid : cand) {
                    if (top.size() < K) { top.push_back(rid); std::push_heap(top.begin(), top.end(), bt); }
                    else if (bt(rid, top.front())) { std::pop_heap(top.begin(), top.end(), bt); top.back() = rid; std::push_heap(top.begin(), top.end(), bt); }
                }
                std::sort(top.begin(), top.end(), bt);
                std::string s_tmp;
                for (uint32_t rid : top) fcols[c1].decode_row_into(rid, s_tmp);
                v_ff = std::move(top);
            });
            parity_ok = same_sorted_values(v_lx, v_gt, cols[c0]) && same_sorted_values(v_ff, v_gt, cols[c0]) &&
                        same_sorted_values(v_lx, v_gt, cols[c1]) && same_sorted_values(v_ff, v_gt, cols[c1]);
            ans_gt = v_gt.size();
        }
        if (!parity_ok) throw std::runtime_error("M1 parity failed on query " + qname);
        if (!first_q) os << ",\n";
        first_q = false;
        os << "    {\"name\": " << json_esc(qname) << ", \"type\": " << json_esc(qtype)
           << ", \"ans\": " << ans_gt << ", \"parity\": true"
           << ", \"raw_ms\": " << raw_ms << ", \"lex_ms\": " << lex_ms
           << ", \"fsst_fast_ms\": " << fsst_f_ms << ", \"fsst_lex_ms\": " << fsst_l_ms
           << ", \"dict_ms\": " << dict_ms << "}";
    }
    os << "\n  ]\n}\n";
}

void run_suite_m2(const std::vector<Corpus>& cols, int threads, std::ostream& os) {
    const Corpus& src = cols[0];
    uint32_t N = std::min<uint32_t>(1000000U, src.N);
    std::unordered_set<std::string_view> u_set; u_set.reserve(N);
    std::vector<std::string_view> uniq; uniq.reserve(N);
    for (uint32_t i = 0; i < src.N && uniq.size() < N; ++i) {
        std::string_view sv = src.view(i);
        if (!sv.empty() && u_set.insert(sv).second) uniq.push_back(sv);
    }
    double pcts[7] = {0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00};
    os << "{\n  \"suite\": \"m2\", \"N\": " << N << ", \"threads\": " << threads << ", \"rows\": [\n";
    for (int pi = 0; pi < 7; ++pi) {
        uint32_t D = std::min<uint32_t>(static_cast<uint32_t>(uniq.size()), std::max<uint32_t>(100U, static_cast<uint32_t>(N * pcts[pi])));
        Corpus c; c.N = N; c.offs.resize(static_cast<size_t>(N) + 1);
        c.data.reserve(N * 48ULL);
        uint64_t pos = 0;
        std::mt19937_64 rng(100ULL + pi);
        for (uint32_t i = 0; i < N; ++i) {
            c.offs[i] = pos;
            uint32_t pick = (i < D) ? i : static_cast<uint32_t>(rng() % D);
            std::string_view sv = uniq[pick];
            c.data.insert(c.data.end(), sv.begin(), sv.end());
            pos += sv.size();
        }
        c.offs[N] = pos;
        Raw32Col rc; rc.from_corpus(c);

        std::vector<std::string> qv;
        for (uint32_t i = 0; i < N; i += std::max(1U, N / 5000U)) qv.emplace_back(c.view(i));
        std::sort(qv.begin(), qv.end());
        std::string lo_s = qv[qv.size() * 20 / 100], hi_s = qv[qv.size() * 21 / 100];
        if (lo_s >= hi_s) { lo_s = qv[0]; hi_s = qv[qv.size() / 3]; }
        const uint8_t* lp = reinterpret_cast<const uint8_t*>(lo_s.data()); uint32_t ll = static_cast<uint32_t>(lo_s.size());
        const uint8_t* hp = reinterpret_cast<const uint8_t*>(hi_s.data()); uint32_t hl = static_cast<uint32_t>(hi_s.size());

        auto t0 = Clock::now(); LexTokCol lc = build_col_with_threshold(c, 65535, threads, 0.0); double lex_b = ms_since(t0, Clock::now());
        auto t1 = Clock::now(); WholeValueDictCol dc = build_whole_dict_col(c, threads); double dict_b = ms_since(t1, Clock::now());
        auto t2 = Clock::now(); FsstPhysCol fc = build_fsst_phys_col(c, threads); double fl_b = ms_since(t2, Clock::now());

        uint64_t rg_gt = 0, rg_lx = 0, rg_dc = 0, rg_fl = 0;
        double raw_q1 = med_ms([&]() { rg_gt = raw_parallel_range(rc, lp, ll, true, hp, hl, true, threads); });
        double lex_q1 = med_ms([&]() { rg_lx = parallel_range_count(lc, lp, ll, true, hp, hl, true, threads); });
        double dict_q1 = med_ms([&]() { rg_dc = dict_parallel_range(dc, lp, ll, true, hp, hl, true, threads); });
        double fl_q1 = med_ms([&]() { rg_fl = fsst_lex_range(fc, lp, ll, true, hp, hl, true, threads); });

        uint64_t ds_gt = 0, ds_lx = 0, ds_dc = 0, ds_fl = 0;
        double raw_d = med_ms([&]() { ds_gt = raw_parallel_range_distinct(rc, lp, ll, true, hp, hl, true, threads); });
        double lex_d = med_ms([&]() { ds_lx = parallel_range_count_distinct<true>(lc, lp, ll, true, hp, hl, true, threads); });
        double dict_d = med_ms([&]() { ds_dc = dict_parallel_range_distinct(dc, lp, ll, true, hp, hl, true, threads); });
        double fl_d = med_ms([&]() { ds_fl = fsst_lex_range_distinct(fc, lp, ll, true, hp, hl, true, threads); });

        std::vector<uint32_t> s_gt, s_lx, s_dc, s_fl;
        double raw_s = med_ms([&]() { s_gt = parallel_sort_duck12b_src(rc, nullptr, rc.N, threads); }, 3);
        double lex_s = med_ms([&]() { s_lx = parallel_sort(lc, threads); }, 3);
        double dict_s = med_ms([&]() { s_dc = dict_parallel_sort(dc, threads); }, 3);
        double fl_s = med_ms([&]() { s_fl = fsst_lex_sort(fc, threads); }, 3);

        if (rg_lx != rg_gt || rg_dc != rg_gt || rg_fl != rg_gt || ds_lx != ds_gt || ds_dc != ds_gt || ds_fl != ds_gt ||
            !same_sorted_values(s_lx, s_gt, c) || !same_sorted_values(s_dc, s_gt, c) || !same_sorted_values(s_fl, s_gt, c)) {
            throw std::runtime_error("M2 parity error");
        }
        if (pi > 0) os << ",\n";
        os << "    {\"dn_pct\": " << (100.0 * D / N) << ", \"D\": " << dc.D
           << ", \"raw_mb\": " << rc.size_mb() << ", \"lex_mb\": " << lc.active_mb()
           << ", \"dict_mb\": " << dc.active_mb() << ", \"fsst_lex_mb\": " << fc.active_mb(true)
           << ", \"lex_build_ms\": " << lex_b << ", \"dict_build_ms\": " << dict_b << ", \"fsst_build_ms\": " << fl_b
           << ", \"raw_q1_ms\": " << raw_q1 << ", \"lex_q1_ms\": " << lex_q1 << ", \"dict_q1_ms\": " << dict_q1 << ", \"fsst_lex_q1_ms\": " << fl_q1
           << ", \"raw_dist_ms\": " << raw_d << ", \"lex_dist_ms\": " << lex_d << ", \"dict_dist_ms\": " << dict_d << ", \"fsst_lex_dist_ms\": " << fl_d
           << ", \"raw_sort_ms\": " << raw_s << ", \"lex_sort_ms\": " << lex_s << ", \"dict_sort_ms\": " << dict_s << ", \"fsst_lex_sort_ms\": " << fl_s
           << ", \"parity\": true}";
    }
    os << "\n  ]\n}\n";
}

void run_suite_m3(const std::vector<Corpus>& cols, const std::string& qlo_hex, const std::string& qhi_hex, uint32_t trace_sort_n, std::ostream& os) {
    const Corpus& c = cols[0];
    Raw32Col rc; rc.from_corpus(c);
    LexTokCol lc = build_col_with_threshold(c, 65535, 16, 1.3);
    HopeCol hc = build_hope_alm16_col(c, 16);
    FsstPhysCol fc = build_fsst_phys_col(c, 16);
    WholeValueDictCol dc = build_whole_dict_col(c, 16);

    auto blo = hex_decode(qlo_hex), bhi = hex_decode(qhi_hex);
    auto r_rows = profile_range_sim_and_rdtsc(rc, lc, hc, fc, dc, blo.data(), static_cast<uint32_t>(blo.size()), true, bhi.data(), static_cast<uint32_t>(bhi.size()), true);
    auto s_rows = profile_sort_sim_and_rdtsc(rc, lc, hc, fc, dc, trace_sort_n);

    for (size_t i = 1; i < r_rows.size(); ++i) {
        if (r_rows[i].result_check != r_rows[0].result_check) throw std::runtime_error("M3 range parity mismatch");
    }
    auto print_rows = [&](const std::vector<MicroArchRow>& rs) {
        for (size_t i = 0; i < rs.size(); ++i) {
            if (i > 0) os << ",\n";
            const auto& r = rs[i];
            os << "    {\"backend\": " << json_esc(r.backend)
               << ", \"wall_ms\": " << r.wall_ms
               << ", \"cycles_per_row\": " << r.cycles_per_row
               << ", \"logical_b_per_row\": " << r.logical_b_per_row
               << ", \"l1_misses_per_row\": " << r.l1_misses_per_row
               << ", \"l2_misses_per_row\": " << r.l2_misses_per_row
               << ", \"o1_fast_pct\": " << r.o1_fast_pct
               << ", \"straddle_or_fallback_pct\": " << r.straddle_or_fallback_pct << "}";
        }
    };
    os << "{\n  \"suite\": \"m3\", \"N\": " << c.N << ", \"trace_sort_n\": " << trace_sort_n
       << ", \"hope_mb\": " << hc.compressed_mb() << ", \"lex_mb\": " << lc.active_mb()
       << ",\n  \"range_rows\": [\n";
    print_rows(r_rows);
    os << "\n  ],\n  \"sort_rows\": [\n";
    print_rows(s_rows);
    os << "\n  ]\n}\n";
}

void run_suite_m4(const std::vector<Corpus>& cols, int threads, std::ostream& os) {
    const Corpus& c = cols[0];
    Raw32Col rc; rc.from_corpus(c);
    LexTokCol lc = build_col_with_threshold(c, 65535, threads, 1.3);
    FsstPhysCol fc = build_fsst_phys_col(c, threads);

    auto perm = parallel_sort(lc, threads);
    double sels[6] = {0.0001, 0.001, 0.01, 0.10, 0.50, 0.90};
    os << "{\n  \"suite\": \"m4\", \"threads\": " << threads << ", \"N\": " << c.N << ", \"selectivity\": [\n";
    uint32_t start_idx = c.N / 20;
    for (int i = 0; i < 6; ++i) {
        uint32_t span = std::max<uint32_t>(1U, static_cast<uint32_t>(c.N * sels[i]));
        uint32_t lo_i = (sels[i] >= 0.85) ? (c.N / 40) : start_idx;
        uint32_t hi_i = std::min<uint32_t>(c.N - 1, lo_i + span);
        std::string lo_s(c.view(perm[lo_i])), hi_s(c.view(perm[hi_i]));
        const uint8_t* lp = reinterpret_cast<const uint8_t*>(lo_s.data()); uint32_t ll = static_cast<uint32_t>(lo_s.size());
        const uint8_t* hp = reinterpret_cast<const uint8_t*>(hi_s.data()); uint32_t hl = static_cast<uint32_t>(hi_s.size());
        RangeStats rst;
        uint64_t ans_gt = 0, ans_lex = 0, ans_nl = 0, ans_ff = 0;
        double raw_ms = med_ms([&]() { ans_gt = raw_parallel_range(rc, lp, ll, true, hp, hl, true, threads); });
        double lex_ms = med_ms([&]() { ans_lex = parallel_range_count(lc, lp, ll, true, hp, hl, true, threads, &rst); });
        double nlut_ms = med_ms([&]() { ans_nl = parallel_range_count_nolut0(lc, lp, ll, true, hp, hl, true, threads); });
        double ff_ms = med_ms([&]() { ans_ff = fsst_fastdec_range(fc, lp, ll, true, hp, hl, true, threads); });
        if (ans_lex != ans_gt || ans_nl != ans_gt || ans_ff != ans_gt) throw std::runtime_error("M4 sel parity fail");
        if (i > 0) os << ",\n";
        os << "    {\"target_sel_pct\": " << (sels[i] * 100.0)
           << ", \"actual_sel_pct\": " << (100.0 * ans_gt / c.N)
           << ", \"lut_acc_pct\": " << (100.0 * rst.lut_acc / c.N)
           << ", \"lut_rej_pct\": " << (100.0 * rst.lut_rej / c.N)
           << ", \"straddle_pct\": " << (100.0 * rst.lut_strad / c.N)
           << ", \"raw_ms\": " << raw_ms << ", \"lex_ms\": " << lex_ms
           << ", \"nolut0_ms\": " << nlut_ms << ", \"fsst_fast_ms\": " << ff_ms << "}";
    }
    // 100% Straddle Adversarial >64B Common Prefix Workload (1M full, 50K smoke)
    uint32_t SN = (c.N < 100000U) ? 50000U : 1000000U;
    std::string pfx = "https://global-enterprise-analytics-platform.internal/v2/tenant-0001/shard-";
    std::vector<std::string> adv; adv.reserve(SN);
    for (uint32_t i = 0; i < SN; ++i) adv.push_back(pfx + std::to_string(100000U + (i % 500000U)));
    Corpus ac = make_corpus_from_vec(adv);
    Raw32Col arc; arc.from_corpus(ac);
    LexTokCol alc = build_col_with_threshold(ac, 65535, threads, 0.0);
    FsstPhysCol afc = build_fsst_phys_col(ac, threads);
    std::string alo = pfx + "200000", ahi = pfx + "350000";
    const uint8_t* alp = reinterpret_cast<const uint8_t*>(alo.data()); uint32_t all = static_cast<uint32_t>(alo.size());
    const uint8_t* ahp = reinterpret_cast<const uint8_t*>(ahi.data()); uint32_t ahl = static_cast<uint32_t>(ahi.size());
    RangeStats arst;
    uint64_t agt = 0, alx = 0, anl = 0, aff = 0;
    double a_raw = med_ms([&]() { agt = raw_parallel_range(arc, alp, all, true, ahp, ahl, true, threads); });
    double a_lex = med_ms([&]() { alx = parallel_range_count(alc, alp, all, true, ahp, ahl, true, threads, &arst); });
    double a_nl = med_ms([&]() { anl = parallel_range_count_nolut0(alc, alp, all, true, ahp, ahl, true, threads); });
    double a_ff = med_ms([&]() { aff = fsst_fastdec_range(afc, alp, all, true, ahp, ahl, true, threads); });
    if (alx != agt || anl != agt || aff != agt) throw std::runtime_error("M4 straddle parity fail");
    os << "\n  ],\n  \"adversarial_straddle\": {\"N\": " << SN << ", \"prefix_len\": " << pfx.size()
       << ", \"straddle_pct\": " << (100.0 * arst.lut_strad / SN)
       << ", \"raw_ms\": " << a_raw << ", \"lex_ms\": " << a_lex
       << ", \"nolut0_ms\": " << a_nl << ", \"fsst_fast_ms\": " << a_ff << "}\n}\n";
}

void run_suite_m5(const std::vector<Corpus>& cols, int threads, std::ostream& os) {
    const Corpus& fact = cols[0];
    Raw32Col rfact; rfact.from_corpus(fact);
    LexTokCol lfact = build_col_with_threshold(fact, 65535, threads, 1.3);
    FsstPhysCol ffact = build_fsst_phys_col(fact, threads);

    // Collect sorted unique URL strings from strided sample (<= 200K) to build clean interval rules
    std::vector<std::string> samp;
    uint32_t stride = std::max<uint32_t>(1U, fact.N / 200000U);
    for (uint32_t i = 0; i < fact.N; i += stride) samp.emplace_back(fact.view(i));
    std::sort(samp.begin(), samp.end());
    samp.erase(std::unique(samp.begin(), samp.end()), samp.end());

    struct Cfg { uint32_t M, target_depth; const char* name; };
    Cfg cfgs[5] = {
        {10000, 1, "M10K_disjoint_d1"},
        {50000, 1, "M50K_disjoint_d1"},
        {50000, 4, "M50K_overlap_d4"},
        {50000, 16, "M50K_overlap_d16"},
        {50000, 64, "M50K_overlap_d64"}
    };
    os << "{\n  \"suite\": \"m5\", \"threads\": " << threads << ", \"N\": " << fact.N << ", \"rows\": [\n";
    for (int ci = 0; ci < 5; ++ci) {
        uint32_t M = cfgs[ci].M, d = cfgs[ci].target_depth;
        std::vector<std::string> rlos; rlos.reserve(M);
        std::vector<std::string> rhis; rhis.reserve(M);
        size_t U = samp.size();
        for (uint32_t m = 0; m < M; ++m) {
            size_t idx_lo = (static_cast<uint64_t>(m) * (U - 2)) / M;
            size_t span = (d == 1) ? std::max<size_t>(1, ((U - 2) / M) / 3)
                                   : std::max<size_t>(2, ((static_cast<uint64_t>(d) * (U - 2)) / M));
            size_t idx_hi = std::min(U - 1, idx_lo + span);
            if (idx_hi <= idx_lo) idx_hi = std::min(U - 1, idx_lo + 1);
            if (idx_lo < idx_hi && samp[idx_lo] < samp[idx_hi]) {
                rlos.push_back(samp[idx_lo]);
                rhis.push_back(samp[idx_hi]);
            }
        }
        Corpus clo = make_corpus_from_vec(rlos), chi = make_corpus_from_vec(rhis);
        RuleTable rt = build_compressed_rule_table(clo, chi, 65535, threads);
        RawIntervalIndices ridx = build_raw_interval_indices(clo, chi);

        RuleJoinStats j_lex{}, j_ebs{}, j_hnt{}, j_ff{};
        double lex_p = med_ms([&]() { j_lex = parallel_overlapping_range_join<false>(lfact, rt, threads); }, 3);
        double ebs_p = med_ms([&]() { j_ebs = run_raw_elembs_join(rfact, ridx, threads); }, 3);
        double hnt_p = med_ms([&]() { j_hnt = run_raw_hint_join(rfact, ridx, threads); }, 3);
        double ff_p = med_ms([&]() { j_ff = run_fsst_fastdec_elembs_join(ffact, ridx, threads); }, 3);

        if (j_lex.pairs != j_ebs.pairs || j_lex.checksum != j_ebs.checksum ||
            j_hnt.pairs != j_ebs.pairs || j_hnt.checksum != j_ebs.checksum ||
            j_ff.pairs != j_ebs.pairs || j_ff.checksum != j_ebs.checksum) {
            throw std::runtime_error(std::string("M5 parity mismatch on ") + cfgs[ci].name);
        }
        if (ci > 0) os << ",\n";
        os << "    {\"config\": " << json_esc(cfgs[ci].name) << ", \"M\": " << rt.M
           << ", \"elem_buckets\": " << j_lex.num_elem_buckets << ", \"max_depth\": " << j_lex.max_overlap_depth
           << ", \"pairs\": " << j_lex.pairs
           << ", \"lex_dir_ms\": " << j_lex.bridge_dir_ms << ", \"lex_probe_ms\": " << lex_p << ", \"lex_mb\": " << j_lex.index_mb
           << ", \"ebs_bld_ms\": " << j_ebs.bridge_dir_ms << ", \"ebs_probe_ms\": " << ebs_p << ", \"ebs_mb\": " << j_ebs.index_mb
           << ", \"hint_bld_ms\": " << j_hnt.bridge_dir_ms << ", \"hint_probe_ms\": " << hnt_p << ", \"hint_mb\": " << j_hnt.index_mb
           << ", \"fsst_fast_probe_ms\": " << ff_p
           << ", \"o1_acc_pct\": " << (100.0 * j_lex.o1_accepts / fact.N)
           << ", \"o1_rej_pct\": " << (100.0 * j_lex.o1_rejects / fact.N)
           << ", \"strad_pct\": " << (100.0 * j_lex.straddles / fact.N) << ", \"parity\": true}";
    }
    os << "\n  ]\n}\n";
}

void run_suite_m6(const std::vector<Corpus>& cols, const std::string& qlo_hex, const std::string& qhi_hex, int threads, std::ostream& os) {
    const Corpus& c = cols[0];
    Raw32Col rc; rc.from_corpus(c);
    auto blo = hex_decode(qlo_hex), bhi = hex_decode(qhi_hex);
    const uint8_t* lp = blo.data(); uint32_t ll = static_cast<uint32_t>(blo.size());
    const uint8_t* hp = bhi.data(); uint32_t hl = static_cast<uint32_t>(bhi.size());

    // 1. Genuine 1,000-distinct-dict Stress (1t & 16t) built from real disjoint 5K slices + distinct markers
    std::vector<LexDict> g1k_dicts(1000);
    std::vector<const LexDict*> g1k_ptrs(1000);
    {
        std::atomic<uint32_t> nxt{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    uint32_t g = nxt.fetch_add(1, std::memory_order_relaxed);
                    if (g >= 1000) break;
                    uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(g) * c.N) / 1000);
                    uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(g + 1) * c.N) / 1000);
                    Corpus sub = c.slice_copy(s, e);
                    auto voc = train_tok_vocab_fast(sub, 65000U, 2500U);
                    voc.push_back("rg_marker_" + std::to_string(g)); // guaranteed unique across all 1000 dicts!
                    std::sort(voc.begin(), voc.end());
                    voc.erase(std::unique(voc.begin(), voc.end()), voc.end());
                    g1k_dicts[g].finalize_sorted(std::move(voc));
                    g1k_ptrs[g] = &g1k_dicts[g];
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    GlobalLexUnion gu_1t, gu_16t;
    double g1k_1t_ms = med_ms([&]() { gu_1t = build_global_lex_union_from_dicts(g1k_ptrs, 1); }, 3);
    double g1k_16t_ms = med_ms([&]() { gu_16t = build_global_lex_union_from_dicts(g1k_ptrs, threads); }, 3);
    if (gu_1t.U != gu_16t.U || gu_1t.u_subtree_end != gu_16t.u_subtree_end) {
        throw std::runtime_error("M6 1000-dict 1t vs 16t union mismatch");
    }

    uint64_t dist_gt = raw_parallel_range_distinct(rc, lp, ll, true, hp, hl, true, threads);
    MultiRgGroupByRes gb_gt = raw_parallel_groupby_count(rc, lp, ll, true, hp, hl, true, threads);
    double raw_sort_ms = 0, raw_topk_ms = 0, raw_dist_ms = 0, raw_gb_ms = 0;
    std::vector<uint32_t> s_gt, tk_gt;
    raw_sort_ms = med_ms([&]() { s_gt = parallel_sort_duck12b_src(rc, nullptr, rc.N, threads); }, 3);
    raw_topk_ms = med_ms([&]() { tk_gt = raw_parallel_topk_desc(rc, 100, threads); }, 3);
    raw_dist_ms = med_ms([&]() { (void)raw_parallel_range_distinct(rc, lp, ll, true, hp, hl, true, threads); }, 3);
    raw_gb_ms = med_ms([&]() { (void)raw_parallel_groupby_count(rc, lp, ll, true, hp, hl, true, threads); }, 3);

    struct MCfg { uint32_t G, shared_D; const char* name; };
    MCfg mcfgs[3] = {{20, 0, "G20_250K"}, {50, 0, "G50_100K"}, {1000, 50, "G1000_Shared50"}};
    os << "{\n  \"suite\": \"m6\", \"threads\": " << threads << ", \"N\": " << c.N
       << ",\n  \"genuine_1k_union\": {\"G\": 1000, \"sum_vg\": " << gu_16t.sum_vg
       << ", \"U\": " << gu_16t.U << ", \"meta_mb\": " << gu_16t.meta_mb()
       << ", \"ms_1t\": " << g1k_1t_ms << ", \"ms_16t\": " << g1k_16t_ms << "}"
       << ",\n  \"raw_baselines\": {\"sort_ms\": " << raw_sort_ms << ", \"topk_ms\": " << raw_topk_ms
       << ", \"dist_ms\": " << raw_dist_ms << ", \"groupby_ms\": " << raw_gb_ms << "}"
       << ",\n  \"configs\": [\n";
    for (int i = 0; i < 3; ++i) {
        auto tb0 = Clock::now();
        MultiRgCol mc = build_multi_rg_col(c, mcfgs[i].G, 65535, threads, 1.3, mcfgs[i].shared_D);
        double col_bld_ms = ms_since(tb0, Clock::now());
        GlobalLexUnion gu;
        double union_ms = med_ms([&]() { gu = build_global_lex_union(mc, threads); }, 3);
        double sort_cold = 0, sort_amort = 0, topk_ms = 0, dist_ms = 0, gb_ms = 0;
        std::vector<uint32_t> s_lx, tk_lx;
        sort_amort = med_ms([&]() { s_lx = multi_rg_sort_union(mc, threads, &gu); }, 3);
        sort_cold = union_ms + sort_amort;
        topk_ms = med_ms([&]() { tk_lx = multi_rg_topk_union_desc(mc, gu, 100, threads); }, 3);
        uint64_t dist_lx = 0;
        dist_ms = med_ms([&]() { dist_lx = multi_rg_homomorphic_distinct(mc, gu, lp, ll, true, hp, hl, true, threads); }, 3);
        MultiRgGroupByRes gb_lx{};
        gb_ms = med_ms([&]() { gb_lx = multi_rg_homomorphic_groupby_count(mc, gu, lp, ll, true, hp, hl, true, threads); }, 3);
        if (!same_sorted_values(s_lx, s_gt, c) || !same_sorted_values(tk_lx, tk_gt, c) ||
            dist_lx != dist_gt || gb_lx.distinct_groups != gb_gt.distinct_groups ||
            gb_lx.count_sq_checksum != gb_gt.count_sq_checksum) {
            throw std::runtime_error(std::string("M6 parity mismatch on ") + mcfgs[i].name);
        }
        if (i > 0) os << ",\n";
        os << "    {\"name\": " << json_esc(mcfgs[i].name) << ", \"G\": " << mc.G
           << ", \"shared_D\": " << mcfgs[i].shared_D
           << ", \"active_mb\": " << mc.active_mb() << ", \"union_meta_mb\": " << gu.meta_mb()
           << ", \"U\": " << gu.U << ", \"col_build_ms\": " << col_bld_ms
           << ", \"union_ms\": " << union_ms << ", \"sort_cold_ms\": " << sort_cold
           << ", \"sort_amort_ms\": " << sort_amort << ", \"topk_ms\": " << topk_ms
           << ", \"dist_ms\": " << dist_ms << ", \"groupby_ms\": " << gb_ms << ", \"parity\": true}";
    }
    os << "\n  ]\n}\n";
}

void run_suite_m7(const std::vector<Corpus>& cols, const std::string& qlo_hex, const std::string& qhi_hex, int threads, std::ostream& os) {
    const Corpus& c = cols[0];
    Raw32Col rc; rc.from_corpus(c);
    auto blo = hex_decode(qlo_hex), bhi = hex_decode(qhi_hex);
    const uint8_t* lp = blo.data(); uint32_t ll = static_cast<uint32_t>(blo.size());
    const uint8_t* hp = bhi.data(); uint32_t hl = static_cast<uint32_t>(bhi.size());

    LexTokCol full_col = build_col_with_threshold(c, 65535, threads, 1.3);
    HopeCol hope_col = build_hope_alm16_col(c, threads);

    uint64_t ans_gt = raw_parallel_range(rc, lp, ll, true, hp, hl, true, threads);
    auto s_gt = parallel_sort_duck12b_src(rc, nullptr, rc.N, threads);

    RangeStats full_rst;
    double raw_q1 = med_ms([&]() { (void)raw_parallel_range(rc, lp, ll, true, hp, hl, true, threads); });
    double raw_sort = med_ms([&]() { (void)parallel_sort_duck12b_src(rc, nullptr, rc.N, threads); }, 3);
    double lex_q1 = med_ms([&]() { (void)parallel_range_count(full_col, lp, ll, true, hp, hl, true, threads, &full_rst); });
    double nlut_q1 = med_ms([&]() { (void)parallel_range_count_nolut0(full_col, lp, ll, true, hp, hl, true, threads); });
    double lex_sort = med_ms([&]() { (void)parallel_sort(full_col, threads); }, 3);
    double nhead_sort = med_ms([&]() { (void)parallel_sort_nohead(full_col, threads); }, 3);
    double nsub_sort = med_ms([&]() { (void)parallel_sort_nosubend(full_col, threads); }, 3);
    double hope_q1 = med_ms([&]() { (void)hope_range_count(hope_col, lp, ll, true, hp, hl, true, threads); });
    double hope_sort_ms = med_ms([&]() { (void)hope_sort(hope_col, threads); }, 3);

    if (hope_range_count(hope_col, lp, ll, true, hp, hl, true, threads) != ans_gt ||
        parallel_range_count_nolut0(full_col, lp, ll, true, hp, hl, true, threads) != ans_gt ||
        !same_sorted_values(parallel_sort_nohead(full_col, threads), s_gt, c) ||
        !same_sorted_values(parallel_sort_nosubend(full_col, threads), s_gt, c) ||
        !same_sorted_values(hope_sort(hope_col, threads), s_gt, c)) {
        throw std::runtime_error("M7 ablation parity fail");
    }

    // Incompressible UUID/Hex-64B Guardrail Check (1M full, 50K smoke)
    uint32_t UN = (c.N < 100000U) ? 50000U : 1000000U;
    std::vector<std::string> uuids; uuids.reserve(UN);
    std::mt19937_64 urng(777);
    const char hexch[] = "0123456789abcdef";
    for (uint32_t i = 0; i < UN; ++i) {
        std::string u(36, '0');
        uint64_t a = urng(), b = urng();
        for (int k = 0; k < 16; ++k) { u[k] = hexch[(a >> (k * 4)) & 15]; u[20 + k] = hexch[(b >> (k * 4)) & 15]; }
        u[8] = u[13] = u[18] = u[23] = '-';
        uuids.push_back(std::move(u));
    }
    Corpus u_c = make_corpus_from_vec(uuids);
    Raw32Col u_rc; u_rc.from_corpus(u_c);
    LexTokCol u_noguard = build_col_with_threshold(u_c, 65535, threads, 0.0);
    LexTokCol u_guard = build_col_with_threshold(u_c, 65535, threads, 1.3);
    const uint8_t* u_lo = reinterpret_cast<const uint8_t*>("40000000");
    const uint8_t* u_hi = reinterpret_cast<const uint8_t*>("48000000");
    double u_raw_s = med_ms([&]() { (void)parallel_sort_duck12b_src(u_rc, nullptr, u_rc.N, threads); }, 3);
    double u_ng_s = med_ms([&]() { (void)parallel_sort(u_noguard, threads); }, 3);
    double u_g_s = med_ms([&]() { (void)parallel_sort(u_guard, threads); }, 3);
    double u_raw_r = med_ms([&]() { (void)raw_parallel_range(u_rc, u_lo, 8, true, u_hi, 8, true, threads); });
    double u_g_r = med_ms([&]() { (void)parallel_range_count(u_guard, u_lo, 8, true, u_hi, 8, true, threads); });

    // V_cap & S_cap sensitivity sweeps on URL 5M
    uint32_t vcaps[4] = {1024, 4096, 16384, 65535};
    uint32_t scaps[4] = {25000, 50000, 250000, 500000};

    // Frozen Append Normal Drift vs Cyrillic Script Shift (using 1M slice of URL so total < 10s cleanly, or full 5M!)
    FrozenAppendReport f_norm = bench_frozen_append_with_drift_guard(c, 5, 1.4, false, 65535, threads, "url5m_normal_G5");
    FrozenAppendReport f_shift = bench_frozen_append_with_drift_guard(c, 5, 1.4, true, 65535, threads, "url5m_cyrillic_shift_G5");
    if (!f_norm.parity_ok || !f_shift.parity_ok) throw std::runtime_error("M7 frozen append parity fail");

    os << "{\n  \"suite\": \"m7\", \"threads\": " << threads << ", \"N\": " << c.N
       << ",\n  \"ablations\": {\"raw_mb\": " << rc.size_mb() << ", \"lex_mb\": " << full_col.active_mb()
       << ", \"hope_mb\": " << hope_col.compressed_mb() << ", \"hope_V\": " << hope_col.V
       << ", \"raw_q1_ms\": " << raw_q1 << ", \"lex_q1_ms\": " << lex_q1 << ", \"nolut0_q1_ms\": " << nlut_q1 << ", \"hope_q1_ms\": " << hope_q1
       << ", \"raw_sort_ms\": " << raw_sort << ", \"lex_sort_ms\": " << lex_sort
       << ", \"nohead_sort_ms\": " << nhead_sort << ", \"nosub_sort_ms\": " << nsub_sort << ", \"hope_sort_ms\": " << hope_sort_ms << "}"
       << ",\n  \"guardrail_uuid\": {\"N\": " << u_c.N << ", \"raw_mb\": " << u_rc.size_mb()
       << ", \"noguard_mb\": " << u_noguard.active_mb() << ", \"guard_mb\": " << u_guard.active_mb()
       << ", \"guard_bypassed\": " << (u_guard.bypassed ? "true" : "false")
       << ", \"raw_range_ms\": " << u_raw_r << ", \"guard_range_ms\": " << u_g_r
       << ", \"raw_sort_ms\": " << u_raw_s << ", \"noguard_sort_ms\": " << u_ng_s << ", \"guard_sort_ms\": " << u_g_s << "}"
       << ",\n  \"vcaps\": [\n";
    for (int i = 0; i < 4; ++i) {
        double tr = 0, rn = 0, en = 0;
        LexTokCol vc = build_col_with_threshold(c, vcaps[i], threads, 0.0, 50000U, &tr, &rn, &en);
        RangeStats vs;
        double q1 = med_ms([&]() { (void)parallel_range_count(vc, lp, ll, true, hp, hl, true, threads, &vs); });
        double sm = med_ms([&]() { (void)parallel_sort(vc, threads); }, 3);
        if (i > 0) os << ",\n";
        os << "    {\"vcap\": " << vcaps[i] << ", \"V\": " << vc.dict.V << ", \"mb\": " << vc.active_mb()
           << ", \"cr\": " << (rc.size_mb() / vc.active_mb())
           << ", \"train_ms\": " << tr << ", \"renum_ms\": " << rn << ", \"enc_ms\": " << en
           << ", \"q1_ms\": " << q1 << ", \"sort_ms\": " << sm
           << ", \"straddle_pct\": " << (100.0 * vs.lut_strad / c.N) << "}";
    }
    os << "\n  ],\n  \"scaps\": [\n";
    for (int i = 0; i < 4; ++i) {
        double tr = 0, rn = 0, en = 0;
        LexTokCol sc = build_col_with_threshold(c, 65535U, threads, 0.0, scaps[i], &tr, &rn, &en);
        double q1 = med_ms([&]() { (void)parallel_range_count(sc, lp, ll, true, hp, hl, true, threads); });
        double sm = med_ms([&]() { (void)parallel_sort(sc, threads); }, 3);
        if (i > 0) os << ",\n";
        os << "    {\"scap\": " << scaps[i] << ", \"scap_pct\": " << (100.0 * scaps[i] / c.N)
           << ", \"mb\": " << sc.active_mb() << ", \"cr\": " << (rc.size_mb() / sc.active_mb())
           << ", \"train_ms\": " << tr << ", \"renum_ms\": " << rn << ", \"enc_ms\": " << en
           << ", \"q1_ms\": " << q1 << ", \"sort_ms\": " << sm << "}";
    }
    auto print_fa = [&](const FrozenAppendReport& f) {
        os << "{\"mode\": " << json_esc(f.mode) << ", \"N\": " << f.total_rows << ", \"raw_mb\": " << f.raw_mb
           << ", \"oracle_cr\": " << f.oracle_cr << ", \"oracle_build_ms\": " << f.oracle_build_ms
           << ", \"oracle_q1_ms\": " << f.oracle_q1_ms << ", \"oracle_sort_ms\": " << f.oracle_sort_ms
           << ", \"naive_cr\": " << f.naive_cr << ", \"naive_q1_ms\": " << f.naive_q1_ms << ", \"naive_sort_ms\": " << f.naive_sort_ms
           << ", \"guarded_cr\": " << f.guarded_cr << ", \"guarded_adapt_ms\": " << f.guarded_adapt_ms
           << ", \"guarded_q1_ms\": " << f.guarded_q1_ms << ", \"guarded_sort_ms\": " << f.guarded_sort_ms
           << ", \"drift_alerts\": " << f.drift_alerts << "}";
    };
    os << "\n  ],\n  \"frozen_append\": [\n    ";
    print_fa(f_norm);
    os << ",\n    ";
    print_fa(f_shift);
    os << "\n  ]\n}\n";
}

} // namespace lex10

extern "C" {
int lex10_self_test() {
    try { lex10::run_self_test(); return 0; }
    catch (...) { return 1; }
}
uint64_t lex10_abi_version() { return 2026121401ULL; }

const char* lex10_run_inmem_json(const char* suite_c, uint32_t ncols,
                                 const uint32_t* col_n, const uint64_t* const* col_offs,
                                 const uint8_t* const* col_data, const char* qspec_c,
                                 const char* qlo_hex_c, const char* qhi_hex_c,
                                 int threads, uint32_t trace_sort_n) {
    std::ostringstream oss;
    try {
        std::vector<lex10::Corpus> cols(ncols);
        for (uint32_t i = 0; i < ncols; ++i) {
            uint32_t n = col_n[i];
            cols[i].N = n;
            cols[i].offs.assign(col_offs[i], col_offs[i] + static_cast<size_t>(n) + 1);
            uint64_t db = cols[i].offs[n];
            if (db > 0 && col_data[i]) cols[i].data.assign(col_data[i], col_data[i] + db);
        }
        std::string suite = suite_c ? suite_c : "";
        std::string qspec = qspec_c ? qspec_c : "";
        std::string qlo = qlo_hex_c ? qlo_hex_c : "";
        std::string qhi = qhi_hex_c ? qhi_hex_c : "";
        if (suite == "m1") lex10::run_suite_m1(cols, qspec, threads, oss);
        else if (suite == "m2") lex10::run_suite_m2(cols, threads, oss);
        else if (suite == "m3") lex10::run_suite_m3(cols, qlo, qhi, trace_sort_n, oss);
        else if (suite == "m4") lex10::run_suite_m4(cols, threads, oss);
        else if (suite == "m5") lex10::run_suite_m5(cols, threads, oss);
        else if (suite == "m6") lex10::run_suite_m6(cols, qlo, qhi, threads, oss);
        else if (suite == "m7") lex10::run_suite_m7(cols, qlo, qhi, threads, oss);
        else throw std::runtime_error("Unknown suite: " + suite);
    } catch (const std::exception& ex) {
        std::ostringstream err;
        err << "{\"error\": " << lex10::json_esc(ex.what()) << "}";
        std::string es = err.str();
        char* out = new char[es.size() + 1];
        std::memcpy(out, es.c_str(), es.size() + 1);
        return out;
    }
    std::string s = oss.str();
    char* out = new char[s.size() + 1];
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

void lex10_free_str(const char* s) {
    delete[] s;
}
}

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    try {
        std::string suite, bin_path, qfile, qlo_hex, qhi_hex;
        int threads = 16;
        uint32_t trace_sort_n = 200000U;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--self-test") { lex10::run_self_test(); return 0; }
            else if (a == "--suite" && i + 1 < argc) suite = argv[++i];
            else if (a == "--bin" && i + 1 < argc) bin_path = argv[++i];
            else if (a == "--qfile" && i + 1 < argc) qfile = argv[++i];
            else if (a == "--qlo" && i + 1 < argc) qlo_hex = argv[++i];
            else if (a == "--qhi" && i + 1 < argc) qhi_hex = argv[++i];
            else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
            else if (a == "--trace-sort-n" && i + 1 < argc) trace_sort_n = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
        auto cols = lex10::load_corpus_pack_bin(bin_path);
        if (suite == "m1") lex10::run_suite_m1(cols, lex10::read_text_file(qfile), threads, std::cout);
        else if (suite == "m2") lex10::run_suite_m2(cols, threads, std::cout);
        else if (suite == "m3") lex10::run_suite_m3(cols, qlo_hex, qhi_hex, trace_sort_n, std::cout);
        else if (suite == "m4") lex10::run_suite_m4(cols, threads, std::cout);
        else if (suite == "m5") lex10::run_suite_m5(cols, threads, std::cout);
        else if (suite == "m6") lex10::run_suite_m6(cols, qlo_hex, qhi_hex, threads, std::cout);
        else if (suite == "m7") lex10::run_suite_m7(cols, qlo_hex, qhi_hex, threads, std::cout);
        else throw std::runtime_error("Usage: --self-test | --suite m1..m7 ...");
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
#endif
