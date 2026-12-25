// lex_token_e018.cpp — VLDB 2027 Unified Aliasing-Free D/N Cardinality Sweep Engine
// Standalone C++17 engine (zero cross-script imports; -O3 -march=icelake-server -Wall -Wextra -Werror):
//   1. Coprime permutation sampling in Tok65K (gcd(step, N) == 1), eliminating periodic stride aliasing.
//   2. Unified length-balanced 1M real ClickBench URL D/N sweep (0.1%..100%), evaluating Raw32,
//      Cpp-DICT (uint32 & adaptive 16/32b), DICT-FC-BP (16-bucket front-coding + ceil(log2 D) bit-packing),
//      and LexToken on the EXACT same corpus at every D/N point with 100% range & sort parity assertions.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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

namespace lex18 {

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
    return {v[v.size() / 2], v[(v.size() * 3) / 4] - v[v.size() / 4], v[0]};
}

inline int raw_cmp(const uint8_t* a, uint32_t la, const uint8_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    if (m > 0) {
        int c = std::memcmp(a, b, m);
        if (c != 0) return c < 0 ? -1 : 1;
    }
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

inline std::pair<bool, std::string> next_prefix_str(std::string_view p) {
    std::string s(p);
    while (!s.empty() && static_cast<uint8_t>(s.back()) == 0xFFU) s.pop_back();
    if (s.empty()) return {false, {}};
    s.back() = static_cast<char>(static_cast<uint8_t>(s.back()) + 1U);
    return {true, std::move(s)};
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

inline uint64_t wy_mum(uint64_t a, uint64_t b) {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
}

inline uint64_t wyhash64(const uint8_t* p, uint32_t len, uint64_t seed = 0xa0761d6478bd642fULL) {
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

inline uint64_t raw_range_count(const Raw32Col& col, const uint8_t* lo, uint32_t lo_l,
                                const uint8_t* hi, uint32_t hi_l, int n_threads) {
    int nt = std::max(1, n_threads);
    auto w = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        for (uint32_t i = s; i < e; ++i) {
            if (raw_cmp(col.ptr(i), col.len(i), lo, lo_l) >= 0 &&
                raw_cmp(col.ptr(i), col.len(i), hi, hi_l) <= 0) ++c;
        }
        return c;
    };
    if (nt == 1 || col.N < 8192) return w(0, col.N);
    std::vector<uint64_t> loc(nt, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = w(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

struct DuckKey { uint64_t k0; uint32_t k1; uint32_t row_id; };

std::vector<uint32_t> parallel_sort_raw32(const Raw32Col& rc, int n_threads) {
    uint32_t N = rc.N;
    if (N == 0) return {};
    int nt = std::max(1, n_threads);
    std::vector<DuckKey> keys(N);
    auto init_s = [&](uint32_t s, uint32_t e) {
        for (uint32_t i = s; i < e; ++i)
            keys[i] = {load_be64_pad(rc.ptr(i), rc.len(i), 0), load_be32_pad(rc.ptr(i), rc.len(i), 8), i};
    };
    auto cmp_k = [&](const DuckKey& a, const DuckKey& b) {
        if (a.k0 != b.k0) return a.k0 < b.k0;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        uint32_t la = rc.len(a.row_id), lb = rc.len(b.row_id);
        if (la > 12 || lb > 12) {
            uint32_t ra = la > 12 ? la - 12 : 0, rb = lb > 12 ? lb - 12 : 0;
            int c = raw_cmp(rc.ptr(a.row_id) + (la > 12 ? 12 : la), ra,
                            rc.ptr(b.row_id) + (lb > 12 ? 12 : lb), rb);
            if (c != 0) return c < 0;
        }
        return a.row_id < b.row_id;
    };
    if (nt == 1 || N < 16384) {
        init_s(0, N);
        std::sort(keys.begin(), keys.end(), cmp_k);
        std::vector<uint32_t> out(N);
        for (uint32_t i = 0; i < N; ++i) out[i] = keys[i].row_id;
        return out;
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
    uint32_t ns = std::min<uint32_t>(N, static_cast<uint32_t>(nt) * 64U);
    std::vector<DuckKey> samp(ns);
    for (uint32_t i = 0; i < ns; ++i) samp[i] = keys[(static_cast<uint64_t>(i) * N) / ns];
    std::sort(samp.begin(), samp.end(), cmp_k);
    std::vector<DuckKey> splits;
    for (int t = 1; t < nt; ++t) splits.push_back(samp[(static_cast<size_t>(t) * ns) / nt]);
    std::vector<std::vector<std::vector<DuckKey>>> bkts(nt, std::vector<std::vector<DuckKey>>(nt));
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
            ts.emplace_back([&, t, s, e]() {
                for (int b = 0; b < nt; ++b) bkts[t][b].reserve((e - s) / nt + 64);
                for (uint32_t i = s; i < e; ++i) {
                    size_t b = static_cast<size_t>(std::lower_bound(splits.begin(), splits.end(), keys[i], cmp_k) - splits.begin());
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
                std::sort(part.begin(), part.end(), cmp_k);
                for (size_t i = 0; i < sz; ++i) res[boff[b] + i] = part[i].row_id;
            });
        }
        for (auto& th : ts) th.join();
    }
    return res;
}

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

inline uint64_t coprime_step_for(uint32_t N) {
    if (N <= 1U) return 1ULL;
    uint64_t step = 2654435761ULL % static_cast<uint64_t>(N);
    if (step == 0ULL) step = 1ULL;
    while (std::gcd(step, static_cast<uint64_t>(N)) != 1ULL) {
        ++step;
        if (step >= static_cast<uint64_t>(N)) step = 1ULL;
    }
    return step;
}

// Tok65K subsampled batched pair trainer with coprime permutation sampling (zero periodic aliasing)
std::vector<std::string> train_tok_vocab_fast(const Corpus& c, uint32_t max_vocab_in = 65535, uint32_t sample_cap = 50000U) {
    uint32_t max_vocab = std::min<uint32_t>(65535U, std::max<uint32_t>(256U, max_vocab_in));
    uint32_t samp_n = std::min<uint32_t>(c.N, sample_cap);
    std::vector<std::string> vocab; vocab.reserve(max_vocab);
    std::unordered_set<std::string> seen; seen.reserve(max_vocab * 2U);
    for (int b = 0; b < 256; ++b) { std::string s(1, static_cast<char>(b)); vocab.push_back(s); seen.insert(std::move(s)); }
    if (samp_n == 0 || vocab.size() >= max_vocab) return vocab;
    uint64_t step = coprime_step_for(c.N);
    std::vector<std::vector<uint32_t>> sents(samp_n);
    for (uint32_t s = 0; s < samp_n; ++s) {
        uint32_t i = static_cast<uint32_t>((static_cast<uint64_t>(s) * step) % static_cast<uint64_t>(c.N));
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

LexTokCol build_tok65k_col(const Corpus& c, uint32_t max_vocab, int n_threads, double guardrail_thresh = 0.0,
                           uint32_t sample_cap = 50000U, double* out_bld_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab_fast(c, max_vocab, sample_cap);
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    LexTokCol col;
    col.N = c.N;
    col.raw_bytes = c.offs[c.N];
    col.dict.finalize_sorted(std::move(vocab));
    encode_corpus_into_col(c, col, n_threads);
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
    if (out_bld_ms) *out_bld_ms = ms_since(t0, Clock::now());
    return col;
}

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
        return 1;
    }
    if (pos == plen) return (idx == end_idx) ? 0 : 1;
    return -1;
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
    double fixed_u32_mb() const {
        return (static_cast<double>(N) * 4.0 + arena.size() + arena_offs.size() * 4.0) / (1024.0 * 1024.0);
    }
};

WholeValueDictCol build_whole_dict_col(const Corpus& c, int n_threads, double* out_bld_ms = nullptr) {
    auto t0 = Clock::now();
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
    if (out_bld_ms) *out_bld_ms = ms_since(t0, Clock::now());
    return dc;
}

uint64_t dict_range_count(const WholeValueDictCol& dc, const uint8_t* lo, uint32_t lo_l,
                          const uint8_t* hi, uint32_t hi_l, int n_threads) {
    uint32_t l = 0, r = dc.D;
    while (l < r) {
        uint32_t m = l + ((r - l) >> 1);
        if (raw_cmp(dc.ptr_code(m), dc.len_code(m), lo, lo_l) < 0) l = m + 1;
        else r = m;
    }
    uint32_t c_lo = l;
    l = c_lo; r = dc.D;
    while (l < r) {
        uint32_t m = l + ((r - l) >> 1);
        if (raw_cmp(dc.ptr_code(m), dc.len_code(m), hi, hi_l) <= 0) l = m + 1;
        else r = m;
    }
    uint32_t c_hi = l;
    int nt = std::max(1, n_threads);
    auto w = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t cd = dc.code_at(i);
            if (cd >= c_lo && cd < c_hi) ++cnt;
        }
        return cnt;
    };
    if (nt == 1 || dc.N < 8192) return w(0, dc.N);
    std::vector<uint64_t> loc(nt, 0); std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * dc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * dc.N) / nt);
        ts.emplace_back([&, t, s, e]() { loc[t] = w(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (auto v : loc) tot += v; return tot;
}

std::vector<uint32_t> dict_parallel_sort(const WholeValueDictCol& col, int n_threads) {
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
                    pairs[i] = (static_cast<uint64_t>(col.code_at(i)) << 32) | static_cast<uint64_t>(i);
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

struct FrontBitpackDictCol {
    static constexpr uint32_t BKT = 16;
    uint32_t N = 0, D = 0, bit_w = 1;
    std::vector<uint32_t> bkt_offs;
    std::vector<uint8_t> fc_arena;
    std::vector<uint64_t> bit_codes;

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

    inline std::string_view bucket_head(uint32_t b) const {
        const uint8_t* p = fc_arena.data() + bkt_offs[b];
        uint32_t len = get_vint(p);
        return std::string_view(reinterpret_cast<const char*>(p), len);
    }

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

FrontBitpackDictCol build_front_bitpack_from_plain(const WholeValueDictCol& plain, double base_bld_ms, double* out_bld_ms = nullptr) {
    auto t0 = Clock::now();
    FrontBitpackDictCol out;
    out.N = plain.N;
    out.D = plain.D;
    uint32_t w = 1;
    while ((1ULL << w) < std::max<uint32_t>(2U, out.D)) ++w;
    out.bit_w = w;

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
    if (out_bld_ms) *out_bld_ms = base_bld_ms + ms_since(t0, Clock::now());
    return out;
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

Corpus make_corpus_from_vec(const std::vector<std::string>& rows) {
    Corpus c;
    c.N = static_cast<uint32_t>(rows.size());
    c.offs.resize(rows.size() + 1, 0);
    size_t tot = 0;
    for (size_t i = 0; i < rows.size(); ++i) { c.offs[i] = tot; tot += rows[i].size(); }
    c.offs[rows.size()] = tot;
    c.data.resize(tot);
    for (size_t i = 0; i < rows.size(); ++i)
        if (!rows[i].empty()) std::memcpy(c.data.data() + c.offs[i], rows[i].data(), rows[i].size());
    return c;
}

int run_self_test() {
    // 1. Verify coprime permutation eliminates periodic stride aliasing (plus negative control on stride-20)
    constexpr uint32_t N_cyc = 100000U, D_cyc = 1000U, S_cap = 5000U;
    std::vector<std::string> uniq_cyc(D_cyc);
    for (uint32_t d = 0; d < D_cyc; ++d) {
        uniq_cyc[d] = "http://example-domain-" + std::to_string(d / 25) + ".ru/catalog/item_" +
                      std::to_string(d) + "/view?session_token=fixed_header_segment_" + std::to_string(d % 37);
    }
    std::vector<std::string> cyc_rows(N_cyc);
    for (uint32_t i = 0; i < N_cyc; ++i) cyc_rows[i] = uniq_cyc[i % D_cyc];

    // Negative control: naive stride (N_cyc / S_cap = 20) aliases period 1000 -> hits only 50/1000 unique strings
    std::unordered_set<uint32_t> naive_hit, coprime_hit;
    for (uint32_t s = 0; s < S_cap; ++s) {
        uint32_t i_naive = static_cast<uint32_t>((static_cast<uint64_t>(s) * N_cyc) / S_cap);
        naive_hit.insert(i_naive % D_cyc);
    }
    if (naive_hit.size() != 50U)
        throw std::runtime_error("Negative-control check failed: expected stride-20 aliasing to hit 50/1000!");

    uint64_t step = coprime_step_for(N_cyc);
    for (uint32_t s = 0; s < S_cap; ++s) {
        uint32_t i_cp = static_cast<uint32_t>((static_cast<uint64_t>(s) * step) % N_cyc);
        coprime_hit.insert(i_cp % D_cyc);
    }
    if (coprime_hit.size() != D_cyc)
        throw std::runtime_error("Coprime sampler failed to cover 1000/1000 periodic distinct strings!");

    Corpus c = make_corpus_from_vec(cyc_rows);
    Raw32Col raw; raw.from_corpus(c);
    double d_bld = 0, fc_bld = 0, lx_bld = 0;
    WholeValueDictCol dcol = build_whole_dict_col(c, 4, &d_bld);
    FrontBitpackDictCol fcbp = build_front_bitpack_from_plain(dcol, d_bld, &fc_bld);
    LexTokCol lx = build_tok65k_col(c, 65535U, 4, 0.0, S_cap, &lx_bld);
    if (lx.raw_comp_ratio < 4.5)
        throw std::runtime_error("Coprime Tok65K failed compression invariant on cyclic D=1000 corpus!");

    const std::string lo_s = "http://example-domain-10.ru/", hi_s = "http://example-domain-25.ru/";
    const auto* lp = reinterpret_cast<const uint8_t*>(lo_s.data());
    const auto* hp = reinterpret_cast<const uint8_t*>(hi_s.data());
    uint32_t ll = static_cast<uint32_t>(lo_s.size()), hl = static_cast<uint32_t>(hi_s.size());

    uint64_t c_raw = raw_range_count(raw, lp, ll, hp, hl, 4);
    uint64_t c_dct = dict_range_count(dcol, lp, ll, hp, hl, 4);
    uint64_t c_fcb = fcbp_range_count(fcbp, lp, ll, hp, hl, 4);
    uint64_t c_lex = lex_parallel_range_count(lx, lp, ll, true, hp, hl, true, 4);
    if (c_raw == 0 || c_raw != c_dct || c_raw != c_fcb || c_raw != c_lex)
        throw std::runtime_error("Self-test range parity mismatch!");

    auto p_raw = parallel_sort_raw32(raw, 4);
    auto p_dct = dict_parallel_sort(dcol, 4);
    auto p_fcb = fcbp_parallel_sort(fcbp, 4);
    auto p_lex = lex_parallel_sort(lx, 4);
    if (p_raw != p_dct || p_raw != p_fcb || p_raw != p_lex)
        throw std::runtime_error("Self-test full sort permutation mismatch!");

    // Negative control 2: corrupting subtree_end must break sort parity on prefix-overlapping tokens
    std::vector<std::string> adv = {"abz", "abac", "aba", "ab", "a", "c"};
    Corpus c_adv = make_corpus_from_vec(adv);
    Raw32Col r_adv; r_adv.from_corpus(c_adv);
    LexTokCol l_adv;
    l_adv.N = c_adv.N;
    l_adv.raw_bytes = c_adv.offs[c_adv.N];
    l_adv.dict.finalize_sorted({"a", "ab", "aba", "c", "z"});
    encode_corpus_into_col(c_adv, l_adv, 1);
    if (lex_parallel_sort(l_adv, 1) != parallel_sort_raw32(r_adv, 1))
        throw std::runtime_error("Adversarial prefix test failed before corruption!");
    l_adv.dict.subtree_end[1] = 1; // falsely claim "ab" does NOT prefix "aba"
    if (lex_parallel_sort(l_adv, 1) == parallel_sort_raw32(r_adv, 1))
        throw std::runtime_error("Negative-control FAIL: corrupted SubEnd[ab]=1 did not flip ab·z vs aba·c!");

    // The two-thread sample hits rows 0, 128, ..., 8192, ... . Its first pivot
    // mmmm0 forces the other 126 samples to repack at token depth four.
    // A stale splitter would compare its suffix "a" to [a,a] but revert to
    // its full spelling "mmmma" against [ab], reversing those two rows.
    std::vector<std::string> rows(16384, "mmmma");
    rows[0] = rows[8192] = "mmmm0";
    rows[1] = "aa";
    rows[2] = "ab";
    Corpus split_input = make_corpus_from_vec(rows);
    LexTokCol split_col;
    split_col.N = split_input.N;
    split_col.raw_bytes = split_input.offs[split_input.N];
    split_col.dict.finalize_sorted({"0", "a", "ab", "b", "m"});
    encode_corpus_into_col(split_input, split_col, 1);
    std::vector<uint32_t> expected(rows.size());
    std::iota(expected.begin(), expected.end(), 0U);
    std::stable_sort(expected.begin(), expected.end(),
                     [&](uint32_t i, uint32_t j) { return rows[i] < rows[j]; });
    if (lex_parallel_sort(split_col, 1) != expected)
        throw std::runtime_error("Single-thread splitter control failed!");
    if (lex_parallel_sort(split_col, 2) != expected)
        throw std::runtime_error("Depth-four sample repacking broke parallel splitter order!");

    return 0;
}

std::string run_unified_dn_sweep(const Corpus& full_url_c, const std::vector<uint8_t>& lo,
                                 const std::vector<uint8_t>& hi, uint32_t target_N, int n_threads) {
    // Extract all genuine unique non-empty URLs from the 5M ClickBench URL column (~1.73M unique)
    std::vector<std::string> uniq;
    uniq.reserve(std::min<uint32_t>(full_url_c.N, 1800000U));
    {
        std::unordered_set<std::string_view> seen;
        seen.reserve(std::min<uint32_t>(full_url_c.N, 1800000U));
        for (uint32_t i = 0; i < full_url_c.N; ++i) {
            uint32_t l = full_url_c.len(i);
            if (l == 0) continue;
            std::string_view sv(reinterpret_cast<const char*>(full_url_c.ptr(i)), l);
            if (seen.insert(sv).second) uniq.emplace_back(sv);
        }
    }
    uint32_t N = std::min<uint32_t>(target_N, static_cast<uint32_t>(uniq.size()));
    if (N < 1000U) throw std::runtime_error("Insufficient unique URLs for unified D/N sweep");

    // Uniformly shuffle unique URLs once so every prefix uniq[0..D) has identical population length statistics
    std::mt19937_64 pool_rng(20270018ULL);
    std::shuffle(uniq.begin(), uniq.end(), pool_rng);

    const std::vector<double> ratios = {0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00};
    std::ostringstream o;
    o << "{\"suite\":\"unified_dn_sweep\",\"N\":" << N
      << ",\"total_unique_pool\":" << uniq.size()
      << ",\"threads\":" << n_threads << ",\"points\":[";

    for (size_t idx = 0; idx < ratios.size(); ++idx) {
        uint32_t D_tgt = std::min<uint32_t>(N, std::max<uint32_t>(2U, static_cast<uint32_t>(std::llround(ratios[idx] * N))));
        std::vector<uint32_t> pick_idx(N);
        std::mt19937_64 fill_rng(1000ULL + idx);
        for (uint32_t i = 0; i < N; ++i)
            pick_idx[i] = (i < D_tgt) ? i : static_cast<uint32_t>(fill_rng() % D_tgt);
        std::shuffle(pick_idx.begin(), pick_idx.end(), fill_rng);

        std::vector<std::string> rows(N);
        for (uint32_t i = 0; i < N; ++i) rows[i] = uniq[pick_idx[i]];
        Corpus c = make_corpus_from_vec(rows);
        std::vector<std::string>().swap(rows);

        Raw32Col raw; raw.from_corpus(c);
        double d_bld = 0.0, fc_bld = 0.0, lx_bld = 0.0;
        WholeValueDictCol dcol = build_whole_dict_col(c, n_threads, &d_bld);
        FrontBitpackDictCol fcbp = build_front_bitpack_from_plain(dcol, d_bld, &fc_bld);
        LexTokCol lx = build_tok65k_col(c, 65535U, n_threads, 0.0, 50000U, &lx_bld);

        if (dcol.D != D_tgt || fcbp.D != D_tgt)
            throw std::runtime_error("Distinct count mismatch in unified D/N sweep!");

        const uint8_t* lp = lo.data(); uint32_t ll = static_cast<uint32_t>(lo.size());
        const uint8_t* hp = hi.data(); uint32_t hl = static_cast<uint32_t>(hi.size());
        uint64_t a_raw = 0, a_dct = 0, a_fcb = 0, a_lex = 0;
        auto r_raw = bench_box([&]() { a_raw = raw_range_count(raw, lp, ll, hp, hl, n_threads); }, 5);
        auto r_dct = bench_box([&]() { a_dct = dict_range_count(dcol, lp, ll, hp, hl, n_threads); }, 5);
        auto r_fcb = bench_box([&]() { a_fcb = fcbp_range_count(fcbp, lp, ll, hp, hl, n_threads); }, 5);
        auto r_lex = bench_box([&]() { a_lex = lex_parallel_range_count(lx, lp, ll, true, hp, hl, true, n_threads); }, 5);
        if (a_raw != a_dct || a_raw != a_fcb || a_raw != a_lex)
            throw std::runtime_error("Range parity failed in unified D/N sweep!");

        std::vector<uint32_t> p_raw, p_dct, p_fcb, p_lex;
        auto s_raw = bench_box([&]() { p_raw = parallel_sort_raw32(raw, n_threads); }, 3);
        auto s_dct = bench_box([&]() { p_dct = dict_parallel_sort(dcol, n_threads); }, 3);
        auto s_fcb = bench_box([&]() { p_fcb = fcbp_parallel_sort(fcbp, n_threads); }, 3);
        auto s_lex = bench_box([&]() { p_lex = lex_parallel_sort(lx, n_threads); }, 3);
        if (p_raw != p_dct || p_raw != p_fcb || p_raw != p_lex)
            throw std::runtime_error("Sort permutation parity failed in unified D/N sweep!");

        double avg_len = static_cast<double>(c.offs[N]) / static_cast<double>(N);
        if (idx > 0) o << ",";
        o << "{\"dn_pct\":" << (ratios[idx] * 100.0)
          << ",\"D\":" << D_tgt
          << ",\"avg_len\":" << avg_len
          << ",\"raw_mb\":" << raw.size_mb()
          << ",\"dict_mb\":" << dcol.active_mb()
          << ",\"dict32_mb\":" << dcol.fixed_u32_mb()
          << ",\"dict_fcbp_mb\":" << fcbp.active_mb()
          << ",\"fcbp_dict_only_mb\":" << fcbp.dict_mb()
          << ",\"fcbp_codes_only_mb\":" << fcbp.codes_mb()
          << ",\"bit_w\":" << fcbp.bit_w
          << ",\"lex_mb\":" << lx.active_mb()
          << ",\"lex_V\":" << lx.dict.V
          << ",\"range_ans\":" << a_raw
          << ",\"bld_dict_ms\":" << d_bld
          << ",\"bld_fcbp_ms\":" << fc_bld
          << ",\"bld_lex_ms\":" << lx_bld
          << ",\"r16_raw_ms\":" << r_raw.med
          << ",\"r16_dict_ms\":" << r_dct.med
          << ",\"r16_fcbp_ms\":" << r_fcb.med
          << ",\"r16_lex_ms\":" << r_lex.med
          << ",\"s16_raw_ms\":" << s_raw.med
          << ",\"s16_dict_ms\":" << s_dct.med
          << ",\"s16_fcbp_ms\":" << s_fcb.med
          << ",\"s16_lex_ms\":" << s_lex.med
          << ",\"parity\":true}";
    }
    o << "],\"parity\":true}";
    return o.str();
}

std::vector<uint8_t> hex_to_bytes(const char* h) {
    std::vector<uint8_t> out;
    if (!h || (h[0] == '-' && h[1] == '\0')) return out;
    size_t n = std::strlen(h);
    for (size_t i = 0; i + 1 < n; i += 2) {
        auto nib = [](char c) -> uint8_t {
            if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
            if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
            if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
            return 0;
        };
        out.push_back(static_cast<uint8_t>((nib(h[i]) << 4) | nib(h[i + 1])));
    }
    return out;
}

} // namespace lex18

extern "C" {

uint64_t lex18_abi_version() { return 20270018ULL; }

int lex18_self_test() {
    try {
        return lex18::run_self_test();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[lex18_self_test FAIL] %s\n", ex.what());
        return 1;
    }
}

char* lex18_run_json(const char* suite_c, uint32_t n_cols, const uint32_t* col_n,
                     const uint64_t* const* col_offs, const uint8_t* const* col_data,
                     const char* lo_hex, const char* hi_hex, uint32_t target_N, int n_threads) {
    std::string res;
    try {
        std::string suite(suite_c ? suite_c : "");
        if (n_cols < 1) throw std::runtime_error("Need >= 1 column");
        lex18::Corpus c0;
        c0.N = col_n[0];
        c0.offs.assign(col_offs[0], col_offs[0] + c0.N + 1ULL);
        uint64_t nb = c0.offs[c0.N];
        c0.data.assign(col_data[0], col_data[0] + nb);
        auto lo = lex18::hex_to_bytes(lo_hex);
        auto hi = lex18::hex_to_bytes(hi_hex);
        if (suite == "unified_dn_sweep") {
            res = lex18::run_unified_dn_sweep(c0, lo, hi, target_N, n_threads);
        } else {
            throw std::runtime_error("Unknown suite: " + suite);
        }
    } catch (const std::exception& ex) {
        res = std::string("{\"error\":\"") + ex.what() + "\"}";
    }
    char* out = static_cast<char*>(std::malloc(res.size() + 1));
    std::memcpy(out, res.data(), res.size() + 1);
    return out;
}

void lex18_free_str(void* p) { std::free(p); }

} // extern "C"

#ifndef LEX_BUILD_SHARED
int main() {
    int rc = lex18_self_test();
    if (rc == 0) std::printf("[lex_token_e018] standalone --self-test PASS (abi=%llu)\n",
                             static_cast<unsigned long long>(lex18_abi_version()));
    return rc;
}
#endif
