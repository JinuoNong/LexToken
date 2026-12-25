// lex_token_e006.cpp — L3+ Elevated Engine:
//   1. Branchless RangeGate (FirstToken3WayLUT) + Zero-Decompression Range COUNT(DISTINCT)
//   2. Skew-Proof 2-Tier Parallel 2-Column Sort
//   3. Faithful HOPE-ALM-16b (SIGMOD'20 Prefix-Free String-Axis) Direct Rival
//   4. CrossDictBridge (D_A != D_B) for Cross-Column Predicates, Cross-Dict SMJ,
//      and Physical FSST-255 (1B + 0xFF escape) x Tok65K Heterogeneous Join
//
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra lex_token_e006.cpp -o lex_token_e006
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -DLEX_BUILD_SHARED -Wall -Wextra lex_token_e006.cpp -o liblextoken_e006.so
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

namespace lex6 {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline uint64_t wyhash64_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_u16_slice(const uint16_t* p, uint32_t n) {
    uint64_t h = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = wyhash64_mix(h ^ w);
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return wyhash64_mix(h);
}

inline uint64_t hash_u8_slice(const uint8_t* p, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = wyhash64_mix(h ^ w);
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return wyhash64_mix(h);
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
        return (offs.size() * 8.0 + data.size()) / (1024.0 * 1024.0);
    }
};

Corpus load_corpus_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open corpus: " + path);
    Corpus c;
    ifs.read(reinterpret_cast<char*>(&c.N), 4);
    std::vector<uint32_t> offs32(static_cast<size_t>(c.N) + 1);
    ifs.read(reinterpret_cast<char*>(offs32.data()), static_cast<std::streamsize>(offs32.size() * 4));
    c.offs.resize(offs32.size());
    for (size_t i = 0; i < offs32.size(); ++i) c.offs[i] = offs32[i];
    uint64_t total = c.offs[c.N];
    c.data.resize(total);
    if (total > 0) ifs.read(reinterpret_cast<char*>(c.data.data()), static_cast<std::streamsize>(total));
    if (!ifs) throw std::runtime_error("Truncated corpus: " + path);
    return c;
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

// Generic parallel sample-sort wrapper for any slice comparator `slice_sort_fn(rids, n)` + `cmp_rids(a, b)`.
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
// 1. LexDict (<= 255B, sorted lexicographically) + BoundSpec + RangeGate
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
    std::vector<uint8_t> lut0;  // 0 = definite reject, 1 = definite accept, 2 = straddle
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

    if (!inc_lo) {
        for (uint32_t t = r_ge_L; t < r_gt_L; ++t) rg.lut0[t] = 2;
    }
    if (inc_hi) {
        for (uint32_t t = r_ge_U; t < r_gt_U; ++t) rg.lut0[t] = 2;
    }
    if (lo_l > 1) {
        uint32_t max_l = std::min<uint32_t>(d.max_len, lo_l - 1);
        const uint16_t* prow = rg.bsL.pref_row(0);
        for (uint32_t L = 1; L <= max_l; ++L) {
            if (prow[L] != 0xFFFF) rg.lut0[prow[L]] = 2;
        }
    }
    if (hi_l > 1) {
        uint32_t max_l = std::min<uint32_t>(d.max_len, hi_l - 1);
        const uint16_t* prow = rg.bsU.pref_row(0);
        for (uint32_t L = 1; L <= max_l; ++L) {
            if (prow[L] != 0xFFFF) rg.lut0[prow[L]] = 2;
        }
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
            if (best_id < 0 || best_l == 0) throw std::runtime_error("Encoder incomplete on byte");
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
    uint32_t samp_n = std::min<uint32_t>(c.N, 50000);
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
    if (base_tok_off[nt] > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("Token stream exceeds 32-bit offset limit; split into smaller Row-Group");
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

LexTokCol build_col_with_guardrail(const Corpus& c, uint32_t max_vocab, int n_threads, bool apply_guardrail,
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

    if (apply_guardrail && col.raw_comp_ratio < 2.0) {
        col.bypassed = true;
        col.raw_fallback = c;
        std::vector<uint32_t>().swap(col.offs);
        std::vector<uint16_t>().swap(col.toks);
        col.dict = LexDict{};
    }
    return col;
}

LexTokCol build_col_from_frozen_vocab(const Corpus& c, const LexDict& dict, int n_threads) {
    LexTokCol col;
    col.N = c.N;
    col.raw_bytes = c.offs[c.N];
    col.dict = dict;
    encode_corpus_into_col(c, col, n_threads);
    double raw_total_bytes = static_cast<double>(c.offs.size() * 4ULL + c.data.size());
    col.raw_comp_ratio = raw_total_bytes / std::max(1.0, col.compressed_mb() * 1024.0 * 1024.0);
    return col;
}

// Core stream comparison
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
    uint64_t tot = 0;
    for (uint64_t v : counts) tot += v;
    return tot;
}

// Direct Compressed-Domain Range + COUNT(DISTINCT) with exact equality guard (0 hash collisions!)
uint64_t parallel_range_count_distinct(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                       const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    constexpr int P = 64;
    int nt = std::max(1, n_threads);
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
                        uint64_t h = hash_u8_slice(col.raw_fallback.ptr(i), col.raw_fallback.len(i));
                        buckets[t][h & (P - 1)].push_back({h, i});
                    }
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
            if (code) {
                uint64_t h = hash_u16_slice(toks + st, en - st);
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
        return la == lb && (la == 0 || std::memcmp(col.toks.data() + sa, col.toks.data() + sb, static_cast<size_t>(la) * 2) == 0);
    };

    std::vector<uint64_t> shard_distinct(P, 0);
    std::atomic<int> next_p{0};
    auto dedup_worker = [&]() {
        std::vector<Hit> keys;
        std::vector<uint8_t> used;
        while (true) {
            int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= P) break;
            size_t tot = 0;
            for (int t = 0; t < nt; ++t) tot += buckets[t][p].size();
            if (tot == 0) continue;
            size_t cap = 16;
            while (cap < tot * 2) cap <<= 1;
            keys.assign(cap, {0ULL, 0U});
            used.assign(cap, 0);
            size_t mask = cap - 1;
            uint64_t uniq = 0;
            for (int t = 0; t < nt; ++t) {
                for (const Hit& item : buckets[t][p]) {
                    size_t idx = (item.h >> 6) & mask;
                    while (true) {
                        if (!used[idx]) {
                            used[idx] = 1;
                            keys[idx] = item;
                            ++uniq;
                            break;
                        }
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
    uint64_t ans = 0;
    for (uint64_t v : shard_distinct) ans += v;
    return ans;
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
    std::vector<uint32_t> heap;
    heap.reserve(K);
    if (col.bypassed) {
        for (uint32_t pos = lo; pos < hi; ++pos) {
            uint32_t row = idx_subset ? idx_subset[pos] : pos;
            if (heap.size() < K) { heap.push_back(row); std::push_heap(heap.begin(), heap.end(), better); }
            else if (better(row, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = row;
                std::push_heap(heap.begin(), heap.end(), better);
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
                                                  uint32_t K, int n_threads, uint64_t* out_matched, std::vector<std::string>* out_vals) {
    int nt = std::max(1, n_threads);
    RangeGate rg;
    if (!fcol.bypassed) rg = compile_range_gate(fcol.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
    if (!fcol.bypassed && rg.always_empty) {
        if (out_matched) *out_matched = 0;
        if (out_vals) out_vals->clear();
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
    if (out_vals) {
        out_vals->clear(); out_vals->reserve(top_rows.size() * 2);
        for (uint32_t rid : top_rows) { out_vals->push_back(ocol.decode_row(rid)); out_vals->push_back(fcol.decode_row(rid)); }
    }
    return top_rows;
}

// ============================================================================
// 2. Shared 4x16b RegisterHead QSort + Skew-Proof 2-Tier Multi-Column Sort
// ============================================================================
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

// Skew-Proof 2-Tier Parallel 2-Col Sort: ORDER BY colA ASC, colB ASC, row_id ASC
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
        uint32_t rs = i - 1;
        uint32_t re = i + 1;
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
// 3. HOPE-ALM-16b (SIGMOD'20 Prefix-Free Complete String-Axis Disjoint Dictionary)
// ============================================================================
struct HopeCol {
    LexDict dict;  // Strictly complete & prefix-free intervals: x < y <==> toks(x) < toks(y)!
    uint32_t N = 0;
    uint32_t internal_nodes_expanded = 0;
    uint32_t multi_byte_intervals = 0;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;

    double compressed_mb() const {
        return (offs.size() * 4.0 + toks.size() * 2.0 + dict.arena.size() + dict.arena_offs.size() * 4.0) /
               (1024.0 * 1024.0);
    }
    std::string decode_row(uint32_t row) const {
        std::string s;
        for (uint32_t k = offs[row]; k < offs[row + 1]; ++k) {
            uint16_t t = toks[k];
            s.append(reinterpret_cast<const char*>(dict.ptr(t)), dict.tok_len[t]);
        }
        return s;
    }
};

inline std::pair<bool, std::string> next_prefix_str(std::string_view p) {
    std::string s(p);
    while (!s.empty() && static_cast<uint8_t>(s.back()) == 0xFF) s.pop_back();
    if (s.empty()) return {false, ""};
    s.back() = static_cast<char>(static_cast<uint8_t>(s.back()) + 1);
    return {true, std::move(s)};
}

HopeCol build_hope_alm16_col(const Corpus& c, int n_threads) {
    uint32_t samp_n = std::min<uint32_t>(c.N, 50000);
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, samp_n));
    std::vector<uint32_t> samp_rows;
    samp_rows.reserve(samp_n);
    for (uint32_t i = 0, cnt = 0; i < c.N && cnt < samp_n; i += stride, ++cnt) samp_rows.push_back(i);

    HopeCol hc;
    hc.N = c.N;
    struct HNode {
        uint64_t freq = 0;
        uint8_t depth = 0;
        int32_t eof_code = -1;
        int32_t leaf_code = -1;
        std::string sym;
        int32_t child[256];
        HNode() { std::fill(std::begin(child), std::end(child), -1); }
    };
    std::vector<HNode> hnodes;
    hnodes.reserve(66000);
    hnodes.emplace_back();  // root 0
    std::vector<std::vector<uint32_t>> hhits(257);
    for (int b = 0; b < 256; ++b) {
        int32_t ch = static_cast<int32_t>(hnodes.size());
        hnodes[0].child[b] = ch;
        hnodes.emplace_back();
        hnodes[ch].depth = 1;
        hnodes[ch].sym.assign(1, static_cast<char>(b));
    }
    for (uint32_t sid = 0; sid < samp_rows.size(); ++sid) {
        uint32_t rid = samp_rows[sid];
        uint32_t l = std::min<uint32_t>(c.len(rid), 512);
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

    uint32_t cur_codes = 256;  // root has no empty-string token; expanded internal nodes add +256 codes (1 eof + 256 children - 1 replaced leaf)
    uint32_t exp_cnt = 1;
    while (cur_codes + 256 <= 65535 && !q.empty()) {
        QItem top = q.top(); q.pop();
        int32_t u = top.u;
        if (hnodes[u].depth >= 16 || hnodes[u].freq < 16) continue;
        uint32_t base_id = static_cast<uint32_t>(hnodes.size());
        hnodes.resize(base_id + 256);
        hhits.resize(base_id + 256);
        for (int b = 0; b < 256; ++b) {
            int32_t ch = static_cast<int32_t>(base_id + b);
            hnodes[u].child[b] = ch;
            hnodes[ch].depth = hnodes[u].depth + 1;
            hnodes[ch].sym = hnodes[u].sym;
            hnodes[ch].sym.push_back(static_cast<char>(b));
        }
        uint8_t nd = hnodes[u].depth;
        for (uint32_t packed : hhits[u]) {
            uint32_t sid = packed >> 10, pos = packed & 1023U;
            uint32_t rid = samp_rows[sid];
            if (pos + nd < c.len(rid)) hhits[base_id + c.ptr(rid)[pos + nd]].push_back(packed);
        }
        std::vector<uint32_t>().swap(hhits[u]);
        for (int b = 0; b < 256; ++b) {
            int32_t ch = static_cast<int32_t>(base_id + b);
            hnodes[ch].freq = hhits[ch].size();
            if (hnodes[ch].freq >= 16) q.push({hnodes[ch].freq * hnodes[ch].depth, ch});
        }
        cur_codes += 256;
        ++exp_cnt;
    }

    // DFS assign strictly monotonic 16-bit codes (eof_code BEFORE 0..255 children!)
    std::vector<std::string> vocab;
    vocab.reserve(cur_codes);
    auto dfs_assign = [&](auto& self, int32_t u) -> void {
        bool has_ch = (hnodes[u].child[0] >= 0);
        if (!has_ch) {
            hnodes[u].leaf_code = static_cast<int32_t>(vocab.size());
            vocab.push_back(hnodes[u].sym);
            return;
        }
        if (u != 0) {
            hnodes[u].eof_code = static_cast<int32_t>(vocab.size());
            vocab.push_back(hnodes[u].sym);
        }
        for (int b = 0; b < 256; ++b) self(self, hnodes[u].child[b]);
    };
    dfs_assign(dfs_assign, 0);

    hc.internal_nodes_expanded = exp_cnt;
    uint32_t mb_cnt = 0;
    for (const auto& s : vocab) if (s.size() > 1) ++mb_cnt;
    hc.multi_byte_intervals = mb_cnt;

    // Populate dict raw arrays WITHOUT re-calling unique/subtree_end assumptions on duplicates (sorted non-decreasing!)
    hc.dict.V = static_cast<uint32_t>(vocab.size());
    hc.dict.toks = std::move(vocab);
    hc.dict.tok_len.resize(hc.dict.V);
    hc.dict.arena_offs.resize(hc.dict.V + 1, 0);
    size_t tot_b = 0;
    for (uint32_t i = 0; i < hc.dict.V; ++i) {
        hc.dict.tok_len[i] = static_cast<uint8_t>(hc.dict.toks[i].size());
        hc.dict.arena_offs[i] = static_cast<uint32_t>(tot_b);
        tot_b += hc.dict.tok_len[i];
        if (hc.dict.tok_len[i] > hc.dict.max_len) hc.dict.max_len = hc.dict.tok_len[i];
    }
    hc.dict.arena_offs[hc.dict.V] = static_cast<uint32_t>(tot_b);
    hc.dict.arena.resize(tot_b);
    for (uint32_t i = 0; i < hc.dict.V; ++i)
        std::memcpy(hc.dict.arena.data() + hc.dict.arena_offs[i], hc.dict.toks[i].data(), hc.dict.tok_len[i]);

    // Encode corpus in parallel walking hnodes trie in O(bytes) time!
    auto encode_hope_str = [&](const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) {
        uint32_t i = 0;
        while (i < len) {
            int32_t u = hnodes[0].child[p[i]];
            ++i;
            while (hnodes[u].leaf_code < 0) {
                if (i == len) { out.push_back(static_cast<uint16_t>(hnodes[u].eof_code)); return; }
                u = hnodes[u].child[p[i]];
                ++i;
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
            uint32_t rn = e - s;
            loffs[t].resize(rn + 1);
            ltoks[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
            for (uint32_t i = 0; i < rn; ++i) {
                loffs[t][i] = static_cast<uint32_t>(ltoks[t].size());
                encode_hope_str(c.ptr(s + i), c.len(s + i), ltoks[t]);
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

inline int hope_cmp_rows(const HopeCol& hc, uint32_t a, uint32_t b, uint32_t start_d = 0, uint32_t* out_lcp = nullptr) {
    uint32_t sa = hc.offs[a], la = hc.offs[a + 1] - sa;
    uint32_t sb = hc.offs[b], lb = hc.offs[b + 1] - sb;
    uint32_t d = start_d, m = std::min(la, lb);
    const uint16_t* pa = hc.toks.data() + sa;
    const uint16_t* pb = hc.toks.data() + sb;
    while (d < m && pa[d] == pb[d]) ++d;
    if (out_lcp) *out_lcp = d;
    if (d == la && d == lb) return 0;
    if (d == la) return -1;
    if (d == lb) return 1;
    return (pa[d] < pb[d]) ? -1 : 1;
}

std::vector<uint16_t> hope_encode_single_bound(const HopeCol& hc, const uint8_t* p, uint32_t plen) {
    // Walk dict using binary search within single-byte prefix groups (bounds check!) or binary search over sorted dict intervals!
    // Actually `HopeCol::dict.toks` has `eof` leaf `P_u` right BEFORE `P_u\x00..P_u\xff`, sorted lexicographically!
    // When encoding suffix `suf` (`plen - off > 0`), find last index `k` in `hc.dict.toks` where `toks[k] <= suf` (`upper_bound - 1`):
    // Check if `suf == toks[k]`: emit `k`, advance `tok_len`! Otherwise walk up? Wait: if `suf` goes into `P_u\x00`, `toks[k]` is `P_u\x00` or its descendant, UNLESS `suf` stopped at `P_u` (`suf == P_u`, matches `suf == toks[k]`!).
    // Wait: test `suf = "hb"`, suppose `"h"` is expanded and `"hb"` is leaf -> `upper_bound("hb") - 1` lands EXACTLY on `"hb"`!
    // Test `suf = "hbzzz"` -> `upper_bound("hbzzz") - 1` lands EXACTLY on `"hb"`!
    // Test `suf = "h"` -> `upper_bound("h") - 1` lands EXACTLY on `eof("h")` (`"h"`)!
    // SO `k = upper_bound(hc.dict.toks, suf) - 1` ALWAYS FINDS THE EXACT HOPE LEAF/EOF TOKEN FOR ANY BOUND CONSTANT IN O(log V)!
    std::vector<uint16_t> out;
    auto sv_lt2 = [](std::string_view a, const std::string& b) { return a < std::string_view(b); };
    uint32_t off = 0;
    while (off < plen) {
        std::string_view suf(reinterpret_cast<const char*>(p + off), plen - off);
        auto it = std::upper_bound(hc.dict.toks.begin(), hc.dict.toks.end(), suf, sv_lt2);
        if (it == hc.dict.toks.begin()) throw std::runtime_error("HOPE bound encode failed");
        uint32_t k = static_cast<uint32_t>((it - hc.dict.toks.begin()) - 1);
        out.push_back(static_cast<uint16_t>(k));
        off += hc.dict.tok_len[k];
    }
    return out;
}

uint64_t hope_parallel_range_count(const HopeCol& hc, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    auto elog = hope_encode_single_bound(hc, lo, lo_l);
    auto ehig = hope_encode_single_bound(hc, hi, hi_l);
    auto cmp_vec = [](const uint16_t* a, uint32_t la, const uint16_t* b, uint32_t lb) -> int {
        uint32_t m = la < lb ? la : lb;
        for (uint32_t i = 0; i < m; ++i) if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
        return (la < lb) ? -1 : (la > lb ? 1 : 0);
    };
    int nt = std::max(1, n_threads);
    auto eval_slice = [&](uint32_t s, uint32_t e) {
        uint64_t cnt = 0;
        const uint16_t* lp = elog.data(); uint32_t ll = static_cast<uint32_t>(elog.size());
        const uint16_t* hp = ehig.data(); uint32_t hl = static_cast<uint32_t>(ehig.size());
        uint32_t st = hc.offs[s];
        for (uint32_t i = s; i < e; ++i) {
            uint32_t en = hc.offs[i + 1];
            int lc = cmp_vec(hc.toks.data() + st, en - st, lp, ll);
            if (inc_lo ? (lc >= 0) : (lc > 0)) {
                int uc = cmp_vec(hc.toks.data() + st, en - st, hp, hl);
                if (inc_hi ? (uc <= 0) : (uc < 0)) ++cnt;
            }
            st = en;
        }
        return cnt;
    };
    if (nt == 1 || hc.N < 8192) return eval_slice(0, hc.N);
    std::vector<uint64_t> counts(nt, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hc.N) / nt);
        ts.emplace_back([&, t, s, e]() { counts[t] = eval_slice(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : counts) tot += v;
    return tot;
}

std::vector<uint32_t> hope_topk_slice(const HopeCol& hc, const uint32_t* sub, uint32_t lo, uint32_t hi, uint32_t K) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = hope_cmp_rows(hc, a, b);
        if (r != 0) return r > 0;
        return a < b;
    };
    std::vector<uint32_t> heap; heap.reserve(K);
    uint32_t thr_id = 0, thr_off = 0, thr_len = 0;
    uint16_t thr_t0 = 0;
    auto refresh = [&]() {
        thr_id = heap.front(); thr_off = hc.offs[thr_id]; thr_len = hc.offs[thr_id + 1] - thr_off;
        thr_t0 = thr_len > 0 ? hc.toks[thr_off] : 0;
    };
    for (uint32_t pos = lo; pos < hi; ++pos) {
        uint32_t row = sub ? sub[pos] : pos;
        if (heap.size() < K) { heap.push_back(row); std::push_heap(heap.begin(), heap.end(), better); if (heap.size() == K) refresh(); continue; }
        uint32_t st = hc.offs[row], en = hc.offs[row + 1], rlen = en - st;
        if (thr_len > 0 && rlen > 0) {
            uint16_t t0 = hc.toks[st];
            if (t0 < thr_t0) continue;
            if (t0 > thr_t0) goto take_h;
        }
        {
            int r = hope_cmp_rows(hc, row, thr_id);
            if (!(r > 0 || (r == 0 && row < thr_id))) continue;
        }
    take_h:
        std::pop_heap(heap.begin(), heap.end(), better); heap.back() = row; std::push_heap(heap.begin(), heap.end(), better); refresh();
    }
    std::sort(heap.begin(), heap.end(), better);
    return heap;
}

std::vector<uint32_t> hope_parallel_topk(const HopeCol& hc, uint32_t K, int n_threads) {
    int nt = std::max(1, n_threads);
    if (nt == 1 || hc.N < 8192) return hope_topk_slice(hc, nullptr, 0, hc.N, K);
    std::vector<std::vector<uint32_t>> locals(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * hc.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * hc.N) / nt);
        ts.emplace_back([&, t, s, e]() { locals[t] = hope_topk_slice(hc, nullptr, s, e, K); });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cand; cand.reserve(nt * K);
    for (const auto& v : locals) cand.insert(cand.end(), v.begin(), v.end());
    return hope_topk_slice(hc, cand.data(), 0, static_cast<uint32_t>(cand.size()), K);
}

void hope_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi, uint32_t known_d, uint32_t head_base, const HopeCol& hc) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i]; uint32_t j = i;
                while (j > lo) {
                    int cmp = hope_cmp_rows(hc, cur.row_id, arr[j - 1].row_id, known_d, nullptr);
                    if (cmp > 0 || (cmp == 0 && cur.row_id > arr[j - 1].row_id)) break;
                    arr[j] = arr[j - 1]; --j;
                }
                arr[j] = cur;
            }
            return;
        }
        if (known_d >= head_base + 4 && (hi - lo) >= 48) {
            for (uint32_t i = lo; i < hi; ++i) arr[i].head = pack_head(hc.toks.data(), arr[i].off, arr[i].len, known_d);
            head_base = known_d;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto less_e = [&](const TokSortEntry& x, const TokSortEntry& y) {
            int c = hope_cmp_rows(hc, x.row_id, y.row_id, known_d, nullptr);
            return c != 0 ? (c < 0) : (x.row_id < y.row_id);
        };
        if (less_e(arr[mid], arr[lo])) std::swap(arr[mid], arr[lo]);
        if (less_e(arr[hi - 1], arr[lo])) std::swap(arr[hi - 1], arr[lo]);
        if (less_e(arr[hi - 1], arr[mid])) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);
        TokSortEntry piv = arr[lo]; uint16_t piv_h[4]; std::memcpy(piv_h, &piv.head, 8);
        uint32_t local_d = known_d - head_base;
        uint32_t lt = lo, gt = hi, i = lo + 1, min_lt = UINT32_MAX, min_gt = UINT32_MAX;
        while (i < gt) {
            uint32_t m_tok = known_d; int cmp = 0;
            if (local_d < 4) {
                uint16_t ah[4]; std::memcpy(ah, &arr[i].head, 8); uint32_t k = local_d;
                while (k < 4 && ah[k] == piv_h[k] && ah[k] != 0xFFFF) ++k;
                if (k < 4) {
                    uint16_t ta = ah[k], tb = piv_h[k]; m_tok = head_base + k;
                    if (ta == 0xFFFF && tb == 0xFFFF) cmp = 0;
                    else if (ta == 0xFFFF) cmp = -1; else if (tb == 0xFFFF) cmp = 1;
                    else cmp = (ta < tb) ? -1 : 1;  // NO subtree_end needed in HOPE!
                } else cmp = hope_cmp_rows(hc, arr[i].row_id, piv.row_id, head_base + 4, &m_tok);
            } else cmp = hope_cmp_rows(hc, arr[i].row_id, piv.row_id, known_d, &m_tok);
            if (cmp < 0) { if (m_tok < min_lt) min_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (m_tok < min_gt) min_gt = m_tok; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        if (gt - lt > 1) std::sort(arr + lt, arr + gt, [](const TokSortEntry& a, const TokSortEntry& b) { return a.row_id < b.row_id; });
        uint32_t ndl = (min_lt == UINT32_MAX) ? known_d : min_lt, ndg = (min_gt == UINT32_MAX) ? known_d : min_gt;
        if (lt - lo < hi - gt) { if (lt - lo > 1) hope_qsort_rec(arr, lo, lt, ndl, head_base, hc); lo = gt; known_d = ndg; }
        else { if (hi - gt > 1) hope_qsort_rec(arr, gt, hi, ndg, head_base, hc); hi = lt; known_d = ndl; }
    }
}

std::vector<uint32_t> hope_sort_slice(const HopeCol& hc, const uint32_t* rids, uint32_t n) {
    std::vector<TokSortEntry> arr(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i; uint32_t st = hc.offs[rid], rlen = hc.offs[rid + 1] - st;
        arr[i] = {pack_head(hc.toks.data(), st, rlen, 0), st, rid, rlen};
    }
    if (n > 1) hope_qsort_rec(arr.data(), 0, n, 0, 0, hc);
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = arr[i].row_id;
    return perm;
}

std::vector<uint32_t> hope_parallel_sort(const HopeCol& hc, int n_threads) {
    return parallel_sample_sort_rids(
        nullptr, hc.N, n_threads,
        [&](const uint32_t* sub, uint32_t sn) { return hope_sort_slice(hc, sub, sn); },
        [&](uint32_t a, uint32_t b) { return hope_cmp_rows(hc, a, b); });
}

// ============================================================================
// 4. CrossDictBridge (D_A != D_B), Cross-Column Predicates, Cross-Dict SMJ,
//    and Physical FSST-255 (1B + 0xFF) x Tok65K Heterogeneous Join
// ============================================================================
struct CrossDictBridge {
    std::vector<uint16_t> exact_in_B;     // size V_A, 0xFFFF if absent
    std::vector<uint32_t> lb_in_B;        // size V_A
    std::vector<uint32_t> gt_pref_in_B;   // size V_A
    std::vector<uint32_t> lb_in_A;        // size V_B
    std::vector<uint32_t> gt_pref_in_A;   // size V_B
};

CrossDictBridge build_cross_dict_bridge(const LexDict& A, const LexDict& B) {
    CrossDictBridge br;
    br.exact_in_B.assign(A.V, static_cast<uint16_t>(0xFFFF));
    br.lb_in_B.resize(A.V);
    br.gt_pref_in_B.resize(A.V);
    br.lb_in_A.resize(B.V);
    br.gt_pref_in_A.resize(B.V);

    // O(V_A + V_B) linear sweep to populate lb_in_B, exact_in_B, lb_in_A!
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
                return (tb >= br.lb_in_B[ta]) ? -1 : 1;  // Negative control: breaks on overlapping prefixes!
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

// Mode 0: colA != "" AND colA == colB ; Mode 1: colA != "" AND colA < colB
uint64_t parallel_crosscol_count(const LexTokCol& colA, const LexTokCol& colB, int mode, int n_threads, double* out_bridge_ms = nullptr) {
    auto tb0 = Clock::now();
    CrossDictBridge br;
    if (!colA.bypassed && !colB.bypassed) br = build_cross_dict_bridge(colA.dict, colB.dict);
    double bms = ms_since(tb0, Clock::now());
    if (out_bridge_ms) *out_bridge_ms = bms;

    uint32_t N = std::min(colA.N, colB.N);
    int nt = std::max(1, n_threads);
    auto eval_slice = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        if (colA.bypassed || colB.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                std::string sa = colA.decode_row(i);
                if (sa.empty()) continue;
                std::string sb = colB.decode_row(i);
                if (sb.empty()) continue;
                int cmp = raw_cmp(reinterpret_cast<const uint8_t*>(sa.data()), static_cast<uint32_t>(sa.size()),
                                  reinterpret_cast<const uint8_t*>(sb.data()), static_cast<uint32_t>(sb.size()));
                if ((mode == 0 && cmp == 0) || (mode == 1 && cmp < 0)) ++c;
            }
            return c;
        }
        for (uint32_t i = s; i < e; ++i) {
            uint32_t la = colA.offs[i + 1] - colA.offs[i];
            if (la == 0) continue;
            uint32_t lb = colB.offs[i + 1] - colB.offs[i];
            if (lb == 0) continue;  // Since non-empty A cannot equal or be < empty B!
            int cmp = cross_dict_cmp_streams(colA.dict, colB.dict, br,
                                             colA.toks.data() + colA.offs[i], la,
                                             colB.toks.data() + colB.offs[i], lb);
            if ((mode == 0 && cmp == 0) || (mode == 1 && cmp < 0)) ++c;
        }
        return c;
    };
    if (nt == 1 || N < 8192) return eval_slice(0, N);
    std::vector<uint64_t> cnts(nt, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * N) / nt);
        ts.emplace_back([&, t, s, e]() { cnts[t] = eval_slice(s, e); });
    }
    for (auto& th : ts) th.join();
    uint64_t tot = 0; for (uint64_t v : cnts) tot += v;
    return tot;
}

std::vector<uint32_t> filter_nonempty_rids(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                          const uint8_t* hi, uint32_t hi_l, bool inc_hi, int n_threads) {
    bool has_range = (lo != nullptr && hi != nullptr);
    RangeGate rg;
    if (has_range && !col.bypassed) {
        rg = compile_range_gate(col.dict, lo, lo_l, inc_lo, hi, hi_l, inc_hi);
        if (rg.always_empty) return {};
    }
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint32_t>> locals(nt);
    auto worker = [&](int t, uint32_t s, uint32_t e) {
        locals[t].reserve((e - s) / 8 + 32);
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                uint32_t len = col.raw_fallback.len(i);
                if (len == 0) continue;
                if (!has_range) { locals[t].push_back(i); continue; }
                int lc = raw_cmp(col.raw_fallback.ptr(i), len, lo, lo_l);
                if (inc_lo ? (lc >= 0) : (lc > 0)) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), len, hi, hi_l);
                    if (inc_hi ? (uc <= 0) : (uc < 0)) locals[t].push_back(i);
                }
            }
            return;
        }
        for (uint32_t i = s; i < e; ++i) {
            uint32_t st = col.offs[i], en = col.offs[i + 1];
            if (st == en) continue;
            if (!has_range || rg.lut0[col.toks[st]] == 1 ||
                (rg.lut0[col.toks[st]] == 2 && straddle_pass(col, st, en, rg))) {
                locals[t].push_back(i);
            }
        }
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
    size_t tot = 0; for (auto& v : locals) tot += v.size();
    std::vector<uint32_t> out; out.reserve(tot);
    for (auto& v : locals) out.insert(out.end(), v.begin(), v.end());
    return out;
}

struct SmjResult {
    uint64_t pairs = 0;
    uint64_t id_sum = 0;  // sum(fact_row_id + dim_row_id) over all joined pairs!
    double bridge_ms = 0;
    double filter_sort_a_ms = 0;
    double filter_sort_b_ms = 0;
    double merge_ms = 0;
};

template <typename ColA, typename ColB, typename CmpABFn, typename EqAFn, typename EqBFn>
std::pair<uint64_t, uint64_t> parallel_sorted_merge_generic(
    const ColA&, const uint32_t* pA, uint32_t nA,
    const ColB&, const uint32_t* pB, uint32_t nB,
    CmpABFn&& cmp_ab, EqAFn&& eq_a, EqBFn&& eq_b, int n_threads) {
    if (nA == 0 || nB == 0) return {0, 0};
    int nt = std::max(1, n_threads);
    if (nA < 4096) nt = 1;
    std::vector<uint32_t> cuts(nt + 1, 0);
    cuts[nt] = nA;
    for (int t = 1; t < nt; ++t) {
        uint32_t p = static_cast<uint32_t>((static_cast<uint64_t>(t) * nA) / nt);
        while (p < nA && p > 0 && eq_a(pA[p - 1], pA[p])) ++p;
        cuts[t] = p;
    }
    std::vector<uint64_t> lpairs(nt, 0), lsums(nt, 0);
    auto merge_chunk = [&](int t) {
        uint32_t as = cuts[t], ae = cuts[t + 1];
        if (as >= ae) return;
        // Binary search first b in [0..nB) where cmp_ab(pA[as], pB[b]) <= 0 (i.e. B >= A[as])
        uint32_t lo = 0, hi = nB, r0 = pA[as];
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (cmp_ab(r0, pB[mid]) > 0) lo = mid + 1;
            else hi = mid;
        }
        uint32_t ia = as, ib = lo;
        uint64_t pairs = 0, id_sum = 0;
        while (ia < ae && ib < nB) {
            uint32_t ra = pA[ia], rb = pB[ib];
            int c = cmp_ab(ra, rb);
            if (c < 0) {
                ++ia;
                while (ia < ae && eq_a(ra, pA[ia])) ++ia;
            } else if (c > 0) {
                ++ib;
                while (ib < nB && eq_b(rb, pB[ib])) ++ib;
            } else {
                uint32_t ja = ia + 1;
                uint64_t sumA = ra;
                while (ja < ae && eq_a(ra, pA[ja])) { sumA += pA[ja]; ++ja; }
                uint32_t jb = ib + 1;
                uint64_t sumB = rb;
                while (jb < nB && eq_b(rb, pB[jb])) { sumB += pB[jb]; ++jb; }
                uint64_t cntA = ja - ia, cntB = jb - ib;
                pairs += cntA * cntB;
                id_sum += cntB * sumA + cntA * sumB;
                ia = ja; ib = jb;
            }
        }
        lpairs[t] = pairs;
        lsums[t] = id_sum;
    };
    if (nt == 1) merge_chunk(0);
    else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) ts.emplace_back(merge_chunk, t);
        for (auto& th : ts) th.join();
    }
    uint64_t tp = 0, ts_sum = 0;
    for (int t = 0; t < nt; ++t) { tp += lpairs[t]; ts_sum += lsums[t]; }
    return {tp, ts_sum};
}

SmjResult parallel_crossdict_smj(const LexTokCol& colA, const LexTokCol& colB,
                                 const uint8_t* lo, uint32_t lo_l, bool inc_lo,
                                 const uint8_t* hi, uint32_t hi_l, bool inc_hi,
                                 int n_threads,
                                 std::vector<uint32_t>* out_permA = nullptr,
                                 std::vector<uint32_t>* out_permB = nullptr,
                                 const CrossDictBridge* prebuilt_br = nullptr) {
    SmjResult res;
    CrossDictBridge local_br;
    auto t0 = Clock::now();
    const CrossDictBridge& br = prebuilt_br ? *prebuilt_br : (local_br = build_cross_dict_bridge(colA.dict, colB.dict));
    auto t1 = Clock::now();
    res.bridge_ms = ms_since(t0, t1);

    std::vector<uint32_t> local_pA, local_pB;
    auto t2 = Clock::now();
    if (!prebuilt_br) {
        auto rA = filter_nonempty_rids(colA, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads);
        local_pA = parallel_sort_subset(colA, rA.data(), static_cast<uint32_t>(rA.size()), n_threads);
    }
    auto t3 = Clock::now();
    if (!prebuilt_br) {
        auto rB = filter_nonempty_rids(colB, lo, lo_l, inc_lo, hi, hi_l, inc_hi, n_threads);
        local_pB = parallel_sort_subset(colB, rB.data(), static_cast<uint32_t>(rB.size()), n_threads);
    }
    auto t4 = Clock::now();
    res.filter_sort_a_ms = ms_since(t2, t3);
    res.filter_sort_b_ms = ms_since(t3, t4);

    const std::vector<uint32_t>& pA = (prebuilt_br && out_permA) ? *out_permA : local_pA;
    const std::vector<uint32_t>& pB = (prebuilt_br && out_permB) ? *out_permB : local_pB;

    auto t5 = Clock::now();
    auto [pairs, id_sum] = parallel_sorted_merge_generic(
        colA, pA.data(), static_cast<uint32_t>(pA.size()),
        colB, pB.data(), static_cast<uint32_t>(pB.size()),
        [&](uint32_t ra, uint32_t rb) {
            return cross_dict_cmp_streams(colA.dict, colB.dict, br,
                                          colA.toks.data() + colA.offs[ra], colA.offs[ra + 1] - colA.offs[ra],
                                          colB.toks.data() + colB.offs[rb], colB.offs[rb + 1] - colB.offs[rb]);
        },
        [&](uint32_t a1, uint32_t a2) { return cmp_any_rows(colA, a1, a2) == 0; },
        [&](uint32_t b1, uint32_t b2) { return cmp_any_rows(colB, b1, b2) == 0; },
        n_threads);
    auto t6 = Clock::now();
    res.merge_ms = ms_since(t5, t6);
    res.pairs = pairs;
    res.id_sum = id_sum;

    if (!prebuilt_br && out_permA) *out_permA = std::move(local_pA);
    if (!prebuilt_br && out_permB) *out_permB = std::move(local_pB);
    return res;
}

// ============================================================================
// Physical FSST-255 (1B + 0xFF Escape Stream) & Heterogeneous FSST x Tok65K Join
// ============================================================================
struct FsstPhysCol {
    LexDict dict;                  // Up to 511 sorted lexicographical entries (symbols + escaped bytes)
    uint16_t sym_to_lex[255]{};    // Physical 1B code c in 0..254 -> sorted dict ID
    uint16_t esc_to_lex[256]{};    // Escaped 0xFF, raw_b -> sorted dict ID
    uint32_t N = 0;
    std::vector<uint32_t> offs;    // Byte offsets in compressed stream `buf`
    std::vector<uint8_t> buf;      // Genuine FSST 1B codes (0..254) & (0xFF, b) escapes!

    double mb() const {
        return (offs.size() * 4.0 + buf.size() + dict.arena.size() + dict.arena_offs.size() * 4.0) / (1024.0 * 1024.0);
    }
    std::string decode_row(uint32_t row) const {
        std::string s;
        uint32_t pos = offs[row], en = offs[row + 1];
        while (pos < en) {
            uint8_t c = buf[pos++];
            if (LIKELY(c != 0xFF)) {
                uint16_t tid = sym_to_lex[c];
                s.append(reinterpret_cast<const char*>(dict.ptr(tid)), dict.tok_len[tid]);
            } else {
                s.push_back(static_cast<char>(buf[pos++]));
            }
        }
        return s;
    }
};

FsstPhysCol build_fsst_phys_col(const Corpus& c, int n_threads) {
    // Train up to 255 best gain symbols (len 1..8) from sample via iterative pair merging
    auto vocab_init = train_tok_vocab(c, 512);  // returns 256 raw + ~256 frequent merged substrings!
    std::unordered_map<std::string, uint64_t> freq_map;
    uint32_t samp_n = std::min<uint32_t>(c.N, 40000);
    uint32_t stride = std::max<uint32_t>(1, c.N / std::max<uint32_t>(1, samp_n));
    // Pick top 255 multi-byte or high-freq single-byte strings by greedy gain using a temporary dict
    std::sort(vocab_init.begin(), vocab_init.end());
    vocab_init.erase(std::unique(vocab_init.begin(), vocab_init.end()), vocab_init.end());
    LexDict tmp_d; tmp_d.finalize_sorted(vocab_init);
    TokEncoderTrie tmp_trie; tmp_trie.build(tmp_d);
    std::vector<uint64_t> sym_gain(tmp_d.V, 0);
    std::vector<uint16_t> enc_tmp;
    for (uint32_t i = 0; i < c.N; i += stride) {
        enc_tmp.clear();
        tmp_trie.encode(c.ptr(i), c.len(i), enc_tmp);
        for (uint16_t tid : enc_tmp) sym_gain[tid] += tmp_d.tok_len[tid];
    }
    std::vector<uint32_t> ord(tmp_d.V);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return sym_gain[a] > sym_gain[b]; });

    std::vector<std::string> phys_syms;
    phys_syms.reserve(255);
    for (uint32_t i = 0; i < ord.size() && phys_syms.size() < 255; ++i) {
        if (tmp_d.tok_len[ord[i]] <= 8 || i < 255) {
            phys_syms.push_back(tmp_d.toks[ord[i]].substr(0, std::min<size_t>(8, tmp_d.toks[ord[i]].size())));
        }
    }
    std::sort(phys_syms.begin(), phys_syms.end());
    phys_syms.erase(std::unique(phys_syms.begin(), phys_syms.end()), phys_syms.end());
    uint32_t n_phys = std::min<uint32_t>(255, static_cast<uint32_t>(phys_syms.size()));
    phys_syms.resize(n_phys);

    std::vector<std::string> all_dict = phys_syms;
    for (int b = 0; b < 256; ++b) all_dict.emplace_back(1, static_cast<char>(b));
    std::sort(all_dict.begin(), all_dict.end());
    all_dict.erase(std::unique(all_dict.begin(), all_dict.end()), all_dict.end());

    FsstPhysCol fc;
    fc.N = c.N;
    fc.dict.finalize_sorted(std::move(all_dict));
    std::fill(std::begin(fc.sym_to_lex), std::end(fc.sym_to_lex), static_cast<uint16_t>(0xFFFF));

    // Build Longest-Match Trie OVER ONLY phys_syms (`0..n_phys-1`); non-matching byte emits (0xFF, raw_b)!
    std::unordered_map<std::string, uint8_t> sym_to_phys;
    for (uint32_t i = 0; i < n_phys; ++i) {
        auto it = std::lower_bound(fc.dict.toks.begin(), fc.dict.toks.end(), phys_syms[i]);
        uint16_t lid = static_cast<uint16_t>(it - fc.dict.toks.begin());
        fc.sym_to_lex[i] = lid;
        sym_to_phys[phys_syms[i]] = static_cast<uint8_t>(i);
    }
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        auto it = std::lower_bound(fc.dict.toks.begin(), fc.dict.toks.end(), s);
        fc.esc_to_lex[b] = static_cast<uint16_t>(it - fc.dict.toks.begin());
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
    std::vector<std::vector<uint8_t>> lbufs(nt);
    std::vector<std::vector<uint32_t>> loffs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint32_t rn = e - s;
            loffs[t].resize(rn + 1);
            lbufs[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
            for (uint32_t r = 0; r < rn; ++r) {
                loffs[t][r] = static_cast<uint32_t>(lbufs[t].size());
                const uint8_t* p = c.ptr(s + r);
                uint32_t len = c.len(s + r), i = 0;
                while (i < len) {
                    int32_t cur = 0, best_p = -1;
                    uint32_t best_l = 0, j = i;
                    while (j < len) {
                        int32_t nxt = ptrie[cur].ch[p[j]];
                        if (nxt < 0) break;
                        cur = nxt; ++j;
                        if (ptrie[cur].phys >= 0) { best_p = ptrie[cur].phys; best_l = j - i; }
                    }
                    if (best_p >= 0) { lbufs[t].push_back(static_cast<uint8_t>(best_p)); i += best_l; }
                    else { lbufs[t].push_back(0xFF); lbufs[t].push_back(p[i++]); }
                }
            }
            loffs[t][rn] = static_cast<uint32_t>(lbufs[t].size());
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> boff(nt + 1, 0);
    for (int t = 0; t < nt; ++t) boff[t + 1] = boff[t] + lbufs[t].size();
    fc.buf.resize(boff[nt]);
    ts.clear();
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

inline uint16_t next_fsst_lex_id(const FsstPhysCol& fc, uint32_t& pos) {
    uint8_t c = fc.buf[pos++];
    return LIKELY(c != 0xFF) ? fc.sym_to_lex[c] : fc.esc_to_lex[fc.buf[pos++]];
}

int fsst_cmp_rows(const FsstPhysCol& fc, uint32_t a, uint32_t b) {
    uint32_t pa = fc.offs[a], ea = fc.offs[a + 1];
    uint32_t pb = fc.offs[b], eb = fc.offs[b + 1];
    uint32_t oa = 0, ob = 0;
    uint16_t ta = 0, tb = 0;
    while (true) {
        if (oa == 0 && ob == 0) {
            while (pa < ea && pb < eb) {
                uint32_t p_pa = pa, p_pb = pb;
                uint16_t x = next_fsst_lex_id(fc, pa), y = next_fsst_lex_id(fc, pb);
                if (x != y) {
                    if (x < y) { if (y > fc.dict.subtree_end[x]) return -1; ta = x; tb = y; oa = 0; ob = fc.dict.tok_len[x]; pb = p_pb; goto unaligned_loop; }
                    else { if (x > fc.dict.subtree_end[y]) return 1; ta = x; tb = y; oa = fc.dict.tok_len[y]; ob = 0; pa = p_pa; goto unaligned_loop; }
                }
                (void)p_pa; (void)p_pb;
            }
            if (pa == ea && pb == eb) return 0;
            return (pa == ea) ? -1 : 1;
        }
    unaligned_loop:
        if (oa == 0) { if (pa == ea) return -1; ta = next_fsst_lex_id(fc, pa); }
        if (ob == 0) { if (pb == eb) return 1; tb = next_fsst_lex_id(fc, pb); }
        while (true) {
            uint32_t rla = fc.dict.tok_len[ta] - oa, rlb = fc.dict.tok_len[tb] - ob;
            uint32_t m = rla < rlb ? rla : rlb;
            int r = std::memcmp(fc.dict.ptr(ta) + oa, fc.dict.ptr(tb) + ob, m);
            if (r != 0) return r < 0 ? -1 : 1;
            oa += m; ob += m;
            if (oa == fc.dict.tok_len[ta]) oa = 0;
            if (ob == fc.dict.tok_len[tb]) ob = 0;
            if (oa == 0 && ob == 0) break;
            if (oa == 0) { if (pa == ea) return -1; ta = next_fsst_lex_id(fc, pa); }
            if (ob == 0) { if (pb == eb) return 1; tb = next_fsst_lex_id(fc, pb); }
        }
    }
}

int cross_fsst_tok_cmp(const FsstPhysCol& fc, const LexTokCol& tc, const CrossDictBridge& br, uint32_t ra, uint32_t rb) {
    uint32_t pa = fc.offs[ra], ea = fc.offs[ra + 1];
    uint32_t ib = tc.offs[rb], eb = tc.offs[rb + 1];
    uint32_t oa = 0, ob = 0;
    uint16_t ta = 0, tb = 0;
    while (true) {
        if (oa == 0 && ob == 0) {
            if (pa == ea && ib == eb) return 0;
            if (pa == ea) return -1;
            if (ib == eb) return 1;
            ta = next_fsst_lex_id(fc, pa);
            tb = tc.toks[ib];
            if (br.exact_in_B[ta] == tb) { ++ib; continue; }
            if (tb >= br.lb_in_B[ta]) {
                if (tb >= br.gt_pref_in_B[ta]) return -1;
                ob = fc.dict.tok_len[ta];
                if (pa == ea) return -1;
                ta = next_fsst_lex_id(fc, pa);
            } else {
                if (ta >= br.gt_pref_in_A[tb]) return 1;
                oa = tc.dict.tok_len[tb];
                ++ib;
                if (ib == eb) return 1;
                tb = tc.toks[ib];
            }
        }
        uint32_t rla = fc.dict.tok_len[ta] - oa, rlb = tc.dict.tok_len[tb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(fc.dict.ptr(ta) + oa, tc.dict.ptr(tb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == fc.dict.tok_len[ta]) oa = 0;
        if (ob == tc.dict.tok_len[tb]) { ++ib; ob = 0; }
        if (oa == 0 && ob == 0) continue;
        if (oa == 0) { if (pa == ea) return -1; ta = next_fsst_lex_id(fc, pa); }
        if (ob == 0) { if (ib == eb) return 1; tb = tc.toks[ib]; }
    }
}

std::vector<uint32_t> parallel_fsst_sort(const FsstPhysCol& fc, const uint32_t* rids, uint32_t n, int n_threads) {
    return parallel_sample_sort_rids(
        rids, n, n_threads,
        [&](const uint32_t* sub, uint32_t sn) {
            std::vector<uint32_t> out(sn);
            for (uint32_t i = 0; i < sn; ++i) out[i] = sub ? sub[i] : i;
            std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
                int c = fsst_cmp_rows(fc, a, b);
                return c != 0 ? (c < 0) : (a < b);
            });
            return out;
        },
        [&](uint32_t a, uint32_t b) { return fsst_cmp_rows(fc, a, b); });
}

SmjResult parallel_fsst_tok_smj(const FsstPhysCol& fc, const LexTokCol& tc, int n_threads) {
    SmjResult res;
    auto t0 = Clock::now();
    CrossDictBridge br = build_cross_dict_bridge(fc.dict, tc.dict);
    auto t1 = Clock::now();
    res.bridge_ms = ms_since(t0, t1);

    std::vector<uint32_t> rA, rB;
    rA.reserve(fc.N); for (uint32_t i = 0; i < fc.N; ++i) if (fc.offs[i] < fc.offs[i + 1]) rA.push_back(i);
    rB.reserve(tc.N); for (uint32_t i = 0; i < tc.N; ++i) if (tc.offs[i] < tc.offs[i + 1]) rB.push_back(i);

    auto t2 = Clock::now();
    auto pA = parallel_fsst_sort(fc, rA.data(), static_cast<uint32_t>(rA.size()), n_threads);
    auto t3 = Clock::now();
    auto pB = parallel_sort_subset(tc, rB.data(), static_cast<uint32_t>(rB.size()), n_threads);
    auto t4 = Clock::now();
    res.filter_sort_a_ms = ms_since(t2, t3);
    res.filter_sort_b_ms = ms_since(t3, t4);

    auto [pairs, id_sum] = parallel_sorted_merge_generic(
        fc, pA.data(), static_cast<uint32_t>(pA.size()),
        tc, pB.data(), static_cast<uint32_t>(pB.size()),
        [&](uint32_t ra, uint32_t rb) { return cross_fsst_tok_cmp(fc, tc, br, ra, rb); },
        [&](uint32_t a1, uint32_t a2) { return fsst_cmp_rows(fc, a1, a2) == 0; },
        [&](uint32_t b1, uint32_t b2) { return cmp_any_rows(tc, b1, b2) == 0; },
        n_threads);
    auto t5 = Clock::now();
    res.merge_ms = ms_since(t4, t5);
    res.pairs = pairs;
    res.id_sum = id_sum;
    return res;
}

// ============================================================================
// 5. Rigorous --self-test Parity & Negative-Control Gate
// ============================================================================
void run_self_test() {
    std::cout << "[SELF-TEST] Running e006 RangeGate + COUNT(DISTINCT) + 2Col Skew + HOPE-ALM-16b + CrossDictBridge + FSSTxTok...\n";
    std::mt19937 rng(202706);

    // A. Non-canonical streams + RangeGate 300 random ranges (including "", 0x00, 0xFF, L==U)
    Corpus rawA, rawB;
    const uint32_t NA = 3000, NB = 1800;
    rawA.N = NA; rawA.offs.resize(NA + 1, 0);
    rawB.N = NB; rawB.offs.resize(NB + 1, 0);
    std::vector<std::string> base_strs;
    for (int i = 0; i < 400; ++i) {
        std::string s;
        int k = i % 5;
        if (k == 0) s = "http://yandex.ru/p/" + std::to_string(i / 5);
        else if (k == 1) s = "https://mail.ru/x/" + std::to_string((i * 7) % 120);
        else if (k == 2) s = std::string("a\x00\xff", 3) + std::to_string(i % 40);
        else if (k == 3) s = (i % 20 == 0) ? "" : "http://a";
        else s = "sigmod2027/token/" + std::to_string(i % 90);
        base_strs.push_back(s);
    }
    for (uint32_t i = 0; i < NA; ++i) {
        const std::string& s = (i % 3 == 0) ? std::string("") : base_strs[rng() % base_strs.size()];
        rawA.data.insert(rawA.data.end(), s.begin(), s.end());
        rawA.offs[i + 1] = rawA.data.size();
    }
    for (uint32_t i = 0; i < NB; ++i) {
        const std::string& s = base_strs[(rng() * 3 + 1) % base_strs.size()];
        rawB.data.insert(rawB.data.end(), s.begin(), s.end());
        rawB.offs[i + 1] = rawB.data.size();
    }

    auto colA = build_col_with_guardrail(rawA, 65535, 4, false);
    auto colB = build_col_with_guardrail(rawB, 65535, 4, false);

    // Also craft a non-canonical encoding of colA substrings to test RangeGate under alternate tokenization!
    std::vector<std::string> nc_vocab = colA.dict.toks;
    for (int b = 0; b < 256; ++b) nc_vocab.emplace_back(1, static_cast<char>(b));
    nc_vocab.push_back("http"); nc_vocab.push_back("http:"); nc_vocab.push_back("http://"); nc_vocab.push_back("http://a");
    std::sort(nc_vocab.begin(), nc_vocab.end());
    nc_vocab.erase(std::unique(nc_vocab.begin(), nc_vocab.end()), nc_vocab.end());
    LexDict nc_dict; nc_dict.finalize_sorted(std::move(nc_vocab));
    LexTokCol colA_nc; colA_nc.N = rawA.N; colA_nc.dict = nc_dict;
    colA_nc.offs.resize(rawA.N + 1);
    for (uint32_t i = 0; i < rawA.N; ++i) {
        colA_nc.offs[i] = static_cast<uint32_t>(colA_nc.toks.size());
        auto sv = rawA.view(i);
        // Deliberately pick random valid prefix splits when possible!
        size_t p = 0;
        while (p < sv.size()) {
            std::vector<uint16_t> cands;
            for (uint32_t t = 0; t < nc_dict.V; ++t) {
                uint8_t tl = nc_dict.tok_len[t];
                if (tl <= sv.size() - p && std::memcmp(sv.data() + p, nc_dict.ptr(t), tl) == 0) cands.push_back(static_cast<uint16_t>(t));
            }
            uint16_t pick = cands[rng() % cands.size()];
            colA_nc.toks.push_back(pick);
            p += nc_dict.tok_len[pick];
        }
    }
    colA_nc.offs[rawA.N] = static_cast<uint32_t>(colA_nc.toks.size());

    // 300 Random RangeGate tests (inc_lo x inc_hi combinations, including empty bounds & inverted bounds)
    std::vector<std::string> range_probes = {"", "\x00", "a", "a\x00", "http", "http:", "http://", "http://a",
                                             "http://yandex", "https://mail.ru/x/99", "sigmod", "sigmod2027/", "\xff"};
    for (int t = 0; t < 300; ++t) {
        std::string lo = range_probes[rng() % range_probes.size()];
        std::string hi = range_probes[rng() % range_probes.size()];
        if (t % 5 == 0) hi = lo;
        bool inc_l = (rng() & 1), inc_h = (rng() & 1);
        uint64_t expected = 0;
        for (uint32_t i = 0; i < rawA.N; ++i) {
            int lc = raw_cmp(rawA.ptr(i), rawA.len(i), reinterpret_cast<const uint8_t*>(lo.data()), static_cast<uint32_t>(lo.size()));
            if (inc_l ? (lc >= 0) : (lc > 0)) {
                int uc = raw_cmp(rawA.ptr(i), rawA.len(i), reinterpret_cast<const uint8_t*>(hi.data()), static_cast<uint32_t>(hi.size()));
                if (inc_h ? (uc <= 0) : (uc < 0)) ++expected;
            }
        }
        uint64_t got = parallel_range_count(colA_nc, reinterpret_cast<const uint8_t*>(lo.data()), static_cast<uint32_t>(lo.size()), inc_l,
                                            reinterpret_cast<const uint8_t*>(hi.data()), static_cast<uint32_t>(hi.size()), inc_h, 4);
        if (got != expected) throw std::runtime_error("RangeGate parity mismatch!");
    }

    // B. Range + COUNT(DISTINCT) parity
    {
        std::string lo = "http", hi = "sigmod9";
        std::unordered_map<std::string, int> uniq;
        for (uint32_t i = 0; i < rawA.N; ++i) {
            std::string s(rawA.view(i));
            if (s >= lo && s <= hi) uniq[s] = 1;
        }
        uint64_t got_cd = parallel_range_count_distinct(colA, reinterpret_cast<const uint8_t*>(lo.data()), lo.size(), true,
                                                        reinterpret_cast<const uint8_t*>(hi.data()), hi.size(), true, 4);
        if (got_cd != uniq.size()) throw std::runtime_error("COUNT(DISTINCT) parity mismatch!");
    }

    // C. Skew-Proof 2-Tier 2-Col Sort (colA has ~33% empty "", ~50% duplicates!)
    {
        Corpus rawC; rawC.N = NA; rawC.offs.resize(NA + 1, 0);
        for (uint32_t i = 0; i < NA; ++i) {
            const std::string& s = base_strs[(i * 13 + rng() % 5) % base_strs.size()];
            rawC.data.insert(rawC.data.end(), s.begin(), s.end());
            rawC.offs[i + 1] = rawC.data.size();
        }
        auto colC = build_col_with_guardrail(rawC, 65535, 4, false);
        auto perm8 = parallel_sort_2col(colA, colC, 8);
        std::vector<uint32_t> ref(NA); std::iota(ref.begin(), ref.end(), 0);
        std::sort(ref.begin(), ref.end(), [&](uint32_t x, uint32_t y) {
            int c1 = raw_cmp(rawA.ptr(x), rawA.len(x), rawA.ptr(y), rawA.len(y));
            if (c1 != 0) return c1 < 0;
            int c2 = raw_cmp(rawC.ptr(x), rawC.len(x), rawC.ptr(y), rawC.len(y));
            return (c2 != 0) ? (c2 < 0) : (x < y);
        });
        if (perm8 != ref) throw std::runtime_error("2-Col skewed sort parity mismatch!");
    }

    // D. HOPE-ALM-16b completeness + exact order & sort parity
    {
        auto hopeA = build_hope_alm16_col(rawA, 4);
        for (uint32_t i = 0; i < rawA.N; ++i) {
            if (hopeA.decode_row(i) != rawA.view(i)) throw std::runtime_error("HOPE decode mismatch!");
        }
        auto h_perm = hope_parallel_sort(hopeA, 4);
        std::vector<uint32_t> r_perm(NA); std::iota(r_perm.begin(), r_perm.end(), 0);
        std::sort(r_perm.begin(), r_perm.end(), [&](uint32_t x, uint32_t y) {
            int c = raw_cmp(rawA.ptr(x), rawA.len(x), rawA.ptr(y), rawA.len(y));
            return c != 0 ? (c < 0) : (x < y);
        });
        if (h_perm != r_perm) throw std::runtime_error("HOPE sort parity mismatch!");
        uint64_t hr = hope_parallel_range_count(hopeA, reinterpret_cast<const uint8_t*>("http://"), 7, true,
                                              reinterpret_cast<const uint8_t*>("http://z"), 8, true, 4);
        uint64_t rr = parallel_range_count(colA, reinterpret_cast<const uint8_t*>("http://"), 7, true,
                                           reinterpret_cast<const uint8_t*>("http://z"), 8, true, 4);
        if (hr != rr) throw std::runtime_error("HOPE range parity mismatch!");
    }

    // E. CrossDictBridge (D_A != D_B): pairwise < == >, negative control, cross-col predicates & SMJ!
    {
        auto br = build_cross_dict_bridge(colA.dict, colB.dict);
        for (uint32_t i = 0; i < 600; ++i) {
            for (uint32_t j = 0; j < 200; ++j) {
                int c_ref = raw_cmp(rawA.ptr(i), rawA.len(i), rawB.ptr(j), rawB.len(j));
                int c_br = cross_dict_cmp_streams(colA.dict, colB.dict, br,
                                                  colA.toks.data() + colA.offs[i], colA.offs[i + 1] - colA.offs[i],
                                                  colB.toks.data() + colB.offs[j], colB.offs[j + 1] - colB.offs[j]);
                if (c_br != c_ref) throw std::runtime_error("CrossDictBridge pairwise parity mismatch!");
            }
        }
        // Negative control MUST fail when prefix check is disabled on overlapping cross-dict tokens!
        {
            LexDict d1, d2;
            d1.finalize_sorted({"a", "b", "http", "http://z", "x"});
            d2.finalize_sorted({"a", "b", "http://a", "http://z", "y"});
            auto br12 = build_cross_dict_bridge(d1, d2);
            // Compare "http" + "x" (= "httpx") in d1 vs "http://a" in d2: "httpx" > "http://a",
            // while broken comparator sees lb("http") = "http://a" -> blindly says -1!
            uint16_t a_tok[2] = {2, 4};  // "http", "x" -> "httpx"
            uint16_t b_tok[1] = {2};     // "http://a"
            int ok_cmp = cross_dict_cmp_streams<false>(d1, d2, br12, a_tok, 2, b_tok, 1);
            int bad_cmp = cross_dict_cmp_streams<true>(d1, d2, br12, a_tok, 2, b_tok, 1);
            if (ok_cmp != 1 || bad_cmp != -1) throw std::runtime_error("Negative control failed to catch prefix violation!");
            // Also test unaligned token exhaustion inside non-trivial prefix chains (regression from ClickBench SMJ2):
            LexDict da, db;
            da.finalize_sorted({".adriver", "07", "252d", "a", "http%3A%"});
            db.finalize_sorted({"07.adriver.ru/", "252d", "A%", "a", "http%3"});
            auto br_ab = build_cross_dict_bridge(da, db);
            uint16_t aa[4] = {4, 2, 1, 0};  // "http%3A%" "252d" "07" ".adriver"
            uint16_t bb2[4] = {4, 2, 1, 0}; // "http%3" "A%" "252d" "07.adriver.ru/"
            if (cross_dict_cmp_streams<false>(da, db, br_ab, aa, 4, bb2, 4) != -1)
                throw std::runtime_error("Unaligned exhaustion regression check failed!");
        }
        // CrossDict SMJ full parity against nested-loop hash oracle
        uint64_t exp_pairs = 0, exp_sum = 0;
        for (uint32_t i = 0; i < rawA.N; ++i) {
            if (rawA.len(i) == 0) continue;
            for (uint32_t j = 0; j < rawB.N; ++j) {
                if (rawB.len(j) == 0) continue;
                if (rawA.view(i) == rawB.view(j)) { ++exp_pairs; exp_sum += (i + j); }
            }
        }
        auto smj = parallel_crossdict_smj(colA, colB, nullptr, 0, true, nullptr, 0, true, 4);
        if (smj.pairs != exp_pairs || smj.id_sum != exp_sum) throw std::runtime_error("CrossDict SMJ parity mismatch!");

        // Heterogeneous Physical FSST-255 x Tok65K Join parity!
        auto fsstA = build_fsst_phys_col(rawA, 4);
        for (uint32_t i = 0; i < rawA.N; ++i) {
            if (fsstA.decode_row(i) != rawA.view(i)) throw std::runtime_error("FsstPhys decode mismatch!");
        }
        auto smj_het = parallel_fsst_tok_smj(fsstA, colB, 4);
        if (smj_het.pairs != exp_pairs || smj_het.id_sum != exp_sum) throw std::runtime_error("FSSTxTok SMJ parity mismatch!");
    }
    std::cout << "[SELF-TEST] ALL PASS: RangeGate(300), COUNT(DISTINCT), 2Col-Skew, HOPE-ALM-16b, CrossDictBridge + NegControl + FSSTxTok SMJ (0 errors).\n";
}

}  // namespace lex6

struct Lex6Handle {
    std::vector<lex6::Corpus> corpora;
    std::vector<lex6::LexTokCol> cols;
    std::vector<lex6::HopeCol> hope_cols;
    std::vector<lex6::FsstPhysCol> fsst_cols;
    std::vector<std::vector<uint32_t>> cached_perms;
};

extern "C" {
void* lex6_create() { return new Lex6Handle(); }
void lex6_destroy(void* h) { delete static_cast<Lex6Handle*>(h); }
int lex6_self_test() { try { lex6::run_self_test(); return 0; } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; } }

int lex6_load_corpus_raw(void* hp, uint32_t N, const uint64_t* offs, const uint8_t* data) {
    auto* h = static_cast<Lex6Handle*>(hp);
    lex6::Corpus c; c.N = N; c.offs.assign(offs, offs + N + 1);
    c.data.assign(data, data + c.offs[N]);
    h->corpora.push_back(std::move(c));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex6_build_col(void* hp, int cid, uint32_t max_vocab, int n_threads, int guardrail,
                   double* out_raw_mb, double* out_active_mb, double* out_ratio, int* out_bypassed,
                   double* out_tr_ms, double* out_rn_ms, double* out_en_ms, uint32_t* out_v) {
    auto* h = static_cast<Lex6Handle*>(hp);
    const auto& raw = h->corpora[cid];
    double tr = 0, rn = 0, en = 0;
    auto col = lex6::build_col_with_guardrail(raw, max_vocab, n_threads, guardrail != 0, &tr, &rn, &en);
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

int lex6_build_col_from_dict(void* hp, int cid, int dict_col_idx, int n_threads, double* out_active_mb, double* out_enc_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    auto t0 = lex6::Clock::now();
    auto col = lex6::build_col_from_frozen_vocab(h->corpora[cid], h->cols[dict_col_idx].dict, n_threads);
    double ms = lex6::ms_since(t0, lex6::Clock::now());
    if (out_active_mb) *out_active_mb = col.active_mb();
    if (out_enc_ms) *out_enc_ms = ms;
    h->cols.push_back(std::move(col));
    return static_cast<int>(h->cols.size()) - 1;
}

int lex6_build_hope_col(void* hp, int cid, int n_threads, double* out_mb, uint32_t* out_v, uint32_t* out_internal, uint32_t* out_mb_toks, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    auto t0 = lex6::Clock::now();
    auto hc = lex6::build_hope_alm16_col(h->corpora[cid], n_threads);
    double ms = lex6::ms_since(t0, lex6::Clock::now());
    if (out_mb) *out_mb = hc.compressed_mb();
    if (out_v) *out_v = hc.dict.V;
    if (out_internal) *out_internal = hc.internal_nodes_expanded;
    if (out_mb_toks) *out_mb_toks = hc.multi_byte_intervals;
    if (out_ms) *out_ms = ms;
    h->hope_cols.push_back(std::move(hc));
    return static_cast<int>(h->hope_cols.size()) - 1;
}

int lex6_build_fsst_col(void* hp, int cid, int n_threads, double* out_mb, uint32_t* out_v, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    auto t0 = lex6::Clock::now();
    auto fc = lex6::build_fsst_phys_col(h->corpora[cid], n_threads);
    double ms = lex6::ms_since(t0, lex6::Clock::now());
    if (out_mb) *out_mb = fc.mb();
    if (out_v) *out_v = fc.dict.V;
    if (out_ms) *out_ms = ms;
    h->fsst_cols.push_back(std::move(fc));
    return static_cast<int>(h->fsst_cols.size()) - 1;
}

void lex6_decode_row(void* hp, int cidx, uint32_t row, char* out_buf, uint32_t cap, uint32_t* out_len) {
    auto* h = static_cast<Lex6Handle*>(hp);
    std::string s = h->cols[cidx].decode_row(row);
    uint32_t l = static_cast<uint32_t>(s.size());
    if (out_len) *out_len = l;
    uint32_t cp = std::min(l, cap);
    if (cp > 0) std::memcpy(out_buf, s.data(), cp);
}

uint64_t lex6_bench_range(void* hp, int cidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                          const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& col = h->cols[cidx];
    uint64_t res = lex6::parallel_range_count(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        res = lex6::parallel_range_count(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return res;
}

uint64_t lex6_bench_range_distinct(void* hp, int cidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                                   const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& col = h->cols[cidx];
    uint64_t res = lex6::parallel_range_count_distinct(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        res = lex6::parallel_range_count_distinct(col, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return res;
}

void lex6_bench_minmax(void* hp, int cidx, int n_threads, uint32_t* out_mn, uint32_t* out_mx, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& col = h->cols[cidx];
    auto p = lex6::parallel_minmax_nonempty(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now(); p = lex6::parallel_minmax_nonempty(col, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_mn) *out_mn = p.first; if (out_mx) *out_mx = p.second; if (out_ms) *out_ms = ts[1];
}

void lex6_bench_topk(void* hp, int cidx, uint32_t K, int desc, int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& col = h->cols[cidx];
    auto res = desc ? lex6::parallel_topk<true>(col, K, n_threads) : lex6::parallel_topk<false>(col, K, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        res = desc ? lex6::parallel_topk<true>(col, K, n_threads) : lex6::parallel_topk<false>(col, K, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_rows) std::memcpy(out_rows, res.data(), res.size() * 4); if (out_ms) *out_ms = ts[1];
}

uint32_t lex6_bench_latemat(void* hp, int fidx, int oidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                            const uint8_t* hi, uint32_t hi_l, int inc_hi,
                            uint32_t K, int n_threads, uint32_t* out_rows, uint64_t* out_matched, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& fc = h->cols[fidx]; const auto& oc = h->cols[oidx];
    uint64_t m = 0; std::vector<std::string> dv;
    auto top = lex6::parallel_latemat_range_topk(fc, oc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, K, n_threads, &m, &dv);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        top = lex6::parallel_latemat_range_topk(fc, oc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, K, n_threads, &m, &dv);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_matched) *out_matched = m;
    if (out_rows) std::memcpy(out_rows, top.data(), top.size() * 4);
    if (out_ms) *out_ms = ts[1];
    return static_cast<uint32_t>(top.size());
}

void lex6_bench_sort(void* hp, int cidx, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& col = h->cols[cidx];
    auto perm = lex6::parallel_sort(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now(); perm = lex6::parallel_sort(col, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4); if (out_ms) *out_ms = ts[1];
}

void lex6_bench_sort_2col(void* hp, int idxA, int idxB, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    auto perm = lex6::parallel_sort_2col(h->cols[idxA], h->cols[idxB], n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now(); perm = lex6::parallel_sort_2col(h->cols[idxA], h->cols[idxB], n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4); if (out_ms) *out_ms = ts[1];
}

uint64_t lex6_hope_bench_range(void* hp, int hidx, const uint8_t* lo, uint32_t lo_l, int inc_lo,
                               const uint8_t* hi, uint32_t hi_l, int inc_hi, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& hc = h->hope_cols[hidx];
    uint64_t res = lex6::hope_parallel_range_count(hc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        res = lex6::hope_parallel_range_count(hc, lo, lo_l, inc_lo != 0, hi, hi_l, inc_hi != 0, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return res;
}

void lex6_hope_bench_topk(void* hp, int hidx, uint32_t K, int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& hc = h->hope_cols[hidx];
    auto res = lex6::hope_parallel_topk(hc, K, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now(); res = lex6::hope_parallel_topk(hc, K, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_rows) std::memcpy(out_rows, res.data(), res.size() * 4); if (out_ms) *out_ms = ts[1];
}

void lex6_hope_bench_sort(void* hp, int hidx, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex6Handle*>(hp); const auto& hc = h->hope_cols[hidx];
    auto perm = lex6::hope_parallel_sort(hc, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now(); perm = lex6::hope_parallel_sort(hc, n_threads);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4); if (out_ms) *out_ms = ts[1];
}

uint64_t lex6_bench_crosscol(void* hp, int idxA, int idxB, int mode, int n_threads, double* out_total_ms, double* out_bridge_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    double bms = 0;
    uint64_t res = lex6::parallel_crosscol_count(h->cols[idxA], h->cols[idxB], mode, n_threads, &bms);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        res = lex6::parallel_crosscol_count(h->cols[idxA], h->cols[idxB], mode, n_threads, &bms);
        ts.push_back(lex6::ms_since(t0, lex6::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_total_ms) *out_total_ms = ts[1];
    if (out_bridge_ms) *out_bridge_ms = bms;
    return res;
}

void lex6_bench_crossdict_smj(void* hp, int idxA, int idxB,
                              const uint8_t* lo, uint32_t lo_l, int inc_lo,
                              const uint8_t* hi, uint32_t hi_l, int inc_hi,
                              int n_threads,
                              uint64_t* out_pairs, uint64_t* out_id_sum,
                              double* out_cold_ms, double* out_bridge_ms, double* out_sort_ms, double* out_merge_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    const uint8_t* lp = lo_l > 0 || lo != nullptr ? lo : nullptr;
    const uint8_t* hp_ptr = hi_l > 0 || hi != nullptr ? hi : nullptr;
    std::vector<uint32_t> pA, pB;
    auto run_once = [&]() {
        return lex6::parallel_crossdict_smj(h->cols[idxA], h->cols[idxB], lp, lo_l, inc_lo != 0, hp_ptr, hi_l, inc_hi != 0, n_threads, &pA, &pB, nullptr);
    };
    auto r = run_once();
    std::vector<double> colds, brs, sorts, merges;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        auto cur = run_once();
        double tot = lex6::ms_since(t0, lex6::Clock::now());
        colds.push_back(tot); brs.push_back(cur.bridge_ms);
        sorts.push_back(cur.filter_sort_a_ms + cur.filter_sort_b_ms);
        merges.push_back(cur.merge_ms);
        r = cur;
    }
    std::sort(colds.begin(), colds.end()); std::sort(brs.begin(), brs.end());
    std::sort(sorts.begin(), sorts.end()); std::sort(merges.begin(), merges.end());

    // Also measure pre-sorted merge latency when both tables are already range/zone-sorted!
    auto br_pre = lex6::build_cross_dict_bridge(h->cols[idxA].dict, h->cols[idxB].dict);
    std::vector<double> pre_ms;
    for (int it = 0; it < 3; ++it) {
        auto cur = lex6::parallel_crossdict_smj(h->cols[idxA], h->cols[idxB], lp, lo_l, inc_lo != 0, hp_ptr, hi_l, inc_hi != 0, n_threads, &pA, &pB, &br_pre);
        pre_ms.push_back(cur.merge_ms);
    }
    std::sort(pre_ms.begin(), pre_ms.end());

    if (out_pairs) *out_pairs = r.pairs;
    if (out_id_sum) *out_id_sum = r.id_sum;
    if (out_cold_ms) *out_cold_ms = colds[1];
    if (out_bridge_ms) *out_bridge_ms = brs[1];
    if (out_sort_ms) *out_sort_ms = sorts[1];
    if (out_merge_ms) *out_merge_ms = pre_ms[1];  // pre-sorted parallel merge time
}

void lex6_bench_fsst_tok_smj(void* hp, int fsst_idx, int tok_idx, int n_threads,
                             uint64_t* out_pairs, uint64_t* out_id_sum,
                             double* out_cold_ms, double* out_bridge_ms, double* out_sort_ms, double* out_merge_ms) {
    auto* h = static_cast<Lex6Handle*>(hp);
    auto r = lex6::parallel_fsst_tok_smj(h->fsst_cols[fsst_idx], h->cols[tok_idx], n_threads);
    std::vector<double> colds, brs, sorts, merges;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex6::Clock::now();
        auto cur = lex6::parallel_fsst_tok_smj(h->fsst_cols[fsst_idx], h->cols[tok_idx], n_threads);
        double tot = lex6::ms_since(t0, lex6::Clock::now());
        colds.push_back(tot); brs.push_back(cur.bridge_ms);
        sorts.push_back(cur.filter_sort_a_ms + cur.filter_sort_b_ms);
        merges.push_back(cur.merge_ms);
        r = cur;
    }
    std::sort(colds.begin(), colds.end()); std::sort(brs.begin(), brs.end());
    std::sort(sorts.begin(), sorts.end()); std::sort(merges.begin(), merges.end());
    if (out_pairs) *out_pairs = r.pairs;
    if (out_id_sum) *out_id_sum = r.id_sum;
    if (out_cold_ms) *out_cold_ms = colds[1];
    if (out_bridge_ms) *out_bridge_ms = brs[1];
    if (out_sort_ms) *out_sort_ms = sorts[1];
    if (out_merge_ms) *out_merge_ms = merges[1];
}
}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--self-test") {
            lex6::run_self_test();
            return 0;
        }
    }
    return 0;
}
#endif
