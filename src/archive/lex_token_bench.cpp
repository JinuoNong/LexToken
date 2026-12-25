// lex_token_bench.cpp — Prefix-Interval Order Algebra over FSST256 and Global Token Tables (Tok65K)
// Compile: g++ -O3 -std=c++17 -march=icelake-server -Wall -Wextra lex_token_bench.cpp -o lex_token_bench
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

template <class T>
inline void do_not_optimize(T const& val) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r,m"(val) : "memory");
#else
    (void)val;
#endif
}

struct Corpus {
    std::string name;
    uint32_t N = 0;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> data;

    std::string_view view(uint32_t i) const {
        uint32_t s = offs[i], e = offs[i + 1];
        return std::string_view(reinterpret_cast<const char*>(data.data() + s), e - s);
    }
    const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    uint32_t len(uint32_t i) const { return offs[i + 1] - offs[i]; }
};

Corpus load_corpus(const std::string& path, const std::string& name) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open corpus: " + path);
    Corpus c;
    c.name = name;
    ifs.read(reinterpret_cast<char*>(&c.N), 4);
    c.offs.resize(static_cast<size_t>(c.N) + 1);
    ifs.read(reinterpret_cast<char*>(c.offs.data()), static_cast<std::streamsize>(c.offs.size() * 4));
    uint64_t total = c.offs[c.N];
    c.data.resize(total);
    if (total > 0) ifs.read(reinterpret_cast<char*>(c.data.data()), static_cast<std::streamsize>(total));
    if (!ifs) throw std::runtime_error("Truncated corpus: " + path);
    return c;
}

inline int raw_cmp(const uint8_t* a, uint32_t la, const uint8_t* b, uint32_t lb) {
    uint32_t m = la < lb ? la : lb;
    int r = (m > 0) ? std::memcmp(a, b, m) : 0;
    if (r != 0) return r < 0 ? -1 : 1;
    if (la < lb) return -1;
    if (la > lb) return 1;
    return 0;
}

inline uint64_t load_be64_pad(const uint8_t* p, uint32_t len, uint32_t off) {
    if (off >= len) return 0;
    uint32_t rem = len - off;
    uint64_t v = 0;
    if (rem >= 8) {
        std::memcpy(&v, p + off, 8);
        return __builtin_bswap64(v);
    }
    std::memcpy(&v, p + off, rem);
    return __builtin_bswap64(v);
}

inline uint32_t load_be32_pad(const uint8_t* p, uint32_t len, uint32_t off) {
    if (off >= len) return 0;
    uint32_t rem = len - off;
    uint32_t v = 0;
    if (rem >= 4) {
        std::memcpy(&v, p + off, 4);
        return __builtin_bswap32(v);
    }
    std::memcpy(&v, p + off, rem);
    return __builtin_bswap32(v);
}

// -----------------------------------------------------------------------------
// Uncompressed German String 16B representation (DuckDB/Umbra/Velox StringView)
// -----------------------------------------------------------------------------
struct GermanStr {
    uint32_t len;
    char prefix[4];
    union {
        char inline_rest[8];
        const uint8_t* ptr;
    };
};
static_assert(sizeof(GermanStr) == 16, "GermanStr must be 16 bytes");

std::vector<GermanStr> build_german_strings(const Corpus& c) {
    std::vector<GermanStr> gs(c.N);
    for (uint32_t i = 0; i < c.N; ++i) {
        uint32_t l = c.len(i);
        const uint8_t* p = c.ptr(i);
        gs[i].len = l;
        std::memset(gs[i].prefix, 0, 4);
        if (l <= 12) {
            std::memset(gs[i].inline_rest, 0, 8);
            if (l > 0) std::memcpy(gs[i].prefix, p, std::min<uint32_t>(l, 4));
            if (l > 4) std::memcpy(gs[i].inline_rest, p + 4, l - 4);
        } else {
            std::memcpy(gs[i].prefix, p, 4);
            gs[i].ptr = p;
        }
    }
    return gs;
}

inline int german_cmp_str(const GermanStr& g, const uint8_t* p, uint32_t lp, uint32_t p_be4, uint64_t p_be8, uint32_t p_be4_end) {
    uint32_t g_be4;
    std::memcpy(&g_be4, g.prefix, 4);
    g_be4 = __builtin_bswap32(g_be4);
    if (g_be4 != p_be4) {
        if (g_be4 < p_be4) return -1;
        if (g.len >= 4 && lp >= 4) return 1;
    }
    if (g.len <= 12 && lp <= 12) {
        if (g.len == 0) return lp == 0 ? 0 : -1;
        if (lp == 0) return 1;
        uint32_t m = std::min(g.len, lp);
        const uint8_t* gp = reinterpret_cast<const uint8_t*>(g.prefix);
        int c = std::memcmp(gp, p, m);
        if (c != 0) return c < 0 ? -1 : 1;
        return (g.len < lp) ? -1 : (g.len > lp ? 1 : 0);
    }
    const uint8_t* gp = (g.len <= 12) ? reinterpret_cast<const uint8_t*>(g.prefix) : g.ptr;
    (void)p_be8;
    (void)p_be4_end;
    return raw_cmp(gp, g.len, p, lp);
}

inline int german_cmp_pair(const GermanStr& a, const GermanStr& b) {
    uint32_t a4, b4;
    std::memcpy(&a4, a.prefix, 4);
    std::memcpy(&b4, b.prefix, 4);
    a4 = __builtin_bswap32(a4);
    b4 = __builtin_bswap32(b4);
    if (a4 != b4 && a.len >= 4 && b.len >= 4) return a4 < b4 ? -1 : 1;
    const uint8_t* ap = (a.len <= 12) ? reinterpret_cast<const uint8_t*>(a.prefix) : a.ptr;
    const uint8_t* bp = (b.len <= 12) ? reinterpret_cast<const uint8_t*>(b.prefix) : b.ptr;
    return raw_cmp(ap, a.len, bp, b.len);
}

// -----------------------------------------------------------------------------
// Uncompressed DuckDB 12-byte NormalizedKey Sort & Raw MSD Byte Radix Sort
// -----------------------------------------------------------------------------
struct DuckKey {
    uint64_t k0;
    uint32_t k1;
    uint32_t row_id;
};
static_assert(sizeof(DuckKey) == 16, "DuckKey must be 16B");

std::vector<uint32_t> sort_duckdb_12b(const Corpus& c) {
    std::vector<DuckKey> keys(c.N);
    for (uint32_t i = 0; i < c.N; ++i) {
        const uint8_t* p = c.ptr(i);
        uint32_t l = c.len(i);
        keys[i].k0 = load_be64_pad(p, l, 0);
        keys[i].k1 = load_be32_pad(p, l, 8);
        keys[i].row_id = i;
    }
    std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
        if (a.k0 != b.k0) return a.k0 < b.k0;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        uint32_t la = c.len(a.row_id), lb = c.len(b.row_id);
        if (la <= 12 && lb <= 12) return la < lb;
        return raw_cmp(c.ptr(a.row_id), la, c.ptr(b.row_id), lb) < 0;
    });
    std::vector<uint32_t> perm(c.N);
    for (uint32_t i = 0; i < c.N; ++i) perm[i] = keys[i].row_id;
    return perm;
}

void msd_radix_rec(uint32_t* ids, uint32_t* tmp, uint32_t lo, uint32_t hi, uint32_t depth, const Corpus& c) {
    if (hi - lo <= 24) {
        // Insertion sort comparing from depth onward
        for (uint32_t i = lo + 1; i < hi; ++i) {
            uint32_t key = ids[i];
            const uint8_t* kp = c.ptr(key);
            uint32_t kl = c.len(key);
            uint32_t j = i;
            while (j > lo) {
                uint32_t prev = ids[j - 1];
                const uint8_t* pp = c.ptr(prev);
                uint32_t pl = c.len(prev);
                int cmp = 0;
                uint32_t m = std::min(kl, pl);
                if (depth < m) {
                    int r = std::memcmp(kp + depth, pp + depth, m - depth);
                    if (r != 0) cmp = (r < 0) ? -1 : 1;
                    else cmp = (kl < pl) ? -1 : (kl > pl ? 1 : 0);
                } else {
                    cmp = (kl < pl) ? -1 : (kl > pl ? 1 : 0);
                }
                if (cmp >= 0) break;
                ids[j] = prev;
                --j;
            }
            ids[j] = key;
        }
        return;
    }
    uint32_t cnt[257] = {0};
    for (uint32_t i = lo; i < hi; ++i) {
        uint32_t id = ids[i];
        uint32_t l = c.len(id);
        uint32_t b = (depth >= l) ? 0 : (static_cast<uint32_t>(c.ptr(id)[depth]) + 1);
        ++cnt[b];
    }
    uint32_t pos[257];
    uint32_t acc = 0;
    for (uint32_t b = 0; b < 257; ++b) {
        pos[b] = acc;
        acc += cnt[b];
    }
    for (uint32_t i = lo; i < hi; ++i) {
        uint32_t id = ids[i];
        uint32_t l = c.len(id);
        uint32_t b = (depth >= l) ? 0 : (static_cast<uint32_t>(c.ptr(id)[depth]) + 1);
        tmp[pos[b]++] = id;
    }
    std::memcpy(ids + lo, tmp, (hi - lo) * sizeof(uint32_t));
    // Recurse on buckets 1..256 (bucket 0 = terminated at depth, already sorted equal!)
    uint32_t cur = lo + cnt[0];
    for (uint32_t b = 1; b < 257; ++b) {
        uint32_t n_b = cnt[b];
        if (n_b > 1) msd_radix_rec(ids, tmp, cur, cur + n_b, depth + 1, c);
        cur += n_b;
    }
}

std::vector<uint32_t> sort_msd_radix(const Corpus& c) {
    std::vector<uint32_t> ids(c.N);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<uint32_t> tmp(c.N);
    if (c.N > 1) msd_radix_rec(ids.data(), tmp.data(), 0, c.N, 0, c);
    return ids;
}

// -----------------------------------------------------------------------------
// Lex-Ordered Canonical Dictionary + Prefix-Interval Algebra
// Supports BOTH Tok65K (V <= 65536) AND FSST256 (Dict V <= 511) uniformly!
// -----------------------------------------------------------------------------
struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 16;
    uint32_t V = 0;
    uint32_t max_len = 1;
    std::vector<std::string> toks;     // Strictly sorted: toks[0] < toks[1] < ... < toks[V-1]
    std::vector<uint8_t> tok_len;      // V entries
    std::vector<uint8_t> tok_bytes;    // V * 16 contiguous bytes for fast cache-friendly compare
    std::vector<uint32_t> subtree_end; // Prefix-interval right endpoint: r in (a, subtree_end[a]] <=> toks[a] proper prefix of toks[r]
    uint16_t byte_rank[256];           // rank of single byte [b] in toks
    // Quick index for encoding: indexed by first byte -> sorted token range [b_lo[c], b_hi[c])
    uint32_t b_lo[257]{};

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        toks = std::move(raw_unique_sorted);
        V = static_cast<uint32_t>(toks.size());
        tok_len.resize(V);
        tok_bytes.assign(static_cast<size_t>(V) * 16, 0);
        subtree_end.resize(V);
        max_len = 1;
        for (uint32_t i = 0; i < V; ++i) {
            if (toks[i].empty() || toks[i].size() > MAX_TOK_LEN)
                throw std::runtime_error("Token length out of bounds [1..16]");
            if (i > 0 && !(toks[i - 1] < toks[i]))
                throw std::runtime_error("LexDict must be strictly sorted and unique");
            uint8_t l = static_cast<uint8_t>(toks[i].size());
            tok_len[i] = l;
            if (l > max_len) max_len = l;
            std::memcpy(&tok_bytes[static_cast<size_t>(i) * 16], toks[i].data(), l);
            if (l == 1) byte_rank[static_cast<uint8_t>(toks[i][0])] = static_cast<uint16_t>(i);
        }
        // Compute subtree_end[i] in O(V) using monotonic stack!
        std::vector<uint32_t> stk;
        stk.reserve(32);
        for (uint32_t i = 0; i < V; ++i) {
            while (!stk.empty()) {
                uint32_t top = stk.back();
                if (toks[i].size() > toks[top].size() &&
                    std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0) {
                    break;
                }
                subtree_end[top] = i - 1;
                stk.pop_back();
            }
            stk.push_back(i);
        }
        while (!stk.empty()) {
            subtree_end[stk.back()] = V - 1;
            stk.pop_back();
        }
        // Build first-byte bucket offsets
        std::fill(std::begin(b_lo), std::end(b_lo), V);
        for (uint32_t i = 0; i < V; ++i) {
            uint8_t c0 = static_cast<uint8_t>(toks[i][0]);
            if (b_lo[c0] == V) b_lo[c0] = i;
        }
        for (int b = 255; b >= 0; --b) {
            if (b_lo[b] == V) b_lo[b] = b_lo[b + 1];
        }
    }

    inline const uint8_t* ptr(uint16_t id) const { return &tok_bytes[static_cast<size_t>(id) * 16]; }
    inline uint8_t len(uint16_t id) const { return tok_len[id]; }
};

// Precompiled single-bound order specification
struct BoundSpec {
    struct Step {
        uint16_t lo_b;
        uint16_t r_ge;
        uint16_t r_gt;
        uint16_t r_eq;   // 0xFFFF if exact suffix not in dict
        uint16_t sw_lo;  // STARTS_WITH lower bound
        uint16_t sw_hi;  // STARTS_WITH upper bound (exclusive)
        uint16_t pref_id[17]; // pref_id[L] = rank of P[d..d+L-1] if L < rem and in dict, else 0xFFFF
    };
    std::string pat;
    std::vector<Step> steps;
};

BoundSpec compile_bound(const LexDict& d, const uint8_t* p, uint32_t plen) {
    BoundSpec bs;
    bs.pat.assign(reinterpret_cast<const char*>(p), plen);
    bs.steps.resize(plen);
    for (uint32_t off = 0; off < plen; ++off) {
        BoundSpec::Step& st = bs.steps[off];
        std::string_view suf(reinterpret_cast<const char*>(p + off), plen - off);
        st.lo_b = d.byte_rank[p[off]];
        auto sv_lt = [](const std::string& a, std::string_view b) { return std::string_view(a) < b; };
        auto sv_lt2 = [](std::string_view a, const std::string& b) { return a < std::string_view(b); };
        auto it_ge = std::lower_bound(d.toks.begin(), d.toks.end(), suf, sv_lt);
        st.r_ge = static_cast<uint16_t>(it_ge - d.toks.begin());
        auto it_gt = std::upper_bound(it_ge, d.toks.end(), suf, sv_lt2);
        st.r_gt = static_cast<uint16_t>(it_gt - d.toks.begin());
        st.r_eq = (st.r_ge < st.r_gt) ? st.r_ge : 0xFFFF;
        st.sw_lo = st.r_ge;
        // Upper bound of strings starting with `suf`: find first string `t >= suf` that does NOT start with `suf`
        uint32_t hi = st.sw_lo;
        while (hi < d.V && d.toks[hi].size() >= suf.size() &&
               std::memcmp(d.toks[hi].data(), suf.data(), suf.size()) == 0) {
            ++hi;
        }
        st.sw_hi = static_cast<uint16_t>(hi);
        for (int L = 0; L <= 16; ++L) st.pref_id[L] = 0xFFFF;
        uint32_t max_l = std::min<uint32_t>(d.max_len, static_cast<uint32_t>(suf.size()) - 1);
        for (uint32_t L = 1; L <= max_l; ++L) {
            std::string_view sub(suf.data(), L);
            auto b_end = d.toks.begin() + d.b_lo[p[off] + 1];
            auto it = std::lower_bound(d.toks.begin() + d.b_lo[p[off]], b_end, sub, sv_lt);
            if (it != b_end && *it == sub) {
                st.pref_id[L] = static_cast<uint16_t>(it - d.toks.begin());
            }
        }
    }
    return bs;
}

// -----------------------------------------------------------------------------
// Tok65K Codec: Lex-ordered multi-byte global token table (greedy trie encoder)
// -----------------------------------------------------------------------------
struct TokEncoderTrie {
    struct Node {
        int32_t next[256];
        uint16_t tok_id;
        Node() : tok_id(0xFFFF) { std::fill(std::begin(next), std::end(next), -1); }
    };
    std::vector<Node> nodes;
    void build(const LexDict& d) {
        nodes.clear();
        nodes.emplace_back();
        for (uint32_t id = 0; id < d.V; ++id) {
            int32_t cur = 0;
            for (unsigned char c : d.toks[id]) {
                if (nodes[cur].next[c] < 0) {
                    nodes[cur].next[c] = static_cast<int32_t>(nodes.size());
                    nodes.emplace_back();
                }
                cur = nodes[cur].next[c];
            }
            nodes[cur].tok_id = static_cast<uint16_t>(id);
        }
    }
    inline void encode(const uint8_t* s, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t i = 0;
        while (i < len) {
            int32_t cur = 0;
            uint16_t best_id = 0;
            uint32_t best_l = 0;
            for (uint32_t j = i; j < len; ++j) {
                cur = nodes[cur].next[s[j]];
                if (cur < 0) break;
                if (nodes[cur].tok_id != 0xFFFF) {
                    best_id = nodes[cur].tok_id;
                    best_l = j - i + 1;
                }
            }
            out.push_back(best_id);
            i += best_l;
        }
    }
};

struct Tok65KCol {
    LexDict dict;
    uint32_t N = 0;
    std::vector<uint32_t> offs;   // N+1 offsets into toks[]
    std::vector<uint16_t> toks;   // Flat packed sequence of lex-ordered uint16_t token IDs

    double size_mb() const {
        return (offs.size() * 4.0 + toks.size() * 2.0 + dict.V * 16.0) / (1024.0 * 1024.0);
    }
};

Tok65KCol train_and_encode_tok65k(const Corpus& c, uint32_t max_vocab = 65536) {
    // Sample up to 60,000 strings uniformly to extract frequent multi-byte chunks (BPE/FSST-style frequent substrings up to len 12)
    uint32_t samp_n = std::min<uint32_t>(c.N, 60000);
    uint32_t stride = std::max<uint32_t>(1, c.N / samp_n);
    std::unordered_map<std::string, uint64_t> sub_cnt;
    sub_cnt.reserve(1 << 18);

    // Phase 1: BPE-like bottom-up merges on sample IDs
    struct SStr { std::vector<uint32_t> ids; };
    std::vector<std::string> vocab;
    vocab.reserve(max_vocab);
    for (int b = 0; b < 256; ++b) vocab.push_back(std::string(1, static_cast<char>(b)));
    std::vector<SStr> sents;
    sents.reserve(samp_n);
    for (uint32_t i = 0; i < c.N && sents.size() < samp_n; i += stride) {
        const uint8_t* p = c.ptr(i);
        uint32_t l = std::min<uint32_t>(c.len(i), 256);
        SStr s;
        s.ids.resize(l);
        for (uint32_t j = 0; j < l; ++j) s.ids[j] = p[j];
        sents.push_back(std::move(s));
    }

    // Fast iterative greedy multi-pair merge rounds until vocab approaches max_vocab or no frequent pair remains
    for (int round = 0; round < 24 && vocab.size() < max_vocab; ++round) {
        std::unordered_map<uint64_t, uint32_t> pair_cnt;
        pair_cnt.reserve(1 << 16);
        for (const auto& s : sents) {
            for (size_t j = 0; j + 1 < s.ids.size(); ++j) {
                uint64_t key = (static_cast<uint64_t>(s.ids[j]) << 32) | s.ids[j + 1];
                ++pair_cnt[key];
            }
        }
        std::vector<std::pair<uint32_t, uint64_t>> top;
        top.reserve(pair_cnt.size());
        for (const auto& kv : pair_cnt) {
            if (kv.second >= 4) {
                uint32_t a = static_cast<uint32_t>(kv.first >> 32);
                uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL);
                if (vocab[a].size() + vocab[b].size() <= LexDict::MAX_TOK_LEN)
                    top.emplace_back(kv.second, kv.first);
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
            uint32_t a = static_cast<uint32_t>(key >> 32);
            uint32_t b = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
            uint32_t nid = static_cast<uint32_t>(vocab.size());
            vocab.push_back(vocab[a] + vocab[b]);
            merge_map[key] = nid;
        }
        for (auto& s : sents) {
            if (s.ids.size() < 2) continue;
            std::vector<uint32_t> nxt;
            nxt.reserve(s.ids.size());
            size_t j = 0;
            while (j < s.ids.size()) {
                if (j + 1 < s.ids.size()) {
                    uint64_t key = (static_cast<uint64_t>(s.ids[j]) << 32) | s.ids[j + 1];
                    auto it = merge_map.find(key);
                    if (it != merge_map.end()) {
                        nxt.push_back(it->second);
                        j += 2;
                        continue;
                    }
                }
                nxt.push_back(s.ids[j]);
                ++j;
            }
            s.ids.swap(nxt);
        }
    }
    // Sort and deduplicate lexicographically!
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > max_vocab) {
        // Keep all 256 single bytes + top remaining (for safety, max_vocab is 65536 and merges respected <= 65536)
        vocab.resize(max_vocab);
    }

    Tok65KCol col;
    col.N = c.N;
    col.dict.finalize_sorted(std::move(vocab));
    TokEncoderTrie trie;
    trie.build(col.dict);

    col.offs.resize(static_cast<size_t>(c.N) + 1);
    col.toks.reserve(c.data.size() / 2 + 1024);
    for (uint32_t i = 0; i < c.N; ++i) {
        col.offs[i] = static_cast<uint32_t>(col.toks.size());
        trie.encode(c.ptr(i), c.len(i), col.toks);
    }
    col.offs[c.N] = static_cast<uint32_t>(col.toks.size());
    return col;
}

// -----------------------------------------------------------------------------
// FSST256 Codec: Exact 8-bit 255 multi-byte symbol table + 0xFF escape byte!
// Symbols 0..n_sym-1 are sorted lexicographically! Canonical LexDict(<=511) links
// sym_to_rank[0..254] & lit_to_rank[0..255] with ZERO extra bits in stream!
// -----------------------------------------------------------------------------
struct FSSTBoundSpec {
    std::string pat;
    // Per offset d: int8_t act[256] indexed by encoded byte (0..254, 255 = ESCAPE):
    //   -1   => S < P
    //   -2   => S > P
    //   -128 => ESCAPE (read next byte raw_b and compare with P[d])
    //   100  => EXACT match up to P end
    //   1..8 => advance d += act, advance stream +1 byte
    std::vector<int8_t> acts; // plen * 256
    const int8_t* step(uint32_t d) const { return &acts[static_cast<size_t>(d) * 256]; }
};

struct FSST256Col {
    static constexpr uint8_t ESC = 255;
    uint32_t N = 0;
    uint32_t n_sym = 0;                  // <= 255, sorted lexicographically
    std::vector<std::string> syms;       // size n_sym (1..8B)
    uint8_t sym_len[255]{};
    uint64_t sym_u64[255]{};             // padded 8B raw bytes for fast decode
    uint16_t sym_to_rank[255]{};
    uint16_t lit_to_rank[256]{};
    LexDict dict;                        // <= 511 sorted canonical entries

    std::vector<uint32_t> offs;          // N+1 offsets into bytes[]
    std::vector<uint8_t> bytes;          // compressed stream (code 0..n_sym-1 or 0xFF, raw_b)

    double size_mb() const {
        return (offs.size() * 4.0 + bytes.size() + 2048.0) / (1024.0 * 1024.0);
    }

    void init_tables(std::vector<std::string> sorted_syms) {
        if (sorted_syms.size() > 255) throw std::runtime_error("FSST symbols > 255");
        syms = std::move(sorted_syms);
        n_sym = static_cast<uint32_t>(syms.size());
        std::vector<std::string> merged = syms;
        for (int b = 0; b < 256; ++b) merged.emplace_back(1, static_cast<char>(b));
        std::sort(merged.begin(), merged.end());
        merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
        dict.finalize_sorted(std::move(merged));

        for (uint32_t c = 0; c < n_sym; ++c) {
            if (syms[c].empty() || syms[c].size() > 8) throw std::runtime_error("FSST sym len > 8");
            sym_len[c] = static_cast<uint8_t>(syms[c].size());
            uint64_t u = 0;
            std::memcpy(&u, syms[c].data(), syms[c].size());
            sym_u64[c] = u;
            auto it = std::lower_bound(dict.toks.begin(), dict.toks.end(), syms[c]);
            sym_to_rank[c] = static_cast<uint16_t>(it - dict.toks.begin());
        }
        for (int b = 0; b < 256; ++b) {
            lit_to_rank[b] = dict.byte_rank[b];
        }
    }

    FSSTBoundSpec compile_bound(const uint8_t* p, uint32_t plen) const {
        FSSTBoundSpec bs;
        bs.pat.assign(reinterpret_cast<const char*>(p), plen);
        bs.acts.assign(static_cast<size_t>(plen) * 256, -1);
        for (uint32_t d = 0; d < plen; ++d) {
            int8_t* row = &bs.acts[static_cast<size_t>(d) * 256];
            std::string_view suf(reinterpret_cast<const char*>(p + d), plen - d);
            for (uint32_t c = 0; c < n_sym; ++c) {
                const std::string& s = syms[c];
                if (s.size() < suf.size() && std::memcmp(s.data(), suf.data(), s.size()) == 0) {
                    row[c] = static_cast<int8_t>(s.size()); // 1..8
                } else if (s.size() == suf.size() && std::memcmp(s.data(), suf.data(), s.size()) == 0) {
                    row[c] = 100; // exact match to P end
                } else if (std::string_view(s) < suf) {
                    row[c] = -1;
                } else {
                    row[c] = -2;
                }
            }
            for (uint32_t c = n_sym; c < 255; ++c) row[c] = -1;
            row[255] = -128; // ESCAPE
        }
        return bs;
    }

    // STARTS_WITH table for FSST256:
    //   -1   => false
    //   -128 => ESCAPE (if raw_b == P[d], adv d+1; if d+1 == plen -> true)
    //   1..8 => advance d += act
    //   101  => matched remaining P[d..] completely (starts_with = true!)
    FSSTBoundSpec compile_prefix(const uint8_t* p, uint32_t plen) const {
        FSSTBoundSpec bs;
        bs.pat.assign(reinterpret_cast<const char*>(p), plen);
        bs.acts.assign(static_cast<size_t>(plen) * 256, -1);
        for (uint32_t d = 0; d < plen; ++d) {
            int8_t* row = &bs.acts[static_cast<size_t>(d) * 256];
            std::string_view suf(reinterpret_cast<const char*>(p + d), plen - d);
            for (uint32_t c = 0; c < n_sym; ++c) {
                const std::string& s = syms[c];
                if (s.size() < suf.size()) {
                    if (std::memcmp(s.data(), suf.data(), s.size()) == 0) row[c] = static_cast<int8_t>(s.size());
                    else row[c] = -1;
                } else {
                    if (std::memcmp(s.data(), suf.data(), suf.size()) == 0) row[c] = 101;
                    else row[c] = -1;
                }
            }
            row[255] = -128;
        }
        return bs;
    }
};

FSST256Col train_and_encode_fsst256(const Corpus& c) {
    // Classic 5-generation FSST symbol table trainer on up to ~128KB sample
    std::vector<std::string_view> samples;
    size_t samp_bytes = 0;
    uint32_t step = std::max<uint32_t>(1, c.N / 4096);
    for (uint32_t i = 0; i < c.N && samp_bytes < 128 * 1024; i += step) {
        if (c.len(i) > 0) {
            samples.push_back(c.view(i));
            samp_bytes += c.len(i);
        }
    }
    if (samples.empty()) samples.push_back("a");

    std::vector<std::string> syms;
    // Init with top single bytes that appear
    uint64_t bcnt[256]{};
    for (auto sv : samples) for (unsigned char ch : sv) ++bcnt[ch];
    for (int b = 0; b < 256 && syms.size() < 255; ++b) {
        if (bcnt[b] > 0) syms.emplace_back(1, static_cast<char>(b));
    }

    auto make_encode_idx = [](const std::vector<std::string>& st) {
        std::array<std::vector<std::pair<std::string, uint8_t>>, 256> idx;
        for (size_t i = 0; i < st.size(); ++i) {
            uint8_t b0 = static_cast<uint8_t>(st[i][0]);
            idx[b0].emplace_back(st[i], static_cast<uint8_t>(i));
        }
        for (int b = 0; b < 256; ++b) {
            std::sort(idx[b].begin(), idx[b].end(),
                      [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
        }
        return idx;
    };

    for (int gen = 0; gen < 5; ++gen) {
        auto idx = make_encode_idx(syms);
        std::vector<uint32_t> cnt1(syms.size(), 0);
        std::unordered_map<uint32_t, uint32_t> cnt2; // (codeA << 9) | codeB -> count
        cnt2.reserve(4096);
        // Track literal byte counts for uncovered bytes too
        uint32_t lit_cnt[256]{};
        for (auto sv : samples) {
            uint32_t prev_tok = 512; // invalid
            size_t pos = 0;
            while (pos < sv.size()) {
                uint8_t b0 = static_cast<uint8_t>(sv[pos]);
                uint32_t cur_tok = 256 + b0; // literal
                size_t adv = 1;
                for (const auto& cand : idx[b0]) {
                    size_t cl = cand.first.size();
                    if (pos + cl <= sv.size() && std::memcmp(sv.data() + pos, cand.first.data(), cl) == 0) {
                        cur_tok = cand.second;
                        adv = cl;
                        break;
                    }
                }
                if (cur_tok < syms.size()) ++cnt1[cur_tok];
                else ++lit_cnt[b0];
                if (prev_tok < 512) {
                    ++cnt2[(prev_tok << 9) | cur_tok];
                }
                prev_tok = cur_tok;
                pos += adv;
            }
        }
        struct Cand { double gain; std::string s; };
        std::vector<Cand> cands;
        auto tok_str = [&](uint32_t t) -> std::string {
            return (t < syms.size()) ? syms[t] : std::string(1, static_cast<char>(t - 256));
        };
        for (uint32_t i = 0; i < syms.size(); ++i) {
            if (cnt1[i] > 0) cands.push_back({static_cast<double>(cnt1[i]) * syms[i].size(), syms[i]});
        }
        for (int b = 0; b < 256; ++b) {
            if (lit_cnt[b] > 0) cands.push_back({static_cast<double>(lit_cnt[b]), std::string(1, static_cast<char>(b))});
        }
        for (const auto& kv : cnt2) {
            uint32_t a = kv.first >> 9, b = kv.first & 511U;
            std::string merged = tok_str(a) + tok_str(b);
            if (merged.size() <= 8) {
                // Boost merge gain cleanly per FSST rule
                double g = static_cast<double>(kv.second) * merged.size();
                if (gen < 4) g *= 1.1;
                cands.push_back({g, std::move(merged)});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
            if (x.gain != y.gain) return x.gain > y.gain;
            return x.s < y.s;
        });
        std::vector<std::string> next_syms;
        next_syms.reserve(255);
        std::unordered_map<std::string, bool> seen;
        for (const auto& cd : cands) {
            if (seen.count(cd.s)) continue;
            seen[cd.s] = true;
            next_syms.push_back(cd.s);
            if (next_syms.size() == 255) break;
        }
        syms = std::move(next_syms);
    }
    // FINAL ZERO-COST LEXICOGRAPHIC PERMUTATION!
    std::sort(syms.begin(), syms.end());
    syms.erase(std::unique(syms.begin(), syms.end()), syms.end());
    if (syms.size() > 255) syms.resize(255);

    FSST256Col col;
    col.N = c.N;
    col.init_tables(std::move(syms));

    auto idx = make_encode_idx(col.syms);
    col.offs.resize(static_cast<size_t>(c.N) + 1);
    col.bytes.reserve(c.data.size());
    for (uint32_t i = 0; i < c.N; ++i) {
        col.offs[i] = static_cast<uint32_t>(col.bytes.size());
        const uint8_t* p = c.ptr(i);
        uint32_t l = c.len(i);
        uint32_t pos = 0;
        while (pos < l) {
            uint8_t b0 = p[pos];
            int matched = -1;
            uint32_t adv = 1;
            for (const auto& cand : idx[b0]) {
                uint32_t cl = static_cast<uint32_t>(cand.first.size());
                if (pos + cl <= l && std::memcmp(p + pos, cand.first.data(), cl) == 0) {
                    matched = cand.second;
                    adv = cl;
                    break;
                }
            }
            if (matched >= 0) {
                col.bytes.push_back(static_cast<uint8_t>(matched));
                pos += adv;
            } else {
                col.bytes.push_back(FSST256Col::ESC);
                col.bytes.push_back(b0);
                pos += 1;
            }
        }
    }
    col.offs[c.N] = static_cast<uint32_t>(col.bytes.size());
    return col;
}

// -----------------------------------------------------------------------------
// Decoding routines (for Decomp_Eager and verification)
// -----------------------------------------------------------------------------
Corpus decode_tok65k(const Tok65KCol& col) {
    Corpus out;
    out.name = "decomp_tok65k";
    out.N = col.N;
    out.offs.resize(static_cast<size_t>(col.N) + 1);
    out.data.reserve(col.toks.size() * 4 + 1024);
    for (uint32_t i = 0; i < col.N; ++i) {
        out.offs[i] = static_cast<uint32_t>(out.data.size());
        uint32_t s = col.offs[i], e = col.offs[i + 1];
        for (uint32_t k = s; k < e; ++k) {
            uint16_t tid = col.toks[k];
            uint8_t tl = col.dict.tok_len[tid];
            size_t old_sz = out.data.size();
            out.data.resize(old_sz + tl);
            std::memcpy(out.data.data() + old_sz, col.dict.ptr(tid), tl);
        }
    }
    out.offs[col.N] = static_cast<uint32_t>(out.data.size());
    return out;
}

Corpus decode_fsst256(const FSST256Col& col) {
    Corpus out;
    out.name = "decomp_fsst256";
    out.N = col.N;
    out.offs.resize(static_cast<size_t>(col.N) + 1);
    out.data.reserve(col.bytes.size() * 2 + 1024);
    for (uint32_t i = 0; i < col.N; ++i) {
        out.offs[i] = static_cast<uint32_t>(out.data.size());
        uint32_t s = col.offs[i], e = col.offs[i + 1];
        for (uint32_t k = s; k < e;) {
            uint8_t c = col.bytes[k++];
            if (LIKELY(c != FSST256Col::ESC)) {
                uint8_t tl = col.sym_len[c];
                size_t old_sz = out.data.size();
                out.data.resize(old_sz + 8);
                std::memcpy(out.data.data() + old_sz, &col.sym_u64[c], 8);
                out.data.resize(old_sz + tl);
            } else {
                out.data.push_back(col.bytes[k++]);
            }
        }
    }
    out.offs[col.N] = static_cast<uint32_t>(out.data.size());
    return out;
}

// -----------------------------------------------------------------------------
// Prefix-Interval Order Algebra Operators (Tok65K & FSST256)
// -----------------------------------------------------------------------------

// Lazy baseline comparator: decodes tokens byte-by-byte until mismatch
inline int lazy_cmp_tok65k_bound(const Tok65KCol& col, uint32_t row, const uint8_t* p, uint32_t plen) {
    uint32_t s = col.offs[row], e = col.offs[row + 1];
    uint32_t d = 0;
    for (uint32_t k = s; k < e; ++k) {
        uint16_t tid = col.toks[k];
        const uint8_t* tp = col.dict.ptr(tid);
        uint32_t tl = col.dict.tok_len[tid];
        for (uint32_t j = 0; j < tl; ++j) {
            if (d == plen) return 1;
            if (tp[j] != p[d]) return tp[j] < p[d] ? -1 : 1;
            ++d;
        }
    }
    return (d < plen) ? -1 : 0;
}

inline int lazy_cmp_fsst256_bound(const FSST256Col& col, uint32_t row, const uint8_t* p, uint32_t plen) {
    uint32_t s = col.offs[row], e = col.offs[row + 1];
    uint32_t d = 0;
    for (uint32_t k = s; k < e;) {
        uint8_t c = col.bytes[k++];
        if (LIKELY(c != FSST256Col::ESC)) {
            uint64_t u = col.sym_u64[c];
            uint32_t tl = col.sym_len[c];
            const uint8_t* tp = reinterpret_cast<const uint8_t*>(&u);
            for (uint32_t j = 0; j < tl; ++j) {
                if (d == plen) return 1;
                if (tp[j] != p[d]) return tp[j] < p[d] ? -1 : 1;
                ++d;
            }
        } else {
            uint8_t b = col.bytes[k++];
            if (d == plen) return 1;
            if (b != p[d]) return b < p[d] ? -1 : 1;
            ++d;
        }
    }
    return (d < plen) ? -1 : 0;
}

inline bool lazy_prefix_tok65k(const Tok65KCol& col, uint32_t row, const uint8_t* p, uint32_t plen) {
    if (plen == 0) return true;
    uint32_t s = col.offs[row], e = col.offs[row + 1];
    uint32_t d = 0;
    for (uint32_t k = s; k < e; ++k) {
        uint16_t tid = col.toks[k];
        const uint8_t* tp = col.dict.ptr(tid);
        uint32_t tl = col.dict.tok_len[tid];
        for (uint32_t j = 0; j < tl; ++j) {
            if (tp[j] != p[d]) return false;
            ++d;
            if (d == plen) return true;
        }
    }
    return false;
}

inline bool lazy_prefix_fsst256(const FSST256Col& col, uint32_t row, const uint8_t* p, uint32_t plen) {
    if (plen == 0) return true;
    uint32_t s = col.offs[row], e = col.offs[row + 1];
    uint32_t d = 0;
    for (uint32_t k = s; k < e;) {
        uint8_t c = col.bytes[k++];
        if (LIKELY(c != FSST256Col::ESC)) {
            uint64_t u = col.sym_u64[c];
            uint32_t tl = col.sym_len[c];
            const uint8_t* tp = reinterpret_cast<const uint8_t*>(&u);
            for (uint32_t j = 0; j < tl; ++j) {
                if (tp[j] != p[d]) return false;
                ++d;
                if (d == plen) return true;
            }
        } else {
            if (col.bytes[k++] != p[d]) return false;
            ++d;
            if (d == plen) return true;
        }
    }
    return false;
}

// Fast Token-Aligned Comparator between arbitrary two rows A and B (works on LexDict)
// When `use_prefix_algebra == true` (default): uses subtree_end[a].
// When `use_prefix_algebra == false` (negative control): assumes subtree_end[a] == a (must fail!).
inline int lex_dict_cmp_tok_streams(const LexDict& dict,
                                    const uint16_t* a, uint32_t la,
                                    const uint16_t* b, uint32_t lb,
                                    uint32_t start_tok_lcp,
                                    uint32_t* out_tok_lcp,
                                    bool use_prefix_algebra = true) {
    uint32_t ia = start_tok_lcp, ib = start_tok_lcp;
    while (ia < la && ib < lb && a[ia] == b[ib]) {
        ++ia;
        ++ib;
    }
    if (out_tok_lcp) *out_tok_lcp = ia;
    if (ia == la && ib == lb) return 0;
    if (ia == la) return -1;
    if (ib == lb) return 1;

    uint16_t ta = a[ia], tb = b[ib];
    if (ta < tb) {
        if (use_prefix_algebra ? (tb > dict.subtree_end[ta]) : (tb > ta)) return -1;
    } else {
        if (use_prefix_algebra ? (ta > dict.subtree_end[tb]) : (ta > tb)) return 1;
    }

    // Proper prefix trap -> straddle-align incrementally, dropping back to token-aligned fast path once aligned!
    uint32_t oa = 0, ob = 0;
    if (ta < tb) {
        // dict[ta] is strict prefix of dict[tb]
        ob = dict.tok_len[ta];
        ++ia;
        if (ia == la) return -1;
    } else {
        oa = dict.tok_len[tb];
        ++ib;
        if (ib == lb) return 1;
    }

    while (true) {
        if (oa == 0 && ob == 0) {
            while (ia < la && ib < lb && a[ia] == b[ib]) {
                ++ia;
                ++ib;
            }
            if (ia == la && ib == lb) return 0;
            if (ia == la) return -1;
            if (ib == lb) return 1;
            uint16_t x = a[ia], y = b[ib];
            if (x < y) {
                if (use_prefix_algebra ? (y > dict.subtree_end[x]) : (y > x)) return -1;
                ob = dict.tok_len[x];
                ++ia;
                if (ia == la) return -1;
            } else {
                if (use_prefix_algebra ? (x > dict.subtree_end[y]) : (x > y)) return 1;
                oa = dict.tok_len[y];
                ++ib;
                if (ib == lb) return 1;
            }
            continue;
        }
        // Unaligned byte comparison of remainder slices
        if (ia >= la) return (ib >= lb) ? 0 : -1;
        if (ib >= lb) return 1;
        uint16_t xa = a[ia], yb = b[ib];
        uint32_t rla = dict.tok_len[xa] - oa;
        uint32_t rlb = dict.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(dict.ptr(xa) + oa, dict.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m;
        ob += m;
        if (oa == dict.tok_len[xa]) { ++ia; oa = 0; }
        if (ob == dict.tok_len[yb]) { ++ib; ob = 0; }
    }
}

// Fast Tokenized Comparator for FSST256 raw byte stream (0..254 or 0xFF + lit)
inline uint16_t fsst_next_rank(const FSST256Col& col, const uint8_t* p, uint32_t& pos) {
    uint8_t c = p[pos++];
    return LIKELY(c != FSST256Col::ESC) ? col.sym_to_rank[c] : col.lit_to_rank[p[pos++]];
}

inline int fsst_cmp_streams(const FSST256Col& col,
                            const uint8_t* a, uint32_t la,
                            const uint8_t* b, uint32_t lb,
                            uint32_t start_byte_skip,
                            uint32_t* out_byte_skip,
                            bool use_prefix_algebra = true) {
    // start_byte_skip = number of identical leading COMPRESSED bytes in a[] and b[]!
    uint32_t ia = start_byte_skip, ib = start_byte_skip;
    while (ia < la && ib < lb && a[ia] == b[ib]) {
        if (UNLIKELY(a[ia] == FSST256Col::ESC)) {
            if (ia + 1 < la && ib + 1 < lb && a[ia + 1] == b[ib + 1]) {
                ia += 2;
                ib += 2;
                continue;
            }
            break;
        }
        ++ia;
        ++ib;
    }
    if (out_byte_skip) *out_byte_skip = ia;
    if (ia == la && ib == lb) return 0;
    if (ia == la) return -1;
    if (ib == lb) return 1;

    uint32_t oa = 0, ob = 0;
    uint16_t ra = fsst_next_rank(col, a, ia);
    uint16_t rb = fsst_next_rank(col, b, ib);
    while (true) {
        if (oa == 0 && ob == 0) {
            if (ra == rb) {
                while (ia < la && ib < lb && a[ia] == b[ib]) {
                    if (UNLIKELY(a[ia] == FSST256Col::ESC)) {
                        if (ia + 1 < la && ib + 1 < lb && a[ia + 1] == b[ib + 1]) {
                            ia += 2;
                            ib += 2;
                            continue;
                        }
                        break;
                    }
                    ++ia;
                    ++ib;
                }
                if (ia == la && ib == lb) return 0;
                if (ia == la) return -1;
                if (ib == lb) return 1;
                ra = fsst_next_rank(col, a, ia);
                rb = fsst_next_rank(col, b, ib);
                continue;
            }
            if (ra < rb) {
                if (use_prefix_algebra ? (rb > col.dict.subtree_end[ra]) : (rb > ra)) return -1;
                ob = col.dict.tok_len[ra];
                if (ia == la) return -1;
                ra = fsst_next_rank(col, a, ia);
            } else {
                if (use_prefix_algebra ? (ra > col.dict.subtree_end[rb]) : (ra > rb)) return 1;
                oa = col.dict.tok_len[rb];
                if (ib == lb) return 1;
                rb = fsst_next_rank(col, b, ib);
            }
            continue;
        }
        uint32_t rla = col.dict.tok_len[ra] - oa;
        uint32_t rlb = col.dict.tok_len[rb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(col.dict.ptr(ra) + oa, col.dict.ptr(rb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m;
        ob += m;
        if (oa == col.dict.tok_len[ra]) {
            if (ia == la) return (ob == col.dict.tok_len[rb] && ib == lb) ? 0 : -1;
            ra = fsst_next_rank(col, a, ia);
            oa = 0;
        }
        if (ob == col.dict.tok_len[rb]) {
            if (ib == lb) return 1;
            rb = fsst_next_rank(col, b, ib);
            ob = 0;
        }
    }
}

// Compare compressed Tok65K row against precompiled BoundSpec from (idx, d)
inline int cmp_tok65k_bound_from(const Tok65KCol& col, uint32_t idx, uint32_t end_idx, uint32_t d, const BoundSpec& bs) {
    uint32_t plen = static_cast<uint32_t>(bs.pat.size());
    while (true) {
        if (idx == end_idx) return (d == plen) ? 0 : -1;
        if (d == plen) return 1;
        const BoundSpec::Step& st = bs.steps[d];
        uint16_t t = col.toks[idx];
        if (t < st.lo_b) return -1;
        if (t >= st.r_gt) return 1;
        if (t == st.r_eq) return (idx + 1 == end_idx) ? 0 : 1;
        uint8_t L = col.dict.tok_len[t];
        if (L < plen - d && st.pref_id[L] == t) {
            ++idx;
            d += L;
            continue;
        }
        return -1;
    }
}

inline int cmp_tok65k_bound(const Tok65KCol& col, uint32_t row, const BoundSpec& bs) {
    return cmp_tok65k_bound_from(col, col.offs[row], col.offs[row + 1], 0, bs);
}

inline bool prefix_tok65k_bound(const Tok65KCol& col, uint32_t row, const BoundSpec& bs) {
    uint32_t plen = static_cast<uint32_t>(bs.pat.size());
    if (plen == 0) return true;
    uint32_t idx = col.offs[row], end_idx = col.offs[row + 1], d = 0;
    while (idx < end_idx) {
        const BoundSpec::Step& st = bs.steps[d];
        uint16_t t = col.toks[idx];
        if (t < st.lo_b || t >= st.sw_hi) return false;
        if (t >= st.sw_lo) return true;
        uint8_t L = col.dict.tok_len[t];
        if (L < plen - d && st.pref_id[L] == t) {
            ++idx;
            d += L;
            continue;
        }
        return false;
    }
    return false;
}

// Range BETWEEN L AND U skipping shared common_lcp prefix tokens in ONE pass!
inline bool range_tok65k_bound(const Tok65KCol& col, uint32_t row,
                               const BoundSpec& bsL, const BoundSpec& bsU, uint32_t common_lcp) {
    uint32_t idx = col.offs[row], end_idx = col.offs[row + 1], d = 0;
    uint32_t lenL = static_cast<uint32_t>(bsL.pat.size());
    while (d < common_lcp) {
        if (idx == end_idx) return false; // d < common_lcp <= lenL => row < L
        const BoundSpec::Step& st = bsL.steps[d];
        uint16_t t = col.toks[idx];
        if (t < st.lo_b) return false;
        uint8_t L = col.dict.tok_len[t];
        if (d + L <= common_lcp) {
            if (t == st.pref_id[L] || (d + L == lenL && t == st.r_eq)) {
                ++idx;
                d += L;
                continue;
            }
            return false;
        }
        // Token `t` bridges across common_lcp -> evaluate remaining from (idx, d) against both L and U!
        return cmp_tok65k_bound_from(col, idx, end_idx, d, bsL) >= 0 &&
               cmp_tok65k_bound_from(col, idx, end_idx, d, bsU) <= 0;
    }
    if (d < lenL && cmp_tok65k_bound_from(col, idx, end_idx, d, bsL) < 0) return false;
    return cmp_tok65k_bound_from(col, idx, end_idx, d, bsU) <= 0;
}

// FSST256 BoundSpec Predicates
inline int cmp_fsst256_bound_from(const FSST256Col& col, uint32_t pos, uint32_t end_pos, uint32_t d, const FSSTBoundSpec& bs) {
    uint32_t plen = static_cast<uint32_t>(bs.pat.size());
    while (true) {
        if (pos == end_pos) return (d == plen) ? 0 : -1;
        if (d == plen) return 1;
        uint8_t c = col.bytes[pos++];
        int8_t act = bs.step(d)[c];
        if (LIKELY(act > 0)) {
            if (act == 100) return (pos == end_pos) ? 0 : 1;
            d += static_cast<uint32_t>(act);
        } else if (act == -1) {
            return -1;
        } else if (act == -2) {
            return 1;
        } else {
            uint8_t raw_b = col.bytes[pos++];
            uint8_t pb = static_cast<uint8_t>(bs.pat[d]);
            if (raw_b < pb) return -1;
            if (raw_b > pb) return 1;
            ++d;
        }
    }
}

inline int cmp_fsst256_bound(const FSST256Col& col, uint32_t row, const FSSTBoundSpec& bs) {
    return cmp_fsst256_bound_from(col, col.offs[row], col.offs[row + 1], 0, bs);
}

inline bool prefix_fsst256_bound(const FSST256Col& col, uint32_t row, const FSSTBoundSpec& pbs) {
    uint32_t plen = static_cast<uint32_t>(pbs.pat.size());
    if (plen == 0) return true;
    uint32_t pos = col.offs[row], end_pos = col.offs[row + 1], d = 0;
    while (pos < end_pos) {
        uint8_t c = col.bytes[pos++];
        int8_t act = pbs.step(d)[c];
        if (act > 0) {
            if (act == 101) return true;
            d += static_cast<uint32_t>(act);
        } else if (act == -1) {
            return false;
        } else {
            uint8_t raw_b = col.bytes[pos++];
            if (raw_b != static_cast<uint8_t>(pbs.pat[d])) return false;
            ++d;
            if (d == plen) return true;
        }
    }
    return false;
}

inline bool range_fsst256_bound(const FSST256Col& col, uint32_t row,
                                const FSSTBoundSpec& bsL, const FSSTBoundSpec& bsU, uint32_t common_lcp) {
    uint32_t pos = col.offs[row], end_pos = col.offs[row + 1], d = 0;
    uint32_t lenL = static_cast<uint32_t>(bsL.pat.size());
    uint32_t lenU = static_cast<uint32_t>(bsU.pat.size());
    while (d < common_lcp) {
        if (pos == end_pos) return false;
        uint8_t c = col.bytes[pos];
        int8_t actU = bsU.step(d)[c];
        if (actU == -128) {
            uint8_t raw_b = col.bytes[pos + 1];
            if (raw_b != static_cast<uint8_t>(bsU.pat[d])) return false;
            pos += 2;
            ++d;
            continue;
        }
        if (actU > 0) {
            uint32_t step_l = (actU == 100) ? (lenU - d) : static_cast<uint32_t>(actU);
            if (d + step_l <= common_lcp) {
                ++pos;
                d += step_l;
                continue;
            }
            return cmp_fsst256_bound_from(col, pos, end_pos, d, bsL) >= 0 &&
                   cmp_fsst256_bound_from(col, pos, end_pos, d, bsU) <= 0;
        }
        if (actU == -2) return false;
        if (d + col.sym_len[c] <= common_lcp) return false;
        return cmp_fsst256_bound_from(col, pos, end_pos, d, bsL) >= 0 &&
               cmp_fsst256_bound_from(col, pos, end_pos, d, bsU) <= 0;
    }
    if (d < lenL && cmp_fsst256_bound_from(col, pos, end_pos, d, bsL) < 0) return false;
    return cmp_fsst256_bound_from(col, pos, end_pos, d, bsU) <= 0;
}

// -----------------------------------------------------------------------------
// LexToken 3-Way LCP Quicksort (ZERO byte decompression! Safe token-LCP skipping)
// Uses 16-byte cache-local TokSortEntry with dynamic 4-token / 8-byte lookahead head!
// -----------------------------------------------------------------------------
struct TokSortEntry {
    uint16_t head[4];
    uint32_t row_id;
    uint32_t off;
};

static inline void refresh_head_tok65k(TokSortEntry* arr, uint32_t lo, uint32_t hi,
                                       uint32_t d, const Tok65KCol& col) {
    for (uint32_t i = lo; i < hi; ++i) {
        uint32_t st = arr[i].off;
        uint32_t en = col.offs[arr[i].row_id + 1];
        for (uint32_t k = 0; k < 4; ++k) {
            arr[i].head[k] = (st + d + k < en) ? col.toks[st + d + k] : 0xFFFF;
        }
    }
}

void lex_tok65k_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi,
                          uint32_t known_d, uint32_t head_base, const Tok65KCol& col,
                          bool use_lcp_track, bool use_prefix_algebra) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i];
                const uint16_t* cp = &col.toks[cur.off];
                uint32_t cl = col.offs[cur.row_id + 1] - cur.off;
                uint32_t j = i;
                while (j > lo) {
                    const TokSortEntry& prev = arr[j - 1];
                    const uint16_t* pp = &col.toks[prev.off];
                    uint32_t pl = col.offs[prev.row_id + 1] - prev.off;
                    int cmp = lex_dict_cmp_tok_streams(col.dict, cp, cl, pp, pl, known_d, nullptr, use_prefix_algebra);
                    if (cmp >= 0) break;
                    arr[j] = prev;
                    --j;
                }
                arr[j] = cur;
            }
            return;
        }

        if (known_d >= head_base + 4 && (hi - lo) >= 48) {
            refresh_head_tok65k(arr, lo, hi, known_d, col);
            head_base = known_d;
        }

        // Median-of-three pivot
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto raw_cmp_entry = [&](const TokSortEntry& x, const TokSortEntry& y) -> int {
            return lex_dict_cmp_tok_streams(
                col.dict,
                &col.toks[x.off], col.offs[x.row_id + 1] - x.off,
                &col.toks[y.off], col.offs[y.row_id + 1] - y.off,
                known_d, nullptr, use_prefix_algebra);
        };
        if (raw_cmp_entry(arr[mid], arr[lo]) < 0) std::swap(arr[mid], arr[lo]);
        if (raw_cmp_entry(arr[hi - 1], arr[lo]) < 0) std::swap(arr[hi - 1], arr[lo]);
        if (raw_cmp_entry(arr[hi - 1], arr[mid]) < 0) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);

        TokSortEntry piv = arr[lo];
        const uint16_t* p_toks = &col.toks[piv.off];
        uint32_t p_len = col.offs[piv.row_id + 1] - piv.off;
        uint32_t local_d = known_d - head_base;

        uint32_t lt = lo, gt = hi, i = lo + 1;
        uint32_t min_lcp_lt = std::numeric_limits<uint32_t>::max();
        uint32_t min_lcp_gt = std::numeric_limits<uint32_t>::max();

        while (i < gt) {
            uint32_t m_tok = known_d;
            int cmp = 0;
            // Fast 16B register check when local_d == 0..3 and first divergence resolves inside head[0..3]!
            if (local_d < 4) {
                uint32_t k = local_d;
                while (k < 4 && arr[i].head[k] == piv.head[k] && arr[i].head[k] != 0xFFFF) {
                    ++k;
                }
                if (k < 4) {
                    uint16_t ta = arr[i].head[k];
                    uint16_t tb = piv.head[k];
                    m_tok = head_base + k;
                    if (ta == 0xFFFF && tb == 0xFFFF) {
                        cmp = 0;
                    } else if (ta == 0xFFFF) {
                        cmp = -1;
                    } else if (tb == 0xFFFF) {
                        cmp = 1;
                    } else if (ta < tb && (!use_prefix_algebra || tb > col.dict.subtree_end[ta])) {
                        cmp = -1;
                    } else if (tb < ta && (!use_prefix_algebra || ta > col.dict.subtree_end[tb])) {
                        cmp = 1;
                    } else {
                        cmp = lex_dict_cmp_tok_streams(
                            col.dict,
                            &col.toks[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                            p_toks, p_len, m_tok, nullptr, use_prefix_algebra);
                    }
                } else {
                    cmp = lex_dict_cmp_tok_streams(
                        col.dict,
                        &col.toks[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                        p_toks, p_len, head_base + 4, &m_tok, use_prefix_algebra);
                }
            } else {
                cmp = lex_dict_cmp_tok_streams(
                    col.dict,
                    &col.toks[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                    p_toks, p_len, known_d, &m_tok, use_prefix_algebra);
            }

            if (cmp < 0) {
                if (m_tok < min_lcp_lt) min_lcp_lt = m_tok;
                std::swap(arr[lt++], arr[i++]);
            } else if (cmp > 0) {
                if (m_tok < min_lcp_gt) min_lcp_gt = m_tok;
                std::swap(arr[i], arr[--gt]);
            } else {
                ++i;
            }
        }
        uint32_t next_d_lt = use_lcp_track ? ((min_lcp_lt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_lt) : 0;
        uint32_t next_d_gt = use_lcp_track ? ((min_lcp_gt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_gt) : 0;

        // Tail recursion on smaller half first to keep stack O(log N)
        uint32_t left_sz = lt - lo, right_sz = hi - gt;
        if (left_sz < right_sz) {
            if (left_sz > 1) lex_tok65k_qsort_rec(arr, lo, lt, next_d_lt, head_base, col, use_lcp_track, use_prefix_algebra);
            lo = gt;
            known_d = next_d_gt;
        } else {
            if (right_sz > 1) lex_tok65k_qsort_rec(arr, gt, hi, next_d_gt, head_base, col, use_lcp_track, use_prefix_algebra);
            hi = lt;
            known_d = next_d_lt;
        }
    }
}

std::vector<uint32_t> sort_lex_tok65k(const Tok65KCol& col, bool use_lcp_track = true, bool use_prefix_algebra = true) {
    std::vector<TokSortEntry> arr(col.N);
    for (uint32_t i = 0; i < col.N; ++i) {
        uint32_t st = col.offs[i], en = col.offs[i + 1];
        arr[i].row_id = i;
        arr[i].off = st;
        for (uint32_t k = 0; k < 4; ++k) {
            arr[i].head[k] = (st + k < en) ? col.toks[st + k] : 0xFFFF;
        }
    }
    if (col.N > 1) lex_tok65k_qsort_rec(arr.data(), 0, col.N, 0, 0, col, use_lcp_track, use_prefix_algebra);
    std::vector<uint32_t> perm(col.N);
    for (uint32_t i = 0; i < col.N; ++i) perm[i] = arr[i].row_id;
    return perm;
}

void lex_fsst256_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi,
                           uint32_t known_skip, const FSST256Col& col,
                           bool use_lcp_track, bool use_prefix_algebra) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i];
                const uint8_t* cp = &col.bytes[cur.off];
                uint32_t cl = col.offs[cur.row_id + 1] - cur.off;
                uint32_t j = i;
                while (j > lo) {
                    const TokSortEntry& prev = arr[j - 1];
                    const uint8_t* pp = &col.bytes[prev.off];
                    uint32_t pl = col.offs[prev.row_id + 1] - prev.off;
                    int cmp = fsst_cmp_streams(col, cp, cl, pp, pl, known_skip, nullptr, use_prefix_algebra);
                    if (cmp >= 0) break;
                    arr[j] = prev;
                    --j;
                }
                arr[j] = cur;
            }
            return;
        }

        uint32_t mid = lo + ((hi - lo) >> 1);
        auto raw_cmp_entry = [&](const TokSortEntry& x, const TokSortEntry& y) -> int {
            return fsst_cmp_streams(
                col,
                &col.bytes[x.off], col.offs[x.row_id + 1] - x.off,
                &col.bytes[y.off], col.offs[y.row_id + 1] - y.off,
                known_skip, nullptr, use_prefix_algebra);
        };
        if (raw_cmp_entry(arr[mid], arr[lo]) < 0) std::swap(arr[mid], arr[lo]);
        if (raw_cmp_entry(arr[hi - 1], arr[lo]) < 0) std::swap(arr[hi - 1], arr[lo]);
        if (raw_cmp_entry(arr[hi - 1], arr[mid]) < 0) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);

        TokSortEntry piv = arr[lo];
        const uint8_t* p_bytes = &col.bytes[piv.off];
        uint32_t p_len = col.offs[piv.row_id + 1] - piv.off;

        uint32_t lt = lo, gt = hi, i = lo + 1;
        uint32_t min_sk_lt = std::numeric_limits<uint32_t>::max();
        uint32_t min_sk_gt = std::numeric_limits<uint32_t>::max();

        while (i < gt) {
            uint32_t sk = known_skip;
            int cmp = fsst_cmp_streams(
                col,
                &col.bytes[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                p_bytes, p_len, known_skip, &sk, use_prefix_algebra);
            if (cmp < 0) {
                if (sk < min_sk_lt) min_sk_lt = sk;
                std::swap(arr[lt++], arr[i++]);
            } else if (cmp > 0) {
                if (sk < min_sk_gt) min_sk_gt = sk;
                std::swap(arr[i], arr[--gt]);
            } else {
                ++i;
            }
        }
        uint32_t nxt_lt = use_lcp_track ? ((min_sk_lt == std::numeric_limits<uint32_t>::max()) ? known_skip : min_sk_lt) : 0;
        uint32_t nxt_gt = use_lcp_track ? ((min_sk_gt == std::numeric_limits<uint32_t>::max()) ? known_skip : min_sk_gt) : 0;
        uint32_t left_sz = lt - lo, right_sz = hi - gt;
        if (left_sz < right_sz) {
            if (left_sz > 1) lex_fsst256_qsort_rec(arr, lo, lt, nxt_lt, col, use_lcp_track, use_prefix_algebra);
            lo = gt;
            known_skip = nxt_gt;
        } else {
            if (right_sz > 1) lex_fsst256_qsort_rec(arr, gt, hi, nxt_gt, col, use_lcp_track, use_prefix_algebra);
            hi = lt;
            known_skip = nxt_lt;
        }
    }
}

std::vector<uint32_t> sort_lex_fsst256(const FSST256Col& col, bool use_lcp_track = true, bool use_prefix_algebra = true) {
    std::vector<TokSortEntry> arr(col.N);
    for (uint32_t i = 0; i < col.N; ++i) {
        arr[i].row_id = i;
        arr[i].off = col.offs[i];
    }
    if (col.N > 1) lex_fsst256_qsort_rec(arr.data(), 0, col.N, 0, col, use_lcp_track, use_prefix_algebra);
    std::vector<uint32_t> perm(col.N);
    for (uint32_t i = 0; i < col.N; ++i) perm[i] = arr[i].row_id;
    return perm;
}

// -----------------------------------------------------------------------------
// Top-K & MinMax with dynamic compiled BoundSpec threshold gate
// -----------------------------------------------------------------------------
struct HeapItem {
    uint32_t row_id;
};

template <bool Desc>
std::vector<uint32_t> topk_raw_german(const Corpus& c, const std::vector<GermanStr>& gs, uint32_t K) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = german_cmp_pair(gs[a], gs[b]);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap;
    heap.reserve(K);
    for (uint32_t i = 0; i < c.N; ++i) {
        if (heap.size() < K) {
            heap.push_back(i);
            std::push_heap(heap.begin(), heap.end(), better);
        } else {
            uint32_t worst = heap.front();
            if (better(i, worst)) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = i;
                std::push_heap(heap.begin(), heap.end(), better);
            }
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    return heap;
}

template <bool Desc>
std::vector<uint32_t> topk_lazy_tok65k(const Tok65KCol& col, uint32_t K) {
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1]; ++k) s += col.dict.toks[col.toks[k]];
        return s;
    };
    struct Entry { uint32_t id; std::string s; };
    auto better = [&](const Entry& a, const Entry& b) {
        if (a.s != b.s) return Desc ? (a.s > b.s) : (a.s < b.s);
        return a.id < b.id;
    };
    auto heap_cmp = [&](const Entry& a, const Entry& b) { return better(a, b); }; // max-heap under `better` => root is WORST!
    std::vector<Entry> heap;
    heap.reserve(K);
    for (uint32_t i = 0; i < col.N; ++i) {
        if (heap.size() < K) {
            heap.push_back({i, decode_one(i)});
            std::push_heap(heap.begin(), heap.end(), heap_cmp);
        } else {
            const Entry& worst = heap.front();
            int r = lazy_cmp_tok65k_bound(col, i, reinterpret_cast<const uint8_t*>(worst.s.data()),
                                          static_cast<uint32_t>(worst.s.size()));
            bool take = Desc ? (r > 0 || (r == 0 && i < worst.id)) : (r < 0 || (r == 0 && i < worst.id));
            if (take) {
                std::pop_heap(heap.begin(), heap.end(), heap_cmp);
                heap.back() = {i, decode_one(i)};
                std::push_heap(heap.begin(), heap.end(), heap_cmp);
            }
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    std::vector<uint32_t> res(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) res[i] = heap[i].id;
    return res;
}

template <bool Desc>
std::vector<uint32_t> topk_lex_tok65k(const Tok65KCol& col, uint32_t K, bool use_live_gate = true) {
    struct Entry { uint32_t id; };
    auto better = [&](const Entry& a, const Entry& b) {
        int r = lex_dict_cmp_tok_streams(col.dict,
                                         &col.toks[col.offs[a.id]], col.offs[a.id + 1] - col.offs[a.id],
                                         &col.toks[col.offs[b.id]], col.offs[b.id + 1] - col.offs[b.id], 0, nullptr);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a.id < b.id;
    };
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1]; ++k) s += col.dict.toks[col.toks[k]];
        return s;
    };
    std::vector<Entry> heap;
    heap.reserve(K);
    BoundSpec thr_bs;
    bool thr_valid = false, thr_exact = false;
    uint32_t gate_updates = 0;
    uint16_t gate_lo_b = 0, gate_r_gt = 0;

    auto rebuild_gate = [&]() {
        ++gate_updates;
        if (gate_updates > 256 && (gate_updates & 31u) != 0u) {
            thr_exact = false;
            return;
        }
        std::string ws = decode_one(heap.front().id);
        thr_bs = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(ws.data()), static_cast<uint32_t>(ws.size()));
        thr_valid = !ws.empty();
        thr_exact = true;
        if (thr_valid) {
            gate_lo_b = thr_bs.steps[0].lo_b;
            gate_r_gt = thr_bs.steps[0].r_gt;
        }
    };

    for (uint32_t i = 0; i < col.N; ++i) {
        if (heap.size() < K) {
            heap.push_back({i});
            std::push_heap(heap.begin(), heap.end(), better);
            if (heap.size() == K && use_live_gate) rebuild_gate();
            continue;
        }
        uint32_t st = col.offs[i], en = col.offs[i + 1];
        if (use_live_gate && thr_valid && st < en) {
            uint16_t t0 = col.toks[st];
            if constexpr (!Desc) {
                if (t0 >= gate_r_gt) continue;
            } else {
                if (t0 < gate_lo_b) continue;
            }
            int r = cmp_tok65k_bound(col, i, thr_bs);
            bool take = Desc ? (r > 0 || (r == 0 && i < heap.front().id)) : (r < 0 || (r == 0 && i < heap.front().id));
            if (!take) continue;
            if (!thr_exact) {
                int r2 = lex_dict_cmp_tok_streams(col.dict, &col.toks[st], en - st,
                                                  &col.toks[col.offs[heap.front().id]],
                                                  col.offs[heap.front().id + 1] - col.offs[heap.front().id], 0, nullptr);
                bool take2 = Desc ? (r2 > 0 || (r2 == 0 && i < heap.front().id)) : (r2 < 0 || (r2 == 0 && i < heap.front().id));
                if (!take2) continue;
            }
        } else {
            int r = lex_dict_cmp_tok_streams(col.dict, &col.toks[st], en - st,
                                             &col.toks[col.offs[heap.front().id]],
                                             col.offs[heap.front().id + 1] - col.offs[heap.front().id], 0, nullptr);
            bool take = Desc ? (r > 0 || (r == 0 && i < heap.front().id)) : (r < 0 || (r == 0 && i < heap.front().id));
            if (!take) continue;
        }
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = {i};
        std::push_heap(heap.begin(), heap.end(), better);
        if (use_live_gate) rebuild_gate();
    }
    std::sort(heap.begin(), heap.end(), better);
    std::vector<uint32_t> res(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) res[i] = heap[i].id;
    return res;
}

template <bool Desc>
std::vector<uint32_t> topk_lazy_fsst256(const FSST256Col& col, uint32_t K) {
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1];) {
            uint8_t c = col.bytes[k++];
            if (LIKELY(c != FSST256Col::ESC)) s.append(col.syms[c]);
            else s.push_back(static_cast<char>(col.bytes[k++]));
        }
        return s;
    };
    struct Entry { uint32_t id; std::string s; };
    auto better = [&](const Entry& a, const Entry& b) {
        if (a.s != b.s) return Desc ? (a.s > b.s) : (a.s < b.s);
        return a.id < b.id;
    };
    std::vector<Entry> heap;
    heap.reserve(K);
    for (uint32_t i = 0; i < col.N; ++i) {
        if (heap.size() < K) {
            heap.push_back({i, decode_one(i)});
            std::push_heap(heap.begin(), heap.end(), better);
        } else {
            const Entry& worst = heap.front();
            int r = lazy_cmp_fsst256_bound(col, i, reinterpret_cast<const uint8_t*>(worst.s.data()),
                                           static_cast<uint32_t>(worst.s.size()));
            bool take = Desc ? (r > 0 || (r == 0 && i < worst.id)) : (r < 0 || (r == 0 && i < worst.id));
            if (take) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = {i, decode_one(i)};
                std::push_heap(heap.begin(), heap.end(), better);
            }
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    std::vector<uint32_t> res(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) res[i] = heap[i].id;
    return res;
}

template <bool Desc>
std::vector<uint32_t> topk_lex_fsst256(const FSST256Col& col, uint32_t K, bool use_live_gate = true) {
    struct Entry { uint32_t id; };
    auto better = [&](const Entry& a, const Entry& b) {
        int r = fsst_cmp_streams(col,
                                 &col.bytes[col.offs[a.id]], col.offs[a.id + 1] - col.offs[a.id],
                                 &col.bytes[col.offs[b.id]], col.offs[b.id + 1] - col.offs[b.id], 0, nullptr);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a.id < b.id;
    };
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1];) {
            uint8_t c = col.bytes[k++];
            if (LIKELY(c != FSST256Col::ESC)) s.append(col.syms[c]);
            else s.push_back(static_cast<char>(col.bytes[k++]));
        }
        return s;
    };
    std::vector<Entry> heap;
    heap.reserve(K);
    FSSTBoundSpec thr_bs;
    bool thr_valid = false, thr_exact = false;
    uint32_t gate_updates = 0;
    const int8_t* act0 = nullptr;

    auto rebuild_gate = [&]() {
        ++gate_updates;
        if (gate_updates > 256 && (gate_updates & 31u) != 0u) {
            thr_exact = false;
            return;
        }
        std::string ws = decode_one(heap.front().id);
        thr_bs = col.compile_bound(reinterpret_cast<const uint8_t*>(ws.data()), static_cast<uint32_t>(ws.size()));
        thr_valid = !ws.empty();
        thr_exact = true;
        if (thr_valid) act0 = thr_bs.step(0);
    };

    for (uint32_t i = 0; i < col.N; ++i) {
        if (heap.size() < K) {
            heap.push_back({i});
            std::push_heap(heap.begin(), heap.end(), better);
            if (heap.size() == K && use_live_gate) rebuild_gate();
            continue;
        }
        uint32_t st = col.offs[i], en = col.offs[i + 1];
        if (use_live_gate && thr_valid && st < en) {
            uint8_t c0 = col.bytes[st];
            int8_t a0 = act0[c0];
            if constexpr (!Desc) {
                if (a0 == -2) continue;
            } else {
                if (a0 == -1) continue;
            }
            int r = cmp_fsst256_bound(col, i, thr_bs);
            bool take = Desc ? (r > 0 || (r == 0 && i < heap.front().id)) : (r < 0 || (r == 0 && i < heap.front().id));
            if (!take) continue;
            if (!thr_exact) {
                int r2 = fsst_cmp_streams(col, &col.bytes[st], en - st,
                                          &col.bytes[col.offs[heap.front().id]],
                                          col.offs[heap.front().id + 1] - col.offs[heap.front().id], 0, nullptr);
                bool take2 = Desc ? (r2 > 0 || (r2 == 0 && i < heap.front().id)) : (r2 < 0 || (r2 == 0 && i < heap.front().id));
                if (!take2) continue;
            }
        } else {
            int r = fsst_cmp_streams(col, &col.bytes[st], en - st,
                                     &col.bytes[col.offs[heap.front().id]],
                                     col.offs[heap.front().id + 1] - col.offs[heap.front().id], 0, nullptr);
            bool take = Desc ? (r > 0 || (r == 0 && i < heap.front().id)) : (r < 0 || (r == 0 && i < heap.front().id));
            if (!take) continue;
        }
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = {i};
        std::push_heap(heap.begin(), heap.end(), better);
        if (use_live_gate) rebuild_gate();
    }
    std::sort(heap.begin(), heap.end(), better);
    std::vector<uint32_t> res(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) res[i] = heap[i].id;
    return res;
}

// MinMax pair (min_row_id, max_row_id), tie broken by smallest row_id
inline std::pair<uint32_t, uint32_t> minmax_raw_german(const Corpus& c, const std::vector<GermanStr>& gs) {
    if (c.N == 0) return {0, 0};
    uint32_t mn = 0, mx = 0;
    for (uint32_t i = 1; i < c.N; ++i) {
        if (german_cmp_pair(gs[i], gs[mn]) < 0) mn = i;
        if (german_cmp_pair(gs[i], gs[mx]) > 0) mx = i;
    }
    return {mn, mx};
}

inline std::pair<uint32_t, uint32_t> minmax_lazy_tok65k(const Tok65KCol& col) {
    if (col.N == 0) return {0, 0};
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1]; ++k) s += col.dict.toks[col.toks[k]];
        return s;
    };
    uint32_t mn = 0, mx = 0;
    std::string mns = decode_one(0), mxs = mns;
    for (uint32_t i = 1; i < col.N; ++i) {
        if (lazy_cmp_tok65k_bound(col, i, reinterpret_cast<const uint8_t*>(mns.data()), static_cast<uint32_t>(mns.size())) < 0) {
            mn = i;
            mns = decode_one(i);
        }
        if (lazy_cmp_tok65k_bound(col, i, reinterpret_cast<const uint8_t*>(mxs.data()), static_cast<uint32_t>(mxs.size())) > 0) {
            mx = i;
            mxs = decode_one(i);
        }
    }
    return {mn, mx};
}

inline std::pair<uint32_t, uint32_t> minmax_lex_tok65k(const Tok65KCol& col) {
    if (col.N == 0) return {0, 0};
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1]; ++k) s += col.dict.toks[col.toks[k]];
        return s;
    };
    uint32_t mn = 0, mx = 0;
    std::string mns = decode_one(0), mxs = mns;
    BoundSpec mn_bs = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(mns.data()), static_cast<uint32_t>(mns.size()));
    BoundSpec mx_bs = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(mxs.data()), static_cast<uint32_t>(mxs.size()));
    uint16_t mn_rgt = mns.empty() ? 0 : mn_bs.steps[0].r_gt;
    uint16_t mx_lob = mxs.empty() ? 0 : mx_bs.steps[0].lo_b;
    for (uint32_t i = 1; i < col.N; ++i) {
        uint32_t st = col.offs[i], en = col.offs[i + 1];
        if (st == en) {
            if (!mns.empty()) {
                mn = i; mns.clear();
                mn_bs = compile_bound(col.dict, nullptr, 0);
            }
            continue;
        }
        uint16_t t0 = col.toks[st];
        if (mns.empty() || t0 < mn_rgt) {
            if (!mns.empty() && cmp_tok65k_bound(col, i, mn_bs) < 0) {
                mn = i;
                mns = decode_one(i);
                mn_bs = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(mns.data()), static_cast<uint32_t>(mns.size()));
                mn_rgt = mns.empty() ? 0 : mn_bs.steps[0].r_gt;
            }
        }
        if (mxs.empty() || t0 >= mx_lob) {
            if (mxs.empty() || cmp_tok65k_bound(col, i, mx_bs) > 0) {
                mx = i;
                mxs = decode_one(i);
                mx_bs = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(mxs.data()), static_cast<uint32_t>(mxs.size()));
                mx_lob = mxs.empty() ? 0 : mx_bs.steps[0].lo_b;
            }
        }
    }
    return {mn, mx};
}

inline std::pair<uint32_t, uint32_t> minmax_lazy_fsst256(const FSST256Col& col) {
    if (col.N == 0) return {0, 0};
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1];) {
            uint8_t c = col.bytes[k++];
            if (LIKELY(c != FSST256Col::ESC)) s.append(col.syms[c]);
            else s.push_back(static_cast<char>(col.bytes[k++]));
        }
        return s;
    };
    uint32_t mn = 0, mx = 0;
    std::string mns = decode_one(0), mxs = mns;
    for (uint32_t i = 1; i < col.N; ++i) {
        if (lazy_cmp_fsst256_bound(col, i, reinterpret_cast<const uint8_t*>(mns.data()), static_cast<uint32_t>(mns.size())) < 0) {
            mn = i; mns = decode_one(i);
        }
        if (lazy_cmp_fsst256_bound(col, i, reinterpret_cast<const uint8_t*>(mxs.data()), static_cast<uint32_t>(mxs.size())) > 0) {
            mx = i; mxs = decode_one(i);
        }
    }
    return {mn, mx};
}

inline std::pair<uint32_t, uint32_t> minmax_lex_fsst256(const FSST256Col& col) {
    if (col.N == 0) return {0, 0};
    auto decode_one = [&](uint32_t row) {
        std::string s;
        for (uint32_t k = col.offs[row]; k < col.offs[row + 1];) {
            uint8_t c = col.bytes[k++];
            if (LIKELY(c != FSST256Col::ESC)) s.append(col.syms[c]);
            else s.push_back(static_cast<char>(col.bytes[k++]));
        }
        return s;
    };
    uint32_t mn = 0, mx = 0;
    std::string mns = decode_one(0), mxs = mns;
    FSSTBoundSpec mn_bs = col.compile_bound(reinterpret_cast<const uint8_t*>(mns.data()), static_cast<uint32_t>(mns.size()));
    FSSTBoundSpec mx_bs = col.compile_bound(reinterpret_cast<const uint8_t*>(mxs.data()), static_cast<uint32_t>(mxs.size()));
    const int8_t* mn0 = mns.empty() ? nullptr : mn_bs.step(0);
    const int8_t* mx0 = mxs.empty() ? nullptr : mx_bs.step(0);
    for (uint32_t i = 1; i < col.N; ++i) {
        uint32_t st = col.offs[i], en = col.offs[i + 1];
        if (st == en) {
            if (!mns.empty()) {
                mn = i; mns.clear();
                mn0 = nullptr;
            }
            continue;
        }
        uint8_t c0 = col.bytes[st];
        if (mn0 != nullptr && mn0[c0] != -2) {
            if (cmp_fsst256_bound(col, i, mn_bs) < 0) {
                mn = i;
                mns = decode_one(i);
                mn_bs = col.compile_bound(reinterpret_cast<const uint8_t*>(mns.data()), static_cast<uint32_t>(mns.size()));
                mn0 = mns.empty() ? nullptr : mn_bs.step(0);
            }
        }
        if (mx0 == nullptr || mx0[c0] != -1) {
            if (mx0 == nullptr || cmp_fsst256_bound(col, i, mx_bs) > 0) {
                mx = i;
                mxs = decode_one(i);
                mx_bs = col.compile_bound(reinterpret_cast<const uint8_t*>(mxs.data()), static_cast<uint32_t>(mxs.size()));
                mx0 = mxs.empty() ? nullptr : mx_bs.step(0);
            }
        }
    }
    return {mn, mx};
}

// -----------------------------------------------------------------------------
// Mandatory Comprehensive --self-test (including dual-tokenization & negative control)
// -----------------------------------------------------------------------------
void run_self_test() {
    std::cout << "Running --self-test on adversarial & non-canonical multi-tokenization cases...\n";
    // Build adversarial dataset covering empty, NUL bytes, 0xFF bytes, deep nested prefix chains, duplicates
    std::vector<std::string> adv_strs = {
        "",
        std::string(1, '\0'),
        std::string("\0\0", 2),
        std::string("\0a", 2),
        "h",
        "ht",
        "htt",
        "http",
        "http:",
        "http:/",
        "http://",
        "http://a",
        "http://a/index.html",
        "http://b",
        "https://",
        "https://prod",
        "https://products.ru/",
        "https://products.ru/a",
        "https://products.ru/cat/item1",
        "https://products.ru/cat/item2",
        "https://products.ru/z",
        "https://yandex.ru/search?q=1",
        std::string(1, '\xff'),
        std::string("\xff\x00", 2),
        std::string("\xff\xff", 2),
        std::string("http://\xff/z", 10),
        "http://products.ru/cat/item1",
        "http://a",
        "https://products.ru/cat/item1"
    };
    std::mt19937 rng(20261213);
    // Add 80 random prefix-heavy perturbations
    for (int k = 0; k < 80; ++k) {
        std::string s = (k % 3 == 0) ? "https://products.ru/" : ((k % 3 == 1) ? "http://irr.ru/" : "Title ");
        int extra = rng() % 18;
        for (int j = 0; j < extra; ++j) {
            uint8_t ch = (k % 7 == 0) ? static_cast<uint8_t>(rng() & 255) : static_cast<uint8_t>('a' + (rng() % 8));
            s.push_back(static_cast<char>(ch));
        }
        adv_strs.push_back(std::move(s));
    }

    Corpus c;
    c.name = "adv";
    c.N = static_cast<uint32_t>(adv_strs.size());
    c.offs.resize(c.N + 1);
    for (uint32_t i = 0; i < c.N; ++i) {
        c.offs[i] = static_cast<uint32_t>(c.data.size());
        c.data.insert(c.data.end(), adv_strs[i].begin(), adv_strs[i].end());
    }
    c.offs[c.N] = static_cast<uint32_t>(c.data.size());

    Tok65KCol tok = train_and_encode_tok65k(c, 512);
    FSST256Col fsst = train_and_encode_fsst256(c);

    // 1. Exact decode parity check
    Corpus dt = decode_tok65k(tok);
    Corpus df = decode_fsst256(fsst);
    for (uint32_t i = 0; i < c.N; ++i) {
        if (dt.view(i) != c.view(i)) throw std::runtime_error("Tok65K decode mismatch at " + std::to_string(i));
        if (df.view(i) != c.view(i)) throw std::runtime_error("FSST256 decode mismatch at " + std::to_string(i));
    }

    // 2. Non-canonical dual tokenization stress check: hand-build a rich prefix-overlapping LexDict
    {
        std::vector<std::string> dstrs = {"h", "ht", "htt", "http", "http:", "http://", "https://", "https://prod", "prod", "s", "s://", "p", "a", "z"};
        for (int b = 0; b < 256; ++b) dstrs.emplace_back(1, static_cast<char>(b));
        std::sort(dstrs.begin(), dstrs.end());
        dstrs.erase(std::unique(dstrs.begin(), dstrs.end()), dstrs.end());
        LexDict d;
        d.finalize_sorted(dstrs);
        auto find_id = [&](std::string_view sv) -> uint16_t {
            auto it = std::lower_bound(d.toks.begin(), d.toks.end(), sv);
            if (it == d.toks.end() || *it != sv) throw std::runtime_error("missing tok");
            return static_cast<uint16_t>(it - d.toks.begin());
        };
        // Encode "https://proda" in TWO completely different non-canonical ways and compare with "https://prodz", "http://z", etc.
        std::vector<uint16_t> t1 = {find_id("https://prod"), find_id("a")};
        std::vector<uint16_t> t2 = {find_id("ht"), find_id("t"), find_id("p"), find_id("s://"), find_id("p"), find_id("r"), find_id("o"), find_id("d"), find_id("a")};
        std::vector<uint16_t> t3 = {find_id("http"), find_id("s"), find_id(":"), find_id("/"), find_id("/"), find_id("prod"), find_id("z")};
        std::vector<uint16_t> t4 = {find_id("http://"), find_id("z")};
        if (lex_dict_cmp_tok_streams(d, t1.data(), t1.size(), t2.data(), t2.size(), 0, nullptr) != 0)
            throw std::runtime_error("Dual-tokenization parity failed (equal case)!");
        if (lex_dict_cmp_tok_streams(d, t1.data(), t1.size(), t3.data(), t3.size(), 0, nullptr) != -1)
            throw std::runtime_error("Dual-tokenization parity failed (< case)!");
        if (lex_dict_cmp_tok_streams(d, t4.data(), t4.size(), t1.data(), t1.size(), 0, nullptr) != -1)
            throw std::runtime_error("Dual-tokenization parity failed (http://z vs https://proda)!");
        // Negative control check: disabling subtree_end must FAIL on "http" vs "https://":
        std::vector<uint16_t> bad_a = {find_id("http"), find_id("z")};        // "httpz" > "https://a"!
        std::vector<uint16_t> bad_b = {find_id("https://"), find_id("a")};
        int gt = raw_cmp(reinterpret_cast<const uint8_t*>("httpz"), 5, reinterpret_cast<const uint8_t*>("https://a"), 9); // +1
        int neg = lex_dict_cmp_tok_streams(d, bad_a.data(), bad_a.size(), bad_b.data(), bad_b.size(), 0, nullptr, false);
        if (neg == gt) throw std::runtime_error("Negative control (use_prefix_algebra=false) unexpectedly matched ground truth!");
    }

    // 3. Pairwise all-vs-all compare parity on adv_strs (c.N^2 pairs)
    auto gs = build_german_strings(c);
    for (uint32_t i = 0; i < c.N; ++i) {
        for (uint32_t j = 0; j < c.N; ++j) {
            int gt = raw_cmp(c.ptr(i), c.len(i), c.ptr(j), c.len(j));
            if (german_cmp_pair(gs[i], gs[j]) != gt)
                throw std::runtime_error("GermanStr cmp mismatch");
            int ct = lex_dict_cmp_tok_streams(tok.dict, &tok.toks[tok.offs[i]], tok.offs[i + 1] - tok.offs[i],
                                              &tok.toks[tok.offs[j]], tok.offs[j + 1] - tok.offs[j], 0, nullptr);
            if (ct != gt) throw std::runtime_error("Tok65K pairwise cmp mismatch at " + std::to_string(i) + "," + std::to_string(j));
            int cf = fsst_cmp_streams(fsst, &fsst.bytes[fsst.offs[i]], fsst.offs[i + 1] - fsst.offs[i],
                                      &fsst.bytes[fsst.offs[j]], fsst.offs[j + 1] - fsst.offs[j], 0, nullptr);
            if (cf != gt) throw std::runtime_error("FSST256 pairwise cmp mismatch at " + std::to_string(i) + "," + std::to_string(j));
        }
    }

    // 4. Range & Prefix parity across adversarial intervals
    std::vector<std::pair<std::string, std::string>> ranges = {
        {"", ""}, {"", "h"}, {"h", "http://z"}, {"http", "https://"},
        {"http://", "https://prod"}, {"https://products.ru/", "https://products.ru/z"},
        {"http://a", "http://a"}, {std::string("\0", 1), std::string("\xff\xff", 2)}
    };
    for (const auto& rg : ranges) {
        const uint8_t* lp = reinterpret_cast<const uint8_t*>(rg.first.data());
        const uint8_t* up = reinterpret_cast<const uint8_t*>(rg.second.data());
        uint32_t ll = static_cast<uint32_t>(rg.first.size()), ul = static_cast<uint32_t>(rg.second.size());
        uint32_t clcp = 0;
        while (clcp < ll && clcp < ul && lp[clcp] == up[clcp]) ++clcp;
        BoundSpec btL = compile_bound(tok.dict, lp, ll), btU = compile_bound(tok.dict, up, ul);
        FSSTBoundSpec bfL = fsst.compile_bound(lp, ll), bfU = fsst.compile_bound(up, ul);
        for (uint32_t i = 0; i < c.N; ++i) {
            bool gt = raw_cmp(c.ptr(i), c.len(i), lp, ll) >= 0 && raw_cmp(c.ptr(i), c.len(i), up, ul) <= 0;
            bool lt = lazy_cmp_tok65k_bound(tok, i, lp, ll) >= 0 && lazy_cmp_tok65k_bound(tok, i, up, ul) <= 0;
            bool ot = range_tok65k_bound(tok, i, btL, btU, clcp);
            bool lf = lazy_cmp_fsst256_bound(fsst, i, lp, ll) >= 0 && lazy_cmp_fsst256_bound(fsst, i, up, ul) <= 0;
            bool of = range_fsst256_bound(fsst, i, bfL, bfU, clcp);
            if (lt != gt || ot != gt || lf != gt || of != gt)
                throw std::runtime_error("Range parity failed on [" + rg.first + ", " + rg.second + "] row " + std::to_string(i));
        }
    }
    std::vector<std::string> prefs = {"", "h", "http", "http://", "https://products.ru/", "https://products.ru/cat/", std::string("\0", 1), std::string("\xff", 1)};
    for (const auto& pr : prefs) {
        const uint8_t* pp = reinterpret_cast<const uint8_t*>(pr.data());
        uint32_t pl = static_cast<uint32_t>(pr.size());
        BoundSpec bt = compile_bound(tok.dict, pp, pl);
        FSSTBoundSpec bf = fsst.compile_prefix(pp, pl);
        for (uint32_t i = 0; i < c.N; ++i) {
            bool gt = c.len(i) >= pl && std::memcmp(c.ptr(i), pp, pl) == 0;
            if (lazy_prefix_tok65k(tok, i, pp, pl) != gt || prefix_tok65k_bound(tok, i, bt) != gt ||
                lazy_prefix_fsst256(fsst, i, pp, pl) != gt || prefix_fsst256_bound(fsst, i, bf) != gt)
                throw std::runtime_error("Prefix parity failed on " + pr);
        }
    }

    // 5. MinMax, TopK (ASC & DESC, K=1, 10, 50), and FullSort parity across all implementations!
    auto check_topk = [&](const std::vector<uint32_t>& got, const std::vector<uint32_t>& ref, const char* tag) {
        if (got != ref) throw std::runtime_error(std::string("TopK parity mismatch in ") + tag);
    };
    auto gt_mm = minmax_raw_german(c, gs);
    if (minmax_lazy_tok65k(tok) != gt_mm || minmax_lex_tok65k(tok) != gt_mm ||
        minmax_lazy_fsst256(fsst) != gt_mm || minmax_lex_fsst256(fsst) != gt_mm)
        throw std::runtime_error("MinMax parity failed!");

    for (uint32_t K : {1u, 10u, 50u}) {
        auto rA = topk_raw_german<false>(c, gs, K);
        auto rD = topk_raw_german<true>(c, gs, K);
        check_topk(topk_lazy_tok65k<false>(tok, K), rA, "lazy_tok ASC");
        check_topk(topk_lex_tok65k<false>(tok, K), rA, "lex_tok ASC");
        check_topk(topk_lazy_fsst256<false>(fsst, K), rA, "lazy_fsst ASC");
        check_topk(topk_lex_fsst256<false>(fsst, K), rA, "lex_fsst ASC");
        check_topk(topk_lazy_tok65k<true>(tok, K), rD, "lazy_tok DESC");
        check_topk(topk_lex_tok65k<true>(tok, K), rD, "lex_tok DESC");
        check_topk(topk_lazy_fsst256<true>(fsst, K), rD, "lazy_fsst DESC");
        check_topk(topk_lex_fsst256<true>(fsst, K), rD, "lex_fsst DESC");
    }

    auto verify_sorted = [&](const std::vector<uint32_t>& perm, const char* tag) {
        if (perm.size() != c.N) throw std::runtime_error(std::string("Sort size mismatch: ") + tag);
        std::vector<uint8_t> seen(c.N, 0);
        for (uint32_t idx = 0; idx < c.N; ++idx) {
            if (seen[perm[idx]]) throw std::runtime_error(std::string("Sort duplicate row: ") + tag);
            seen[perm[idx]] = 1;
            if (idx > 0 && raw_cmp(c.ptr(perm[idx - 1]), c.len(perm[idx - 1]), c.ptr(perm[idx]), c.len(perm[idx])) > 0)
                throw std::runtime_error(std::string("Sort order inversion in ") + tag);
        }
    };
    verify_sorted(sort_duckdb_12b(c), "DuckDB_12B");
    verify_sorted(sort_msd_radix(c), "MSD_Radix");
    verify_sorted(sort_lex_tok65k(tok, true, true), "Lex_Tok65K");
    verify_sorted(sort_lex_tok65k(tok, false, true), "Lex_Tok65K_NoLCP");
    verify_sorted(sort_lex_fsst256(fsst, true, true), "Lex_FSST256");
    verify_sorted(sort_lex_fsst256(fsst, false, true), "Lex_FSST256_NoLCP");

    std::cout << "ALL --self-test CHECKS PASSED (0 errors across 109^2 pairwise + dual-token + 8 ranges + 8 prefixes + MinMax + TopK + 6 sorts + negative control).\n";
}

// -----------------------------------------------------------------------------
// Benchmark Driver for a Real 1M-Row Corpus
// -----------------------------------------------------------------------------
template <class Fn>
double bench_median_ms(int warmup, int iters, Fn&& fn) {
    for (int w = 0; w < warmup; ++w) fn();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int it = 0; it < iters; ++it) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        ts.push_back(ms_since(t0, t1));
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

struct QueryRange {
    std::string name;
    std::string L;
    std::string U;
};

void pick_queries(const Corpus& c,
                  std::vector<QueryRange>& narrow_ranges,
                  std::vector<QueryRange>& med_ranges,
                  std::vector<std::string>& prefixes) {
    std::vector<std::string> samp;
    uint32_t step = std::max<uint32_t>(1, c.N / 20000);
    for (uint32_t i = 0; i < c.N; i += step) {
        if (c.len(i) > 0) samp.emplace_back(c.view(i));
    }
    std::sort(samp.begin(), samp.end());
    samp.erase(std::unique(samp.begin(), samp.end()), samp.end());
    if (samp.size() < 100) throw std::runtime_error("Too few distinct non-empty strings");

    // Pick 4 narrow ranges (~0.5% distinct span) & 4 med ranges (~10% distinct span)
    for (int idx = 0; idx < 4; ++idx) {
        double p = 0.12 + 0.22 * idx;
        size_t iL = static_cast<size_t>(p * (samp.size() - 1));
        size_t iU_n = std::min(samp.size() - 1, iL + std::max<size_t>(1, samp.size() / 150));
        size_t iU_m = std::min(samp.size() - 1, iL + std::max<size_t>(2, samp.size() / 10));
        narrow_ranges.push_back({"rng_n" + std::to_string(idx), samp[iL], samp[iU_n]});
        med_ranges.push_back({"rng_m" + std::to_string(idx), samp[iL], samp[iU_m]});
    }
    // Ensure non-identical L < U where possible
    std::vector<size_t> cuts = {10, 20, 35, 50, 65, 75, 85, 95};
    for (size_t pct : cuts) {
        const std::string& s = samp[std::min(samp.size() - 1, (samp.size() * pct) / 100)];
        size_t plen = std::min<size_t>(s.size(), (s.size() > 20) ? 20 : std::max<size_t>(4, s.size() / 2));
        prefixes.push_back(s.substr(0, plen));
    }
}

void run_benchmark(const std::string& corpus_path, const std::string& name, const std::string& out_json, int iters) {
    Corpus c = load_corpus(corpus_path, name);
    double raw_mb = (c.offs.size() * 4.0 + c.data.size()) / (1024.0 * 1024.0);

    auto t_b0 = Clock::now();
    Tok65KCol tok = train_and_encode_tok65k(c, 65536);
    auto t_b1 = Clock::now();
    FSST256Col fsst = train_and_encode_fsst256(c);
    auto t_b2 = Clock::now();

    std::vector<GermanStr> gs_raw = build_german_strings(c);
    double gs_mb = raw_mb + gs_raw.size() * 16.0 / (1024.0 * 1024.0);

    // Measure full eager decode times (realistic strong baselines)
    double decomp_tok_ms = bench_median_ms(1, 5, [&]() {
        auto d = decode_tok65k(tok);
        do_not_optimize(d.data.size());
    });
    double decomp_fsst_ms = bench_median_ms(1, 5, [&]() {
        auto d = decode_fsst256(fsst);
        do_not_optimize(d.data.size());
    });

    std::vector<QueryRange> nrng, mrng;
    std::vector<std::string> prefs;
    pick_queries(c, nrng, mrng, prefs);

    auto run_range_suite = [&](const std::vector<QueryRange>& qr, const char* suite_name, std::ostringstream& js) {
        double raw_ms = 0, lazy_tok_ms = 0, lex_tok_ms = 0, lazy_fsst_ms = 0, lex_fsst_ms = 0;
        uint64_t gt_tot = 0, lt_tot = 0, ot_tot = 0, lf_tot = 0, of_tot = 0;
        for (const auto& q : qr) {
            const uint8_t* lp = reinterpret_cast<const uint8_t*>(q.L.data());
            const uint8_t* up = reinterpret_cast<const uint8_t*>(q.U.data());
            uint32_t ll = static_cast<uint32_t>(q.L.size()), ul = static_cast<uint32_t>(q.U.size());
            uint32_t clcp = 0;
            while (clcp < ll && clcp < ul && lp[clcp] == up[clcp]) ++clcp;
            BoundSpec btL = compile_bound(tok.dict, lp, ll), btU = compile_bound(tok.dict, up, ul);
            FSSTBoundSpec bfL = fsst.compile_bound(lp, ll), bfU = fsst.compile_bound(up, ul);
            uint32_t lp4 = load_be32_pad(lp, ll, 0), up4 = load_be32_pad(up, ul, 0);

            auto fn_raw = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i) {
                    if (german_cmp_str(gs_raw[i], lp, ll, lp4, 0, 0) >= 0 &&
                        german_cmp_str(gs_raw[i], up, ul, up4, 0, 0) <= 0) ++cnt;
                }
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_lt = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i)
                    if (lazy_cmp_tok65k_bound(tok, i, lp, ll) >= 0 && lazy_cmp_tok65k_bound(tok, i, up, ul) <= 0) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_ot = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i)
                    if (range_tok65k_bound(tok, i, btL, btU, clcp)) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_lf = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i)
                    if (lazy_cmp_fsst256_bound(fsst, i, lp, ll) >= 0 && lazy_cmp_fsst256_bound(fsst, i, up, ul) <= 0) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_of = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i)
                    if (range_fsst256_bound(fsst, i, bfL, bfU, clcp)) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            uint64_t g = fn_raw(), a = fn_lt(), b = fn_ot(), d = fn_lf(), e = fn_of();
            if (a != g || b != g || d != g || e != g)
                throw std::runtime_error(std::string("Parity fail in ") + suite_name + " " + q.name);
            gt_tot += g; lt_tot += a; ot_tot += b; lf_tot += d; of_tot += e;
            raw_ms += bench_median_ms(1, iters, fn_raw);
            lazy_tok_ms += bench_median_ms(1, iters, fn_lt);
            lex_tok_ms += bench_median_ms(1, iters, fn_ot);
            lazy_fsst_ms += bench_median_ms(1, iters, fn_lf);
            lex_fsst_ms += bench_median_ms(1, iters, fn_of);
        }
        double nq = static_cast<double>(qr.size());
        raw_ms /= nq; lazy_tok_ms /= nq; lex_tok_ms /= nq; lazy_fsst_ms /= nq; lex_fsst_ms /= nq;
        js << "    \"" << suite_name << "\": {"
           << "\"avg_matches\": " << (gt_tot / nq)
           << ", \"raw_ref_ms\": " << raw_ms
           << ", \"tok65k_decomp_eager_ms\": " << (decomp_tok_ms + raw_ms)
           << ", \"tok65k_decomp_lazy_ms\": " << lazy_tok_ms
           << ", \"tok65k_ours_ms\": " << lex_tok_ms
           << ", \"fsst256_decomp_eager_ms\": " << (decomp_fsst_ms + raw_ms)
           << ", \"fsst256_decomp_lazy_ms\": " << lazy_fsst_ms
           << ", \"fsst256_ours_ms\": " << lex_fsst_ms
           << "}";
    };

    auto run_prefix_suite = [&](std::ostringstream& js) {
        double raw_ms = 0, lazy_tok_ms = 0, lex_tok_ms = 0, lazy_fsst_ms = 0, lex_fsst_ms = 0;
        uint64_t gt_tot = 0;
        for (const auto& pr : prefs) {
            const uint8_t* pp = reinterpret_cast<const uint8_t*>(pr.data());
            uint32_t pl = static_cast<uint32_t>(pr.size());
            BoundSpec bt = compile_bound(tok.dict, pp, pl);
            FSSTBoundSpec bf = fsst.compile_prefix(pp, pl);
            uint32_t p4 = load_be32_pad(pp, pl, 0);
            auto fn_raw = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i) {
                    if (gs_raw[i].len >= pl) {
                        uint32_t g4;
                        std::memcpy(&g4, gs_raw[i].prefix, 4);
                        g4 = __builtin_bswap32(g4);
                        if (pl >= 4 && g4 != p4) continue;
                        const uint8_t* gp = (gs_raw[i].len <= 12) ? reinterpret_cast<const uint8_t*>(gs_raw[i].prefix) : gs_raw[i].ptr;
                        if (std::memcmp(gp, pp, pl) == 0) ++cnt;
                    }
                }
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_lt = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i) if (lazy_prefix_tok65k(tok, i, pp, pl)) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_ot = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i) if (prefix_tok65k_bound(tok, i, bt)) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_lf = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i) if (lazy_prefix_fsst256(fsst, i, pp, pl)) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            auto fn_of = [&]() {
                uint64_t cnt = 0;
                for (uint32_t i = 0; i < c.N; ++i) if (prefix_fsst256_bound(fsst, i, bf)) ++cnt;
                do_not_optimize(cnt);
                return cnt;
            };
            uint64_t g = fn_raw();
            if (fn_lt() != g || fn_ot() != g || fn_lf() != g || fn_of() != g)
                throw std::runtime_error("Prefix scan parity failed on " + pr);
            gt_tot += g;
            raw_ms += bench_median_ms(1, iters, fn_raw);
            lazy_tok_ms += bench_median_ms(1, iters, fn_lt);
            lex_tok_ms += bench_median_ms(1, iters, fn_ot);
            lazy_fsst_ms += bench_median_ms(1, iters, fn_lf);
            lex_fsst_ms += bench_median_ms(1, iters, fn_of);
        }
        double nq = static_cast<double>(prefs.size());
        raw_ms /= nq; lazy_tok_ms /= nq; lex_tok_ms /= nq; lazy_fsst_ms /= nq; lex_fsst_ms /= nq;
        js << "    \"Prefix_Scan\": {"
           << "\"avg_matches\": " << (gt_tot / nq)
           << ", \"raw_ref_ms\": " << raw_ms
           << ", \"tok65k_decomp_eager_ms\": " << (decomp_tok_ms + raw_ms)
           << ", \"tok65k_decomp_lazy_ms\": " << lazy_tok_ms
           << ", \"tok65k_ours_ms\": " << lex_tok_ms
           << ", \"fsst256_decomp_eager_ms\": " << (decomp_fsst_ms + raw_ms)
           << ", \"fsst256_decomp_lazy_ms\": " << lazy_fsst_ms
           << ", \"fsst256_ours_ms\": " << lex_fsst_ms
           << "}";
    };

    // MinMax
    auto gt_mm = minmax_raw_german(c, gs_raw);
    if (minmax_lazy_tok65k(tok) != gt_mm || minmax_lex_tok65k(tok) != gt_mm ||
        minmax_lazy_fsst256(fsst) != gt_mm || minmax_lex_fsst256(fsst) != gt_mm)
        throw std::runtime_error("MinMax parity failed on " + name);
    double mm_raw = bench_median_ms(1, iters, [&]() { auto r = minmax_raw_german(c, gs_raw); do_not_optimize(r); });
    double mm_lt = bench_median_ms(1, iters, [&]() { auto r = minmax_lazy_tok65k(tok); do_not_optimize(r); });
    double mm_ot = bench_median_ms(1, iters, [&]() { auto r = minmax_lex_tok65k(tok); do_not_optimize(r); });
    double mm_lf = bench_median_ms(1, iters, [&]() { auto r = minmax_lazy_fsst256(fsst); do_not_optimize(r); });
    double mm_of = bench_median_ms(1, iters, [&]() { auto r = minmax_lex_fsst256(fsst); do_not_optimize(r); });

    // TopK_10_ASC & TopK_100_DESC
    auto gt_k10 = topk_raw_german<false>(c, gs_raw, 10);
    if (topk_lazy_tok65k<false>(tok, 10) != gt_k10 || topk_lex_tok65k<false>(tok, 10) != gt_k10 ||
        topk_lazy_fsst256<false>(fsst, 10) != gt_k10 || topk_lex_fsst256<false>(fsst, 10) != gt_k10)
        throw std::runtime_error("TopK_10 parity failed on " + name);
    double k10_raw = bench_median_ms(1, iters, [&]() { auto r = topk_raw_german<false>(c, gs_raw, 10); do_not_optimize(r.size()); });
    double k10_lt = bench_median_ms(1, iters, [&]() { auto r = topk_lazy_tok65k<false>(tok, 10); do_not_optimize(r.size()); });
    double k10_ot = bench_median_ms(1, iters, [&]() { auto r = topk_lex_tok65k<false>(tok, 10); do_not_optimize(r.size()); });
    double k10_lf = bench_median_ms(1, iters, [&]() { auto r = topk_lazy_fsst256<false>(fsst, 10); do_not_optimize(r.size()); });
    double k10_of = bench_median_ms(1, iters, [&]() { auto r = topk_lex_fsst256<false>(fsst, 10); do_not_optimize(r.size()); });

    auto gt_k100 = topk_raw_german<true>(c, gs_raw, 100);
    if (topk_lazy_tok65k<true>(tok, 100) != gt_k100 || topk_lex_tok65k<true>(tok, 100) != gt_k100 ||
        topk_lazy_fsst256<true>(fsst, 100) != gt_k100 || topk_lex_fsst256<true>(fsst, 100) != gt_k100)
        throw std::runtime_error("TopK_100 parity failed on " + name);
    double k100_raw = bench_median_ms(1, iters, [&]() { auto r = topk_raw_german<true>(c, gs_raw, 100); do_not_optimize(r.size()); });
    double k100_lt = bench_median_ms(1, iters, [&]() { auto r = topk_lazy_tok65k<true>(tok, 100); do_not_optimize(r.size()); });
    double k100_ot = bench_median_ms(1, iters, [&]() { auto r = topk_lex_tok65k<true>(tok, 100); do_not_optimize(r.size()); });
    double k100_lf = bench_median_ms(1, iters, [&]() { auto r = topk_lazy_fsst256<true>(fsst, 100); do_not_optimize(r.size()); });
    double k100_of = bench_median_ms(1, iters, [&]() { auto r = topk_lex_fsst256<true>(fsst, 100); do_not_optimize(r.size()); });

    // FullSort_1M: check exact sorted order of every implementation!
    auto check_perm = [&](const std::vector<uint32_t>& perm, const char* tag) {
        if (perm.size() != c.N) throw std::runtime_error(std::string("FullSort len err ") + tag);
        for (uint32_t i = 1; i < c.N; ++i) {
            if (raw_cmp(c.ptr(perm[i - 1]), c.len(perm[i - 1]), c.ptr(perm[i]), c.len(perm[i])) > 0)
                throw std::runtime_error(std::string("FullSort inversion in ") + tag + " at " + std::to_string(i));
        }
    };
    check_perm(sort_duckdb_12b(c), "DuckDB_12B");
    check_perm(sort_msd_radix(c), "MSD_Radix");
    check_perm(sort_lex_tok65k(tok), "Lex_Tok65K");
    check_perm(sort_lex_fsst256(fsst), "Lex_FSST256");

    int sort_iters = std::min(iters, 5);
    double sort_duck = bench_median_ms(1, sort_iters, [&]() { auto r = sort_duckdb_12b(c); do_not_optimize(r.size()); });
    double sort_msd = bench_median_ms(1, sort_iters, [&]() { auto r = sort_msd_radix(c); do_not_optimize(r.size()); });
    double raw_sort_best = std::min(sort_duck, sort_msd);
    double sort_tok_ours = bench_median_ms(1, sort_iters, [&]() { auto r = sort_lex_tok65k(tok, true, true); do_not_optimize(r.size()); });
    double sort_tok_nolcp = bench_median_ms(1, sort_iters, [&]() { auto r = sort_lex_tok65k(tok, false, true); do_not_optimize(r.size()); });
    double sort_fsst_ours = bench_median_ms(1, sort_iters, [&]() { auto r = sort_lex_fsst256(fsst, true, true); do_not_optimize(r.size()); });
    double sort_fsst_nolcp = bench_median_ms(1, sort_iters, [&]() { auto r = sort_lex_fsst256(fsst, false, true); do_not_optimize(r.size()); });

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n"
       << "  \"dataset\": \"" << name << "\",\n"
       << "  \"N\": " << c.N << ",\n"
       << "  \"raw_mb\": " << raw_mb << ",\n"
       << "  \"german16_total_mb\": " << gs_mb << ",\n"
       << "  \"tok65k_mb\": " << tok.size_mb() << ",\n"
       << "  \"tok65k_vocab\": " << tok.dict.V << ",\n"
       << "  \"fsst256_mb\": " << fsst.size_mb() << ",\n"
       << "  \"fsst256_syms\": " << fsst.n_sym << ",\n"
       << "  \"encode_tok65k_ms\": " << ms_since(t_b0, t_b1) << ",\n"
       << "  \"encode_fsst256_ms\": " << ms_since(t_b1, t_b2) << ",\n"
       << "  \"decomp_tok65k_ms\": " << decomp_tok_ms << ",\n"
       << "  \"decomp_fsst256_ms\": " << decomp_fsst_ms << ",\n"
       << "  \"workloads\": {\n";
    run_range_suite(nrng, "Range_Narrow", js);
    js << ",\n";
    run_range_suite(mrng, "Range_Med", js);
    js << ",\n";
    run_prefix_suite(js);
    js << ",\n"
       << "    \"MinMax\": {"
       << "\"raw_ref_ms\": " << mm_raw
       << ", \"tok65k_decomp_eager_ms\": " << (decomp_tok_ms + mm_raw)
       << ", \"tok65k_decomp_lazy_ms\": " << mm_lt
       << ", \"tok65k_ours_ms\": " << mm_ot
       << ", \"fsst256_decomp_eager_ms\": " << (decomp_fsst_ms + mm_raw)
       << ", \"fsst256_decomp_lazy_ms\": " << mm_lf
       << ", \"fsst256_ours_ms\": " << mm_of
       << "},\n"
       << "    \"TopK_10_ASC\": {"
       << "\"raw_ref_ms\": " << k10_raw
       << ", \"tok65k_decomp_eager_ms\": " << (decomp_tok_ms + k10_raw)
       << ", \"tok65k_decomp_lazy_ms\": " << k10_lt
       << ", \"tok65k_ours_ms\": " << k10_ot
       << ", \"fsst256_decomp_eager_ms\": " << (decomp_fsst_ms + k10_raw)
       << ", \"fsst256_decomp_lazy_ms\": " << k10_lf
       << ", \"fsst256_ours_ms\": " << k10_of
       << "},\n"
       << "    \"TopK_100_DESC\": {"
       << "\"raw_ref_ms\": " << k100_raw
       << ", \"tok65k_decomp_eager_ms\": " << (decomp_tok_ms + k100_raw)
       << ", \"tok65k_decomp_lazy_ms\": " << k100_lt
       << ", \"tok65k_ours_ms\": " << k100_ot
       << ", \"fsst256_decomp_eager_ms\": " << (decomp_fsst_ms + k100_raw)
       << ", \"fsst256_decomp_lazy_ms\": " << k100_lf
       << ", \"fsst256_ours_ms\": " << k100_of
       << "},\n"
       << "    \"FullSort_1M\": {"
       << "\"duckdb12b_raw_ms\": " << sort_duck
       << ", \"msd_radix_raw_ms\": " << sort_msd
       << ", \"raw_ref_best_ms\": " << raw_sort_best
       << ", \"tok65k_decomp_eager_ms\": " << (decomp_tok_ms + raw_sort_best)
       << ", \"tok65k_ours_nolcp_ms\": " << sort_tok_nolcp
       << ", \"tok65k_ours_ms\": " << sort_tok_ours
       << ", \"fsst256_decomp_eager_ms\": " << (decomp_fsst_ms + raw_sort_best)
       << ", \"fsst256_ours_nolcp_ms\": " << sort_fsst_nolcp
       << ", \"fsst256_ours_ms\": " << sort_fsst_ours
       << "}\n"
       << "  }\n}\n";

    std::ofstream ofs(out_json);
    ofs << js.str();
    std::cout << js.str() << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string corpus_path, name = "corpus", out_json = "out.json";
    int iters = 7;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") self_test = true;
        else if (arg == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (arg == "--name" && i + 1 < argc) name = argv[++i];
        else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    }
    if (self_test) run_self_test();
    if (!corpus_path.empty()) run_benchmark(corpus_path, name, out_json, iters);
    if (!self_test && corpus_path.empty()) {
        std::cerr << "Usage: lex_token_bench [--self-test] [--corpus path --name N --out-json out.json --iters 7]\n";
        return 1;
    }
    return 0;
}
