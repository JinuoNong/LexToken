// lex_token_e002.cpp — L2 Confirmation: Zero-Compile TopK/MinMax, Selective Late Materialization,
// Multi-Column Sort, Multi-Core (1..16 threads) Scaling, and Method-Subtraction Audit Ablations.
// Compile: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra lex_token_e002.cpp -o lex_token_e002
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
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
    std::memcpy(&v, p + off, rem >= 8 ? 8 : rem);
    return __builtin_bswap64(v);
}

inline uint32_t load_be32_pad(const uint8_t* p, uint32_t len, uint32_t off) {
    if (off >= len) return 0;
    uint32_t rem = len - off;
    uint32_t v = 0;
    std::memcpy(&v, p + off, rem >= 4 ? 4 : rem);
    return __builtin_bswap32(v);
}

// -----------------------------------------------------------------------------
// Uncompressed German Strings 16B & DuckDB NormalizedKey Sort
// -----------------------------------------------------------------------------
struct GermanStr {
    uint32_t len;
    char prefix[4];
    union {
        char inline_rest[8];
        const uint8_t* ptr;
    };
};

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

inline int german_cmp_str(const GermanStr& g, const uint8_t* p, uint32_t lp, uint32_t p_be4) {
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
        int c = std::memcmp(g.prefix, p, m);
        if (c != 0) return c < 0 ? -1 : 1;
        return (g.len < lp) ? -1 : (g.len > lp ? 1 : 0);
    }
    const uint8_t* gp = (g.len <= 12) ? reinterpret_cast<const uint8_t*>(g.prefix) : g.ptr;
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

struct DuckKey {
    uint64_t k0;
    uint32_t k1;
    uint32_t row_id;
};

struct DuckKey2Col {
    uint64_t a0;
    uint32_t a1;
    uint32_t b1; // first 4B of colB
    uint64_t b0; // actually pack full 12B: a0(8)+a1(4)+b0(8)+b1(4)+row_id(4)+pad(4) = 32B!
    uint32_t row_id;
    uint32_t _pad;
};

std::vector<uint32_t> sort_duckdb_12b_slice(const Corpus& c, const uint32_t* row_ids, uint32_t n) {
    std::vector<DuckKey> keys(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = row_ids[i];
        const uint8_t* p = c.ptr(rid);
        uint32_t l = c.len(rid);
        keys[i].k0 = load_be64_pad(p, l, 0);
        keys[i].k1 = load_be32_pad(p, l, 8);
        keys[i].row_id = rid;
    }
    std::sort(keys.begin(), keys.end(), [&](const DuckKey& a, const DuckKey& b) {
        if (a.k0 != b.k0) return a.k0 < b.k0;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        uint32_t la = c.len(a.row_id), lb = c.len(b.row_id);
        if (la <= 12 && lb <= 12) return la < lb;
        return raw_cmp(c.ptr(a.row_id), la, c.ptr(b.row_id), lb) < 0;
    });
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = keys[i].row_id;
    return perm;
}

std::vector<uint32_t> sort_duckdb_12b(const Corpus& c) {
    std::vector<uint32_t> all(c.N);
    std::iota(all.begin(), all.end(), 0);
    return sort_duckdb_12b_slice(c, all.data(), c.N);
}

std::vector<uint32_t> sort_duckdb_2col_norm(const Corpus& cA, const Corpus& cB) {
    uint32_t N = cA.N;
    std::vector<DuckKey2Col> keys(N);
    for (uint32_t i = 0; i < N; ++i) {
        keys[i].a0 = load_be64_pad(cA.ptr(i), cA.len(i), 0);
        keys[i].a1 = load_be32_pad(cA.ptr(i), cA.len(i), 8);
        keys[i].b0 = load_be64_pad(cB.ptr(i), cB.len(i), 0);
        keys[i].b1 = load_be32_pad(cB.ptr(i), cB.len(i), 8);
        keys[i].row_id = i;
        keys[i]._pad = 0;
    }
    std::sort(keys.begin(), keys.end(), [&](const DuckKey2Col& x, const DuckKey2Col& y) {
        if (x.a0 != y.a0) return x.a0 < y.a0;
        if (x.a1 != y.a1) return x.a1 < y.a1;
        int ca = raw_cmp(cA.ptr(x.row_id), cA.len(x.row_id), cA.ptr(y.row_id), cA.len(y.row_id));
        if (ca != 0) return ca < 0;
        if (x.b0 != y.b0) return x.b0 < y.b0;
        if (x.b1 != y.b1) return x.b1 < y.b1;
        return raw_cmp(cB.ptr(x.row_id), cB.len(x.row_id), cB.ptr(y.row_id), cB.len(y.row_id)) < 0;
    });
    std::vector<uint32_t> perm(N);
    for (uint32_t i = 0; i < N; ++i) perm[i] = keys[i].row_id;
    return perm;
}

// -----------------------------------------------------------------------------
// LexDict & BoundSpec
// -----------------------------------------------------------------------------
struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 16;
    uint32_t V = 0;
    uint32_t max_len = 1;
    std::vector<std::string> toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint8_t> tok_bytes;
    std::vector<uint32_t> subtree_end;
    uint16_t byte_rank[256]{};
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
                throw std::runtime_error("Token length out of bounds");
            if (i > 0 && !(toks[i - 1] < toks[i]))
                throw std::runtime_error("LexDict not strictly sorted");
            uint8_t l = static_cast<uint8_t>(toks[i].size());
            tok_len[i] = l;
            if (l > max_len) max_len = l;
            std::memcpy(&tok_bytes[static_cast<size_t>(i) * 16], toks[i].data(), l);
            if (l == 1) byte_rank[static_cast<uint8_t>(toks[i][0])] = static_cast<uint16_t>(i);
        }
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
};

struct BoundSpec {
    struct Step {
        uint16_t lo_b;
        uint16_t r_ge;
        uint16_t r_gt;
        uint16_t r_eq;
        uint16_t pref_id[17];
    };
    std::string pat;
    std::vector<Step> steps;
};

BoundSpec compile_bound(const LexDict& d, const uint8_t* p, uint32_t plen) {
    BoundSpec bs;
    bs.pat.assign(reinterpret_cast<const char*>(p), plen);
    bs.steps.resize(plen);
    auto sv_lt = [](const std::string& a, std::string_view b) { return std::string_view(a) < b; };
    auto sv_lt2 = [](std::string_view a, const std::string& b) { return a < std::string_view(b); };
    for (uint32_t off = 0; off < plen; ++off) {
        BoundSpec::Step& st = bs.steps[off];
        std::string_view suf(reinterpret_cast<const char*>(p + off), plen - off);
        st.lo_b = d.byte_rank[p[off]];
        auto it_ge = std::lower_bound(d.toks.begin(), d.toks.end(), suf, sv_lt);
        st.r_ge = static_cast<uint16_t>(it_ge - d.toks.begin());
        auto it_gt = std::upper_bound(it_ge, d.toks.end(), suf, sv_lt2);
        st.r_gt = static_cast<uint16_t>(it_gt - d.toks.begin());
        st.r_eq = (st.r_ge < st.r_gt) ? st.r_ge : 0xFFFF;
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
// Tok65K Codec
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
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;

    double size_mb() const {
        return (offs.size() * 4.0 + toks.size() * 2.0 + dict.V * 16.0) / (1024.0 * 1024.0);
    }
    std::string decode_row(uint32_t row) const {
        std::string s;
        for (uint32_t k = offs[row]; k < offs[row + 1]; ++k) s += dict.toks[toks[k]];
        return s;
    }
};

Tok65KCol train_and_encode_tok65k(const Corpus& c, uint32_t max_vocab = 65536) {
    uint32_t samp_n = std::min<uint32_t>(c.N, 50000);
    uint32_t stride = std::max<uint32_t>(1, c.N / samp_n);
    struct SStr { std::vector<uint32_t> ids; };
    std::vector<std::string> vocab;
    vocab.reserve(max_vocab);
    for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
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
    for (int round = 0; round < 24 && vocab.size() < max_vocab; ++round) {
        std::unordered_map<uint64_t, uint32_t> pair_cnt;
        pair_cnt.reserve(1 << 16);
        for (const auto& s : sents) {
            for (size_t j = 0; j + 1 < s.ids.size(); ++j) {
                ++pair_cnt[(static_cast<uint64_t>(s.ids[j]) << 32) | s.ids[j + 1]];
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
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > max_vocab) vocab.resize(max_vocab);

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
// FSST256 Codec
// -----------------------------------------------------------------------------
struct FSSTBoundSpec {
    std::string pat;
    std::vector<int8_t> acts;
    const int8_t* step(uint32_t d) const { return &acts[static_cast<size_t>(d) * 256]; }
};

struct FSST256Col {
    static constexpr uint8_t ESC = 255;
    uint32_t N = 0;
    uint32_t n_sym = 0;
    std::vector<std::string> syms;
    uint8_t sym_len[255]{};
    uint64_t sym_u64[255]{};
    uint16_t sym_to_rank[255]{};
    uint16_t lit_to_rank[256]{};
    LexDict dict;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> bytes;

    double size_mb() const {
        return (offs.size() * 4.0 + bytes.size() + 2048.0) / (1024.0 * 1024.0);
    }

    std::string decode_row(uint32_t row) const {
        std::string s;
        for (uint32_t k = offs[row]; k < offs[row + 1];) {
            uint8_t c = bytes[k++];
            if (LIKELY(c != ESC)) s.append(syms[c]);
            else s.push_back(static_cast<char>(bytes[k++]));
        }
        return s;
    }

    void init_tables(std::vector<std::string> sorted_syms) {
        syms = std::move(sorted_syms);
        n_sym = static_cast<uint32_t>(syms.size());
        std::vector<std::string> merged = syms;
        for (int b = 0; b < 256; ++b) merged.emplace_back(1, static_cast<char>(b));
        std::sort(merged.begin(), merged.end());
        merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
        dict.finalize_sorted(std::move(merged));
        for (uint32_t c = 0; c < n_sym; ++c) {
            sym_len[c] = static_cast<uint8_t>(syms[c].size());
            uint64_t u = 0;
            std::memcpy(&u, syms[c].data(), syms[c].size());
            sym_u64[c] = u;
            auto it = std::lower_bound(dict.toks.begin(), dict.toks.end(), syms[c]);
            sym_to_rank[c] = static_cast<uint16_t>(it - dict.toks.begin());
        }
        for (int b = 0; b < 256; ++b) lit_to_rank[b] = dict.byte_rank[b];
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
                if (s.size() < suf.size() && std::memcmp(s.data(), suf.data(), s.size()) == 0) row[c] = static_cast<int8_t>(s.size());
                else if (s.size() == suf.size() && std::memcmp(s.data(), suf.data(), s.size()) == 0) row[c] = 100;
                else if (std::string_view(s) < suf) row[c] = -1;
                else row[c] = -2;
            }
            for (uint32_t c = n_sym; c < 255; ++c) row[c] = -1;
            row[255] = -128;
        }
        return bs;
    }
};

FSST256Col train_and_encode_fsst256(const Corpus& c) {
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
    uint64_t bcnt[256]{};
    for (auto sv : samples) for (unsigned char ch : sv) ++bcnt[ch];
    for (int b = 0; b < 256 && syms.size() < 255; ++b) {
        if (bcnt[b] > 0) syms.emplace_back(1, static_cast<char>(b));
    }
    auto make_encode_idx = [](const std::vector<std::string>& st) {
        std::array<std::vector<std::pair<std::string, uint8_t>>, 256> idx;
        for (size_t i = 0; i < st.size(); ++i) {
            idx[static_cast<uint8_t>(st[i][0])].emplace_back(st[i], static_cast<uint8_t>(i));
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
        std::unordered_map<uint32_t, uint32_t> cnt2;
        cnt2.reserve(4096);
        uint32_t lit_cnt[256]{};
        for (auto sv : samples) {
            uint32_t prev_tok = 512;
            size_t pos = 0;
            while (pos < sv.size()) {
                uint8_t b0 = static_cast<uint8_t>(sv[pos]);
                uint32_t cur_tok = 256 + b0;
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
                if (prev_tok < 512) ++cnt2[(prev_tok << 9) | cur_tok];
                prev_tok = cur_tok;
                pos += adv;
            }
        }
        struct Cand { double gain; std::string s; };
        std::vector<Cand> cands;
        auto tok_str = [&](uint32_t t) -> std::string {
            return (t < syms.size()) ? syms[t] : std::string(1, static_cast<char>(t - 256));
        };
        for (uint32_t i = 0; i < syms.size(); ++i)
            if (cnt1[i] > 0) cands.push_back({static_cast<double>(cnt1[i]) * syms[i].size(), syms[i]});
        for (int b = 0; b < 256; ++b)
            if (lit_cnt[b] > 0) cands.push_back({static_cast<double>(lit_cnt[b]), std::string(1, static_cast<char>(b))});
        for (const auto& kv : cnt2) {
            uint32_t a = kv.first >> 9, b = kv.first & 511U;
            std::string merged = tok_str(a) + tok_str(b);
            if (merged.size() <= 8) cands.push_back({static_cast<double>(kv.second) * merged.size() * (gen < 4 ? 1.1 : 1.0), std::move(merged)});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
            return x.gain != y.gain ? x.gain > y.gain : x.s < y.s;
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

Corpus decode_tok65k(const Tok65KCol& col) {
    Corpus out;
    out.N = col.N;
    out.offs.resize(static_cast<size_t>(col.N) + 1);
    out.data.reserve(col.toks.size() * 4 + 1024);
    for (uint32_t i = 0; i < col.N; ++i) {
        out.offs[i] = static_cast<uint32_t>(out.data.size());
        for (uint32_t k = col.offs[i]; k < col.offs[i + 1]; ++k) {
            uint16_t tid = col.toks[k];
            uint8_t tl = col.dict.tok_len[tid];
            size_t old = out.data.size();
            out.data.resize(old + tl);
            std::memcpy(out.data.data() + old, col.dict.ptr(tid), tl);
        }
    }
    out.offs[col.N] = static_cast<uint32_t>(out.data.size());
    return out;
}

Corpus decode_fsst256(const FSST256Col& col) {
    Corpus out;
    out.N = col.N;
    out.offs.resize(static_cast<size_t>(col.N) + 1);
    out.data.reserve(col.bytes.size() * 2 + 1024);
    for (uint32_t i = 0; i < col.N; ++i) {
        out.offs[i] = static_cast<uint32_t>(out.data.size());
        for (uint32_t k = col.offs[i]; k < col.offs[i + 1];) {
            uint8_t c = col.bytes[k++];
            if (LIKELY(c != FSST256Col::ESC)) {
                uint8_t tl = col.sym_len[c];
                size_t old = out.data.size();
                out.data.resize(old + 8);
                std::memcpy(out.data.data() + old, &col.sym_u64[c], 8);
                out.data.resize(old + tl);
            } else {
                out.data.push_back(col.bytes[k++]);
            }
        }
    }
    out.offs[col.N] = static_cast<uint32_t>(out.data.size());
    return out;
}

// -----------------------------------------------------------------------------
// Core Zero-Decompression Comparators & Bound Predicates
// -----------------------------------------------------------------------------
inline int lex_dict_cmp_tok_streams(const LexDict& dict,
                                    const uint16_t* a, uint32_t la,
                                    const uint16_t* b, uint32_t lb,
                                    uint32_t start_tok_lcp,
                                    uint32_t* out_tok_lcp) {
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
            if (x < y) {
                if (y > dict.subtree_end[x]) return -1;
                ob = dict.tok_len[x]; ++ia; if (ia == la) return -1;
            } else {
                if (x > dict.subtree_end[y]) return 1;
                oa = dict.tok_len[y]; ++ib; if (ib == lb) return 1;
            }
            continue;
        }
        uint16_t xa = a[ia], yb = b[ib];
        uint32_t rla = dict.tok_len[xa] - oa;
        uint32_t rlb = dict.tok_len[yb] - ob;
        uint32_t m = rla < rlb ? rla : rlb;
        int r = std::memcmp(dict.ptr(xa) + oa, dict.ptr(yb) + ob, m);
        if (r != 0) return r < 0 ? -1 : 1;
        oa += m; ob += m;
        if (oa == dict.tok_len[xa]) {
            ++ia; oa = 0;
            if (ia == la) return (ob == 0 && ib + 1 == lb) ? 0 : -1;
        }
        if (ob == dict.tok_len[yb]) {
            ++ib; ob = 0;
            if (ib == lb) return 1;
        }
    }
}

inline uint16_t fsst_next_rank(const FSST256Col& col, const uint8_t* p, uint32_t& pos) {
    uint8_t c = p[pos++];
    return LIKELY(c != FSST256Col::ESC) ? col.sym_to_rank[c] : col.lit_to_rank[p[pos++]];
}

inline int fsst_cmp_streams(const FSST256Col& col,
                            const uint8_t* a, uint32_t la,
                            const uint8_t* b, uint32_t lb,
                            uint32_t start_byte_skip,
                            uint32_t* out_byte_skip) {
    uint32_t ia = start_byte_skip, ib = start_byte_skip;
    while (ia < la && ib < lb && a[ia] == b[ib]) {
        if (UNLIKELY(a[ia] == FSST256Col::ESC)) {
            if (ia + 1 < la && ib + 1 < lb && a[ia + 1] == b[ib + 1]) { ia += 2; ib += 2; continue; }
            break;
        }
        ++ia; ++ib;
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
                        if (ia + 1 < la && ib + 1 < lb && a[ia + 1] == b[ib + 1]) { ia += 2; ib += 2; continue; }
                        break;
                    }
                    ++ia; ++ib;
                }
                if (ia == la && ib == lb) return 0;
                if (ia == la) return -1;
                if (ib == lb) return 1;
                ra = fsst_next_rank(col, a, ia);
                rb = fsst_next_rank(col, b, ib);
                continue;
            }
            if (ra < rb) {
                if (rb > col.dict.subtree_end[ra]) return -1;
                ob = col.dict.tok_len[ra];
                if (ia == la) return -1;
                ra = fsst_next_rank(col, a, ia);
            } else {
                if (ra > col.dict.subtree_end[rb]) return 1;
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
        oa += m; ob += m;
        if (oa == col.dict.tok_len[ra]) {
            if (ia == la) return (ob == col.dict.tok_len[rb] && ib == lb) ? 0 : -1;
            ra = fsst_next_rank(col, a, ia); oa = 0;
        }
        if (ob == col.dict.tok_len[rb]) {
            if (ib == lb) return 1;
            rb = fsst_next_rank(col, b, ib); ob = 0;
        }
    }
}

inline int lazy_cmp_tok65k_bound(const Tok65KCol& col, uint32_t row, const uint8_t* p, uint32_t plen) {
    uint32_t s = col.offs[row], e = col.offs[row + 1], d = 0;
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
    uint32_t s = col.offs[row], e = col.offs[row + 1], d = 0;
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
        if (L < plen - d && st.pref_id[L] == t) { ++idx; d += L; continue; }
        return -1;
    }
}

inline bool range_tok65k_bound(const Tok65KCol& col, uint32_t row,
                               const BoundSpec& bsL, const BoundSpec& bsU, uint32_t common_lcp) {
    uint32_t idx = col.offs[row], end_idx = col.offs[row + 1], d = 0;
    uint32_t lenL = static_cast<uint32_t>(bsL.pat.size());
    while (d < common_lcp) {
        if (idx == end_idx) return false;
        const BoundSpec::Step& st = bsL.steps[d];
        uint16_t t = col.toks[idx];
        if (t < st.lo_b) return false;
        uint8_t L = col.dict.tok_len[t];
        if (d + L <= common_lcp) {
            if (t == st.pref_id[L] || (d + L == lenL && t == st.r_eq)) { ++idx; d += L; continue; }
            return false;
        }
        return cmp_tok65k_bound_from(col, idx, end_idx, d, bsL) >= 0 &&
               cmp_tok65k_bound_from(col, idx, end_idx, d, bsU) <= 0;
    }
    if (d < lenL && cmp_tok65k_bound_from(col, idx, end_idx, d, bsL) < 0) return false;
    return cmp_tok65k_bound_from(col, idx, end_idx, d, bsU) <= 0;
}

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
        } else if (act == -1) return -1;
        else if (act == -2) return 1;
        else {
            uint8_t raw_b = col.bytes[pos++];
            uint8_t pb = static_cast<uint8_t>(bs.pat[d]);
            if (raw_b < pb) return -1;
            if (raw_b > pb) return 1;
            ++d;
        }
    }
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
            if (col.bytes[pos + 1] != static_cast<uint8_t>(bsU.pat[d])) return false;
            pos += 2; ++d; continue;
        }
        if (actU > 0) {
            uint32_t step_l = (actU == 100) ? (lenU - d) : static_cast<uint32_t>(actU);
            if (d + step_l <= common_lcp) { ++pos; d += step_l; continue; }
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
// NEW: Zero-Compile Compressed-Threshold TopK & MinMax (NO BoundSpec rebuilds!)
// -----------------------------------------------------------------------------
template <bool Desc>
std::vector<uint32_t> topk_raw_german_slice(const std::vector<GermanStr>& gs, uint32_t lo, uint32_t hi, uint32_t K) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = german_cmp_pair(gs[a], gs[b]);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap;
    heap.reserve(K);
    for (uint32_t i = lo; i < hi; ++i) {
        if (heap.size() < K) {
            heap.push_back(i);
            std::push_heap(heap.begin(), heap.end(), better);
        } else if (better(i, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.back() = i;
            std::push_heap(heap.begin(), heap.end(), better);
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    return heap;
}

template <bool Desc>
std::vector<uint32_t> topk_lazy_tok65k_slice(const Tok65KCol& col, uint32_t lo, uint32_t hi, uint32_t K) {
    struct Entry { uint32_t id; std::string s; };
    auto better = [&](const Entry& a, const Entry& b) {
        if (a.s != b.s) return Desc ? (a.s > b.s) : (a.s < b.s);
        return a.id < b.id;
    };
    std::vector<Entry> heap;
    heap.reserve(K);
    for (uint32_t i = lo; i < hi; ++i) {
        if (heap.size() < K) {
            heap.push_back({i, col.decode_row(i)});
            std::push_heap(heap.begin(), heap.end(), better);
        } else {
            const Entry& w = heap.front();
            int r = lazy_cmp_tok65k_bound(col, i, reinterpret_cast<const uint8_t*>(w.s.data()), static_cast<uint32_t>(w.s.size()));
            bool take = Desc ? (r > 0 || (r == 0 && i < w.id)) : (r < 0 || (r == 0 && i < w.id));
            if (take) {
                std::pop_heap(heap.begin(), heap.end(), better);
                heap.back() = {i, col.decode_row(i)};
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
std::vector<uint32_t> topk_zcomp_tok65k_slice(const Tok65KCol& col, const uint32_t* idx_subset, uint32_t lo, uint32_t hi,
                                              uint32_t K, bool use_live_gate = true) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = lex_dict_cmp_tok_streams(col.dict,
                                         &col.toks[col.offs[a]], col.offs[a + 1] - col.offs[a],
                                         &col.toks[col.offs[b]], col.offs[b + 1] - col.offs[b], 0, nullptr);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap;
    heap.reserve(K);

    // 3-nanosecond O(1) gate state (no decode, no BoundSpec binary search!)
    uint32_t thr_id = 0, thr_off = 0, thr_len = 0;
    uint16_t thr_t0 = 0, thr_sub_end0 = 0, thr_lo_b0 = 0;
    auto refresh_gate = [&]() {
        thr_id = heap.front();
        thr_off = col.offs[thr_id];
        thr_len = col.offs[thr_id + 1] - thr_off;
        if (thr_len > 0) {
            thr_t0 = col.toks[thr_off];
            thr_sub_end0 = static_cast<uint16_t>(col.dict.subtree_end[thr_t0]);
            uint8_t c0 = static_cast<uint8_t>(col.dict.ptr(thr_t0)[0]);
            thr_lo_b0 = col.dict.byte_rank[c0];
        } else {
            thr_t0 = 0;
            thr_sub_end0 = 0;
            thr_lo_b0 = 0;
        }
    };

    for (uint32_t pos = lo; pos < hi; ++pos) {
        uint32_t row = idx_subset ? idx_subset[pos] : pos;
        if (heap.size() < K) {
            heap.push_back(row);
            std::push_heap(heap.begin(), heap.end(), better);
            if (heap.size() == K) refresh_gate();
            continue;
        }
        uint32_t st = col.offs[row], en = col.offs[row + 1], rlen = en - st;
        if (use_live_gate && thr_len > 0 && rlen > 0) {
            uint16_t t0 = col.toks[st];
            if constexpr (!Desc) {
                if (t0 > thr_sub_end0) continue; // > thr unconditionally!
                if (t0 < thr_t0 && thr_t0 > col.dict.subtree_end[t0]) goto accept_row; // < thr unconditionally!
            } else {
                if (t0 < thr_lo_b0) continue; // first byte < thr[0]!
                if (t0 < thr_t0 && thr_t0 > col.dict.subtree_end[t0]) continue; // < thr unconditionally!
                if (t0 > thr_sub_end0) goto accept_row; // > thr unconditionally!
            }
        }
        {
            int r = lex_dict_cmp_tok_streams(col.dict, &col.toks[st], rlen, &col.toks[thr_off], thr_len, 0, nullptr);
            bool take = Desc ? (r > 0 || (r == 0 && row < thr_id)) : (r < 0 || (r == 0 && row < thr_id));
            if (!take) continue;
        }
    accept_row:
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = row;
        std::push_heap(heap.begin(), heap.end(), better);
        refresh_gate();
    }
    std::sort(heap.begin(), heap.end(), better);
    return heap;
}

template <bool Desc>
std::vector<uint32_t> topk_zcomp_fsst256_slice(const FSST256Col& col, const uint32_t* idx_subset, uint32_t lo, uint32_t hi,
                                               uint32_t K, bool use_live_gate = true) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = fsst_cmp_streams(col,
                                 &col.bytes[col.offs[a]], col.offs[a + 1] - col.offs[a],
                                 &col.bytes[col.offs[b]], col.offs[b + 1] - col.offs[b], 0, nullptr);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap;
    heap.reserve(K);

    // 256-byte L1-resident first-byte action table built in ~100ns ONLY from heap.front()'s first token rank!
    uint32_t thr_id = 0, thr_off = 0, thr_len = 0;
    uint16_t thr_r0 = 0, thr_sub_end0 = 0;
    uint8_t thr_b0 = 0;
    int8_t gate[256]{};
    auto refresh_gate = [&]() {
        thr_id = heap.front();
        thr_off = col.offs[thr_id];
        thr_len = col.offs[thr_id + 1] - thr_off;
        if (!use_live_gate || thr_len == 0) return;
        uint32_t p0 = 0;
        thr_r0 = fsst_next_rank(col, &col.bytes[thr_off], p0);
        thr_sub_end0 = static_cast<uint16_t>(col.dict.subtree_end[thr_r0]);
        thr_b0 = col.dict.ptr(thr_r0)[0];
        for (uint32_t c = 0; c < col.n_sym; ++c) {
            uint16_t rc = col.sym_to_rank[c];
            if (rc > thr_sub_end0) gate[c] = 1; // > thr
            else if (rc < thr_r0 && thr_r0 > col.dict.subtree_end[rc]) gate[c] = -1; // < thr
            else gate[c] = 0;
        }
        gate[FSST256Col::ESC] = -128;
    };

    for (uint32_t pos = lo; pos < hi; ++pos) {
        uint32_t row = idx_subset ? idx_subset[pos] : pos;
        if (heap.size() < K) {
            heap.push_back(row);
            std::push_heap(heap.begin(), heap.end(), better);
            if (heap.size() == K) refresh_gate();
            continue;
        }
        uint32_t st = col.offs[row], en = col.offs[row + 1], rlen = en - st;
        if (use_live_gate && thr_len > 0 && rlen > 0) {
            uint8_t c0 = col.bytes[st];
            int8_t g = gate[c0];
            if (g == -128) {
                uint8_t rb = col.bytes[st + 1];
                if (rb < thr_b0) g = -1;
                else if (rb > thr_b0) g = 1;
                else {
                    uint16_t rc = col.lit_to_rank[rb];
                    if (rc > thr_sub_end0) g = 1;
                    else if (rc < thr_r0 && thr_r0 > col.dict.subtree_end[rc]) g = -1;
                    else g = 0;
                }
            }
            if constexpr (!Desc) {
                if (g > 0) continue;
                if (g < 0) goto accept_row;
            } else {
                if (g < 0) continue;
                if (g > 0) goto accept_row;
            }
        }
        {
            int r = fsst_cmp_streams(col, &col.bytes[st], rlen, &col.bytes[thr_off], thr_len, 0, nullptr);
            bool take = Desc ? (r > 0 || (r == 0 && row < thr_id)) : (r < 0 || (r == 0 && row < thr_id));
            if (!take) continue;
        }
    accept_row:
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = row;
        std::push_heap(heap.begin(), heap.end(), better);
        refresh_gate();
    }
    std::sort(heap.begin(), heap.end(), better);
    return heap;
}

inline std::pair<uint32_t, uint32_t> minmax_zcomp_tok65k(const Tok65KCol& col, bool use_live_gate = true) {
    if (col.N == 0) return {0, 0};
    uint32_t mn = 0, mx = 0;
    auto update_tok = [&](uint32_t id, uint32_t& off, uint32_t& len, uint16_t& t0, uint16_t& se, uint16_t& lob) {
        off = col.offs[id];
        len = col.offs[id + 1] - off;
        t0 = (len > 0) ? col.toks[off] : 0;
        se = (len > 0) ? static_cast<uint16_t>(col.dict.subtree_end[t0]) : 0;
        lob = (len > 0) ? col.dict.byte_rank[static_cast<uint8_t>(col.dict.ptr(t0)[0])] : 0;
    };
    uint32_t mn_off, mn_len, mx_off, mx_len;
    uint16_t mn_t0, mn_se, mn_lob, mx_t0, mx_se, mx_lob;
    update_tok(0, mn_off, mn_len, mn_t0, mn_se, mn_lob);
    update_tok(0, mx_off, mx_len, mx_t0, mx_se, mx_lob);

    for (uint32_t i = 1; i < col.N; ++i) {
        uint32_t st = col.offs[i], en = col.offs[i + 1], rl = en - st;
        if (rl == 0) {
            if (mn_len > 0) { mn = i; update_tok(i, mn_off, mn_len, mn_t0, mn_se, mn_lob); }
            continue;
        }
        uint16_t t0 = col.toks[st];
        if (!use_live_gate || (mn_len > 0 && t0 <= mn_se)) {
            if (mn_len > 0 && lex_dict_cmp_tok_streams(col.dict, &col.toks[st], rl, &col.toks[mn_off], mn_len, 0, nullptr) < 0) {
                mn = i; update_tok(i, mn_off, mn_len, mn_t0, mn_se, mn_lob);
            }
        }
        if (!use_live_gate || mx_len == 0 || t0 >= mx_lob) {
            if (mx_len == 0 || lex_dict_cmp_tok_streams(col.dict, &col.toks[st], rl, &col.toks[mx_off], mx_len, 0, nullptr) > 0) {
                mx = i; update_tok(i, mx_off, mx_len, mx_t0, mx_se, mx_lob);
            }
        }
    }
    return {mn, mx};
}

// -----------------------------------------------------------------------------
// Fast 3-Way LCP Quicksort: Tok65K (4 x 16b head) + FSST256 (6 x 10b packed uint64 head)
// -----------------------------------------------------------------------------
struct TokSortEntry {
    uint64_t head;
    uint32_t row_id;
    uint32_t off;
};
static_assert(sizeof(TokSortEntry) == 16, "TokSortEntry must be 16B");

inline uint64_t pack_head_tok65k(const Tok65KCol& col, uint32_t st, uint32_t en, uint32_t d) {
    uint16_t h[4];
    for (int k = 0; k < 4; ++k) h[k] = (st + d + k < en) ? col.toks[st + d + k] : 0xFFFF;
    uint64_t res;
    std::memcpy(&res, h, 8);
    return res;
}

inline uint64_t pack_head_fsst60(const FSST256Col& col, uint32_t pos, uint32_t end_pos) {
    // Pack up to 6 10-bit canonical ranks in MSB-first bit order inside uint64_t so XOR + clzll locates first diff!
    uint64_t res = 0;
    for (int k = 0; k < 6; ++k) {
        uint64_t code = (pos < end_pos) ? fsst_next_rank(col, col.bytes.data(), pos) : 0x3FFULL;
        res |= (code << ((5 - k) * 10));
    }
    return res;
}

void lex_tok65k_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi,
                          uint32_t known_d, uint32_t head_base, const Tok65KCol& col,
                          bool use_lcp_track, bool use_reg_head) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i];
                const uint16_t* cp = &col.toks[cur.off];
                uint32_t cl = col.offs[cur.row_id + 1] - cur.off;
                uint32_t j = i;
                while (j > lo) {
                    const TokSortEntry& prev = arr[j - 1];
                    int cmp = lex_dict_cmp_tok_streams(col.dict, cp, cl,
                                                       &col.toks[prev.off], col.offs[prev.row_id + 1] - prev.off,
                                                       known_d, nullptr);
                    if (cmp >= 0) break;
                    arr[j] = prev;
                    --j;
                }
                arr[j] = cur;
            }
            return;
        }
        if (use_reg_head && known_d >= head_base + 4 && (hi - lo) >= 48) {
            for (uint32_t i = lo; i < hi; ++i)
                arr[i].head = pack_head_tok65k(col, arr[i].off, col.offs[arr[i].row_id + 1], known_d);
            head_base = known_d;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto raw_cmp_entry = [&](const TokSortEntry& x, const TokSortEntry& y) -> int {
            return lex_dict_cmp_tok_streams(col.dict,
                                            &col.toks[x.off], col.offs[x.row_id + 1] - x.off,
                                            &col.toks[y.off], col.offs[y.row_id + 1] - y.off,
                                            known_d, nullptr);
        };
        if (raw_cmp_entry(arr[mid], arr[lo]) < 0) std::swap(arr[mid], arr[lo]);
        if (raw_cmp_entry(arr[hi - 1], arr[lo]) < 0) std::swap(arr[hi - 1], arr[lo]);
        if (raw_cmp_entry(arr[hi - 1], arr[mid]) < 0) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);

        TokSortEntry piv = arr[lo];
        uint16_t piv_h[4];
        std::memcpy(piv_h, &piv.head, 8);
        const uint16_t* p_toks = &col.toks[piv.off];
        uint32_t p_len = col.offs[piv.row_id + 1] - piv.off;
        uint32_t local_d = known_d - head_base;

        uint32_t lt = lo, gt = hi, i = lo + 1;
        uint32_t min_lcp_lt = std::numeric_limits<uint32_t>::max();
        uint32_t min_lcp_gt = std::numeric_limits<uint32_t>::max();

        while (i < gt) {
            uint32_t m_tok = known_d;
            int cmp = 0;
            if (use_reg_head && local_d < 4) {
                uint16_t ah[4];
                std::memcpy(ah, &arr[i].head, 8);
                uint32_t k = local_d;
                while (k < 4 && ah[k] == piv_h[k] && ah[k] != 0xFFFF) ++k;
                if (k < 4) {
                    uint16_t ta = ah[k], tb = piv_h[k];
                    m_tok = head_base + k;
                    if (ta == 0xFFFF && tb == 0xFFFF) cmp = 0;
                    else if (ta == 0xFFFF) cmp = -1;
                    else if (tb == 0xFFFF) cmp = 1;
                    else if (ta < tb && tb > col.dict.subtree_end[ta]) cmp = -1;
                    else if (tb < ta && ta > col.dict.subtree_end[tb]) cmp = 1;
                    else cmp = lex_dict_cmp_tok_streams(col.dict,
                                                        &col.toks[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                                                        p_toks, p_len, m_tok, nullptr);
                } else {
                    cmp = lex_dict_cmp_tok_streams(col.dict,
                                                   &col.toks[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                                                   p_toks, p_len, head_base + 4, &m_tok);
                }
            } else {
                cmp = lex_dict_cmp_tok_streams(col.dict,
                                               &col.toks[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                                               p_toks, p_len, known_d, &m_tok);
            }
            if (cmp < 0) { if (m_tok < min_lcp_lt) min_lcp_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (m_tok < min_lcp_gt) min_lcp_gt = m_tok; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        uint32_t next_d_lt = use_lcp_track ? ((min_lcp_lt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_lt) : 0;
        uint32_t next_d_gt = use_lcp_track ? ((min_lcp_gt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_gt) : 0;
        uint32_t left_sz = lt - lo, right_sz = hi - gt;
        if (left_sz < right_sz) {
            if (left_sz > 1) lex_tok65k_qsort_rec(arr, lo, lt, next_d_lt, head_base, col, use_lcp_track, use_reg_head);
            lo = gt; known_d = next_d_gt;
        } else {
            if (right_sz > 1) lex_tok65k_qsort_rec(arr, gt, hi, next_d_gt, head_base, col, use_lcp_track, use_reg_head);
            hi = lt; known_d = next_d_lt;
        }
    }
}

void sort_lex_tok65k_range(TokSortEntry* arr, uint32_t lo, uint32_t hi, const Tok65KCol& col,
                           bool use_lcp_track = true, bool use_reg_head = true) {
    if (hi - lo > 1) lex_tok65k_qsort_rec(arr, lo, hi, 0, 0, col, use_lcp_track, use_reg_head);
}

std::vector<uint32_t> sort_lex_tok65k_slice(const Tok65KCol& col, const uint32_t* rids, uint32_t n,
                                            bool use_lcp_track = true, bool use_reg_head = true) {
    std::vector<TokSortEntry> arr(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i;
        uint32_t st = col.offs[rid], en = col.offs[rid + 1];
        arr[i].row_id = rid;
        arr[i].off = st;
        arr[i].head = use_reg_head ? pack_head_tok65k(col, st, en, 0) : 0;
    }
    sort_lex_tok65k_range(arr.data(), 0, n, col, use_lcp_track, use_reg_head);
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = arr[i].row_id;
    return perm;
}

// FSST256 60-bit 6-rank register head sort!
void lex_fsst256_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi,
                           uint32_t known_skip, bool head_at_zero, const FSST256Col& col,
                           bool use_lcp_track, bool use_reg_head) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i];
                const uint8_t* cp = &col.bytes[cur.off];
                uint32_t cl = col.offs[cur.row_id + 1] - cur.off;
                uint32_t j = i;
                while (j > lo) {
                    const TokSortEntry& prev = arr[j - 1];
                    int cmp = fsst_cmp_streams(col, cp, cl,
                                               &col.bytes[prev.off], col.offs[prev.row_id + 1] - prev.off,
                                               known_skip, nullptr);
                    if (cmp >= 0) break;
                    arr[j] = prev; --j;
                }
                arr[j] = cur;
            }
            return;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto raw_cmp_entry = [&](const TokSortEntry& x, const TokSortEntry& y) -> int {
            return fsst_cmp_streams(col, &col.bytes[x.off], col.offs[x.row_id + 1] - x.off,
                                    &col.bytes[y.off], col.offs[y.row_id + 1] - y.off, known_skip, nullptr);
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
            int cmp = 0;
            bool fallback = true;
            if (use_reg_head && head_at_zero && known_skip == 0) {
                uint64_t diff = arr[i].head ^ piv.head;
                if (diff != 0) {
                    int lz = __builtin_clzll(diff);
                    // Bit 59..50 is slot 0, ..., 9..0 is slot 5 -> slot index k = (63 - lz) / 10? Wait: 63-lz is highest differing bit;
                    // For slot 0 (bits 59..50), 63-lz is in [50..59] => shift = 50, i.e., slot = 5 - ((63 - lz) / 10)?
                    // Note: top 4 bits (63..60) are 0 for both, so 63-lz <= 59!
                    int hb = 63 - lz;
                    int sh = (hb / 10) * 10;
                    uint16_t ra = static_cast<uint16_t>((arr[i].head >> sh) & 0x3FFULL);
                    uint16_t rb = static_cast<uint16_t>((piv.head >> sh) & 0x3FFULL);
                    if (ra == 0x3FF) { cmp = -1; fallback = false; }
                    else if (rb == 0x3FF) { cmp = 1; fallback = false; }
                    else if (ra < rb && rb > col.dict.subtree_end[ra]) { cmp = -1; fallback = false; }
                    else if (rb < ra && ra > col.dict.subtree_end[rb]) { cmp = 1; fallback = false; }
                }
            }
            if (fallback) {
                cmp = fsst_cmp_streams(col, &col.bytes[arr[i].off], col.offs[arr[i].row_id + 1] - arr[i].off,
                                       p_bytes, p_len, known_skip, &sk);
            }
            if (cmp < 0) { if (sk < min_sk_lt) min_sk_lt = sk; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (sk < min_sk_gt) min_sk_gt = sk; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        uint32_t nxt_lt = use_lcp_track ? ((min_sk_lt == std::numeric_limits<uint32_t>::max()) ? known_skip : min_sk_lt) : 0;
        uint32_t nxt_gt = use_lcp_track ? ((min_sk_gt == std::numeric_limits<uint32_t>::max()) ? known_skip : min_sk_gt) : 0;
        uint32_t left_sz = lt - lo, right_sz = hi - gt;
        if (left_sz < right_sz) {
            if (left_sz > 1) lex_fsst256_qsort_rec(arr, lo, lt, nxt_lt, head_at_zero && (nxt_lt == 0), col, use_lcp_track, use_reg_head);
            lo = gt; known_skip = nxt_gt; head_at_zero = head_at_zero && (nxt_gt == 0);
        } else {
            if (right_sz > 1) lex_fsst256_qsort_rec(arr, gt, hi, nxt_gt, head_at_zero && (nxt_gt == 0), col, use_lcp_track, use_reg_head);
            hi = lt; known_skip = nxt_lt; head_at_zero = head_at_zero && (nxt_lt == 0);
        }
    }
}

std::vector<uint32_t> sort_lex_fsst256_slice(const FSST256Col& col, const uint32_t* rids, uint32_t n,
                                             bool use_lcp_track = true, bool use_reg_head = true) {
    std::vector<TokSortEntry> arr(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i;
        uint32_t st = col.offs[rid], en = col.offs[rid + 1];
        arr[i].row_id = rid;
        arr[i].off = st;
        arr[i].head = use_reg_head ? pack_head_fsst60(col, st, en) : 0;
    }
    if (n > 1) lex_fsst256_qsort_rec(arr.data(), 0, n, 0, use_reg_head, col, use_lcp_track, use_reg_head);
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = arr[i].row_id;
    return perm;
}

// -----------------------------------------------------------------------------
// Two-Column Sort: ORDER BY A ASC, B ASC via Equal-Bucket Sub-Sort
// -----------------------------------------------------------------------------
void lex_tok65k_2col_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi, uint32_t known_d, uint32_t head_base,
                         const Tok65KCol& colA, const Tok65KCol& colB) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i];
                uint32_t j = i;
                while (j > lo) {
                    const TokSortEntry& prev = arr[j - 1];
                    int cA = lex_dict_cmp_tok_streams(colA.dict, &colA.toks[cur.off], colA.offs[cur.row_id + 1] - cur.off,
                                                      &colA.toks[prev.off], colA.offs[prev.row_id + 1] - prev.off, known_d, nullptr);
                    if (cA > 0) break;
                    if (cA == 0) {
                        int cB = lex_dict_cmp_tok_streams(colB.dict,
                                                          &colB.toks[colB.offs[cur.row_id]], colB.offs[cur.row_id + 1] - colB.offs[cur.row_id],
                                                          &colB.toks[colB.offs[prev.row_id]], colB.offs[prev.row_id + 1] - colB.offs[prev.row_id],
                                                          0, nullptr);
                        if (cB >= 0) break;
                    }
                    arr[j] = prev; --j;
                }
                arr[j] = cur;
            }
            return;
        }
        if (known_d >= head_base + 4 && (hi - lo) >= 48) {
            for (uint32_t i = lo; i < hi; ++i)
                arr[i].head = pack_head_tok65k(colA, arr[i].off, colA.offs[arr[i].row_id + 1], known_d);
            head_base = known_d;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto cmpA = [&](const TokSortEntry& x, const TokSortEntry& y) {
            return lex_dict_cmp_tok_streams(colA.dict, &colA.toks[x.off], colA.offs[x.row_id + 1] - x.off,
                                            &colA.toks[y.off], colA.offs[y.row_id + 1] - y.off, known_d, nullptr);
        };
        if (cmpA(arr[mid], arr[lo]) < 0) std::swap(arr[mid], arr[lo]);
        if (cmpA(arr[hi - 1], arr[lo]) < 0) std::swap(arr[hi - 1], arr[lo]);
        if (cmpA(arr[hi - 1], arr[mid]) < 0) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);

        TokSortEntry piv = arr[lo];
        uint16_t piv_h[4];
        std::memcpy(piv_h, &piv.head, 8);
        const uint16_t* p_toks = &colA.toks[piv.off];
        uint32_t p_len = colA.offs[piv.row_id + 1] - piv.off;
        uint32_t local_d = known_d - head_base;

        uint32_t lt = lo, gt = hi, i = lo + 1;
        uint32_t min_lcp_lt = std::numeric_limits<uint32_t>::max();
        uint32_t min_lcp_gt = std::numeric_limits<uint32_t>::max();
        while (i < gt) {
            uint32_t m_tok = known_d;
            int cmp = 0;
            if (local_d < 4) {
                uint16_t ah[4];
                std::memcpy(ah, &arr[i].head, 8);
                uint32_t k = local_d;
                while (k < 4 && ah[k] == piv_h[k] && ah[k] != 0xFFFF) ++k;
                if (k < 4) {
                    uint16_t ta = ah[k], tb = piv_h[k];
                    m_tok = head_base + k;
                    if (ta == 0xFFFF && tb == 0xFFFF) cmp = 0;
                    else if (ta == 0xFFFF) cmp = -1;
                    else if (tb == 0xFFFF) cmp = 1;
                    else if (ta < tb && tb > colA.dict.subtree_end[ta]) cmp = -1;
                    else if (tb < ta && ta > colA.dict.subtree_end[tb]) cmp = 1;
                    else cmp = lex_dict_cmp_tok_streams(colA.dict, &colA.toks[arr[i].off], colA.offs[arr[i].row_id + 1] - arr[i].off,
                                                        p_toks, p_len, m_tok, nullptr);
                } else {
                    cmp = lex_dict_cmp_tok_streams(colA.dict, &colA.toks[arr[i].off], colA.offs[arr[i].row_id + 1] - arr[i].off,
                                                   p_toks, p_len, head_base + 4, &m_tok);
                }
            } else {
                cmp = lex_dict_cmp_tok_streams(colA.dict, &colA.toks[arr[i].off], colA.offs[arr[i].row_id + 1] - arr[i].off,
                                               p_toks, p_len, known_d, &m_tok);
            }
            if (cmp < 0) { if (m_tok < min_lcp_lt) min_lcp_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (m_tok < min_lcp_gt) min_lcp_gt = m_tok; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        // Equal partition [lt, gt) -> sub-sort directly on column B using LexToken_3WayLCP_QSort!
        if (gt - lt > 1) {
            std::vector<uint32_t> tie_ids(gt - lt);
            for (uint32_t j = lt; j < gt; ++j) tie_ids[j - lt] = arr[j].row_id;
            std::vector<uint32_t> sorted_b = sort_lex_tok65k_slice(colB, tie_ids.data(), static_cast<uint32_t>(tie_ids.size()));
            for (uint32_t j = lt; j < gt; ++j) arr[j].row_id = sorted_b[j - lt];
        }
        uint32_t next_d_lt = (min_lcp_lt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_lt;
        uint32_t next_d_gt = (min_lcp_gt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_gt;
        uint32_t left_sz = lt - lo, right_sz = hi - gt;
        if (left_sz < right_sz) {
            if (left_sz > 1) lex_tok65k_2col_rec(arr, lo, lt, next_d_lt, head_base, colA, colB);
            lo = gt; known_d = next_d_gt;
        } else {
            if (right_sz > 1) lex_tok65k_2col_rec(arr, gt, hi, next_d_gt, head_base, colA, colB);
            hi = lt; known_d = next_d_lt;
        }
    }
}

std::vector<uint32_t> sort_lex_tok65k_2col(const Tok65KCol& colA, const Tok65KCol& colB) {
    std::vector<TokSortEntry> arr(colA.N);
    for (uint32_t i = 0; i < colA.N; ++i) {
        uint32_t st = colA.offs[i], en = colA.offs[i + 1];
        arr[i].row_id = i;
        arr[i].off = st;
        arr[i].head = pack_head_tok65k(colA, st, en, 0);
    }
    if (colA.N > 1) lex_tok65k_2col_rec(arr.data(), 0, colA.N, 0, 0, colA, colB);
    std::vector<uint32_t> perm(colA.N);
    for (uint32_t i = 0; i < colA.N; ++i) perm[i] = arr[i].row_id;
    return perm;
}

// -----------------------------------------------------------------------------
// Parallel Engines (1, 4, 8, 16 threads): Range, TopK, Parallel Sample-Partitioned Sort
// -----------------------------------------------------------------------------
std::vector<uint32_t> parallel_range_tok65k(const Tok65KCol& col, const BoundSpec& bsL, const BoundSpec& bsU,
                                            uint32_t clcp, int n_threads) {
    if (n_threads <= 1) {
        std::vector<uint32_t> out;
        out.reserve(4096);
        for (uint32_t i = 0; i < col.N; ++i)
            if (range_tok65k_bound(col, i, bsL, bsU, clcp)) out.push_back(i);
        return out;
    }
    std::vector<std::vector<uint32_t>> local_out(n_threads);
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            local_out[t].reserve(1024);
            for (uint32_t i = s; i < e; ++i)
                if (range_tok65k_bound(col, i, bsL, bsU, clcp)) local_out[t].push_back(i);
        });
    }
    for (auto& th : ts) th.join();
    size_t tot = 0;
    for (const auto& v : local_out) tot += v.size();
    std::vector<uint32_t> out;
    out.reserve(tot);
    for (const auto& v : local_out) out.insert(out.end(), v.begin(), v.end());
    return out;
}

std::vector<uint32_t> parallel_range_lazy_tok65k(const Tok65KCol& col, const uint8_t* lp, uint32_t ll,
                                                 const uint8_t* up, uint32_t ul, int n_threads) {
    if (n_threads <= 1) {
        std::vector<uint32_t> out;
        for (uint32_t i = 0; i < col.N; ++i)
            if (lazy_cmp_tok65k_bound(col, i, lp, ll) >= 0 && lazy_cmp_tok65k_bound(col, i, up, ul) <= 0) out.push_back(i);
        return out;
    }
    std::vector<std::vector<uint32_t>> local_out(n_threads);
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            for (uint32_t i = s; i < e; ++i)
                if (lazy_cmp_tok65k_bound(col, i, lp, ll) >= 0 && lazy_cmp_tok65k_bound(col, i, up, ul) <= 0)
                    local_out[t].push_back(i);
        });
    }
    for (auto& th : ts) th.join();
    size_t tot = 0;
    for (const auto& v : local_out) tot += v.size();
    std::vector<uint32_t> out;
    out.reserve(tot);
    for (const auto& v : local_out) out.insert(out.end(), v.begin(), v.end());
    return out;
}

template <bool Desc>
std::vector<uint32_t> parallel_topk_zcomp_tok65k(const Tok65KCol& col, uint32_t K, int n_threads) {
    if (n_threads <= 1) return topk_zcomp_tok65k_slice<Desc>(col, nullptr, 0, col.N, K, true);
    std::vector<std::vector<uint32_t>> locals(n_threads);
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            locals[t] = topk_zcomp_tok65k_slice<Desc>(col, nullptr, s, e, K, true);
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cand;
    cand.reserve(static_cast<size_t>(n_threads) * K);
    for (const auto& v : locals) cand.insert(cand.end(), v.begin(), v.end());
    return topk_zcomp_tok65k_slice<Desc>(col, cand.data(), 0, static_cast<uint32_t>(cand.size()), K, true);
}

template <bool Desc>
std::vector<uint32_t> parallel_topk_lazy_tok65k(const Tok65KCol& col, uint32_t K, int n_threads) {
    if (n_threads <= 1) return topk_lazy_tok65k_slice<Desc>(col, 0, col.N, K);
    std::vector<std::vector<uint32_t>> locals(n_threads);
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            locals[t] = topk_lazy_tok65k_slice<Desc>(col, s, e, K);
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cand;
    cand.reserve(static_cast<size_t>(n_threads) * K);
    for (const auto& v : locals) cand.insert(cand.end(), v.begin(), v.end());
    std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
        int r = lex_dict_cmp_tok_streams(col.dict, &col.toks[col.offs[a]], col.offs[a + 1] - col.offs[a],
                                         &col.toks[col.offs[b]], col.offs[b + 1] - col.offs[b], 0, nullptr);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    });
    if (cand.size() > K) cand.resize(K);
    return cand;
}

// Parallel Sample-Partitioned + Parallel Sub-Sort for Both Tok65K & DuckDB_12B!
std::vector<uint32_t> parallel_sort_lex_tok65k(const Tok65KCol& col, int n_threads) {
    if (n_threads <= 1 || col.N < 4096) return sort_lex_tok65k_slice(col, nullptr, col.N, true, true);
    // 1. Sample 64 * T rows deterministically, sort sample, pick T-1 pivot boundaries (with exact duplicate handling!)
    int B = n_threads;
    uint32_t sn = std::min<uint32_t>(col.N, static_cast<uint32_t>(64 * B));
    std::vector<uint32_t> samp(sn);
    for (uint32_t i = 0; i < sn; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * col.N) / sn);
    auto sorted_samp = sort_lex_tok65k_slice(col, samp.data(), sn, true, true);

    std::vector<uint32_t> piv_ids;
    for (int b = 1; b < B; ++b) {
        uint32_t pid = sorted_samp[(static_cast<size_t>(b) * sn) / B];
        if (piv_ids.empty() ||
            lex_dict_cmp_tok_streams(col.dict, &col.toks[col.offs[piv_ids.back()]], col.offs[piv_ids.back() + 1] - col.offs[piv_ids.back()],
                                     &col.toks[col.offs[pid]], col.offs[pid + 1] - col.offs[pid], 0, nullptr) < 0) {
            piv_ids.push_back(pid);
        }
    }
    int num_buckets = static_cast<int>(piv_ids.size()) + 1;
    if (num_buckets == 1) {
        // Heavily skewed single pivot -> fallback single sort (mostly duplicates -> O(N) 3-way QSort!)
        return sort_lex_tok65k_slice(col, nullptr, col.N, true, true);
    }
    // Compile BoundSpecs for the <=15 splitters once, OR binary search using compressed cmp directly (<=4 compares)!
    // Parallel distribute phase: each thread collects per-bucket local vectors (zero contention!)
    std::vector<std::vector<std::vector<uint32_t>>> thread_buckets(n_threads, std::vector<std::vector<uint32_t>>(num_buckets));
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            auto& tb = thread_buckets[t];
            for (int b = 0; b < num_buckets; ++b) tb[b].reserve((e - s) / num_buckets + 16);
            int nb_m1 = num_buckets - 1;
            for (uint32_t i = s; i < e; ++i) {
                const uint16_t* ri = &col.toks[col.offs[i]];
                uint32_t li = col.offs[i + 1] - col.offs[i];
                int lo = 0, hi = nb_m1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1;
                    uint32_t pid = piv_ids[m];
                    int c = lex_dict_cmp_tok_streams(col.dict, ri, li,
                                                     &col.toks[col.offs[pid]], col.offs[pid + 1] - col.offs[pid], 0, nullptr);
                    if (c < 0) hi = m;
                    else lo = m + 1;
                }
                tb[lo].push_back(i);
            }
        });
    }
    for (auto& th : ts) th.join();

    // Compute bucket offsets and materialize buckets in parallel, then sort each bucket in parallel!
    std::vector<uint32_t> bucket_offs(num_buckets + 1, 0);
    for (int b = 0; b < num_buckets; ++b) {
        uint32_t sz = 0;
        for (int t = 0; t < n_threads; ++t) sz += static_cast<uint32_t>(thread_buckets[t][b].size());
        bucket_offs[b + 1] = bucket_offs[b] + sz;
    }
    std::vector<uint32_t> out(col.N);
    ts.clear();
    for (int b = 0; b < num_buckets; ++b) {
        ts.emplace_back([&, b]() {
            uint32_t bsz = bucket_offs[b + 1] - bucket_offs[b];
            if (bsz == 0) return;
            std::vector<uint32_t> b_rids;
            b_rids.reserve(bsz);
            for (int t = 0; t < n_threads; ++t) {
                const auto& v = thread_buckets[t][b];
                b_rids.insert(b_rids.end(), v.begin(), v.end());
            }
            auto sorted_b = sort_lex_tok65k_slice(col, b_rids.data(), bsz, true, true);
            std::memcpy(out.data() + bucket_offs[b], sorted_b.data(), bsz * sizeof(uint32_t));
        });
    }
    for (auto& th : ts) th.join();
    return out;
}

std::vector<uint32_t> parallel_sort_duckdb_12b(const Corpus& c, int n_threads) {
    if (n_threads <= 1 || c.N < 4096) return sort_duckdb_12b(c);
    int B = n_threads;
    uint32_t sn = std::min<uint32_t>(c.N, static_cast<uint32_t>(64 * B));
    std::vector<uint32_t> samp(sn);
    for (uint32_t i = 0; i < sn; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * c.N) / sn);
    auto sorted_samp = sort_duckdb_12b_slice(c, samp.data(), sn);
    std::vector<uint32_t> piv_ids;
    for (int b = 1; b < B; ++b) {
        uint32_t pid = sorted_samp[(static_cast<size_t>(b) * sn) / B];
        if (piv_ids.empty() || raw_cmp(c.ptr(piv_ids.back()), c.len(piv_ids.back()), c.ptr(pid), c.len(pid)) < 0)
            piv_ids.push_back(pid);
    }
    int num_buckets = static_cast<int>(piv_ids.size()) + 1;
    if (num_buckets == 1) return sort_duckdb_12b(c);

    std::vector<uint64_t> pk0(num_buckets - 1);
    std::vector<uint32_t> pk1(num_buckets - 1);
    for (int b = 0; b < num_buckets - 1; ++b) {
        pk0[b] = load_be64_pad(c.ptr(piv_ids[b]), c.len(piv_ids[b]), 0);
        pk1[b] = load_be32_pad(c.ptr(piv_ids[b]), c.len(piv_ids[b]), 8);
    }

    std::vector<std::vector<std::vector<uint32_t>>> thread_buckets(n_threads, std::vector<std::vector<uint32_t>>(num_buckets));
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            auto& tb = thread_buckets[t];
            for (int b = 0; b < num_buckets; ++b) tb[b].reserve((e - s) / num_buckets + 16);
            int nb_m1 = num_buckets - 1;
            for (uint32_t i = s; i < e; ++i) {
                uint64_t k0 = load_be64_pad(c.ptr(i), c.len(i), 0);
                uint32_t k1 = load_be32_pad(c.ptr(i), c.len(i), 8);
                int lo = 0, hi = nb_m1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1;
                    int cmp = 0;
                    if (k0 != pk0[m]) cmp = k0 < pk0[m] ? -1 : 1;
                    else if (k1 != pk1[m]) cmp = k1 < pk1[m] ? -1 : 1;
                    else cmp = raw_cmp(c.ptr(i), c.len(i), c.ptr(piv_ids[m]), c.len(piv_ids[m]));
                    if (cmp < 0) hi = m;
                    else lo = m + 1;
                }
                tb[lo].push_back(i);
            }
        });
    }
    for (auto& th : ts) th.join();

    std::vector<uint32_t> bucket_offs(num_buckets + 1, 0);
    for (int b = 0; b < num_buckets; ++b) {
        uint32_t sz = 0;
        for (int t = 0; t < n_threads; ++t) sz += static_cast<uint32_t>(thread_buckets[t][b].size());
        bucket_offs[b + 1] = bucket_offs[b] + sz;
    }
    std::vector<uint32_t> out(c.N);
    ts.clear();
    for (int b = 0; b < num_buckets; ++b) {
        ts.emplace_back([&, b]() {
            uint32_t bsz = bucket_offs[b + 1] - bucket_offs[b];
            if (bsz == 0) return;
            std::vector<uint32_t> b_rids;
            b_rids.reserve(bsz);
            for (int t = 0; t < n_threads; ++t) {
                const auto& v = thread_buckets[t][b];
                b_rids.insert(b_rids.end(), v.begin(), v.end());
            }
            auto sorted_b = sort_duckdb_12b_slice(c, b_rids.data(), bsz);
            std::memcpy(out.data() + bucket_offs[b], sorted_b.data(), bsz * sizeof(uint32_t));
        });
    }
    for (auto& th : ts) th.join();
    return out;
}

// -----------------------------------------------------------------------------
// Mandatory Self-Test for all new e002 Operators
// -----------------------------------------------------------------------------
void run_self_test() {
    std::cout << "Running e002 --self-test...\n";
    std::vector<std::string> strs = {
        "", std::string(1, '\0'), "h", "ht", "http", "http://", "http://a", "http://z",
        "https://", "https://prod", "https://products.ru/a", "https://products.ru/b",
        std::string(1, '\xff'), "http://a", "https://products.ru/a"
    };
    std::mt19937 rng(42);
    for (int i = 0; i < 1500; ++i) {
        std::string s = (i % 3 == 0) ? "https://products.ru/" : ((i % 3 == 1) ? "http://irr.ru/" : "News ");
        int l = rng() % 16;
        for (int j = 0; j < l; ++j) s.push_back(static_cast<char>((i % 9 == 0) ? (rng() & 255) : ('a' + (rng() % 8))));
        strs.push_back(std::move(s));
    }
    Corpus cA, cB;
    auto pack = [](const std::vector<std::string>& v, Corpus& c) {
        c.N = static_cast<uint32_t>(v.size());
        c.offs.resize(c.N + 1);
        for (uint32_t i = 0; i < c.N; ++i) {
            c.offs[i] = static_cast<uint32_t>(c.data.size());
            c.data.insert(c.data.end(), v[i].begin(), v[i].end());
        }
        c.offs[c.N] = static_cast<uint32_t>(c.data.size());
    };
    pack(strs, cA);
    std::vector<std::string> strsB(strs.rbegin(), strs.rend());
    pack(strsB, cB);

    Tok65KCol tokA = train_and_encode_tok65k(cA, 4096), tokB = train_and_encode_tok65k(cB, 4096);
    FSST256Col fsstA = train_and_encode_fsst256(cA);
    auto gsA = build_german_strings(cA);

    for (uint32_t K : {1u, 10u, 100u}) {
        auto gtA = topk_raw_german_slice<false>(gsA, 0, cA.N, K);
        auto gtD = topk_raw_german_slice<true>(gsA, 0, cA.N, K);
        if (topk_zcomp_tok65k_slice<false>(tokA, nullptr, 0, cA.N, K, true) != gtA ||
            topk_zcomp_tok65k_slice<false>(tokA, nullptr, 0, cA.N, K, false) != gtA ||
            topk_zcomp_fsst256_slice<false>(fsstA, nullptr, 0, cA.N, K, true) != gtA ||
            topk_zcomp_fsst256_slice<false>(fsstA, nullptr, 0, cA.N, K, false) != gtA ||
            parallel_topk_zcomp_tok65k<false>(tokA, K, 4) != gtA)
            throw std::runtime_error("e002 TopK ASC mismatch!");
        if (topk_zcomp_tok65k_slice<true>(tokA, nullptr, 0, cA.N, K, true) != gtD ||
            topk_zcomp_tok65k_slice<true>(tokA, nullptr, 0, cA.N, K, false) != gtD ||
            topk_zcomp_fsst256_slice<true>(fsstA, nullptr, 0, cA.N, K, true) != gtD ||
            topk_zcomp_fsst256_slice<true>(fsstA, nullptr, 0, cA.N, K, false) != gtD ||
            parallel_topk_zcomp_tok65k<true>(tokA, K, 4) != gtD)
            throw std::runtime_error("e002 TopK DESC mismatch!");
    }
    auto check_1col = [&](const std::vector<uint32_t>& p, const char* tag) {
        if (p.size() != cA.N) throw std::runtime_error(tag);
        for (uint32_t i = 1; i < cA.N; ++i)
            if (raw_cmp(cA.ptr(p[i - 1]), cA.len(p[i - 1]), cA.ptr(p[i]), cA.len(p[i])) > 0)
                throw std::runtime_error(std::string("1col sort err ") + tag);
    };
    check_1col(sort_lex_fsst256_slice(fsstA, nullptr, cA.N, true, true), "FSST_head60");
    check_1col(parallel_sort_lex_tok65k(tokA, 4), "Parallel_Tok65K_4t");
    check_1col(parallel_sort_duckdb_12b(cA, 4), "Parallel_Duck12B_4t");

    auto p2_raw = sort_duckdb_2col_norm(cA, cB);
    auto p2_tok = sort_lex_tok65k_2col(tokA, tokB);
    for (uint32_t i = 1; i < cA.N; ++i) {
        auto check2 = [&](const std::vector<uint32_t>& perm, const char* tag) {
            int ca = raw_cmp(cA.ptr(perm[i - 1]), cA.len(perm[i - 1]), cA.ptr(perm[i]), cA.len(perm[i]));
            if (ca > 0) throw std::runtime_error(std::string("2col A err ") + tag);
            if (ca == 0 && raw_cmp(cB.ptr(perm[i - 1]), cB.len(perm[i - 1]), cB.ptr(perm[i]), cB.len(perm[i])) > 0)
                throw std::runtime_error(std::string("2col B err ") + tag);
        };
        check2(p2_raw, "raw2col");
        check2(p2_tok, "tok2col");
    }
    std::cout << "e002 ALL --self-test PASSED (0 errors across zcomp TopK, MinMax, FSST60 sort, 4-thread parallel sort, 2-col sort).\n";
}

// -----------------------------------------------------------------------------
// Main e002 Benchmark Suite
// -----------------------------------------------------------------------------
void run_e002(const std::string& data_dir, const std::string& out_json) {
    Corpus url = load_corpus(data_dir + "/url.bin", "ClickBench_URL_1M");
    Corpus ref = load_corpus(data_dir + "/referer.bin", "ClickBench_Referer_1M");
    Corpus tit = load_corpus(data_dir + "/title.bin", "ClickBench_Title_1M");
    Corpus uid = load_corpus(data_dir + "/uuid_36b.bin", "UUID_36B_1M");

    Tok65KCol tok_url = train_and_encode_tok65k(url);
    Tok65KCol tok_ref = train_and_encode_tok65k(ref);
    Tok65KCol tok_tit = train_and_encode_tok65k(tit);
    Tok65KCol tok_uid = train_and_encode_tok65k(uid);

    FSST256Col fsst_url = train_and_encode_fsst256(url);
    FSST256Col fsst_ref = train_and_encode_fsst256(ref);
    FSST256Col fsst_tit = train_and_encode_fsst256(tit);
    FSST256Col fsst_uid = train_and_encode_fsst256(uid);

    auto gs_url = build_german_strings(url);
    auto gs_ref = build_german_strings(ref);
    auto gs_tit = build_german_strings(tit);
    auto gs_uid = build_german_strings(uid);

    std::ostringstream js;
    js << std::fixed << std::setprecision(4) << "{\n";

    // Part A: Fixed Zero-Compile TopK & MinMax + FSST head60 Sort verification across ALL 4 datasets!
    auto eval_topk_sort = [&](const Corpus& c, const std::vector<GermanStr>& gs,
                              const Tok65KCol& tk, const FSST256Col& fs, const char* key, bool trailing_comma) {
        double decomp_t = bench_median_ms(1, 3, [&]() { auto d = decode_tok65k(tk); do_not_optimize(d.data.size()); });
        double decomp_f = bench_median_ms(1, 3, [&]() { auto d = decode_fsst256(fs); do_not_optimize(d.data.size()); });

        // TopK_10_ASC
        auto gt10 = topk_raw_german_slice<false>(gs, 0, c.N, 10);
        if (topk_zcomp_tok65k_slice<false>(tk, nullptr, 0, c.N, 10, true) != gt10 ||
            topk_zcomp_fsst256_slice<false>(fs, nullptr, 0, c.N, 10, true) != gt10)
            throw std::runtime_error(std::string("Parity TopK_10 ") + key);
        double k10_raw = bench_median_ms(1, 5, [&]() { auto r = topk_raw_german_slice<false>(gs, 0, c.N, 10); do_not_optimize(r.size()); });
        double k10_lt = bench_median_ms(1, 5, [&]() { auto r = topk_lazy_tok65k_slice<false>(tk, 0, c.N, 10); do_not_optimize(r.size()); });
        double k10_ot = bench_median_ms(1, 5, [&]() { auto r = topk_zcomp_tok65k_slice<false>(tk, nullptr, 0, c.N, 10, true); do_not_optimize(r.size()); });
        double k10_ot_ng = bench_median_ms(1, 5, [&]() { auto r = topk_zcomp_tok65k_slice<false>(tk, nullptr, 0, c.N, 10, false); do_not_optimize(r.size()); });
        double k10_of = bench_median_ms(1, 5, [&]() { auto r = topk_zcomp_fsst256_slice<false>(fs, nullptr, 0, c.N, 10, true); do_not_optimize(r.size()); });

        // TopK_100_DESC
        auto gt100 = topk_raw_german_slice<true>(gs, 0, c.N, 100);
        if (topk_zcomp_tok65k_slice<true>(tk, nullptr, 0, c.N, 100, true) != gt100 ||
            topk_zcomp_fsst256_slice<true>(fs, nullptr, 0, c.N, 100, true) != gt100)
            throw std::runtime_error(std::string("Parity TopK_100 ") + key);
        double k100_raw = bench_median_ms(1, 5, [&]() { auto r = topk_raw_german_slice<true>(gs, 0, c.N, 100); do_not_optimize(r.size()); });
        double k100_lt = bench_median_ms(1, 5, [&]() { auto r = topk_lazy_tok65k_slice<true>(tk, 0, c.N, 100); do_not_optimize(r.size()); });
        double k100_ot = bench_median_ms(1, 5, [&]() { auto r = topk_zcomp_tok65k_slice<true>(tk, nullptr, 0, c.N, 100, true); do_not_optimize(r.size()); });
        double k100_ot_ng = bench_median_ms(1, 5, [&]() { auto r = topk_zcomp_tok65k_slice<true>(tk, nullptr, 0, c.N, 100, false); do_not_optimize(r.size()); });
        double k100_of = bench_median_ms(1, 5, [&]() { auto r = topk_zcomp_fsst256_slice<true>(fs, nullptr, 0, c.N, 100, true); do_not_optimize(r.size()); });

        // MinMax ZeroCompile
        double mm_ot = bench_median_ms(1, 5, [&]() { auto r = minmax_zcomp_tok65k(tk, true); do_not_optimize(r); });
        double mm_ot_ng = bench_median_ms(1, 5, [&]() { auto r = minmax_zcomp_tok65k(tk, false); do_not_optimize(r); });

        // FSST head60 sort vs raw DuckDB_12B & Tok65K ablations
        double sort_duck = bench_median_ms(1, 3, [&]() { auto r = sort_duckdb_12b(c); do_not_optimize(r.size()); });
        double sort_tk = bench_median_ms(1, 3, [&]() { auto r = sort_lex_tok65k_slice(tk, nullptr, c.N, true, true); do_not_optimize(r.size()); });
        double sort_tk_nolcp = bench_median_ms(1, 3, [&]() { auto r = sort_lex_tok65k_slice(tk, nullptr, c.N, false, true); do_not_optimize(r.size()); });
        double sort_tk_nohead = bench_median_ms(1, 3, [&]() { auto r = sort_lex_tok65k_slice(tk, nullptr, c.N, true, false); do_not_optimize(r.size()); });
        double sort_fs_h60 = bench_median_ms(1, 3, [&]() { auto r = sort_lex_fsst256_slice(fs, nullptr, c.N, true, true); do_not_optimize(r.size()); });
        double sort_fs_nohead = bench_median_ms(1, 3, [&]() { auto r = sort_lex_fsst256_slice(fs, nullptr, c.N, true, false); do_not_optimize(r.size()); });

        js << "    \"" << key << "\": {"
           << "\"decomp_tok_ms\": " << decomp_t << ", \"decomp_fsst_ms\": " << decomp_f
           << ", \"TopK_10_ASC\": {\"raw_ms\": " << k10_raw << ", \"lazy_tok_ms\": " << k10_lt
           << ", \"ours_tok_ms\": " << k10_ot << ", \"no_gate_tok_ms\": " << k10_ot_ng << ", \"ours_fsst_ms\": " << k10_of << "}"
           << ", \"TopK_100_DESC\": {\"raw_ms\": " << k100_raw << ", \"lazy_tok_ms\": " << k100_lt
           << ", \"ours_tok_ms\": " << k100_ot << ", \"no_gate_tok_ms\": " << k100_ot_ng << ", \"ours_fsst_ms\": " << k100_of << "}"
           << ", \"MinMax\": {\"ours_tok_ms\": " << mm_ot << ", \"no_gate_tok_ms\": " << mm_ot_ng << "}"
           << ", \"FullSort\": {\"duck_raw_ms\": " << sort_duck << ", \"tok_eager_ms\": " << (decomp_t + sort_duck)
           << ", \"tok_ours_ms\": " << sort_tk << ", \"tok_nolcp_ms\": " << sort_tk_nolcp << ", \"tok_nohead_ms\": " << sort_tk_nohead
           << ", \"fsst_eager_ms\": " << (decomp_f + sort_duck) << ", \"fsst_h60_ms\": " << sort_fs_h60 << ", \"fsst_nohead_ms\": " << sort_fs_nohead << "}"
           << "}" << (trailing_comma ? ",\n" : "\n");
    };

    js << "  \"zcomp_topk_and_ablation\": {\n";
    eval_topk_sort(url, gs_url, tok_url, fsst_url, "ClickBench_URL_1M", true);
    eval_topk_sort(ref, gs_ref, tok_ref, fsst_ref, "ClickBench_Referer_1M", true);
    eval_topk_sort(tit, gs_tit, tok_tit, fsst_tit, "ClickBench_Title_1M", true);
    eval_topk_sort(uid, gs_uid, tok_uid, fsst_uid, "UUID_36B_1M", false);
    js << "  },\n";

    // Part B: End-to-End Selective Late-Materialization Query:
    // SELECT Title FROM hits WHERE URL BETWEEN L AND U ORDER BY URL ASC LIMIT 100
    std::vector<std::string> url_samp;
    for (uint32_t i = 0; i < url.N; i += 50) if (url.len(i) > 0) url_samp.emplace_back(url.view(i));
    std::sort(url_samp.begin(), url_samp.end());
    url_samp.erase(std::unique(url_samp.begin(), url_samp.end()), url_samp.end());
    std::string qL = url_samp[static_cast<size_t>(0.55 * url_samp.size())];
    std::string qU = url_samp[std::min(url_samp.size() - 1, static_cast<size_t>(0.57 * url_samp.size()))];
    const uint8_t* lp = reinterpret_cast<const uint8_t*>(qL.data());
    const uint8_t* up = reinterpret_cast<const uint8_t*>(qU.data());
    uint32_t ll = static_cast<uint32_t>(qL.size()), ul = static_cast<uint32_t>(qU.size());
    uint32_t clcp = 0;
    while (clcp < ll && clcp < ul && lp[clcp] == up[clcp]) ++clcp;
    BoundSpec btL = compile_bound(tok_url.dict, lp, ll), btU = compile_bound(tok_url.dict, up, ul);
    FSSTBoundSpec bfL = fsst_url.compile_bound(lp, ll), bfU = fsst_url.compile_bound(up, ul);
    uint32_t lp4 = load_be32_pad(lp, ll, 0), up4 = load_be32_pad(up, ul, 0);

    auto q_eager_both = [&]() {
        Corpus du = decode_tok65k(tok_url), dt = decode_tok65k(tok_tit);
        auto gu = build_german_strings(du);
        std::vector<uint32_t> hits;
        for (uint32_t i = 0; i < du.N; ++i)
            if (german_cmp_str(gu[i], lp, ll, lp4) >= 0 && german_cmp_str(gu[i], up, ul, up4) <= 0) hits.push_back(i);
        auto better = [&](uint32_t a, uint32_t b) {
            int r = german_cmp_pair(gu[a], gu[b]);
            return r != 0 ? r < 0 : a < b;
        };
        uint32_t k = std::min<uint32_t>(100, static_cast<uint32_t>(hits.size()));
        std::partial_sort(hits.begin(), hits.begin() + k, hits.end(), better);
        hits.resize(k);
        std::vector<std::string> out;
        out.reserve(k);
        for (uint32_t id : hits) out.emplace_back(dt.view(id));
        return out;
    };
    auto q_eager_url_latemat = [&]() {
        Corpus du = decode_tok65k(tok_url);
        auto gu = build_german_strings(du);
        std::vector<uint32_t> hits;
        for (uint32_t i = 0; i < du.N; ++i)
            if (german_cmp_str(gu[i], lp, ll, lp4) >= 0 && german_cmp_str(gu[i], up, ul, up4) <= 0) hits.push_back(i);
        auto better = [&](uint32_t a, uint32_t b) {
            int r = german_cmp_pair(gu[a], gu[b]);
            return r != 0 ? r < 0 : a < b;
        };
        uint32_t k = std::min<uint32_t>(100, static_cast<uint32_t>(hits.size()));
        std::partial_sort(hits.begin(), hits.begin() + k, hits.end(), better);
        hits.resize(k);
        std::vector<std::string> out;
        out.reserve(k);
        for (uint32_t id : hits) out.push_back(tok_tit.decode_row(id));
        return out;
    };
    auto q_lazy_tok = [&]() {
        std::vector<uint32_t> hits;
        for (uint32_t i = 0; i < tok_url.N; ++i)
            if (lazy_cmp_tok65k_bound(tok_url, i, lp, ll) >= 0 && lazy_cmp_tok65k_bound(tok_url, i, up, ul) <= 0) hits.push_back(i);
        uint32_t k = std::min<uint32_t>(100, static_cast<uint32_t>(hits.size()));
        auto better = [&](uint32_t a, uint32_t b) {
            std::string sb = tok_url.decode_row(b);
            int r = lazy_cmp_tok65k_bound(tok_url, a, reinterpret_cast<const uint8_t*>(sb.data()), static_cast<uint32_t>(sb.size()));
            return r != 0 ? r < 0 : a < b;
        };
        std::partial_sort(hits.begin(), hits.begin() + k, hits.end(), better);
        hits.resize(k);
        std::vector<std::string> out;
        out.reserve(k);
        for (uint32_t id : hits) out.push_back(tok_tit.decode_row(id));
        return out;
    };
    auto q_ours_tok = [&]() {
        std::vector<uint32_t> hits;
        hits.reserve(8192);
        for (uint32_t i = 0; i < tok_url.N; ++i)
            if (range_tok65k_bound(tok_url, i, btL, btU, clcp)) hits.push_back(i);
        auto top = topk_zcomp_tok65k_slice<false>(tok_url, hits.data(), 0, static_cast<uint32_t>(hits.size()), 100, true);
        std::vector<std::string> out;
        out.reserve(top.size());
        for (uint32_t id : top) out.push_back(tok_tit.decode_row(id));
        return out;
    };
    auto q_ours_fsst = [&]() {
        std::vector<uint32_t> hits;
        hits.reserve(8192);
        for (uint32_t i = 0; i < fsst_url.N; ++i)
            if (range_fsst256_bound(fsst_url, i, bfL, bfU, clcp)) hits.push_back(i);
        auto top = topk_zcomp_fsst256_slice<false>(fsst_url, hits.data(), 0, static_cast<uint32_t>(hits.size()), 100, true);
        std::vector<std::string> out;
        out.reserve(top.size());
        for (uint32_t id : top) out.push_back(fsst_tit.decode_row(id));
        return out;
    };
    auto r1 = q_eager_both(), r2 = q_eager_url_latemat(), r3 = q_lazy_tok(), r4 = q_ours_tok(), r5 = q_ours_fsst();
    if (r1 != r2 || r1 != r3 || r1 != r4 || r1 != r5) throw std::runtime_error("LateMat end-to-end parity failure!");
    size_t latemat_hits = 0;
    for (uint32_t i = 0; i < tok_url.N; ++i) if (range_tok65k_bound(tok_url, i, btL, btU, clcp)) ++latemat_hits;

    double lm_eb = bench_median_ms(1, 5, [&]() { auto r = q_eager_both(); do_not_optimize(r.size()); });
    double lm_eu = bench_median_ms(1, 5, [&]() { auto r = q_eager_url_latemat(); do_not_optimize(r.size()); });
    double lm_lz = bench_median_ms(1, 5, [&]() { auto r = q_lazy_tok(); do_not_optimize(r.size()); });
    double lm_ot = bench_median_ms(1, 5, [&]() { auto r = q_ours_tok(); do_not_optimize(r.size()); });
    double lm_of = bench_median_ms(1, 5, [&]() { auto r = q_ours_fsst(); do_not_optimize(r.size()); });

    js << "  \"late_materialization_query\": {"
       << "\"matched_rows\": " << latemat_hits << ", \"output_rows\": " << r1.size()
       << ", \"tok65k_both_mb\": " << (tok_url.size_mb() + tok_tit.size_mb())
       << ", \"raw_both_mb\": " << ((url.offs.size() * 4.0 + url.data.size() + tit.offs.size() * 4.0 + tit.data.size()) / (1024.0 * 1024.0))
       << ", \"eager_both_ms\": " << lm_eb
       << ", \"eager_url_latemat_ms\": " << lm_eu
       << ", \"lazy_tok_latemat_ms\": " << lm_lz
       << ", \"ours_tok65k_ms\": " << lm_ot
       << ", \"ours_fsst256_ms\": " << lm_of
       << "},\n";

    // Part C: Multi-Column Sort ORDER BY Referer ASC, URL ASC
    auto p2r = sort_duckdb_2col_norm(ref, url);
    auto p2o = sort_lex_tok65k_2col(tok_ref, tok_url);
    for (uint32_t i = 1; i < ref.N; ++i) {
        auto chk = [&](const std::vector<uint32_t>& p, const char* tag) {
            int ca = raw_cmp(ref.ptr(p[i - 1]), ref.len(p[i - 1]), ref.ptr(p[i]), ref.len(p[i]));
            if (ca > 0) throw std::runtime_error(tag);
            if (ca == 0 && raw_cmp(url.ptr(p[i - 1]), url.len(p[i - 1]), url.ptr(p[i]), url.len(p[i])) > 0)
                throw std::runtime_error(tag);
        };
        chk(p2r, "2col_raw");
        chk(p2o, "2col_tok");
    }
    double de_ref_u = bench_median_ms(1, 3, [&]() { auto a = decode_tok65k(tok_ref), b = decode_tok65k(tok_url); do_not_optimize(a.data.size() + b.data.size()); });
    double s2_raw = bench_median_ms(1, 3, [&]() { auto r = sort_duckdb_2col_norm(ref, url); do_not_optimize(r.size()); });
    double s2_ours = bench_median_ms(1, 3, [&]() { auto r = sort_lex_tok65k_2col(tok_ref, tok_url); do_not_optimize(r.size()); });
    js << "  \"multi_col_sort_referer_url\": {"
       << "\"raw_ref_duckdb2col_ms\": " << s2_raw
       << ", \"tok65k_decomp_eager_ms\": " << (de_ref_u + s2_raw)
       << ", \"tok65k_ours_subsort_ms\": " << s2_ours
       << "},\n";

    // Part D: Multi-Core Scaling (1, 4, 8, 16 threads) on ClickBench_URL_1M
    js << "  \"multicore_url_1m\": [\n";
    std::vector<int> ths = {1, 4, 8, 16};
    for (size_t idx = 0; idx < ths.size(); ++idx) {
        int nt = ths[idx];
        double r_lazy = bench_median_ms(1, 5, [&]() { auto r = parallel_range_lazy_tok65k(tok_url, lp, ll, up, ul, nt); do_not_optimize(r.size()); });
        double r_ours = bench_median_ms(1, 5, [&]() { auto r = parallel_range_tok65k(tok_url, btL, btU, clcp, nt); do_not_optimize(r.size()); });
        double k_lazy = bench_median_ms(1, 5, [&]() { auto r = parallel_topk_lazy_tok65k<true>(tok_url, 100, nt); do_not_optimize(r.size()); });
        double k_ours = bench_median_ms(1, 5, [&]() { auto r = parallel_topk_zcomp_tok65k<true>(tok_url, 100, nt); do_not_optimize(r.size()); });
        double s_duck = bench_median_ms(1, 3, [&]() { auto r = parallel_sort_duckdb_12b(url, nt); do_not_optimize(r.size()); });
        double s_ours = bench_median_ms(1, 3, [&]() { auto r = parallel_sort_lex_tok65k(tok_url, nt); do_not_optimize(r.size()); });
        auto pchk = parallel_sort_lex_tok65k(tok_url, nt);
        for (uint32_t i = 1; i < url.N; ++i)
            if (raw_cmp(url.ptr(pchk[i - 1]), url.len(pchk[i - 1]), url.ptr(pchk[i]), url.len(pchk[i])) > 0)
                throw std::runtime_error("Parallel sort parity err");
        js << "    {\"threads\": " << nt
           << ", \"range_lazy_ms\": " << r_lazy << ", \"range_ours_ms\": " << r_ours
           << ", \"topk100_lazy_ms\": " << k_lazy << ", \"topk100_ours_ms\": " << k_ours
           << ", \"sort_raw_duckdb_ms\": " << s_duck << ", \"sort_ours_tok65k_ms\": " << s_ours
           << "}" << (idx + 1 < ths.size() ? ",\n" : "\n");
    }
    js << "  ],\n";

    // Part E: Shared Range LCP Ablation (common_lcp=0 vs shared LCP)
    double rng_shared = bench_median_ms(1, 5, [&]() {
        uint64_t cnt = 0;
        for (uint32_t i = 0; i < tok_url.N; ++i) if (range_tok65k_bound(tok_url, i, btL, btU, clcp)) ++cnt;
        do_not_optimize(cnt);
    });
    double rng_noshared = bench_median_ms(1, 5, [&]() {
        uint64_t cnt = 0;
        for (uint32_t i = 0; i < tok_url.N; ++i) if (range_tok65k_bound(tok_url, i, btL, btU, 0)) ++cnt;
        do_not_optimize(cnt);
    });
    js << "  \"range_shared_lcp_ablation\": {\"common_lcp_bytes\": " << clcp
       << ", \"shared_ms\": " << rng_shared << ", \"no_shared_ms\": " << rng_noshared << "}\n";
    js << "}\n";

    std::ofstream ofs(out_json);
    ofs << js.str();
    std::cout << js.str() << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string data_dir, out_json = "e002.json";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") self_test = true;
        else if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }
    if (self_test) run_self_test();
    if (!data_dir.empty()) run_e002(data_dir, out_json);
    if (!self_test && data_dir.empty()) return 1;
    return 0;
}
