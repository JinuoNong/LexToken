// lex_token_l3.cpp — L3 Engine: Arbitrary-Length Token LexDict (<=255B), Non-Canonical End-Align Fix,
// (Key, row_id) Skew-Proof Parallel Sort, 5-Line Guardrail Router, and C API for DuckDB/HF-BPE Benchmarks.
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra lex_token_l3.cpp -o lex_token_e003
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -DLEX_BUILD_SHARED -Wall -Wextra lex_token_l3.cpp -o liblextoken_l3.so
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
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

namespace lex3 {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ============================================================================
// 1. 64-bit Overflow-Safe Raw Corpus + DuckDB 12B Reference Sorter
// ============================================================================
struct Corpus {
    uint32_t N = 0;
    std::vector<uint64_t> offs;
    std::vector<uint8_t> data;

    std::string_view view(uint32_t i) const {
        uint64_t s = offs[i], e = offs[i + 1];
        return std::string_view(reinterpret_cast<const char*>(data.data() + s), static_cast<size_t>(e - s));
    }
    const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    uint32_t len(uint32_t i) const { return static_cast<uint32_t>(offs[i + 1] - offs[i]); }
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
    if (rem >= 8) {
        std::memcpy(&v, p + off, 8);
    } else {
        uint8_t buf[8]{};
        std::memcpy(buf, p + off, rem);
        std::memcpy(&v, buf, 8);
    }
    return __builtin_bswap64(v);
}

inline uint32_t load_be32_pad(const uint8_t* p, uint32_t len, uint32_t off) {
    if (off >= len) return 0U;
    uint32_t rem = len - off;
    uint32_t v = 0;
    if (rem >= 4) {
        std::memcpy(&v, p + off, 4);
    } else {
        uint8_t buf[4]{};
        std::memcpy(buf, p + off, rem);
        std::memcpy(&v, buf, 4);
    }
    return __builtin_bswap32(v);
}

struct DuckKey {
    uint64_t k0;
    uint32_t k1;
    uint32_t row_id;
};

std::vector<uint32_t> sort_duck12b_slice(const Corpus& c, const uint32_t* rids, uint32_t n) {
    std::vector<DuckKey> keys(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i;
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
        if (la <= 12 && lb <= 12) {
            if (la != lb) return la < lb;
            return a.row_id < b.row_id;
        }
        int cmp = raw_cmp(c.ptr(a.row_id), la, c.ptr(b.row_id), lb);
        if (cmp != 0) return cmp < 0;
        return a.row_id < b.row_id;
    });
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = keys[i].row_id;
    return perm;
}

std::vector<uint32_t> parallel_sort_duck12b(const Corpus& c, int n_threads) {
    if (n_threads <= 1 || c.N < 8192) return sort_duck12b_slice(c, nullptr, c.N);
    uint32_t sn = std::min<uint32_t>(c.N, static_cast<uint32_t>(64 * n_threads));
    std::vector<uint32_t> samp(sn);
    for (uint32_t i = 0; i < sn; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * c.N) / sn);
    auto sorted_samp = sort_duck12b_slice(c, samp.data(), sn);

    std::vector<DuckKey> pivs(n_threads - 1);
    for (int b = 1; b < n_threads; ++b) {
        uint32_t pid = sorted_samp[(static_cast<size_t>(b) * sn) / n_threads];
        pivs[b - 1] = {load_be64_pad(c.ptr(pid), c.len(pid), 0), load_be32_pad(c.ptr(pid), c.len(pid), 8), pid};
    }

    int nb = n_threads;
    std::vector<std::vector<std::vector<uint32_t>>> tb(n_threads, std::vector<std::vector<uint32_t>>(nb));
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            for (int b = 0; b < nb; ++b) tb[t][b].reserve((e - s) / nb + 32);
            for (uint32_t i = s; i < e; ++i) {
                uint64_t k0 = load_be64_pad(c.ptr(i), c.len(i), 0);
                uint32_t k1 = load_be32_pad(c.ptr(i), c.len(i), 8);
                uint32_t li = c.len(i);
                int lo = 0, hi = nb - 1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1;
                    const DuckKey& p = pivs[m];
                    bool less = false;
                    if (k0 != p.k0) less = k0 < p.k0;
                    else if (k1 != p.k1) less = k1 < p.k1;
                    else {
                        uint32_t lp = c.len(p.row_id);
                        if (li <= 12 && lp <= 12) less = (li != lp) ? (li < lp) : (i < p.row_id);
                        else {
                            int cmp = raw_cmp(c.ptr(i), li, c.ptr(p.row_id), lp);
                            less = (cmp != 0) ? (cmp < 0) : (i < p.row_id);
                        }
                    }
                    if (less) hi = m;
                    else lo = m + 1;
                }
                tb[t][lo].push_back(i);
            }
        });
    }
    for (auto& th : ts) th.join();

    std::vector<uint32_t> boff(nb + 1, 0);
    for (int b = 0; b < nb; ++b) {
        uint32_t cnt = 0;
        for (int t = 0; t < n_threads; ++t) cnt += static_cast<uint32_t>(tb[t][b].size());
        boff[b + 1] = boff[b] + cnt;
    }
    std::vector<uint32_t> out(c.N);
    ts.clear();
    for (int b = 0; b < nb; ++b) {
        ts.emplace_back([&, b]() {
            uint32_t bsz = boff[b + 1] - boff[b];
            if (bsz == 0) return;
            std::vector<uint32_t> rids;
            rids.reserve(bsz);
            for (int t = 0; t < n_threads; ++t) rids.insert(rids.end(), tb[t][b].begin(), tb[t][b].end());
            auto sorted = sort_duck12b_slice(c, rids.data(), bsz);
            std::memcpy(out.data() + boff[b], sorted.data(), static_cast<size_t>(bsz) * 4);
        });
    }
    for (auto& th : ts) th.join();
    return out;
}

// ============================================================================
// 2. Arbitrary-Length (<= 255B) CSR LexDict & Parameter-Free BoundSpec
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
                throw std::runtime_error("Token length must be in 1..255");
            if (i > 0 && !(toks[i - 1] < toks[i]))
                throw std::runtime_error("LexDict not strictly sorted");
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

        // Exact monotonic-stack computation of subtree_end[a] in O(V)
        std::vector<uint32_t> stk;
        stk.reserve(64);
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

    inline const uint8_t* ptr(uint16_t id) const { return arena.data() + arena_offs[id]; }
};

struct BoundSpec {
    struct Step {
        uint16_t lo_b;
        uint16_t r_ge;
        uint16_t r_gt;
        uint16_t r_eq;
    };
    std::string pat;
    uint32_t pref_stride = 2;
    std::vector<Step> steps;
    std::vector<uint16_t> pref_flat;  // [plen * pref_stride]

    inline const uint16_t* pref_row(uint32_t d) const {
        return pref_flat.data() + static_cast<size_t>(d) * pref_stride;
    }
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
        // Tightest lower-bound rank starting with byte <= p[off] (if byte p[off] missing, use next first byte)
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
            if (it != b_end && *it == sub) {
                prow[L] = static_cast<uint16_t>(it - d.toks.begin());
            }
        }
    }
    return bs;
}

// ============================================================================
// 3. Token Column Storage + Parallel Encoder (Tok65K & Arbitrary External BPE)
// ============================================================================
struct TokEncoderTrie {
    struct Node {
        int32_t child[256];
        int32_t tok_id = -1;
        Node() { std::fill(std::begin(child), std::end(child), -1); }
    };
    std::vector<Node> nodes;

    void build(const LexDict& d) {
        nodes.clear();
        nodes.emplace_back();
        for (uint32_t tid = 0; tid < d.V; ++tid) {
            int32_t cur = 0;
            const uint8_t* ptr = d.ptr(static_cast<uint16_t>(tid));
            uint8_t l = d.tok_len[tid];
            for (uint8_t k = 0; k < l; ++k) {
                uint8_t ch = ptr[k];
                int32_t nxt = nodes[cur].child[ch];
                if (nxt < 0) {
                    nxt = static_cast<int32_t>(nodes.size());
                    nodes[cur].child[ch] = nxt;
                    nodes.emplace_back();
                }
                cur = nxt;
            }
            nodes[cur].tok_id = static_cast<int32_t>(tid);
        }
    }

    inline void encode(const uint8_t* p, uint32_t len, std::vector<uint16_t>& out) const {
        uint32_t i = 0;
        while (i < len) {
            int32_t cur = 0;
            int32_t best_id = -1;
            uint32_t best_l = 0;
            uint32_t j = i;
            while (j < len) {
                int32_t nxt = nodes[cur].child[p[j]];
                if (nxt < 0) break;
                cur = nxt;
                ++j;
                if (nodes[cur].tok_id >= 0) {
                    best_id = nodes[cur].tok_id;
                    best_l = j - i;
                }
            }
            if (best_id < 0) throw std::runtime_error("Trie encode miss single-byte literal");
            out.push_back(static_cast<uint16_t>(best_id));
            i += best_l;
        }
    }
};

struct LexTokCol {
    LexDict dict;
    uint32_t N = 0;
    uint64_t raw_bytes = 0;
    std::vector<uint64_t> offs;
    std::vector<uint16_t> toks;

    double size_mb() const {
        return (offs.size() * 8.0 + toks.size() * 2.0 + dict.arena.size() + dict.arena_offs.size() * 4.0) /
               (1024.0 * 1024.0);
    }
    double avg_bpt() const {
        return static_cast<double>(raw_bytes) / std::max<size_t>(1, toks.size());
    }
    std::string decode_row(uint32_t row) const {
        std::string s;
        for (uint64_t k = offs[row]; k < offs[row + 1]; ++k) {
            uint16_t t = toks[k];
            s.append(reinterpret_cast<const char*>(dict.ptr(t)), dict.tok_len[t]);
        }
        return s;
    }
};

struct BuildProfile {
    double train_ms = 0.0;
    double renumber_ms = 0.0;
    double encode_ms = 0.0;
};

// Train greedy pair-merge Tok65K dictionary strictly from [0, train_limit) rows
std::vector<std::string> train_tok_vocab(const Corpus& c, uint32_t train_limit, uint32_t max_vocab = 65535) {
    uint32_t limit = std::min(c.N, train_limit);
    uint32_t samp_n = std::min<uint32_t>(limit, 50000);
    uint32_t stride = std::max<uint32_t>(1, limit / std::max<uint32_t>(1, samp_n));
    struct SStr { std::vector<uint32_t> ids; };
    std::vector<std::string> vocab;
    vocab.reserve(max_vocab);
    for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
    std::vector<SStr> sents;
    sents.reserve(samp_n);
    for (uint32_t i = 0; i < limit && sents.size() < samp_n; i += stride) {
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
    return vocab;
}

LexTokCol encode_with_vocab_parallel(const Corpus& c, std::vector<std::string> vocab,
                                      int n_threads, BuildProfile* prof = nullptr) {
    auto tr0 = Clock::now();
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > 65535) vocab.resize(65535);
    LexTokCol col;
    col.N = c.N;
    col.raw_bytes = c.offs[c.N];
    col.dict.finalize_sorted(std::move(vocab));
    auto tr1 = Clock::now();
    if (prof) prof->renumber_ms = ms_since(tr0, tr1);

    auto te0 = Clock::now();
    TokEncoderTrie trie;
    trie.build(col.dict);
    col.offs.resize(static_cast<size_t>(c.N) + 1);

    int nt = std::max(1, n_threads);
    if (nt == 1 || c.N < 4096) {
        col.toks.reserve(c.data.size() / 2 + 1024);
        for (uint32_t i = 0; i < c.N; ++i) {
            col.offs[i] = col.toks.size();
            trie.encode(c.ptr(i), c.len(i), col.toks);
        }
        col.offs[c.N] = col.toks.size();
    } else {
        std::vector<std::vector<uint16_t>> local_toks(nt);
        std::vector<std::vector<uint64_t>> local_offs(nt);
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / nt);
            ts.emplace_back([&, t, s, e]() {
                uint32_t rn = e - s;
                local_offs[t].resize(static_cast<size_t>(rn) + 1);
                local_toks[t].reserve((c.offs[e] - c.offs[s]) / 2 + 256);
                for (uint32_t i = 0; i < rn; ++i) {
                    local_offs[t][i] = local_toks[t].size();
                    trie.encode(c.ptr(s + i), c.len(s + i), local_toks[t]);
                }
                local_offs[t][rn] = local_toks[t].size();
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
                uint64_t bo = base_tok_off[t];
                for (uint32_t i = 0; i < e - s; ++i) col.offs[s + i] = bo + local_offs[t][i];
                if (!local_toks[t].empty()) {
                    std::memcpy(col.toks.data() + bo, local_toks[t].data(), local_toks[t].size() * 2);
                }
            });
        }
        for (auto& th : ts) th.join();
        col.offs[c.N] = base_tok_off[nt];
    }
    if (prof) prof->encode_ms = ms_since(te0, Clock::now());
    return col;
}

LexTokCol train_and_encode(const Corpus& c, uint32_t train_limit, uint32_t max_vocab,
                           int n_threads, BuildProfile* prof = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab(c, train_limit, max_vocab);
    if (prof) prof->train_ms = ms_since(t0, Clock::now());
    return encode_with_vocab_parallel(c, std::move(vocab), n_threads, prof);
}

// Re-order an ALREADY encoded frequency-ID column (e.g. HF Rust BPE) into lexicographic order in O(N + V)
LexTokCol renumber_external_column(uint32_t V, const uint8_t* dict_bytes, const uint32_t* dict_offs,
                                   uint32_t N, const uint64_t* row_offs, const uint16_t* old_toks,
                                   double* out_renumber_ms) {
    auto t0 = Clock::now();
    std::vector<std::pair<std::string, uint32_t>> items;
    items.reserve(V);
    for (uint32_t i = 0; i < V; ++i) {
        items.emplace_back(std::string(reinterpret_cast<const char*>(dict_bytes + dict_offs[i]),
                                       dict_offs[i + 1] - dict_offs[i]),
                           i);
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<uint16_t> old_to_lex(V);
    std::vector<std::string> sorted_vocab;
    sorted_vocab.reserve(V);
    for (uint32_t lex_id = 0; lex_id < V; ++lex_id) {
        old_to_lex[items[lex_id].second] = static_cast<uint16_t>(lex_id);
        sorted_vocab.push_back(std::move(items[lex_id].first));
    }

    LexTokCol col;
    col.N = N;
    col.dict.finalize_sorted(std::move(sorted_vocab));
    col.offs.assign(row_offs, row_offs + N + 1);
    uint64_t M = col.offs[N];
    col.toks.resize(M);
    uint64_t rb = 0;
    for (uint64_t i = 0; i < M; ++i) {
        uint16_t lid = old_to_lex[old_toks[i]];
        col.toks[i] = lid;
        rb += col.dict.tok_len[lid];
    }
    col.raw_bytes = rb;
    if (out_renumber_ms) *out_renumber_ms = ms_since(t0, Clock::now());
    return col;
}

// ============================================================================
// 4. Core Zero-Decompression Comparators (WITH Fixed Non-Canonical End Alignment!)
// ============================================================================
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
        if (oa == dict.tok_len[xa]) { ++ia; oa = 0; }
        if (ob == dict.tok_len[yb]) { ++ib; ob = 0; }
        if (ia == la && ib == lb) return 0;
        if (ia == la) return -1;
        if (ib == lb) return 1;
    }
}

inline int lazy_cmp_tok_bound(const LexTokCol& col, uint32_t row, const uint8_t* p, uint32_t plen) {
    uint64_t s = col.offs[row], e = col.offs[row + 1];
    uint32_t d = 0;
    for (uint64_t k = s; k < e; ++k) {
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

inline int cmp_tok_bound(const LexTokCol& col, uint64_t idx, uint64_t end_idx, const BoundSpec& bs) {
    uint32_t d = 0;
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
        if (L < plen - d && bs.pref_row(d)[L] == t) { ++idx; d += L; continue; }
        return -1;
    }
}

inline bool range_tok_bound(const LexTokCol& col, uint32_t row, const BoundSpec& bsL, const BoundSpec& bsU) {
    uint64_t st = col.offs[row], en = col.offs[row + 1];
    return cmp_tok_bound(col, st, en, bsL) >= 0 && cmp_tok_bound(col, st, en, bsU) <= 0;
}

inline bool range_halfopen_bound(const LexTokCol& col, uint32_t row, const BoundSpec& bsL, const BoundSpec& bsU) {
    uint64_t st = col.offs[row], en = col.offs[row + 1];
    return cmp_tok_bound(col, st, en, bsL) >= 0 && cmp_tok_bound(col, st, en, bsU) < 0;
}

// ============================================================================
// 5. Parallel Zero-Decompression Query Operators (Range, MinMax, TopK, LateMat, 1Col/2Col Sort)
// ============================================================================
uint64_t parallel_range_count(const LexTokCol& col, const BoundSpec& bsL, const BoundSpec& bsU,
                              bool half_open_upper, int n_threads) {
    int nt = std::max(1, n_threads);
    if (nt == 1 || col.N < 8192) {
        uint64_t cnt = 0;
        if (half_open_upper) {
            for (uint32_t i = 0; i < col.N; ++i) cnt += range_halfopen_bound(col, i, bsL, bsU);
        } else {
            for (uint32_t i = 0; i < col.N; ++i) cnt += range_tok_bound(col, i, bsL, bsU);
        }
        return cnt;
    }
    std::vector<uint64_t> counts(nt, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint64_t c = 0;
            if (half_open_upper) {
                for (uint32_t i = s; i < e; ++i) c += range_halfopen_bound(col, i, bsL, bsU);
            } else {
                for (uint32_t i = s; i < e; ++i) c += range_tok_bound(col, i, bsL, bsU);
            }
            counts[t] = c;
        });
    }
    for (auto& th : ts) th.join();
    uint64_t total = 0;
    for (uint64_t c : counts) total += c;
    return total;
}

std::pair<uint32_t, uint32_t> parallel_minmax_nonempty(const LexTokCol& col, int n_threads) {
    int nt = std::max(1, n_threads);
    auto slice_mm = [&](uint32_t s, uint32_t e) {
        uint32_t mn = UINT32_MAX, mx = UINT32_MAX;
        uint64_t mn_off = 0, mx_off = 0;
        uint32_t mn_len = 0, mx_len = 0;
        uint16_t mn_t0 = 0, mn_sub = 0, mx_t0 = 0, mx_lo_b0 = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint64_t st = col.offs[i], en = col.offs[i + 1];
            uint32_t l = static_cast<uint32_t>(en - st);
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
                    mn = i; mn_off = st; mn_len = l; mn_t0 = t0;
                    mn_sub = static_cast<uint16_t>(col.dict.subtree_end[t0]);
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
        if (lmn != UINT32_MAX) {
            if (mn == UINT32_MAX) mn = lmn;
            else {
                int r = lex_dict_cmp_tok_streams(col.dict,
                                                 col.toks.data() + col.offs[lmn], static_cast<uint32_t>(col.offs[lmn + 1] - col.offs[lmn]),
                                                 col.toks.data() + col.offs[mn], static_cast<uint32_t>(col.offs[mn + 1] - col.offs[mn]), 0, nullptr);
                if (r < 0 || (r == 0 && lmn < mn)) mn = lmn;
            }
        }
        if (lmx != UINT32_MAX) {
            if (mx == UINT32_MAX) mx = lmx;
            else {
                int r = lex_dict_cmp_tok_streams(col.dict,
                                                 col.toks.data() + col.offs[lmx], static_cast<uint32_t>(col.offs[lmx + 1] - col.offs[lmx]),
                                                 col.toks.data() + col.offs[mx], static_cast<uint32_t>(col.offs[mx + 1] - col.offs[mx]), 0, nullptr);
                if (r > 0 || (r == 0 && lmx < mx)) mx = lmx;
            }
        }
    }
    return {mn, mx};
}

template <bool Desc>
std::vector<uint32_t> topk_zcomp_slice(const LexTokCol& col, const uint32_t* idx_subset, uint32_t lo, uint32_t hi, uint32_t K) {
    auto better = [&](uint32_t a, uint32_t b) {
        int r = lex_dict_cmp_tok_streams(col.dict,
                                         col.toks.data() + col.offs[a], static_cast<uint32_t>(col.offs[a + 1] - col.offs[a]),
                                         col.toks.data() + col.offs[b], static_cast<uint32_t>(col.offs[b + 1] - col.offs[b]), 0, nullptr);
        if (r != 0) return Desc ? (r > 0) : (r < 0);
        return a < b;
    };
    std::vector<uint32_t> heap;
    heap.reserve(K);

    uint32_t thr_id = 0, thr_len = 0;
    uint64_t thr_off = 0;
    uint16_t thr_t0 = 0, thr_sub_end0 = 0, thr_lo_b0 = 0;
    auto refresh_gate = [&]() {
        thr_id = heap.front();
        thr_off = col.offs[thr_id];
        thr_len = static_cast<uint32_t>(col.offs[thr_id + 1] - thr_off);
        if (thr_len > 0) {
            thr_t0 = col.toks[thr_off];
            thr_sub_end0 = static_cast<uint16_t>(col.dict.subtree_end[thr_t0]);
            uint8_t c0 = col.dict.ptr(thr_t0)[0];
            thr_lo_b0 = col.dict.byte_rank[c0];
            if (thr_lo_b0 == 0xFFFF) thr_lo_b0 = static_cast<uint16_t>(col.dict.b_lo[c0]);
        } else {
            thr_t0 = 0; thr_sub_end0 = 0; thr_lo_b0 = 0;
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
        uint64_t st = col.offs[row], en = col.offs[row + 1];
        uint32_t rlen = static_cast<uint32_t>(en - st);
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
            int r = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + st, rlen,
                                             col.toks.data() + thr_off, thr_len, 0, nullptr);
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
std::vector<uint32_t> parallel_topk(const LexTokCol& col, uint32_t K, int n_threads) {
    int nt = std::max(1, n_threads);
    if (nt == 1 || col.N < 8192) return topk_zcomp_slice<Desc>(col, nullptr, 0, col.N, K);
    std::vector<std::vector<uint32_t>> locals(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() { locals[t] = topk_zcomp_slice<Desc>(col, nullptr, s, e, K); });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> cand;
    cand.reserve(static_cast<size_t>(nt) * K);
    for (const auto& v : locals) cand.insert(cand.end(), v.begin(), v.end());
    return topk_zcomp_slice<Desc>(col, cand.data(), 0, static_cast<uint32_t>(cand.size()), K);
}

// Late Materialization Query: SELECT out_col, filt_col WHERE filt_col BETWEEN L AND U ORDER BY filt_col DESC, row_id ASC LIMIT K
std::vector<uint32_t> parallel_latemat_range_topk(const LexTokCol& filt_col, const LexTokCol& out_col,
                                                  const BoundSpec& bsL, const BoundSpec& bsU,
                                                  uint32_t K, int n_threads,
                                                  uint64_t* out_matched, std::vector<std::string>* out_vals) {
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint32_t>> locals(nt);
    std::vector<uint64_t> match_cnts(nt, 0);

    auto run_range_slice = [&](int t, uint32_t s, uint32_t e) {
        std::vector<uint32_t> matched;
        matched.reserve(2048);
        for (uint32_t i = s; i < e; ++i) {
            if (range_tok_bound(filt_col, i, bsL, bsU)) matched.push_back(i);
        }
        match_cnts[t] = matched.size();
        if (!matched.empty()) {
            locals[t] = topk_zcomp_slice<true>(filt_col, matched.data(), 0, static_cast<uint32_t>(matched.size()), K);
        }
    };

    if (nt == 1 || filt_col.N < 8192) {
        run_range_slice(0, 0, filt_col.N);
    } else {
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * filt_col.N) / nt);
            uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * filt_col.N) / nt);
            ts.emplace_back(run_range_slice, t, s, e);
        }
        for (auto& th : ts) th.join();
    }

    uint64_t m_tot = 0;
    std::vector<uint32_t> cand;
    for (int t = 0; t < nt; ++t) {
        m_tot += match_cnts[t];
        cand.insert(cand.end(), locals[t].begin(), locals[t].end());
    }
    if (out_matched) *out_matched = m_tot;
    auto top_rows = cand.empty() ? std::vector<uint32_t>{}
                                 : topk_zcomp_slice<true>(filt_col, cand.data(), 0, static_cast<uint32_t>(cand.size()), K);
    if (out_vals) {
        out_vals->clear();
        out_vals->reserve(top_rows.size() * 2);
        for (uint32_t rid : top_rows) {
            out_vals->push_back(out_col.decode_row(rid));
            out_vals->push_back(filt_col.decode_row(rid));
        }
    }
    return top_rows;
}

// ============================================================================
// 6. Deterministic (Key, row_id) 3-Way LCP Sort + 5-Line Guardrail + 2-Col Sort
// ============================================================================
struct TokSortEntry {
    uint64_t head;
    uint64_t off;
    uint32_t row_id;
    uint32_t len;
};

inline uint64_t pack_head(const LexTokCol& col, uint64_t st, uint32_t rlen, uint32_t d) {
    uint16_t h[4];
    for (int k = 0; k < 4; ++k) h[k] = (d + k < rlen) ? col.toks[st + d + k] : static_cast<uint16_t>(0xFFFF);
    uint64_t res;
    std::memcpy(&res, h, 8);
    return res;
}

void lex_qsort_rec(TokSortEntry* arr, uint32_t lo, uint32_t hi, uint32_t known_d, uint32_t head_base, const LexTokCol& col) {
    while (hi - lo > 1) {
        if (hi - lo <= 24) {
            for (uint32_t i = lo + 1; i < hi; ++i) {
                TokSortEntry cur = arr[i];
                const uint16_t* cp = col.toks.data() + cur.off;
                uint32_t j = i;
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
            for (uint32_t i = lo; i < hi; ++i) arr[i].head = pack_head(col, arr[i].off, arr[i].len, known_d);
            head_base = known_d;
        }
        uint32_t mid = lo + ((hi - lo) >> 1);
        auto less_entry = [&](const TokSortEntry& x, const TokSortEntry& y) -> bool {
            int cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + x.off, x.len,
                                               col.toks.data() + y.off, y.len, known_d, nullptr);
            return (cmp != 0) ? (cmp < 0) : (x.row_id < y.row_id);
        };
        if (less_entry(arr[mid], arr[lo])) std::swap(arr[mid], arr[lo]);
        if (less_entry(arr[hi - 1], arr[lo])) std::swap(arr[hi - 1], arr[lo]);
        if (less_entry(arr[hi - 1], arr[mid])) std::swap(arr[hi - 1], arr[mid]);
        std::swap(arr[lo], arr[mid]);

        TokSortEntry piv = arr[lo];
        uint16_t piv_h[4];
        std::memcpy(piv_h, &piv.head, 8);
        const uint16_t* p_toks = col.toks.data() + piv.off;
        uint32_t p_len = piv.len;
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
                    else if (ta < tb && tb > col.dict.subtree_end[ta]) cmp = -1;
                    else if (tb < ta && ta > col.dict.subtree_end[tb]) cmp = 1;
                    else cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, m_tok, nullptr);
                } else {
                    cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, head_base + 4, &m_tok);
                }
            } else {
                cmp = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + arr[i].off, arr[i].len, p_toks, p_len, known_d, &m_tok);
            }
            if (cmp < 0) { if (m_tok < min_lcp_lt) min_lcp_lt = m_tok; std::swap(arr[lt++], arr[i++]); }
            else if (cmp > 0) { if (m_tok < min_lcp_gt) min_lcp_gt = m_tok; std::swap(arr[i], arr[--gt]); }
            else ++i;
        }
        // Sort equal-key range [lt, gt) strictly by row_id ascending!
        if (gt - lt > 1) {
            std::sort(arr + lt, arr + gt, [](const TokSortEntry& a, const TokSortEntry& b) { return a.row_id < b.row_id; });
        }
        uint32_t next_d_lt = (min_lcp_lt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_lt;
        uint32_t next_d_gt = (min_lcp_gt == std::numeric_limits<uint32_t>::max()) ? known_d : min_lcp_gt;
        if (lt - lo < hi - gt) {
            if (lt - lo > 1) lex_qsort_rec(arr, lo, lt, next_d_lt, head_base, col);
            lo = gt; known_d = next_d_gt;
        } else {
            if (hi - gt > 1) lex_qsort_rec(arr, gt, hi, next_d_gt, head_base, col);
            hi = lt; known_d = next_d_lt;
        }
    }
}

std::vector<uint32_t> sort_lex_slice(const LexTokCol& col, const uint32_t* rids, uint32_t n) {
    std::vector<TokSortEntry> arr(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rid = rids ? rids[i] : i;
        uint64_t st = col.offs[rid];
        uint32_t rlen = static_cast<uint32_t>(col.offs[rid + 1] - st);
        arr[i] = {pack_head(col, st, rlen, 0), st, rid, rlen};
    }
    if (n > 1) lex_qsort_rec(arr.data(), 0, n, 0, 0, col);
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = arr[i].row_id;
    return perm;
}

Corpus parallel_decode_lexcol(const LexTokCol& col, int n_threads) {
    Corpus out;
    out.N = col.N;
    out.offs.assign(col.N + 1, 0);
    int nt = std::max(1, n_threads);
    std::vector<std::vector<uint8_t>> ldata(nt);
    std::vector<std::vector<uint64_t>> loffs(nt);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            loffs[t].resize((e - s) + 1);
            ldata[t].reserve((e - s) * 24 + 64);
            for (uint32_t i = s; i < e; ++i) {
                loffs[t][i - s] = ldata[t].size();
                for (uint64_t k = col.offs[i]; k < col.offs[i + 1]; ++k) {
                    uint16_t tid = col.toks[k];
                    uint8_t tl = col.dict.tok_len[tid];
                    size_t old = ldata[t].size();
                    ldata[t].resize(old + tl);
                    std::memcpy(ldata[t].data() + old, col.dict.ptr(tid), tl);
                }
            }
            loffs[t][e - s] = ldata[t].size();
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint64_t> base_b(nt + 1, 0);
    for (int t = 0; t < nt; ++t) base_b[t + 1] = base_b[t] + ldata[t].size();
    out.data.resize(base_b[nt]);
    ts.clear();
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            uint64_t b = base_b[t];
            for (uint32_t i = 0; i < e - s; ++i) out.offs[s + i] = b + loffs[t][i];
            if (!ldata[t].empty()) std::memcpy(out.data.data() + b, ldata[t].data(), ldata[t].size());
        });
    }
    for (auto& th : ts) th.join();
    out.offs[col.N] = base_b[nt];
    return out;
}

std::vector<uint32_t> parallel_sort_lex(const LexTokCol& col, int n_threads,
                                        bool enable_guardrail = true, bool* did_fallback = nullptr) {
    if (did_fallback) *did_fallback = false;
    // 5-Line Low-Redundancy Guardrail: short incompressible columns (UUID) fallback to raw Duck12B sort
    if (enable_guardrail && col.avg_bpt() < 2.4) {
        if (did_fallback) *did_fallback = true;
        auto raw_c = parallel_decode_lexcol(col, n_threads);
        return parallel_sort_duck12b(raw_c, n_threads);
    }
    int nt = std::max(1, n_threads);
    if (nt == 1 || col.N < 8192) return sort_lex_slice(col, nullptr, col.N);

    uint32_t sn = std::min<uint32_t>(col.N, static_cast<uint32_t>(64 * nt));
    std::vector<uint32_t> samp(sn);
    for (uint32_t i = 0; i < sn; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * col.N) / sn);
    auto sorted_samp = sort_lex_slice(col, samp.data(), sn);

    // Strict total order (key, row_id) makes EVERY split balanced even with 50% duplicate empty strings!
    std::vector<uint32_t> piv_ids(nt - 1);
    for (int b = 1; b < nt; ++b) piv_ids[b - 1] = sorted_samp[(static_cast<size_t>(b) * sn) / nt];

    std::vector<std::vector<std::vector<uint32_t>>> tb(nt, std::vector<std::vector<uint32_t>>(nt));
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
        ts.emplace_back([&, t, s, e]() {
            for (int b = 0; b < nt; ++b) tb[t][b].reserve((e - s) / nt + 32);
            for (uint32_t i = s; i < e; ++i) {
                const uint16_t* ri = col.toks.data() + col.offs[i];
                uint32_t li = static_cast<uint32_t>(col.offs[i + 1] - col.offs[i]);
                int lo = 0, hi = nt - 1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1;
                    uint32_t pid = piv_ids[m];
                    int c = lex_dict_cmp_tok_streams(col.dict, ri, li,
                                                     col.toks.data() + col.offs[pid],
                                                     static_cast<uint32_t>(col.offs[pid + 1] - col.offs[pid]), 0, nullptr);
                    bool less = (c != 0) ? (c < 0) : (i < pid);
                    if (less) hi = m;
                    else lo = m + 1;
                }
                tb[t][lo].push_back(i);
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
    std::vector<uint32_t> out(col.N);
    ts.clear();
    for (int b = 0; b < nt; ++b) {
        ts.emplace_back([&, b]() {
            uint32_t bsz = boff[b + 1] - boff[b];
            if (bsz == 0) return;
            std::vector<uint32_t> rids;
            rids.reserve(bsz);
            for (int t = 0; t < nt; ++t) rids.insert(rids.end(), tb[t][b].begin(), tb[t][b].end());
            auto sorted = sort_lex_slice(col, rids.data(), bsz);
            std::memcpy(out.data() + boff[b], sorted.data(), static_cast<size_t>(bsz) * 4);
        });
    }
    for (auto& th : ts) th.join();
    return out;
}

// Parallel 2-column Sort: ORDER BY colA, colB, row_id (only tie-subsort equal-A runs, then exact tie-break row_id!)
std::vector<uint32_t> parallel_sort_2col(const LexTokCol& colA, const LexTokCol& colB, int n_threads) {
    auto perm = parallel_sort_lex(colA, n_threads, true, nullptr);
    uint32_t N = colA.N;
    // Find contiguous equal-A runs
    std::vector<std::pair<uint32_t, uint32_t>> eq_runs;
    for (uint32_t i = 0; i < N;) {
        uint32_t r0 = perm[i];
        uint32_t l0 = static_cast<uint32_t>(colA.offs[r0 + 1] - colA.offs[r0]);
        uint32_t j = i + 1;
        while (j < N) {
            uint32_t r1 = perm[j];
            uint32_t l1 = static_cast<uint32_t>(colA.offs[r1 + 1] - colA.offs[r1]);
            if (lex_dict_cmp_tok_streams(colA.dict, colA.toks.data() + colA.offs[r0], l0,
                                         colA.toks.data() + colA.offs[r1], l1, 0, nullptr) != 0) break;
            ++j;
        }
        if (j - i > 1) eq_runs.emplace_back(i, j);
        i = j;
    }
    if (eq_runs.empty()) return perm;
    int nt = std::min<int>(std::max(1, n_threads), static_cast<int>(eq_runs.size()));
    if (nt == 1) {
        for (auto [s, e] : eq_runs) {
            if (e - s > 8192) {
                auto sub = sort_lex_slice(colB, perm.data() + s, e - s);
                std::memcpy(perm.data() + s, sub.data(), (e - s) * 4);
            } else {
                std::sort(perm.begin() + s, perm.begin() + e, [&](uint32_t a, uint32_t b) {
                    int c = lex_dict_cmp_tok_streams(colB.dict,
                                                     colB.toks.data() + colB.offs[a], static_cast<uint32_t>(colB.offs[a + 1] - colB.offs[a]),
                                                     colB.toks.data() + colB.offs[b], static_cast<uint32_t>(colB.offs[b + 1] - colB.offs[b]), 0, nullptr);
                    return (c != 0) ? (c < 0) : (a < b);
                });
            }
        }
        return perm;
    }
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&, t]() {
            for (size_t idx = t; idx < eq_runs.size(); idx += nt) {
                auto [s, e] = eq_runs[idx];
                if (e - s > 8192) {
                    auto sub = sort_lex_slice(colB, perm.data() + s, e - s);
                    std::memcpy(perm.data() + s, sub.data(), (e - s) * 4);
                } else {
                    std::sort(perm.begin() + s, perm.begin() + e, [&](uint32_t a, uint32_t b) {
                        int c = lex_dict_cmp_tok_streams(colB.dict,
                                                         colB.toks.data() + colB.offs[a], static_cast<uint32_t>(colB.offs[a + 1] - colB.offs[a]),
                                                         colB.toks.data() + colB.offs[b], static_cast<uint32_t>(colB.offs[b + 1] - colB.offs[b]), 0, nullptr);
                        return (c != 0) ? (c < 0) : (a < b);
                    });
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    return perm;
}

// ============================================================================
// 7. Strict Non-Canonical Multi-Encoding Fuzz Self-Test
// ============================================================================
void run_self_test() {
    std::cout << "[SELF-TEST] Running L3 non-canonical multi-encoding, >16B tokens, parallel sort & negative controls...\n";
    std::mt19937 rng(202703);

    std::vector<std::string> raw;
    raw.push_back("");
    raw.push_back(std::string("\x00\x00", 2));
    raw.push_back(std::string("\x00\x01", 2));
    raw.push_back(std::string("\xFF\x00\xFF", 3));
    raw.push_back(std::string(36, '-'));
    raw.push_back(std::string(36, '-') + "end");
    raw.push_back("https://yandex.ru/search/?text=vldb2027");
    raw.push_back("https://yandex.ru/search/?text=vldb");
    raw.push_back("http://");
    raw.push_back("https://");
    for (int i = 0; i < 600; ++i) {
        uint32_t l = rng() % 55;
        std::string s;
        if (i % 4 == 0) s = "https://yandex.ru/page/";
        else if (i % 4 == 1) s = "https://mail.ru/inbox/";
        while (s.size() < l) s.push_back(static_cast<char>((i % 7 == 0) ? (rng() % 256) : ('a' + (rng() % 18))));
        raw.push_back(std::move(s));
    }

    // Build LexDict containing single bytes + >16B multi-byte tokens (up to 36B!)
    std::vector<std::string> vocab;
    for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
    std::vector<std::string> extra = {
        "http", "http://", "https", "https://", "yandex", ".ru", "yandex.ru",
        "https://yandex.ru/search/?text=", "https://yandex.ru/page/", "https://mail.ru/inbox/",
        std::string(18, '-'), std::string(36, '-'), std::string("\x00\x00", 2), "vldb", "2027"
    };
    vocab.insert(vocab.end(), extra.begin(), extra.end());
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());

    LexDict dict;
    dict.finalize_sorted(vocab);
    TokEncoderTrie trie;
    trie.build(dict);

    // Encode each string THREE DIFFERENT WAYS inside the SAME column: greedy, random valid chunking, pure literal!
    uint32_t base_n = static_cast<uint32_t>(raw.size());
    uint32_t N = base_n * 3;
    LexTokCol col;
    col.N = N;
    col.dict = dict;
    col.offs.resize(static_cast<size_t>(N) + 1);
    std::vector<std::string> raw3(N);

    for (uint32_t r = 0; r < base_n; ++r) {
        const std::string& s = raw[r];
        raw3[r] = s;
        col.offs[r] = col.toks.size();
        trie.encode(reinterpret_cast<const uint8_t*>(s.data()), static_cast<uint32_t>(s.size()), col.toks);
        col.raw_bytes += s.size();
    }
    for (uint32_t r = 0; r < base_n; ++r) {
        const std::string& s = raw[r];
        const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
        raw3[base_n + r] = s;
        col.offs[base_n + r] = col.toks.size();
        for (size_t j = 0; j < s.size(); ++j) col.toks.push_back(dict.byte_rank[p[j]]);
        col.raw_bytes += s.size();
    }
    for (uint32_t r = 0; r < base_n; ++r) {
        const std::string& s = raw[r];
        const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
        uint32_t len = static_cast<uint32_t>(s.size());
        raw3[2 * base_n + r] = s;
        col.offs[2 * base_n + r] = col.toks.size();
        for (uint32_t i = 0; i < len;) {
            int cur = 0;
            std::vector<std::pair<uint32_t, uint16_t>> choices;
            for (uint32_t j = i; j < len; ++j) {
                int nxt = trie.nodes[cur].child[p[j]];
                if (nxt < 0) break;
                cur = nxt;
                if (trie.nodes[cur].tok_id >= 0) choices.emplace_back(j - i + 1, static_cast<uint16_t>(trie.nodes[cur].tok_id));
            }
            auto pick = choices[rng() % choices.size()];
            col.toks.push_back(pick.second);
            i += pick.first;
        }
        col.raw_bytes += len;
    }
    col.offs[N] = col.toks.size();
    for (uint32_t r = 0; r < N; ++r) {
        if (col.decode_row(r) != raw3[r]) throw std::runtime_error("Self-test roundtrip decode error!");
    }

    // 1. Pairwise non-canonical cmp check on subset (including same string, different tokenizations!)
    for (uint32_t i = 0; i < 240; ++i) {
        uint32_t rA = (i < 60) ? (i % 15) : (rng() % N);
        for (uint32_t j = 0; j < 240; ++j) {
            uint32_t rB = (j < 60) ? ((j % 15) + base_n * (j % 3)) : (rng() % N);
            int ref = raw_cmp(reinterpret_cast<const uint8_t*>(raw3[rA].data()), static_cast<uint32_t>(raw3[rA].size()),
                              reinterpret_cast<const uint8_t*>(raw3[rB].data()), static_cast<uint32_t>(raw3[rB].size()));
            int got = lex_dict_cmp_tok_streams(col.dict, col.toks.data() + col.offs[rA], static_cast<uint32_t>(col.offs[rA + 1] - col.offs[rA]),
                                               col.toks.data() + col.offs[rB], static_cast<uint32_t>(col.offs[rB + 1] - col.offs[rB]), 0, nullptr);
            if (got != ref) throw std::runtime_error("Non-canonical dual-tokenization cmp parity fail!");
        }
    }

    // 2. Range, TopK, MinMax, 4-thread Sort parity
    std::vector<std::string> bounds = {
        "", "http", "https://mail.ru/", "https://yandex.ru/", "https://yandex.ru/page/z",
        std::string(36, '-'), std::string("\xFF\xFF", 2)
    };
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        auto bsL = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(bounds[i].data()), static_cast<uint32_t>(bounds[i].size()));
        auto bsU = compile_bound(col.dict, reinterpret_cast<const uint8_t*>(bounds[i + 1].data()), static_cast<uint32_t>(bounds[i + 1].size()));
        uint64_t got_cnt = parallel_range_count(col, bsL, bsU, false, 4);
        uint64_t ref_cnt = 0;
        for (uint32_t r = 0; r < N; ++r) if (raw3[r] >= bounds[i] && raw3[r] <= bounds[i + 1]) ++ref_cnt;
        if (got_cnt != ref_cnt) throw std::runtime_error("Range parity fail on non-canonical mixed column!");
    }

    auto ref_sorted = [&]() {
        std::vector<uint32_t> p(N);
        std::iota(p.begin(), p.end(), 0);
        std::sort(p.begin(), p.end(), [&](uint32_t a, uint32_t b) {
            if (raw3[a] != raw3[b]) return raw3[a] < raw3[b];
            return a < b;
        });
        return p;
    }();
    auto got_1t = parallel_sort_lex(col, 1, false, nullptr);
    auto got_4t = parallel_sort_lex(col, 4, false, nullptr);
    if (got_1t != ref_sorted || got_4t != ref_sorted) throw std::runtime_error("Parallel Sort parity fail!");

    auto got_topk = parallel_topk<true>(col, 25, 4);
    std::vector<uint32_t> desc_all(N);
    std::iota(desc_all.begin(), desc_all.end(), 0);
    std::sort(desc_all.begin(), desc_all.end(), [&](uint32_t a, uint32_t b) {
        if (raw3[a] != raw3[b]) return raw3[a] > raw3[b];
        return a < b;
    });
    desc_all.resize(25);
    if (got_topk != desc_all) throw std::runtime_error("TopK parity fail!");

    // 3. Negative control: disabling subtree_end MUST fail cross-prefix comparisons ("httpz" vs "https://")!
    LexDict bad_dict = col.dict;
    for (uint32_t i = 0; i < bad_dict.V; ++i) bad_dict.subtree_end[i] = i;
    std::vector<uint16_t> nt1, nt2;
    trie.encode(reinterpret_cast<const uint8_t*>("httpz"), 5, nt1);
    trie.encode(reinterpret_cast<const uint8_t*>("https://"), 8, nt2);
    int good_nc = lex_dict_cmp_tok_streams(col.dict, nt1.data(), static_cast<uint32_t>(nt1.size()),
                                           nt2.data(), static_cast<uint32_t>(nt2.size()), 0, nullptr);
    int bad_nc = lex_dict_cmp_tok_streams(bad_dict, nt1.data(), static_cast<uint32_t>(nt1.size()),
                                          nt2.data(), static_cast<uint32_t>(nt2.size()), 0, nullptr);
    if (good_nc != 1 || bad_nc == 1) {
        throw std::runtime_error("Negative control (disabled subtree_end) failed to trigger!");
    }

    // 4. External renumber_external_column test (shuffled unsorted BPE IDs -> exact sorted parity)
    std::vector<uint32_t> perm_v(dict.V);
    std::iota(perm_v.begin(), perm_v.end(), 0);
    std::shuffle(perm_v.begin(), perm_v.end(), rng);
    std::vector<uint16_t> lex_to_shuf(dict.V);
    std::vector<uint32_t> shuf_offs(dict.V + 1, 0);
    std::vector<uint8_t> shuf_bytes;
    for (uint32_t s_id = 0; s_id < dict.V; ++s_id) {
        uint32_t orig_lex = perm_v[s_id];
        lex_to_shuf[orig_lex] = static_cast<uint16_t>(s_id);
        shuf_offs[s_id] = static_cast<uint32_t>(shuf_bytes.size());
        shuf_bytes.insert(shuf_bytes.end(), dict.toks[orig_lex].begin(), dict.toks[orig_lex].end());
    }
    shuf_offs[dict.V] = static_cast<uint32_t>(shuf_bytes.size());
    std::vector<uint16_t> shuf_toks(col.toks.size());
    for (size_t i = 0; i < col.toks.size(); ++i) shuf_toks[i] = lex_to_shuf[col.toks[i]];
    double ren_ms = 0.0;
    auto ren_col = renumber_external_column(dict.V, shuf_bytes.data(), shuf_offs.data(), N, col.offs.data(), shuf_toks.data(), &ren_ms);
    if (parallel_sort_lex(ren_col, 2, false, nullptr) != ref_sorted) {
        throw std::runtime_error("renumber_external_column parity fail!");
    }

    std::cout << "[SELF-TEST] PASS: 0 parity errors across non-canonical 3-way splits, >16B tokens, external renumbering & negative control.\n";
}

}  // namespace lex3

// ============================================================================
// 8. C API (Zero-Copy ctypes Handle for Python DuckDB / HF-BPE Benchmarks)
// ============================================================================
struct LexHandle {
    std::vector<lex3::Corpus> corpora;
    std::vector<lex3::LexTokCol> cols;
    std::vector<lex3::BuildProfile> profs;
};

extern "C" {

void* lex_handle_create() { return new LexHandle(); }

void lex_handle_destroy(void* h) { delete static_cast<LexHandle*>(h); }

int lex_self_test() {
    try {
        lex3::run_self_test();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[SELF-TEST FAIL] " << e.what() << "\n";
        return 1;
    }
}

int lex_load_corpus_raw(void* h_ptr, uint32_t N, const uint64_t* offs, const uint8_t* data) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    lex3::Corpus c;
    c.N = N;
    c.offs.assign(offs, offs + N + 1);
    uint64_t tb = c.offs[N];
    c.data.assign(data, data + tb);
    h->corpora.push_back(std::move(c));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex_load_corpus_bin(void* h_ptr, const char* path) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    h->corpora.push_back(lex3::load_corpus_bin(path));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex_build_tok_col(void* h_ptr, int corpus_idx, uint32_t train_rows, uint32_t max_vocab, int n_threads,
                      double* out_train_ms, double* out_renum_ms, double* out_enc_ms, double* out_mb) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    lex3::BuildProfile prof;
    auto col = lex3::train_and_encode(h->corpora[corpus_idx], train_rows, max_vocab, n_threads, &prof);
    if (out_train_ms) *out_train_ms = prof.train_ms;
    if (out_renum_ms) *out_renum_ms = prof.renumber_ms;
    if (out_enc_ms) *out_enc_ms = prof.encode_ms;
    if (out_mb) *out_mb = col.size_mb();
    h->cols.push_back(std::move(col));
    h->profs.push_back(prof);
    return static_cast<int>(h->cols.size()) - 1;
}

// Train Tok65K on [0..train_rows), FREEZE dict, and return separate timings for train_rows vs tail_rows append!
int lex_build_frozen_append(void* h_ptr, int corpus_idx, uint32_t train_rows, uint32_t max_vocab, int n_threads,
                            double* out_oracle_mb, double* out_frozen_mb) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& c = h->corpora[corpus_idx];
    auto oracle = lex3::train_and_encode(c, c.N, max_vocab, n_threads, nullptr);
    auto frozen = lex3::train_and_encode(c, train_rows, max_vocab, n_threads, nullptr);
    if (out_oracle_mb) *out_oracle_mb = oracle.size_mb();
    if (out_frozen_mb) *out_frozen_mb = frozen.size_mb();
    h->cols.push_back(std::move(oracle));
    h->cols.push_back(std::move(frozen));
    return static_cast<int>(h->cols.size()) - 2;
}

int lex_load_external_renumber(void* h_ptr, uint32_t V, const uint8_t* dict_bytes, const uint32_t* dict_offs,
                               uint32_t N, const uint64_t* row_offs, const uint16_t* old_toks,
                               double* out_renum_ms, double* out_mb, double* out_avg_bpt) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    double r_ms = 0.0;
    auto col = lex3::renumber_external_column(V, dict_bytes, dict_offs, N, row_offs, old_toks, &r_ms);
    if (out_renum_ms) *out_renum_ms = r_ms;
    if (out_mb) *out_mb = col.size_mb();
    if (out_avg_bpt) *out_avg_bpt = col.avg_bpt();
    h->cols.push_back(std::move(col));
    return static_cast<int>(h->cols.size()) - 1;
}

void lex_col_stats(void* h_ptr, int col_idx, uint32_t* out_N, uint32_t* out_V, uint32_t* out_max_len,
                   uint64_t* out_raw_bytes, uint64_t* out_tot_toks, double* out_mb, double* out_avg_bpt) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& col = h->cols[col_idx];
    if (out_N) *out_N = col.N;
    if (out_V) *out_V = col.dict.V;
    if (out_max_len) *out_max_len = col.dict.max_len;
    if (out_raw_bytes) *out_raw_bytes = col.raw_bytes;
    if (out_tot_toks) *out_tot_toks = col.toks.size();
    if (out_mb) *out_mb = col.size_mb();
    if (out_avg_bpt) *out_avg_bpt = col.avg_bpt();
}

void lex_decode_row(void* h_ptr, int col_idx, uint32_t row, char* out_buf, uint32_t buf_cap, uint32_t* out_len) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    std::string s = h->cols[col_idx].decode_row(row);
    uint32_t l = static_cast<uint32_t>(s.size());
    if (out_len) *out_len = l;
    uint32_t cp = std::min(l, buf_cap);
    if (cp > 0) std::memcpy(out_buf, s.data(), cp);
}

uint64_t lex_bench_range_count(void* h_ptr, int col_idx, const uint8_t* lo, uint32_t lo_l,
                               const uint8_t* hi, uint32_t hi_l, int half_open,
                               int mode /*0=ours, 1=lazy, 2=eager*/, int n_threads, double* out_ms) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& col = h->cols[col_idx];
    uint64_t res = 0;
    auto run_once = [&]() {
        if (mode == 0) {
            auto bsL = lex3::compile_bound(col.dict, lo, lo_l);
            auto bsU = lex3::compile_bound(col.dict, hi, hi_l);
            res = lex3::parallel_range_count(col, bsL, bsU, half_open != 0, n_threads);
        } else if (mode == 1) {
            int nt = std::max(1, n_threads);
            std::vector<uint64_t> cnts(nt, 0);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
                ts.emplace_back([&, t, s, e]() {
                    uint64_t c = 0;
                    for (uint32_t i = s; i < e; ++i) {
                        if (lex3::lazy_cmp_tok_bound(col, i, lo, lo_l) >= 0) {
                            int uc = lex3::lazy_cmp_tok_bound(col, i, hi, hi_l);
                            if (half_open ? (uc < 0) : (uc <= 0)) ++c;
                        }
                    }
                    cnts[t] = c;
                });
            }
            for (auto& th : ts) th.join();
            res = 0;
            for (uint64_t v : cnts) res += v;
        } else {
            auto raw_c = lex3::parallel_decode_lexcol(col, n_threads);
            int nt = std::max(1, n_threads);
            std::vector<uint64_t> cnts(nt, 0);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * raw_c.N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * raw_c.N) / nt);
                ts.emplace_back([&, t, s, e]() {
                    uint64_t c = 0;
                    for (uint32_t i = s; i < e; ++i) {
                        if (lex3::raw_cmp(raw_c.ptr(i), raw_c.len(i), lo, lo_l) >= 0) {
                            int uc = lex3::raw_cmp(raw_c.ptr(i), raw_c.len(i), hi, hi_l);
                            if (half_open ? (uc < 0) : (uc <= 0)) ++c;
                        }
                    }
                    cnts[t] = c;
                });
            }
            for (auto& th : ts) th.join();
            res = 0;
            for (uint64_t v : cnts) res += v;
        }
    };
    run_once();  // warmup
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex3::Clock::now();
        run_once();
        ts.push_back(lex3::ms_since(t0, lex3::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts[1];
    return res;
}

void lex_bench_minmax(void* h_ptr, int col_idx, int n_threads, uint32_t* out_min_row, uint32_t* out_max_row, double* out_ms) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& col = h->cols[col_idx];
    auto p = lex3::parallel_minmax_nonempty(col, n_threads);  // warmup
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex3::Clock::now();
        p = lex3::parallel_minmax_nonempty(col, n_threads);
        ts.push_back(lex3::ms_since(t0, lex3::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_min_row) *out_min_row = p.first;
    if (out_max_row) *out_max_row = p.second;
    if (out_ms) *out_ms = ts[1];
}

void lex_bench_topk(void* h_ptr, int col_idx, uint32_t K, int desc, int mode /*0=ours, 1=lazy*/,
                    int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& col = h->cols[col_idx];
    std::vector<uint32_t> res;
    auto run_once = [&]() {
        if (mode == 0) {
            res = desc ? lex3::parallel_topk<true>(col, K, n_threads) : lex3::parallel_topk<false>(col, K, n_threads);
        } else {
            struct Entry { uint32_t id; std::string s; };
            int nt = std::max(1, n_threads);
            std::vector<std::vector<Entry>> locals(nt);
            auto better = [&](const Entry& a, const Entry& b) {
                if (a.s != b.s) return desc ? (a.s > b.s) : (a.s < b.s);
                return a.id < b.id;
            };
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * col.N) / nt);
                uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * col.N) / nt);
                ts.emplace_back([&, t, s, e]() {
                    auto& hp = locals[t];
                    hp.reserve(K);
                    for (uint32_t i = s; i < e; ++i) {
                        if (hp.size() < K) {
                            hp.push_back({i, col.decode_row(i)});
                            std::push_heap(hp.begin(), hp.end(), better);
                        } else {
                            const Entry& w = hp.front();
                            int r = lex3::lazy_cmp_tok_bound(col, i, reinterpret_cast<const uint8_t*>(w.s.data()), static_cast<uint32_t>(w.s.size()));
                            bool take = desc ? (r > 0 || (r == 0 && i < w.id)) : (r < 0 || (r == 0 && i < w.id));
                            if (take) {
                                std::pop_heap(hp.begin(), hp.end(), better);
                                hp.back() = {i, col.decode_row(i)};
                                std::push_heap(hp.begin(), hp.end(), better);
                            }
                        }
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<Entry> all;
            for (auto& v : locals) all.insert(all.end(), std::make_move_iterator(v.begin()), std::make_move_iterator(v.end()));
            std::sort(all.begin(), all.end(), better);
            if (all.size() > K) all.resize(K);
            res.resize(all.size());
            for (size_t i = 0; i < all.size(); ++i) res[i] = all[i].id;
        }
    };
    run_once();
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex3::Clock::now();
        run_once();
        ts.push_back(lex3::ms_since(t0, lex3::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_rows) std::memcpy(out_rows, res.data(), res.size() * 4);
    if (out_ms) *out_ms = ts[1];
}

uint32_t lex_bench_latemat(void* h_ptr, int filt_idx, int out_idx, const uint8_t* lo, uint32_t lo_l,
                           const uint8_t* hi, uint32_t hi_l, uint32_t K, int n_threads,
                           uint32_t* out_rows, uint64_t* out_matched, double* out_ms) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& fcol = h->cols[filt_idx];
    const auto& ocol = h->cols[out_idx];
    std::vector<uint32_t> top_rows;
    uint64_t m = 0;
    auto run_once = [&]() {
        auto bsL = lex3::compile_bound(fcol.dict, lo, lo_l);
        auto bsU = lex3::compile_bound(fcol.dict, hi, hi_l);
        std::vector<std::string> dummy_vals;
        top_rows = lex3::parallel_latemat_range_topk(fcol, ocol, bsL, bsU, K, n_threads, &m, &dummy_vals);
    };
    run_once();
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex3::Clock::now();
        run_once();
        ts.push_back(lex3::ms_since(t0, lex3::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_matched) *out_matched = m;
    if (out_rows) std::memcpy(out_rows, top_rows.data(), top_rows.size() * 4);
    if (out_ms) *out_ms = ts[1];
    return static_cast<uint32_t>(top_rows.size());
}

void lex_bench_sort(void* h_ptr, int col_idx, int mode /*0=ours_guard, 1=ours_noguard, 2=eager*/,
                    int n_threads, uint32_t* out_perm, int* out_fallback, double* out_ms) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& col = h->cols[col_idx];
    std::vector<uint32_t> perm;
    bool fb = false;
    auto run_once = [&]() {
        if (mode == 2) {
            auto raw_c = lex3::parallel_decode_lexcol(col, n_threads);
            perm = lex3::parallel_sort_duck12b(raw_c, n_threads);
        } else {
            perm = lex3::parallel_sort_lex(col, n_threads, mode == 0, &fb);
        }
    };
    run_once();
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex3::Clock::now();
        run_once();
        ts.push_back(lex3::ms_since(t0, lex3::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_fallback) *out_fallback = fb ? 1 : 0;
    if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4);
    if (out_ms) *out_ms = ts[1];
}

void lex_bench_sort_2col(void* h_ptr, int colA_idx, int colB_idx, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<LexHandle*>(h_ptr);
    const auto& cA = h->cols[colA_idx];
    const auto& cB = h->cols[colB_idx];
    auto perm = lex3::parallel_sort_2col(cA, cB, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex3::Clock::now();
        perm = lex3::parallel_sort_2col(cA, cB, n_threads);
        ts.push_back(lex3::ms_since(t0, lex3::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4);
    if (out_ms) *out_ms = ts[1];
}

}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--self-test") {
            lex3::run_self_test();
            return 0;
        }
    }
    std::cout << "lex_token_e003 ready (pass --self-test or build with -DLEX_BUILD_SHARED).\n";
    return 0;
}
#endif
