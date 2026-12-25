// lex_token_e005.cpp — L3 Engine with 32-bit Row-Group Token Offsets & Exact 2.0x Compression-Ratio Guardrail
// Build EXE: g++ -O3 -std=c++17 -march=icelake-server -pthread -Wall -Wextra lex_token_e005.cpp -o lex_token_e005
// Build SO : g++ -O3 -std=c++17 -march=icelake-server -pthread -fPIC -shared -DLEX_BUILD_SHARED -Wall -Wextra lex_token_e005.cpp -o liblextoken_e005.so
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

namespace lex5 {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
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
    std::vector<std::vector<std::vector<uint32_t>>> tb(n_threads, std::vector<std::vector<uint32_t>>(n_threads));
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) {
        uint32_t s = static_cast<uint32_t>((static_cast<uint64_t>(t) * c.N) / n_threads);
        uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(t + 1) * c.N) / n_threads);
        ts.emplace_back([&, t, s, e]() {
            for (int b = 0; b < n_threads; ++b) tb[t][b].reserve((e - s) / n_threads + 32);
            for (uint32_t i = s; i < e; ++i) {
                uint64_t k0 = load_be64_pad(c.ptr(i), c.len(i), 0);
                uint32_t k1 = load_be32_pad(c.ptr(i), c.len(i), 8);
                uint32_t li = c.len(i);
                int lo = 0, hi = n_threads - 1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1;
                    const DuckKey& p = pivs[m];
                    bool less = (k0 != p.k0) ? (k0 < p.k0) : ((k1 != p.k1) ? (k1 < p.k1) : ([&]() {
                        uint32_t lp = c.len(p.row_id);
                        if (li <= 12 && lp <= 12) return (li != lp) ? (li < lp) : (i < p.row_id);
                        int cmp = raw_cmp(c.ptr(i), li, c.ptr(p.row_id), lp);
                        return (cmp != 0) ? (cmp < 0) : (i < p.row_id);
                    })());
                    if (less) hi = m; else lo = m + 1;
                }
                tb[t][lo].push_back(i);
            }
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> boff(n_threads + 1, 0);
    for (int b = 0; b < n_threads; ++b) {
        uint32_t cnt = 0;
        for (int t = 0; t < n_threads; ++t) cnt += static_cast<uint32_t>(tb[t][b].size());
        boff[b + 1] = boff[b] + cnt;
    }
    std::vector<uint32_t> out(c.N);
    ts.clear();
    for (int b = 0; b < n_threads; ++b) {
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
// LexDict (<= 255B) + BoundSpec + 32-Bit Token Offsets + 2.0x Guardrail Col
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
                if (toks[i].size() > toks[top].size() && std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0) break;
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
    std::vector<uint32_t> offs;  // 32-bit row-group token offsets! (4B/row)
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

LexTokCol build_col_with_guardrail(const Corpus& c, int n_threads, bool apply_guardrail = true,
                                   double* out_train_ms = nullptr, double* out_renum_ms = nullptr, double* out_enc_ms = nullptr) {
    auto t0 = Clock::now();
    auto vocab = train_tok_vocab(c, 65535);
    auto t1 = Clock::now();
    std::sort(vocab.begin(), vocab.end());
    vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
    if (vocab.size() > 65535) vocab.resize(65535);

    LexTokCol col;
    col.N = c.N;
    col.raw_bytes = c.offs[c.N];
    col.dict.finalize_sorted(std::move(vocab));
    auto t2 = Clock::now();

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
    if (base_tok_off[nt] > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Token stream exceeds 32-bit offset limit; split into smaller Row-Group");
    }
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
    auto t3 = Clock::now();

    if (out_train_ms) *out_train_ms = ms_since(t0, t1);
    if (out_renum_ms) *out_renum_ms = ms_since(t1, t2);
    if (out_enc_ms) *out_enc_ms = ms_since(t2, t3);

    double raw_total_bytes = static_cast<double>(c.offs.size() * 4ULL + c.data.size());
    double comp_bytes = col.compressed_mb() * 1024.0 * 1024.0;
    col.raw_comp_ratio = raw_total_bytes / std::max(1.0, comp_bytes);

    // 5-Line Guardrail: if 32b-offset compressed representation achieves < 2.0x savings, seal as raw bytes!
    if (apply_guardrail && col.raw_comp_ratio < 2.0) {
        col.bypassed = true;
        col.raw_fallback = c;
        std::vector<uint32_t>().swap(col.offs);
        std::vector<uint16_t>().swap(col.toks);
        col.dict = LexDict{};
    }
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

uint64_t parallel_range_count(const LexTokCol& col, const uint8_t* lo, uint32_t lo_l,
                              const uint8_t* hi, uint32_t hi_l, bool half_open_upper, int n_threads) {
    int nt = std::max(1, n_threads);
    BoundSpec bsL, bsU;
    if (!col.bypassed) {
        bsL = compile_bound(col.dict, lo, lo_l);
        bsU = compile_bound(col.dict, hi, hi_l);
    }
    auto eval_slice = [&](uint32_t s, uint32_t e) {
        uint64_t c = 0;
        if (col.bypassed) {
            for (uint32_t i = s; i < e; ++i) {
                if (raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), lo, lo_l) >= 0) {
                    int uc = raw_cmp(col.raw_fallback.ptr(i), col.raw_fallback.len(i), hi, hi_l);
                    if (half_open_upper ? (uc < 0) : (uc <= 0)) ++c;
                }
            }
        } else {
            for (uint32_t i = s; i < e; ++i) {
                uint32_t st = col.offs[i], en = col.offs[i + 1];
                if (cmp_tok_bound(col, st, en, bsL) >= 0) {
                    int uc = cmp_tok_bound(col, st, en, bsU);
                    if (half_open_upper ? (uc < 0) : (uc <= 0)) ++c;
                }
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
    uint64_t tot = 0; for (uint64_t v : counts) tot += v;
    return tot;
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
                                                  const uint8_t* lo, uint32_t lo_l, const uint8_t* hi, uint32_t hi_l,
                                                  uint32_t K, int n_threads, uint64_t* out_matched, std::vector<std::string>* out_vals) {
    int nt = std::max(1, n_threads);
    BoundSpec bsL, bsU;
    if (!fcol.bypassed) { bsL = compile_bound(fcol.dict, lo, lo_l); bsU = compile_bound(fcol.dict, hi, hi_l); }
    std::vector<std::vector<uint32_t>> locals(nt);
    std::vector<uint64_t> match_cnts(nt, 0);
    auto run_slice = [&](int t, uint32_t s, uint32_t e) {
        std::vector<uint32_t> matched; matched.reserve(2048);
        if (fcol.bypassed) {
            for (uint32_t i = s; i < e; ++i)
                if (raw_cmp(fcol.raw_fallback.ptr(i), fcol.raw_fallback.len(i), lo, lo_l) >= 0 &&
                    raw_cmp(fcol.raw_fallback.ptr(i), fcol.raw_fallback.len(i), hi, hi_l) <= 0) matched.push_back(i);
        } else {
            for (uint32_t i = s; i < e; ++i) {
                uint32_t st = fcol.offs[i], en = fcol.offs[i + 1];
                if (cmp_tok_bound(fcol, st, en, bsL) >= 0 && cmp_tok_bound(fcol, st, en, bsU) <= 0) matched.push_back(i);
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

struct TokSortEntry { uint64_t head; uint32_t off; uint32_t row_id; uint32_t len; };

inline uint64_t pack_head(const LexTokCol& col, uint32_t st, uint32_t rlen, uint32_t d) {
    uint16_t h[4];
    for (int k = 0; k < 4; ++k) h[k] = (d + k < rlen) ? col.toks[st + d + k] : static_cast<uint16_t>(0xFFFF);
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
            for (uint32_t i = lo; i < hi; ++i) arr[i].head = pack_head(col, arr[i].off, arr[i].len, known_d);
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
        arr[i] = {pack_head(col, st, rlen, 0), st, rid, rlen};
    }
    if (n > 1) lex_qsort_rec(arr.data(), 0, n, 0, 0, col);
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = arr[i].row_id;
    return perm;
}

std::vector<uint32_t> parallel_sort(const LexTokCol& col, int n_threads) {
    if (col.bypassed) return parallel_sort_duck12b(col.raw_fallback, n_threads);
    int nt = std::max(1, n_threads);
    if (nt == 1 || col.N < 8192) return sort_lex_slice(col, nullptr, col.N);
    uint32_t sn = std::min<uint32_t>(col.N, static_cast<uint32_t>(64 * nt));
    std::vector<uint32_t> samp(sn);
    for (uint32_t i = 0; i < sn; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * col.N) / sn);
    auto sorted_samp = sort_lex_slice(col, samp.data(), sn);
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
                const uint16_t* ri = col.toks.data() + col.offs[i]; uint32_t li = col.offs[i + 1] - col.offs[i];
                int lo = 0, hi = nt - 1;
                while (lo < hi) {
                    int m = (lo + hi) >> 1; uint32_t pid = piv_ids[m];
                    int c = lex_dict_cmp_tok_streams(col.dict, ri, li, col.toks.data() + col.offs[pid], col.offs[pid + 1] - col.offs[pid], 0, nullptr);
                    if ((c != 0) ? (c < 0) : (i < pid)) hi = m; else lo = m + 1;
                }
                tb[t][lo].push_back(i);
            }
        });
    }
    for (auto& th : ts) th.join();
    std::vector<uint32_t> boff(nt + 1, 0);
    for (int b = 0; b < nt; ++b) { uint32_t cnt = 0; for (int t = 0; t < nt; ++t) cnt += static_cast<uint32_t>(tb[t][b].size()); boff[b + 1] = boff[b] + cnt; }
    std::vector<uint32_t> out(col.N);
    ts.clear();
    for (int b = 0; b < nt; ++b) {
        ts.emplace_back([&, b]() {
            uint32_t bsz = boff[b + 1] - boff[b]; if (bsz == 0) return;
            std::vector<uint32_t> rids; rids.reserve(bsz);
            for (int t = 0; t < nt; ++t) rids.insert(rids.end(), tb[t][b].begin(), tb[t][b].end());
            auto sorted = sort_lex_slice(col, rids.data(), bsz);
            std::memcpy(out.data() + boff[b], sorted.data(), static_cast<size_t>(bsz) * 4);
        });
    }
    for (auto& th : ts) th.join();
    return out;
}

void run_self_test() {
    std::cout << "[SELF-TEST] Running e005 32-bit offset & comp_ratio<2.0 guardrail bypass parity...\n";
    std::mt19937 rng(202705);
    Corpus comp_c, rand_c;
    const uint32_t NT = 10000;
    comp_c.N = NT; comp_c.offs.resize(NT + 1, 0);
    rand_c.N = NT; rand_c.offs.resize(NT + 1, 0);
    for (uint32_t i = 0; i < NT; ++i) {
        std::string s1 = (i % 2 == 0 ? "http://yandex.ru/album/" : "https://mail.ru/folder/") + std::to_string(i % 200);
        comp_c.data.insert(comp_c.data.end(), s1.begin(), s1.end());
        comp_c.offs[i + 1] = comp_c.data.size();

        std::string s2(36, '0');
        for (int k = 0; k < 36; ++k) s2[k] = "0123456789abcdef"[rng() % 16];
        rand_c.data.insert(rand_c.data.end(), s2.begin(), s2.end());
        rand_c.offs[i + 1] = rand_c.data.size();
    }
    auto c1 = build_col_with_guardrail(comp_c, 4, true);
    auto c2 = build_col_with_guardrail(rand_c, 4, true);
    if (c1.bypassed) throw std::runtime_error("Compressible column falsely triggered bypass!");
    if (!c2.bypassed) throw std::runtime_error("Random UUID column failed to trigger <2.0x bypass!");

    for (auto* cp : {&c1, &c2}) {
        const Corpus& ref = (cp == &c1) ? comp_c : rand_c;
        auto p_got = parallel_sort(*cp, 4);
        std::vector<uint32_t> p_ref(ref.N); std::iota(p_ref.begin(), p_ref.end(), 0);
        std::sort(p_ref.begin(), p_ref.end(), [&](uint32_t a, uint32_t b) {
            int c = raw_cmp(ref.ptr(a), ref.len(a), ref.ptr(b), ref.len(b));
            return c != 0 ? (c < 0) : (a < b);
        });
        if (p_got != p_ref) throw std::runtime_error("Sort parity mismatch on e005 self-test!");
        auto tk_got = parallel_topk<true>(*cp, 20, 4);
        std::vector<uint32_t> d_ref(ref.N); std::iota(d_ref.begin(), d_ref.end(), 0);
        std::sort(d_ref.begin(), d_ref.end(), [&](uint32_t a, uint32_t b) {
            int c = raw_cmp(ref.ptr(a), ref.len(a), ref.ptr(b), ref.len(b));
            return c != 0 ? (c > 0) : (a < b);
        });
        d_ref.resize(20);
        if (tk_got != d_ref) throw std::runtime_error("TopK parity mismatch on e005 self-test!");
    }
    std::cout << "[SELF-TEST] PASS: comp_c bypassed=0 (ratio=" << c1.raw_comp_ratio << "), rand_c bypassed=1 (ratio=" << c2.raw_comp_ratio << "), 0 parity errors.\n";
}

}  // namespace lex5

struct Lex5Handle { std::vector<lex5::Corpus> corpora; std::vector<lex5::LexTokCol> cols; };

extern "C" {
void* lex5_create() { return new Lex5Handle(); }
void lex5_destroy(void* h) { delete static_cast<Lex5Handle*>(h); }
int lex5_self_test() { try { lex5::run_self_test(); return 0; } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; } }

int lex5_load_corpus_raw(void* hp, uint32_t N, const uint64_t* offs, const uint8_t* data) {
    auto* h = static_cast<Lex5Handle*>(hp);
    lex5::Corpus c; c.N = N; c.offs.assign(offs, offs + N + 1);
    c.data.assign(data, data + c.offs[N]);
    h->corpora.push_back(std::move(c));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex5_load_corpus_bin(void* hp, const char* path) {
    auto* h = static_cast<Lex5Handle*>(hp);
    h->corpora.push_back(lex5::load_corpus_bin(path));
    return static_cast<int>(h->corpora.size()) - 1;
}

int lex5_build_col(void* hp, int cid, int n_threads, int guardrail,
                   double* out_raw_mb, double* out_comp_mb, double* out_active_mb, double* out_ratio, int* out_bypassed,
                   double* out_tr_ms, double* out_rn_ms, double* out_en_ms) {
    auto* h = static_cast<Lex5Handle*>(hp);
    const auto& raw = h->corpora[cid];
    double tr=0, rn=0, en=0;
    auto col = lex5::build_col_with_guardrail(raw, n_threads, guardrail != 0, &tr, &rn, &en);
    if (out_raw_mb) *out_raw_mb = raw.size_mb();
    if (out_comp_mb) *out_comp_mb = col.bypassed ? raw.size_mb() : col.compressed_mb();
    if (out_active_mb) *out_active_mb = col.active_mb();
    if (out_ratio) *out_ratio = col.raw_comp_ratio;
    if (out_bypassed) *out_bypassed = col.bypassed ? 1 : 0;
    if (out_tr_ms) *out_tr_ms = tr;
    if (out_rn_ms) *out_rn_ms = rn;
    if (out_en_ms) *out_en_ms = en;
    h->cols.push_back(std::move(col));
    return static_cast<int>(h->cols.size()) - 1;
}

void lex5_decode_row(void* hp, int cidx, uint32_t row, char* out_buf, uint32_t cap, uint32_t* out_len) {
    auto* h = static_cast<Lex5Handle*>(hp);
    std::string s = h->cols[cidx].decode_row(row);
    uint32_t l = static_cast<uint32_t>(s.size());
    if (out_len) *out_len = l;
    uint32_t cp = std::min(l, cap);
    if (cp > 0) std::memcpy(out_buf, s.data(), cp);
}

uint64_t lex5_bench_range(void* hp, int cidx, const uint8_t* lo, uint32_t lo_l,
                          const uint8_t* hi, uint32_t hi_l, int half_open, int n_threads, double* out_ms) {
    auto* h = static_cast<Lex5Handle*>(hp); const auto& col = h->cols[cidx];
    uint64_t res = lex5::parallel_range_count(col, lo, lo_l, hi, hi_l, half_open != 0, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex5::Clock::now();
        res = lex5::parallel_range_count(col, lo, lo_l, hi, hi_l, half_open != 0, n_threads);
        ts.push_back(lex5::ms_since(t0, lex5::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_ms) *out_ms = ts[1];
    return res;
}

void lex5_bench_minmax(void* hp, int cidx, int n_threads, uint32_t* out_mn, uint32_t* out_mx, double* out_ms) {
    auto* h = static_cast<Lex5Handle*>(hp); const auto& col = h->cols[cidx];
    auto p = lex5::parallel_minmax_nonempty(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex5::Clock::now(); p = lex5::parallel_minmax_nonempty(col, n_threads);
        ts.push_back(lex5::ms_since(t0, lex5::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_mn) *out_mn = p.first; if (out_mx) *out_mx = p.second; if (out_ms) *out_ms = ts[1];
}

void lex5_bench_topk(void* hp, int cidx, uint32_t K, int desc, int n_threads, uint32_t* out_rows, double* out_ms) {
    auto* h = static_cast<Lex5Handle*>(hp); const auto& col = h->cols[cidx];
    auto res = desc ? lex5::parallel_topk<true>(col, K, n_threads) : lex5::parallel_topk<false>(col, K, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex5::Clock::now();
        res = desc ? lex5::parallel_topk<true>(col, K, n_threads) : lex5::parallel_topk<false>(col, K, n_threads);
        ts.push_back(lex5::ms_since(t0, lex5::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_rows) std::memcpy(out_rows, res.data(), res.size() * 4); if (out_ms) *out_ms = ts[1];
}

uint32_t lex5_bench_latemat(void* hp, int fidx, int oidx, const uint8_t* lo, uint32_t lo_l, const uint8_t* hi, uint32_t hi_l,
                            uint32_t K, int n_threads, uint32_t* out_rows, uint64_t* out_matched, double* out_ms) {
    auto* h = static_cast<Lex5Handle*>(hp); const auto& fc = h->cols[fidx]; const auto& oc = h->cols[oidx];
    uint64_t m = 0; std::vector<std::string> dv;
    auto top = lex5::parallel_latemat_range_topk(fc, oc, lo, lo_l, hi, hi_l, K, n_threads, &m, &dv);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex5::Clock::now();
        top = lex5::parallel_latemat_range_topk(fc, oc, lo, lo_l, hi, hi_l, K, n_threads, &m, &dv);
        ts.push_back(lex5::ms_since(t0, lex5::Clock::now()));
    }
    std::sort(ts.begin(), ts.end());
    if (out_matched) *out_matched = m;
    if (out_rows) std::memcpy(out_rows, top.data(), top.size() * 4);
    if (out_ms) *out_ms = ts[1];
    return static_cast<uint32_t>(top.size());
}

void lex5_bench_sort(void* hp, int cidx, int n_threads, uint32_t* out_perm, double* out_ms) {
    auto* h = static_cast<Lex5Handle*>(hp); const auto& col = h->cols[cidx];
    auto perm = lex5::parallel_sort(col, n_threads);
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        auto t0 = lex5::Clock::now(); perm = lex5::parallel_sort(col, n_threads);
        ts.push_back(lex5::ms_since(t0, lex5::Clock::now()));
    }
    std::sort(ts.begin(), ts.end()); if (out_perm) std::memcpy(out_perm, perm.data(), perm.size() * 4); if (out_ms) *out_ms = ts[1];
}
}  // extern "C"

#ifndef LEX_BUILD_SHARED
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--self-test") { lex5::run_self_test(); return 0; }
    return 0;
}
#endif
