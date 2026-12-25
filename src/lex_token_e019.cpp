// vldb27_lex_order_token_e019. Cold ORDER BY (byte_string, row_id) from frozen groups.
// Standalone C++17. Local vocabulary learner and final-only tree follow e017.
// Usage: g++ -O3 -std=c++17 -fopenmp lex_token_e019.cpp -o lex_token_e019
//        ./lex_token_e019 --self-test
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>
#include <omp.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#define UNLIKELY(x) __builtin_expect(!!(x), 0)

namespace lex19 {
using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;
inline double ms_since(Clock::time_point a, Clock::time_point b = Clock::now()) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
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
struct Corpus {
    uint32_t N = 0;
    std::vector<uint64_t> offs;
    std::vector<uint8_t> data;
    inline const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    inline uint32_t len(uint32_t i) const { return static_cast<uint32_t>(offs[i + 1] - offs[i]); }

};

Corpus make_corpus_from_vec(const std::vector<std::string>& v) {
    Corpus c;
    c.N = static_cast<uint32_t>(v.size());
    c.offs.resize(static_cast<size_t>(c.N) + 1, 0);
    uint64_t tot = 0;
    for (uint32_t i = 0; i < c.N; ++i) { c.offs[i] = tot; tot += v[i].size(); }
    c.offs[c.N] = tot;
    c.data.resize(tot);
    for (uint32_t i = 0; i < c.N; ++i)
        if (!v[i].empty()) std::memcpy(c.data.data() + c.offs[i], v[i].data(), v[i].size());
    return c;
}

struct Raw32Col {
    uint32_t N = 0;
    std::vector<uint32_t> offs;
    std::vector<uint8_t> data;
    inline const uint8_t* ptr(uint32_t i) const { return data.data() + offs[i]; }
    inline uint32_t len(uint32_t i) const { return offs[i + 1] - offs[i]; }

    void from_corpus(const Corpus& c) {
        N = c.N;
        offs.resize(static_cast<size_t>(N) + 1);
        for (uint32_t i = 0; i <= N; ++i) offs[i] = static_cast<uint32_t>(c.offs[i]);
        data = c.data;
    }
};

struct LexDict {
    static constexpr uint32_t MAX_TOK_LEN = 255;
    uint32_t V = 0, max_len = 1;
    std::vector<std::string> toks;
    std::vector<uint8_t> tok_len;
    std::vector<uint32_t> arena_offs;
    std::vector<uint8_t> arena;
    std::vector<uint16_t> subtree_end;
    uint32_t b_lo[257]{};

    size_t persistent_bytes() const {
        if (V == 0) return 0;
        return arena.size() + arena_offs.size() * 4ULL + tok_len.size() + subtree_end.size() * 2ULL + sizeof(b_lo);
    }

    void finalize_sorted(std::vector<std::string> raw_unique_sorted) {
        toks = std::move(raw_unique_sorted);
        V = static_cast<uint32_t>(toks.size());
        if (V == 0 || V > 65535) throw std::runtime_error("LexDict V out of range");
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
        for (uint32_t i = 0; i < V; ++i) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(toks[i].data());
            std::memcpy(arena.data() + arena_offs[i], p, tok_len[i]);
        }
        std::vector<uint32_t> stk; stk.reserve(64);
        for (uint32_t i = 0; i < V; ++i) {
            while (!stk.empty()) {
                uint32_t top = stk.back();
                if (toks[i].size() > toks[top].size() &&
                    std::memcmp(toks[i].data(), toks[top].data(), toks[top].size()) == 0) break;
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

struct TokEncoderTrie {
    struct Node { int32_t tok = -1; int32_t ch[256]; Node() { std::fill(std::begin(ch), std::end(ch), -1); } };
    std::vector<Node> nodes;
    void build(const LexDict& d) {
        nodes.clear(); nodes.reserve(d.V * 2 + 16); nodes.emplace_back();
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
    LexDict dict;
    std::vector<uint32_t> offs;
    std::vector<uint16_t> toks;
};

struct FlatPairTable {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals, dirty;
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
        auto ok = std::move(keys); auto ov = std::move(vals); auto od = std::move(dirty);
        init_pow2(new_cap);
        for (uint32_t i : od) {
            uint64_t k = ok[i]; uint32_t v = ov[i];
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
                uint64_t rk = counts.keys[idx] - 1ULL;
                uint32_t a = static_cast<uint32_t>(rk >> 32), b = static_cast<uint32_t>(rk & 0xFFFFFFFFULL);
                if (vocab[a].size() + vocab[b].size() <= 64) top.emplace_back(cnt, rk);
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

struct GenuineUnion {
    uint32_t U = 0;
    std::vector<std::pair<uint16_t, uint16_t>> u_ref;
    std::vector<std::vector<uint32_t>> g_rank;
    std::vector<uint32_t> g_sub_end;
    uint64_t merge_inputs = 0;
};

GenuineUnion build_union_zerocopy(const std::vector<LexTokCol>& dicts, int n_threads) {
    uint32_t D = static_cast<uint32_t>(dicts.size());
    GenuineUnion ub;
    ub.g_rank.resize(D);
    size_t total_v = 0;
    for (uint32_t d = 0; d < D; ++d) { ub.g_rank[d].resize(dicts[d].dict.V); total_v += dicts[d].dict.V; }
    struct Ref { uint16_t d; uint16_t t; };
    auto ref_sv = [&](const Ref& r) -> std::string_view {
        return std::string_view(reinterpret_cast<const char*>(dicts[r.d].dict.ptr(r.t)), dicts[r.d].dict.tok_len[r.t]);
    };
    auto cmp_ref = [&](const Ref& a, const Ref& b) {
        std::string_view sa = ref_sv(a), sb = ref_sv(b);
        int c = raw_cmp(reinterpret_cast<const uint8_t*>(sa.data()), static_cast<uint32_t>(sa.size()),
                        reinterpret_cast<const uint8_t*>(sb.data()), static_cast<uint32_t>(sb.size()));
        if (c != 0) return c < 0;
        return (a.d != b.d) ? (a.d < b.d) : (a.t < b.t);
    };
    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(D)));
    std::vector<std::vector<Ref>> chunks(nt);
    {
        std::vector<std::thread> ts;
        for (int th = 0; th < nt; ++th) {
            uint32_t ds = static_cast<uint32_t>((static_cast<uint64_t>(th) * D) / nt);
            uint32_t de = static_cast<uint32_t>((static_cast<uint64_t>(th + 1) * D) / nt);
            ts.emplace_back([&, th, ds, de]() {
                size_t sv = 0; for (uint32_t d = ds; d < de; ++d) sv += dicts[d].dict.V;
                chunks[th].reserve(sv);
                for (uint32_t d = ds; d < de; ++d)
                    for (uint32_t t = 0; t < dicts[d].dict.V; ++t)
                        chunks[th].push_back({static_cast<uint16_t>(d), static_cast<uint16_t>(t)});
                std::sort(chunks[th].begin(), chunks[th].end(), cmp_ref);
            });
        }
        for (auto& th : ts) th.join();
    }
    // Balanced binary-tree parallel merge (instead of sequential O(nt) cascade!)
    while (chunks.size() > 1) {
        size_t pairs = chunks.size() / 2;
        std::vector<std::vector<Ref>> next_chunks(pairs + (chunks.size() % 2));
        std::vector<std::thread> ts;
        for (size_t p = 0; p < pairs; ++p) {
            ts.emplace_back([&, p]() {
                auto& L = chunks[2 * p]; auto& R = chunks[2 * p + 1];
                next_chunks[p].reserve(L.size() + R.size());
                std::merge(L.begin(), L.end(), R.begin(), R.end(), std::back_inserter(next_chunks[p]), cmp_ref);
                std::vector<Ref>().swap(L); std::vector<Ref>().swap(R);
            });
        }
        for (auto& th : ts) th.join();
        if (chunks.size() % 2 == 1) next_chunks.back() = std::move(chunks.back());
        chunks.swap(next_chunks);
    }
    std::vector<Ref> all = std::move(chunks[0]);
    ub.u_ref.reserve(total_v / 4 + 1024);
    uint32_t u_id = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        if (i == 0 || ref_sv(all[i - 1]) != ref_sv(all[i])) {
            if (i > 0) ++u_id;
            ub.u_ref.emplace_back(all[i].d, all[i].t);
        }
        ub.g_rank[all[i].d][all[i].t] = u_id;
    }
    ub.U = static_cast<uint32_t>(ub.u_ref.size());
    std::vector<Ref>().swap(all);

    ub.g_sub_end.resize(ub.U);
    std::vector<uint32_t> stk; stk.reserve(256);
    for (uint32_t i = 0; i < ub.U; ++i) {
        std::string_view wi = ref_sv({ub.u_ref[i].first, ub.u_ref[i].second});
        while (!stk.empty()) {
            std::string_view wp = ref_sv({ub.u_ref[stk.back()].first, ub.u_ref[stk.back()].second});
            if (wp.size() <= wi.size() && std::memcmp(wp.data(), wi.data(), wp.size()) == 0) break;
            ub.g_sub_end[stk.back()] = i - 1U; stk.pop_back();
        }
        stk.push_back(i);
    }
    while (!stk.empty()) { ub.g_sub_end[stk.back()] = ub.U - 1U; stk.pop_back(); }
    std::vector<std::pair<uint16_t, uint16_t>>().swap(ub.u_ref);
    return ub;
}

template<bool Global>
inline int compare_rows(const std::vector<LexTokCol>& rgs, const GenuineUnion& ub,
                              uint16_t ga, uint32_t ra, uint16_t gb, uint32_t rb) {
    const auto& ca = rgs[ga];
    const auto& cb = rgs[gb];
    const uint16_t* xa = ca.toks.data() + ca.offs[ra];
    const uint16_t* xb = cb.toks.data() + cb.offs[rb];
    uint32_t la = ca.offs[ra + 1] - ca.offs[ra];
    uint32_t lb = cb.offs[rb + 1] - cb.offs[rb];
    if (ga == gb) return lex_dict_cmp_tok_streams(ca.dict, xa, la, xb, lb, 0, nullptr);
    const uint32_t* gra = Global ? ub.g_rank[ga].data() : nullptr;
    const uint32_t* grb = Global ? ub.g_rank[gb].data() : nullptr;
    const uint32_t* gse = ub.g_sub_end.data();
    uint32_t i = 0, j = 0, oa = 0, ob = 0;
    while (true) {
        if (Global && oa == 0 && ob == 0) {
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


using Groups = std::vector<LexTokCol>;
uint32_t boundary(uint32_t i, uint32_t n, uint32_t parts) {
    return static_cast<uint32_t>(uint64_t(i) * n / parts);
}
Groups train(const Corpus& src, int G, int nt) {
    require(G > 0 && G <= 1024 && src.N >= uint32_t(G), "group count");
    require((src.N + G - 1) / G <= (1u << 22), "local row ID too large");
    Groups groups(G);
    #pragma omp parallel for num_threads(nt) schedule(dynamic)
    for (int g = 0; g < G; ++g) {
        auto first = boundary(g, src.N, G), last = boundary(g+1, src.N, G);
        Corpus part;
        part.N = last - first;
        for (auto i = first; i <= last; ++i) part.offs.push_back(src.offs[i]-src.offs[first]);
        part.data.assign(src.data.begin() + src.offs[first], src.data.begin() + src.offs[last]);
        auto vocab = train_tok_vocab_fast(part, 16384, 50000);
        std::sort(vocab.begin(), vocab.end());
        auto& col = groups[g];
        col.N = part.N;
        col.raw_bytes = part.data.size();
        col.dict.finalize_sorted(std::move(vocab));
        TokEncoderTrie trie;
        trie.build(col.dict);
        col.offs.resize(part.N + 1);
        col.toks.reserve(part.data.size()/4 + 1);
        for (uint32_t i = 0; i < part.N; ++i) {
            if (part.len(i)) trie.encode(part.ptr(i), part.len(i), col.toks);
            col.offs[i+1] = static_cast<uint32_t>(col.toks.size());
        }
        col.toks.shrink_to_fit();
        std::vector<std::string>().swap(col.dict.toks);
    }
    return groups;
}

// The leaves are already sorted. Emit one representative for each spelling
// at every internal node. An edge maps a child rank to its parent rank.
// Composing the edges downwards gives the final rank of each local token.
GenuineUnion merge_unique(const Groups& groups, int nt) {
    GenuineUnion u;
    auto word = [&](uint32_t ref) {
        const auto& d = groups[ref >> 16].dict;
        auto t = static_cast<uint16_t>(ref);
        return std::string_view(reinterpret_cast<const char*>(d.ptr(t)), d.tok_len[t]);
    };
    std::vector<Ids> level(groups.size());
    std::vector<std::vector<Ids>> maps;
    #pragma omp parallel for num_threads(nt)
    for (int g=0; g<int(groups.size()); ++g) {
        level[g].resize(groups[g].dict.V);
        std::iota(level[g].begin(), level[g].end(), uint32_t(g) << 16);
    }
    while (level.size()>1) {
        for (const auto& v: level) u.merge_inputs += v.size();
        std::vector<Ids> next((level.size()+1)/2);
        auto& edges = maps.emplace_back(level.size());
        #pragma omp parallel for num_threads(nt) schedule(dynamic)
        for (int k=0; k<int(next.size()); ++k) {
            int a = 2*k, b = a+1;
            auto& out = next[k];
            if (b == int(level.size())) {
                out = std::move(level[a]);
                continue; // implicit identity for unpaired child
            }
            const auto& x = level[a]; const auto& y = level[b];
            out.reserve(x.size()+y.size());
            edges[a].resize(x.size()); edges[b].resize(y.size());
            uint32_t i=0, j=0;
            while (i<x.size() || j<y.size()) {
                int sign = (j==y.size() ? -1 : i==x.size() ? 1 : word(x[i]).compare(word(y[j])));
                const auto r = static_cast<uint32_t>(out.size());
                out.push_back(sign<=0 ? x[i] : y[j]);
                if (sign<=0) edges[a][i++] = r;
                if (sign>=0) edges[b][j++] = r;
            }
        }
        level.swap(next);
    }
    const auto& root = level.front();
    u.U = static_cast<uint32_t>(root.size());
    u.g_sub_end.resize(u.U, u.U-1);
    Ids stack;
    for (uint32_t i=0; i<u.U; ++i) {
        auto w = word(root[i]);
        while (!stack.empty()) {
            auto p = word(root[stack.back()]);
            if (p.size() <= w.size() && std::memcmp(p.data(),w.data(),p.size()) == 0) break;
            u.g_sub_end[stack.back()] = i-1;
            stack.pop_back();
        }
        stack.push_back(i);
    }
    // The highest map already contains global ranks.
    if (maps.empty()) {
        u.g_rank.emplace_back(root.size());
        std::iota(u.g_rank[0].begin(),u.g_rank[0].end(),0u);
        return u;
    }
    u.g_rank = std::move(maps.back());
    maps.pop_back();
    while (!maps.empty()) {
        auto& edge = maps.back();
        #pragma omp parallel for num_threads(nt)
        for (int k=0; k<int(edge.size()); ++k) {
            if (edge[k].empty()) edge[k] = std::move(u.g_rank[k/2]);
            else for (uint32_t& v: edge[k]) v = u.g_rank[k/2][v];
        }
        u.g_rank = std::move(edge);
        maps.pop_back();
    }
    return u;
}

// Same splitters, output, bucket layout and sort algorithm for all plans.
struct Entry { uint64_t head; uint32_t extra, id; };
static_assert(sizeof(Entry)==16);
template<class Compare>
Ids sample_sort(const std::vector<Entry>& keys, int nt, Compare less) {
    uint32_t n=static_cast<uint32_t>(keys.size()), m=std::min(n, uint32_t(nt*64));
    std::vector<Entry> sample(m), pivots;
    for (uint32_t i=0; i<m; ++i) sample[i]=keys[boundary(i,n,m)];
    std::sort(sample.begin(),sample.end(),less);
    for (int t=1; t<nt; ++t) pivots.push_back(sample[boundary(t,m,nt)]);
    std::vector<std::vector<Entry>> bins(nt*nt);
    #pragma omp parallel for num_threads(nt)
    for (int t=0; t<nt; ++t) {
        const auto a=boundary(t,n,nt), b=boundary(t+1,n,nt);
        for (int j=0; j<nt; ++j) bins[t*nt+j].reserve((b-a)/nt+64);
        for (uint32_t i=a; i<b; ++i) {
            auto k=std::lower_bound(pivots.begin(),pivots.end(),keys[i],less)-pivots.begin();
            bins[t*nt+k].push_back(keys[i]);
        }
    }
    Ids offset(nt+1), perm(n);
    for (int j=0; j<nt; ++j) {
        offset[j+1]=offset[j];
        for (int t=0; t<nt; ++t) offset[j+1]+=bins[t*nt+j].size();
    }
    require(offset.back()==n, "sample sort budget mismatch");
    #pragma omp parallel for num_threads(nt)
    for (int j=0; j<nt; ++j) {
        std::vector<Entry> part;
        part.reserve(offset[j+1]-offset[j]);
        for (int t=0; t<nt; ++t) {
            auto& bin=bins[t*nt+j];
            part.insert(part.end(),bin.begin(),bin.end());
        }
        std::sort(part.begin(),part.end(),less);
        for (size_t k=0; k<part.size(); ++k) perm[offset[j]+k]=part[k].id;
    }
    return perm;
}

Raw32Col decode(const Groups& groups, uint32_t n, int nt) {
    // Only recorded uncompressed byte counts per group are used. Row lengths,
    // offsets, and every decoded byte are reconstructed inside the timer.
    Ids base(groups.size()+1);
    for (size_t g=0; g<groups.size(); ++g) base[g+1] = base[g]+groups[g].raw_bytes;
    Raw32Col raw;
    raw.N=n;
    raw.offs.resize(n+1);
    raw.data.resize(base.back());
    raw.offs[n]=base.back();
    #pragma omp parallel for num_threads(nt) schedule(dynamic)
    for (int g=0; g<int(groups.size()); ++g) {
        const auto& col=groups[g];
        uint32_t cur=base[g], start=boundary(g,n,groups.size());
        for (uint32_t r=0; r<col.N; ++r) {
            raw.offs[start+r]=cur;
            for (auto k=col.offs[r]; k<col.offs[r+1]; ++k) {
                auto tok=col.toks[k];
                auto len=col.dict.tok_len[tok];
                const auto* src=col.dict.ptr(tok);
                // Short-token overcopy stays in this group's output partition.
                if (len<=16 && cur+16<=base[g+1] && col.dict.arena_offs[tok]+16<=col.dict.arena.size())
                    std::memcpy(raw.data.data()+cur,src,16);
                else std::memcpy(raw.data.data()+cur,src,len);
                cur+=len;
            }
        }
        if (cur!=base[g+1]) std::abort();
    }
    return raw;
}

Ids sort_raw(const Raw32Col& raw, int nt) {
    std::vector<Entry> keys(raw.N);
    #pragma omp parallel for num_threads(nt)
    for (uint32_t r=0; r<raw.N; ++r) {
        auto p=raw.ptr(r); auto len=raw.len(r);
        keys[r]={load_be64_pad(p,len,0),load_be32_pad(p,len,8),r};
    }
    return sample_sort(keys,nt,[&](const Entry& a,const Entry& b) {
        if (a.head!=b.head) return a.head<b.head;
        if (a.extra!=b.extra) return a.extra<b.extra;
        auto x=raw.len(a.id), y=raw.len(b.id);
        if (std::min(x,y)<=12) return x==y ? a.id<b.id : x<y;
        int c=raw_cmp(raw.ptr(a.id)+12,x-12,raw.ptr(b.id)+12,y-12);
        return c==0 ? a.id<b.id : c<0;
    });
}

template<bool Global>
Ids sort_compressed(const Groups& groups, const GenuineUnion& u, uint32_t n, int nt) {
    std::vector<Entry> keys(n);
    #pragma omp parallel for num_threads(nt)
    for (int g=0; g<int(groups.size()); ++g) {
        const auto& col=groups[g];
        uint32_t base=boundary(g,n,groups.size());
        for (uint32_t r=0; r<col.N; ++r) {
            auto i=col.offs[r], end=col.offs[r+1];
            uint64_t head=0;
            if constexpr(Global) {
                // 0 denotes EOF, positive ranks are shifted by one.
                if (i<end) head=uint64_t(u.g_rank[g][col.toks[i]]+1)<<32;
                if (i+1<end) head|=u.g_rank[g][col.toks[i+1]]+1;
            } else {
                // Direct comparator gets an 8-byte inline prefix on equal space.
                uint8_t bytes[8]{};
                uint32_t count=0;
                while (i<end && count<8) {
                    auto t=col.toks[i++];
                    auto size=std::min<uint32_t>(8-count,col.dict.tok_len[t]);
                    std::memcpy(bytes+count,col.dict.ptr(t),size);
                    count+=size;
                }
                head=load_be64_pad(bytes,8,0);
            }
            keys[base+r]={head,(uint32_t(g)<<22)|r,base+r};
        }
    }
    return sample_sort(keys,nt,[&](const Entry& a,const Entry& b) {
        if (a.head!=b.head) {
            if constexpr (!Global) return a.head<b.head;
            const int shift=((a.head^b.head)>>32) ? 32 : 0;
            auto x=uint32_t(a.head>>shift), y=uint32_t(b.head>>shift);
            auto lo=std::min(x,y), hi=std::max(x,y);
            if (!lo || hi-1>u.g_sub_end[lo-1]) return x<y;
        }
        constexpr uint32_t mask=(1u<<22)-1;
        int c=compare_rows<Global>(groups,u,a.extra>>22,a.extra&mask,b.extra>>22,b.extra&mask);
        return c==0 ? a.id<b.id : c<0;
    });
}

void verify(const Ids& result, const Ids& reference) {
    if (result != reference) throw std::runtime_error("wrong row-ID permutation");
}
Ids reference_order(const Raw32Col& raw, int nt) {
    auto order=sort_raw(raw,nt);
    std::vector<bool> seen(raw.N);
    require(order.size()==raw.N,"wrong reference length");
    for (size_t i=0; i<order.size(); ++i) {
        uint32_t r=order[i];
        require(r<raw.N && !seen[r],"invalid reference ID");
        seen[r]=true;
        if (!i) continue;
        auto p=order[i-1];
        int c=raw_cmp(raw.ptr(p),raw.len(p),raw.ptr(r),raw.len(r));
        require(c<0 || (c==0 && p<r),"reference violates byte and row-ID order");
    }
    return order;
}

void run_config(const Corpus& src, const Ids& reference, int G, int nt, int reps) {
    auto start=Clock::now();
    Groups groups=train(src,G,nt);
    double ingest=ms_since(start);
    uint64_t payload=0,dict=0,V=0;
    for (const auto& c: groups) {
        V+=c.dict.V;
        payload+=4*c.offs.size()+2*c.toks.size()+sizeof(c.raw_bytes);
        dict+=c.dict.persistent_bytes();
    }
    // Outside query timing, verify all tokens and every resulting row offset.
    auto dec=decode(groups,src.N,nt);
    require(dec.data==src.data && std::equal(dec.offs.begin(),dec.offs.end(),src.offs.begin()),"decoder mismatch");
    dec=Raw32Col{};
    uint32_t U=0;
    uint64_t merge_inputs=0;
    constexpr const char* names[]={"direct","decode","tree","early"};
    for (int trial=0; trial<reps; ++trial) {
        // Rotate order so each arm occupies each position once per four trials.
        GenuineUnion check;
        for (int pos=0; pos<4; ++pos) {
            int arm=(trial+pos)%4;
            Raw32Col raw;
            GenuineUnion u;
            Ids perm;
            auto t0=Clock::now();
            if (arm==1) raw=decode(groups,src.N,nt);
            if (arm==2) u=build_union_zerocopy(groups,nt);
            if (arm==3) u=merge_unique(groups,nt);
            auto t1=Clock::now();
            if (arm==0) perm=sort_compressed<false>(groups,u,src.N,nt);
            else if (arm==1) perm=sort_raw(raw,nt);
            else perm=sort_compressed<true>(groups,u,src.N,nt);
            auto t2=Clock::now();
            verify(perm,reference);
            if (arm>=2) {
                require(!U || U==u.U,"union cardinality mismatch");
                U=u.U;
                if (arm==3) merge_inputs=u.merge_inputs;
                if (check.U) require(check.g_rank==u.g_rank && check.g_sub_end==u.g_sub_end,"rank or endpoint mismatch");
                else check=std::move(u);
            }
            std::cout<<"{\"G\":"<<G<<",\"trial\":"<<trial<<",\"pos\":"<<pos<<",\"arm\":\""<<names[arm]
                     <<"\",\"prep_ms\":"<<ms_since(t0,t1)<<",\"sort_ms\":"<<ms_since(t1,t2)
                     <<",\"cold_ms\":"<<ms_since(t0,t2)<<",\"verified_rows\":"<<perm.size()<<"}"<<std::endl;
        }
    }
    std::cout<<"{\"G\":"<<G<<",\"sum_V\":"<<V<<",\"U\":"<<U<<",\"payload_bytes\":"<<payload
             <<",\"dict_bytes\":"<<dict<<",\"aux_bytes\":"<<4*(V+U)<<",\"merge_inputs\":"<<merge_inputs
             <<",\"ingest_ms\":"<<ingest<<",\"union_maps_equal\":true}"<<std::endl;
}

void self_test() {
    std::vector<std::string> rows;
    const std::vector<std::string> examples={"","a","ab","aaa","A","abc","abcdefghijklm","abcdefghijkln",
                   std::string("a\0",2),std::string("a\0b",3),"\xff","\xff\xff","zz","z","ab"};
    for (int i=0; i<151; ++i) rows.push_back(examples[(i*7)%examples.size()]);
    auto src=make_corpus_from_vec(rows);
    Raw32Col raw; raw.from_corpus(src);
    auto truth=reference_order(raw,2);
    auto swapped=truth;
    std::swap(swapped[0],swapped[1]);
    bool rejected=false;
    try { verify(swapped,truth); } catch (const std::runtime_error&) { rejected=true; }
    require(rejected,"swapped equal-value row IDs not rejected");
    // A naive rank comparison misorders [a,z] and [ab] at their first token.
    Groups split(2);
    split[0].dict.finalize_sorted({"a","z"});
    split[1].dict.finalize_sorted({"ab","az"});
    split[0].offs={0,2,4}; split[0].toks={0,1,0,1}; split[0].N=2;
    split[1].offs={0,1,2}; split[1].toks={0,1}; split[1].N=2;
    auto u=merge_unique(split,2);
    require(u.g_rank[0][0]<u.g_rank[1][0] && compare_rows<true>(split,u,0,0,1,0)>0,"naive rank control");
    require(compare_rows<true>(split,u,0,0,1,1)==0,"noncanonical tie");
    verify(sort_compressed<true>(split,u,4,2),Ids{2,0,1,3});
    verify(sort_compressed<false>(split,{},4,2),Ids{2,0,1,3});
    run_config(src,truth,5,2,1);
    std::cout<<"{\"self_test\":\"PASS\",\"negative_controls\":2}"<<std::endl;
}
} // namespace lex19

int main(int argc,char** argv) {
    using namespace lex19;
    try {
        omp_set_dynamic(0);
        std::cout<<std::setprecision(12);
        if (argc==2 && std::string(argv[1])=="--self-test") { self_test(); return 0; }
        require(argc>=4,"Usage: lex_token_e019 THREADS REPS G [G ...] < binary_column");
        int nt=std::stoi(argv[1]),reps=std::stoi(argv[2]);
        require(nt>=1 && nt<=64 && reps>=3,"threads or repetitions");
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);
#endif
        std::ios::sync_with_stdio(false);
        Corpus src;
        auto read=[](void* p,size_t n) {
            if (n && !std::cin.read(static_cast<char*>(p),n)) throw std::runtime_error("truncated column");
        };
        read(&src.N,4);
        require(src.N && src.N<=5000000,"row count");
        src.offs.resize(src.N+1);
        read(src.offs.data(),src.offs.size()*8);
        require(src.offs.front()==0 && src.offs.back()<UINT32_MAX-64 && std::is_sorted(src.offs.begin(),src.offs.end()),"offsets");
        src.data.resize(src.offs.back());
        read(src.data.data(),src.data.size());
        Raw32Col raw; raw.from_corpus(src);
        auto truth=reference_order(raw,nt);
        for (int trial=0; trial<reps; ++trial) {
            auto t=Clock::now();
            auto perm=sort_raw(raw,nt);
            double ms=ms_since(t);
            verify(perm,truth);
            std::cout<<"{\"raw_sort_ms\":"<<ms<<",\"trial\":"<<trial<<",\"verified_rows\":"<<perm.size()<<"}"<<std::endl;
        }
        raw=Raw32Col{};
        for (int i=3; i<argc; ++i) run_config(src,truth,std::stoi(argv[i]),nt,reps);
    } catch(const std::exception& ex) {
        std::cerr<<"e019: "<<ex.what()<<std::endl;
        return 1;
    }
}
