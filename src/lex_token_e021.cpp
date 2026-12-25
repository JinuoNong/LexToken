// vldb27_lex_order_token_e021. Cold ORDER BY (byte_string, row_id) from frozen groups.
// Standalone C++17. Compare cursor resumption, restart and two full-decode baselines.
// Usage: g++ -O3 -std=c++17 -fopenmp lex_token_e021.cpp -o lex_token_e021
//        ./lex_token_e021 --self-test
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

namespace lex21 {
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
    uint32_t row0 = 0;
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
        col.row0 = first;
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

// The sum of live vector capacities at distribution plus each worker's
// reserved sort part. This upper bound excludes allocator/stack overhead,
// offline ingestion, the original compressed column and the verifier.
struct Stats {
    uint64_t entry_bytes=0, keys=0, bins=0, parts=0, output=0, sample=0, offset=0;
    double key_ms=0;
    uint64_t total() const { return keys+bins+parts+output+sample+offset; }
};
// Same splitters, output, bucket layout and sort algorithm for all plans.
struct Entry { uint64_t head; uint32_t extra, id; };
static_assert(sizeof(Entry)==16);
template<class Entry, class Compare>
Ids sample_sort(const std::vector<Entry>& keys, int nt, Compare less, Stats* stats) {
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
    std::vector<size_t> capacities(nt);
    for (int j=0; j<nt; ++j) {
        offset[j+1]=offset[j];
        for (int t=0; t<nt; ++t) offset[j+1]+=bins[t*nt+j].size();
    }
    require(offset.back()==n, "sample sort budget mismatch");
    #pragma omp parallel for num_threads(nt)
    for (int j=0; j<nt; ++j) {
        std::vector<Entry> part;
        part.reserve(offset[j+1]-offset[j]);
        capacities[j]=part.capacity();
        for (int t=0; t<nt; ++t) {
            auto& bin=bins[t*nt+j];
            part.insert(part.end(),bin.begin(),bin.end());
        }
        std::sort(part.begin(),part.end(),less);
        for (size_t k=0; k<part.size(); ++k) perm[offset[j]+k]=part[k].id;
    }
    if (stats) {
        stats->entry_bytes=sizeof(Entry);
        stats->keys=keys.capacity()*sizeof(Entry);
        stats->sample=(sample.capacity()+pivots.capacity())*sizeof(Entry);
        stats->offset=offset.capacity()*4ULL+capacities.capacity()*sizeof(size_t);
        stats->output=perm.capacity()*4ULL;
        stats->bins=bins.capacity()*sizeof(std::vector<Entry>);
        for (const auto& bin:bins) stats->bins+=bin.capacity()*sizeof(Entry);
        stats->parts=std::accumulate(capacities.begin(),capacities.end(),uint64_t(0))*sizeof(Entry);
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

Ids sort_raw(const Raw32Col& raw, int nt, Stats* stats=nullptr) {
    auto t=Clock::now();
    std::vector<Entry> keys(raw.N);
    #pragma omp parallel for num_threads(nt)
    for (uint32_t r=0; r<raw.N; ++r) {
        auto p=raw.ptr(r); auto len=raw.len(r);
        keys[r]={load_be64_pad(p,len,0),load_be32_pad(p,len,8),r};
    }
    if (stats) stats->key_ms=ms_since(t);
    return sample_sort(keys,nt,[&](const Entry& a,const Entry& b) {
        if (a.head!=b.head) return a.head<b.head;
        if (a.extra!=b.extra) return a.extra<b.extra;
        auto x=raw.len(a.id), y=raw.len(b.id);
        if (std::min(x,y)<=12) return x==y ? a.id<b.id : x<y;
        int c=raw_cmp(raw.ptr(a.id)+12,x-12,raw.ptr(b.id)+12,y-12);
        return c==0 ? a.id<b.id : c<0;
    },stats);
}

// A prefix has 32 byte positions. The first 32 bytes can consume at most
// 32 nonempty tokens, so one byte each suffices for skip and offset.
struct PrefixKey {
    uint8_t head[32];
    uint32_t id;
    uint16_t group_len; // high 10 bits: group; low 6 bits: bytes actually copied
    uint8_t skip, off;
    uint32_t group() const { return group_len >> 6; }
    uint32_t used() const { return group_len & 63U; }
};
static_assert(sizeof(PrefixKey)==40);

inline PrefixKey encode_head(const LexTokCol& col, uint32_t g, uint32_t r) {
    PrefixKey k{};
    k.id=col.row0+r;
    const uint32_t start=col.offs[r], end=col.offs[r+1];
    uint32_t i=start, copied=0;
    while (i<end && copied<32) {
        uint16_t t=col.toks[i];
        uint32_t len=col.dict.tok_len[t], take=std::min(32-copied,len);
        std::memcpy(k.head+copied,col.dict.ptr(t),take);
        copied+=take;
        if (take==len) ++i;
        else k.off=static_cast<uint8_t>(take);
    }
    k.group_len=static_cast<uint16_t>((g<<6)|copied);
    k.skip=static_cast<uint8_t>(i-start);
    return k;
}

// Once padded bytes agree, distinguish a true EOF from any trailing NULs.
// If both consumed exactly 32 bytes, either cursor may still be at EOF.
inline int compare_head(const PrefixKey& a,const PrefixKey& b) {
    int c=std::memcmp(a.head,b.head,32);
    return c ? c : int(a.used())-int(b.used());
}

template<bool Resume>
inline int compare_tokens(const Groups& groups,const PrefixKey& a,const PrefixKey& b) {
    const auto& ca=groups[a.group()];
    const auto& cb=groups[b.group()];
    uint32_t ra=a.id-ca.row0, rb=b.id-cb.row0;
    uint32_t i=ca.offs[ra]+(Resume ? a.skip : 0), j=cb.offs[rb]+(Resume ? b.skip : 0);
    const uint32_t end_a=ca.offs[ra+1], end_b=cb.offs[rb+1];
    uint32_t oa=Resume ? a.off : 0, ob=Resume ? b.off : 0;
    const bool same=a.group()==b.group();
    while (i<end_a && j<end_b) {
        uint16_t ta=ca.toks[i], tb=cb.toks[j];
        if (same && !oa && !ob) {
            if (ta==tb) { ++i; ++j; continue; }
            if (tb>ca.dict.subtree_end[ta]) return -1;
            if (ta>ca.dict.subtree_end[tb]) return 1;
        }
        uint32_t left_a=ca.dict.tok_len[ta]-oa, left_b=cb.dict.tok_len[tb]-ob;
        uint32_t m=std::min(left_a,left_b);
        int c=std::memcmp(ca.dict.ptr(ta)+oa,cb.dict.ptr(tb)+ob,m);
        if (c) return c;
        if (m==left_a) { ++i; oa=0; } else oa+=m;
        if (m==left_b) { ++j; ob=0; } else ob+=m;
    }
    return int(j==end_b)-int(i==end_a);
}

template<bool Resume>
Ids compressed_order(const Groups& groups,uint32_t n,int nt,Stats& stats) {
    auto t=Clock::now();
    std::vector<PrefixKey> keys(n);
    #pragma omp parallel for num_threads(nt)
    for (int g=0; g<int(groups.size()); ++g) {
        const auto& col=groups[g];
        for (uint32_t r=0; r<col.N; ++r) keys[col.row0+r]=encode_head(col,g,r);
    }
    stats.key_ms=ms_since(t);
    return sample_sort(keys,nt,[&](const PrefixKey& a,const PrefixKey& b){
        int c=compare_head(a,b);
        if (c==0 && a.used()==32) c=compare_tokens<Resume>(groups,a,b);
        return c ? c<0 : a.id<b.id;
    }, &stats);
}

Ids decoded_order(const Raw32Col& raw,int nt,Stats& stats) {
    auto t=Clock::now();
    std::vector<PrefixKey> keys(raw.N);
    #pragma omp parallel for num_threads(nt)
    for (uint32_t i=0; i<raw.N; ++i) {
        auto& k=keys[i];
        k.id=i;
        k.group_len=static_cast<uint16_t>(std::min(32U,raw.len(i)));
        if (k.used()) std::memcpy(k.head,raw.ptr(i),k.used());
    }
    stats.key_ms=ms_since(t);
    return sample_sort(keys,nt,[&](const PrefixKey& a,const PrefixKey& b){
        int c=compare_head(a,b);
        if (c==0 && a.used()==32)
            c=raw_cmp(raw.ptr(a.id)+32,raw.len(a.id)-32,raw.ptr(b.id)+32,raw.len(b.id)-32);
        return c ? c<0 : a.id<b.id;
    }, &stats);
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
    uint64_t payload=0,dict=0,V=0,copied=0,inside=0,short_rows=0,at_end=0,adj_ties=0;
    // Check every compressed prefix and its cursor independently of timed sorts.
    for (uint32_t g=0; g<groups.size(); ++g) {
        const auto& c=groups[g];
        V+=c.dict.V;
        payload+=4*c.offs.size()+2*c.toks.size()+sizeof(c.raw_bytes)+sizeof(c.row0);
        dict+=c.dict.persistent_bytes();
        for (uint32_t r=0; r<c.N; ++r) {
            auto k=encode_head(c,g,r);
            require(k.id==c.row0+r && k.group()==g,"head row/group");
            auto count=std::min(src.len(k.id),32U);
            require(k.used()==count && (!count || !std::memcmp(k.head,src.ptr(k.id),count)),"wrong prefix");
            uint32_t end=c.offs[r+1],i=c.offs[r]+k.skip;
            require(i<=end && (!k.off || (i<end && k.off<c.dict.tok_len[c.toks[i]])),"bad offset");
            uint32_t used=k.off;
            for (uint32_t z=c.offs[r]; z<i; ++z) used+=c.dict.tok_len[c.toks[z]];
            require(used==count && (i==end)==(count==src.len(k.id)),"bad resume cursor");
            copied+=count; inside+=k.off!=0; short_rows+=count<32; at_end+=i==end;
        }
    }
    for (size_t i=1; i<reference.size(); ++i) {
        auto a=reference[i-1], b=reference[i];
        adj_ties+=src.len(a)>=32 && src.len(b)>=32 && !std::memcmp(src.ptr(a),src.ptr(b),32);
    }
    auto dec=decode(groups,src.N,nt);
    require(dec.data==src.data && std::equal(dec.offs.begin(),dec.offs.end(),src.offs.begin()),"decoder mismatch");
    dec=Raw32Col{};
    constexpr const char* names[]={"resume32","restart32","decode32","decode12"};
    for (int trial=0; trial<reps; ++trial) {
        for (int pos=0; pos<4; ++pos) {
            int arm=(trial+pos)%4;
            Raw32Col raw;
            Ids perm;
            Stats stats;
            auto t0=Clock::now();
            if (arm>=2) raw=decode(groups,src.N,nt);
            auto t1=Clock::now();
            if (arm==0) perm=compressed_order<true>(groups,src.N,nt,stats);
            if (arm==1) perm=compressed_order<false>(groups,src.N,nt,stats);
            if (arm==2) perm=decoded_order(raw,nt,stats);
            if (arm==3) perm=sort_raw(raw,nt,&stats);
            auto t2=Clock::now();
            verify(perm,reference);
            uint64_t decoded=raw.offs.capacity()*4ULL+raw.data.capacity();
            std::cout<<"{\"G\":"<<G<<",\"trial\":"<<trial<<",\"pos\":"<<pos<<",\"arm\":\""<<names[arm]
                     <<"\",\"prep_ms\":"<<ms_since(t0,t1)<<",\"sort_ms\":"<<ms_since(t1,t2)
                     <<",\"key_ms\":"<<stats.key_ms<<",\"cold_ms\":"<<ms_since(t0,t2)
                     <<",\"entry_bytes\":"<<stats.entry_bytes<<",\"decoded_bytes\":"<<decoded
                     <<",\"keys_bytes\":"<<stats.keys<<",\"bins_bytes\":"<<stats.bins
                     <<",\"parts_bytes\":"<<stats.parts<<",\"output_bytes\":"<<stats.output
                     <<",\"sample_bytes\":"<<stats.sample<<",\"offset_bytes\":"<<stats.offset
                     <<",\"extra_bytes\":"<<decoded+stats.total()<<",\"verified_rows\":"<<perm.size()<<"}"<<std::endl;
        }
    }
    std::cout<<"{\"G\":"<<G<<",\"sum_V\":"<<V<<",\"payload_bytes\":"<<payload
             <<",\"dict_bytes\":"<<dict<<",\"copied_prefix_bytes\":"<<copied
             <<",\"within_token_rows\":"<<inside<<",\"short_rows\":"<<short_rows
             <<",\"prefix_exhausted_rows\":"<<at_end<<",\"adjacent_32b_ties\":"<<adj_ties
             <<",\"ingest_ms\":"<<ingest<<",\"verified_rows\":"<<src.N<<"}"<<std::endl;
}

void self_test() {
    std::vector<std::string> rows;
    std::vector<std::string> examples={"","a","ab","aaa","A","abc","abcdefghijklm","abcdefghijkln",
                   std::string("a\0",2),std::string("a\0b",3),"\xff","\xff\xff","zz","z","ab"};
    for (int len: {1,11,12,13,30,31,32,33,34,63,64,65,255,259,2049}) {
        std::string zeros(len,'\0');
        examples.push_back(zeros);
        examples.push_back(zeros+"\xff");
        examples.push_back(std::string(len,'a'));
        examples.push_back(std::string(len,'a')+std::string("\0b",2));
    }
    for (int i=0; i<1207; ++i) rows.push_back(examples[(i*7)%examples.size()]);
    auto src=make_corpus_from_vec(rows);
    Raw32Col raw; raw.from_corpus(src);
    auto truth=reference_order(raw,2);
    auto swapped=truth;
    std::swap(swapped[0],swapped[1]);
    bool rejected=false;
    try { verify(swapped,truth); } catch (const std::runtime_error&) { rejected=true; }
    require(rejected,"swapped equal-value row IDs not rejected");

    // The same 32-byte all-NUL head ends inside a token on the left and
    // exactly after 32 single-byte tokens on the right. EOF sorts before NUL.
    Groups split(2);
    std::string z(32,'\0');
    split[0].dict.finalize_sorted({z+std::string(1,'\0'),z+"a",z+"b"});
    split[0].offs={0,1,2,3}; split[0].toks={2,1,0}; split[0].N=3;
    split[1].dict.finalize_sorted({std::string(1,'\0'),"a","b"});
    split[1].row0=3; split[1].N=3;
    split[1].offs={0,32,65,98}; split[1].toks.assign(98,0);
    split[1].toks[64]=1; split[1].toks[97]=2;
    auto left=encode_head(split[0],0,1), right=encode_head(split[1],1,1);
    require(!left.skip && left.off==32 && right.skip==32 && !right.off,"boundary cursors");
    require(compare_tokens<true>(split,left,right)==0,"noncanonical tie");
    right.skip=31;
    require(compare_tokens<true>(split,left,right)!=0,"corrupted cursor not detected");
    auto s=encode_head(split[0],0,2), t=encode_head(split[1],1,0);
    require(!compare_head(s,t) && s.id<t.id && compare_tokens<true>(split,s,t)>0,"head-only control");
    Stats stats;
    verify(compressed_order<true>(split,6,2,stats),Ids{3,2,1,4,0,5});
    verify(compressed_order<false>(split,6,2,stats),Ids{3,2,1,4,0,5});
    run_config(src,truth,5,2,1);
    std::cout<<"{\"self_test\":\"PASS\",\"negative_controls\":3}"<<std::endl;
}
} // namespace lex21

int main(int argc,char** argv) {
    using namespace lex21;
    try {
        omp_set_dynamic(0);
        std::cout<<std::setprecision(12);
        if (argc==2 && std::string(argv[1])=="--self-test") { self_test(); return 0; }
        require(argc>=4,"Usage: lex_token_e021 THREADS REPS G [G ...] < binary_column");
        int nt=std::stoi(argv[1]),reps=std::stoi(argv[2]);
        require(nt>=1 && nt<=64 && reps>=4 && reps%4==0,"threads or repetitions");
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
        std::cerr<<"e021: "<<ex.what()<<std::endl;
        return 1;
    }
}
