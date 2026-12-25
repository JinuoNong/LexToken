// Exact prefix comparisons on independently encoded columns.
// Frozen coprime Tok65K trainer and trie, standalone for reproducibility.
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

// Two endpoints for full tokens. For residuals, store two cuts among full tokens
// of the opposite dictionary, never a rank in an expanded suffix dictionary.
#include <fstream>
#include <omp.h>
using namespace std;
using Id = uint16_t;
using View = string_view;
void check(bool ok, const char* msg) { if (!ok) throw runtime_error(msg); }
struct LexDict {
    uint32_t V=0;
    vector<string> toks;
    vector<uint8_t> len;
    vector<uint32_t> base{0};
    vector<uint8_t> bytes;
    void init(vector<string> words) {
        sort(words.begin(),words.end());
        words.erase(unique(words.begin(),words.end()),words.end());
        check(!words.empty() && words.size()<=65535,"invalid vocabulary size");
        V=words.size(); toks=move(words);
        for (auto& w:toks) {
            check(w.size() && w.size()<=255,"invalid length");
            len.push_back(w.size());
            bytes.insert(bytes.end(),w.begin(),w.end());
            base.push_back(bytes.size());
        }
    }
};
struct LexTokCol { LexDict dict; vector<uint32_t> offs; vector<Id> toks; };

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


// x is strictly to the left of y for every continuation of either.
inline bool before(View x, View y) { return x.compare(0,min(x.size(),y.size()),y,0,min(x.size(),y.size()))<0; }
inline bool pref(View x, View y) { return y.size()>=x.size() && y.substr(0,x.size())==x; }
struct Cut { Id past, closed; };
static_assert(sizeof(Cut)==4);
struct Side {
    vector<Id> end,lb,eq,post;
    vector<Cut> cuts;
    size_t size() const { return 2*(end.size()+lb.size()+eq.size()+post.size())+4*cuts.size(); }
};
struct Bridge { Side a,b; size_t size() const {return a.size()+b.size();} };
enum Plan {Direct, Five, Two, Residual};
const char* names[]={"direct","five","two","residual"};

// Closed intervals are emitted in trie postorder. Nested prefixes close last.
vector<Id> close_order(const LexDict& d,Side& s) {
    vector<Id> st,order;
    auto pop=[&](){order.push_back(st.back());st.pop_back();};
    for(uint32_t i=0;i<d.V;++i){
        while(!st.empty()&&!pref(d.toks[st.back()],d.toks[i])) pop();
        st.push_back(i);
    }
    while(!st.empty()) pop();
    s.post.resize(d.V);
    for(uint32_t i=0;i<d.V;++i) s.post[order[i]]=i;
    return order;
}
void compile_cuts(const LexDict& d,const LexDict& other, const vector<Id>& order,Side& s) {
    s.cuts.resize(d.base.back()-d.V);
    for (uint32_t t=0;t<d.V;++t) for(uint32_t o=1;o<d.len[t];++o){
        View p=View(d.toks[t]).substr(o);
        auto hi=upper_bound(other.toks.begin(),other.toks.end(),p,[](View x,View y){return before(x,y);});
        auto lo=lower_bound(order.begin(),order.end(),p,[&](Id j,View x){return before(other.toks[j],x);});
        s.cuts[d.base[t]-t+o-1]={Id(hi-other.toks.begin()),Id(lo-order.begin())};
    }
}
template<Plan P> Bridge build(const LexDict& A,const LexDict& B){
    Bridge br;
    if constexpr(P==Direct) return br;
    auto& a=br.a; auto& b=br.b;
    a.end.resize(A.V); b.end.resize(B.V);
    if constexpr(P==Five) {a.lb.resize(A.V);b.lb.resize(B.V);a.eq.assign(A.V,65535);}
    vector<Id> sa,sb;
    uint32_t i=0,j=0;
    while(i<A.V||j<B.V){
        int cmp=i==A.V?1:j==B.V?-1:A.toks[i].compare(B.toks[j]);
        View w=cmp<=0?A.toks[i]:B.toks[j];
        while(!sa.empty()&&!pref(A.toks[sa.back()],w)){a.end[sa.back()]=j;sa.pop_back();}
        while(!sb.empty()&&!pref(B.toks[sb.back()],w)){b.end[sb.back()]=i;sb.pop_back();}
        if constexpr(P==Five){
            if(cmp<=0) a.lb[i]=j;
            if(cmp>=0) b.lb[j]=i;
            if(!cmp) a.eq[i]=j;
        }
        if(cmp<=0) sa.push_back(i++);
        if(cmp>=0) sb.push_back(j++);
    }
    for(auto t:sa) a.end[t]=B.V;
    for(auto t:sb) b.end[t]=A.V;
    if constexpr(P==Residual) {
        auto oa=close_order(A,a),ob=close_order(B,b);
        compile_cuts(A,B,ob,a);compile_cuts(B,A,oa,b);
    }
    return br;
}
inline int cut_sign(Cut cut,Id t,const Side& other){
    if(t>=cut.past) return -1;
    return other.post[t]<cut.closed ? 1 : 0;
}
template<Plan P> inline int compare_row(const LexTokCol& x,const LexTokCol& y,const Bridge& br,uint32_t i,uint32_t lag=0){
    const auto& A=x.dict; const auto& B=y.dict;
    uint32_t l=x.offs[i], r=y.offs[i-lag], le=x.offs[i+1], re=y.offs[i-lag+1], u=0,v=0;
    while(l<le && r<re){
        Id a=x.toks[l],b=y.toks[r];
        if(P!=Direct && !(u|v)){
            if constexpr(P==Five){
                if(br.a.eq[a]==b){++l;++r;continue;}
                if(b>=br.a.lb[a]){
                    if(b>=br.a.end[a]) return -1;
                    v=A.len[a]; ++l;
                }else{
                    if(a>=br.b.end[b]) return 1;
                    u=B.len[b]; ++r;
                }
                continue;
            }else{
                if(b>=br.a.end[a]) return -1;
                if(a>=br.b.end[b]) return 1;
            }
        } else if constexpr(P==Residual){
            int sign=u?cut_sign(br.a.cuts[A.base[a]-a+u-1],b,br.b)
                      :-cut_sign(br.b.cuts[B.base[b]-b+v-1],a,br.a);
            if(sign) return sign;
        } else {
            int c=memcmp(A.bytes.data()+A.base[a]+u,B.bytes.data()+B.base[b]+v,min(A.len[a]-u,B.len[b]-v));
            if(c) return c<0?-1:1;
        }
        uint32_t m=min(A.len[a]-u,B.len[b]-v);
        u+=m;v+=m;
        if(u==A.len[a]) {u=0;++l;}
        if(v==B.len[b]) {v=0;++r;}
    }
    return (l<le)-(r<re);
}
void self_test(){
    // Exhaustive pairs of zero, one and two tokens, with mixed lengths,
    // embedded NUL, high-byte prefix chains and suffixes absent on either side.
    LexTokCol x,y;
    x.dict.init({"a","aa","ab","aba","abc","ax","z",string("\0z",2),"\xff","\xff\xff",string("a\0",2)});
    y.dict.init({"a","b","c","ac","ab","ba","bz",string("\0",1),"z","\xff","\xff\xff\xff","az"});
    auto rows=[](const LexDict& d){
        vector<vector<Id>> out(1);
        for(Id i=0;i<d.V;i++){out.push_back({i});for(Id j=0;j<d.V;j++)out.push_back({i,j});}
        return out;
    };
    auto add=[](LexTokCol& col,const vector<Id>& ids){
        col.offs.push_back(col.toks.size());string s;
        for(auto t:ids){col.toks.push_back(t);s+=col.dict.toks[t];}return s;
    };
    auto left=rows(x.dict),right=rows(y.dict);
    vector<int> expected;
    for(auto& a:left)for(auto& b:right){
        int c=add(x,a).compare(add(y,b));expected.push_back((c>0)-(c<0));
    }
    x.offs.push_back(x.toks.size());y.offs.push_back(y.toks.size());
    auto f=build<Five>(x.dict,y.dict),t=build<Two>(x.dict,y.dict),s=build<Residual>(x.dict,y.dict);
    check(t.size()==2*(x.dict.V+y.dict.V),"budget");
    auto bad=t;fill(bad.a.end.begin(),bad.a.end.end(),0);
    size_t errors=0;
    for(size_t i=0;i<expected.size();i++){
        check(compare_row<Direct>(x,y,{},i)==expected[i] && compare_row<Five>(x,y,f,i)==expected[i] &&
              compare_row<Two>(x,y,t,i)==expected[i],"aligned mismatch");
        errors+=compare_row<Two>(x,y,bad,i)!=expected[i];
    }
    check(errors>0,"negative control not detected");
    x.dict.toks.clear(); y.dict.toks.clear();
    vector<uint8_t>().swap(x.dict.bytes);vector<uint8_t>().swap(y.dict.bytes);
    for(size_t i=0;i<expected.size();i++) check(compare_row<Residual>(x,y,s,i)==expected[i],"cut mismatch");
    cerr<<"PASS self-test pairs="<<expected.size()<<" corrupt_errors="<<errors<<" bytes_unavailable=1\n";
}

Corpus read_corpus(const char* path){
    ifstream in(path,ios::binary);
    Corpus c;
    in.read(reinterpret_cast<char*>(&c.N),4);
    check(in&&c.N>0&&c.N<=5000000,"bad count");
    c.offs.resize(c.N+1);
    in.read(reinterpret_cast<char*>(c.offs.data()),c.offs.size()*8);
    check(in&&c.offs[0]==0&&is_sorted(c.offs.begin(),c.offs.end())&&c.offs.back()<UINT32_MAX,"bad offsets");
    c.data.resize(c.offs.back());
    in.read(reinterpret_cast<char*>(c.data.data()),c.data.size());check(bool(in),"short read");
    return c;
}

// The input is already ordered by user and time. The lag window excludes
// records outside the current user's partition. 2 is the missing-row marker.
constexpr unsigned Q=16;
using Times=array<double,Q>;
template<Plan P> Times scan_lags(const LexTokCol& x,const LexTokCol& y,const vector<uint8_t>& depth,
                                 vector<int8_t>& out,size_t& bytes){
    Times elapsed{};
    const int n=int(depth.size());
    auto start=Clock::now();
    auto br=build<P>(x.dict,y.dict);
    for(unsigned q=1;q<=Q;q++){
        auto* dst=out.data()+size_t(q-1)*n;
        #pragma omp parallel for schedule(static)
        for(int i=0;i<n;++i) dst[i]=depth[i]<q ? 2 : compare_row<P>(x,y,br,i,q);
        elapsed[q-1]=ms_since(start,Clock::now());
    }
    bytes=br.size();
    return elapsed;
}
void lag_check(){
    LexTokCol x,y;
    x.dict.init({"a","b"});y.dict.init({"a","b"});
    x.offs=y.offs={0,1,2,3,4,5};x.toks=y.toks={0,1,0,1,1};
    vector<int8_t> out(Q*5,9);
    size_t bytes=0;
    scan_lags<Two>(x,y,{0,1,2,0,1},out,bytes);
    vector<int8_t> ref(Q*5,2);ref[1]=1;ref[2]=-1;ref[4]=ref[7]=0;
    check(out==ref&&bytes==8,"partition, lag or memory");
    scan_lags<Two>(x,y,{0,1,2,3,4},out,bytes);
    check(out!=ref,"cross-user negative control");
    cerr<<"PASS lag boundaries and negative control\n";
}
int main(int argc,char** argv)try{
    omp_set_num_threads(2);
    self_test();lag_check();
    if(argc==2&&string(argv[1])=="--self-test") return 0;
    check(argc==6,"usage: program REF URL depth threads trials");
    int nt=stoi(argv[4]), trials=stoi(argv[5]);
    check(nt>=1&&trials>=3&&(trials%2),"bad configuration");
    omp_set_num_threads(nt);
    auto ref=read_corpus(argv[1]),url=read_corpus(argv[2]);
    check(ref.N==url.N,"lengths");
    const auto n=ref.N;
    vector<uint8_t> depth(n);
    ifstream fin(argv[3],ios::binary);
    fin.read(reinterpret_cast<char*>(depth.data()),n);
    check(bool(fin)&&fin.peek()==EOF&&depth.front()==0,"bad depth");
    for(uint32_t i=1;i<n;i++) check(!depth[i]||depth[i]==min<unsigned>(Q,depth[i-1]+1),"partition");
    LexTokCol x,y;
    x.dict.init(train_tok_vocab_fast(ref));y.dict.init(train_tok_vocab_fast(url));
    encode_corpus_into_col(ref,x,nt);encode_corpus_into_col(url,y,nt);
    vector<int8_t> oracle(size_t(n)*Q,2),out(oracle.size(),9);
    size_t pairs=0,ties=0;
    cout<<"{\"n\":"<<n<<",\"trials\":"<<trials<<",\"threads\":"<<nt<<",\"vocab\":["<<x.dict.V<<","<<y.dict.V<<"],\"counts\":[";
    for(unsigned q=1;q<=Q;q++){
        for(uint32_t i=q;i<n;i++) if(depth[i]>=q){
            auto sign=raw_cmp(ref.ptr(i),ref.len(i),url.ptr(i-q),url.len(i-q));
            oracle[size_t(q-1)*n+i]=sign;
            pairs++;ties+=sign==0;
        }
        cout<<(q>1?",":"")<<"["<<pairs<<","<<ties<<"]";
    }
    cout<<"]";
    using Runner=decltype(&scan_lags<Direct>);
    Runner ops[]={scan_lags<Direct>,scan_lags<Five>,scan_lags<Two>,scan_lags<Residual>};
    vector<Times> times[4];size_t bytes[4]={};
    for(int t=-1;t<trials;t++){
        for(int j=0;j<4;j++){
            int k=(j+t+1)%4;
            fill(out.begin(),out.end(),9);
            auto values=ops[k](x,y,depth,out,bytes[k]);
            check(out==oracle,"lag output mismatch");
            if(t>=0)times[k].push_back(values);
        }
        cerr<<"verified all lags trial "<<t<<" pairs="<<pairs<<" ties="<<ties<<"\n";
    }
    check(bytes[Two]==2ULL*(x.dict.V+y.dict.V),"end budget");
    check(bytes[Residual]==4ULL*(x.dict.base.back()+y.dict.base.back()),"cut budget");
    for(int k=0;k<4;k++){
        cout<<",\""<<names[k]<<"\":{\"bytes\":"<<bytes[k]<<",\"cumulative_ms\":[";
        for(int t=0;t<trials;t++){
            cout<<(t?",[":"[");
            for(unsigned q=0;q<Q;q++) cout<<(q?",":"")<<times[k][t][q];
            cout<<"]";
        }
        cout<<"]}";
    }
    cout<<",\"errors\":0}\n";
    return 0;
}catch(const exception& e){cerr<<e.what()<<"\n";return 1;}

