// Differential test: preserve every cell, sequence set, position and free-head result.
#include "llama-kv-cells.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
static uint64_t checks=0;
static void check(bool v) {++checks;if(!v)throw std::runtime_error("indexed removal differs from scan");}
static uint32_t scan(llama_kv_cells &c,int s,llama_pos a,llama_pos b) {
 uint32_t first=c.size();
 for(uint32_t i=0;i<c.size();++i)if(c.pos_in(i,a,b)&&c.seq_has(i,s)&&c.seq_rm(i,s))first=std::min(first,i);
 return first;
}
static void equal(const llama_kv_cells&a,const llama_kv_cells&b){
 check(a.size()==b.size());check(a.get_used()==b.get_used());check(a.used_min()==b.used_min());check(a.used_max_p1()==b.used_max_p1());check(a.get_has_shift()==b.get_has_shift());
 for(uint32_t i=0;i<a.size();++i){check(a.is_empty(i)==b.is_empty(i));check(a.seq_get_all(i)==b.seq_get_all(i));if(!a.is_empty(i)){
  check(a.pos_get(i)==b.pos_get(i));check(a.get_shift(i)==b.get_shift(i));auto x=a.ext_get(i),y=b.ext_get(i);check(x.x==y.x&&x.y==y.y&&x.tok==y.tok);
 }}
 for(int s=0;s<8;++s){check(a.seq_pos_min(s)==b.seq_pos_min(s));check(a.seq_pos_max(s)==b.seq_pos_max(s));
 for(int p:{0,1,17,31,63,100}){check(a.seq_pos_idx(s,p)==b.seq_pos_idx(s,p));check(a.seq_pos_tok_le(s,p)==b.seq_pos_tok_le(s,p));}}
}
static void check_masks() {
    llama_kv_cells cells;
    cells.resize(64);
    auto verify = [&](uint32_t n, llama_pos lower, llama_pos query, bool expected) {
        uint16_t mask[64];
        std::fill_n(mask, 64, 42);
        const bool filled = cells.try_fill_causal_mask<uint16_t>(mask, n, 0, lower, query, 0, 0xfc00);
        if (filled != expected) {
            throw std::runtime_error("incorrect single-sequence mask selection");
        }
        for (uint32_t i = 0; i < 64; ++i) {
            const bool visible = !cells.is_empty(i) && cells.seq_has(i, 0) &&
                                 cells.pos_get(i) >= lower && cells.pos_get(i) <= query;
            const uint16_t want = !filled || i >= n ? 42 : visible ? 0 : 0xfc00;
            if (mask[i] != want) {
                throw std::runtime_error("single-sequence mask differs from cell scan");
            }
        }
    };
    verify(64, 0, 0, true);
    for (uint32_t i = 0; i < 48; ++i) {
        cells.pos_set(i, i);
        cells.seq_add(i, 0);
        if (i < 16) { cells.seq_add(i, 1); }
    }
    verify(64, 0, 47, true);
    verify(16, 0, 47, true);
    verify(64, 0, 34, true);
    verify(64, 20, 35, true);
    cells.rm(22);
    verify(64, 0, 47, true);
    cells.pos_set(22, 48);
    cells.seq_add(22, 1);
    verify(64, 0, 48, false);
    cells.seq_add(22, 0);
    verify(64, 41, 48, true);
}

template<typename T>
static void check_verification_masks(T keep, T drop) {
    llama_kv_cells cells;
    cells.resize(259);
    auto verify = [&](uint32_t n, std::vector<llama_pos> queries, bool expected, llama_seq_id id = 0) {
        std::vector<T> mask(n * queries.size() + 1, T(42));
        const bool ok = cells.try_fill_causal_rows(mask.data(), n, id, queries.data(), queries.size(), keep, drop);
        check(ok == expected);
        check(mask.back() == T(42));
        for (size_t r = 0; r < queries.size(); ++r) {
            for (uint32_t j = 0; j < n; ++j) {
                const bool visible = !cells.is_empty(j) && cells.seq_has(j, id) && cells.pos_get(j) <= queries[r];
                check(mask[r*n + j] == (ok ? (visible ? keep : drop) : T(42)));
            }
        }
    };
    verify(64, {0, 1}, true);
    for (uint32_t i = 0; i < 48; ++i) {
        // Reorder physical cells and repeat positions to cover nontrivial layouts.
        cells.pos_set(i, ((i*11) % 48) / 2);
        cells.seq_add(i, 0);
        if (i < 16) {
            cells.seq_add(i, 1);
        }
    }
    verify(64, {21, 22, 23, 24}, true);
    verify(16, {23, 22, 21, 22}, true);
    verify(48, {20, 23, 21, 23, 20, 22, 21, 24}, true);
    verify(64, {0, 1, 2, 3}, false);
    verify(64, {22, -1}, false);
    cells.rm(22);
    verify(64, {22, 23}, true);
    cells.pos_set(22, 24);
    cells.seq_add(22, 1);
    verify(64, {23, 24}, true);
    // Mixed, empty, all-set, and partial final words. Include a shared key
    // and a hole in the previous slot to rule out accidental cross-slot reuse.
    for (uint32_t j = 128; j < 259; ++j) {
        cells.pos_set(j, j - 128);
        cells.seq_add(j, 1);
    }
    cells.seq_add(200, 0);
    verify(259, {127, 128, 129, 130}, true, 1);
    verify(253, {130, 128, 129, 127}, true, 1);
    verify(259, {23, 24, 72}, true);
    verify(259, {0, 1}, true, 2);
    cells.rm(191);
    verify(259, {127, 129, 130}, true, 1);
    verify(259, {1, 2}, false, 1);
}

int main(){try{
 check_masks();
 check_verification_masks<uint16_t>(0, 0xfc00);
 check_verification_masks<float>(0, -std::numeric_limits<float>::infinity());
 std::mt19937 rng(617314);uint64_t removes=0;
 for(int trial=0;trial<100;++trial){llama_kv_cells a,b;const unsigned N=32+rng()%225;a.resize(N);b.resize(N);
 for(int step=0;step<1000;++step){unsigned i=rng()%N;int s=rng()%8;unsigned op=rng()%8;
  if(op<2){llama_pos lo=(int)(rng()%90),hi=(rng()%4==0)?std::numeric_limits<llama_pos>::max():(int)(rng()%90);
   auto x=scan(a,s,lo,hi);auto y=b.seq_rm_range(s,lo,hi);check(x==y);++removes;
  }else if(a.is_empty(i)){auto p=(llama_pos)(rng()%64);llama_kv_cell_ext ext;ext.x=rng()%7;ext.y=rng()%9;ext.tok=rng()%1000;
   a.pos_set(i,p);b.pos_set(i,p);a.seq_add(i,s);b.seq_add(i,s);a.ext_set(i,ext);b.ext_set(i,ext);
  }else if(op==2){if(!a.seq_has(i,s)){a.seq_add(i,s);b.seq_add(i,s);}}
  else if(op==3){a.rm(i);b.rm(i);}
  else if(op==4){int delta=(int)(rng()%9)-4;check(a.pos_add(i,delta)==b.pos_add(i,delta));}
  else if(op==5){int d=1+rng()%3;a.pos_div(i,d);b.pos_div(i,d);}
  else if(op==6){check(a.seq_keep(i,s)==b.seq_keep(i,s));}
  else {a.reset_shift();b.reset_shift();auto ca=a,cb=b;a=std::move(ca);b=std::move(cb);}
  equal(a,b);
 }
 for(int s=0;s<8;++s){check(scan(a,s,0,INT32_MAX)==b.seq_rm_range(s,0,INT32_MAX));equal(a,b);}
 }
 std::printf("PASS checks=%llu removals=%llu trials=100 randomized_steps=100000\n",(unsigned long long)checks,(unsigned long long)removes);return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}}
