#include "native_data.h"
#include "native_expert.h"
#ifdef N2_WITH_CUDA
#include "native_gpu.h"
#endif
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>
#include <omp.h>
#include <numeric>
#include <cmath>
#include "nlohmann/json.hpp"

struct LoadState{n2::ModelData* model;std::set<std::string> loaded;bool failed=false;};
static void set_data(ggml_tensor* tensor,void* context){
 auto& s=*static_cast<LoadState*>(context);
 try{
  auto& value=s.model->tensors.at(tensor->name);
  if(value.bytes.size()!=ggml_nbytes(tensor)||tensor->type!=(value.type==n2::Tensor::BF16?GGML_TYPE_BF16:GGML_TYPE_F32))throw std::runtime_error(std::string("tensor type or bytes mismatch ")+tensor->name);
  ggml_backend_tensor_set(tensor,value.bytes.data(),0,value.bytes.size());s.loaded.insert(tensor->name);
 }catch(const std::exception& e){std::cerr<<"Tensor load error "<<e.what()<<"\n";s.failed=true;}
}
struct ExpertState {
 n2::ModelData* model;
#ifdef N2_WITH_CUDA
 n2::GpuExperts* gpu=nullptr;
#endif
 size_t cpu_calls=0,gpu_calls=0;
};
static int moe_dispatch(int32_t layer,int32_t tokens,const float* input,float* output,int32_t device,void* context){
 auto& s=*static_cast<ExpertState*>(context);
 try{
  if(device==0){++s.cpu_calls;return n2::expert_cpu(*s.model,layer,tokens,input,output);}
#ifdef N2_WITH_CUDA
  if(device==1&&s.gpu){++s.gpu_calls;return s.gpu->forward(layer,tokens,input,output);}
#endif
  return -1;
 }catch(const std::exception& e){std::cerr<<"Expert error "<<e.what()<<"\n";return -1;}
}
#ifdef N2_WITH_CUDA
static int moe_stream_dispatch(int32_t layer,int32_t tokens,const float* input,float* output,void* stream,void* context){
 auto& s=*static_cast<ExpertState*>(context);
 try{++s.gpu_calls;return s.gpu->forward_on_stream(layer,tokens,input,output,stream);}
 catch(const std::exception& e){std::cerr<<"Expert stream error "<<e.what()<<"\n";return -1;}
}
static int moe_graph_dispatch(int32_t layer,int32_t tokens,const float* input,float* output,void* stream,void* context){
 auto& s=*static_cast<ExpertState*>(context);
 try{++s.gpu_calls;return s.gpu->forward_graph(layer,tokens,input,output,stream);}
 catch(const std::exception& e){std::cerr<<"Expert graph error "<<e.what()<<"\n";return -1;}
}
static void moe_graph_release(void* stream,void* context){
 auto& s=*static_cast<ExpertState*>(context);
 if(s.gpu)s.gpu->release_graph(stream);
}
#endif
static void check(bool b,const char* s){if(!b)throw std::runtime_error(s);}
int main(int argc,char** argv){
 std::string dir,prompt,logits_file,cases_file,results_file,kv_type="f16";int max_tokens=16,threads=8,ctx_size=1024,batch=128;unsigned round_mask=0;bool legacy_stream=false,no_capture=false,teacher_batch=false;
#ifdef N2_WITH_CUDA
 bool use_gpu=true;
#else
 bool use_gpu=false;
#endif
 for(int i=1;i<argc;++i){
  auto next=[&](){if(i+1>=argc)throw std::runtime_error("missing option value");return std::string(argv[++i]);};std::string k=argv[i];
  if(k=="--data-dir")dir=next();else if(k=="--prompt")prompt=next();else if(k=="--max-tokens")max_tokens=std::stoi(next());else if(k=="--ctx")ctx_size=std::stoi(next());else if(k=="--threads")threads=std::stoi(next());else if(k=="--logits-out")logits_file=next();else if(k=="--cases")cases_file=next();else if(k=="--results")results_file=next();else if(k=="--round-mask")round_mask=std::stoul(next());else if(k=="--kv-type")kv_type=next();else if(k=="--batch")batch=std::stoi(next());else if(k=="--legacy-stream")legacy_stream=true;else if(k=="--no-capture")no_capture=true;else if(k=="--teacher-batch")teacher_batch=true;else if(k=="--gpu")use_gpu=true;else if(k=="--cpu")use_gpu=false;else{std::cerr<<"Unknown option "<<k<<"\n";return 2;}
 }
 if(dir.empty()||(prompt.empty()&&cases_file.empty())||(!cases_file.empty()&&results_file.empty())||max_tokens<1||threads<1||ctx_size<32||ctx_size>131072||batch<1||batch>2048){std::cerr<<"usage: native-neutrino2 --data-dir DIR --prompt TEXT [--batch 1..2048 --max-tokens N --threads N --ctx N --logits-out PATH]\n";return 2;}
#ifndef N2_WITH_CUDA
 if(use_gpu){std::cerr<<"This binary has only CPU expert support\n";return 2;}
#endif
 omp_set_num_threads(threads);
 try{
  auto start=std::chrono::steady_clock::now();
  n2::ModelData data(dir+"/neutrino-2-server.weights",dir+"/native-numeric-data.pack");
  llama_backend_init();ggml_backend_load_all();
  auto* meta=gguf_init_from_file((dir+"/neutrino2-compact.meta.gguf").c_str(),{true,nullptr});check(meta,"metadata open failed");
  ExpertState expert{&data};
#ifdef N2_WITH_CUDA
  std::unique_ptr<n2::GpuExperts> gpu;if(use_gpu){gpu=std::make_unique<n2::GpuExperts>(data);expert.gpu=gpu.get();}
#endif
  auto mp=llama_model_default_params();mp.n_gpu_layers=use_gpu?-1:0;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.use_extra_bufts=false;mp.compact_moe=moe_dispatch;mp.compact_moe_context=&expert;
#ifdef N2_WITH_CUDA
  if(use_gpu&&!legacy_stream){mp.compact_moe_stream=no_capture?moe_stream_dispatch:moe_graph_dispatch;if(!no_capture)mp.compact_moe_release=moe_graph_release;}
#endif
  LoadState state{&data};auto* model=llama_model_init_from_user(meta,set_data,&state,mp);
  check(model&&!state.failed&&state.loaded.size()==data.tensors.size(),"model data load failed");
  model->neutrino_reference_rounding=round_mask;
  data.release_backbone();
  std::cerr<<"MODEL LOAD SECONDS "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
  auto cp=llama_context_default_params();cp.n_ctx=ctx_size;cp.n_batch=batch;cp.n_ubatch=batch;
  if(kv_type=="bf16")cp.type_k=cp.type_v=GGML_TYPE_BF16;
  else if(kv_type=="q8_0")cp.type_k=cp.type_v=GGML_TYPE_Q8_0;
  else if(kv_type=="q4_0")cp.type_k=cp.type_v=GGML_TYPE_Q4_0;
  else if(kv_type!="f16")throw std::runtime_error("unknown KV type");cp.n_threads=threads;cp.n_threads_batch=threads;
  if(!cases_file.empty()){
   using json=nlohmann::json;
   std::ifstream in(cases_file);json cases;in>>cases;check(cases.is_array(),"invalid cases");
   json result;result["rows"]=json::array();
   auto* vocab=llama_model_get_vocab(model);int V=llama_vocab_n_tokens(vocab);check(V==200058,"vocab size");
   for(auto& c:cases){
    auto* ctx=llama_init_from_model(model,cp);check(ctx,"context open failed");
    auto prompt=c.at("prompt").get<std::string>();auto ids=c.at("ids").get<std::vector<llama_token>>();auto teacher=c.at("teacher_tokens").get<std::vector<llama_token>>();
    check(!ids.empty()&&!teacher.empty()&&ids.size()+teacher.size()<=size_t(ctx_size),"case too long");
    std::vector<llama_token> tokenized(prompt.size()+32);
    int n=llama_tokenize(vocab,prompt.data(),prompt.size(),tokenized.data(),tokenized.size(),false,false);
    if(n<0){tokenized.resize(-n);n=llama_tokenize(vocab,prompt.data(),prompt.size(),tokenized.data(),tokenized.size(),false,false);}
    check(n>0,"invalid tokenization");tokenized.resize(n);check(tokenized==ids,"reference tokenizer IDs mismatch");
    auto start_pp=std::chrono::steady_clock::now();
    if(teacher_batch){
     std::vector<llama_token> full=ids;full.insert(full.end(),teacher.begin(),teacher.end()-1);
     check(full.size()<=size_t(batch),"teacher batch exceeds --batch");
     auto b=llama_batch_init(full.size(),0,1);b.n_tokens=full.size();
     for(size_t k=0;k<full.size();++k){b.token[k]=full[k];b.pos[k]=k;b.n_seq_id[k]=1;b.seq_id[k][0]=0;b.logits[k]=k>=ids.size()-1;}
     int rc=llama_decode(ctx,b);llama_batch_free(b);check(rc==0,"teacher batch failed");
    }else{
     for(size_t off=0;off<ids.size();off+=batch){int k=std::min<size_t>(batch,ids.size()-off);check(llama_decode(ctx,llama_batch_get_one(ids.data()+off,k))==0,"case prefill failed");}
    }
    double pp=std::chrono::duration<double>(std::chrono::steady_clock::now()-start_pp).count();
    auto start_tg=std::chrono::steady_clock::now();json positions=json::array();
    std::vector<int> order(V);
    for(size_t j=0;j<teacher.size();++j){
     auto* logits=llama_get_logits_ith(ctx,teacher_batch?int32_t(j)-int32_t(teacher.size()):-1);check(logits,"case missing logits");
     std::iota(order.begin(),order.end(),0);
     std::partial_sort(order.begin(),order.begin()+20,order.end(),[&](int a,int b){return logits[a]!=logits[b]?logits[a]>logits[b]:a<b;});
     double mx=logits[order[0]],total=0;
     for(int k=0;k<V;++k){check(std::isfinite(logits[k]),"nonfinite logit");total+=std::exp(double(logits[k])-mx);}
     double lse=mx+std::log(total);json top=json::array();
     for(int k=0;k<20;++k)top.push_back({order[k],double(logits[order[k]])-lse});
     positions.push_back({{"position",j},{"top",top}});
     if(!teacher_batch&&j+1<teacher.size())check(llama_decode(ctx,llama_batch_get_one(&teacher[j],1))==0,"case decode failed");
    }
    double tg=std::chrono::duration<double>(std::chrono::steady_clock::now()-start_tg).count();
    result["rows"].push_back({{"prefix",c.at("prefix")},{"case",c.at("case")},{"positions",positions},{"prefill_seconds",pp},{"decode_seconds",tg}});
    llama_free(ctx);
    std::cerr<<"CASE "<<c.at("prefix")<<" "<<c.at("case")<<" "<<teacher.size()<<" pp "<<pp<<" tg "<<tg<<"\n";
    std::ofstream out(results_file);out<<result.dump(2);
   }
   result["expert_gpu_calls"]=expert.gpu_calls;result["expert_cpu_calls"]=expert.cpu_calls;
   std::ofstream out(results_file);out<<result.dump(2);
   check(!use_gpu||expert.cpu_calls==0,"unexpected CPU expert fallback");
   llama_model_free(model);gguf_free(meta);llama_backend_free();
   return 0;
  }
  auto* ctx=llama_init_from_model(model,cp);check(ctx,"context open failed");
  auto* vocab=llama_model_get_vocab(model);std::vector<llama_token> ids(prompt.size()+32);
  int n=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false);
  if(n<0){ids.resize(-n);n=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false);}
  check(n>0&&n+max_tokens<=ctx_size,"tokenization or context size");ids.resize(n);
  std::cerr<<"PROMPT_IDS";for(auto id:ids)std::cerr<<" "<<id;std::cerr<<"\n";
  auto pp_start=std::chrono::steady_clock::now();
  for(size_t off=0;off<ids.size();off+=batch){int k=std::min<size_t>(batch,ids.size()-off);check(llama_decode(ctx,llama_batch_get_one(ids.data()+off,k))==0,"prefill failed");}
  auto pp=std::chrono::duration<double>(std::chrono::steady_clock::now()-pp_start).count();std::cerr<<"PREFILL_SECONDS "<<pp<<"\n";
  int V=llama_vocab_n_tokens(vocab);auto* logits=llama_get_logits_ith(ctx,-1);check(logits&&V==200058,"invalid logits");
  if(!logits_file.empty()){std::ofstream f(logits_file,std::ios::binary);f.write(reinterpret_cast<const char*>(logits),size_t(V)*4);}
  auto tg_start=std::chrono::steady_clock::now();std::vector<llama_token> generated;
  for(int i=0;i<max_tokens;++i){
   logits=llama_get_logits_ith(ctx,-1);check(logits,"missing logits");llama_token k=std::max_element(logits,logits+V)-logits;
   if(llama_vocab_is_eog(vocab,k))break;generated.push_back(k);
   std::vector<char> buf(256);int count=llama_token_to_piece(vocab,k,buf.data(),buf.size(),0,true);
   if(count<0){buf.resize(-count);count=llama_token_to_piece(vocab,k,buf.data(),buf.size(),0,true);}
   check(count>=0,"token piece");std::cout.write(buf.data(),count);std::cout.flush();
   if(i+1<max_tokens)check(llama_decode(ctx,llama_batch_get_one(&k,1))==0,"decode failed");
  }
  std::cout<<"\n";std::cerr<<"GENERATED_IDS";for(auto k:generated)std::cerr<<" "<<k;std::cerr<<"\nDECODE_SECONDS "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-tg_start).count()<<"\n";
  std::cerr<<"EXPERT_CALLS GPU "<<expert.gpu_calls<<" CPU "<<expert.cpu_calls<<"\n";
  check(!use_gpu||expert.cpu_calls==0,"unexpected CPU expert fallback");
  llama_free(ctx);llama_model_free(model);gguf_free(meta);llama_backend_free();
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}
}
