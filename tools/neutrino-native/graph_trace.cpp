// Record selected intermediate tensors from the independent native graph.
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <string>
#include <stdexcept>
using json=nlohmann::json;
struct Trace {std::filesystem::path dir;json rows=json::array();int n=0;};
static bool trace_cb(ggml_tensor* t,bool ask,void* opaque){
 auto& tr=*static_cast<Trace*>(opaque);std::string name=t->name;
 bool wanted=false;
 for(auto s:{"l_out","attn_out","ffn_inp","ffn_out","norm","Qcur","Kcur","Vcur","Rcur","embd","result_output","n2_"})
  if(name.find(s)!=std::string::npos)wanted=true;
 if(!wanted||ggml_nbytes(t)>5000000||ggml_nbytes(t)==0)return ask?false:true;
 if(ask)return true;
 auto file=std::to_string(tr.n++)+".bin";std::vector<uint8_t> data(ggml_nbytes(t));
 ggml_backend_tensor_get(t,data.data(),0,data.size());
 std::ofstream out(tr.dir/file,std::ios::binary);out.write((char*)data.data(),data.size());
 tr.rows.push_back({{"file",file},{"name",name},{"type",ggml_type_name(t->type)},{"ne",{t->ne[0],t->ne[1],t->ne[2],t->ne[3]}},{"nb",{t->nb[0],t->nb[1],t->nb[2],t->nb[3]}}});
 return true;
}
int main(int argc,char**argv){
 if(argc<4||argc>6)return 2;
 try{
  llama_backend_init();auto p=llama_model_default_params();p.n_gpu_layers=std::stoi(argv[3]);p.split_mode=LLAMA_SPLIT_MODE_NONE;
  auto*m=llama_model_load_from_file(argv[1],p);if(!m)throw std::runtime_error("load failed");
  m->neutrino_reference_rounding=argc>=5?std::stoul(argv[4]):0;m->neutrino_trace_boundaries=true;
  Trace tr;tr.dir=argv[2];std::filesystem::create_directories(tr.dir);
  auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=8;cp.n_threads_batch=8;cp.cb_eval=trace_cb;cp.cb_eval_user_data=&tr;if(argc==6&&std::string(argv[5])=="bf16")cp.type_k=cp.type_v=GGML_TYPE_BF16;
  auto*ctx=llama_init_from_model(m,cp);if(!ctx)throw std::runtime_error("context");
  std::vector<llama_token> ids={371,151451,149879,151194,149884};if(llama_decode(ctx,llama_batch_get_one(ids.data(),ids.size()))!=0)throw std::runtime_error("decode");
  std::ofstream out(tr.dir/"manifest.json");out<<json({{"ids",ids},{"tensors",tr.rows}}).dump(2);
  std::cout<<"TRACED "<<tr.rows.size()<<" tensors\n";llama_free(ctx);llama_model_free(m);llama_backend_free();
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}

