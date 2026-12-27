#include "native_loader.h"
#include "native_data.h"
#include "native_expert.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#ifdef N2_WITH_CUDA
#include "native_gpu.h"
#include <cuda_runtime.h>
#endif
#include <filesystem>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <set>
#include <memory>
#include <stdexcept>

namespace n2 {
bool is_wire_model(const char* path){
 if(!path)return false;
 std::ifstream f(path,std::ios::binary);char magic[8];f.read(magic,8);return f.gcount()==8&&std::memcmp(magic,"FERMV510",8)==0;
}
struct OriginalModelOwner{
 std::unique_ptr<ModelData> data;
#ifdef N2_WITH_CUDA
 std::unique_ptr<GpuExperts> gpu;
#endif
 std::unique_ptr<gguf_context,decltype(&gguf_free)> meta{nullptr,gguf_free};
 std::set<std::string> loaded;
 bool failed=false;
 bool use_gpu=false;
};
bool enable_draft_verification(llama_model * model) {
#ifdef N2_WITH_CUDA
    if (model && model->neutrino_native_owner) {
        auto owner = std::static_pointer_cast<OriginalModelOwner>(model->neutrino_native_owner);
        if (owner->gpu) {
            if (!owner->gpu->enable_serial_router()) {
                LLAMA_LOG_ERROR("Neutrino draft verification requires exact or int8 compact expert decoding\n");
                return false;
            }
            model->neutrino_draft_taps = true;
            return true;
        }
    }
#else
    (void) model;
#endif
    return false;
}
static void set_tensor(ggml_tensor* t,void* context){
 auto& s=*static_cast<OriginalModelOwner*>(context);
 if(!s.data)return; // vocab-only load has no tensor callback
 try{
  auto& v=s.data->tensors.at(t->name);
  if(v.bytes.size()!=ggml_nbytes(t)||t->type!=(v.type==Tensor::BF16?GGML_TYPE_BF16:GGML_TYPE_F32))throw std::runtime_error(std::string("tensor type/bytes ")+t->name);
  ggml_backend_tensor_set(t,v.bytes.data(),0,v.bytes.size());s.loaded.insert(t->name);
 }catch(const std::exception& e){LLAMA_LOG_ERROR("neutrino tensor callback: %s\n",e.what());s.failed=true;}
}
static int expert_callback(int32_t layer,int32_t tokens,const float* input,float* output,int32_t device,void* context){
 auto& s=*static_cast<OriginalModelOwner*>(context);
 try{
  if(device==0&&!s.use_gpu)return expert_cpu(*s.data,layer,tokens,input,output);
#ifdef N2_WITH_CUDA
  if(device==1&&s.gpu)return s.gpu->forward(layer,tokens,input,output);
#endif
  LLAMA_LOG_ERROR("neutrino: unexpected expert callback device %d\n",device);return -1;
 }catch(const std::exception& e){LLAMA_LOG_ERROR("neutrino expert callback: %s\n",e.what());return -1;}
}
#ifdef N2_WITH_CUDA
static int expert_stream_callback(int32_t layer,int32_t tokens,const float* input,float* output,void* stream,void* context){
 auto& s=*static_cast<OriginalModelOwner*>(context);
 try{return s.gpu?s.gpu->forward_graph(layer,tokens,input,output,stream):-1;}
 catch(const std::exception& e){LLAMA_LOG_ERROR("neutrino expert stream: %s\n",e.what());return -1;}
}
static void expert_graph_release(void* stream,void* context){
 auto& s=*static_cast<OriginalModelOwner*>(context);
 if(s.gpu)s.gpu->release_graph(stream);
}
#endif
llama_model* load_original(const char* path,llama_model_params params){
 try{
  auto dir=std::filesystem::path(path).parent_path();if(dir.empty())dir=".";
  auto owner=std::make_shared<OriginalModelOwner>();
  owner->meta.reset(gguf_init_from_file((dir/"neutrino2-compact.meta.gguf").string().c_str(),{true,nullptr}));
  if(!owner->meta)throw std::runtime_error("missing or invalid sibling neutrino2-compact.meta.gguf");
  if(params.vocab_only){
   auto* model=llama_model_init_from_user(owner->meta.get(),set_tensor,owner.get(),params);
   if(model)model->neutrino_native_owner=owner;
   return model;
  }
  if(params.no_alloc)throw std::runtime_error("original compact model does not support no-allocation fit estimation");
  if(params.load_mtp)throw std::runtime_error("original native speculative head is not implemented");
  if(params.n_gpu_layers>0&&params.n_gpu_layers<24)throw std::runtime_error("original compact backend requires all layers on one GPU or CPU-only");
  owner->use_gpu=params.n_gpu_layers!=0;
  params.neutrino_long_context &= owner->use_gpu;
  // The compact CUDA controller reads the original BF16 input weights.
  // Leave the CPU and explicitly unfused reference paths in F32.
  const char * no_fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
  const bool compact_controller = owner->use_gpu && !(no_fusion && std::atoi(no_fusion));
  owner->data=std::make_unique<ModelData>(path,(dir/"native-numeric-data.pack").string(),compact_controller);
  if (compact_controller) {
   // Update the in-memory allocation metadata only. The sidecar stays unchanged.
   auto * meta = owner->meta.get();
   for (const auto & item : owner->data->tensors) {
    const auto & name = item.first;
    if (item.second.type == Tensor::BF16 && name.find("_ctrl_down.weight") != std::string::npos) {
     const auto id = gguf_find_tensor(meta, name.c_str());
     if (id < 0) throw std::runtime_error("missing controller tensor " + name);
     if (gguf_get_tensor_type(meta, id) == GGML_TYPE_F32) {
      gguf_set_tensor_type(meta, name.c_str(), GGML_TYPE_BF16);
     }
    }
   }
  }
  if(owner->use_gpu){
#ifdef N2_WITH_CUDA
   int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||count!=1)throw std::runtime_error("expose exactly one SM86 GPU via CUDA_VISIBLE_DEVICES");
   if (params.neutrino_long_context) {
       cudaDeviceProp prop{};
       params.neutrino_long_context = cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
                                      prop.major == 8 && prop.minor == 6;
   }
   owner->gpu=std::make_unique<GpuExperts>(*owner->data, params.neutrino_long_context);
   if (params.neutrino_long_context) {
       LLAMA_LOG_INFO("neutrino: SM86 long-context defaults (KV4, positional masking, full reserve, INT8 decode, 2048 expert batch, packed uploads)\n");
   }
#else
   throw std::runtime_error("this build lacks native CUDA expert support; use -ngl 0");
#endif
   params.n_gpu_layers=-1;params.split_mode=LLAMA_SPLIT_MODE_NONE;
  }
  params.compact_moe=expert_callback;params.compact_moe_context=owner.get();params.use_extra_bufts=false;
#ifdef N2_WITH_CUDA
  if(owner->use_gpu){params.compact_moe_stream=expert_stream_callback;params.compact_moe_release=expert_graph_release;}
#endif
  auto* model=llama_model_init_from_user(owner->meta.get(),set_tensor,owner.get(),params);
  if(!model||owner->failed||owner->loaded.size()!=owner->data->tensors.size()){if(model)llama_model_free(model);throw std::runtime_error("original model tensor load failed");}
  uint64_t elements=0;
  for(const auto& item:owner->data->tensors)elements+=item.second.count();
  for(const auto& layer:owner->data->layers){
   elements+=uint64_t(layer.gu.E)*layer.gu.R*layer.gu.C+uint64_t(layer.dn.E)*layer.dn.R*layer.dn.C;
   elements+=layer.router.size()+layer.bias.size();
  }
  model->neutrino_native_size=std::filesystem::file_size(path);
  model->neutrino_native_elements=elements;
  owner->data->release_backbone();
  model->neutrino_native_owner=owner;
  LLAMA_LOG_INFO("neutrino: exact original packed weights and decoded reference hashes verified (%s expert backend)\n",owner->use_gpu?"CUDA":"CPU");
  return model;
 }catch(const std::exception& e){LLAMA_LOG_ERROR("neutrino original loader: %s\n",e.what());return nullptr;}
}
}
