#pragma once
#include "native_data.h"
namespace n2 {
class GpuExperts {
 struct Impl;std::unique_ptr<Impl> p;
public:
 explicit GpuExperts(const ModelData& model, bool long_context = false);
 ~GpuExperts();
 bool enable_serial_router();
 GpuExperts(const GpuExperts&)=delete;
 GpuExperts& operator=(const GpuExperts&)=delete;
 int forward(int layer,int tokens,const float* input,float* output);
 int forward_on_stream(int layer,int tokens,const float* input,float* output,void* stream);
 int forward_graph(int layer,int tokens,const float* input,float* output,void* stream);
 void release_graph(void* stream);
};
}
