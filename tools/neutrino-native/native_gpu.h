#pragma once
#include "native_data.h"
namespace n2 {
class GpuExperts {
 struct Impl;std::unique_ptr<Impl> p;
public:
 explicit GpuExperts(const ModelData& model);
 ~GpuExperts();
 GpuExperts(const GpuExperts&)=delete;
 GpuExperts& operator=(const GpuExperts&)=delete;
 int forward(int layer,int tokens,const float* input,float* output);
};
}
