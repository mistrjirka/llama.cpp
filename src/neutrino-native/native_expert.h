#pragma once
#include "native_data.h"
namespace n2 {
int expert_cpu(const ModelData& m,int layer,int tokens,const float* input,float* output);
}
