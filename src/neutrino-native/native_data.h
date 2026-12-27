#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <memory>

namespace n2 {
struct Tensor {
    enum Type { BF16, F32 };
    Type type;
    std::vector<size_t> shape;
    std::vector<uint8_t> bytes;
    size_t count() const;
};
struct Rotation {
    int H=0;
    std::vector<int8_t> sign;
    std::vector<float> q;
};
struct Bank {
    int E=0,R=0,C=0,tiles=0;
    const uint8_t* packed=nullptr;
    size_t packed_bytes=0;
    std::vector<int64_t> offsets;
    std::vector<int8_t> rates;
    std::vector<uint16_t> alpha;
};
struct Layer {
    Bank gu,dn;
    Rotation gu_rot,dn_rot;
    std::vector<float> router,bias;
};
struct ModelData {
    struct Impl;
    std::unique_ptr<Impl> impl;
    std::map<std::string,Tensor> tensors;
    std::vector<Layer> layers;
    std::vector<float> expert_codebook;
    float route_scale=8.0f;
    explicit ModelData(const std::string& original,const std::string& numeric, bool compact_controller = false);
    ~ModelData();
    ModelData(const ModelData&)=delete;
    ModelData& operator=(const ModelData&)=delete;
    void release_backbone();
};
std::string sha256(const void* ptr,size_t n);
float fp16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t h);
uint16_t f32_to_bf16(float x);
}
