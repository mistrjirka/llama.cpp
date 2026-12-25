#pragma once
#include "llama.h"
namespace n2 {
bool is_wire_model(const char* path);
llama_model* load_original(const char* path,llama_model_params params);
}
