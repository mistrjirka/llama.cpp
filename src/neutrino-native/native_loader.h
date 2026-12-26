#pragma once
#include "llama.h"
namespace n2 {
// Configure a freshly loaded, private verifier model before creating contexts.
LLAMA_API bool enable_draft_verification(llama_model * model);
bool is_wire_model(const char* path);
llama_model* load_original(const char* path,llama_model_params params);
}
