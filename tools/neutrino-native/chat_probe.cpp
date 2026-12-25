// Vocabulary-only tests of the original model's public chat protocol.
// No weights are decoded and no GPU is needed.
#include "chat.h"
#include "log.h"
#include "llama.h"
#include <iostream>
#include <stdexcept>
int main(int argc,char**argv){
 if(argc!=2)return 2;
 llama_backend_init();auto p=llama_model_default_params();p.vocab_only=true;p.n_gpu_layers=0;
 auto *m=llama_model_load_from_file(argv[1],p);if(!m)return 1;
 auto *v=llama_model_get_vocab(m);auto tmpls=common_chat_templates_init(m,"");
 auto run=[&](bool thinking,const std::string& generated,const std::string& content,const std::string& reason){
  common_chat_templates_inputs in;in.enable_thinking=thinking;in.reasoning_format=COMMON_REASONING_FORMAT_AUTO;
  in.chat_template_kwargs["enable_thinking"]=thinking?"true":"false";
  common_chat_msg user;user.role="user";user.content="Return the identifier BIRCH-74921.";in.messages={user};
  common_chat_session sess(tmpls.get(),v,in);
  std::cout<<"FORMAT "<<common_chat_format_name(sess.format())<<" GEN ["<<sess.generation_prompt()<<"]\n";
  auto tok=common_chat_input_tokenize(v,generated);
  // Exercise incrementally emitted tokenizer pieces as well as a final parse.
  for(size_t off=0;off<tok.size();){
   size_t end=off+1;
   while(end<tok.size()&&tok.tokens[end]==tok.tokens[off])++end;
   auto partial=sess.feed(tok.substr(off,end-off));
   if(partial.content.find("<|end_message|>")!=std::string::npos)throw std::runtime_error("protocol delimiter leaked during streaming");
   off=end;
  }
  auto r=sess.finish();
  std::cout<<"PARSED ["<<r.content<<"] REASON ["<<r.reasoning_content<<"]\n";
  if(r.content!=content||r.reasoning_content!=reason)throw std::runtime_error("protocol parse mismatch");
 };
 try{
  run(false,"BIRCH-74921<|end_message|>","BIRCH-74921","");
  run(true,"<|message_model|><|content_thinking|>Check the identifier.<|end_message|><|message_model|><|content_text|>BIRCH-74921<|end_message|>","BIRCH-74921","Check the identifier.");
  common_chat_templates_inputs in;in.reasoning_format=COMMON_REASONING_FORMAT_AUTO;
  common_chat_msg user;user.role="user";user.content="Look up BIRCH.";
  in.messages={user};in.tools={{"lookup","Look up identifier",R"({"type":"object","properties":{"key":{"type":"string"}},"required":["key"]})"}};
  for(auto choice:{COMMON_CHAT_TOOL_CHOICE_AUTO,COMMON_CHAT_TOOL_CHOICE_REQUIRED}){
   in.tool_choice=choice;
   common_chat_session sess(tmpls.get(),v,in);
   auto ret=sess.finish(common_chat_input_tokenize(v,R"(<|message_model|><|content_invoke_tool_json|>{"name":"lookup","args":{"key":"BIRCH"}}<|end_message|>)"));
   if(ret.tool_calls.size()!=1||ret.tool_calls[0].name!="lookup"||ret.tool_calls[0].arguments.find("BIRCH")==std::string::npos)throw std::runtime_error("tool protocol parse mismatch");
   std::cout<<"TOOL "<<ret.tool_calls[0].name<<" "<<ret.tool_calls[0].arguments<<std::endl;
  }
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";llama_model_free(m);return 1;}
 llama_model_free(m);llama_backend_free();
}

