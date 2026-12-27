#include "native_data.h"
#include "nlohmann/json.hpp"
#include <openssl/sha.h>
#include <zlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <set>

extern "C" int wire_decode_nf(const uint8_t*,const uint16_t*,const float*,int,int,int,int,int,const int8_t*,const float*,const uint16_t*,const uint16_t*,int,uint16_t*);
extern "C" int wire_decode_vocab_tail(const uint8_t*,const uint16_t*,const float*,int,int,int,int,const int8_t*,const float*,uint16_t*);

namespace n2 {
using json=nlohmann::json;
static void check(bool b,const std::string& error){if(!b)throw std::runtime_error(error);}
static size_t product(const std::vector<size_t>& s){size_t n=1;for(auto v:s){check(v&&v<=SIZE_MAX/n,"shape overflow");n*=v;}return n;}
size_t Tensor::count()const{return product(shape);}
std::string sha256(const void* p,size_t n){unsigned char digest[SHA256_DIGEST_LENGTH];SHA256(static_cast<const unsigned char*>(p),n,digest);const char* h="0123456789abcdef";std::string s;for(auto b:digest){s+=h[b>>4];s+=h[b&15];}return s;}
static std::string hex(const uint8_t* p,size_t n){const char* h="0123456789abcdef";std::string s;for(size_t i=0;i<n;++i){s+=h[p[i]>>4];s+=h[p[i]&15];}return s;}
float fp16_to_f32(uint16_t h){unsigned e=(h>>10)&31,m=h&1023;float x=e==0?std::ldexp(float(m),-24):e==31?(m?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity()):std::ldexp(float(1024+m),int(e)-25);return h&0x8000?-x:x;}
float bf16_to_f32(uint16_t h){uint32_t v=uint32_t(h)<<16;float x;std::memcpy(&x,&v,4);return x;}
uint16_t f32_to_bf16(float x){uint32_t v;std::memcpy(&v,&x,4);if((v&0x7f800000u)==0x7f800000u&&(v&0x7fffffu))return uint16_t((v>>16)|0x40);return uint16_t((v+0x7fffu+((v>>16)&1u))>>16);}
template<class T> static T read_le(const uint8_t* p){T v;std::memcpy(&v,p,sizeof(v));return v;}
template<class T> static std::vector<T> copy_vec(const uint8_t* p,size_t n){check(n%sizeof(T)==0,"array byte count");std::vector<T> v(n/sizeof(T));if(n)std::memcpy(v.data(),p,n);return v;}
struct Mapped {
 int fd=-1;uint8_t* p=nullptr;size_t n=0;
 explicit Mapped(const std::string& file){fd=open(file.c_str(),O_RDONLY);check(fd>=0,"cannot open "+file);struct stat st{};check(fstat(fd,&st)==0&&st.st_size>0,"invalid file");n=size_t(st.st_size);void* m=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);check(m!=MAP_FAILED,"mmap failed");p=(uint8_t*)m;}
 ~Mapped(){if(p)munmap(p,n);if(fd>=0)close(fd);}
 const uint8_t* at(size_t o,size_t len)const{check(o<=n&&len<=n-o,"file bounds");return p+o;}
};
static std::vector<uint8_t> inflate(const uint8_t* src,size_t n,size_t max,bool exact){
 std::vector<uint8_t> out(max);uLongf size=max;int rc=uncompress(out.data(),&size,src,n);check(rc==Z_OK&&(!exact||size==max),"invalid zlib payload");out.resize(size);return out;
}
static json json_bytes(const uint8_t* p,size_t n){return json::parse(p,p+n);}
struct Entry{json desc;size_t off,n;};
struct Wire {
 Mapped file;json hdr;std::map<std::string,std::map<std::string,Entry>> groups;
 explicit Wire(const std::string& path):file(path){
  check(file.n>=44&&!memcmp(file.p,"FERMV510",8),"unsupported wire magic");
  size_t len=read_le<uint32_t>(file.p+8);check(len>0&&len<1024*1024,"directory length");auto p=file.at(44,len);
  check(sha256(p,len)==hex(file.p+12,32),"directory SHA");
  auto raw=inflate(p,len,16*1024*1024,false);hdr=json_bytes(raw.data(),raw.size());
  check(hdr.at("format")=="fermion_v51_wire_v1"&&hdr.at("total_bytes").get<size_t>()==file.n,"wire format/size");
  size_t off=hdr.at("header_bytes");check(off>=44+len,"payload start");
  for(auto& row:hdr.at("entries")){
   auto desc=row[0];std::string g=desc[0],k=desc[1];size_t n=row[1];auto data=file.at(off,n);
   if(n)check(sha256(data,n)==row[2].get<std::string>(),"payload SHA "+g+"/"+k);
   check(groups[g].emplace(k,Entry{desc,off,n}).second,"duplicate entry");off+=n;
  }
  check(off==file.n,"unaccounted file bytes");
 }
 const Entry& get(const std::string& g,const std::string& k)const{return groups.at(g).at(k);}
 bool has(const std::string& g,const std::string& k)const{auto i=groups.find(g);return i!=groups.end()&&i->second.count(k);}
 const uint8_t* bytes(const Entry& e)const{return file.at(e.off,e.n);}
 template<class T> T constant(const std::string& g,const std::string& k)const{auto& e=get(g,k);check(e.desc[2]=="const"&&e.n==0,"not a constant");return e.desc[4].get<T>();}
};
struct Numeric {
 Mapped file;json hdr;std::map<std::string,std::vector<uint8_t>> arrays;
 explicit Numeric(const std::string& path):file(path){
  check(file.n>=48&&!memcmp(file.p,"N2DATA01",8),"numeric data magic");size_t h=read_le<uint64_t>(file.p+8);
  check(h>0&&h<16*1024*1024,"numeric header size");auto p=file.at(48,h);check(sha256(p,h)==hex(file.p+16,32),"numeric header SHA");hdr=json_bytes(p,h);
  check(hdr.at("format")=="neutrino2-native-numeric-data-v1","numeric format");
  size_t total=0;std::vector<std::pair<size_t,size_t>> intervals;
  for(auto it=hdr.at("entries").begin();it!=hdr.at("entries").end();++it){auto& e=it.value();size_t off=e.at("offset"),n=e.at("compressed_bytes"),r=e.at("raw_bytes");check(r<=32*1024*1024,"numeric array too large");auto d=inflate(file.at(48+h+off,n),n,r,true);check(sha256(d.data(),d.size())==e.at("sha256").get<std::string>(),"numeric array SHA "+it.key());arrays.emplace(it.key(),std::move(d));total+=n;intervals.emplace_back(off,off+n);}
  std::sort(intervals.begin(),intervals.end());size_t cursor=0;for(auto r:intervals){check(r.first==cursor,"numeric payload overlap/gap");cursor=r.second;}check(cursor==total&&48+h+total==file.n,"numeric extent");
 }
 template<class T> std::vector<T> array(const std::string& k)const{auto& a=arrays.at(k);return copy_vec<T>(a.data(),a.size());}
 Rotation rot(int li,const std::string& name)const{
  auto key=std::to_string(li)+":"+name;auto& m=hdr.at("coefficients").at("rotations").at(key);
  if(m.is_null())return {};
  Rotation r;r.H=m.at("h");size_t C=m.at("C");r.sign=array<int8_t>("coeff:"+key+":sign");r.q=array<float>("coeff:"+key+":q");check(C%r.H==0&&r.sign.size()==C&&r.q.size()==(C/r.H)*(C/r.H),"rotation shape");return r;
 }
 void patch(const std::string& name,Tensor& t)const{
  if(t.type!=Tensor::BF16)return;
  auto& r=hdr.at("reference").at("tensors").at(name);
  check(t.shape==r.at("shape").get<std::vector<size_t>>()&&t.count()==r.at("count").get<size_t>(),"reference shape "+name);
  check(sha256(t.bytes.data(),t.bytes.size())==r.at("base_sha256").get<std::string>(),"deterministic tensor SHA "+name);
  size_t n=r.at("patch_count");if(n){auto gaps=array<uint32_t>("patch:"+name+":gaps");auto vals=array<uint16_t>("patch:"+name+":values");check(gaps.size()==n&&vals.size()==n,"rounding patch extent");uint64_t pos=0;for(size_t i=0;i<n;++i){check(i==0||gaps[i]>0,"rounding patch order");pos+=gaps[i];check(pos<t.count(),"rounding patch bounds");memcpy(t.bytes.data()+2*pos,&vals[i],2);}}
  check(sha256(t.bytes.data(),t.bytes.size())==r.at("reference_sha256").get<std::string>(),"reference tensor SHA "+name);
 }
};
struct ModelData::Impl{
 Wire wire;Numeric numeric;
 Impl(const std::string& a,const std::string& b):wire(a),numeric(b){}
};
static Tensor side(const Wire& w,const Numeric& c,const std::string& key){
 auto& e=w.get("side",key);auto m=e.desc[3];auto shape=m.at("shape").get<std::vector<size_t>>();size_t n=product(shape);std::string mode=m.at("mode");Tensor t;
 t.shape=shape;
 if(mode=="native"){
  std::string dt=m.at("dtype");check(dt=="torch.float32"||dt=="torch.bfloat16","unsupported side dtype");t.type=dt=="torch.float32"?Tensor::F32:Tensor::BF16;size_t bytes=n*(t.type==Tensor::F32?4:2);check(bytes==e.n,"side size");t.bytes.assign(w.bytes(e),w.bytes(e)+bytes);
 }else{
  check(mode=="q8_g64"&&m.at("bits")==8&&m.at("gsize")==64&&m.at("q_len")==n&&e.n==n+n/64*2,"unsupported side encoding");
  t.type=m.at("orig_dtype")=="torch.bfloat16"?Tensor::BF16:Tensor::F32;t.bytes.resize(n*(t.type==Tensor::F32?4:2));auto p=w.bytes(e);
  for(size_t i=0;i<n;++i){float v=(int(p[i])-127)*fp16_to_f32(read_le<uint16_t>(p+n+2*(i/64)));if(t.type==Tensor::F32)memcpy(t.bytes.data()+4*i,&v,4);else{auto b=f32_to_bf16(v);memcpy(t.bytes.data()+2*i,&b,2);}}
 }
 c.patch("side."+key,t);return t;
}
static Tensor attention(const Wire& w,const Numeric& c,int li,const std::string& key,const std::string& shortname){
 std::string g="L"+std::to_string(li)+".self_attn."+key;auto shape=w.constant<std::vector<size_t>>(g,"shape");
 check(shape.size()==2,"attention shape");int R=shape[0],C=shape[1],bits=w.constant<int>(g,"bits"),gs=w.constant<int>(g,"gsize");
 auto& raw=w.get(g,"q");auto& sc=w.get(g,"sc");
 check(raw.n==size_t(R)*C*bits/8&&sc.n==size_t(R)*C/gs*2,"attention extent");
 auto levels=c.array<float>("coeff:nf"+std::to_string(bits));auto rot=c.rot(li,"self_attn."+key);
 int rank=0;const uint16_t *A=nullptr,*B=nullptr;
 if(w.has(g,"eora_A")){auto& a=w.get(g,"eora_A");auto& b=w.get(g,"eora_B");rank=a.desc[4][1];check(a.n==size_t(R)*rank*2&&b.n==size_t(rank)*C*2,"EORA shape");A=reinterpret_cast<const uint16_t*>(w.bytes(a));B=reinterpret_cast<const uint16_t*>(w.bytes(b));}
 Tensor t{Tensor::BF16,shape,std::vector<uint8_t>(size_t(R)*C*2)};
 int rc=wire_decode_nf(w.bytes(raw),reinterpret_cast<const uint16_t*>(w.bytes(sc)),levels.data(),R,C,bits,gs,rot.H,rot.sign.data(),rot.q.data(),A,B,rank,reinterpret_cast<uint16_t*>(t.bytes.data()));
 check(rc==0,"attention decode "+g);c.patch("attn."+std::to_string(li)+"."+shortname,t);return t;
}
static Tensor vocab(const Wire& w,const Numeric& c,const std::string& name){
 const auto& e=w.get(name,"vocab_v51");auto m=e.desc[3];int C=m.at("C"),NV=m.at("NV"),vb=m.at("vb_start"),n4=m.at("n_q4"),n3=m.at("n_q3"),nt=m.at("n_tail"),rate=m.at("tail_r"),g4=m.at("q4_g"),g3=m.at("q3_g");
 check(vb%4==0&&n4+n3+nt==vb&&C%576==0,"vocab dimensions");
 auto p=w.bytes(e);std::array<std::vector<int>,3> ids;
 for(int i=0;i<vb;++i){int t=(p[i/4]>>(2*(i%4)))&3;check(t<3,"invalid vocab flag");ids[t].push_back(i);}
 check(ids[0].size()==size_t(n4)&&ids[1].size()==size_t(n3)&&ids[2].size()==size_t(nt),"vocab tier count");
 size_t q4=vb/4,s4=q4+size_t(n4)*C/2,q3=s4+size_t(n4)*C/g4*2,s3=q3+size_t(n3)*C*3/8,tp=s3+size_t(n3)*C/g3*2,alpha=tp+size_t(nt)*C*rate/32,special=alpha+2*nt;
 check(special+size_t(NV-vb)*C*2==e.n,"vocab payload size");
 auto rot=c.rot(0,name);auto cb=c.array<float>("coeff:vocab_cb");
 Tensor t{Tensor::BF16,{size_t(NV),size_t(C)},std::vector<uint8_t>(size_t(NV)*C*2)};
 constexpr int chunk=512;std::vector<uint16_t> temp(size_t(chunk)*C);
 auto nf=[&](int bits,int g,size_t qo,size_t so,const std::vector<int>& ixs){
  auto levels=c.array<float>("coeff:nf"+std::to_string(bits));
  for(size_t i=0;i<ixs.size();i+=chunk){int k=std::min<size_t>(chunk,ixs.size()-i);check(wire_decode_nf(p+qo+i*C*bits/8,reinterpret_cast<const uint16_t*>(p+so+i*C/g*2),levels.data(),k,C,bits,g,rot.H,rot.sign.data(),rot.q.data(),nullptr,nullptr,0,temp.data())==0,"vocab NF decode");for(int j=0;j<k;++j)memcpy(t.bytes.data()+size_t(ixs[i+j])*C*2,temp.data()+size_t(j)*C,C*2);}
 };
 nf(4,g4,q4,s4,ids[0]);nf(3,g3,q3,s3,ids[1]);
 for(int i=0;i<nt;i+=chunk){int k=std::min(chunk,nt-i);check(wire_decode_vocab_tail(p+tp+size_t(i)*C*rate/32,reinterpret_cast<const uint16_t*>(p+alpha+i*2),cb.data(),k,C,rate,rot.H,rot.sign.data(),rot.q.data(),temp.data())==0,"vocab tail decode");for(int j=0;j<k;++j)memcpy(t.bytes.data()+size_t(ids[2][i+j])*C*2,temp.data()+size_t(j)*C,C*2);}
 memcpy(t.bytes.data()+size_t(vb)*C*2,p+special,size_t(NV-vb)*C*2);
 c.patch(name+"_w",t);return t;
}
static Bank bank(const Wire& w,int li,const std::string& side){
 std::string g="L"+std::string(li<10?"0":"")+std::to_string(li);auto s=w.constant<std::vector<int>>(g,side+"::shape");check(s.size()==3&&s[2]%576==0,"expert shape");
 Bank b;b.E=s[0];b.R=s[1];b.C=s[2];b.tiles=b.C/576;b.offsets.resize(b.E,-1);
 auto& rr=w.get(g,side+"::rates");auto& aa=w.get(g,side+"::alpha");check(rr.n==size_t(b.E)&&aa.n==size_t(b.E)*b.R*2,"expert metadata shape");
 b.rates=copy_vec<int8_t>(w.bytes(rr),rr.n);b.alpha=copy_vec<uint16_t>(w.bytes(aa),aa.n);
 size_t start=0,end=0;
 for(int r=4;r<=8;++r){std::vector<int> ix;for(int e=0;e<b.E;++e)if(b.rates[e]==r)ix.push_back(e);if(ix.empty())continue;
  auto& e=w.get(g,side+"::p_r"+std::to_string(r));size_t size=size_t(b.R)*b.tiles*(144*r/8);check(e.n==ix.size()*size,"expert rate group size");
  if(b.packed==nullptr){start=e.off;end=start;b.packed=w.bytes(e);}check(e.off==end,"noncontiguous rate data");
  for(size_t i=0;i<ix.size();++i){b.offsets[ix[i]]=e.off-start+i*size;}end+=e.n;
 }
 check(b.packed&&std::none_of(b.offsets.begin(),b.offsets.end(),[](auto n){return n<0;}),"missing expert entries");b.packed_bytes=end-start;
 return b;
}
static Tensor as_f32(Tensor t){if(t.type==Tensor::F32)return t;std::vector<uint8_t> out(t.count()*4);for(size_t i=0;i<t.count();++i){float x=bf16_to_f32(read_le<uint16_t>(t.bytes.data()+2*i));memcpy(out.data()+4*i,&x,4);}t.type=Tensor::F32;t.bytes=std::move(out);return t;}
static Tensor transpose(Tensor t,bool flip=false){
 check(t.shape.size()==2,"transpose rank");size_t R=t.shape[0],C=t.shape[1],sz=t.type==Tensor::F32?4:2;
 Tensor out{t.type,{C,R},std::vector<uint8_t>(t.bytes.size())};
 for(size_t r=0;r<R;++r)for(size_t c=0;c<C;++c)memcpy(out.bytes.data()+(c*R+r)*sz,t.bytes.data()+((flip?R-1-r:r)*C+c)*sz,sz);
 return out;
}
static std::vector<float> floats(Tensor t){t=as_f32(std::move(t));return copy_vec<float>(t.bytes.data(),t.bytes.size());}
ModelData::ModelData(const std::string& original,const std::string& numeric, bool compact_controller):impl(new Impl(original,numeric)){
 auto& w=impl->wire;auto& c=impl->numeric;auto cfg=c.hdr.at("coefficients").at("config");
 check(cfg["hidden_size"]==2304&&cfg["num_hidden_layers"]==24&&cfg["num_key_value_heads"]==8&&cfg["num_attention_heads"]==24&&cfg["head_dim"]==128&&cfg["vocab_size"]==200058,"unsupported architecture");
 route_scale=cfg["route_scale"];expert_codebook=c.array<float>("coeff:exp_cb");
 auto bias=copy_vec<float>(w.bytes(w.get("bias","e_score_correction_bias")),w.get("bias","e_score_correction_bias").n);check(bias.size()==24*128,"router bias");
 std::set<std::string> used;
 auto take=[&](const std::string& k){check(used.insert(k).second,"side tensor reused "+k);return side(w,c,k);};
 auto put=[&](const std::string& name,Tensor t,std::vector<size_t> shape,bool f32=false){check(t.count()==product(shape),"shape mismatch "+name);t.shape=std::move(shape);if(f32)t=as_f32(std::move(t));check(tensors.emplace(name,std::move(t)).second,"duplicate mapped tensor "+name);};
 constexpr size_t C=2304,H=24,K=8,HD=128,L=24,V=200058,E=128;
 put("token_embd.weight",vocab(w,c,"embed"),{V,C});put("output.weight",vocab(w,c,"head"),{V,C});
 put("token_embd_norm.weight",take("embed_tokens.embed_norm.weight"),{C},true);put("output_norm.weight",take("norm.weight"),{C},true);put("output_res_query.weight",take("final_input.query"),{C},true);
 auto msg=take("message_input.query");msg=as_f32(std::move(msg));
 std::set<int> local;for(auto i:cfg["local_layer_ids"])local.insert(i.get<int>());
 for(int i=0;i<int(L);++i){
  std::string b="blk."+std::to_string(i)+".",s="layers."+std::to_string(i)+".";bool swa=local.count(i);
  put(b+"attn_q.weight",attention(w,c,i,"q_proj.linear","q_proj"),{H*HD,C});
  put(b+"attn_k.weight",attention(w,c,i,"k_proj.linear","k_proj"),{K*HD,C});
  put(b+"attn_v.weight",attention(w,c,i,"v_proj.linear","v_proj"),{K*HD,C});
  put(b+"attn_output.weight",attention(w,c,i,"o_proj.linear","o_proj"),{C,H*HD});
  put(b+"attn_gate.weight",attention(w,c,i,"o_proj.gate_proj","o_gate"),{H*HD,C});
  put(b+"attn_rel.weight",attention(w,c,i,"relative_position_bias.linear","rpb_proj"),{H*16,C});
  put(b+"attn_q_clip.weight",take(s+"self_attn.q_proj.norm.scale"),{H,HD},true);
  put(b+"attn_rel_clip.weight",take(s+"self_attn.relative_position_bias.norm.scale"),{H,16},true);
  put(b+"attn_rel_bias.weight",transpose(take(s+"self_attn.relative_position_bias.proj")),{1024,16},true);
  put(b+"attn_sink_proj.weight",take(s+"self_attn.sink_proj.weight"),{H,C});
  for(std::string ss:{"k","v"}){
   std::string key=s+"self_attn."+ss+"_proj.sconv.";
   Tensor t=swa?take(key+"conv1d.weight"):transpose(take(key+"static_weight"),true);
   if(!swa)put(b+"attn_"+ss+"_conv_proj.weight",take(key+"weight_proj.weight"),{4*K,C});
   put(b+"attn_"+ss+"_conv.weight",std::move(t),{K*HD,4},true);
  }
  put(b+"attn_post_conv.weight",take(s+"post_attention_convolution.conv1d.weight"),{C,4},true);
  put(b+"ffn_post_conv.weight",take(s+"post_mlp_convolution.conv1d.weight"),{C,4},true);
  if(swa)put(b+"attn_norm.weight",take(s+"input_layernorm.weight"),{C},true);
  else for(std::string ss:{"q","k","v"})put(b+"attn_"+ss+"_inp_norm.weight",take(s+ss+"_input_layernorm.weight"),{C},true);
  if(i>0)put(b+"attn_res_query.weight",take(s+"attention_input.query"),swa?std::vector<size_t>{C}:std::vector<size_t>{3,C},true);
  put(b+"ffn_res_query.weight",take(s+"mlp_input.query"),{C},true);
  put(b+"ffn_norm.weight",take(s+"post_attention_layernorm.weight"),{C},true);
  Layer layer;layer.router=floats(take(s+"mlp.gate.weight"));layer.bias.assign(bias.begin()+i*E,bias.begin()+(i+1)*E);
  layer.gu=bank(w,i,"gu");layer.dn=bank(w,i,"dn");layer.gu_rot=c.rot(i,"gu");layer.dn_rot=c.rot(i,"dn");layers.push_back(std::move(layer));
  if(i>=6&&i<18){
   size_t n=4*C*4,start=size_t(i-6)*n;Tensor slice{Tensor::F32,{4,C},std::vector<uint8_t>(msg.bytes.begin()+start,msg.bytes.begin()+start+n)};
   put(b+"loop_msg_query.weight",std::move(slice),{4,C},true);
   for(auto pair:std::array<std::pair<const char*,const char*>,4>{{{"q","q"},{"k","k"},{"v","v"},{"mlp","ffn"}}}){
    std::string q=s+pair.first+"_message_gate.",y=b+"loop_"+pair.second+"_ctrl_";
    put(y+"down.weight",take(q+"down_proj.weight"),{64,2*C},!compact_controller);
    put(y+"gain.weight",take(q+"message_gate_proj.weight"),{C,64},true);
    put(y+"forget.weight",take(q+"forget_gate_proj.weight"),{C,64},true);
   }
  }
  std::cerr<<"native mapped layer "<<i<<"\n";
 }
 check(used.size()==w.groups.at("side").size()&&tensors.size()==608&&layers.size()==24,"incomplete model mapping");
}
ModelData::~ModelData()=default;
void ModelData::release_backbone(){tensors.clear();}
}
