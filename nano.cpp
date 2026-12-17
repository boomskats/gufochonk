// NemoChonk Nano text execution for Gufo. No llama_context or llama_decode.
// Layout and layer equations follow the Mistral checkpoint and the MIT-licensed
// fakerybakery/llama.cpp f588180 Mistral5 reference. GGML supplies GPU ops.
#include "nano.hpp"
#include <ggml-cpp.h>
#include <ggml-backend.h>
#include <ggml-alloc.h>
#include <gguf.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace nano {
using T = ggml_tensor*;
constexpr int dim=3072, channels=16896, heads=24, latent=768, routes=10, layers=40;
constexpr float eps=1e-5f;
static int round_context(int n) { return ((n+255)/256)*256; }
static void check(bool ok, const std::string &why) { if(!ok) throw std::runtime_error(why); }
struct History { T conv{}, rec{}, key{}, val{}, index{}; };
struct Graph {
    ggml_context_ptr storage;
    ggml_cgraph *graph{};
    T ids{}, pos{}, mask{}, result{};
#ifdef NANO_DIAGNOSTICS
    std::vector<T> trace;
#endif
    int count=0, window=0;
};
struct Engine::Impl {
    ggml_backend_ptr device, cpu;
    ggml_context_ptr meta, states;
    ggml_backend_buffer_ptr params, memory;
    std::unordered_map<std::string,T> tensors;
    std::array<History,layers> cache{};
    Graph plan;
    ggml_backend_sched_ptr sched;
    std::vector<float> logits=std::vector<float>(vocab_size);
    int capacity, at=0;
    size_t bytes=0, state_size=0;
    std::vector<T> save_order;
    explicit Impl(const std::string &path,int limit):capacity(limit) {
        check(limit>0 && limit<=32768,"Nano supports contexts up to 32768");
        device.reset(ggml_backend_init_by_name("ROCm0",nullptr));
        check(bool(device),"No GPU backend");
        cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,nullptr));
        check(bool(cpu),"No CPU backend");
        ggml_context *raw=nullptr;
        gguf_context_ptr file(gguf_init_from_file(path.c_str(),{true,&raw}));
        meta.reset(raw);
        check(file && meta && gguf_get_n_tensors(file.get())==1048,"Expected Nano MXFP4/Q8_0 GGUF");
        std::ifstream stream(path,std::ios::binary);
        int experts=0, q8=0;
        for(int i=0;i<1048;i++) {
            auto name=gguf_get_tensor_name(file.get(),i);
            auto t=ggml_get_tensor(raw,name);
            check(t!=nullptr,"Missing tensor");
            tensors.emplace(name,t);
            experts+=t->type==GGML_TYPE_MXFP4;
            q8+=t->type==GGML_TYPE_Q8_0;
        }
        check(experts==56 && q8==402 && tensors.at("output.weight")->ne[1]==vocab_size,"Wrong quantization or model");
        params.reset(ggml_backend_alloc_ctx_tensors(raw,device.get()));
        check(bool(params),"Cannot allocate Nano weights");
        ggml_backend_buffer_set_usage(params.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<char> chunk(32u<<20);
        for(int i=0;i<1048;i++) {
            T t=tensors.at(gguf_get_tensor_name(file.get(),i));
            stream.seekg(gguf_get_data_offset(file.get())+gguf_get_tensor_offset(file.get(),i));
            for(size_t off=0;off<ggml_nbytes(t);off+=chunk.size()) {
                const auto len=std::min(chunk.size(),ggml_nbytes(t)-off);
                check(bool(stream.read(chunk.data(),len)),"Short read of "+std::string(t->name));
                ggml_backend_tensor_set(t,chunk.data(),off,len);
                bytes+=len;
            }
        }
        states.reset(ggml_init({1<<20,nullptr,true}));
        auto state=[&](ggml_type type,int x,int y,int z=1){
            auto t=ggml_new_tensor_3d(states.get(),type,x,y,z);
            save_order.push_back(t); state_size+=ggml_nbytes(t); return t;
        };
        for(int l=0;l<layers;l++) {
            auto &s=cache[l];
            if(tensors.contains("blk."+std::to_string(l)+".ssm_a")) {
                s.conv=state(GGML_TYPE_F32,3,channels);
                s.rec=state(GGML_TYPE_F32,128,128,heads);
            } else {
                s.key=state(GGML_TYPE_F16,256,round_context(limit));
                s.val=state(GGML_TYPE_F16,256,round_context(limit));
                s.index=state(GGML_TYPE_F16,128,round_context(limit));
            }
        }
        memory.reset(ggml_backend_alloc_ctx_tensors(states.get(),device.get()));
        check(bool(memory),"Cannot allocate recurrent and attention cache");
        ggml_backend_buffer_clear(memory.get(),0);
        ggml_backend_t backends[2]={device.get(),cpu.get()};
        sched.reset(ggml_backend_sched_new(backends,nullptr,2,16384,false,true));
        check(bool(sched),"Cannot create Nano scheduler");
        std::fprintf(stderr,"Nano: %s, %zu weight bytes, %zu state bytes\n",ggml_backend_name(device.get()),bytes,state_size);
    }

    struct Builder {
        Impl &m;
        Graph &p;
        ggml_context *c;
        int n;
        std::string prefix;
        T w(const std::string &name) { return m.tensors.at(prefix+name); }
        T mm(const std::string &key,T x) { return ggml_mul_mat(c,w(key+".weight"),x); }
        T rms(T x,const std::string &key) { return ggml_mul(c,ggml_rms_norm(c,x,eps),w(key+".weight")); }
        T stream(const std::string &key) {
            auto t=w(key+".weight");
            if(key.ends_with("retention"))t=ggml_scale_bias(c,ggml_sigmoid(c,ggml_scale(c,t,-1.f)),-.1f,1.f);
            else {t=ggml_sigmoid(c,t);if(key.ends_with("write"))t=ggml_scale(c,t,2.f);}
            return ggml_reshape_3d(c,t,1,1,3);
        }
        T read(T h,const std::string &tag) {
            auto mix=ggml_mul(c,h,stream(tag+"wide_res_read"+(tag.empty()?"out":"")));
            auto part=[&](int i){return ggml_view_2d(c,mix,dim,n,mix->nb[1],mix->nb[2]*i);};
            return ggml_add(c,ggml_add(c,part(0),part(1)),part(2));
        }
        T write(T h,T update,const std::string &tag) {
            auto a=ggml_mul(c,h,stream(tag+"_wide_res_retention"));
            auto b=ggml_mul(c,ggml_repeat_4d(c,update,dim,n,3,1),stream(tag+"_wide_res_write"));
            return ggml_add(c,a,b);
        }
        void commit(T t) { ggml_build_forward_expand(p.graph,t); }
        T activation(T x) { return ggml_sqr(c,ggml_relu(c,ggml_scale(c,ggml_tanh(c,ggml_scale(c,x,1.f/16)),16))); }
        T experts(T x) {
            auto probs=ggml_sigmoid(c,mm("ffn_gate_inp",x));
            auto ids=ggml_argsort_top_k(c,ggml_add(c,probs,w("exp_probs_b.bias")),routes);
            auto weights=ggml_reshape_2d(c,ggml_get_rows(c,ggml_reshape_3d(c,probs,1,512,n),ids),routes,n);
            weights=ggml_div(c,weights,ggml_clamp(c,ggml_sum_rows(c,weights),6.103515625e-5,INFINITY));
            weights=ggml_scale(c,ggml_reshape_3d(c,weights,1,routes,n),3.16f);
            // Keep the routing subgraph contiguous so GGML can fuse top-k.
            commit(weights);
            auto z=ggml_reshape_3d(c,mm("ffn_routed_down",x),latent,1,n);
            auto up=ggml_mul_mat_id(c,w("ffn_up_exps.weight"),z,ids);
            auto down=ggml_mul_mat_id(c,w("ffn_down_exps.weight"),activation(up),ids);
            auto all=ggml_mul(c,down,weights);
            auto part=[&](int i){return ggml_view_2d(c,all,latent,n,all->nb[2],i*all->nb[1]);};
            std::array<T,routes> parts;
            for(int i=0;i<routes;i++){parts[i]=part(i);commit(parts[i]);}
            auto sum=parts[0];
            for(int i=1;i<routes;i++){sum=ggml_add(c,sum,parts[i]);commit(sum);}
            return mm("ffn_routed_up",rms(sum,"ffn_routed_norm"));
        }
        T gdp(T x,History &s) {
            auto qkv=ggml_concat(c,ggml_concat(c,mm("attn_q",x),mm("attn_k",x),0),mm("attn_v",x),0);
            auto padded=ggml_concat(c,s.conv,ggml_transpose(c,qkv),0);
            auto tail=ggml_view_2d(c,padded,3,channels,padded->nb[1],n*sizeof(float));
            auto store=ggml_view_2d(c,s.conv,3*channels,1,3*channels*sizeof(float),0);
            commit(ggml_cpy(c,tail,store));
            auto conv=ggml_silu(c,ggml_ssm_conv(c,padded,w("ssm_conv1d.weight")));
            commit(conv);
            auto slice=[&](size_t offset,int width,int steps){
                return ggml_cont(c,ggml_view_4d(c,conv,width,steps,heads,n,width*4,width*steps*4,channels*4,offset*4));
            };
            auto unit=[&](T t){return ggml_scale(c,ggml_rms_norm(c,t,1.e-6f/128),1.f/std::sqrt(128.f));};
            auto triples=[&](T t){return ggml_reshape_3d(c,ggml_cont(c,ggml_permute(c,t,0,2,1,3)),t->ne[0],heads,3*n);};
            auto q=triples(ggml_repeat_4d(c,unit(slice(0,128,1)),128,3,heads,n));
            auto k=triples(unit(slice(dim,128,3)));
            auto v=triples(ggml_pad(c,slice(4*dim,64,3),64,0,0,0));
            auto g=ggml_mul(c,ggml_softplus(c,ggml_add(c,mm("ssm_alpha",x),w("ssm_dt.bias"))),w("ssm_a"));
            g=triples(ggml_pad(c,ggml_reshape_4d(c,g,1,1,heads,n),0,2,0,0));
            auto b=triples(ggml_reshape_4d(c,ggml_sigmoid(c,mm("ssm_beta",x)),1,3,heads,n));
            auto a=ggml_gated_delta_net_ext(c,q,k,v,g,b,s.rec,nullptr,nullptr,nullptr,nullptr,false);
            const size_t stride=128*heads*sizeof(float);
            constexpr int64_t state_elems=128*128*heads;
            auto rec_dst=ggml_view_3d(c,s.rec,state_elems,1,1,state_elems*sizeof(float),state_elems*sizeof(float),0);
            commit(ggml_cpy(c,ggml_view_1d(c,a,state_elems,3*n*stride),rec_dst));
            auto y=ggml_cont(c,ggml_view_3d(c,a,64,heads,n,128*4,3*stride,2*stride));
            auto gate=ggml_silu(c,ggml_reshape_3d(c,mm("attn_gate",x),64,heads,n));
            auto norm=ggml_rms_norm(c,ggml_mul(c,y,gate),eps);
            return mm("ssm_out",ggml_mul(c,ggml_reshape_2d(c,norm,64*heads,n),w("ssm_norm.weight")));
        }
        T attention(T x,History &s) {
            auto append=[&](T dest,T rows){
                commit(ggml_set_rows(c,dest,rows,p.pos));
                return ggml_view_2d(c,dest,dest->ne[0],p.window,dest->nb[1],0);
            };
            auto ln=[&](T t,std::string name){return ggml_add(c,ggml_mul(c,ggml_norm(c,t,1e-6f),w(name+".weight")),w(name+".bias"));};
            auto ik=append(s.index,ln(mm("indexer.attn_k",x),"indexer.k_norm"));
            T mask=p.mask;
            if(p.window>2048) {
                auto iq=ggml_reshape_3d(c,mm("indexer.attn_q_b",ln(x,"indexer.q_norm")),128,4,n);
                auto iw=ggml_scale(c,mm("indexer.proj",x),1.f/std::sqrt(512.f));
                auto score=ggml_lightning_indexer(c,iq,ggml_reshape_3d(c,ik,128,1,p.window),iw,mask);
                auto ids=ggml_reshape_2d(c,ggml_cont(c,ggml_top_k(c,score,2048)),2048,n);
                mask=ggml_top_k_mask(c,mask,ids,nullptr,nullptr,nullptr);
            }
            auto key=append(s.key,mm("attn_k",x));
            auto val=append(s.val,mm("attn_v",x));
            auto q=ggml_permute(c,ggml_reshape_3d(c,mm("attn_q",x),256,16,n),0,2,1,3);
            auto y=ggml_flash_attn_ext(c,q,key,val,mask,1.f/16,0,0);
            ggml_flash_attn_ext_set_n_kv_max(y,std::min(p.window,2048));
            ggml_prec_set_acc(y,GGML_PREC_F32);
            return mm("attn_output",ggml_reshape_2d(c,y,4096,n));
        }
        void build() {
            p.graph=ggml_new_graph_custom(c,16384,false);
            p.ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
            p.pos=ggml_new_tensor_1d(c,GGML_TYPE_I64,n);
            p.mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,p.window,n);
            for(T t:{p.ids,p.pos,p.mask}) ggml_set_input(t);
            auto h=ggml_repeat_4d(c,ggml_get_rows(c,w("token_embd.weight"),p.ids),dim,n,3,1);
            for(int l=0;l<layers;l++) {
                prefix="blk."+std::to_string(l)+".";
                auto &s=m.cache[l];
                auto before=h;
                auto x=rms(read(h,"attn_"),"attn_norm");
                h=write(h,s.conv?gdp(x,s):attention(x,s),"attn");
#ifdef NANO_DIAGNOSTICS
                if(std::getenv("NANO_TRACE"))p.trace.push_back(h);
#endif
                if(!m.tensors.contains(prefix+"ffn_norm.weight")) continue;
                auto f=rms(read(h,"ffn_"),"ffn_norm");
                bool routed=m.tensors.contains(prefix+"ffn_gate_inp.weight");
                std::string suffix=routed?"_shexp":"";
                auto delta=mm("ffn_down"+suffix,activation(mm("ffn_up"+suffix,f)));
                if(routed)delta=ggml_add(c,experts(rms(read(before,"ffn_shortcut_"),"ffn_shortcut_norm")),delta);
                h=write(h,delta,"ffn");
#ifdef NANO_DIAGNOSTICS
                if(!p.trace.empty())p.trace.back()=h;
#endif
            }
#ifdef NANO_DIAGNOSTICS
            for(auto t:p.trace)ggml_set_output(t);
#endif
            prefix.clear();
            auto out=read(h,"");
            p.result=mm("output",rms(ggml_view_1d(c,out,dim,(n-1)*out->nb[1]),"output_norm"));
            ggml_set_output(p.result);commit(p.result);
            ggml_backend_sched_reset(m.sched.get());
            for(T t:{p.ids,p.pos,p.mask}) ggml_backend_sched_set_tensor_backend(m.sched.get(),t,m.device.get());
            for(int i=0;i<ggml_graph_n_nodes(p.graph);i++) {
                auto node=ggml_graph_node(p.graph,i);
                check(ggml_backend_supports_op(m.device.get(),node),std::string("Unsupported GPU operation: ")+ggml_op_desc(node));
                ggml_backend_sched_set_tensor_backend(m.sched.get(),node,m.device.get());
            }
            check(ggml_backend_sched_alloc_graph(m.sched.get(),p.graph),"Cannot allocate Nano graph");
        }
    };
    void run(std::span<const int32_t> ids) {
        int n=ids.size();
        check(n>0 && n<=int(batch_size) && at+n<=capacity,"Invalid step size/context");
        for(int32_t id:ids) check(uint32_t(id)<vocab_size,"Invalid token");
        if(n!=plan.count || round_context(at+n)!=plan.window) {
            ggml_backend_sched_reset(sched.get());
            plan={}; plan.count=n; plan.window=round_context(at+n);
            plan.storage.reset(ggml_init({32u<<20,nullptr,true}));
            Builder{*this,plan,plan.storage.get(),n,{}}.build();
        }
        std::vector<int64_t> pos(n); std::iota(pos.begin(),pos.end(),at);
        std::vector<uint16_t> mask(n*plan.window,0xfc00);
        for(int i=0;i<n;i++)std::fill_n(mask.data()+i*plan.window,at+i+1,0);
        ggml_backend_tensor_set(plan.pos,pos.data(),0,n*8);
        ggml_backend_tensor_set(plan.ids,ids.data(),0,n*4);
        ggml_backend_tensor_set(plan.mask,mask.data(),0,mask.size()*2);
        check(ggml_backend_sched_graph_compute(sched.get(),plan.graph)==GGML_STATUS_SUCCESS,"GPU execution failed");
        ggml_backend_tensor_get(plan.result,logits.data(),0,logits.size()*4);
#ifdef NANO_DIAGNOSTICS
        int index=0;
        for(auto t:plan.trace){std::vector<char> data(ggml_nbytes(t));ggml_backend_tensor_get(t,data.data(),0,data.size());std::ofstream("diagnostics/new-l_out-"+std::to_string(index++),std::ios::binary).write(data.data(),data.size());}
#endif
        check(std::all_of(logits.begin(),logits.end(),[](float f){return std::isfinite(f);}),"Nonfinite logits");
        at+=n;
    }
};
Engine::Engine(const std::string &path,int capacity):impl(std::make_unique<Impl>(path,capacity)){}
Engine::~Engine()=default;
void Engine::reset(){impl->at=0;ggml_backend_buffer_clear(impl->memory.get(),0);}
void Engine::step(std::span<const int32_t> tokens){impl->run(tokens);}
std::span<const float> Engine::logits() const{return impl->logits;}
size_t Engine::position()const{return impl->at;}
size_t Engine::weights_bytes()const{return impl->bytes;}
size_t Engine::state_bytes()const{return impl->state_size+vocab_size*4;}
void Engine::save(std::span<std::byte> dst)const{
    check(dst.size()==state_bytes(),"Invalid snapshot size");
    for(auto t:impl->save_order){ggml_backend_tensor_get(t,dst.data(),0,ggml_nbytes(t));dst=dst.subspan(ggml_nbytes(t));}
    std::memcpy(dst.data(),impl->logits.data(),dst.size());
}
void Engine::load(std::span<const std::byte> src,size_t position){
    check(src.size()==state_bytes() && position<=size_t(impl->capacity),"Invalid snapshot");
    for(auto t:impl->save_order){ggml_backend_tensor_set(t,src.data(),0,ggml_nbytes(t));src=src.subspan(ggml_nbytes(t));}
    std::memcpy(impl->logits.data(),src.data(),src.size());impl->at=position;
}
}
