#include "../nano.hpp"
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
using namespace std;
int main(int argc,char** argv) try {
    if(argc!=4) return 2;
    bool ref=string(argv[2])=="ref";
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;mp.vocab_only=!ref;
    auto* model=llama_model_load_from_file(argv[1],mp);if(!model)throw runtime_error("model");
    auto* v=llama_model_get_vocab(model);
    auto cp=llama_context_default_params(); cp.n_ctx=4096;cp.n_batch=256;cp.n_ubatch=256;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if(ref && getenv("NANO_TRACE"))cp.cb_eval=[](ggml_tensor *t,bool ask,void*){
        if(!string_view(t->name).starts_with("l_out-"))return false;
        if(!ask){vector<char> data(ggml_nbytes(t));ggml_backend_tensor_get(t,data.data(),0,data.size());ofstream(string("diagnostics/ref-")+t->name,ios::binary).write(data.data(),data.size());}return true;
    };
    auto* ctx=ref?llama_init_from_model(model,cp):nullptr;
    if(ref&&!ctx)throw runtime_error("context");
    auto engine=ref?nullptr:make_unique<nano::Engine>(argv[1],4096);
    auto step=[&](span<int32_t> ids){
        if(ref){if(llama_decode(ctx,llama_batch_get_one(ids.data(),ids.size())))throw runtime_error("decode");return static_cast<const float*>(llama_get_logits_ith(ctx,-1));}
        engine->step(ids);return engine->logits().data();
    };
    string prompt="<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]What is 17 times 23? Reply with just the number.[/INST]";
    vector<int32_t> ids(512);int n=llama_tokenize(v,prompt.data(),prompt.size(),ids.data(),ids.size(),false,true);if(n<=0)throw runtime_error("tokenize");ids.resize(n);
    ofstream dest(argv[3],ios::binary);
    auto dump=[&](const float *l){dest.write((const char*)l,nano::vocab_size*4);dest.flush();cerr<<"argmax "<<(max_element(l,l+nano::vocab_size)-l)<<"\n";};
    cerr<<"prompt tokens "<<n<<"\n";
    dump(step(ids));
    if(getenv("NANO_TRACE"))return 0;
    for(int i=0;i<4;i++)dump(step(span(ids).subspan(i+4,1)));
    vector<int32_t> more(256); for(int i=0;i<256;i++)more[i]=3000+i;
    for(int i=0;i<9;i++){auto l=step(more);if(i==0||i==8)dump(l);}
    dump(step(span(ids).first(1)));
    if(!ref){
      vector<byte> snap(engine->state_bytes());engine->save(snap);auto pos=engine->position();
      auto input=span(ids).first(1);step(input);vector<float> saved(engine->logits().begin(),engine->logits().end());
      engine->load(snap,pos);step(input);if(!equal(saved.begin(),saved.end(),engine->logits().begin()))throw runtime_error("snapshot mismatch");cerr<<"snapshot replay identical\n";
    }
    auto begin=chrono::steady_clock::now(); for(int i=0;i<64;i++) step(span(ids).subspan(i%n,1));
    cerr<<"decode tok/s "<<64/chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<"\n";
    if(ctx)llama_free(ctx);llama_model_free(model);
} catch(exception &e){cerr<<e.what()<<"\n";return 1;}
