#include "cache.hpp"
#include <gufo/ext/registry.hpp>
#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <llama.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <filesystem>
#include <limits>

namespace gufo::nano_ext {
using Token=ext::TextRunnerToken;
using Tokens=std::vector<Token>;
using Json=nlohmann::ordered_json;
using View=std::string_view;
constexpr View call_marker="<nano_call>";

// Gufo's tool scanner requires '<' in its opening marker. Map only the
// dedicated Tekken control piece, never a substring of an ordinary piece.
void scan(View text,std::span<const View>,std::vector<ext::ScannedToolCall>*calls,
          std::vector<std::pair<size_t,size_t>>*spans,bool partial) {
    for(size_t cursor=0;;) {
        auto start=text.find(call_marker,cursor);
        if(start==View::npos)return;
        auto name=start+call_marker.size();
        auto args=text.find("[ARGS]",name);
        if(args==View::npos)return;
        auto endname=std::min(args,text.find("[CALL_ID]",name));
        ext::ScannedToolCall call;call.name=std::string(text.substr(name,endname-name));
        cursor=args+6;
        while(cursor<text.size() && std::isspace((unsigned char)text[cursor]))cursor++;
        if(cursor==text.size()||text[cursor]!='{')return;
        bool quote=false,escape=false; int depth=0;
        size_t body=cursor;
        for(;cursor<text.size();++cursor){
            char ch=text[cursor];
            if(escape){escape=false;continue;}
            if(quote && ch=='\\'){escape=true;continue;}
            if(ch=='"'){quote=!quote;continue;}
            if(quote)continue;
            if(ch=='{')++depth;
            if(ch=='}' && --depth==0){cursor++;break;}
        }
        if(depth!=0){if(partial)calls->push_back(std::move(call));return;}
        auto parsed=Json::parse(text.substr(body,cursor-body),nullptr,false);
        if(!parsed.is_object())return;
        for(auto &[key,v]:parsed.items())call.arguments.push_back({key,v.is_string()?v.get<std::string>():v.dump(),v.is_string()});
        call.valid=call.complete=true;calls->push_back(std::move(call));spans->emplace_back(start,cursor);
    }
}
class Runner final : public ext::TextModelRunner {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> vocab_model{nullptr,llama_model_free};
    const llama_vocab* vocab;
    uint32_t capacity;
    uint32_t draft_limit=0;
    std::shared_ptr<nano::Engine> engine;
    Tokens tokenize(View text,bool control)const{
        if(text.empty())return {};
        if(text.size()>size_t(INT32_MAX-2))throw std::length_error("oversize prompt");
        std::vector<int32_t> ids(text.size()+2);
        int n=llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,control);
        if(n<0)throw std::runtime_error("Tekken tokenization failed");
        return {ids.begin(),ids.begin()+n};
    }
    std::string piece(Token t)const{
        std::array<char,4096> buf;
        int n=llama_token_to_piece(vocab,t,buf.data(),buf.size(),0,true);
        if(n<0)throw std::runtime_error("Invalid token piece");
        View v(buf.data(),size_t(n));return std::string(v=="[TOOL_CALLS]"?call_marker:v);
    }
public:
    explicit Runner(const ext::TextRunnerOptions &o):capacity(o.max_context?o.max_context:32768){
        if(capacity>32768 || o.session_count!=1)throw std::invalid_argument("Nano requires one session and context <=32768");
        if(!o.vision_model_path.empty()||!o.disk_cache.directory.empty())throw std::invalid_argument("Nano supports text with RAM cache only");
        auto mp=llama_model_default_params();mp.vocab_only=true;mp.n_gpu_layers=0;
        vocab_model.reset(llama_model_load_from_file(o.model_path.c_str(),mp));
        if(!vocab_model)throw std::runtime_error("Cannot read Nano vocabulary");
        vocab=llama_model_get_vocab(vocab_model.get());
        if(llama_vocab_n_tokens(vocab)!=nano::vocab_size)throw std::runtime_error("Not a Nano vocabulary");
        std::string mtp_path;
        if(o.speculative.backend==ext::TextSpeculativeBackend::kMtp) {
            if(o.speculative.draft_model_path.empty())throw std::invalid_argument("Nano --speculative mtp requires --mtp-model");
            mtp_path=o.speculative.draft_model_path;
            draft_limit=std::clamp<uint32_t>(o.speculative.max_draft_tokens,1,nano::max_draft);
        } else if(o.speculative.backend!=ext::TextSpeculativeBackend::kDisabled) {
            throw std::invalid_argument("Nano supports only --speculative mtp or off");
        }
        engine=std::make_shared<nano::Engine>(o.model_path,capacity,mtp_path);
    }
    ext::TextRunnerDescriptor Descriptor()const override{
        return {.model_id="nemochonk-nano",.state_abi=engine->has_mtp()?"nano-hip-mtp-1":"nano-hip-1",.max_context=capacity,
            .capabilities={.incremental_prefill=true,.final_token_advance_required=false,.incremental_text_is_exact=true,
                           .multi_token_decode=engine->has_mtp(),.prefix_reuse=true},
            .scheduling={.pass_tokens=nano::batch_size,.max_layer_groups=1,.max_yield_decode_width=1}};
    }
    ext::TextRunnerResourceClaim ResourceClaim()const override{
        return {.resident_weights_bytes=engine->weights_bytes(),.per_request_state_bytes=engine->state_bytes(),
          .temporary_scratch_bytes=2048ull<<20,.retained_snapshot_capacity_bytes=4*engine->state_bytes()+(64ull<<20)};
    }
    std::vector<ext::TextExecutionPlan> SupportedPlans()const override{return {{.kind=ext::TextExecutionPlanKind::kSerial,.physical_width=1}};}
    uint32_t VocabularySize()const override{return nano::vocab_size;}
    Tokens Tokenize(View text)const override{return tokenize(text,false);}
    Tokens TokenizeControl(View text)const override{return tokenize(text,true);}
    ReasoningTags ReasoningBudgetTags()const override{return {"[THINK]","[/THINK]",{"[/THINK]"}};}
    std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary()const override {
        return std::make_shared<const sampling::ConstraintVocabulary>(nano::vocab_size,[this](uint32_t id){
            bool stop=llama_vocab_is_eog(vocab,id);
            return sampling::ConstraintVocabulary::Piece{stop?std::string{}:piece(id),stop};
        });
    }
    std::string ToolDialectId()const override{return "nano-v15";}
    std::optional<Tokens> RenderAndTokenize(const ext::ChatRequest &r)const override{
        using Role=ext::ChatRole;
        Tokens out;
        auto append=[&](View v,bool control=false){auto ids=tokenize(v,control);out.insert(out.end(),ids.begin(),ids.end());};
        auto tag=[&](View v){append(v,true);};
        tag("<s>");
        for(auto &m:r.messages)if(m.role==Role::kSystem||m.role==Role::kDeveloper){tag("[SYSTEM_PROMPT]");append(m.content);tag("[/SYSTEM_PROMPT]");}
        if(!r.tools.empty() && r.tool_choice!=ext::ChatRequest::ToolChoice::kNone){
            auto list=Json::array();
            for(auto &t:r.tools){
                if(!r.forced_tool_name.empty()&&r.forced_tool_name!=t.name)continue;
                Json f={{"name",t.name},{"description",t.description},{"parameters",Json::parse(t.parameters_json)}};
                list.push_back({{"type","function"},{"function",f}});
            }
            tag("[AVAILABLE_TOOLS]");append(list.dump());tag("[/AVAILABLE_TOOLS]");
        }
        auto e=r.reasoning.effort.value_or(ReasoningEffort::kLow);
        const char* effort=e==ReasoningEffort::kMax?"max":e>=ReasoningEffort::kHigh?"high":"low";
        tag("[MODEL_SETTINGS]");append(std::string("{\"reasoning_effort\": \"")+effort+"\"}");tag("[/MODEL_SETTINGS]");
        for(auto &m:r.messages){
            if(!m.images.empty())throw std::invalid_argument("Nano text only");
            if(m.role==Role::kUser){tag("[INST]");append(m.content);tag("[/INST]");}
            if(m.role==Role::kAssistant){
                if(!m.thought.empty()){tag("[THINK]");append(m.thought);tag("[/THINK]");}
                append(m.content);
                for(auto &t:m.tool_calls){
                    tag("[TOOL_CALLS]");append(t.name);
                    if(!t.id.empty()){tag("[CALL_ID]");append(t.id);}
                    auto args=Json::object();
                    for(auto &a:t.arguments)args[a.name]=a.is_string?Json(a.value):Json::parse(a.value);
                    tag("[ARGS]");append(args.dump());
                }
                tag("</s>");
            }
            if(m.role==Role::kTool){
                tag("[TOOL_RESULTS]");if(!m.tool_call_id.empty()){tag("[CALL_ID]");append(m.tool_call_id);tag("[TOOL_CONTENT]");}
                append(m.content);tag("[/TOOL_RESULTS]");
            }
        }
        return out;
    }
    std::string Decode(std::span<const Token> tokens)const override{
        std::string s;for(auto t:tokens)s+=piece(t);return s;
    }
    std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(cache::ResourceLedger&ledger,size_t)const override{return resources(ledger,engine);}
    std::unique_ptr<ext::TextRunnerState> BindComponentState(cache::Adapter&,cache::Slot &s)const override{return std::make_unique<Session>(dynamic_cast<Row&>(s));}
    void ReconcileComponentState(ext::TextRunnerState &s,size_t pos)const override{
        if(pos==0)engine->reset();
        if(engine->position()!=pos)throw std::logic_error("Nano restore position mismatch");
        dynamic_cast<Session&>(s).row.position=pos;
    }
    ext::TextPrefillStep Prefill(ext::TextRunnerState&s,std::span<const Token> prompt,size_t offset,size_t max_tokens)const override{
        auto &row=dynamic_cast<Session&>(s).row;
        if(!offset && engine->position())engine->reset();
        if(offset!=engine->position()||offset>=prompt.size())throw std::logic_error("Nano prefill position mismatch");
        size_t n=std::min({max_tokens,prompt.size()-offset,size_t(nano::batch_size)});
        auto ids=prompt.subspan(offset,n);
        engine->step(std::vector<int32_t>(ids.begin(),ids.end()));row.position=engine->position();
        return {.consumed_tokens=n,.decode_ready=offset+n==prompt.size()};
    }
    ext::TextDecodeSelection SelectNext(ext::TextRunnerState&s,sampling::SamplerState &sampler)const override{
        auto logits=engine->logits();
        auto token=static_cast<Token>(sampler.Sample(logits));
        bool stop=s.stop_at_eos()&&llama_vocab_is_eog(vocab,token);
        return {.stop=stop,.token=token,.piece=stop?std::string{}:piece(token),.logprobs=sampling::CollectLogprobs(logits,token,sampler.config().logprobs)};
    }
    void Advance(ext::TextRunnerState&s,Token token)const override{
        int32_t id=token;engine->step({&id,1});dynamic_cast<Session&>(s).row.position=engine->position();
    }
    ext::TextDecodeStep DecodeStep(ext::TextRunnerState&s,size_t max_tokens,sampling::SamplerState&sampler)const override{
        if(!engine->has_mtp()||draft_limit==0||max_tokens<=1||engine->position()+1>=capacity) {
            return ext::TextModelRunner::DecodeStep(s,max_tokens,sampler);
        }
        ext::TextDecodeStep step;
        auto first=SelectNext(s,sampler);
        step.stop=first.stop;
        if(first.stop){step.terminal_logprobs=std::move(first.logprobs);return step;}
        const Token t0=first.token;
        step.selections.push_back(std::move(first));
        const size_t d_count=std::min<size_t>({draft_limit,max_tokens-1,size_t(capacity)-engine->position()-1});
        if(d_count==0){Advance(s,t0);return step;}

        std::array<int32_t,nano::max_draft+1> cand{};
        cand[0]=int32_t(t0);
        const bool greedy=sampler.config().temperature<=0.0f||sampler.ForcedToken().has_value();
        std::array<sampling::SamplingDistribution,nano::max_draft> q_dists{};
        if(greedy) {
            auto argmax=[](std::span<const float> l){return int32_t(std::max_element(l.begin(),l.end())-l.begin());};
            cand[1]=argmax(engine->mtp_start(cand[0]));
            for(size_t k=1;k<d_count;k++) cand[k+1]=argmax(engine->mtp_next(cand[k]));
        } else {
            auto draft_sampler=sampler.WithoutConstraint();
            auto sample_draft=[&](std::span<const float> l,size_t idx){
                q_dists[idx]=draft_sampler.Distribution(l);
                auto tok=q_dists[idx].Sample(draft_sampler.mutable_rng_state());
                draft_sampler.Accept(tok);
                return int32_t(tok);
            };
            cand[1]=sample_draft(engine->mtp_start(cand[0]),0);
            for(size_t k=1;k<d_count;k++) cand[k+1]=sample_draft(engine->mtp_next(cand[k]),k);
        }

        engine->verify(std::span<const int32_t>(cand.data(),d_count+1));
        size_t accepted=0;
        for(size_t k=0;k<d_count;k++) {
            auto vlogits=engine->verify_logits(k);
            const Token draft_tok=Token(cand[k+1]);
            if(greedy||sampler.ForcedToken().has_value()) {
                auto probe=sampler;
                const Token target_tok=static_cast<Token>(probe.Sample(vlogits));
                if(target_tok!=draft_tok) break;
                sampler=std::move(probe);
                const bool is_stop=s.stop_at_eos()&&llama_vocab_is_eog(vocab,target_tok);
                if(is_stop) {
                    step.stop=true;
                    step.terminal_logprobs=sampling::CollectLogprobs(vlogits,target_tok,sampler.config().logprobs);
                    break;
                }
                step.selections.push_back({.stop=false,.token=target_tok,.piece=piece(target_tok),
                                           .logprobs=sampling::CollectLogprobs(vlogits,target_tok,sampler.config().logprobs)});
                accepted++;
            } else {
                auto p_dist=sampler.Distribution(vlogits);
                const double p_prob=p_dist.probability(draft_tok);
                const double q_prob=q_dists[k].probability(draft_tok);
                if(q_prob>0.0 && sampler.Uniform()*q_prob<p_prob) {
                    sampler.Accept(draft_tok);
                    const bool is_stop=s.stop_at_eos()&&llama_vocab_is_eog(vocab,draft_tok);
                    if(is_stop) {
                        step.stop=true;
                        step.terminal_logprobs=sampling::CollectLogprobs(vlogits,draft_tok,sampler.config().logprobs);
                        break;
                    }
                    step.selections.push_back({.stop=false,.token=draft_tok,.piece=piece(draft_tok),
                                               .logprobs=sampling::CollectLogprobs(vlogits,draft_tok,sampler.config().logprobs)});
                    accepted++;
                } else {
                    std::vector<sampling::TokenId> q_ids;
                    std::vector<float> q_probs;
                    auto entries=q_dists[k].entries();
                    q_ids.reserve(entries.size()); q_probs.reserve(entries.size());
                    for(const auto &e:entries){q_ids.push_back(e.token);q_probs.push_back(float(e.value));}
                    auto corr=p_dist.SampleResidual(q_ids,q_probs,sampler.mutable_rng_state());
                    sampler.DeferSample(corr);
                    break;
                }
            }
        }
        engine->commit(accepted+1);
        dynamic_cast<Session&>(s).row.position=engine->position();
        step.draft_rounds=1;
        step.draft_tokens=d_count;
        step.draft_accepted_tokens=accepted;
        return step;
    }
    size_t CheckpointPosition(const ext::TextRunnerState&s)const override{return dynamic_cast<const Session&>(s).row.position;}
};
bool probe(const core::GgufReader &reader){
    return reader.GetMetadataString("general.architecture")=="mistral5" && reader.GetTensorCount()==1048 && reader.FindTensor("blk.39.ssm_a") && reader.FindTensor("blk.3.ffn_up_exps.weight");
}
bool path_probe(View path){
    if(!std::filesystem::is_regular_file(path))return false;
    std::string error;
    auto r=core::GgufReader::OpenFile(std::filesystem::path(path),&error,{.allow_unsized_tensors=true});return r&&probe(*r);
}
std::shared_ptr<ext::TextModelRunner> create(const ext::TextRunnerOptions &opts,std::string *error){
    try{return std::make_shared<Runner>(opts);}catch(const std::exception&e){if(error)*error=e.what();return {};}
}
}
void nemochonk_register(gufo::ext::Registry&){
    using namespace gufo;
    sampling::JsonConstraint::ToolSyntax syntax;
    syntax.open=nano_ext::call_marker;
    syntax.name_suffix="[ARGS]";
    syntax.name_delimiters="[";
    ext::RegisterToolDialect({.markers={nano_ext::call_marker},.scan_tool_calls=nano_ext::scan,.id="nano-v15",.syntax=syntax});
}
void nemochonk_provider_register(gufo::ext::Registry &reg){
    using namespace gufo;
    reg.AddProvider(ext::generated::extension_nemochonk::kProvider_nemochonk_nano);
    reg.AddTextProvider({.id="nemochonk-nano",.probe=nano_ext::path_probe,.probe_gguf=nano_ext::probe,.create=nano_ext::create,.accepts_unsized_tensors=true,
                         .speculative_defaults={{.backend="mtp",.max_draft_tokens=nano::max_draft,.min_draft_tokens=1}}});
}
