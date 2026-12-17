#pragma once
#include "nano.hpp"
#include <gufo/ext/text.hpp>
#include <atomic>

namespace gufo::nano_ext {
// One execution row. Gufo owns the checkpoint budget and policy. Each private
// image captures recurrent state, K/V, indexer keys and the decode frontier.
struct Row final : cache::Slot {
    std::shared_ptr<std::atomic_bool> busy;
    size_t position=0, target=0;
    explicit Row(std::shared_ptr<std::atomic_bool> b):busy(std::move(b)){}
    ~Row() override {busy->store(false);}
    bool IsValid()const noexcept override {return true;}
};
struct Session final : ext::TextRunnerState {
    Row &row;
    std::shared_ptr<const ext::TextPromptContext> prompt_ctx;
    explicit Session(Row &r):row(r){}
    void Invalidate()noexcept override {row.position=0;prompt_ctx.reset();}
};
struct Completed final : cache::CompletionSignal {
    bool Ready()const noexcept override {return true;}
    cache::TransferResult Wait()noexcept override {return cache::TransferResult::kSucceeded;}
};
struct Sync final : cache::Stream {
    cache::TransferResult Synchronize()noexcept override{return cache::TransferResult::kSucceeded;}
};
class Cache final : public cache::Adapter {
    std::shared_ptr<nano::Engine> engine;
    std::shared_ptr<std::atomic_bool> busy=std::make_shared<std::atomic_bool>(false);
    cache::ComponentDescriptor descriptor;
public:
    explicit Cache(std::shared_ptr<nano::Engine> e):engine(std::move(e)),descriptor{.id={1},.layout_version=1,.kind=cache::ComponentKind::kPrivateState,.state_bytes=engine->state_bytes()}{}
    cache::Capabilities GetCapabilities()const override{return {.continuation=true,.grid_on_pass_ends=true};}
    std::span<const cache::ComponentDescriptor> Components()const override{return {&descriptor,1};}
    cache::Identity CompatibilityIdentity()const override{
        auto id=std::string(engine->has_mtp()?"nano-q8-mtp-1:":"nano-q8-1:")+std::to_string(engine->state_bytes());return {id.begin(),id.end()};
    }
    std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard&)override {
        if(busy->exchange(true))throw cache::ResourceExhausted();
        return std::make_unique<Row>(busy);
    }
    std::vector<cache::ComponentPosition> Positions(const cache::Slot &s)const override{return {{{1},dynamic_cast<const Row&>(s).position}};}
    std::vector<cache::Rows> PlanPrefill(const cache::Slot&,cache::Rows first,cache::Rows end)const override{
        std::vector<cache::Rows> v;
        for(auto i=first;i<end;){i=std::min(i+nano::batch_size,end);v.push_back(i);}return v;
    }
    void BeginRestore(cache::Slot&s,std::span<const cache::ComponentPosition> rows)override {
        auto &r=dynamic_cast<Row&>(s);r.position=0;r.target=rows.empty()?0:rows[0].valid_rows;
    }
    cache::Completion CapturePrivate(const cache::Slot &s,cache::ComponentId,std::span<std::byte> bytes,cache::Stream&)override {
        if(dynamic_cast<const Row&>(s).position!=engine->position()) throw std::logic_error("stale Nano checkpoint");
        engine->save(bytes);return cache::Completion(std::make_unique<Completed>());
    }
    cache::Completion LoadPrivate(cache::Slot &s,cache::ComponentId,std::span<const std::byte> bytes,cache::Stream&)override {
        auto &r=dynamic_cast<Row&>(s);engine->load(bytes,r.target);r.position=r.target;return cache::Completion(std::make_unique<Completed>());
    }
    cache::Completion CopyRowsOut(const cache::Slot&,cache::ComponentId,cache::Rows,cache::Rows,std::span<std::byte>,cache::Stream&)override{throw std::logic_error("no append rows");}
    cache::Completion CopyRowsIn(cache::Slot&,cache::ComponentId,cache::Rows,cache::Rows,std::span<const std::byte>,cache::Stream&)override{throw std::logic_error("no append rows");}
    bool Validate(cache::Slot &s,std::span<const cache::ComponentPosition> rows)override{return rows.size()==1 && rows[0]==Positions(s)[0];}
    bool Invalidate(cache::Slot &s)noexcept override{static_cast<Row&>(s).position=0;return true;}
};
inline auto resources(cache::ResourceLedger& ledger,std::shared_ptr<nano::Engine> engine){
    auto r=std::make_unique<ext::ComponentCacheResources>();
    r->adapter=std::make_unique<Cache>(std::move(engine));
    r->stream=[] {return std::make_unique<Sync>();};
    r->allocate=[&ledger](const cache::PayloadRequest &request)->cache::ComponentCaptureBuffer{
        auto claim=std::make_shared<cache::ResourceReservation>(ledger.Reserve(request.category,request.bytes));
        auto data=std::make_shared<std::vector<std::byte>>(request.bytes);
        return {*data,[data,claim]{return cache::Payload::Committed(claim->Convert(),std::shared_ptr<const void>(data,data->data()));},data.get()};
    };
    return r;
}
}
