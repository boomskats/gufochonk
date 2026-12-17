#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nano {
constexpr unsigned vocab_size = 262144;
constexpr unsigned batch_size = 256;
class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Engine(const std::string &path, int capacity);
    ~Engine();
    void reset();
    // A step consumes the whole span, exposing logits for the last token only.
    void step(std::span<const int32_t> tokens);
    std::span<const float> logits() const;
    size_t position() const;
    size_t weights_bytes() const;
    size_t state_bytes() const;
    void save(std::span<std::byte> dest) const;
    void load(std::span<const std::byte> src, size_t position);
};
}
