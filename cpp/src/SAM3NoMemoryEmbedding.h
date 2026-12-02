#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace smseg_sam3 {

// Both tensors are contiguous. The usual model stores one number per channel.
inline void addNoMemoryEmbedding(const float* features, std::size_t count,
                                 const std::vector<int64_t>& shape, const std::vector<float>& bias,
                                 const std::vector<int64_t>& biasShape, std::vector<float>& output)
{
    if (!features || !count || bias.empty())
        throw std::runtime_error("Invalid no-memory embedding shapes");
    // Older exports can serialize a full-sized additive tensor with a flat shape.
    if (count == bias.size()) {
        output.resize(count);
        for (std::size_t i = 0; i < count; ++i) output[i] = features[i] + bias[i];
        return;
    }
    if (shape.empty() || shape.size() != biasShape.size())
        throw std::runtime_error("Invalid no-memory embedding shapes");

    std::size_t featuresSize = 1, biasSize = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0 || (biasShape[i] != 1 && biasShape[i] != shape[i]) ||
            std::uint64_t(shape[i]) > count / featuresSize ||
            std::uint64_t(biasShape[i]) > bias.size() / biasSize)
            throw std::runtime_error("Incompatible no-memory embedding dimensions");
        featuresSize *= std::size_t(shape[i]);
        biasSize *= std::size_t(biasShape[i]);
    }
    if (featuresSize != count || biasSize != bias.size())
        throw std::runtime_error("No-memory embedding buffer size mismatch");
    output.resize(count);
    if (shape.size() == 4 && biasShape[0] == 1 && biasShape[1] == shape[1] &&
        biasShape[2] == 1 && biasShape[3] == 1) {
        const std::size_t plane = std::size_t(shape[2]) * std::size_t(shape[3]);
        for (std::size_t batch = 0; batch < std::size_t(shape[0]); ++batch) {
            for (std::size_t channel = 0; channel < biasSize; ++channel) {
                const auto offset = (batch * biasSize + channel) * plane;
                const float value = bias[channel];
                for (std::size_t i = 0; i < plane; ++i) output[offset + i] = features[offset + i] + value;
            }
        }
        return;
    }

    // Arbitrary broadcast layouts used by other model exports.
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t remaining = i, biasIndex = 0, stride = 1;
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            if (biasShape[axis] != 1) biasIndex += remaining % std::size_t(shape[axis]) * stride;
            remaining /= std::size_t(shape[axis]);
            stride *= std::size_t(biasShape[axis]);
        }
        output[i] = features[i] + bias[biasIndex];
    }
}

} // namespace smseg_sam3
