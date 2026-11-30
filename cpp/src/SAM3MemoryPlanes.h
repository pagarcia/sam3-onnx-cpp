#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace smseg_sam3 {

// Both model inputs have a fixed number of rows. Fully populated rows need
// only a copy. Short and unused rows must still be zero padded on every frame.
class MemoryPlanes {
public:
    MemoryPlanes(std::vector<float>& features, std::vector<float>& positions,
                 std::size_t slots, std::size_t width)
        : features_(features), positions_(positions), width_(width)
    {
        features_.resize(slots * width);
        positions_.resize(slots * width);
    }

    void write(std::size_t row, const std::vector<float>& features,
               const std::vector<float>& positions)
    {
        copyRow(features, features_.data() + row * width_);
        copyRow(positions, positions_.data() + row * width_);
    }

    void clearUnused(std::size_t used)
    {
        const auto offset = used * width_;
        std::fill(features_.begin() + offset, features_.end(), 0.0f);
        std::fill(positions_.begin() + offset, positions_.end(), 0.0f);
    }

private:
    void copyRow(const std::vector<float>& source, float* row) const
    {
        const auto count = std::min(width_, source.size());
        if (count) std::copy_n(source.data(), count, row);
        std::fill(row + count, row + width_, 0.0f);
    }
    std::vector<float>& features_;
    std::vector<float>& positions_;
    std::size_t width_;
};

} // namespace smseg_sam3
