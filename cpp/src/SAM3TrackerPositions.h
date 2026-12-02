#pragma once

#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace smseg_sam3 {

// Freeze the actual output. Nonstandard graphs may vary the position encoding.
inline std::shared_ptr<const std::vector<float>> retainPositionEncoding(
    const float* data, std::size_t count, const std::shared_ptr<const std::vector<float>>& previous)
{
    if (previous && previous->size() == count &&
        (!count || std::memcmp(previous->data(), data, count * sizeof(float)) == 0)) return previous;
    if (!count) return std::make_shared<const std::vector<float>>();
    return std::make_shared<const std::vector<float>>(data, data + count);
}

struct TrackerFrameState;
struct TrackerFramePositions {
    explicit TrackerFramePositions(std::shared_ptr<const std::vector<float>> value) : data(std::move(value)) {}
    const std::shared_ptr<const std::vector<float>> data;
    // Repeated legacy snapshots share the same expanded frame while any reader retains it.
    mutable std::mutex mutex;
    mutable std::weak_ptr<const TrackerFrameState> expanded;
};

} // namespace smseg_sam3
