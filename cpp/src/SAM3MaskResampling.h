#pragma once

#include "Image.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace smseg_sam3 {

// Resizing low logits directly can move a threshold crossing compared with
// sampling the decoder's high-resolution output. Some graphs expose only low logits.
inline int selectCandidateMaskOutput(int high, int low, std::size_t outputs) noexcept
{
    if (high >= 0 && static_cast<std::size_t>(high) < outputs) return high;
    return low >= 0 && static_cast<std::size_t>(low) < outputs ? low : -1;
}

// The decoder returns contiguous planes of float logits. Apply the same
// half-pixel bilinear interpolation and float rounding as Image<float>::resize.
inline std::vector<Image<float>> resampleTrackerMasks(
    const float* logits, std::size_t count, int width, int height,
    int targetWidth, int targetHeight, float threshold)
{
    if (!logits || !count || width <= 0 || height <= 0 || targetWidth <= 0 || targetHeight <= 0)
        return {};
    if (std::size_t(width) > std::numeric_limits<std::size_t>::max() / std::size_t(height))
        return {};
    const std::size_t planeSize = std::size_t(width) * std::size_t(height);
    if (count % planeSize != 0)
        return {};
    const std::size_t planes = count / planeSize;
    std::vector<Image<float>> masks;
    masks.reserve(planes);
    for (std::size_t plane = 0; plane < planes; ++plane)
        masks.emplace_back(targetWidth, targetHeight, 1);

    struct Sample { int first, second; double fraction; };
    const auto sample = [](std::size_t index, double scale, int extent) -> Sample {
        const double position = (static_cast<double>(index) + 0.5) * scale - 0.5;
        const int base = static_cast<int>(std::floor(position));
        const int first = std::max(0, base);
        return {first, std::min(base + 1, extent - 1), position - first};
    };

    const double scaleX = static_cast<double>(width) / targetWidth;
    const double scaleY = static_cast<double>(height) / targetHeight;
    std::vector<Sample> columns;
    columns.reserve(targetWidth);
    for (int x = 0; x < targetWidth; ++x)
        columns.push_back(sample(x, scaleX, width));

    sam2_detail::parallel_for(0, std::size_t(targetHeight), [&](std::size_t y) {
        const Sample row = sample(y, scaleY, height);
        for (std::size_t plane = 0; plane < planes; ++plane) {
            const float* source = logits + plane * planeSize;
            const float* upper = source + std::size_t(row.first) * width;
            const float* lower = source + std::size_t(row.second) * width;
            float* output = masks[plane].getData().data() + y * targetWidth;
            for (const Sample& col : columns) {
                const double a = upper[col.first], b = upper[col.second];
                const double c = lower[col.first], d = lower[col.second];
                const double top = a + (b - a) * col.fraction;
                const double bottom = c + (d - c) * col.fraction;
                const float value = static_cast<float>(top + (bottom - top) * row.fraction);
                *output++ = value > threshold ? 1.0f : 0.0f;
            }
        }
    });
    return masks;
}

} // namespace smseg_sam3
