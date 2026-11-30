#include "SAM3MaskResampling.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

void compare(int w, int h, int targetW, int targetH, int planes, float threshold, std::mt19937& rng)
{
    const std::size_t per = std::size_t(w) * h;
    std::vector<float> logits(per * planes);
    for (float& value : logits)
        value = (static_cast<int>(rng() % 8193) - 4096) / 1024.0f;
    logits.front() = -0.0f;
    logits.back() = threshold;
    if (per > 8) {
        logits[2] = std::numeric_limits<float>::quiet_NaN();
        logits[5] = std::numeric_limits<float>::infinity();
        logits[7] = -std::numeric_limits<float>::infinity();
    }
    const auto actual = smseg_sam3::resampleTrackerMasks(logits.data(), logits.size(),
        w, h, targetW, targetH, threshold);
    if (actual.size() != std::size_t(planes)) throw std::runtime_error("plane count");
    for (int p = 0; p < planes; ++p) {
        Image<float> input(w, h, 1);
        std::copy_n(logits.data() + p * per, per, input.getData().data());
        const auto expected = input.resize(targetW, targetH);
        const auto& mask = actual[p];
        if (mask.getWidth() != targetW || mask.getHeight() != targetH || mask.getChannels() != 1)
            throw std::runtime_error("output dimensions");
        for (std::size_t i = 0; i < mask.getData().size(); ++i) {
            if (mask.getData()[i] != (expected.getData()[i] > threshold ? 1.0f : 0.0f))
                throw std::runtime_error("mask differs from resize then threshold");
        }
    }
}

} // namespace

int main()
{
    try {
        std::mt19937 rng(1843);
        for (int i = 0; i < 64; ++i) {
            const int w = 1 + rng() % 35, h = 1 + rng() % 37;
            const int tw = 1 + rng() % 47, th = 1 + rng() % 45;
            compare(w, h, tw, th, 1 + i % 4, (i % 5 - 2) * 0.5f, rng);
        }
        compare(1, 1, 33, 67, 4, 0.0f, rng);
        compare(9, 1, 1, 77, 1, 0.0f, rng);
        compare(17, 93, 17, 93, 3, 1.0f, rng);
        compare(288, 288, 513, 255, 3, 0.0f, rng);
        compare(1152, 1152, 512, 512, 1, 0.0f, rng);
        const float value = 0.0f;
        using smseg_sam3::resampleTrackerMasks;
        if (!resampleTrackerMasks(nullptr, 1, 1, 1, 1, 1, 0).empty()
            || !resampleTrackerMasks(&value, 0, 1, 1, 1, 1, 0).empty()
            || !resampleTrackerMasks(&value, 1, 2, 1, 1, 1, 0).empty()
            || !resampleTrackerMasks(&value, 1, 0, 1, 1, 1, 0).empty()
            || !resampleTrackerMasks(&value, 1, 1, 1, -1, 1, 0).empty())
            throw std::runtime_error("invalid input accepted");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
