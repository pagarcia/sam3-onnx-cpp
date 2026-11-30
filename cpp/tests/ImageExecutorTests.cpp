#include "ImageExecutor.h"

#include <array>
#include <future>
#include <iostream>
#include <stdexcept>

int main()
{
    try {
        const auto batch = [] {
            std::array<unsigned, 96 * 128> visits{};
            sam2_detail::parallel_for(0, 96, [&](std::size_t i) {
                sam2_detail::parallel_for(0, 128, [&](std::size_t j) { ++visits[i * 128 + j]; });
            });
            if (!std::all_of(visits.begin(), visits.end(), [](unsigned n) { return n == 1; }))
                throw std::runtime_error("row skipped or repeated");
        };
        auto other = std::async(std::launch::async, batch);
        batch();
        other.get();
        bool caught = false;
        try {
            sam2_detail::parallel_for(0, 512, [](std::size_t i) {
                if (i == 237) throw std::runtime_error("worker failure");
            });
        } catch (const std::runtime_error&) { caught = true; }
        if (!caught) throw std::runtime_error("worker exception lost");
        batch();
        sam2_detail::shutdown_image_executor();
        batch();
        sam2_detail::shutdown_image_executor();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
