#include "SAM3MemoryPlanes.h"
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <string_view>

using Rows = std::vector<std::vector<float>>;

static void dense(std::vector<float>& output, const Rows& rows, std::size_t slots, std::size_t width)
{
    output.assign(slots * width, 0.0f);
    for (std::size_t i = 0; i < rows.size(); ++i)
        std::copy_n(rows[i].begin(), std::min(width, rows[i].size()), output.begin() + i * width);
}

static void packed(std::vector<float>& f, std::vector<float>& p, const Rows& features,
                   const Rows& positions, std::size_t slots, std::size_t width)
{
    smseg_sam3::MemoryPlanes planes(f, p, slots, width);
    for (std::size_t i = 0; i < features.size(); ++i) planes.write(i, features[i], positions[i]);
    planes.clearUnused(features.size());
}

int main(int argc, char** argv)
{
    std::vector<float> f, p, refF, refP;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Rows features{{-0.0f, nan, 8, 4, 3}, {}, {3, 2}};
    Rows positions{{7}, {9, -2, 1, 3, 9, 2}, {}};
    for (std::size_t slots : {3, 5, 3}) {
        for (std::size_t used : {3, 1, 0, 2, 3}) {
            Rows a(features.begin(), features.begin() + used), b(positions.begin(), positions.begin() + used);
            dense(refF, a, slots, 4);
            dense(refP, b, slots, 4);
            packed(f, p, a, b, slots, 4);
            if (f.size() != refF.size() || p.size() != refP.size()
                || std::memcmp(f.data(), refF.data(), f.size() * sizeof(float))
                || std::memcmp(p.data(), refP.data(), p.size() * sizeof(float))) return 1;
        }
    }
    if (argc == 2 && std::string_view(argv[1]) == "--benchmark") {
        constexpr std::size_t slots = 7, width = 64 * 72 * 72;
        Rows a(slots, std::vector<float>(width, 3)), b(slots, std::vector<float>(width, 5));
        packed(f, p, a, b, slots, width);
        auto trial = [&](bool optimized) {
            auto start = std::chrono::steady_clock::now();
            double checksum = 0;
            for (int i = 0; i < 80; ++i) {
                a[0][0] = float(i);
                if (optimized) packed(f, p, a, b, slots, width);
                else {
                    std::fill(f.begin(), f.end(), 0.0f);
                    std::fill(p.begin(), p.end(), 0.0f);
                    for (std::size_t j=0; j<slots; ++j) {
                        std::copy_n(a[j].data(), width, f.data() + j*width);
                        std::copy_n(b[j].data(), width, p.data() + j*width);
                    }
                }
                checksum += f[0] + p.back();
            }
            std::cout << (optimized ? "row copy " : "clear and copy ")
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()
                      << " ms, checksum " << checksum << '\n';
        };
        trial(false); trial(true); trial(true); trial(false);
    }
}
