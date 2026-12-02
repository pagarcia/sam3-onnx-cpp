#include "SAM3MemoryPlanes.h"
#include "SAM3NoMemoryEmbedding.h"
#include "SAM3TrackerPositions.h"
#include <cmath>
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

static void checkPositionSharing()
{
    using smseg_sam3::retainPositionEncoding;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> original{0.f, nan, 3.f};
    auto first = retainPositionEncoding(original.data(), original.size(), {});
    auto equal = retainPositionEncoding(original.data(), original.size(), first);
    if (first != equal) throw std::runtime_error("Identical positions were retained twice");
    original[0] = -0.f;
    auto changed = retainPositionEncoding(original.data(), original.size(), first);
    auto shorter = retainPositionEncoding(original.data(), 2, changed);
    if (changed == first || changed == shorter || shorter->size() != 2 ||
        std::signbit(first->front()) || !std::signbit(changed->front()) ||
        std::memcmp(changed->data(), original.data(), original.size()*sizeof(float)))
        throw std::runtime_error("Distinct position bytes aliased or a retained snapshot changed");
}

static void checkEmbedding()
{
    using smseg_sam3::addNoMemoryEmbedding;
    for (const auto& dims : std::vector<std::vector<int64_t>>{{1,256,72,72}, {2,3,4,5}, {1,1,1,1}}) {
        const auto count = std::size_t(dims[0]*dims[1]*dims[2]*dims[3]);
        std::vector<float> input(count), expected(count), out;
        for (std::size_t i=0; i<count; ++i) input[i] = float(i%173)/15.f;
        for (const auto& biasDims : std::vector<std::vector<int64_t>>{
                {1,dims[1],1,1}, {1,1,1,dims[3]}, {dims[0],1,dims[2],1}, dims}) {
            const auto n = std::size_t(biasDims[0]*biasDims[1]*biasDims[2]*biasDims[3]);
            std::vector<float> bias(n);
            for (std::size_t i=0; i<n; ++i) bias[i] = float(i%43)/17.f;
            for (int64_t b=0; b<dims[0]; ++b) for(int64_t c=0; c<dims[1]; ++c)
                for(int64_t y=0; y<dims[2]; ++y) for(int64_t x=0; x<dims[3]; ++x) {
                    const auto i = ((b*dims[1]+c)*dims[2]+y)*dims[3]+x;
                    const auto j = ((b%biasDims[0]*biasDims[1]+c%biasDims[1])*biasDims[2]+y%biasDims[2])*biasDims[3]+x%biasDims[3];
                    expected[i] = input[i] + bias[j];
                }
            addNoMemoryEmbedding(input.data(),count,dims,bias,biasDims,out);
            if (out != expected) throw std::runtime_error("No-memory bias changed the tensor values");
        }
    }
    float input = 1;
    std::vector<float> out;
    const std::vector<float> flat{1,2,3,4};
    addNoMemoryEmbedding(flat.data(), flat.size(), {1,4,1,1}, flat, {4}, out);
    if (out != std::vector<float>({2,4,6,8})) throw std::runtime_error("Flat full-size bias changed");
    try { addNoMemoryEmbedding(&input,1,{1},{1,2},{2},out); }
    catch(const std::runtime_error&) { return; }
    throw std::runtime_error("Incompatible bias accepted");
}

int main(int argc, char** argv)
{
    checkPositionSharing();
    checkEmbedding();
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
