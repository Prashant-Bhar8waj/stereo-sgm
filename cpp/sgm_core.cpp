// Path aggregation of semi-global matching in C++.
//
// The NumPy version in src/stereo_pick/sgm.py spends almost all of its time here.
// This file does the same arithmetic in plain loops and is called from Python through ctypes.
//
// Build:  c++ -O3 -std=c++17 -shared -fPIC cpp/sgm_core.cpp -o cpp/libsgm_core.dylib   (.so on Linux)

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

// One path direction. A path arrives at pixel (y, x) from (y - dy, x - dx).
//
//   L(p, d) = C(p, d) + min( L(q, d), L(q, d-1) + P1, L(q, d+1) + P1, min_k L(q, k) + P2 ) - min_k L(q, k)
//
// The result is added to `total`, so calling this once per direction gives S(p, d).
void aggregate_path(const uint8_t* cost, int h, int w, int nd, int dy, int dx,
                    float p1, float p2, std::vector<float>& path, float* total) {
    // Visit pixels in an order that guarantees the previous pixel on the path is done:
    // rows top-down if the path comes from above, columns left-to-right if it comes from the left.
    const int y_begin = dy >= 0 ? 0 : h - 1, y_end = dy >= 0 ? h : -1, y_step = dy >= 0 ? 1 : -1;
    const int x_begin = dx >= 0 ? 0 : w - 1, x_end = dx >= 0 ? w : -1, x_step = dx >= 0 ? 1 : -1;

    for (int y = y_begin; y != y_end; y += y_step) {
        for (int x = x_begin; x != x_end; x += x_step) {
            const std::size_t here = (static_cast<std::size_t>(y) * w + x) * nd;
            const uint8_t* c = cost + here;
            float* cur = path.data() + here;
            const int py = y - dy, px = x - dx;

            if (py < 0 || py >= h || px < 0 || px >= w) {
                // No previous pixel: the path starts here.
                for (int d = 0; d < nd; ++d) cur[d] = static_cast<float>(c[d]);
            } else {
                const float* prev = path.data() + (static_cast<std::size_t>(py) * w + px) * nd;
                const float prev_min = *std::min_element(prev, prev + nd);
                const float jump = prev_min + p2;
                for (int d = 0; d < nd; ++d) {
                    float best = std::min(prev[d], jump);
                    if (d > 0) best = std::min(best, prev[d - 1] + p1);
                    if (d < nd - 1) best = std::min(best, prev[d + 1] + p1);
                    cur[d] = static_cast<float>(c[d]) + best - prev_min;
                }
            }
            float* t = total + here;
            for (int d = 0; d < nd; ++d) t[d] += cur[d];
        }
    }
}

}  // namespace

extern "C" {

// cost:  h * w * nd bytes, row-major.   total: h * w * nd floats, overwritten with the sum over paths.
// paths: n_paths pairs (dy, dx).
void sgm_aggregate(const uint8_t* cost, int h, int w, int nd, const int* paths, int n_paths,
                   float p1, float p2, float* total) {
    const std::size_t n = static_cast<std::size_t>(h) * w * nd;
    std::fill(total, total + n, 0.0f);
    std::vector<float> path(n);
    for (int i = 0; i < n_paths; ++i) {
        aggregate_path(cost, h, w, nd, paths[2 * i], paths[2 * i + 1], p1, p2, path, total);
    }
}

}  // extern "C"
