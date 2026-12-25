// Small independent smoke test: link with either CUDA implementation.
#include "wildfire.h"
#include <iostream>
#include <vector>

static bool test_one_step(int side, bool spread)
{
    Params p{};
    p.N = side;
    p.T = 1;
    p.H = 10;
    p.dc = 1;
    p.W = p.S = 1;
    p.D = 0;
    p.I = spread ? 1 : 100;
    p.R = p.X = 1;
    const int center = side / 2;
    const int fire[] = {center, center};
    std::vector<uint8_t> state(side * side, UNBURNT);
    std::vector<uint8_t> fuel(side * side, 3);
    std::vector<uint8_t> elev(side * side, 0);
    run_simulation(p, state.data(), fuel.data(), elev.data(),
                   1, fire, 0, nullptr, 0, nullptr);
    auto error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::cerr << cudaGetErrorString(error) << '\n';
        return false;
    }

    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            const bool source = r == center && c == center;
            const bool burning = source || (spread && abs(r - center) <= 2 &&
                                             abs(c - center) <= 2);
            const int i = r * side + c;
            if (state[i] != (burning ? BURNING : UNBURNT) ||
                fuel[i] != (source ? 2 : 3)) {
                std::cerr << "Unexpected output at (" << r << ", " << c << ")\n";
                return false;
            }
        }
    }
    std::cout << "PASS: " << side << "x" << side
              << (spread ? ", spread" : ", no spread") << '\n';
    return true;
}

int main()
{
    // On default tuning these select sparse and dense paths, respectively.
    bool ok = test_one_step(16, false);
    ok = test_one_step(16, true) && ok;
    ok = test_one_step(5, true) && ok;
    return ok ? 0 : 1;
}
