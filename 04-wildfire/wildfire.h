#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

// Minimal standalone interface authored for these examples. Both CUDA
// implementations use it; no course-provided harness is required.
enum CellState : uint8_t {
    UNBURNT = 0,
    BURNING = 1,
    BURNT = 2,
    WET = 3
};

struct Params {
    int N;      // Side length (square grid).
    int T;      // Maximum number of time steps.
    int H;      // Base heat contributed by a burning neighbor.
    int dr, dc; // Wind direction as row/column offsets.
    int W, S;   // Wind and elevation heat multipliers.
    int D;      // Elevation difference threshold.
    int I;      // Heat needed to ignite.
    int R;      // Maximum movement per coordinate per step.
    int X;      // Water capacity after refill.
};

// Arrays are row-major, with N*N entries each. Initialize state to UNBURNT.
// fires/stations are coordinate pairs; crews are (row, column, water) triples.
// The simulation updates state, fuel and crews in place.
void run_simulation(Params p, uint8_t *state, uint8_t *fuel,
                    const uint8_t *elev, int F, const int *fires,
                    int K, const int *stations, int C, int *crews);
