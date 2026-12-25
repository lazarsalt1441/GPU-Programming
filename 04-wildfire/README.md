# Assignment 4 — GPU wildfire simulation

## Problem
Advance a wildfire over a square terrain grid with wind, elevation, per-cell fuel and fire state, firefighting crews and refill stations. The assignment supports grids up to 8192×8192. Ignition depends on heat supplied by burning neighbors within a 5×5 window. Simulation updates must respect step-start fire state and deterministic crew targeting.

## GPU implementation
- Sparse mode tracks only active fires with a bitmask-based ownership rule; dense mode uses shared-memory tiles.
- Temporary states preserve ignition timing while updating the grid in place.
- Device-side counters schedule sparse or dense traversal; CUDA graphs replay step sequences.
- Spatial tile indexing prunes crew searches, and packed keys preserve tie-breaking.
- Warp-aggregated atomics reduce contention when building the next worklist.
- For sparse changes, compact final cell updates before returning data to the host.

## Usage
```sh
make build/wildfire ARCH=sm_70
./build/wildfire
```

The original solution implements the run_simulation interface rather than a complete command-line application. An independently authored minimal header and demo driver provide a separate, small smoke-test executable. To run course-format inputs, use your authorized original course header and harness. The smoke test is not the course correctness suite and has not been newly run on a GPU.

Source: [wildfire.cu](wildfire.cu).
